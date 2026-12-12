"""Compare clean, yaw-corrupted, and Oracle-removed cameras on nuScenes Mini."""

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from nuscenes_mini import CAMERAS, FUTURE_STEPS, INTERVAL_S, NuScenesMini
from rigsieve import CameraTokenCache
from run_paths import new_output
from smoke_rigsieve import CHECKPOINT, CHECKPOINT_SHA256, PROJECT_ROOT, load_cpu_planner


CONDITIONS = ("clean", "corrupted", "oracle")


def ego_inputs(frame):
    return {
        "velocity": torch.as_tensor(frame.velocity[None], dtype=torch.float32),
        "acceleration": torch.as_tensor(frame.acceleration[None], dtype=torch.float32),
        "command": torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32),  # UNKNOWN
    }


def trajectory_metrics(frame, result, condition):
    trajectory = result["trajectory"][0]
    if trajectory.shape != (FUTURE_STEPS, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"Invalid trajectory for {frame.sample_token} under {condition}")
    prediction = trajectory.numpy()
    error = np.linalg.norm(prediction[:, :2] - frame.ground_truth_xy, axis=1)
    return float(error.mean()), float(error[-1]), prediction.tolist()


@torch.inference_mode()
def score_frame(dataset, planner, frame, camera, yaw_degrees):
    cameras, corrupted_camera = dataset.load_rig(
        frame, camera, yaw_degrees, float(planner._config.ray_origin_height_above_road)
    )
    clean_views, clean_counts = planner.render(cameras)
    clean = planner.cache_views(clean_views, cameras.keys(), clean_counts)
    error_views, error_counts = planner.render({camera: corrupted_camera})
    error = planner.cache_views(error_views, (camera,), error_counts)
    groups = list(clean.view_tokens.split(clean.view_counts))
    groups[clean.camera_ids.index(camera)] = error.view_tokens
    corrupted = CameraTokenCache(clean.camera_ids, tuple(len(group) for group in groups), torch.cat(groups))

    # Both conditions must use the same remaining cameras and exactly the same tokens.
    torch.testing.assert_close(clean.pool(exclude=camera), corrupted.pool(exclude=camera), rtol=0, atol=0)
    ego_state = ego_inputs(frame)
    rows = {"scene": frame.scene, "sample_token": frame.sample_token, "timestamp_us": frame.timestamp_us}
    predictions = {"ground_truth_xy": frame.ground_truth_xy.tolist()}
    for condition, cache, omit in (("clean", clean, None), ("corrupted", corrupted, None), ("oracle", corrupted, camera)):
        result = planner.predict_cached(cache, ego_state, exclude=omit)
        rows[f"{condition}_ade_m"], rows[f"{condition}_fde_m"], predictions[condition] = trajectory_metrics(frame, result, condition)

    return rows, {"sample_token": frame.sample_token, **predictions}


def summarize(rows):
    scores = {}
    paired = {}
    for metric in ("ade", "fde"):
        values = {condition: np.array([row[f"{condition}_{metric}_m"] for row in rows]) for condition in CONDITIONS}
        scores[f"mean_{metric}_m"] = {condition: float(values[condition].mean()) for condition in CONDITIONS}
        corruption = values["corrupted"] - values["clean"]
        oracle = values["oracle"] - values["corrupted"]
        paired[f"{metric}_m"] = {
            "mean_corrupted_minus_clean": float(corruption.mean()),
            "mean_oracle_minus_corrupted": float(oracle.mean()),
            "oracle_better_than_corrupted_frames": int((oracle < -1e-6).sum()),
        }
    return scores, paired


def main():
    runs = Path(os.environ.get("LORD_RUNS", PROJECT_ROOT / "runs"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="root with v1.0-mini/ metadata and samples/")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument("--checkpoint", type=Path, default=runs / CHECKPOINT)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--camera", choices=CAMERAS, default="CAM_FRONT")
    parser.add_argument("--yaw-deg", type=float, default=5.0)
    args = parser.parse_args()
    if args.samples < 1 or not math.isfinite(args.yaw_deg) or args.yaw_deg == 0:
        parser.error("Use a positive sample count and a finite, nonzero yaw offset")

    cv2.setNumThreads(1)
    dataset = NuScenesMini(args.data)
    frames = dataset.select_frames(args.samples)
    if not frames:
        parser.error("No complete camera frames with enough past and future lidar poses")
    planner = load_cpu_planner(args.checkpoint)
    output = new_output(args.output, runs, "nuscenes_mini_oracle-")
    print(f"Evaluating {len(frames)} paired frames from {len({frame.scene for frame in frames})} scenes on CPU")
    print(f"Artifacts: {output}", flush=True)
    start = perf_counter()
    rows = []
    fields = ["scene", "sample_token", "timestamp_us"] + [f"{condition}_{metric}_m" for condition in CONDITIONS for metric in ("ade", "fde")]
    with (output / "per_sample.csv").open("w", newline="") as csv_file, (output / "trajectories.jsonl").open("w") as json_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for index, frame in enumerate(frames, start=1):
            row, trajectories = score_frame(dataset, planner, frame, args.camera, args.yaw_deg)
            rows.append(row)
            writer.writerow(row)
            json_file.write(json.dumps(trajectories, allow_nan=False) + "\n")
            csv_file.flush()
            json_file.flush()
            if index == 1 or index % 10 == 0 or index == len(frames):
                print(f"{index}/{len(frames)} frames, {perf_counter() - start:.1f} s", flush=True)

    scores, paired = summarize(rows)
    summary = {
        "dataset": "nuScenes v1.0-mini",
        "device": "cpu",
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "trainable_parameters": sum(p.numel() for p in planner.parameters() if p.requires_grad),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "camera_channels": CAMERAS,
        "perturbed_camera": args.camera,
        "yaw_degrees": args.yaw_deg,
        "route_command": "UNKNOWN for all conditions",
        "step_interval_s": INTERVAL_S,
        "horizon_s": INTERVAL_S * FUTURE_STEPS,
        "samples": len(rows),
        "samples_by_scene": dict(Counter(row["scene"] for row in rows)),
        **scores,
        "paired_differences": paired,
        "wall_time_s": perf_counter() - start,
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
