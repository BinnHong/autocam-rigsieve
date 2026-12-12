"""Validate a frozen, ground-truth-free camera removal rule on the yaw sweep."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from lord.views import plucker_rays

from eval_nuscenes_oracle import ego_inputs
from eval_nuscenes_yaw_sweep import camera_ray_layout
from nuscenes_mini import CAMERAS, NuScenesMini
from rigsieve_policy import GAIN_QUANTILE, TOKEN_QUANTILE, choose_camera, clean_thresholds
from run_paths import new_output
from smoke_rigsieve import CHECKPOINT, CHECKPOINT_SHA256, PROJECT_ROOT, load_cpu_planner


MODES = ("keep", "two_gates", "score_only", "known_error_drop")
METRICS = ("ade", "fde")


def score_options(planner, ego, camera_maxima, *, check_batch=False):
    """Score the original pooling and all four single-camera ablations together."""
    values, indices = camera_maxima.topk(k=2, dim=0)
    unique_max = values[0] > values[1]
    camera_indices = torch.arange(len(CAMERAS))[:, None, None]
    owned = indices[0] == camera_indices
    token_shares = (owned & unique_max).float().mean(dim=(1, 2))
    after_drop = torch.where(owned, values[1], values[0])
    pooled = torch.cat((values[:1], after_drop), dim=0)
    batched_ego = {key: value.expand(len(pooled), -1) for key, value in ego.items()}
    result = planner.predict_pooled(pooled, batched_ego)
    scores = result["pdm_score"].amax(dim=1)
    paths = result["trajectory"]
    if not torch.isfinite(scores).all() or not torch.isfinite(paths).all():
        raise RuntimeError("Non-finite DrivoR score or trajectory")

    if check_batch:
        for index, tokens in enumerate(pooled):
            direct = planner.predict_pooled(tokens[None], ego)
            torch.testing.assert_close(paths[index], direct["trajectory"][0], rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(scores[index], direct["pdm_score"].amax(), rtol=1e-4, atol=1e-5)
    return {"token_shares": token_shares.tolist(), "scores": scores.tolist(), "trajectories": paths.tolist()}


@torch.inference_mode()
def collect_frame(dataset, frame, planner, angles, check_batch):
    ray_height = float(planner._config.ray_origin_height_above_road)
    cameras = dataset.load_cameras(frame, ray_height)
    if tuple(cameras) != CAMERAS:
        raise ValueError("Camera order differs from the evaluated rig")
    views, counts = planner.render(cameras)
    patches = planner.hist_image_model.forward_features(views["image"][0])["x_norm_patchtokens"]
    tokens = planner.hist_tokenizer(patches, views["cam_emb"][0], merge_views=-1)
    camera_maxima = torch.stack([group.amax(dim=0) for group in tokens.split(counts)])
    patch_groups = patches.split(counts)
    ego = ego_inputs(frame)
    clean = score_options(planner, ego, camera_maxima, check_batch=check_batch)
    corrupted_cases = []
    for index, camera in enumerate(CAMERAS):
        intrinsics, tile_to_camera, width, height = camera_ray_layout(cameras[camera], planner._config)
        perturbed_pool = camera_maxima.clone()
        for yaw in angles:
            perturbed = dataset.yaw_perturbation(frame, camera, cameras[camera], yaw, ray_height)
            rays = plucker_rays(intrinsics, np.linalg.inv(perturbed[2] @ tile_to_camera), width, height)
            new_tokens = planner.hist_tokenizer(patch_groups[index], rays, merge_views=-1)
            perturbed_pool[index] = new_tokens.amax(dim=0)
            case = score_options(planner, ego, perturbed_pool, check_batch=check_batch and yaw == angles[0])
            corrupted_cases.append({"camera": camera, "yaw_degrees": yaw, **case})
    return {
        "sample_token": frame.sample_token,
        "scene": frame.scene,
        "timestamp_us": frame.timestamp_us,
        "clean": clean,
        "corrupted": corrupted_cases,
    }


def collect_signals(dataset, frames, planner, angles, output):
    start = perf_counter()
    records = []
    with (output / "signals.jsonl").open("w") as stream:
        for index, frame in enumerate(frames, start=1):
            record = collect_frame(dataset, frame, planner, angles, check_batch=index == 1)
            records.append(record)
            stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            if index == 1 or index % 10 == 0 or index == len(frames):
                print(f"{index}/{len(frames)} frames scored, {perf_counter() - start:.1f} s", flush=True)
    return records, perf_counter() - start


def decide(records):
    clean_cases = [(record["scene"], record["clean"]) for record in records]
    thresholds = {scene: clean_thresholds(clean_cases, scene) for scene in sorted({r["scene"] for r in records})}
    decisions = []
    for record in records:
        limits = thresholds[record["scene"]]
        for case in [record["clean"], *record["corrupted"]]:
            shares, scores = case["token_shares"], case["scores"]
            two_gates = choose_camera(shares, scores, limits)
            score_only = choose_camera(shares, scores, limits, use_token_gate=False)
            decisions.append({
                "sample_token": record["sample_token"], "scene": record["scene"],
                "camera": case.get("camera", "clean"), "yaw_degrees": case.get("yaw_degrees", 0.0),
                "two_gates_choice": two_gates, "score_only_choice": score_only,
            })
    return decisions, thresholds


def summarize(rows):
    mean_errors = {
        mode: {f"{metric}_m": float(np.mean([row[f"{mode}_{metric}_m"] for row in rows])) for metric in METRICS}
        for mode in MODES
    }
    out = {"cases": len(rows), "mean_errors": mean_errors, "selection": {}}
    for rule in ("two_gates", "score_only"):
        removed = [row for row in rows if row[f"{rule}_removed"] != "keep"]
        out["selection"][rule] = {
            "removed": len(removed),
            "removed_known_error_camera": sum(row[f"{rule}_removed"] == row["camera"] for row in removed),
            "removed_camera_counts": dict(Counter(row[f"{rule}_removed"] for row in removed)),
            "fde_better_than_keep_cases": sum(row[f"{rule}_fde_m"] < row["keep_fde_m"] - 1e-6 for row in rows),
            "fde_worse_than_keep_cases": sum(row[f"{rule}_fde_m"] > row["keep_fde_m"] + 1e-6 for row in rows),
            "mean_fde_change_if_removed_m": float(np.mean([r[f"{rule}_fde_m"] - r["keep_fde_m"] for r in removed])) if removed else None,
        }
    return out


def evaluate(records, decisions, ground_truth, output):
    rows = []
    decisions_iter = iter(decisions)
    for record in records:
        gt = ground_truth[record["sample_token"]]
        for case in [record["clean"], *record["corrupted"]]:
            choice = next(decisions_iter)
            camera = case.get("camera", "clean")
            assert (choice["sample_token"], choice["camera"], choice["yaw_degrees"]) == (
                record["sample_token"], camera, case.get("yaw_degrees", 0.0)
            )
            selected = {
                "keep": 0,
                "two_gates": choice["two_gates_choice"],
                "score_only": choice["score_only_choice"],
                "known_error_drop": CAMERAS.index(camera) + 1 if camera != "clean" else 0,
            }
            row = {key: choice[key] for key in ("sample_token", "scene", "camera", "yaw_degrees")}
            for mode, index in selected.items():
                error = np.linalg.norm(np.asarray(case["trajectories"][index])[:, :2] - gt, axis=1)
                row[f"{mode}_ade_m"] = float(error.mean())
                row[f"{mode}_fde_m"] = float(error[-1])
                row[f"{mode}_removed"] = CAMERAS[index - 1] if index else "keep"
            rows.append(row)
    write_csv(output / "per_sample.csv", rows)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs = Path(os.environ.get("LORD_RUNS", PROJECT_ROOT / "runs"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument("--checkpoint", type=Path, default=runs / CHECKPOINT)
    args = parser.parse_args()
    reference = json.loads((args.sweep / "results.json").read_text())
    angles = tuple(reference["tested_yaw_angles_degrees"])
    if reference["cameras_perturbed"] != list(CAMERAS) or len(angles) != 10 or reference["checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("Expected the frozen four-camera, ten-angle yaw sweep")

    cv2.setNumThreads(1)
    dataset = NuScenesMini(args.data)
    frames = dataset.select_frames(100)
    with (args.sweep / "per_sample.csv").open() as handle:
        reference_frames = list(dict.fromkeys((r["scene"], r["sample_token"], int(r["timestamp_us"])) for r in csv.DictReader(handle)))
    assert len(frames) == 100 and [(f.scene, f.sample_token, f.timestamp_us) for f in frames] == reference_frames

    planner = load_cpu_planner(args.checkpoint)
    output = new_output(args.output, runs, "rigsieve_policy-")
    print(f"Artifacts: {output}", flush=True)
    records, elapsed = collect_signals(dataset, frames, planner, angles, output)
    decisions, thresholds = decide(records)
    write_csv(output / "decisions_before_ground_truth.csv", decisions)
    (output / "thresholds.json").write_text(json.dumps({
        "camera_order": CAMERAS,
        "token_quantile": TOKEN_QUANTILE,
        "score_gain_quantile": GAIN_QUANTILE,
        "per_held_out_scene": {
            scene: {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in limits.items()}
            for scene, limits in thresholds.items()
        },
    }, indent=2) + "\n")

    # Read labels only after the complete decision table has been written.
    with (args.sweep / "trajectories.jsonl").open() as handle:
        prior = {record["sample_token"]: record for record in map(json.loads, handle)}
    ground_truth = {token: np.asarray(item["ground_truth_xy"]) for token, item in prior.items()}
    for frame in frames:
        np.testing.assert_array_equal(frame.ground_truth_xy, ground_truth[frame.sample_token])
    rows = evaluate(records, decisions, ground_truth, output)
    clean = [row for row in rows if row["camera"] == "clean"]
    corrupted = [row for row in rows if row["camera"] != "clean"]
    assert len(clean) == 100 and len(corrupted) == 4000
    conditions = {}
    for camera in CAMERAS:
        conditions[camera] = {
            f"{yaw:+g}": summarize([row for row in corrupted if row["camera"] == camera and row["yaw_degrees"] == yaw])
            for yaw in angles
        }
    summary = {
        "dataset": "nuScenes v1.0-mini",
        "device": "cpu",
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "trainable_parameters": sum(p.numel() for p in planner.parameters() if p.requires_grad),
        "frames": len(frames),
        "token_quantile": TOKEN_QUANTILE,
        "score_gain_quantile": GAIN_QUANTILE,
        "clean_controls": summarize(clean),
        "all_corruptions": summarize(corrupted),
        "by_camera_and_angle": conditions,
        "signal_collection_seconds": elapsed,
    }
    (output / "results.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(json.dumps({key: val for key, val in summary.items() if key != "by_camera_and_angle"}, indent=2))


if __name__ == "__main__":
    main()
