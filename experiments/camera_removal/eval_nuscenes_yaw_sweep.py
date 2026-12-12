"""Run a paired yaw sweep with one image-backbone pass per frame."""
# camera_ray_layout adapts lord/views.py for repeated calibration perturbations.
# LoRD. Copyright 2026 Valeo Comfort and Driving Assistance - valeo.ai.
# Adapted under Apache-2.0. See NOTICE.md and LICENSES/Apache-2.0.txt.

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
from lord.geometry.tiling import fixed_grid_tile_specs
from lord.views import PATCH, plucker_rays

from eval_nuscenes_oracle import CONDITIONS, ego_inputs, summarize, trajectory_metrics
from nuscenes_mini import CAMERAS, NuScenesMini
from rigsieve import CameraTokenCache
from run_paths import new_output
from smoke_rigsieve import CHECKPOINT, CHECKPOINT_SHA256, PROJECT_ROOT, load_cpu_planner


SWEEP_CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT")
ANGLES_DEG = (-10.0, 10.0)


def load_reference(directory, frames, camera):
    report = json.loads((directory / "results.json").read_text())
    with (directory / "per_sample.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    trajectories = [json.loads(line) for line in (directory / "trajectories.jsonl").read_text().splitlines()]
    expected = [(frame.scene, frame.sample_token, frame.timestamp_us) for frame in frames]
    actual = [(row["scene"], row["sample_token"], int(row["timestamp_us"])) for row in rows]
    if actual != expected or [row["sample_token"] for row in trajectories] != [frame.sample_token for frame in frames]:
        raise ValueError(f"Reference and requested frames differ: {directory}")
    expected_config = {
        "perturbed_camera": camera,
        "yaw_degrees": 5.0,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "camera_channels": list(CAMERAS),
        "route_command": "UNKNOWN for all conditions",
        "device": "cpu",
        "dtype": "float32",
        "trainable_parameters": 0,
        "samples": len(frames),
    }
    if any(report[key] != value for key, value in expected_config.items()):
        raise ValueError(f"Reference settings differ: {directory}")
    return report, trajectories


def camera_ray_layout(camera, config):
    """Use the same static virtual pinhole layout as LoRD's image renderer."""
    image, intrinsics, _ = camera
    height, width = image.shape[:2]
    rows, cols = map(int, config.tile_patches)
    specs = fixed_grid_tile_specs(
        f_src=float(intrinsics[0, 0]), W_src=width, H_src=height, n_w=cols, n_h=rows,
        f_c=float(config.tiling_focal), patch_size=PATCH,
    )
    tile_to_camera = np.repeat(np.eye(4)[None], len(specs), axis=0)
    tile_to_camera[:, :3, :3] = [spec.R_tile for spec in specs]
    return [spec.K_tile for spec in specs], tile_to_camera, cols * PATCH, rows * PATCH


@torch.inference_mode()
def evaluate_frame(dataset, planner, frame, sweep_cameras, angles, verify_direct):
    ray_height = float(planner._config.ray_origin_height_above_road)
    cameras = dataset.load_cameras(frame, ray_height)
    views, counts = planner.render(cameras)
    images = views["image"][0]
    patches = planner.hist_image_model.forward_features(images)["x_norm_patchtokens"]
    tokens = planner.hist_tokenizer(patches, views["cam_emb"][0], merge_views=-1)
    clean = CameraTokenCache(tuple(cameras), counts, tokens)
    patch_groups = patches.split(counts)
    image_groups = images.split(counts) if verify_direct else None
    ego = ego_inputs(frame)
    outputs = {"clean": planner.predict_cached(clean, ego)["trajectory"]}
    parity = {}

    for camera in sweep_cameras:
        index = clean.camera_ids.index(camera)
        retained = clean.pool(exclude=camera)
        outputs[camera] = {"oracle": planner.predict_pooled(retained, ego)["trajectory"]}
        tile_intrinsics, tile_to_camera, width, height = camera_ray_layout(cameras[camera], planner._config)
        if len(tile_intrinsics) != counts[index]:
            raise RuntimeError(f"Virtual-view count changed for {camera}")
        for yaw in angles:
            corrupted_camera = dataset.yaw_perturbation(frame, camera, cameras[camera], yaw, ray_height)
            ray_to_tiles = np.linalg.inv(corrupted_camera[2] @ tile_to_camera)
            rays = plucker_rays(tile_intrinsics, ray_to_tiles, width, height)
            corrupted_tokens = planner.hist_tokenizer(patch_groups[index], rays, merge_views=-1)
            result = planner.predict_pooled(torch.maximum(retained, corrupted_tokens.amax(dim=0, keepdim=True)), ego)
            outputs[camera][str(yaw)] = result["trajectory"]

            if verify_direct:
                perturbed, perturbed_counts = planner.render({camera: corrupted_camera})
                torch.testing.assert_close(perturbed["image"][0], image_groups[index], atol=0, rtol=0)
                torch.testing.assert_close(perturbed["cam_emb"][0], rays, atol=0, rtol=0)
                if yaw in (min(angles), max(angles)):
                    direct_tokens = planner.cache_views(perturbed, (camera,), perturbed_counts).view_tokens
                    direct = planner.predict_pooled(torch.maximum(retained, direct_tokens.amax(dim=0, keepdim=True)), ego)
                    torch.testing.assert_close(corrupted_tokens, direct_tokens, rtol=1e-4, atol=2e-4)
                    torch.testing.assert_close(result["trajectory"], direct["trajectory"], rtol=1e-4, atol=1e-5)
                    torch.testing.assert_close(result["pdm_score"].argmax(), direct["pdm_score"].argmax())
                    parity[f"{camera}:{yaw:+g}"] = float((result["trajectory"] - direct["trajectory"]).abs().max())
    return outputs, parity


def main():
    runs = Path(os.environ.get("LORD_RUNS", PROJECT_ROOT / "runs"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--front-plus5", type=Path, required=True)
    parser.add_argument("--left-plus5", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument("--checkpoint", type=Path, default=runs / CHECKPOINT)
    parser.add_argument("--cameras", nargs="+", choices=CAMERAS, default=SWEEP_CAMERAS)
    parser.add_argument("--angles", nargs="+", type=float, default=ANGLES_DEG)
    args = parser.parse_args()
    sweep_cameras, angles = tuple(args.cameras), tuple(args.angles)
    if len(set(sweep_cameras)) != len(sweep_cameras):
        parser.error("Each camera must be listed once")
    if len(set(angles)) != len(angles) or any(not math.isfinite(yaw) or yaw == 0 for yaw in angles):
        parser.error("List distinct, finite, nonzero yaw angles")

    cv2.setNumThreads(1)
    dataset = NuScenesMini(args.data)
    frames = dataset.select_frames(100)
    if len(frames) != 100 or len({frame.sample_token for frame in frames}) != 100:
        raise ValueError("The sweep requires exactly 100 distinct frames")
    reference_dirs = dict(zip(SWEEP_CAMERAS, (args.front_plus5, args.left_plus5)))
    references = {camera: load_reference(directory, frames, camera) for camera, directory in reference_dirs.items()}
    for index, frame in enumerate(frames):
        for _, reference in references.values():
            np.testing.assert_array_equal(frame.ground_truth_xy, reference[index]["ground_truth_xy"])

    planner = load_cpu_planner(args.checkpoint)
    output = new_output(args.output, runs, "nuscenes_mini_yaw_sweep-")
    print(f"Artifacts: {output}", flush=True)
    print(f"Evaluating the same 100 paired frames for {len(sweep_cameras) * len(angles)} yaw perturbations on CPU", flush=True)
    start = perf_counter()
    rows = {(camera, yaw): [] for camera in sweep_cameras for yaw in angles}
    fields = ["scene", "sample_token", "timestamp_us", "camera", "yaw_degrees"] + [
        f"{condition}_{metric}_m" for condition in CONDITIONS for metric in ("ade", "fde")
    ]
    reference_match_m = {"clean": 0.0, **{f"oracle_{camera}": 0.0 for camera in SWEEP_CAMERAS}}
    with (output / "per_sample.csv").open("w", newline="") as csv_file, (output / "trajectories.jsonl").open("w") as json_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for index, frame in enumerate(frames):
            outputs, check = evaluate_frame(dataset, planner, frame, sweep_cameras, angles, verify_direct=index == 0)
            if index == 0:
                parity = check
                print(f"Direct encoder parity, first frame: {parity}", flush=True)
            clean_ade, clean_fde, clean = trajectory_metrics(frame, {"trajectory": outputs["clean"]}, "clean")
            write_frame = {"sample_token": frame.sample_token, "ground_truth_xy": frame.ground_truth_xy.tolist(), "clean": clean}
            for camera in sweep_cameras:
                oracle_ade, oracle_fde, oracle = trajectory_metrics(frame, {"trajectory": outputs[camera]["oracle"]}, "oracle")
                if camera in references:
                    prior = references[camera][1][index]
                    for condition, key, prediction in (("clean", "clean", clean), ("oracle", f"oracle_{camera}", oracle)):
                        np.testing.assert_allclose(prediction, prior[condition], rtol=1e-5, atol=1e-6)
                        difference = np.max(np.abs(np.asarray(prediction) - prior[condition]))
                        reference_match_m[key] = max(reference_match_m[key], float(difference))
                write_frame[camera] = {"oracle": oracle}
                for yaw in angles:
                    corrupted_ade, corrupted_fde, corrupted = trajectory_metrics(
                        frame, {"trajectory": outputs[camera][str(yaw)]}, "corrupted"
                    )
                    row = {
                        "scene": frame.scene, "sample_token": frame.sample_token, "timestamp_us": frame.timestamp_us,
                        "camera": camera, "yaw_degrees": yaw,
                        "clean_ade_m": clean_ade, "clean_fde_m": clean_fde,
                        "corrupted_ade_m": corrupted_ade, "corrupted_fde_m": corrupted_fde,
                        "oracle_ade_m": oracle_ade, "oracle_fde_m": oracle_fde,
                    }
                    rows[camera, yaw].append(row)
                    writer.writerow(row)
                    write_frame[camera][str(yaw)] = corrupted
            json_file.write(json.dumps(write_frame, allow_nan=False) + "\n")
            csv_file.flush()
            json_file.flush()
            count = index + 1
            if count == 1 or count % 10 == 0:
                print(f"{count}/{len(frames)} frames, {perf_counter() - start:.1f} s", flush=True)

    results = {}
    for camera in sweep_cameras:
        results[camera] = {}
        if camera in references and 5.0 not in angles:
            reference_report = references[camera][0]
            results[camera]["+5"] = {key: reference_report[key] for key in ("mean_ade_m", "mean_fde_m", "paired_differences")}
        for yaw in angles:
            scores, paired = summarize(rows[camera, yaw])
            results[camera][f"{yaw:+g}"] = {**scores, "paired_differences": paired}
    summary = {
        "dataset": "nuScenes v1.0-mini",
        "device": "cpu",
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "trainable_parameters": sum(p.numel() for p in planner.parameters() if p.requires_grad),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "samples": len(frames),
        "cameras_perturbed": sweep_cameras,
        "tested_yaw_angles_degrees": angles,
        "samples_by_scene": dict(Counter(frame.scene for frame in frames)),
        "first_frame_direct_trajectory_max_abs_diff": parity,
        "plus5_reference_trajectory_max_abs_diff": reference_match_m,
        "results": results,
        "wall_time_s": perf_counter() - start,
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
