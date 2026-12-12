"""Measure whole-camera mean-color masking on the saved yaw-sweep frames."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from lord.views import plucker_rays

from eval_nuscenes_oracle import ego_inputs
from eval_nuscenes_yaw_sweep import camera_ray_layout
from nuscenes_mini import CAMERAS, NuScenesMini
from smoke_rigsieve import CHECKPOINT, PROJECT_ROOT, load_cpu_planner


def candidate_tokens(real, masked):
    """Keep four camera slots in every variant and blank one slot at a time."""
    values, owners = real.topk(k=2, dim=0)
    camera_indices = torch.arange(len(real))[:, None, None]
    other_cameras = torch.where(owners[0] == camera_indices, values[1], values[0])
    return torch.maximum(other_cameras, masked)


def predict(planner, tokens, ego):
    expanded_ego = {key: value.expand(len(tokens), -1) for key, value in ego.items()}
    return planner.predict_pooled(tokens, expanded_ego)["trajectory"]


def camera_maxima(tokens, counts):
    return torch.stack([tile_tokens.amax(dim=0) for tile_tokens in tokens.split(counts)])


def assert_paths(actual, expected):
    torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=actual.dtype), rtol=1e-4, atol=1e-5)


@torch.inference_mode()
def mask_frame(dataset, planner, frame, prior, angles, verify):
    ray_height = float(planner._config.ray_origin_height_above_road)
    cameras = dataset.load_cameras(frame, ray_height)
    views, counts = planner.render(cameras)
    images, rays = views["image"][0], views["cam_emb"][0]
    # Zero in normalized input space is the encoder's fixed RGB mean color.
    features = planner.hist_image_model.forward_features(torch.cat((images, torch.zeros_like(images[:1]))))
    patches = features["x_norm_patchtokens"]
    mean_patches = patches[-1:]
    tokenizer = planner.hist_tokenizer
    real = camera_maxima(tokenizer(patches[:-1], rays, merge_views=-1), counts)
    masked = camera_maxima(tokenizer(mean_patches.expand_as(patches[:-1]), rays, merge_views=-1), counts)
    patch_groups = patches[:-1].split(counts)
    ego = ego_inputs(frame)
    assert_paths(predict(planner, real.amax(dim=0, keepdim=True), ego)[0], prior["clean"]["trajectories"][0])
    variants = [("clean", 0.0, candidate_tokens(real, masked))]
    previous = {(r["camera"], r["yaw_degrees"]): r for r in prior["corrupted"]}
    for camera_index, camera in enumerate(CAMERAS):
        intrinsics, tile_to_camera, width, height = camera_ray_layout(cameras[camera], planner._config)
        tile_patches = patch_groups[camera_index]
        both_inputs = torch.cat((tile_patches, mean_patches.expand_as(tile_patches)))
        for yaw in angles:
            _, _, perturbed_pose = dataset.yaw_perturbation(frame, camera, cameras[camera], yaw, ray_height)
            perturbed_rays = plucker_rays(intrinsics, np.linalg.inv(perturbed_pose @ tile_to_camera), width, height)
            both_tokens = tokenizer(both_inputs, perturbed_rays.repeat(2, 1, 1, 1), merge_views=-1)
            real_variant = real.clone()
            masked_variant = masked.clone()
            real_tiles, blank_tiles = both_tokens.split(counts[camera_index])
            real_variant[camera_index] = real_tiles.amax(dim=0)
            masked_variant[camera_index] = blank_tiles.amax(dim=0)
            variants.append((camera, yaw, candidate_tokens(real_variant, masked_variant)))
            if verify:
                assert_paths(predict(planner, real_variant.amax(dim=0, keepdim=True), ego)[0],
                             previous[camera, yaw]["trajectories"][0])
    # Batch the four masked camera candidates for one condition.
    results = []
    for camera, yaw, pooled in variants:
        paths = predict(planner, pooled, ego)
        if not torch.isfinite(paths).all():
            raise RuntimeError(f"Non-finite masked output for {frame.sample_token}, {camera} {yaw:g}")
        if verify and (camera, yaw) in (("clean", 0.0), (CAMERAS[0], angles[0])):
            rig = dict(cameras)
            if camera != "clean":
                rig[camera] = dataset.yaw_perturbation(frame, camera, cameras[camera], yaw, ray_height)
            direct_views, direct_counts = planner.render(rig)
            for index in range(len(CAMERAS)):
                direct_images = direct_views["image"].clone()
                first = sum(direct_counts[:index])
                direct_images[:, first:first + direct_counts[index]].zero_()
                direct = planner({**ego, **direct_views, "image": direct_images})["trajectory"][0]
                assert_paths(paths[index], direct)
        results.append({"camera": camera, "yaw_degrees": yaw, "trajectories": paths.tolist()})
    return {"sample_token": frame.sample_token, "scene": frame.scene, "timestamp_us": frame.timestamp_us,
            "masked": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--signals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "runs" / CHECKPOINT)
    parser.add_argument("--angles", type=float, nargs="+", default=(-10.0, 10.0))
    args = parser.parse_args()
    if len(set(args.angles)) != len(args.angles) or any(not math.isfinite(yaw) or yaw == 0 for yaw in args.angles):
        parser.error("Yaw conditions must be distinct, finite and nonzero")
    cv2.setNumThreads(1)
    dataset = NuScenesMini(args.data)
    frames = dataset.select_frames(100)
    with args.signals.open() as handle:
        prior = list(map(json.loads, handle))
    if len(frames) != 100 or [(f.sample_token, f.scene, f.timestamp_us) for f in frames] != [
        (r["sample_token"], r["scene"], r["timestamp_us"]) for r in prior
    ]:
        raise ValueError("Requested frames do not match the saved CPU run")
    expected = {(camera, yaw) for camera in CAMERAS for yaw in args.angles}
    for record in prior:
        if not expected.issubset((r["camera"], r["yaw_degrees"]) for r in record["corrupted"]):
            raise ValueError("Requested yaw conditions are missing from the saved CPU run")
    prior_by_token = {r["sample_token"]: r for r in prior}
    planner = load_cpu_planner(args.checkpoint)
    completed = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        with args.output.open() as handle:
            for record in map(json.loads, handle):
                token = record["sample_token"]
                actual = {(r["camera"], r["yaw_degrees"]) for r in record["masked"]}
                if token not in prior_by_token or token in completed or actual != expected | {("clean", 0.0)}:
                    raise ValueError("Existing output does not match the requested sweep")
                previous = prior_by_token[token]
                if (record["scene"], record["timestamp_us"]) != (previous["scene"], previous["timestamp_us"]):
                    raise ValueError(f"Saved frame metadata differs: {token}")
                completed.add(token)
    started = perf_counter()
    print(f"CPU FP32 | {torch.get_num_threads()} threads | {args.angles} degrees | {len(completed)} already complete", flush=True)
    with args.output.open("a") as handle:
        for index, frame in enumerate(frames, start=1):
            if frame.sample_token in completed:
                continue
            record = mask_frame(dataset, planner, frame, prior_by_token[frame.sample_token], args.angles, verify=index == 1)
            handle.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            handle.flush()
            if index == 1 or index % 10 == 0:
                print(f"{index}/100 frames, {perf_counter() - started:.1f} s", flush=True)
    print(f"Completed in {perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
