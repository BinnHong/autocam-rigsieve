"""Verify frozen LoRD-S + DrivoR and pre-pooling camera tokens on CPU."""

import argparse
import json
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from unittest.mock import patch

import torch
from lord_agents import encoder
from lord_agents.planner import load_checkpoint
from omegaconf import OmegaConf

from rigsieve import CameraTokenCache, RigSievePlanner
from smoke_lord import PROJECT_ROOT, local_backbone, synthetic_rig, verified_checkpoint


AGENT_CONFIG = PROJECT_ROOT / "external/lord/planning/nav123d/config/agent/drivor_lord_s.yaml"
CHECKPOINT = Path("planning/ke/drivor_lord_s/released/lightning_logs/version_0/checkpoints/last.ckpt")
CHECKPOINT_SHA256 = "ec5152b131120e8c044e6721a11ecc70e9daeeb56f7d6033bd94d70faebe999f"


def load_cpu_planner(checkpoint):
    config = OmegaConf.load(AGENT_CONFIG).config

    def build_backbone(name):
        # The verified planner checkpoint restores all backbone weights strictly.
        backbone = local_backbone(name)
        return backbone, backbone.embed_dim

    with verified_checkpoint(checkpoint, CHECKPOINT_SHA256) as source:
        with patch.object(encoder, "build_image_backbone", side_effect=build_backbone):
            planner = RigSievePlanner(config)
        return load_checkpoint(planner, source).cpu().float().eval().requires_grad_(False)


def reference_prediction(planner, views, ego_state):
    pooled_tokens = []
    with planner.token_proj.register_forward_pre_hook(lambda _module, inputs: pooled_tokens.append(inputs[0])):
        start = perf_counter()
        outputs = planner({**ego_state, **views})
        elapsed_ms = (perf_counter() - start) * 1000
    return pooled_tokens[0], outputs, elapsed_ms


@torch.inference_mode()
def run_smoke(planner, output):
    narrow, (image, intrinsics, pose) = synthetic_rig()
    wide_intrinsics = intrinsics.copy()
    wide_intrinsics[0, 0] = wide_intrinsics[1, 1] = 700.0
    cameras = {"narrow": narrow, "wide": (image, wide_intrinsics, pose)}
    ego_state = {
        "velocity": torch.tensor([[3.0, 0.0]], dtype=torch.float32),
        "acceleration": torch.zeros(1, 2, dtype=torch.float32),
        "command": torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
    }
    views, counts = planner.render(cameras)
    if counts != (1, 4):
        raise RuntimeError(f"The synthetic rig must exercise a camera with multiple views; got {counts}")

    start = perf_counter()
    original_cache = planner.cache_views(views, cameras.keys(), counts)
    cache_encode_ms = (perf_counter() - start) * 1000
    if original_cache.view_tokens.shape != (5, 256, 384) or not torch.isfinite(original_cache.view_tokens).all():
        raise RuntimeError("Expected five finite, unpooled LoRD view token tensors")

    cache_path = output / "camera_tokens.pt"
    torch.save({
        "view_tokens": original_cache.view_tokens,
        "camera_ids": original_cache.camera_ids,
        "view_counts": original_cache.view_counts,
    }, cache_path)
    cache = CameraTokenCache(**torch.load(cache_path, map_location="cpu", weights_only=True))
    if (cache.camera_ids, cache.view_counts) != (original_cache.camera_ids, original_cache.view_counts):
        raise RuntimeError("Camera metadata changed after saving and loading the cache")
    torch.testing.assert_close(cache.view_tokens, original_cache.view_tokens, rtol=0, atol=0)

    cases = {}
    for exclude in (None, *cameras):
        retained = {name: camera for name, camera in cameras.items() if name != exclude}
        reference_views, retained_counts = (views, counts) if exclude is None else planner.render(retained)
        for name, feature in views.items():
            groups = feature.split(counts, dim=1)
            retained_features = [group for camera_id, group in zip(cameras, groups) if camera_id != exclude]
            torch.testing.assert_close(torch.cat(retained_features, dim=1), reference_views[name], rtol=0, atol=0)
        expected_tokens, expected, reference_ms = reference_prediction(planner, reference_views, ego_state)

        # If either image-encoding stage runs on a cached prediction, fail the smoke test.
        with (
            patch.object(planner.hist_image_model, "forward_features", side_effect=AssertionError("Backbone called")),
            patch.object(planner.hist_tokenizer, "forward", side_effect=AssertionError("Tokenizer called")),
        ):
            start = perf_counter()
            actual = planner.predict_cached(cache, ego_state, exclude=exclude)
            cached_ms = (perf_counter() - start) * 1000

        pooled = cache.pool(exclude=exclude)
        # Replaying a subset independently changes the encoder's FP32 batch size.
        token_tolerance = dict(rtol=0, atol=0) if exclude is None else dict(rtol=1e-4, atol=2e-4)
        output_tolerance = dict(rtol=0, atol=0) if exclude is None else dict(rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(pooled, expected_tokens, **token_tolerance)
        expected_shapes = {"trajectory": (1, 8, 3), "proposals": (1, 64, 8, 3), "pdm_score": (1, 64)}
        for name, shape in expected_shapes.items():
            value = actual[name]
            if value.shape != shape or value.device.type != "cpu" or value.dtype != torch.float32:
                raise RuntimeError(f"Unexpected CPU FP32 {name}: {value.shape}, {value.device}, {value.dtype}")
            if not torch.isfinite(value).all():
                raise RuntimeError(f"Non-finite {name} from cached inference")
            torch.testing.assert_close(value, expected[name], **output_tolerance)

        best_proposal = actual["pdm_score"].argmax(dim=1)
        torch.testing.assert_close(best_proposal, expected["pdm_score"].argmax(dim=1))

        cases["all" if exclude is None else f"omit_{exclude}"] = {
            "retained_views": sum(retained_counts),
            "selected_proposal_index": best_proposal.item(),
            "reference_forward_ms": reference_ms,
            "cached_forward_ms": cached_ms,
            "pooled_tokens_max_abs_error": (pooled - expected_tokens).abs().max().item(),
            "trajectory_max_abs_error": (actual["trajectory"] - expected["trajectory"]).abs().max().item(),
            "pdm_score_max_abs_error": (actual["pdm_score"] - expected["pdm_score"]).abs().max().item(),
            "trajectory": actual["trajectory"][0].tolist(),
        }

    return {
        "device": "cpu",
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "input": "synthetic calibrated rig, batch 1",
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "trainable_parameters": sum(parameter.numel() for parameter in planner.parameters() if parameter.requires_grad),
        "virtual_views_by_camera": dict(zip(cache.camera_ids, cache.view_counts)),
        "cached_view_tokens_shape": list(cache.view_tokens.shape),
        "trajectory_shape": [1, 8, 3],
        "trajectory_interval_s": 0.5,
        "proposal_count": 64,
        "cache_encode_ms": cache_encode_ms,
        "cases": cases,
    }


def main():
    runs = Path(os.environ.get("LORD_RUNS", PROJECT_ROOT / "runs"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=runs / CHECKPOINT)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Missing published planner checkpoint: {args.checkpoint}")

    planner = load_cpu_planner(args.checkpoint)
    runs.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="rigsieve_cpu_smoke-", dir=runs))
    report = run_smoke(planner, output)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"CPU FP32, {report['trainable_parameters']} trainable parameters")
    print(f"View tokens: {report['cached_view_tokens_shape']}, cameras: {report['virtual_views_by_camera']}")
    for name, case in report["cases"].items():
        print(f"{name}: cached {case['cached_forward_ms']:.1f} ms, trajectory error {case['trajectory_max_abs_error']:.3g}")
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
