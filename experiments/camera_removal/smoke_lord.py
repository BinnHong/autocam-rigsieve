"""Check the planning LoRD-S encoder on one synthetic frame from two rig sizes."""

import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = Path("planning_lord_s_pretrain/checkpoints/last.ckpt")
PRETRAIN_SHA256 = "bb2c964c5d2b43c6adc00399a791922eea6f354e2d068f15d22f3bdc5d4914af"
EXPECTED_SHAPE = (1, 256, 384)
TILING_FOCAL = 900.0
TILE_PATCHES = (16, 32)
DINOV2_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def synthetic_rig():
    import numpy as np

    height, width = 224, 448
    rows, cols = np.indices((height, width))
    checkerboard = ((rows // 28 + cols // 28) % 2 * 128 + 64).astype(np.uint8)
    image = np.repeat(checkerboard[..., None], 3, axis=2)
    intrinsics = np.array(
        [[900.0, 0.0, width / 2], [0.0, 900.0, height / 2], [0.0, 0.0, 1.0]]
    )
    # Camera right/down/forward maps to ego right/down/forward (ego axes are forward/left/up).
    camera_to_ego = np.array(
        [
            [0.0, 0.0, 1.0, 1.5],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    second_pose = camera_to_ego.copy()
    second_pose[1, 3] = 0.5
    return [(image, intrinsics, camera_to_ego), (255 - image, intrinsics, second_pose)]


def default_checkpoint():
    return Path(os.environ.get("LORD_RUNS", PROJECT_ROOT / "runs")) / CHECKPOINT_PATH


@contextmanager
def verified_checkpoint(path, expected):
    """Hash the published file and pass the same open handle to the loader."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checkpoint SHA-256 mismatch. Expected {expected}")
        source.seek(0)
        yield source


def local_backbone(name):
    """Use only a local DINOv2 checkout, with weights supplied by the checkpoint."""
    import torch

    home = Path(os.environ.get("TORCH_HOME", PROJECT_ROOT / ".cache/torch"))
    directory = home / "hub" / DINOV2_REPO.replace("/", "_").replace(":", "_")
    if not (directory / "hubconf.py").is_file():
        raise FileNotFoundError(f"Missing DINOv2 source at {directory}. See docs/reproduction.md")
    return torch.hub.load(str(directory), name, source="local", pretrained=False)


def load_encoder(checkpoint, device):
    import torch
    from lord.models.tokenizer import Tokenizer

    backbone = local_backbone("dinov2_vits14")
    tokenizer = Tokenizer(
        num_tokens=EXPECTED_SHAPE[1],
        token_dim=EXPECTED_SHAPE[2],
        vit_dim=backbone.embed_dim,
        num_heads=1,
        pooling_method="max",
    )
    if checkpoint is not None:
        # This specific Lightning file also contains serialized training configuration.
        with verified_checkpoint(checkpoint, PRETRAIN_SHA256) as source:
            state = torch.load(source, map_location="cpu", weights_only=False)["state_dict"]
        for prefix, module in (("image_model.", backbone), ("tokenizer.", tokenizer)):
            module.load_state_dict({key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)})

    backbone.to(device).eval().requires_grad_(False)
    tokenizer.to(device).eval().requires_grad_(False)
    return backbone, tokenizer


def encode_rig(backbone, tokenizer, cameras, device):
    import torch
    from lord.views import rig_views

    with torch.no_grad():
        views, _ = rig_views(cameras, tiling_focal=TILING_FOCAL, tile_patches=TILE_PATCHES, normalize=False)
        images = views["image"].to(device)
        rays = views["cam_emb"].to(device)
        features = backbone.forward_features(images)["x_norm_patchtokens"]
        tokens = tokenizer(features, rays, merge_views=len(images))
        if tuple(tokens.shape) != EXPECTED_SHAPE or not torch.isfinite(tokens).all().item():
            raise RuntimeError(f"Invalid planning tokens for {len(cameras)} camera(s): {tuple(tokens.shape)}")
    return tokens, len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path, help="path to the published planning_lord_s_pretrain.ckpt")
    weights.add_argument("--random-init", action="store_true", help="check the model shape without pretrained weights")
    args = parser.parse_args()
    checkpoint = None if args.random_init else args.checkpoint or default_checkpoint()
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(f"LoRD-S planning checkpoint missing: {checkpoint}")

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(status=1, message="NVIDIA CUDA GPU unavailable. Try --device cpu.\n")

    torch.manual_seed(0)
    device = torch.device(args.device)
    backbone, tokenizer = load_encoder(checkpoint, device)
    print(f"Device: {device}, checkpoint: {checkpoint}" if checkpoint else f"Device: {device}, random weights")
    cameras = synthetic_rig()
    for camera_count in (1, 2):
        started = perf_counter()
        tokens, view_count = encode_rig(backbone, tokenizer, cameras[:camera_count], device)
        elapsed_ms = (perf_counter() - started) * 1_000
        print(
            f"{camera_count} camera(s), {view_count} virtual view(s): "
            f"{tuple(tokens.shape)}, {tokens.dtype}, {elapsed_ms:.1f} ms"
        )


if __name__ == "__main__":
    main()
