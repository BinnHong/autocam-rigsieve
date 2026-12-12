"""Reuse pre-pooling LoRD tokens with the upstream DrivoR decoder."""
# RigSievePlanner exposes per-view tokens and accepts pre-pooled features from LoRDEncoder.
# LoRD. Copyright 2026 Valeo Comfort and Driving Assistance - valeo.ai.
# Adapted under Apache-2.0. See NOTICE.md and LICENSES/Apache-2.0.txt.

from dataclasses import dataclass

import torch
from lord.views import rig_views
from lord_agents.drivor import DrivoRLoRD


@dataclass(frozen=True)
class CameraTokenCache:
    camera_ids: tuple[str, ...]
    view_counts: tuple[int, ...]
    view_tokens: torch.Tensor

    def __post_init__(self):
        if not self.camera_ids or len(set(self.camera_ids)) != len(self.camera_ids):
            raise ValueError("Camera IDs must be non-empty and unique")
        if len(self.view_counts) != len(self.camera_ids) or any(count < 1 for count in self.view_counts):
            raise ValueError("Each camera must have at least one virtual view")
        if self.view_tokens.ndim != 3 or self.view_tokens.shape[0] != sum(self.view_counts):
            raise ValueError("View tokens must be [views, tokens, channels] and match the view counts")

    def pool(self, exclude: str | None = None) -> torch.Tensor:
        """Max-pool across the virtual views of all retained physical cameras."""
        if exclude is None:
            return self.view_tokens.amax(dim=0, keepdim=True)

        camera_index = self.camera_ids.index(exclude)
        groups = self.view_tokens.split(self.view_counts)
        retained = groups[:camera_index] + groups[camera_index + 1:]
        if not retained:
            raise ValueError("At least one camera must be retained")
        return torch.cat(retained).amax(dim=0, keepdim=True)


class RigSievePlanner(DrivoRLoRD):
    """DrivoR with a second entry point for one frame's cached LoRD tokens."""

    def render(self, cameras):
        """Prepare the normalized virtual views in the mapping's camera order."""
        views, counts = rig_views(
            list(cameras.values()), self._config.tiling_focal, self._config.tile_patches,
            normalize=True,
        )
        return {name: value.unsqueeze(0) for name, value in views.items()}, tuple(counts)

    @torch.inference_mode()
    def cache_views(self, views, camera_ids, view_counts) -> CameraTokenCache:
        images, rays = views["image"], views["cam_emb"]
        if images.shape[0] != 1 or rays.shape[:2] != images.shape[:2]:
            raise ValueError("Camera token caching requires matching image and ray inputs for batch size 1")
        patches = self.hist_image_model.forward_features(images[0])["x_norm_patchtokens"]
        tokens = self.hist_tokenizer(patches, rays[0], merge_views=-1)
        return CameraTokenCache(tuple(camera_ids), tuple(view_counts), tokens)

    def encode(self, image, cam_emb):
        # DrivoR.forward calls encode before the decoder. The cached entry point
        # supplies pooled tokens here and uses the same projection and scorer.
        if cam_emb is None:
            return self.token_proj(image)
        return super().encode(image, cam_emb)

    @torch.inference_mode()
    def predict_pooled(self, pooled, ego_state):
        return self({**ego_state, "image": pooled, "cam_emb": None})

    @torch.inference_mode()
    def predict_cached(self, cache: CameraTokenCache, ego_state, exclude: str | None = None):
        return self.predict_pooled(cache.pool(exclude=exclude), ego_state)
