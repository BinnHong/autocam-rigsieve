# Licensing and attribution

[Home](README.md) · [한국어](NOTICE.ko.md) · [Reproduction](docs/reproduction.md)

## Distribution scope

This repository contains experiment code, documentation, aggregate measurements and charts drawn from those measurements. **No general open-source license is granted for original AutoCam-RigSieve material.** Obtain permission from the rights holders for reuse that requires it. The license text in `LICENSES/` applies to the corresponding upstream material. Its terms remain in effect.

The source trees of external projects, pretrained weights, nuScenes data, scene identifiers, calibrations, per-frame predictions, view lists and token caches are excluded. Do not bundle local experiment directories with a shared checkout.

## Adapted code

LoRD. Copyright 2026 Valeo Comfort and Driving Assistance - valeo.ai.

The following adaptations are marked in their source files. Preserve the applicable notices, modification statements and [Apache License 2.0](LICENSES/Apache-2.0.txt) when redistributing them. See the [original license](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/LICENSE), [notice and disclaimer](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/NOTICE.md) and [component inventory](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/licenses/README.md) at the revision used in this study.

| Local component | LoRD source | Modification |
| --- | --- | --- |
| [`RigSievePlanner`](src/rigsieve.py) | [`encoder.py`](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/planning/nav123d/lord_agents/encoder.py) | Expose pre-pooling view tokens and accept cached features. |
| [`camera_ray_layout`](experiments/camera_removal/eval_nuscenes_yaw_sweep.py) | [`views.py`](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/lord/views.py) | Reuse the virtual camera layout for yaw perturbations. |
| [`render_selected`](experiments/view_selection/benchmark.py) | [`views.py`](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/lord/views.py) | Reproject just the selected tiles. |
| [`score_fixed`](experiments/restoration/run.py) | [`drivor.py`](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/planning/nav123d/lord_agents/drivor.py) | Rescore a supplied set of candidate trajectories. |

The upstream inventory lists the included DrivoR decoder and the [DINOv2 code](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/LICENSE) under Apache-2.0. The NVIDIA-derived Lift, Splat, Shoot implementation in LoRD's `lord/models/lss_bev.py` has [separate non-commercial research and evaluation terms](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/licenses/NVIDIA-LSS.txt). This repository omits that implementation. External libraries retain their respective licenses. Upstream materials are provided as is, without warranty.

## Weights and dataset

| Separately obtained item | Terms to check |
| --- | --- |
| [LoRD-S + DrivoR](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/drivor_lord_s.ckpt) and the [optional standalone encoder](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/planning_lord_s_pretrain.ckpt) | The [model card](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/README.md) specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for the planning weights. |
| [nuScenes Mini](https://www.nuscenes.org/nuscenes), Motional | [Provider terms](https://nuscenes.org/terms-of-use) and the [LoRD dataset notice](https://github.com/valeoai/lord/blob/a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56/licenses/README.md#f-datasets) identify CC BY-NC-SA 4.0 and additional nuScenes conditions. |

For material covered by CC BY-NC-SA 4.0, give attribution, link the license, identify modifications, restrict use to non-commercial purposes and apply the required share-alike terms when sharing adaptations. Check the provider's current terms and obtain separate rights before commercial use. Sharing this code does not confer rights to the underlying assets.

## Results derived from nuScenes

The [nuScenes Dataset Terms](https://nuscenes.org/terms-of-use) cover derived data, including tables and charts. We used Motional's [nuScenes Mini](https://www.nuscenes.org/nuscenes) to evaluate predicted trajectories against recorded ego motion. We aggregated errors and other measurements across frames and plotted the results. The repository contains no source images or recorded trajectories.

When sharing these derived data, credit nuScenes and Motional, link the [Dataset Terms](https://nuscenes.org/terms-of-use) and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and describe your changes. Use the data for non-commercial purposes and keep the same license on shared adaptations. The reservation of rights for original project material does not restrict rights granted under the dataset license.

Check source metadata for third-party exceptions. Do not imply Motional's endorsement or affiliation. For questions about other uses, contact [nuScenes@motional.com](mailto:nuScenes@motional.com).

## Research credits

AutoCam-RigSieve is an independent experiment. References to model and dataset providers identify the sources and imply no endorsement.

- N. Sereyjol-Garros et al., [Lord of the Rigs: One Tokenizer to Drive Them All](https://arxiv.org/abs/2612.09726), 2026.
- Valeo.ai, [DrivoR](https://github.com/valeoai/DrivoR).
- H. Caesar et al., [nuScenes: A Multimodal Dataset for Autonomous Driving](https://arxiv.org/abs/1903.11027), CVPR 2020.
