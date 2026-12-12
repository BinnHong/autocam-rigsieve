# Reproduce the CPU experiments

[Home](../README.md) · [한국어](reproduction.ko.md) · [Results](results.md) · [Licenses](../NOTICE.md)

Choose the smallest run that answers your question. All commands start at the root of a Git checkout. The inference workflow targets Linux with Bash and Python 3.10. No training or GPU is required.

| Task | What you need |
| --- | --- |
| Check the published aggregates | Python 3.10+ standard library |
| Redraw the figures | Python and Matplotlib |
| Run the full test suite | NumPy, SciPy, scikit-learn and CPU PyTorch |
| Check synthetic inference | Full environment, LoRD and DINOv2 source, planning checkpoint |
| Repeat the study | All of the above and nuScenes Mini |

## Check the results without model files

```bash
python -m unittest discover -s tests -p "test_results*.py"
```

These tests check the [published aggregates](../results/) and exercise the [summary code](../scripts/summarize_views.py) on synthetic inputs. They cannot confirm the underlying predictions without the original images and weights.

```bash
python -m pip install matplotlib
python scripts/plot_results.py
```

The script draws the pipeline and three result charts in `runs/figures/`. Use `--language both` for English and Korean, with a Hangul font such as Noto Sans CJK KR. To regenerate the tracked plots, add `--output docs/figures`. Font and Matplotlib versions can change the rendering.

## Environment and tests

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
python -m pip install -r requirements.txt
source scripts/env.sh
python -m unittest discover -s tests -v
```

The [environment script](../scripts/env.sh) sets import paths, the Torch Hub directory and four OpenMP threads. Source it again after activating the environment in a new shell. The tests run without external model source, weights or scene files.

## Synthetic inference

Review the [component terms](../NOTICE.md) before obtaining the external files. Keep both source trees at the revisions below. The experiment records the LoRD Git revision. It loads DINOv2 from the local directory below and stops if the source is missing.

```bash
git clone https://github.com/valeoai/lord.git external/lord
git -C external/lord checkout --detach a30f00f21bef3c4262b5d10b5f9fb02f7e3eab56

dino=7764ea0f912e53c92e82eb78a2a1631e92725fc8
hub="$TORCH_HOME/hub/facebookresearch_dinov2_$dino"
git clone https://github.com/facebookresearch/dinov2.git "$hub"
git -C "$hub" checkout --detach "$dino"
```

Obtain the **planning** checkpoint [`drivor_lord_s.ckpt`](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/drivor_lord_s.ckpt) from the [model publisher](https://huggingface.co/nsereyjol/lord). Save it locally as

```text
runs/planning/ke/drivor_lord_s/released/lightning_logs/version_0/checkpoints/last.ckpt
```

The loader checks SHA-256 `ec5152b131120e8c044e6721a11ecc70e9daeeb56f7d6033bd94d70faebe999f` before loading. This file contains both encoder and planner weights.

```bash
python experiments/camera_removal/smoke_rigsieve.py
```

Expect zero trainable parameters and five views from two synthetic cameras. The test compares direct inference against cached predictions for all views and each single-camera omission. Inspect `results.json` under the printed output directory.

### Optional encoder-only check

The full study needs only the combined checkpoint above. For an encoder shape test without weights, run `python experiments/camera_removal/smoke_lord.py --random-init` after installing the two source trees. For the separate pretrained encoder, pass `--checkpoint /path/to/planning_lord_s_pretrain.ckpt` instead. The loader verifies the [publisher’s SHA-256](https://huggingface.co/nsereyjol/lord/blob/998705ff8dd3f13a1f76f1b2bbc94d746edc092e/planning_lord_s_pretrain.ckpt) before reading the Lightning training configuration. Both tests use CPU by default.

## nuScenes Mini

Obtain [v1.0-mini](https://www.nuscenes.org/nuscenes) under the provider's terms. Place its metadata in `data/nuscenes-mini/v1.0-mini/` and images in `data/nuscenes-mini/samples/`. For a quick paired check of clean, corrupted and removed-camera predictions, run

```bash
python experiments/camera_removal/eval_nuscenes_oracle.py \
  --data data/nuscenes-mini --camera CAM_FRONT --yaw-deg 5 --samples 1
```

### Complete study

Start with fresh output directories. The [runner](../scripts/reproduce.sh) keeps intermediate results under `runs/`. The sweep and direct benchmarks encode real images and can take hours on CPU. The 100-frame view cache alone uses about 1.8 GiB of disk space. Run the following commands in order. Each line uses outputs from previous runs.

```bash
bash scripts/reproduce.sh sweep
bash scripts/reproduce.sh select
bash scripts/reproduce.sh paired
bash scripts/reproduce.sh restore
bash scripts/reproduce.sh prefixes
bash scripts/reproduce.sh reference
```

| Command | What to inspect |
| --- | --- |
| `sweep` | Two +5° reference runs and `runs/yaw_sweep/` with 100 frames × 4 cameras × 10 angles |
| `select` | `runs/view_selection/` with per-view caches, fixed manifests, paired holdout errors and timing |
| `paired` | Optional follow-up on all 40 evaluation frames, including `runs/paired/view_selection.json` |
| `restore` | `runs/restoration/` with worst-frame replay, single and paired additions, swaps and crossed scoring |
| `prefixes` | `runs/early_exit/` with `prefix_records.csv`, `policy_exit_metrics.csv` and `decision.json` |
| `reference` | `runs/omission/summary/` with policy metrics, rankings and `decision.json` |

To reproduce the separate camera-removal and pixel-masking comparisons, run `bash scripts/reproduce.sh cameras` after `sweep`. Its output is `runs/importance/`. It is independent of view selection.

### Timing the fixed lists

Use `paired` after `select` to repeat the comparison on the entire evaluation split. It requires the original images and locked view lists. The [benchmark](../experiments/view_selection/benchmark.py) writes a new directory, leaves the original ten-frame timing intact and checks each prediction against the token cache. A mismatch stops the run. The later restoration experiments do not depend on this follow-up.

To recompute the comparison from completed runs without running inference again, choose a fresh output file.

```bash
python scripts/summarize_views.py --paired runs/paired --output runs/comparison.json
```

Omit `--paired runs/paired` for the original run alone. The script checks complete frame pairs, warm-ups, repeats, view counts and agreement with the original per-frame errors. Compare its output with [view_selection.json](../results/view_selection.json). Keep the raw CSV files and environment records local because they contain sample identifiers.

### Comparing runs

The scripts verify checkpoint, split, manifest and cache identities. Keep the same inputs throughout a run. The reference run hashes the [protocol](../experiments/omission/protocol.md) and prefix files before prediction, checks them again before saving and verifies the decision table before scoring. If a hash differs, use the matching revision or rerun `reference` with fresh output. Compare aggregates with [reported results](results.md). Record CPU, thread settings and library versions when comparing time. The original runs used separate Python environments for inference and statistics. The requirements above combine them. Floating-point and timing differences across hosts are possible.

Keep `data/`, `external/`, `.cache/` and `runs/` local. The run summaries also contain scene-level files. Only the curated aggregate tables under [results/](../results/) are intended for sharing.
