# Results and failure analysis

[Home](../README.md) · [한국어](results.ko.md) · [Reproduce the experiments](reproduction.md)

**The practical result is a measured CPU saving for a fixed view list.** We could reproduce how individual plans failed. We could not identify a reliable rule for deciding which views a new frame could afford to lose.

## Evaluation

We used the front, rear, front-left and front-right cameras on 100 frames from ten nuScenes Mini scenes with two calibration profiles. LoRD-S pooled 47 virtual views. DrivoR scored 64 candidate paths. All weights were frozen. The [planner inputs](../experiments/camera_removal/eval_nuscenes_oracle.py) included velocity and acceleration estimated from current and past poses. We set the driving command to UNKNOWN.

We measured XY distance to the recorded ego trajectory at eight half-second intervals. **ADE** averages those distances. **FDE** measures the last one, at four seconds. **ΔFDE** subtracts the baseline FDE on the same frame. Positive values mean worse error. A *severe* increase exceeds 1 m. Distance between two model outputs measures disagreement, which can occur even when the smaller model input helps.

We split by scene, stratified by calibration. Six scenes (60 frames) determined the fixed view lists. The other four (40 frames) were held out for that comparison. Subsequent diagnostics reused them. The `holdout` label in the [tables](../results/) therefore means a previously examined sample for those diagnostics.

## Does removing a miscalibrated camera help?

We perturbed one camera's yaw at a time by ±1°, ±3°, ±5°, ±10° or ±15°. Here the baseline keeps **all cameras on the same corrupted input**. Across 4,000 conditions, removing the known faulty camera changed mean FDE by **+0.065 m**. Restricting the analysis to 400 front-camera cases with at least 10° error gave **−0.904 m**.

A rule using max-pooling contribution and planner score gave +0.014 m. Score alone gave −0.082 m, with a scene-level 95% interval spanning zero. At ±10°, each of 800 conditions offered four possible removals. AUROC for a beneficial removal was 0.474 for pooling share, 0.491 for path movement after masking and 0.514 after removal. All three were close to chance.

## Why 36 of 47 views?

On the 60 development frames, a greedy selector with access to **all** tokens first tried 24 views. Mean relative token L2 error was 6.00%, above the [5% limit](../experiments/view_selection/oracle_config.json), even though mean FDE improved by 0.160 m. The planned fallback of 36 views achieved 1.86% and met both FDE limits. This development check used already encoded images.

For direct inference, we greedily minimized the mean relative L2 distance to the full pooled tokens across development frames for each calibration. We [compiled each list](../experiments/view_selection/compiler.py) once and froze it before evaluating the other four scenes. The selector uses the calibration at inference time. It does not inspect that frame’s tokens or future trajectory.

## How much time did a fixed list save?

| Direct comparison | Frames | 47 views | Fixed 36 | Change |
| --- | ---: | ---: | ---: | ---: |
| Original median CPU time | 10 | 9.389 s | 6.861 s | −26.9% |
| Original mean FDE | 10 | 5.989 m | 6.469 m | +0.479 m |
| Follow-up median CPU time | 40 | 9.524 s | 7.016 s | −26.3% |
| Follow-up mean ADE | 40 | 2.425 m | 2.377 m | −0.048 m |
| Follow-up mean FDE | 40 | 5.740 m | 5.652 m | −0.088 m |

The original ten frames are part of the 40. **After reviewing the initial results**, we timed the same locked lists on all 40 frames. This adds no new evaluation scenes. We computed changes before rounding.

The [benchmark](../experiments/view_selection/benchmark.py) measures list selection, reading and decoding four images, projection, encoding, pooling and planning. Model loading, frame lookup, prefetch and verification are outside the timer. Both runs used CPU FP32, batch size one, four PyTorch threads, three warm-ups per method and three measured passes with alternating order. Each arm reads the images even when using fewer views.

The follow-up ran on an AMD EPYC 9V74 host with a quota of four CPU cores. We prefetched the same four JPEGs before each pair. The earlier CPU model was unrecorded, so compare methods **within** each run. The follow-up checked the pooled tokens, selected candidate index and trajectory against cached inference for every call. Every selected index matched. The maximum absolute differences for both tokens and trajectories were zero.

The headline reduction compares the medians of 120 calls per method. Across the three passes the reductions were 27.3%, 27.9% and 24.0%. Comparing each frame’s two three-run medians, the 36-view list was faster on **40/40** frames. The median saving was 2.491 s (25.3%). Repeats do not add independent samples.

![Paired timing and sensitivity of mean endpoint error](figures/latency.png)

### How stable is the error result?

FDE improved on 24 frames and worsened on 16. The median change was −0.008 m. A **−5.755 m** improvement and a **+4.915 m** deterioration dominate the mean. Removing the largest improvement alone gives **+0.057 m**. Removing the largest deterioration alone gives −0.217 m. Leaving out one entire scene at a time gives means from −0.118 to −0.022 m. All 40 frames remain in the primary comparison.

The [95% scene-bootstrap interval](../results/policies.csv) for mean ΔFDE was −0.218 to −0.002 m. Its upper end is just below zero. All 4,000 resamples draw from only four scenes and keep the most improved frame together with its scene. The single-frame sensitivity check asks a different question. This small sample cannot establish how a new calibration or scene would perform.

### What else works at 36 views?

| Selection method | Relative token L2 | Mean ADE | Mean FDE |
| --- | ---: | ---: | ---: |
| Fixed Token-L2 | 2.92% | 2.377 m | 5.652 m |
| Winner count | 2.87% | 2.378 m | 5.656 m |
| Near-maximum coverage | 2.87% | 2.378 m | 5.656 m |
| Uniform | 14.91% | 2.418 m | 5.727 m |
| Geometry | 9.51% | **2.329 m** | 5.746 m |
| Random, five seeds | 10.94% | 2.527 m | 5.995 m |
| Per-frame Token-L2 oracle | **1.25%** | 2.459 m | 5.827 m |

These [cached comparisons](../results/view_selection.json) use the same 40 frames. We average random seeds within each frame. Winner count and coverage chose identical sets on all 40. The fixed Token-L2 list gained just 0.004 m in mean FDE over winner count, while geometry achieved the lowest ADE. Even the oracle, which needs all 47 views encoded to select its subset, had higher FDE than the full run. Closer pooled tokens did not reliably identify the best path.

## When did DrivoR switch paths?

The winning candidate index changed on **3 of 40** evaluation frames. Two changes improved FDE and one made it worse. On the other 37 frames, the path at the same index could shift. The largest absolute FDE change in that group was 0.087 m.

We [tested every switch](../experiments/restoration/trace_check.py) by varying the two inputs separately. Starting with the 47-view prediction, we changed either the generated candidates or the tokens used to score them. The last four columns count which change reproduced the 36-view winner.

| Split | Switches | Candidates only | Scoring only | Either alone | Neither alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 9/60 | 1 | 5 | 0 | 3 |
| Earlier holdout | 3/40 | 1 | 1 | 0 | 1 |

[Switch counts](../results/switches.csv) describe already observed cases. Matching the winner’s index does not guarantee an identical trajectory.

## What caused the largest error?

On the worst frame, ΔFDE reached **+4.915 m**. Direct and cached predictions agreed. Rechecking all 509 interventions one at a time also reproduced every batched winner. Forcing the winning candidate index from the full run on the regenerated 36-view candidates reduced the increase to **+0.010 m**. Changing candidate paths reproduced the switch. In both severe development cases, changing only the tokens used for scoring also changed the winner.

![Best single restoration recovered 0.030 m, best pair 4.920 m and swaps ranged from −3.790 to +5.045 m](figures/restoration.png)

Recovery here means FDE before the intervention minus FDE afterwards. The best of 11 individual restorations recovered only 0.030 m. The best of 55 pairs recovered 4.920 m. These are hindsight results for one frame. On both severe development cases, a single well-chosen view recovered at least half the loss. We therefore cannot assume that every failure requires a pair of views.

The pooling margin is the gap between the largest and second-largest value at each coordinate. Dropping both can hide a larger loss. For severe increases across 36-view subsets, removed margin fraction ranked risk better than relative token L2 on development (AUROC 0.726 vs 0.617, 599 frame–subset pairs) and the earlier holdout (0.648 vs 0.556, 400 pairs). Yet within a frame, correlations with the gain from restoring one view were near zero. Scene-averaged Spearman correlations were +0.022 for winner count, +0.001 for L2 recovery and −0.002 for margin.

## Can we stop early?

Incremental and one-shot max pooling matched in all **3,500** combinations of 100 frames, five orders and seven budgets. A stable prefix still misled the planner. On one frame, moving from 24 to 30 views shifted the endpoint by only 0.013 m, yet stopping there raised FDE by 2.318 m.

![Development results for five stopping rules. The two observable rules below 36 views each missed a severe error.](figures/early-exit.png)

The hindsight oracle can inspect later outputs. The [cross-scene test](../experiments/omission/protocol.md) instead used omitted-view tokens from other development scenes to check whether a 30-view path would move. A warning triggered full processing.

| Sample | Fallbacks | Mean views | Mean FDE | Equal-budget mixture¹ | Severe increases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 9/60 | 32.55 | 5.963 m | 5.957 m | 1 |
| Earlier holdout | 9/40 | 33.825 | 5.688 m | 5.635 m | 0 |

¹ Expected FDE when choosing between 30 and 36 views independently of the frame, at the same mean view count.

The test caught two of three severe development cases. The missed **+3.287 m** case ranked 30th by risk. Covering it with a single threshold would require at least 38.5 views on average, above the target of 36. The other split had no severe cases even at fixed 30. The reference required 2.15 planner calls per development frame. We did not benchmark adaptive latency.

For endpoint disagreement over 1 m, reference AUROC beat the best comparison on development (0.760 vs 0.621) and fell behind on the earlier holdout (0.676 vs 0.793). Both scene-bootstrap intervals for the difference include zero. This evidence supports ending threshold tuning on these scenes. Any new claim needs independent scenes and direct timing.

## Aggregate files

[View selection and timing](../results/view_selection.json) · [Measurements](../results/metrics.csv) · [Policy comparisons](../results/policies.csv) · [Matched controls](../results/decision.json) · [Rankings](../results/rankings.csv) · [Scene bootstrap](../results/uncertainty.csv) · [Candidate diagnostics](../results/mechanism.csv)

Counts refer to the unit in each row. Repeated conditions share frames. `NA` means a metric was undefined. The [protocol](../experiments/omission/protocol.md) defines the orders, signals and false stops.
