# Can a reference from other scenes flag a path switch?

[한국어](protocol.ko.md) · [Results](../../docs/results.md)

This is the evaluation plan for an offline sensitivity test. We fixed the rule and comparison criteria before computing the reference predictions. We used the earlier view selection results to design this test.

## Primary test

- Use the first 30 of 47 views in the fixed-list-first order (O1) on the same ten nuScenes Mini scenes. Keep the inherited view lists fixed. They were compiled using the development scenes, so the scene exclusion below applies to the new reference only. Report the six development scenes and four previously examined historical scenes separately.
- For each eligible donor, pool its 17 omitted views elementwise by maximum. Take the coordinate-wise median across donors with **the same rig calibration**. Use only development frames, excluding the entire evaluated scene. No labels or candidate scores enter construction. Keep the historical split out of all donor pools.
- Compute the normal 30-view path and one extra DrivoR path after taking the elementwise maximum of the 30-view tokens and the reference. Use the current ego inputs for both. The extra path is a sensitivity probe only. Define risk as the larger of mean XY displacement divided by 0.30 m and final XY displacement divided by 0.50 m. These are the previous study's trajectory tolerances.
- If risk exceeds 1, use the real 47-view output. Otherwise use the unmodified 30-view output. Freeze decisions before joining full predictions and ground truth. This costs two planner calls when exiting and three on fallback. A mean budget of 36 allows a fallback fraction of at most 6/17. There is no fitted threshold.
- Reuse the offline cache, frozen CPU FP32 model and archived trajectories. This test measures view counts. Direct runtime benchmarking is separate. Stop if the input locks or the 30-view and 47-view replay checks fail.

## Criteria for investing more time

Both splits must separately meet the prior numerical limits of mean views ≤36, mean ΔFDE ≤0.20 m, relative mean FDE increase ≤10% and zero frames with ΔFDE >1 m, all relative to the same 47-view output. Also require the observed severe rate, overall false-stop rate and mean FDE to be no worse than an input-independent mixture of adjacent fixed prefixes with the same expected view count, with at least one strict improvement. Use the prior false-stop definition of mean path gap >0.30 m, endpoint gap >0.50 m or ΔFDE >0.20 m on an early exit. Report means, worst cases, scene counts, and uncertainty using whole scenes. An apparent pass would support only independent validation. Failure ends this route to adaptive inference on these data.

## Diagnostics fixed in advance

- Compare against fixed 30, 36 and 47, the endpoint stability rule and random use of 30/47 at the same fallback fraction. Separate changes in output geometry from changes in error against the recorded trajectory. Include the 30-view error cases caught and missed, useful changes lost on fallback, and the lower bound on the number of fallbacks needed to catch every severe case in risk order. That bound uses labels only in hindsight.
- Compare rankings by the probe, the 24→30 endpoint shift, the negative top-two score gap, and the negative score gap to the best rival whose endpoint is over 1 m away. Report event counts, AUROC and average precision for ΔFDE >1 m and for endpoint disagreement >1 m. Retain undefined metrics with a single class.
- Test diagnostic transfer on the other four frozen orders (geometry-first O2 and three seeded random O3 orders) at 30 views, and all five at 36. Use the same rule with the corresponding omitted views. Only O1 at 30 may qualify for continuation. These repeated measures provide stress tests on the same frames. No post-hoc order selection or threshold search.
- A separate diagnostic lead warrants consideration only if the probe beats the strongest of the three baseline AUROCs for endpoint disagreement on O1 at 30 in both splits and in a majority of the nine other comparisons in each split. Show uncertainty and event concentration even if it passes. This cannot qualify an inference policy.
