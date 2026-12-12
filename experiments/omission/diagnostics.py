"""Scene-resampled uncertainty and post-hoc explanations for the locked O1/30 run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import SIGNALS, TARGETS


def scene_intervals(group, cfg):
    """Calculate tied-rank AUROC from positive/negative pairs weighted by scene draws."""
    scenes, ids = np.unique(group.scene, return_inverse=True)
    one_hot = np.eye(len(scenes))[ids]
    rng = np.random.default_rng(cfg["seed"])
    draws = rng.integers(0, len(scenes), size=(cfg["n"], len(scenes)))
    weights = np.eye(len(scenes))[draws].sum(axis=1) @ one_hot.T
    rows = []

    def interval(metric, values):
        valid = values[np.isfinite(values)]
        lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (None, None)
        rows.append({"split": group.split.iloc[0], "metric": metric, "draws": len(values),
                     "valid": len(valid), "lo": lo, "hi": hi})

    change = (group.retained_delta - group.delta_fde).to_numpy()
    interval("fde_change_vs_fixed30", weights @ change / weights.sum(axis=1))
    for target in TARGETS:
        labels = group[target].to_numpy()
        pos = weights[:, labels]
        neg = weights[:, ~labels]
        pairs = pos.sum(axis=1) * neg.sum(axis=1)
        auc = []
        for feature in SIGNALS:
            scores = group[feature].to_numpy()
            differences = scores[labels, None] - scores[None, ~labels]
            credit = (differences > 0) + .5 * (differences == 0)
            wins = ((pos @ credit) * neg).sum(axis=1)
            estimate = np.divide(wins, pairs, where=pairs > 0, out=np.full(len(wins), np.nan))
            interval(f"{target}_{feature}", estimate)
            auc.append(estimate)
        interval(f"{target}_difference_vs_best", auc[0] - np.max(auc[1:], axis=0))
    return rows


def main(run, report, prefixes):
    cfg = json.loads((prefixes / "config.yaml").read_text())
    primary = pd.read_csv(run / "primary.csv")
    crossed = pd.read_csv(run / "crossed.csv")
    joined = primary.merge(crossed, on=["split", "scene", "sample_token"], validate="one_to_one")
    assert len(joined) == 100
    np.testing.assert_allclose(joined.paths30_scores30_delta_m, joined.delta_fde, atol=1e-6)
    np.testing.assert_allclose(joined.paths47_scores47_delta_m, 0, atol=1e-6)
    assert (joined.paths30_scores30_slot == joined.selected_slot).all()
    assert (joined.paths47_scores47_slot == joined.full_choice).all()
    intervals = []
    for _, group in joined.groupby("split"):
        intervals.extend(scene_intervals(group, cfg["bootstrap"]))
    pd.DataFrame(intervals).to_csv(report / "uncertainty.csv", index=False, na_rep="NA")

    # Publish only summaries. Keep frame identifiers, paths and raw model inputs local.
    failures = joined.loc[joined.severe_degradation].sort_values("rank")
    columns = ["scene", "rank", "fallback", "path_change_end_m", "probe_end_m", "trajectory_end_gap",
               "near_candidates", "min_endpoint_gap_m", "forced_slot_delta_m", "donor_triggers",
               "donors", "paths30_scores30_slot", "paths30_scores30_delta_m", "paths30_scores47_slot",
               "paths30_scores47_delta_m", "paths47_scores30_slot", "paths47_scores30_delta_m",
               "paths47_scores47_slot"]
    failures[columns].to_csv(report / "cases.csv", index=False)
    joined["changed_slot"] = joined.selected_slot != joined.full_choice
    joined["same_slot_far"] = ~joined.changed_slot & joined.large_endpoint_disagreement
    joined["no_near"] = joined.near_candidates == 0
    joined["any_trigger"] = joined.donor_triggers > 0
    joined["all_trigger"] = joined.donor_triggers == joined.donors
    summary = joined.groupby("split").agg(
        frames=("scene", "size"), slot_changes=("changed_slot", "sum"),
        same_slot_end_gap_over_1m=("same_slot_far", "sum"), no_near=("no_near", "sum"),
        donor_tests=("donors", "sum"), any_trigger=("any_trigger", "sum"),
        all_trigger=("all_trigger", "sum"))
    summary.to_csv(report / "mechanism.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--prefixes", type=Path, required=True)
    args = parser.parse_args()
    main(args.run, args.report, args.prefixes)
