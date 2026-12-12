"""Offline scoring of decisions frozen by probe.py. No model or token access."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from early_exit.evaluate import evaluate_exits, gate_tradeoff, geom, matched_mix, measures
from run_paths import prefix_input, verify_reference_inputs


KEYS = ["sample_token", "order_id", "k"]
SIGNALS = ["risk", "path_change_end_m", "negative_score_gap", "negative_rival_gap"]
TARGETS = ["severe_degradation", "large_endpoint_disagreement"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_experiment(root, run):
    audit = json.loads((run / "audit.json").read_text())
    verify_reference_inputs(root, Path(__file__).with_name("protocol.md"), audit)
    if audit.get("decisions_sha256") != digest(run / "decisions.csv"):
        raise ValueError("The decision table changed after prediction. Repeat the reference run.")
    decisions = pd.read_csv(run / "decisions.csv")
    np.testing.assert_allclose(decisions.risk, np.maximum(decisions.probe_mean_m / 0.30,
                                                         decisions.probe_end_m / 0.50))
    assert (decisions.fallback == (decisions.risk > 1)).all()
    table = pd.read_csv(prefix_input(root, "prefix_eval.csv"))
    assert len(table) == 3500 and not table.duplicated(KEYS).any()
    with np.load(prefix_input(root, "candidates.npz")) as z:
        paths, scores, proposals = z["selected_paths"], z["scores"], z["proposals"]
    gt = json.loads(prefix_input(root, "offline_ground_truth.json").read_text())
    ids = table.record_id.to_numpy()
    target = np.array([gt[token] for token in table.sample_token])
    ref_index = table.query('order_id == "O1" and k == 47').set_index("sample_token").record_id
    full = paths[table.sample_token.map(ref_index).to_numpy()]
    errors = geom(paths[ids], target)
    full_errors = geom(full, target)
    gap = geom(paths[ids], full)
    delta = errors[:, -1] - full_errors[:, -1]
    for name, values in {
        "ade": errors.mean(axis=1), "fde": errors[:, -1], "full_fde": full_errors[:, -1],
        "delta_ade": (errors - full_errors).mean(axis=1), "delta_fde": delta,
        "trajectory_end_gap": gap[:, -1], "trajectory_mean_gap": gap.mean(axis=1),
        "top2_score_gap": np.sort(scores[ids], axis=1)[:, -1] - np.sort(scores[ids], axis=1)[:, -2],
    }.items():
        np.testing.assert_allclose(table[name], values, atol=1e-6, rtol=1e-5)
    assert (table.severe_degradation == (delta > 1)).all()
    assert (table.large_endpoint_disagreement == (gap[:, -1] > 1)).all()
    valid = (gap.mean(axis=1) <= .30) & (gap[:, -1] <= .50) & (delta <= .20)
    assert (table.acceptable == valid).all()
    samples = table.query("k in (30, 36)").merge(decisions, on=KEYS, validate="one_to_one")
    assert len(samples) == len(decisions) == 1000
    development = table.query('split == "dev"').groupby("rig_id").scene.unique()
    for row in samples.itertuples():
        expected = set(development[row.rig_id]) - {row.scene}
        assert set(row.donor_scenes.split(";")) == expected
    i = samples.record_id.to_numpy()
    endpoints = geom(proposals[i, :, -1], paths[i, None, -1])
    rival = np.where(endpoints > 1, scores[i], -np.inf).max(axis=1)
    samples["negative_score_gap"] = -samples.top2_score_gap
    samples["negative_rival_gap"] = rival - scores[i].max(axis=1)
    assert np.isfinite(samples[SIGNALS]).all().all()
    return table, samples


def rankings(samples):
    results = []
    for (split, order, k), group in samples.groupby(["split", "order_id", "k"]):
        for event in TARGETS:
            labels = group[event]
            for signal in SIGNALS:
                scores = group[signal]
                defined = labels.nunique() == 2
                results.append({
                    "split": split, "order_id": order, "k": k, "event": event,
                    "signal": signal, "n": len(group), "positives": int(labels.sum()),
                    "positive_scenes": group.loc[labels, "scene"].nunique(),
                    "auroc": roc_auc_score(labels, scores) if defined else None,
                    "average_precision": average_precision_score(labels, scores) if defined else None,
                })
    return pd.DataFrame(results)


def diagnostic_test(results, split):
    ranks = results.query('split == @split and event == "large_endpoint_disagreement"')
    scores = ranks.pivot(index=["order_id", "k"], columns="signal", values="auroc")
    best = scores[SIGNALS[1:]].max(axis=1)
    wins = scores.risk > best
    primary = bool(wins.loc["O1", 30])
    others = int(wins.sum()) - int(primary)
    return {"primary_win": primary, "stress_wins": others, "stress_total": len(wins) - 1,
            "qualifies": primary and others >= 5}


def assess_split(table, sample, rule_a, cfg):
    split = sample.split.iloc[0]
    keys = [(token, "O1") for token in sample.sample_token]
    offline = {(r["sample_token"], r["order_id"], r["k"]): r
               for r in table.query('order_id == "O1" and k >= 24').to_dict("records")}
    rows = []
    for mode in ("fixed30", "fixed36", "fixed47", "rule_A", "probe"):
        if mode == "probe":
            stops = dict(zip(keys, np.where(sample.fallback, 47, 30).tolist()))
        elif mode == "rule_A":
            stops = {key: int(rule_a[key[0]]) for key in keys}
        else:
            stops = {key: int(mode[5:]) for key in keys}
        frames = evaluate_exits(stops, offline)
        for frame in frames:
            if mode == "probe":
                frame["calls"] = 2 + int(frame["k"] == 47)
            elif mode.startswith("fixed"):
                frame["calls"] = 1
        summary = measures(frames, cfg)
        rows.append({"split": split, "policy": mode, **summary})

    policy = rows[-1]
    budget = policy["mean_views"]
    adjacent = matched_mix(budget, keys, offline, cfg)
    two_stage = matched_mix(budget, keys, offline, {**cfg, "K_run": [30, 47]})
    tests = {"budget": budget <= 36, "mean_delta": policy["mean_delta_fde"] <= .20,
             "relative": policy["relative_mean_fde_increase"] <= .10,
             "no_severe": policy["severe_count"] == 0,
             "adjacent_control": gate_tradeoff(policy, adjacent)}
    fallback = sample.fallback.astype(bool)
    severe = sample.severe_degradation
    ranks = sample.risk.rank(ascending=False, method="max")
    # Equal risks cannot be separated by a single threshold.
    required = int(ranks[severe].max()) if severe.any() else 0
    decision = {
        "criteria": tests, "qualifies": all(tests.values()),
        "adjacent": adjacent, "random_30_47": two_stage,
        "fallbacks": int(fallback.sum()), "max_fallbacks": len(sample) * 6 // 17,
        "fallback_on_acceptable": int((fallback & sample.acceptable).sum()),
        "fallback_on_better_fde": int((fallback & (sample.delta_fde < 0)).sum()),
        "fallback_on_better_by_over_1m": int((fallback & (sample.delta_fde < -1)).sum()),
        "severe_caught": int((severe & fallback).sum()),
        "severe_missed": int((severe & ~fallback).sum()),
        "rank_fallbacks_for_all_severe": required if severe.any() else None,
        "rank_mean_views_for_all_severe": 30 + 17 * required / len(sample) if severe.any() else None,
        "mean_change_vs_fixed30": policy["mean_fde"] - rows[0]["mean_fde"],
    }
    return rows, decision


def main(root, run, report):
    table, samples = load_experiment(root, run)
    cfg = json.loads((root / "config.yaml").read_text())
    previous = pd.read_csv(prefix_input(root, "policy_exit_frames.csv"))
    rule_a = previous.query('policy == "A"').set_index("sample_token").k
    results = rankings(samples)
    primary = samples.query('order_id == "O1" and k == 30').copy()
    primary["rank"] = primary.groupby("split").risk.rank(ascending=False, method="max").astype(int)
    primary["views"] = 30 + 17 * primary.fallback
    primary["retained_delta"] = primary.delta_fde * (1 - primary.fallback)
    primary["false_stop"] = ~primary.acceptable & (primary.fallback == 0)
    summaries, gates = [], {}
    for split, group in primary.groupby("split"):
        rows, criteria = assess_split(table, group, rule_a, cfg)
        summaries.extend(rows)
        gates[split] = {**criteria, "diagnostic": diagnostic_test(results, split)}
    assert sorted(gates) == ["dev", "holdout"]
    outcome = {"splits": gates,
               "inference": all(r["qualifies"] for r in gates.values()),
               "diagnostic": all(r["diagnostic"]["qualifies"] for r in gates.values())}
    report.mkdir(parents=True, exist_ok=True)
    primary.to_csv(run / "primary.csv", index=False)
    samples.to_csv(run / "joined.csv", index=False)
    frames = primary.groupby(["split", "scene"]).agg(
        frames=("views", "size"), fallback=("fallback", "sum"), mean_views=("views", "mean"),
        initial_severe=("severe_degradation", "sum"), missed=("retained_delta", lambda x: (x > 1).sum()),
        false_stop=("false_stop", "sum"), mean_delta_fde=("retained_delta", "mean"),
        maximum_delta_fde=("retained_delta", "max"))
    frames.to_csv(report / "scenes.csv")
    results.to_csv(report / "rankings.csv", index=False, na_rep="NA")
    pd.DataFrame(summaries).drop(columns="exit_counts").to_csv(report / "policies.csv", index=False)
    (report / "decision.json").write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefixes", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    main(args.prefixes, args.run, args.report)
