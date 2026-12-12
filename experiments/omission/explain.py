"""Post-hoc mechanism checks. Does not change or select any decision rule."""
import argparse
from pathlib import Path

import numpy as np
import torch

from extract import save_json, write_csv
from oracle import trajectory_metrics
from restoration.run import csv_rows, load_json, pool, score_fixed
from probe import cpu_planner, inputs, probe
from run_paths import prefix_input


@torch.inference_mode()
def main(runs, run):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    prefixes, frames, orders, views, ego = inputs(runs)
    planner = cpu_planner()
    truth = load_json(prefix_input(prefixes, "offline_ground_truth.json"))
    records = csv_rows(prefix_input(prefixes, "prefix_records.csv"))
    index = {(r["sample_token"], int(r["k"])): int(r["record_id"])
             for r in records if r["order_id"] == "O1"}
    with np.load(prefix_input(prefixes, "candidates.npz")) as archive:
        paths = archive["selected_paths"]
        scores = archive["scores"]
        candidates = archive["proposals"]
    suffix = {f["sample_token"]: pool(views[f["sample_token"]], orders[f["rig_id"], "O1"][30:])
              for f in frames if f["split"] == "dev"}
    rows = []
    max_error = 0.
    for frame in frames:
        token = frame["sample_token"]
        order = orders[frame["rig_id"], "O1"]
        context = {k: pool(views[token], order[:k]) for k in (30, 47)}
        target = np.asarray(truth[token])
        reference = paths[index[token, 47]]
        full_fde = trajectory_metrics(reference, target)[1]
        current = paths[index[token, 30]]
        summary = {"sample_token": token, "split": frame["split"], "scene": frame["scene"]}
        for k in (30, 47):
            i = index[token, k]
            for context_k in (30, 47):
                rescored = score_fixed(planner, context[context_k], candidates[i], ego[token])
                if k == context_k:
                    assert int(rescored.argmax()) == int(scores[i].argmax())
                    np.testing.assert_allclose(rescored, scores[i], atol=1e-5, rtol=1e-4)
                    max_error = max(max_error, float(np.max(np.abs(rescored - scores[i]))))
                selected = int(rescored.argmax())
                fde = trajectory_metrics(candidates[i, selected], target)[1]
                case = f"paths{k}_scores{context_k}"
                summary[case + "_slot"] = selected
                summary[case + "_delta_m"] = float(fde - full_fde)
        prefix = candidates[index[token, 30]]
        gap = np.linalg.norm(prefix[..., :2] - reference[None, :, :2], axis=-1)
        summary["near_candidates"] = int(((gap.mean(axis=1) <= .30) & (gap[:, -1] <= .50)).sum())
        summary["min_endpoint_gap_m"] = float(gap[:, -1].min())
        full_slot = summary["paths47_scores47_slot"]
        summary["forced_slot_delta_m"] = float(trajectory_metrics(prefix[full_slot], target)[1] - full_fde)

        # Vary only the reference donor, keeping the original split and threshold.
        donors = [f for f in frames if f["split"] == "dev" and f["scene"] != frame["scene"]
                  and f["rig_id"] == frame["rig_id"]]
        triggered = 0
        for donor in donors:
            result = probe(planner, context[30], suffix[donor["sample_token"]], ego[token], current[:, :2])
            triggered += result["fallback"]
        summary.update(donors=len(donors), donor_triggers=triggered)
        rows.append(summary)
        if len(rows) % 20 == 0:
            print(f"Crossed scores and single-donor probes for {len(rows)} frames", flush=True)
    write_csv(run / "crossed.csv", rows)
    save_json(run / "crossed_audit.json", {
        "frames": len(rows), "rescored": 4 * len(rows), "native_score_max_abs_error": max_error,
        "single_donor_probes": sum(row["donors"] for row in rows),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    main(args.runs, args.run)
