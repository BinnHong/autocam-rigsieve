"""Replay a missing-view sensitivity probe on the verified view and trajectory caches."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from compiler import array_digest
from extract import save_json, write_csv
from holdout import locked_inputs
from restoration.run import CHECKPOINT_SHA256, cpu_planner, csv_rows, load_json, pool, primary
from early_exit.collect import planner_call
from run_paths import prefix_input, reference_inputs, study_dir, verify_reference_inputs


def inputs(runs):
    selection = study_dir("view_selection", runs)
    prefixes = study_dir("early_exit", runs)
    audit = study_dir("restoration", runs) / "audit/audit_manifest.json"
    provenance = load_json(prefixes / "provenance.json")
    # Earlier prefix runs used a different field name for the same audit digest.
    audit_key = "restoration_audit_sha256" if "restoration_audit_sha256" in provenance else "phase2_cache_audit_sha256"
    for file, key in (
        (selection / "dataset_split.json", "split_sha256"),
        (selection / "compiled_manifest_lock.json", "manifest_lock_sha256"),
        (audit, audit_key),
    ):
        if array_digest(file) != provenance[key]:
            raise ValueError(f"Prefix provenance mismatch for {file}")
    _, profiles, frames, manifests = locked_inputs(selection)
    orders = {}
    for name, digest in provenance["orders_sha256"].items():
        file = prefixes / "orders" / name
        if array_digest(file) != digest:
            raise ValueError(f"Order changed: {name}")
        order = load_json(file)
        indices = order["view_indices"]
        rig = order["rig_id"]
        assert sorted(indices) == list(range(47))
        if order["order_id"] == "O1":
            assert indices[:36] == sorted(primary(manifests, rig))
        orders[rig, order["order_id"]] = indices

    files = {r["sample_token"]: r for r in load_json(audit)["cache_files"]}
    assert len(frames) == len(files) == len({f["sample_token"] for f in frames}) == 100
    assert len(orders) == 10 and len(profiles) == 2
    views, ego = {}, {}
    for frame in frames:
        token = frame["sample_token"]
        item = files[token]
        path = runs / Path(item["path"]).relative_to("runs")
        if array_digest(path) != item["sha256"]:
            raise ValueError(f"Unverified cache for {token}")
        data = torch.load(path, map_location="cpu", weights_only=True)
        assert data["checkpoint_sha256"] == provenance["checkpoint_sha256"] == CHECKPOINT_SHA256
        for field in ("rig_id", "scene", "sample_token", "timestamp_us"):
            assert data[field] == frame[field]
        z = data["view_tokens"].numpy()
        assert z.shape == (47, 256, 384) and z.dtype == np.float32 and np.isfinite(z).all()
        views[token] = z
        ego[token] = data["ego"]
    return prefixes, frames, orders, views, ego


def verify_archived_outputs(planner, prefixes, frames, orders, views, ego):
    """Check frozen-input equivalence. Expose only prefix paths to the probe."""
    records = csv_rows(prefix_input(prefixes, "prefix_records.csv"))
    with np.load(prefix_input(prefixes, "candidates.npz")) as ref:
        paths = ref["selected_paths"]
        scores = ref["scores"]
        proposals = ref["proposals"]
    assert paths.shape == (3500, 8, 3)
    np.testing.assert_array_equal(paths, proposals[np.arange(len(paths)), scores.argmax(axis=1)])
    lookup = {(r["sample_token"], r["order_id"], int(r["k"])): r for r in records}
    assert len(lookup) == len(records) == 3500
    prefixes = {}
    checks = []
    for frame in frames:
        token = frame["sample_token"]
        rig = frame["rig_id"]
        for (profile, order), ids in orders.items():
            if profile != rig:
                continue
            for k in (30, 36, 47):
                row = lookup[token, order, k]
                i = int(row["record_id"])
                assert [int(x) for x in row["view_ids"].split(";")] == ids[:k]
                assert int(row["selected_slot"]) == int(scores[i].argmax())
                if k == 47:
                    ref_id = int(lookup[token, "O1", 47]["record_id"])
                    np.testing.assert_array_equal(paths[i], paths[ref_id])
                else:
                    prefixes[token, order, k] = paths[i, :, :2].copy()
                if order != "O1":
                    continue
                pred = planner_call(planner, pool(views[token], ids[:k]), ego[token])
                assert pred["slot"] == int(row["selected_slot"])
                check = {"k": k}
                for name, value in (("trajectory", paths[i]), ("pdm_score", scores[i]),
                                    ("proposals", proposals[i])):
                    np.testing.assert_allclose(pred[name], value, atol=1e-5, rtol=1e-4)
                    check[name] = float(np.max(np.abs(pred[name] - value)))
                checks.append(check)
    parity = {str(k): {field: max(c[field] for c in checks if c["k"] == k)
                       for field in ("trajectory", "pdm_score", "proposals")}
              for k in (30, 36, 47)}
    return prefixes, parity


def scene_references(frames, views, omitted_ids):
    """Each historical scene shares a rig-specific reference built only from development."""
    by_scene = defaultdict(list)
    for frame in frames:
        if frame["split"] == "dev":
            by_scene[frame["scene"]].append(pool(views[frame["sample_token"]], omitted_ids))
    references = {}
    for excluded in [*sorted(by_scene), None]:
        donors = sorted(scene for scene in by_scene if scene != excluded)
        if not donors:
            raise ValueError("This calibration needs at least one other development scene")
        donor_tokens = np.stack([arr for scene in donors for arr in by_scene[scene]])
        references[excluded] = np.median(donor_tokens, axis=0), donors
    return references


def probe(planner, current, reference, ego, path):
    augmented = np.maximum(current, reference)
    shifted = planner_call(planner, augmented, ego)
    distance = np.linalg.norm(shifted["trajectory"][:, :2] - path, axis=-1)
    mean_gap, end_gap = float(distance.mean()), float(distance[-1])
    risk = max(mean_gap / 0.30, end_gap / 0.50)
    return {"probe_mean_m": mean_gap, "probe_end_m": end_gap, "risk": risk,
            "fallback": int(risk > 1), "probe_slot": shifted["slot"]}


@torch.inference_mode()
def main(runs, out):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    start = perf_counter()
    protocol = Path(__file__).with_name("protocol.md")
    recorded = reference_inputs(study_dir("early_exit", runs), protocol)
    prefixes, frames, orders, views, ego = inputs(runs)
    planner = cpu_planner()
    assert not planner.training and not any(p.requires_grad for p in planner.parameters())
    print("Verified view caches and checkpoint. Checking archived planner outputs.", flush=True)
    paths, parity = verify_archived_outputs(planner, prefixes, frames, orders, views, ego)
    print("Matched all 300 O1 replays.", parity, flush=True)
    rows = []
    for (rig, order), ids in sorted(orders.items()):
        group = [f for f in frames if f["rig_id"] == rig]
        for k in (30, 36):
            references = scene_references(group, views, ids[k:])
            for frame in group:
                token = frame["sample_token"]
                excluded = frame["scene"] if frame["split"] == "dev" else None
                reference, donors = references[excluded]
                assert frame["scene"] not in donors
                observed = pool(views[token], ids[:k])
                result = probe(planner, observed, reference, ego[token], paths[token, order, k])
                rows.append({"sample_token": token, "order_id": order, "k": k,
                             "donor_scenes": ";".join(donors), **result})
        print(rig, order, len(rows), "probes completed", flush=True)

    assert len(rows) == 1000
    verify_reference_inputs(prefixes, protocol, recorded)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "decisions.csv", rows)
    save_json(out / "audit.json", {
        **recorded,
        "decisions_sha256": array_digest(out / "decisions.csv"),
        "device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "cache_count": len(frames), "checkpoint_sha256": CHECKPOINT_SHA256,
        "replay_count": 300, "max_abs_difference": parity,
        "probe_count": len(rows), "offline_wall_seconds": perf_counter() - start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.runs, args.out)
