"""Summarize the fixed-list comparison without exporting frame-level records."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median


FULL = "Full"
FIXED = "Token-L2 Compiler"
VIEWS = {FULL: 47, FIXED: 36}
METHODS = (FULL, FIXED, "Winner-count", "Coverage Compiler", "Uniform", "Geometry",
           "Random", "Token-L2 Oracle")
RUNTIME = ("cpu_model", "architecture", "affinity_count", "cpu_quota", "threads",
           "torch_interop_threads", "opencv_threads", "python", "numpy", "torch",
           "opencv", "device", "dtype", "batch_size", "prefetch_jpegs_before_each_pair")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def number(row, field):
    value = float(row[field])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {field}")
    return value


def sensitivity(deltas, scenes):
    """Omit one observation or one entire scene at a time, only as a diagnostic."""
    values = list(deltas.values())
    by_scene = set(scenes[key] for key in deltas)
    if len(by_scene) < 2:
        raise ValueError("Need at least two different scenes")
    leave_scene = [fmean(d for key, d in deltas.items() if scenes[key] != scene)
                   for scene in by_scene]
    ordered = sorted(values)
    return {
        "frames": len(values), "scenes": len(by_scene),
        "improved": sum(d < 0 for d in values), "worse": sum(d > 0 for d in values),
        "severe_increases": sum(d > 1 for d in values),
        "mean_m": fmean(values), "median_m": median(values),
        "min_m": ordered[0], "max_m": ordered[-1],
        "without_largest_gain_m": fmean(ordered[1:]),
        "without_largest_loss_m": fmean(ordered[:-1]),
        "leave_one_scene_out_min_m": min(leave_scene),
        "leave_one_scene_out_max_m": max(leave_scene),
    }


def read_selection(records):
    """Join by frame ID, requiring a complete 36-view panel and the 47-view baseline."""
    panel = {method: defaultdict(dict) for method in METHODS}
    identities = {}
    for row in records:
        method, key = row["method"], row["sample_token"]
        if method not in panel or int(row["views_used"]) != VIEWS.get(method, 36):
            continue
        identity = row["scene"], row["rig_id"]
        if not key or not all(identity) or identities.setdefault(key, identity) != identity:
            raise ValueError("Inconsistent frame identity")
        seed = row["seed"]
        scores = panel[method][key]
        if seed in scores:
            raise ValueError(f"Duplicate row for {method}")
        scores[seed] = number(row, "ade_m"), number(row, "fde_m"), number(row, "relative_l2")

    means = {}
    for method, grouped in panel.items():
        expected = set("01234") if method == "Random" else {""}
        if grouped.keys() != identities.keys() or any(set(g) != expected for g in grouped.values()):
            raise ValueError(f"Incomplete panel for {method}")
        # Each frame contributes once, including when five random lists were evaluated.
        means[method] = {key: tuple(map(fmean, zip(*g.values()))) for key, g in grouped.items()}
    return identities, means


def summarize_selection(identities, means):
    deltas = {key: means[FIXED][key][1] - means[FULL][key][1] for key in identities}
    scenes = {key: scene for key, (scene, _) in identities.items()}
    methods = {}
    for method, scores in means.items():
        ade, fde, l2 = map(fmean, zip(*scores.values()))
        methods[method] = {"views": VIEWS.get(method, 36), "mean_ade_m": ade, "mean_fde_m": fde,
                           "mean_relative_l2": l2}
    return {"methods": methods, "delta_fde": sensitivity(deltas, scenes)}


def matched_lists(records):
    """Count equivalent baselines without writing their view indices."""
    lists = defaultdict(list)
    for r in records:
        if r["method"] in ("Winner-count", "Coverage Compiler") and int(r["views_used"]) == 36:
            indices = set(json.loads(r["view_indices"]))
            if len(indices) != 36 or not indices.issubset(range(47)):
                raise ValueError("Invalid view list")
            lists[r["sample_token"]].append(indices)
    return sum(a == b for a, b in lists.values())


def development_screen(record):
    """Include the first budget even if only the fallback met the target."""
    output = {"relative_l2_limit": number(record["configuration"], "relative_l2_mean_max")}
    for ratio in ("0.5", "0.75"):
        attempt = record["checks"][ratio]["metrics"]
        output[str(attempt["views_used"])] = {
            "frames": int(attempt["frames"]), "mean_relative_l2": number(attempt, "relative_l2"),
            "mean_delta_fde_m": float(attempt["delta_fde_m"]),
        }
    return output


def reduction(full, fixed):
    return 100 * (1 - fixed / full)


def timing(records, env, identities, means):
    """Check warm-ups and repeated measurements before computing paired statistics."""
    measured, warmup = env["measured_sample_tokens"], env["warmup_sample_tokens"]
    repeats = range(1, env["repeats"] + 1)
    if (len(set(measured)) != len(measured) or not measured or not repeats or
            len(set(warmup)) != len(warmup) or len(warmup) != env["warmup_per_mode"]):
        raise ValueError("Invalid timing schedule")
    schedule = {(0, key, mode) for key in warmup for mode in VIEWS}
    schedule.update((i, key, mode) for i in repeats for key in measured for mode in VIEWS)
    times = {}
    errors = defaultdict(list)
    maxima = {name: 0.0 for name in ("pooled_error_max", "path_error_max")}
    for row in records:
        key, mode, repeat = row["sample_token"], row["mode"], int(row["repeat"])
        index = repeat, key, mode
        if index not in schedule or row["warmup"] != str(repeat == 0):
            raise ValueError("Unexpected or duplicate timing row")
        schedule.remove(index)
        if (identities.get(key) != (row["scene"], row["rig_id"]) or
                int(row["views_encoded"]) != VIEWS[mode] or int(row["views_rendered"]) != VIEWS[mode]):
            raise ValueError("Inconsistent timing inputs")
        elapsed = number(row, "total_ms") / 1000
        scores = number(row, "ade_m"), number(row, "fde_m")
        if any(abs(a - b) > 1e-4 for a, b in zip(scores, means[mode][key][:2], strict=True)):
            raise ValueError("Timed errors disagree with the saved evaluation")
        if repeat:
            if not elapsed:
                raise ValueError("Timing must be positive")
            times[index] = elapsed
            errors[mode, key].append(scores)
            for name in maxima:
                maxima[name] = max(maxima[name], number(row, name))
    if schedule:
        raise ValueError("Incomplete timing pairs")

    def latency(mode, frames=measured, passes=repeats):
        return median(times[i, key, mode] for i in passes for key in frames)

    full, fixed = latency(FULL), latency(FIXED)
    pairs = [(latency(FULL, [key]), latency(FIXED, [key])) for key in measured]
    savings = [reduction(a, b) for a, b in pairs]
    # Average repeats within each frame before averaging errors over frames.
    outputs = {}
    for mode in VIEWS:
        frame_scores = [tuple(map(fmean, zip(*errors[mode, key]))) for key in measured]
        ade, fde = map(fmean, zip(*frame_scores))
        outputs[mode] = {"mean_ade_m": ade, "mean_fde_m": fde, "median_s": latency(mode)}
    return {
        "frames": len(measured), "scenes": len({identities[k][0] for k in measured}),
        "calibrations": len({identities[k][1] for k in measured}),
        "repeats": len(repeats), "warmup_per_mode": len(warmup),
        "calls_per_mode": len(measured) * len(repeats),
        "methods": outputs, "reduction_pct": reduction(full, fixed),
        "mean_delta_fde_m": outputs[FIXED]["mean_fde_m"] - outputs[FULL]["mean_fde_m"],
        "median_saved_s": median(a-b for a, b in pairs),
        "frames_faster": sum(d > 0 for d in savings),
        "min_frame_reduction_pct": min(savings), "median_frame_reduction_pct": median(savings),
        "max_frame_reduction_pct": max(savings),
        "per_repeat_reduction_pct": [reduction(latency(FULL, passes=[i]), latency(FIXED, passes=[i]))
                                     for i in repeats],
        **maxima, "runtime": {field: env.get(field) for field in RUNTIME},
    }


def build(selection, paired=None):
    records = list(rows(selection / "holdout_metrics.csv"))
    identities, means = read_selection(records)
    if len(identities) != 40:
        raise ValueError("Expected exactly 40 evaluation frames")
    result = summarize_selection(identities, means)
    result["winner_coverage_identical_frames"] = matched_lists(records)
    result["development_oracle"] = development_screen(
        json.loads((selection / "gate_a.json").read_text(encoding="utf-8")))
    result["timing"] = {}
    checkpoint = None
    for label, root, size in [("original", selection, 10), ("paired", paired, 40)]:
        if root is None:
            continue
        env = json.loads((root / "benchmark_env.json").read_text(encoding="utf-8"))
        if len(env["measured_sample_tokens"]) != size or env["repeats"] != 3 or env["warmup_per_mode"] != 3:
            raise ValueError("Wrong number of frames, repeats or warm-ups")
        if checkpoint is not None and env["checkpoint_sha256"] != checkpoint:
            raise ValueError("Different checkpoints")
        checkpoint = env["checkpoint_sha256"]
        if label == "paired":
            digest = hashlib.sha256((selection / "compiled_manifest_lock.json").read_bytes()).hexdigest()
            if env["manifest_lock_sha256"] != digest:
                raise ValueError("Different view lists")
        result["timing"][label] = timing(rows(root / "latency.csv"), env, identities, means)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=Path("runs/view_selection"))
    parser.add_argument("--paired", type=Path, help="Additional all-frame measurement directory")
    parser.add_argument("--output", type=Path, default=Path("runs/view_selection.json"))
    args = parser.parse_args()
    result = build(args.selection, args.paired)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
