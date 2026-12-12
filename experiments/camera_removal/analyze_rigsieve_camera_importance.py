"""Compare camera importance with the signed benefit of actually removing a camera."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from nuscenes_mini import CAMERAS


EPSILON_M = 1e-6
SIGNALS = ("pool_share", "drop_motion_m", "mask_motion_m", "drivor_score_gain")
METRICS = ("ade", "fde")


def read_jsonl(path):
    with path.open() as handle:
        return list(map(json.loads, handle))


def case_key(case):
    return case.get("camera", "clean"), case.get("yaw_degrees", 0.0)


def case_rows(policy_records, labels, masked_records):
    inputs, path_sets, masked_path_sets, score_sets, ids = [], [], [], [], []
    masked_frames = {r["sample_token"]: r for r in masked_records}
    if len(masked_frames) != len(masked_records):
        raise ValueError("Duplicate pixel-mask frame")
    for frame in policy_records:
        token, scene = frame["sample_token"], frame["scene"]
        masked = masked_frames.get(token)
        masks = {case_key(r): r["trajectories"] for r in masked["masked"]} if masked else {}
        cases = [frame["clean"], *frame["corrupted"]]
        if masked and ((masked["scene"], masked["timestamp_us"]) != (scene, frame["timestamp_us"])
                       or len(masks) != len(masked["masked"]) or not masks.keys() <= set(map(case_key, cases))):
            raise ValueError(f"Unpaired pixel mask: {token}")
        for case in cases:
            camera, yaw = case_key(case)
            inputs.append((token, scene, camera, yaw))
            path_sets.append(case["trajectories"])
            masked_path_sets.append(masks.get((camera, yaw), np.full((4, 8, 3), np.nan)))
            score_sets.append(case["scores"])
            ids.append(case["token_shares"])
    if masked_frames.keys() - {r["sample_token"] for r in policy_records}:
        raise ValueError("Pixel mask contains frames outside the saved sweep")
    paths = np.asarray(path_sets)[..., :2]
    masked_paths = np.asarray(masked_path_sets)[..., :2]
    scores = np.asarray(score_sets)
    ground_truth = np.stack([labels[token] for token, *_ in inputs])
    errors = np.linalg.norm(paths - ground_truth[:, None], axis=-1)
    ade, fde = errors.mean(axis=-1), errors[..., -1]
    # Euclidean change on the eight-point path, divided by sqrt(8) for metric units.
    def motion(candidates):
        return np.sqrt(np.square(candidates - paths[:, :1]).sum(axis=-1).mean(axis=-1))
    signals = dict(zip(SIGNALS, (np.asarray(ids), motion(paths[:, 1:]), motion(masked_paths), scores[:, 1:] - scores[:, :1])))
    gains = {metric: value[:, :1] - value[:, 1:] for metric, value in zip(METRICS, (ade, fde), strict=True)}
    if len(set(inputs)) != len(inputs) or not np.isfinite(paths).all() or not np.isfinite(ground_truth).all():
        raise ValueError("Duplicate conditions or invalid saved trajectories")
    return inputs, signals, gains, {"ade": ade[:, 0], "fde": fde[:, 0]}


def verify_previous_errors(inputs, gains, keep, path):
    with path.open() as handle:
        saved = {(r["sample_token"], r["scene"], r["camera"], float(r["yaw_degrees"])): r for r in csv.DictReader(handle)}
    if len(saved) != len(inputs) or set(inputs) != saved.keys():
        raise ValueError("Sample keys differ from the previous evaluation")
    for index, key in enumerate(inputs):
        row = saved[key]
        injected = key[2]
        for metric in METRICS:
            oracle_gain = gains[metric][index, CAMERAS.index(injected)] if injected != "clean" else 0.0
            np.testing.assert_allclose([keep[metric][index], keep[metric][index] - oracle_gain],
                                       [float(row[f"keep_{metric}_m"]), float(row[f"known_error_drop_{metric}_m"])],
                                       rtol=0, atol=1e-10)


def write_candidates(path, inputs, signals, gains, keep):
    fields = ("sample_token", "scene", "perturbed_camera", "yaw_degrees", "candidate_camera", *SIGNALS,
              "keep_ade_m", "keep_fde_m", "ade_gain_m", "fde_gain_m")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for index, keys in enumerate(inputs):
            for camera_index, camera in enumerate(CAMERAS):
                values = [signals[name][index, camera_index] for name in SIGNALS]
                writer.writerow([*keys, camera, *(v if np.isfinite(v) else "" for v in values),
                                 keep["ade"][index], keep["fde"][index],
                                 gains["ade"][index, camera_index], gains["fde"][index, camera_index]])


def auc_matrix(scores, positives, scenes, scene_count):
    """Count wins by positive and negative scene so resampling preserves scene blocks."""
    pos = [scores[(scenes == scene) & positives] for scene in range(scene_count)]
    neg = [np.sort(scores[(scenes == scene) & ~positives]) for scene in range(scene_count)]
    pairs = np.outer([len(x) for x in pos], [len(x) for x in neg])
    wins = np.zeros_like(pairs, dtype=float)
    for i, positive_scores in enumerate(pos):
        for j, negative_scores in enumerate(neg):
            left = np.searchsorted(negative_scores, positive_scores, side="left")
            right = np.searchsorted(negative_scores, positive_scores, side="right")
            wins[i, j] = (left.sum() + right.sum()) / 2
    return wins, pairs


def rankdata(values):
    """Assign average (one-based) ranks to ties."""
    _, groups, counts = np.unique(values, return_inverse=True, return_counts=True)
    group_ranks = np.cumsum(counts) - (counts - 1) / 2
    return group_ranks[groups]


def simple_auc(scores, labels):
    n_positive = labels.sum()
    n_negative = len(labels) - n_positive
    if not n_positive or not n_negative:
        return None
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def summarize_case_set(selection, scenes, signals, gains, keep, groups, rng):
    case_scenes = scenes[selection]
    _, scene_codes = np.unique(case_scenes, return_inverse=True)
    group_count = len(set(scene_codes))
    weights = rng.multinomial(group_count, np.full(group_count, 1 / group_count), size=20_000)
    bootstrap_cases = weights @ np.bincount(scene_codes)
    result = {"cases": int(selection.sum()), "candidate_actions": int(selection.sum()) * len(CAMERAS), "metrics": {}}
    for metric, all_gains in gains.items():
        values = all_gains[selection]
        flat_gains = values.ravel()
        positives = values > EPSILON_M
        flattened = positives.ravel()
        within_case_pairs = positives[:, :, None] & ~positives[:, None, :]
        matrix_scenes = np.repeat(scene_codes, len(CAMERAS))
        report = {"keep_m": float(keep[metric][selection].mean()), "beneficial_candidates": int(positives.sum()),
                  "cases_with_beneficial_drop": int(positives.any(axis=1).sum()), "signals": {}}
        auc_replicates = {}
        for name, signal in signals.items():
            scores = signal[selection]
            if not np.isfinite(scores).all():
                continue
            flat_scores = scores.ravel()
            wins, pairs = auc_matrix(flat_scores, flattened, matrix_scenes, group_count)
            numerator = np.einsum("bi,ij,bj->b", weights, wins, weights)
            denominator = np.einsum("bi,ij,bj->b", weights, pairs, weights)
            if not pairs.sum():
                raise ValueError(f"No positive/negative pairs for {metric} in subset")
            with np.errstate(invalid="ignore", divide="ignore"):
                auc_replicates[name] = numerator / denominator
            top = scores == scores.max(axis=1, keepdims=True)
            # A tie among top candidates is evaluated as a uniform tie break.
            top_weight = top / top.sum(axis=1, keepdims=True)
            top_gain = (top_weight * values).sum(axis=1)
            comparisons = (scores[:, :, None] > scores[:, None, :]) + 0.5 * (scores[:, :, None] == scores[:, None, :])
            within_case_auc = (comparisons * within_case_pairs).sum() / within_case_pairs.sum()
            candidate_auc = [simple_auc(scores[:, i], positives[:, i]) for i in range(len(CAMERAS))]
            row = {
                "auroc": float(wins.sum() / pairs.sum()),
                "auroc_scene_bootstrap_95": np.nanquantile(auc_replicates[name], (0.025, 0.975)).tolist(),
                "auroc_by_candidate_camera": dict(zip(CAMERAS, candidate_auc)),
                "within_case_auroc": float(within_case_auc),
                "auroc_macro_camera": float(np.mean([v for v in candidate_auc if v is not None])),
                "spearman": float(np.corrcoef(rankdata(flat_scores), rankdata(flat_gains))[0, 1]),
                "top_candidate_positive_rate": float((top_weight * positives).sum(axis=1).mean()),
                "top_candidate_gain_m": float(top_gain.mean()),
                "top_candidate_gain_scene_bootstrap_95_m": np.quantile(
                    (weights @ np.bincount(scene_codes, weights=top_gain)) / bootstrap_cases, (0.025, 0.975)
                ).tolist(),
                "top_candidate_error_m": float(report["keep_m"] - top_gain.mean()),
                "top_candidate_tie_cases": int((top.sum(axis=1) > 1).sum()),
            }
            if name != "pool_share":
                diff = auc_replicates[name] - auc_replicates["pool_share"]
                row["auroc_diff_vs_pool_share"] = row["auroc"] - report["signals"]["pool_share"]["auroc"]
                row["auroc_diff_scene_bootstrap_95"] = np.nanquantile(diff, (0.025, 0.975)).tolist()
            report["signals"][name] = row
        result["metrics"][metric] = report
    result["injected_camera_counts"] = {camera: int((selection & (groups == camera)).sum()) for camera in ("clean", *CAMERAS)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pixel-mask", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    records = read_jsonl(args.policy / "signals.jsonl")
    labels = {r["sample_token"]: np.asarray(r["ground_truth_xy"]) for r in read_jsonl(args.sweep / "trajectories.jsonl")}
    angles = json.loads((args.sweep / "results.json").read_text())["tested_yaw_angles_degrees"]
    expected = {(camera, yaw) for camera in CAMERAS for yaw in angles}
    if len(records) != 100 or {r["sample_token"] for r in records} != labels.keys() or any(
        len(r["corrupted"]) != len(expected) or {case_key(c) for c in r["corrupted"]} != expected for r in records
    ):
        raise ValueError("Expected all original 100 frames and 40 corrupted conditions")
    pixel_masks = read_jsonl(args.pixel_mask) if args.pixel_mask else []
    if args.pixel_mask and len(pixel_masks) != len(records):
        raise ValueError("The pixel-mask run must cover all 100 original frames")
    inputs, signals, gains, keep = case_rows(records, labels, pixel_masks)
    verify_previous_errors(inputs, gains, keep, args.policy / "per_sample.csv")
    _, scenes, groups, yaw = map(np.asarray, zip(*inputs))
    clean = groups == "clean"
    angles = yaw.astype(float)
    slices = {"clean": clean, "all_corrupted": ~clean, "yaw_10_corrupted": np.abs(angles) == 10,
              "front_yaw_10": (groups == "CAM_FRONT") & (np.abs(angles) == 10),
              "front_yaw_at_least_10": (groups == "CAM_FRONT") & (np.abs(angles) >= 10)}
    if args.pixel_mask and not np.isfinite(signals["mask_motion_m"][clean | slices["yaw_10_corrupted"]]).all():
        raise ValueError("Expected complete pixel-mask coverage for the matched ±10° comparison")
    rng = np.random.default_rng(42)
    report = {"frames": len(records), "scenes": len(set(scenes)), "device": "cpu", "trainable_parameters": 0,
              "beneficial_gain_threshold_m": EPSILON_M, "bootstrap_scene_resamples": 20_000,
              "pixel_mask_frames": len(pixel_masks), "pixel_mask_baseline": "zero after RGB normalization",
              "reference_policy": str(args.policy), "reference_sweep": str(args.sweep),
              "subsets": {name: summarize_case_set(sel, scenes, signals, gains, keep, groups, rng) for name, sel in slices.items()}}
    args.output.mkdir(parents=True, exist_ok=True)
    write_candidates(args.output / "per_candidate.csv", inputs, signals, gains, keep)
    report["analysis_seconds"] = perf_counter() - started
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, stats in report["subsets"].items():
        for metric, table in stats["metrics"].items():
            print(name, stats["cases"], metric, {k: [round(row[m], 4) for m in ("auroc", "spearman", "top_candidate_positive_rate", "top_candidate_gain_m")]
                  for k, row in table["signals"].items()})
    print(f"Analysis completed in {report['analysis_seconds']:.2f} s")


if __name__ == "__main__":
    main()
