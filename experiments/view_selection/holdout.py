"""Compare locked view manifests on independent scenes."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from compiler import array_digest
from extract import assert_prediction, cache_frame, full_path, read_frame, save_json, validate_references, write_csv
from nuscenes_mini import NuScenesMini
from oracle import l2_order, summarize, token_metrics, trajectory_metrics
from smoke_rigsieve import CHECKPOINT, CHECKPOINT_SHA256, PROJECT_ROOT, load_cpu_planner


PRIMARY = 'Token-L2 Compiler'


def locked_inputs(root):
    lock = json.loads((root/'compiled_manifest_lock.json').read_text())
    config = json.loads((root/'compile_config.yaml').read_text())
    for name, expected in (('dataset_split.json', lock['dataset_split_sha256']),
                           ('view_manifest.json', lock['view_manifest_sha256']),
                           ('compile_config.yaml', lock['compile_config_sha256']), *lock['files_sha256'].items()):
        if array_digest(root/name) != expected:
            raise ValueError(f'Locked holdout input {name} changed')
    profiles = json.loads((root/'view_manifest.json').read_text())['profiles']
    split = json.loads((root/'dataset_split.json').read_text())['frames']
    dev = {f['scene'] for f in split if f['split'] == 'dev'}
    hold = {f['scene'] for f in split if f['split'] == 'holdout'}
    if dev & hold or len(dev) != 6 or len(hold) != 4:
        raise ValueError('Expected a disjoint 6-scene/4-scene split')
    manifests = defaultdict(dict)
    for name in lock['files_sha256']:
        chosen = json.loads((root/name).read_text())
        rig = chosen['rig_id']
        if chosen['checkpoint_sha256'] != CHECKPOINT_SHA256 or set(chosen['development_scenes']) & hold:
            raise ValueError(f'Manifest does not match frozen development inputs: {name}')
        source = profiles[rig]['views']
        for entry in chosen['entries']:
            indices = entry['view_indices']
            if len(set(indices)) != chosen['view_count'] or [source[i]['view_id'] for i in indices] != entry['view_ids']:
                raise ValueError(f'Invalid manifest indices: {name}')
        manifests[rig][chosen['budget_ratio']] = chosen['entries']
    return config, profiles, split, manifests


def select_entries(entries, z, full):
    choices = []
    for ratio, masks in sorted(entries.items()):
        if ratio != 1.0:
            choices.extend((row['method'], ratio, row['seed'], row['view_indices']) for row in masks)
    full_ids = list(range(len(z)))
    largest = max(math.ceil(r*len(z)) for r in entries if r < 1)
    order = l2_order(z, full, largest)
    choices.extend(('Token-L2 Oracle', ratio, None, sorted(order[:math.ceil(ratio*len(z))]))
                   for ratio in sorted(entries) if ratio < 1)
    choices.insert(0, ('Full', 1.0, None, full_ids))
    return choices


def decode_options(frame, rig, profile, entries, planner, ego, tokens, pooled, full_path_, numerical):
    z = tokens.numpy().reshape(len(profile['views']), -1)
    full = pooled.numpy().ravel()
    choices = select_entries(entries, z, full)
    ref_tolerance = numerical['near_max_atol'] + numerical['near_max_rtol'] * np.abs(full)
    full_error_ade, full_error_fde = trajectory_metrics(full_path_.numpy()[0], frame.ground_truth_xy)
    # Full is evaluated directly. Reuse a decoder output when methods chose the same subset.
    unique = sorted({tuple(ids) for _, _, _, ids in choices[1:]})
    all_tokens = np.stack([z[list(ids)].max(axis=0) for ids in unique])
    pooled_candidates = torch.from_numpy(all_tokens.reshape(-1, *pooled.shape[1:]))
    paths = []
    for group in pooled_candidates.split(6):
        expanded_ego = {key: value.expand(len(group), -1) for key, value in ego.items()}
        paths.append(planner.predict_pooled(group, expanded_ego)['trajectory'])
    trajectory = torch.cat(paths).numpy()
    if not np.isfinite(trajectory).all():
        raise ValueError('Non-finite holdout trajectory')
    by_subset = {ids: i for i, ids in enumerate(unique)}
    rows, examples = [], []
    for method, ratio, seed, ids in choices:
        if method == 'Full':
            candidate, path = full, full_path_.numpy()[0]
        else:
            i = by_subset[tuple(ids)]
            candidate, path = all_tokens[i], trajectory[i]
        l2, coverage, cosine = token_metrics(full, candidate, ref_tolerance)
        ade, fde = trajectory_metrics(path, frame.ground_truth_xy)
        rows.append({'sample_token': frame.sample_token, 'scene': frame.scene, 'rig_id': rig, 'method': method,
                     'budget_ratio': ratio, 'views_used': len(ids), 'views_total': len(z), 'seed': seed,
                     'relative_l2': l2, 'coverage': coverage, 'cosine': cosine, 'ade_m': float(ade), 'fde_m': float(fde),
                     'delta_ade_m': float(ade-full_error_ade), 'delta_fde_m': float(fde-full_error_fde),
                     'view_indices': json.dumps(ids)})
        if method == PRIMARY:
            examples.append({**rows[-1], 'trajectory': path.tolist(), 'full_trajectory': full_path_.tolist()[0],
                             'ground_truth_xy': frame.ground_truth_xy.tolist()})
    for item in entries[1.0]:
        if item['method'] != 'Full':
            rows.append({**rows[0], 'method': item['method'], 'seed': item['seed']})
    rows.append({**rows[0], 'method': 'Token-L2 Oracle'})
    return rows, examples


def extended_summary(rows, numerical):
    summary = summarize(rows, numerical)
    by_slice = defaultdict(list)
    for row in rows:
        by_slice['all', row['method'], row['budget_ratio']].append(row)
        by_slice[row['rig_id'], row['method'], row['budget_ratio']].append(row)
    for row in summary:
        group = by_slice[row['rig_id'], row['method'], row['budget_ratio']]
        l2 = [r['relative_l2'] for r in group]
        row['median_relative_l2'] = float(np.median(l2))
        row['p95_relative_l2'] = float(np.quantile(l2, .95))
        row['delta_fde_gt_1m_fraction'] = float(np.mean([r['delta_fde_m'] > 1 for r in group]))
    return summary


def scene_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['scene'], row['rig_id'], row['method'], row['budget_ratio']].append(row)
    return [{'scene': scene, 'rig_id': rig, 'method': method, 'budget_ratio': ratio,
             'frames': len({r['sample_token'] for r in group}),
             **{k: float(np.mean([r[k] for r in group])) for k in ('relative_l2', 'coverage', 'ade_m', 'fde_m', 'delta_fde_m')}}
            for (scene, rig, method, ratio), group in sorted(groups.items())]


def gate_b(root, summary, config, elapsed):
    primary_budget = config['primary_nominal_budget']
    base = next(r for r in summary if r['method'] == 'Full' and r['rig_id'] == 'all')
    benchmarks = {(r['rig_id'], r['method']): r for r in summary if r['budget_ratio'] == primary_budget}
    primary = benchmarks['all', PRIMARY]
    profiles = sorted({r['rig_id'] for r in summary if r['rig_id'] != 'all'})
    if base['fde_m'] <= 0:
        raise ValueError('Relative threshold requires positive full FDE')
    absolute = primary['delta_fde_m'] <= config['mean_fde_increase_max_m']
    fractional = primary['delta_fde_m'] / base['fde_m'] <= config['mean_fde_increase_max_fraction']
    comparisons = {}
    for method in config['gate_b_comparators']:
        tests = {metric: all(benchmarks[rig, PRIMARY][metric] < benchmarks[rig, method][metric] for rig in profiles)
                 for metric in ('relative_l2', 'fde_m')}
        comparisons[method] = {**tests, 'pass': any(tests.values())}
    passed = absolute and fractional and all(r['pass'] for r in comparisons.values())
    details = {'gate_b_pass': passed, 'primary_budget': primary_budget, 'absolute_fde_pass': absolute,
               'relative_fde_pass': fractional, 'comparators': comparisons, 'primary': primary, 'full': base,
               'scope': '4 holdout scenes, 40 frames, two profiles with two scenes each', 'holdout_wall_s': elapsed,
               'latency_claim': 'This evaluation replays cached tokens. See benchmark.py for direct timing.'}
    save_json(root/'gate_b.json', details)
    print(json.dumps(details, indent=2), flush=True)


@torch.inference_mode()
def run(args):
    started = perf_counter()
    root = args.output
    config, profiles, split, manifests = locked_inputs(root)
    numerical = json.loads((root/'gate_a.json').read_text())['configuration']
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.manual_seed(config['seed'])
    torch.use_deterministic_algorithms(True)
    dataset = NuScenesMini(args.data)
    frames = dataset.select_frames(100)
    previous = validate_references(frames, args.reference)
    frame_profiles = {r['sample_token']: r['rig_id'] for r in split}
    holdout_ids = {r['sample_token'] for r in split if r['split'] == 'holdout'}
    holdout = [f for f in frames if f.sample_token in holdout_ids]
    if len(holdout) != 40:
        raise ValueError('Expected 40 held-out frames')
    planner = load_cpu_planner(args.checkpoint)
    cache_dir = root/'holdout'
    (cache_dir/'per_view_tokens').mkdir(parents=True, exist_ok=True)
    rows, examples = [], []
    for index, frame in enumerate(holdout, 1):
        rig = frame_profiles[frame.sample_token]
        views, counts, ego, prep_ms = read_frame(dataset, planner, frame, profiles, frame_profiles, previous)
        result, tokens, full_pooled, model_ms = full_path(planner, views, ego)
        assert_prediction(result, planner, previous[frame.sample_token]['clean'])
        torch.testing.assert_close(tokens.amax(dim=0, keepdim=True), full_pooled, atol=0, rtol=0)
        entries, cases = decode_options(frame, rig, profiles[rig], manifests[rig], planner, ego,
                                        tokens, full_pooled, result['trajectory'], numerical)
        rows.extend(entries)
        examples.extend(cases)
        cache_frame(cache_dir, frame, rig, counts, ego, result, tokens, full_pooled, {'preprocess': prep_ms, 'upstream_model': model_ms})
        if index == 1 or index % 10 == 0:
            print(f'Evaluated {index}/40 holdout frames in {perf_counter()-started:.1f} s.', flush=True)
    write_csv(root/'holdout_metrics.csv', rows)
    write_csv(root/'scene_summary.csv', scene_summary(rows))
    summary = extended_summary(rows, numerical)
    write_csv(root/'holdout_summary.csv', summary)
    write_csv(root/'ablation.csv', [r for r in summary if r['method'] in (PRIMARY, 'Winner-count', 'Coverage Compiler')])
    worst = root/'worst_cases'
    worst.mkdir(exist_ok=True)
    for ratio in config['oracle_budgets']:
        items = sorted((r for r in examples if r['budget_ratio'] == ratio), key=lambda r: r['delta_fde_m'], reverse=True)
        if items:
            save_json(worst/f'budget_{round(100*ratio)}.json', items[:5])
    gate_b(root, summary, config, perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data', type=Path, default=PROJECT_ROOT/'data/nuscenes-mini')
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=PROJECT_ROOT/'runs'/CHECKPOINT)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
