"""Measure per-frame view selection on the development cache."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def l2_order(z, full, count):
    """Greedy order for one frame. Each candidate lowers an elementwise nonnegative max gap."""
    squared_gap = np.square(full - z)
    candidate_ids = np.arange(len(z))
    current = np.full_like(full, np.inf)
    order = []
    for _ in range(count):
        objective = np.minimum(squared_gap[candidate_ids], current).sum(axis=1, dtype=np.float64)
        step = int(objective.argmin())
        chosen = int(candidate_ids[step])
        order.append(chosen)
        current = np.minimum(current, squared_gap[chosen])
        candidate_ids = np.delete(candidate_ids, step)
    return order


def cover_order(winners, initial=(), stop_when_covered=False):
    """Deterministic greedy set cover, optionally seeded with mandatory views."""
    selected = list(initial)
    occupied = winners[selected].any(axis=0)
    remaining = np.ones(len(winners), dtype=bool)
    remaining[selected] = False
    while remaining.any() and (not stop_when_covered or not occupied.all()):
        candidates = np.flatnonzero(remaining)
        gain = winners[candidates][:, ~occupied].sum(axis=1)
        chosen = int(candidates[gain.argmax()])
        occupied |= winners[chosen]
        remaining[chosen] = False
        selected.append(chosen)
    return selected


def exact_cover_bounds(winners):
    mandatory = np.flatnonzero((winners & (winners.sum(axis=0) == 1)).any(axis=1)).tolist()
    uncovered = ~winners[mandatory].any(axis=0)
    if not uncovered.any():
        return len(mandatory), len(mandatory), mandatory
    candidates = [i for i in range(len(winners)) if i not in mandatory]
    lower_bound = len(mandatory) + math.ceil(int(uncovered.sum()) / int(winners[candidates][:, uncovered].sum(axis=1).max()))
    cover = cover_order(winners, initial=mandatory, stop_when_covered=True)
    return lower_bound, len(cover), cover


def token_metrics(full, pooled, tolerance):
    delta = full - pooled
    norm_full = np.linalg.norm(full)
    norm_pooled = np.linalg.norm(pooled)
    cosine = float((full @ pooled) / (norm_full * norm_pooled)) if norm_full and norm_pooled else float(norm_full == norm_pooled)
    return float(np.linalg.norm(delta) / max(norm_full, 1e-12)), float((abs(delta) <= tolerance).mean()), float(np.clip(cosine, -1, 1))


def trajectory_metrics(path, ground_truth):
    errors = np.linalg.norm(path[..., :2] - ground_truth, axis=-1)
    return errors.mean(axis=-1), errors[..., -1]


def add_attribution(cache, views, z, full, exact, near, attribution):
    count = exact.sum(axis=0)
    solo = exact & (count == 1)
    # Removing a view only changes cells for which it was the sole winner.
    full_second = np.partition(z, -2, axis=0)[-2]
    squared_delta = np.square(full - full_second)
    norm = max(np.linalg.norm(full), 1e-12)
    for index, view in enumerate(views):
        attribution.append({'sample_token': cache['sample_token'], 'scene': cache['scene'], 'rig_id': cache['rig_id'],
                            'view_id': view['view_id'], 'source_camera': view['source_camera_id'],
                            'tile_index': index, 'row': view['row'], 'column': view['column'],
                            'yaw_deg': view['yaw_deg'], 'pitch_deg': view['pitch_deg'],
                            'winner_share_ties_split': float((exact[index] / count).mean()),
                            'exact_max_cells': int(exact[index].sum()), 'unique_max_cells': int(solo[index].sum()),
                            'near_max_cells': int(near[index].sum()),
                            'leave_one_out_relative_l2': float(np.sqrt(squared_delta[solo[index]].sum()) / norm)})


def greedy_curve(cache, exact, near, curves, covers):
    row = {'sample_token': cache['sample_token'], 'scene': cache['scene'], 'rig_id': cache['rig_id']}
    lower, upper, chosen = exact_cover_bounds(exact)
    near_lower, near_upper, near_chosen = exact_cover_bounds(near)
    if not exact[chosen].any(axis=0).all() or not near[near_chosen].any(axis=0).all():
        raise ValueError('A purported complete cover has uncovered cells')
    covers.append({**row, 'V': len(exact), 'exact_cover_lower': lower, 'exact_cover_greedy_upper': upper,
                   'exact_min_proven': lower == upper, 'exact_cover_indices': json.dumps(chosen),
                   'near_cover_lower': near_lower, 'near_cover_greedy_upper': near_upper,
                   'near_min_proven': near_lower == near_upper, 'near_cover_indices': json.dumps(near_chosen),
                   'exact_tie_fraction': float((exact.sum(axis=0) > 1).mean())})
    for matrix, name in ((exact, 'exact'), (near, 'near')):
        order = cover_order(matrix)
        covered = np.zeros(matrix.shape[1], dtype=bool)
        for count, index in enumerate(order, 1):
            covered |= matrix[index]
            curves.append({**row, 'tolerance': name, 'views': count, 'view_fraction': count/len(matrix),
                           'coverage': float(covered.mean())})
        if len(order) != len(matrix):
            raise ValueError('Invalid coverage curve')


def evaluate_frame(cache, planner, profile, config, attribution, curves, covers, timings):
    started = perf_counter()
    z = cache['view_tokens'].numpy().reshape(len(profile['views']), -1)
    full = cache['full_pooled'].numpy().ravel()
    if not np.array_equal(z.max(axis=0), full) or not np.isfinite(z).all():
        raise ValueError(f'Invalid full pooled token for {cache["sample_token"]}')
    tolerance = config['near_max_atol'] + config['near_max_rtol'] * np.abs(full)
    exact, near = z == full, (full - z) <= tolerance
    add_attribution(cache, profile['views'], z, full, exact, near, attribution)
    budgets = {ratio: math.ceil(len(z)*ratio) for ratio in config['budget_ratios']}
    greedy_curve(cache, exact, near, curves, covers)
    token_order = l2_order(z, full, max(k for k in budgets.values() if k < len(z)))
    coverage_order = cover_order(near)
    candidates = [('Full', 1.0, None, list(range(len(z))))]
    for ratio, count in budgets.items():
        if count == len(z):
            continue
        candidates.extend((('Token-L2 Oracle', ratio, None, token_order[:count]),
                           ('Coverage Oracle', ratio, None, coverage_order[:count])))
        for seed in config['oracle_random_seeds']:
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(cache['sample_token'][:8], 16)]))
            candidates.append(('Random', ratio, seed, rng.permutation(len(z))[:count].tolist()))
    pooled = np.stack([z[ids].max(axis=0) for _, _, _, ids in candidates])
    pooled_tensor = torch.from_numpy(pooled.reshape(-1, *cache['full_pooled'].shape[1:]))
    # The reference checks use batches of one. The offline oracle decodes multiple precomputed options at once.
    begin = perf_counter()
    paths = []
    for batch in pooled_tensor.split(6):
        ego = {key: value.expand(len(batch), -1) for key, value in cache['ego'].items()}
        paths.append(planner.predict_pooled(batch, ego)['trajectory'])
    result = torch.cat(paths)
    if not torch.isfinite(result).all():
        raise ValueError('An oracle candidate produced a non-finite trajectory')
    torch.testing.assert_close(result[:1], cache['full_path'], atol=config['pool_equivalence_atol'],
                               rtol=config['pool_equivalence_rtol'])
    decoder_ms = (perf_counter()-begin)*1000
    ade, fde = trajectory_metrics(result.numpy(), cache['ground_truth_xy'].numpy())
    entries = []
    for index, (label, ratio, seed, ids) in enumerate(candidates):
        l2, coverage, cosine = token_metrics(full, pooled[index], tolerance)
        entries.append({'sample_token': cache['sample_token'], 'scene': cache['scene'], 'rig_id': cache['rig_id'],
                        'method': label, 'budget_ratio': ratio, 'views_used': len(ids), 'views_total': len(z),
                        'seed': seed, 'relative_l2': l2, 'coverage': coverage, 'cosine': cosine,
                        'ade_m': float(ade[index]), 'fde_m': float(fde[index]), 'delta_ade_m': float(ade[index] - ade[0]),
                        'delta_fde_m': float(fde[index]-fde[0]), 'view_indices': json.dumps(ids)})
    # At a 100% budget each method uses the same full set and reproduces the same prediction.
    for name in ('Token-L2 Oracle', 'Coverage Oracle', 'Random'):
        for seed in (config['oracle_random_seeds'] if name == 'Random' else [None]):
            entries.append({**entries[0], 'method': name, 'seed': seed})
    timings.append({'sample_token': cache['sample_token'], 'decoder_ms': decoder_ms, 'analysis_ms': (perf_counter()-started)*1000})
    return entries


def summarize(rows, config):
    groups = defaultdict(list)
    for row in rows:
        key = row['method'], row['budget_ratio']
        groups[('all', *key)].append(row)
        groups[(row['rig_id'], *key)].append(row)
    summary = []
    for (profile, method, ratio), group in sorted(groups.items()):
        scenes = sorted({r['scene'] for r in group})
        per_scene = []
        counts = []
        for scene in scenes:
            values = [r['delta_fde_m'] for r in group if r['scene'] == scene]
            per_scene.append(sum(values))
            counts.append(len(values))
        rng = np.random.default_rng(config['scene_bootstrap_seed'])
        picks = rng.integers(0, len(scenes), (config['scene_bootstrap_replicates'], len(scenes)))
        resampled = np.asarray(per_scene)[picks].sum(axis=1) / np.asarray(counts)[picks].sum(axis=1)
        means = {key: float(np.mean([r[key] for r in group])) for key in ('relative_l2', 'coverage', 'cosine', 'ade_m',
                                                                          'fde_m', 'delta_ade_m', 'delta_fde_m')}
        summary.append({'rig_id': profile, 'method': method, 'budget_ratio': ratio, 'views_used': group[0]['views_used'],
                        'views_total': group[0]['views_total'], 'frames': len({r['sample_token'] for r in group}),
                        'scenes': len(scenes), **means,
                        'p95_delta_fde_m': float(np.quantile([r['delta_fde_m'] for r in group], .95)),
                        'delta_fde_ci_lo_m': float(np.quantile(resampled, .025)),
                        'delta_fde_ci_hi_m': float(np.quantile(resampled, .975))})
    return summary


def write_decision(output, summary, config, timings, covers):
    from extract import save_json

    full = next(r for r in summary if r['rig_id'] == 'all' and r['method'] == 'Full')
    if full['fde_m'] <= 0:
        raise ValueError('Relative FDE threshold requires positive mean full baseline FDE')
    oracle = {r['budget_ratio']: r for r in summary if r['rig_id'] == 'all' and r['method'] == 'Token-L2 Oracle'}
    gate = {}
    for ratio in (config['primary_budget'], config['fallback_budget']):
        row = oracle[ratio]
        criteria = {'relative_l2': row['relative_l2'] <= config['relative_l2_mean_max'],
                    'fde_absolute': row['delta_fde_m'] <= config['mean_fde_increase_max_m'],
                    'fde_relative': row['delta_fde_m'] / full['fde_m'] <= config['mean_fde_increase_max_fraction']}
        gate[str(ratio)] = {'pass': all(criteria.values()), 'criteria': criteria, 'metrics': row}
    selected = next((ratio for ratio, test in gate.items() if test['pass']), None)
    cover_lengths = [r['exact_cover_greedy_upper'] for r in covers]
    data = {'gate_a_pass': selected is not None, 'selected_budget_ratio': float(selected) if selected else None,
            'checks': gate, 'full': full, 'test_scope': 'development only, six scenes with two calibration profiles',
            'exact_cover_sizes': cover_lengths, 'exact_minimum_certified_frames': sum(r['exact_min_proven'] for r in covers),
            'configuration': config, 'timing': timings}
    save_json(output / 'gate_a.json', data)
    limits = (f"mean relative L2 ≤ {config['relative_l2_mean_max']}, "
              f"mean FDE increase ≤ {config['mean_fde_increase_max_m']:.2f} m "
              f"and ≤ {config['mean_fde_increase_max_fraction']:.0%}")
    lines = ['# Per-frame view selection', '',
             'Each oracle uses the full encoding. Recorded paths enter evaluation only.', '',
             f'The development criteria require {limits}.', '',
             '| Token-L2 budget | Views | Relative L2 | ADE (m) | FDE (m) | ΔFDE (m) |',
             '|---|---:|---:|---:|---:|---:|']
    for ratio, r in sorted(oracle.items()):
        lines.append(f"| {ratio:.0%} | {r['views_used']}/{r['views_total']} | {r['relative_l2']:.4f} | "
                     f"{r['ade_m']:.3f} | {r['fde_m']:.3f} | {r['delta_fde_m']:+.3f} |")
    lines.extend(['', f"Greedy upper bounds for exact pooling ranged from {min(cover_lengths)} to "
                  f"{max(cover_lengths)} views. The bounds agreed on "
                  f"{data['exact_minimum_certified_frames']} of {len(covers)} frames.", '',
                  f"Selected budget for fixed-list evaluation is {float(selected):.0%}."
                  if selected else 'Neither evaluated budget qualified for fixed-list evaluation.'])
    (output / 'oracle_decision.md').write_text('\n'.join(lines)+'\n')
    return data


def main():
    from extract import write_csv
    from smoke_rigsieve import CHECKPOINT, CHECKPOINT_SHA256, PROJECT_ROOT, load_cpu_planner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('oracle_config.json'))
    parser.add_argument('--checkpoint', type=Path, default=PROJECT_ROOT/'runs'/CHECKPOINT)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    begin = perf_counter()
    output = args.output
    config = json.loads(args.config.read_text())
    if not (output/'extraction_summary.json').is_file():
        raise ValueError('Run extract.py to verify and cache all development frames first')
    profiles = json.loads((output/'view_manifest.json').read_text())['profiles']
    dev = [r for r in json.loads((output/'dataset_split.json').read_text())['frames'] if r['split'] == 'dev']
    planner = load_cpu_planner(args.checkpoint)
    attribution, covers, curves, rows, timing = [], [], [], [], []
    with torch.inference_mode():
        for index, frame in enumerate(dev, 1):
            cache = torch.load(output/'per_view_tokens'/f'{frame["sample_token"]}.pt', weights_only=True, map_location='cpu')
            if cache['checkpoint_sha256'] != CHECKPOINT_SHA256 or any(cache[k] != frame[k] for k in ('sample_token', 'scene', 'rig_id', 'timestamp_us')):
                raise ValueError('Cache matches neither the locked checkpoint nor the development split')
            rows.extend(evaluate_frame(cache, planner, profiles[frame['rig_id']], config, attribution, curves, covers, timing))
            if index % 10 == 0:
                print(f'Oracle scored {index}/{len(dev)} frames in {perf_counter()-begin:.1f} s.', flush=True)
    write_csv(output/'view_attribution.csv', attribution)
    camera_totals = {}
    for row in attribution:
        key = row['sample_token'], row['source_camera']
        total = camera_totals.setdefault(key, {name: row[name] for name in ('sample_token', 'scene', 'rig_id', 'source_camera')})
        total['winner_share_ties_split'] = total.get('winner_share_ties_split', 0) + row['winner_share_ties_split']
        total['unique_max_cells'] = total.get('unique_max_cells', 0) + row['unique_max_cells']
    write_csv(output/'camera_attribution.csv', list(camera_totals.values()))
    write_csv(output/'critical_cover.csv', covers)
    write_csv(output/'coverage_by_frame_and_budget.csv', curves)
    write_csv(output/'oracle_sweep.csv', rows)
    write_csv(output/'oracle_timing.csv', timing)
    summary = summarize(rows, config)
    write_csv(output/'oracle_summary.csv', summary)
    value = write_decision(output, summary, config, {'analysis_wall_s': perf_counter()-begin,
                                                     'median_cached_oracle_decoder_ms': float(np.median([x['decoder_ms'] for x in timing]))}, covers)
    print(json.dumps({k: v for k, v in value.items() if k != 'exact_cover_sizes'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
