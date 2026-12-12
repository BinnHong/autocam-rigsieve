"""Compile and freeze view manifests from the development cache only."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from extract import save_json, write_csv
from oracle import cover_order, token_metrics
from smoke_rigsieve import CHECKPOINT_SHA256


METHODS = ('Full', 'Random', 'Uniform', 'Geometry', 'Token-L2 Compiler', 'Winner-count', 'Coverage Compiler')


def array_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token_order(z, full):
    # Work across views in small chunks to bound the temporary array size.
    gaps = np.empty_like(z)
    np.subtract(full[None], z, out=gaps)
    np.square(gaps, out=gaps)
    denom = np.maximum(np.linalg.norm(full, axis=1), 1e-12)
    current = np.full_like(full, np.inf)
    remaining = np.arange(len(z))
    selected = []
    while len(remaining):
        loss = []
        for ids in np.array_split(remaining, math.ceil(len(remaining)/4)):
            error = np.minimum(current[None], gaps[ids]).sum(axis=2, dtype=np.float64)
            loss.extend((np.sqrt(error) / denom).mean(axis=1))
        index = int(np.argmin(loss))
        chosen = int(remaining[index])
        selected.append(chosen)
        current = np.minimum(current, gaps[chosen])
        remaining = np.delete(remaining, index)
    return selected


def uniform_order(profile):
    """Round-robin physical cameras, farthest-point grid sampling within each camera."""
    views = profile['views']
    per_camera = {camera: [v for v in views if v['source_camera_id'] == camera] for camera in profile['counts_by_camera']}
    ranks = []
    for camera_views in per_camera.values():
        angles = np.array([(v['yaw_deg'], v['pitch_deg']) for v in camera_views])
        candidates = list(range(len(angles)))
        selected = [candidates.pop(int(np.square(angles).sum(axis=1).argmin()))]
        while candidates:
            d2 = np.square(angles[candidates, None] - angles[None, selected]).sum(axis=2)
            selected.append(candidates.pop(int(d2.min(axis=1).argmax())))
        ranks.append([camera_views[i]['tile_index'] for i in selected])
    return [ranks[i][n] for n in range(max(map(len, ranks))) for i in range(len(ranks)) if n < len(ranks[i])]


def geometry_order(profile, samples):
    """Greedy coverage of fixed, approximately equal-area directions in ego coordinates."""
    z = 1 - 2*(np.arange(samples)+.5)/samples
    angle = np.arange(samples) * np.pi * (3-np.sqrt(5))
    radius = np.sqrt(1-z*z)
    directions = np.stack((radius*np.cos(angle), radius*np.sin(angle), z), axis=1)
    source_rotation = {item['camera']: np.asarray(item['camera_to_ego'])[:3, :3] for item in profile['sources']}
    candidates = []
    for view in profile['views']:
        rotation = source_rotation[view['source_camera_id']] @ np.asarray(view['tile_to_source_rotation'])
        xyz = directions @ rotation
        projection = xyz @ np.asarray(view['K_tile']).T
        w, h = view['tile_image_wh']
        depth = xyz[:, 2]
        candidates.append((depth > 0) & (projection[:, 0] >= 0) & (projection[:, 0] <= w*depth)
                          & (projection[:, 1] >= 0) & (projection[:, 1] <= h*depth))
    return cover_order(np.stack(candidates))


def load_profile_cache(root, frames, v):
    tokens = []
    for frame in frames:
        stored = torch.load(root/'per_view_tokens'/f'{frame["sample_token"]}.pt', weights_only=True, map_location='cpu')
        if stored['rig_id'] != frame['rig_id'] or stored['checkpoint_sha256'] != CHECKPOINT_SHA256:
            raise ValueError('Unexpected profile or checkpoint in compiler cache')
        tokens.append(stored['view_tokens'].numpy().reshape(v, -1))
    return np.stack(tokens, axis=1)


def compile_profile(root, rig, profile, frames, config, numerical):
    views = profile['views']
    z = load_profile_cache(root, frames, len(views))
    full = z.max(axis=0)
    tolerance = numerical['near_max_atol'] + numerical['near_max_rtol'] * np.abs(full)
    full_ids = list(range(len(views)))
    exact = z == full[None]
    tied_count = exact.sum(axis=0)
    winner_shares = np.array([(v / tied_count).sum() for v in exact])
    winners = sorted(full_ids, key=lambda index: (-float(winner_shares[index]), index))
    del exact, tied_count
    near = (full[None] - z) <= tolerance
    cover = cover_order(near.reshape(len(views), -1))
    del near
    orders = {'Full': [(None, full_ids)], 'Uniform': [(None, uniform_order(profile))],
              'Geometry': [(None, geometry_order(profile, config['geometry_sphere_rays']))],
              'Winner-count': [(None, winners)], 'Coverage Compiler': [(None, cover)],
              'Token-L2 Compiler': [(None, token_order(z, full))],
              'Random': [(seed, np.random.default_rng(seed).permutation(len(views)).tolist()) for seed in config['random_seeds']]}
    if not all(sorted(order) == full_ids for method in orders.values() for _, order in method):
        raise ValueError('A compiler order omits or repeats views')
    metrics, manifests = [], []
    for ratio in config['oracle_budgets']:
        count = math.ceil(len(views)*ratio)
        entries = []
        for method in METHODS:
            if ratio < 1 and method == 'Full':
                continue
            for seed, order in orders[method]:
                subset = sorted(order[:count])
                ids = [views[i]['view_id'] for i in subset]
                entries.append({'method': method, 'seed': seed, 'view_indices': subset, 'view_ids': ids})
                pooled = z[subset].max(axis=0)
                for f, expected, actual, tol in zip(frames, full, pooled, tolerance, strict=True):
                    l2, coverage, cosine = token_metrics(expected, actual, tol)
                    metrics.append({'rig_id': rig, 'scene': f['scene'], 'sample_token': f['sample_token'],
                                    'method': method, 'seed': seed, 'budget_ratio': ratio, 'views_used': count,
                                    'relative_l2': l2, 'coverage': coverage, 'cosine': cosine})
        filename = f'compiled_views_{rig}_{count:02}.json'
        save_json(root/filename, {'rig_id': rig, 'budget_ratio': ratio, 'views_total': len(views), 'view_count': count,
                                  'selected_order_is_canonical': True, 'entries': entries,
                                  'development_scenes': sorted({f['scene'] for f in frames}),
                                  'checkpoint_sha256': CHECKPOINT_SHA256})
        manifests.append(filename)
    return metrics, manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('selection_config.json'))
    args = parser.parse_args()
    root = args.output
    gate = json.loads((root/'gate_a.json').read_text())
    config = json.loads(args.config.read_text())
    if not gate['gate_a_pass'] or gate['selected_budget_ratio'] != config['primary_nominal_budget']:
        raise ValueError('The compiler requires the matching development oracle decision')
    if (root/'compiled_manifest_lock.json').exists():
        raise ValueError('A frozen holdout manifest already exists. Use a new output directory to repeat compilation.')
    split_path = root/'dataset_split.json'
    profiles_path = root/'view_manifest.json'
    split = json.loads(split_path.read_text())
    profiles = json.loads(profiles_path.read_text())['profiles']
    dev = defaultdict(list)
    for frame in split['frames']:
        if frame['split'] == 'dev':
            dev[frame['rig_id']].append(frame)
    started = perf_counter()
    rows, manifests = [], []
    for rig, frames in sorted(dev.items()):
        metrics, files = compile_profile(root, rig, profiles[rig], frames, config, gate['configuration'])
        rows.extend(metrics)
        manifests.extend(files)
        print(f'Selection for {rig}: {len(frames)} development frames, {len(files)} budgets, {perf_counter()-started:.1f} s.', flush=True)
    write_csv(root/'dev_metrics.csv', rows)
    save_json(root/'compile_config.yaml', config)  # JSON is valid YAML 1.2 and preserves the locked values.
    lock = {'files_sha256': {name: array_digest(root/name) for name in manifests}, 'dataset_split_sha256': array_digest(split_path),
            'view_manifest_sha256': array_digest(profiles_path), 'compile_config_sha256': array_digest(root/'compile_config.yaml'),
            'manifest_frozen_before_holdout': True, 'compile_wall_s': perf_counter()-started}
    save_json(root/'compiled_manifest_lock.json', lock)
    print(f'Froze {len(manifests)} manifests in {lock["compile_wall_s"]:.1f} s.', flush=True)


if __name__ == '__main__':
    main()
