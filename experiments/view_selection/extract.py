"""Check model and pooling parity, then cache the development views."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch
from lord.geometry.tiling import fixed_grid_tile_specs
from lord.geometry.virtual_pinhole import tile_grid
from lord.views import PATCH

from eval_nuscenes_oracle import ego_inputs
from nuscenes_mini import CAMERAS, INTERVAL_S, NuScenesMini, pose_matrix
from smoke_lord import DINOV2_REPO
from smoke_rigsieve import AGENT_CONFIG, CHECKPOINT, CHECKPOINT_SHA256, PROJECT_ROOT, load_cpu_planner
from pooling import pool_views


SEED = 42
ATOL = 1e-5
RTOL = 1e-4
SINGLE_VIEW_POOL_ATOL = 2e-4


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()


def configure(args):
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    upstream = PROJECT_ROOT / 'external/lord'
    environment = {'python': platform.python_version(), 'pytorch': str(torch.__version__), 'numpy': np.__version__,
                   'opencv': cv2.__version__, 'os': platform.platform(), 'device': 'cpu', 'dtype': 'float32',
                   'cuda_available': torch.cuda.is_available(), 'batch_size': 1, 'torch_threads': torch.get_num_threads(),
                   'opencv_threads': cv2.getNumThreads(), 'seed': SEED, 'deterministic_algorithms': True,
                   'upstream_sha': git(upstream, 'rev-parse', 'HEAD'), 'upstream_status': git(upstream, 'status', '--short'),
                   'checkpoint_sha256': CHECKPOINT_SHA256, 'dino_repository': DINOV2_REPO,
                   'existing_worktree_status': git(PROJECT_ROOT, 'status', '--short'),
                   'peak_memory_definition': 'process peak RSS on Linux; cumulative from process start',
                   'weights_terms': 'LoRD NOTICE: released weights for non-commercial use',
                   'dataset_terms': 'nuScenes v1.0-mini, research evaluation; dataset terms apply'}
    (args.output / 'environment.txt').write_text(''.join(f'{k} = {v!r}\n' for k, v in environment.items()))
    (args.output / 'upstream.diff').write_text(git(upstream, 'diff', 'HEAD') + '\n')
    (args.output / 'planning_config.yaml').write_text(AGENT_CONFIG.read_text())
    source_paths = sorted(path for folder in ('src', 'experiments', 'tests')
                          for path in (PROJECT_ROOT / folder).rglob('*.py'))
    save_json(args.output / 'source_hashes.json',
              {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in source_paths})
    return environment


def validate_references(frames, reference):
    with (reference / 'per_sample.csv').open() as handle:
        identity = list(dict.fromkeys((r['scene'], r['sample_token'], int(r['timestamp_us'])) for r in csv.DictReader(handle)))
    if [(f.scene, f.sample_token, f.timestamp_us) for f in frames] != identity:
        raise ValueError('The selected dataset frames differ from the previous yaw sweep')
    with (reference / 'trajectories.jsonl').open() as stream:
        paths = {r['sample_token']: r for r in map(json.loads, stream)}
    return paths


def geometry(dataset, frames, config, output):
    profiles = {}
    frame_profiles = {}
    layout_cache = {}
    n_h, n_w = map(int, config.tile_patches)
    for frame in frames:
        signature = []
        for camera in CAMERAS:
            record = frame.image_records[camera]
            cal = dataset.calibration[record['calibrated_sensor_token']]
            signature.append({'camera': camera, 'image_wh': [record['width'], record['height']],
                              'K_source': cal['camera_intrinsic'], 'camera_to_ego': pose_matrix(cal).tolist()})
        key = json.dumps(signature, sort_keys=True, separators=(',', ':'))
        if key not in layout_cache:
            rig = 'rig-' + hashlib.sha256(key.encode()).hexdigest()[:12]
            views = []
            valid_masks = []
            counts = {}
            for source in signature:
                camera = source['camera']
                kw, kh = source['image_wh']
                K = np.asarray(source['K_source'])
                specs = fixed_grid_tile_specs(K[0, 0], kw, kh, n_w, n_h, config.tiling_focal, patch_size=PATCH)
                counts[camera] = len(specs)
                for tile in specs:
                    _, _, valid = tile_grid(tile, K, kw, kh)
                    ident = f'{rig}/{camera}/r{tile.row}c{tile.col}'
                    valid_masks.append(valid)
                    views.append({'view_id': ident, 'source_camera_id': camera, 'tile_index': len(views),
                                  'row': tile.row, 'column': tile.col, 'K_tile': tile.K_tile.tolist(),
                                  'tile_to_source_rotation': tile.R_tile.tolist(), 'yaw_deg': tile.psi_deg,
                                  'pitch_deg': tile.phi_deg, 'tile_image_wh': [tile.W_t, tile.H_t],
                                  'valid_pixel_fraction': float(valid.mean()), 'active': bool(valid.any())})
            if not all(v['active'] for v in views):
                raise ValueError('Upstream full baseline contains a wholly invalid tile. Inspect before proceeding.')
            np.savez_compressed(output / f'{rig}_valid_masks.npz', pixel_valid=np.stack(valid_masks))
            profiles[rig] = {'sources': signature, 'counts_by_camera': counts, 'views': views,
                             'pixel_masks': f'{rig}_valid_masks.npz', 'pixel_mask_layout': '[view,height,width]',
                             'outside_image_filled_by_upstream': 'image channel mean; partial tiles retained'}
            layout_cache[key] = rig
        frame_profiles[frame.sample_token] = layout_cache[key]
    return profiles, frame_profiles


def split_scenes(frames, frame_profiles, output):
    by_profile = defaultdict(set)
    for frame in frames:
        by_profile[frame_profiles[frame.sample_token]].add(frame.scene)
    if len(set.union(*map(set, by_profile.values()))) != sum(map(len, by_profile.values())):
        raise ValueError('A scene contains multiple rig profiles; choose a scene-blocked split explicitly')
    rng = np.random.default_rng(SEED)
    development = set()
    for _, scenes in sorted(by_profile.items()):
        development.update(rng.permutation(sorted(scenes))[:round(len(scenes)*0.6)].tolist())
    records = [{'sample_token': f.sample_token, 'scene': f.scene, 'timestamp_us': f.timestamp_us,
                'rig_id': frame_profiles[f.sample_token], 'split': 'dev' if f.scene in development else 'holdout'} for f in frames]
    dev = [f for f in frames if f.scene in development]
    if len(development) != 6 or len(dev) != 60 or len(frames) != 100:
        raise ValueError('Expected a balanced 6-scene/4-scene split on the original 100 frames')
    save_json(output / 'dataset_split.json', {'seed': SEED, 'strategy': 'scene split stratified by rig calibration',
                                             'dev_scenes': sorted(development), 'frames': records})
    return dev


def compare(left, right, atol=ATOL):
    right = torch.as_tensor(right, dtype=left.dtype, device=left.device)
    difference = left - right
    return {'max_abs': float(difference.abs().max()),
            'relative_l2': float(torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(right).clamp(min=1e-12)),
            'allclose': bool(torch.allclose(left, right, atol=atol, rtol=RTOL))}


def full_path(planner, views, ego):
    """Capture the tensors passed into upstream max pooling and the pooled projection input."""
    calls, pooled = [], []
    started = perf_counter()
    original = planner.hist_tokenizer.pool_views

    def capture(tokens, count):
        calls.append(tokens)
        return original(tokens, count)

    with (patch.object(planner.hist_tokenizer, 'pool_views', side_effect=capture),
          planner.token_proj.register_forward_pre_hook(lambda module, args: pooled.append(args[0]))):
        result = planner({**ego, **views})
    if len(calls) != 1 or len(pooled) != 1:
        raise ValueError('Upstream did not use one pre-pool-to-projection path')
    return result, calls[0], pooled[0], (perf_counter() - started) * 1000


def read_frame(dataset, planner, frame, profiles, frame_profiles, previous):
    started = perf_counter()
    ray_height = float(planner._config.ray_origin_height_above_road)
    cameras = dataset.load_cameras(frame, ray_height)
    for camera in CAMERAS:
        _, intrinsics, pose = cameras[camera]
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), rtol=0, atol=1e-12)
        if np.linalg.det(pose[:3, :3]) < 0 or not np.isfinite(pose).all() or (np.diag(intrinsics) <= 0).any():
            raise ValueError(f'Invalid right-handed camera pose or intrinsics for {camera}')
    views, counts = planner.render(cameras)
    profile = profiles[frame_profiles[frame.sample_token]]
    if tuple(cameras) != CAMERAS or list(counts) != list(profile['counts_by_camera'].values()):
        raise ValueError('Rendered tiles differ from the geometry manifest')
    np.testing.assert_array_equal(frame.ground_truth_xy, previous[frame.sample_token]['ground_truth_xy'])
    return views, counts, ego_inputs(frame), (perf_counter() - started) * 1000


def paths_csv(frame, result, prior, repetition, steps):
    best = int(result['pdm_score'][0].argmax())
    return [{'repeat': repetition, 'sample_token': frame.sample_token, 'step': i+1, 'time_s': (i+1)*INTERVAL_S,
             'pred_x_m': float(point[0]), 'pred_y_m': float(point[1]), 'pred_heading_rad': float(point[2]),
             'previous_x_m': old[0], 'previous_y_m': old[1], 'gt_x_m': gt[0], 'gt_y_m': gt[1], 'proposal_index': best}
            for i, (point, old, gt) in enumerate(zip(result['trajectory'][0], prior, frame.ground_truth_xy, strict=True))
            if i < steps]


def assert_prediction(result, planner, prior):
    steps = int(planner._config.num_poses)
    for name in ('trajectory', 'pdm_score', 'proposals'):
        if not torch.isfinite(result[name]).all():
            raise ValueError(f'Nonfinite {name}')
    trajectory = result['trajectory']
    if trajectory.shape != (1, steps, 3) or trajectory.dtype != torch.float32 or trajectory.device.type != 'cpu':
        raise ValueError(f'Unexpected output {trajectory.shape}, {trajectory.dtype}, {trajectory.device}')
    historical = compare(trajectory[0], prior)
    if not historical['allclose']:
        raise ValueError(f'The upstream trajectory differs from the previous clean path: {historical}')
    return historical


def record_baseline(frame, views, ego, planner, args, previous, preprocessing_ms, env, counts):
    prior = previous[frame.sample_token]['clean']
    repeats, paths = [], []
    original = None
    for repeat in range(1, 4):
        result, tokens, pooled, elapsed = full_path(planner, views, ego)
        historical = assert_prediction(result, planner, prior)
        if original is None:
            original = (result, tokens, pooled)
        else:
            for name in ('trajectory', 'pdm_score'):
                torch.testing.assert_close(result[name], original[0][name], rtol=0, atol=0)
            torch.testing.assert_close(tokens, original[1], rtol=0, atol=0)
        repeats.append({'repeat': repeat, 'model_ms': elapsed, 'previous_path': historical,
                        'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
        paths.extend(paths_csv(frame, result, prior, repeat, int(planner._config.num_poses)))
    result, tokens, pooled = original
    trainable = sum(p.numel() for p in planner.parameters() if p.requires_grad)
    if trainable or planner.training or not torch.is_inference_mode_enabled():
        raise ValueError('Expected a frozen model in eval/inference mode')
    manifest = {**env, 'sample_token': frame.sample_token, 'scene': frame.scene, 'timestamp_us': frame.timestamp_us,
                'camera_count': len(CAMERAS), 'counts_by_camera': dict(zip(CAMERAS, counts, strict=True)),
                'per_view_shape': list(tokens.shape), 'pooled_shape': list(pooled.shape),
                'trainable_parameters': trainable, 'preprocess_ms': preprocessing_ms, 'repeats': repeats,
                'route_command': 'UNKNOWN', 'pose_interval_s': INTERVAL_S,
                'prediction_horizon_s': result['trajectory'].shape[1]*INTERVAL_S,
                'proposal_selection': 'max predicted DrivoR PDM score',
                'coordinates': 'rear-axle ego x forward, y left, z up; camera-local x right, y down, z forward',
                'ray_origin_height_above_road_m': float(planner._config.ray_origin_height_above_road),
                'tiling_focal_px': float(planner._config.tiling_focal), 'tile_patches': list(planner._config.tile_patches)}
    save_json(args.output / 'baseline_manifest.json', manifest)
    write_csv(args.output / 'baseline_predictions.csv', paths)
    print(f'Reference inference passed. Shape {list(tokens.shape)}, model ms {[round(r["model_ms"], 1) for r in repeats]}, '
          f'previous path max diff {max(r["previous_path"]["max_abs"] for r in repeats):.3g}.', flush=True)
    return original, manifest


def check_pooling_equivalence(frame, inputs, planner, baseline, rng, rows):
    views, counts, ego, _ = inputs
    full, tokens, official_pool = baseline
    count = len(tokens)
    half = rng.choice(count, size=(count+1)//2, replace=False).tolist()
    options = {'full': list(range(count)), 'one': [int(rng.integers(count))], 'half': sorted(half),
               'half_permuted': rng.permutation(half).tolist()}
    for name, ids in options.items():
        cached_pool = pool_views(tokens, ids, groups=counts)
        start = perf_counter()
        cached = planner.predict_pooled(cached_pool, ego)
        cached_ms = (perf_counter() - start) * 1000
        if name == 'full':
            direct_pool, direct, direct_ms = official_pool, full, None
        else:
            # Only these tiles are sent through the original DINO + LoRD + DrivoR forward.
            subset = {k: v[:, ids] for k, v in views.items()}
            direct_pools = []
            start = perf_counter()
            with planner.token_proj.register_forward_pre_hook(lambda module, args: direct_pools.append(args[0])):
                direct = planner({**ego, **subset})
            direct_ms = (perf_counter() - start) * 1000
            direct_pool = direct_pools[0]
        row = {'sample_token': frame.sample_token, 'scene': frame.scene, 'mode': name, 'views': len(ids),
               'view_indices': json.dumps(ids), 'cached_decode_ms': cached_ms, 'direct_model_ms': direct_ms,
               'pooled_atol': SINGLE_VIEW_POOL_ATOL if name == 'one' else ATOL,
               'pooled_strict_allclose': compare(cached_pool, direct_pool)['allclose']}
        ok = True
        for item, a, b in (('pooled', cached_pool, direct_pool), ('path', cached['trajectory'], direct['trajectory']),
                           ('score', cached['pdm_score'], direct['pdm_score'])):
            metrics = compare(a, b, atol=row['pooled_atol'] if item == 'pooled' else ATOL)
            ok &= metrics['allclose']
            row.update({f'{item}_{key}': value for key, value in metrics.items()})
        row['same_proposal'] = bool(cached['pdm_score'].argmax() == direct['pdm_score'].argmax())
        row['pass'] = ok and row['same_proposal']
        rows.append(row)
    torch.testing.assert_close(pool_views(tokens, rng.permutation(count)), official_pool, atol=0, rtol=0)


def cache_frame(output, frame, rig, counts, ego, result, tokens, pooled, timing):
    path = output / 'per_view_tokens' / (frame.sample_token + '.pt')
    pending = path.with_suffix('.tmp')
    torch.save({'sample_token': frame.sample_token, 'scene': frame.scene, 'timestamp_us': frame.timestamp_us,
                'rig_id': rig, 'camera_counts': counts, 'checkpoint_sha256': CHECKPOINT_SHA256,
                'view_tokens': tokens, 'full_pooled': pooled, 'full_path': result['trajectory'],
                'full_scores': result['pdm_score'], 'ground_truth_xy': torch.as_tensor(frame.ground_truth_xy),
                'ego': ego, 'timing_ms': timing}, pending)
    pending.replace(path)


@torch.inference_mode()
def run(args):
    started = perf_counter()
    env = configure(args)
    dataset = NuScenesMini(args.data)
    frames = dataset.select_frames(100)
    previous = validate_references(frames, args.reference)
    planner = load_cpu_planner(args.checkpoint)
    profiles, frame_profiles = geometry(dataset, frames, planner._config, args.output)
    save_json(args.output / 'view_manifest.json', {'profiles': profiles, 'pixel_mask_applied_to_tokens': False})
    dev = split_scenes(frames, frame_profiles, args.output)
    profiles_seen = set()
    test_frames = []
    for frame in dev:
        rig = frame_profiles[frame.sample_token]
        if rig not in profiles_seen:
            test_frames.append(frame)
            profiles_seen.add(rig)
    tested = {frame.sample_token for frame in test_frames}
    test_frames.extend([f for f in dev if f.sample_token not in tested][:3-len(test_frames)])
    if len(test_frames) != 3:
        raise ValueError('The pooling check requires three development frames from both rigs')
    print(f'Data verified: {len(frames)} frames, {len(set(f.scene for f in frames))} scenes, '
          f'{len(profiles)} calibration profiles, {len(dev)} development frames.', flush=True)
    args.output.joinpath('per_view_tokens').mkdir(exist_ok=True)
    rows = []
    rng = np.random.default_rng(SEED)
    completed = set()
    for frame_index, frame in enumerate(test_frames):
        inp = read_frame(dataset, planner, frame, profiles, frame_profiles, previous)
        views, counts, ego, prep = inp
        if frame_index == 0:
            baseline, manifest = record_baseline(frame, views, ego, planner, args, previous, prep, env, counts)
            elapsed = manifest['repeats'][0]['model_ms']
        else:
            result, tokens, pooled, elapsed = full_path(planner, views, ego)
            baseline = (result, tokens, pooled)
        result, tokens, pooled = baseline
        assert_prediction(result, planner, previous[frame.sample_token]['clean'])
        check_pooling_equivalence(frame, inp, planner, baseline, rng, rows)
        write_csv(args.output / 'pooling_equivalence.csv', rows)
        if not all(row['pass'] for row in rows):
            raise ValueError('Pooling equivalence failed. Inspect pooling_equivalence.csv')
        cache_frame(args.output, frame, frame_profiles[frame.sample_token], counts, ego, result, tokens, pooled,
                    {'preprocess': prep, 'upstream_model': elapsed})
        completed.add(frame.sample_token)
        print(f'Pooling check for frame {frame_index+1}/3 passed', flush=True)
    print('Pooling checks passed on three development frames (1-view, half, permuted half, full).', flush=True)
    for frame in dev:
        if frame.sample_token in completed:
            continue
        views, counts, ego, prep = read_frame(dataset, planner, frame, profiles, frame_profiles, previous)
        result, tokens, pooled, model_ms = full_path(planner, views, ego)
        assert_prediction(result, planner, previous[frame.sample_token]['clean'])
        torch.testing.assert_close(pool_views(tokens, groups=counts), pooled, rtol=0, atol=0)
        cache_frame(args.output, frame, frame_profiles[frame.sample_token], counts, ego, result, tokens, pooled,
                    {'preprocess': prep, 'upstream_model': model_ms})
        completed.add(frame.sample_token)
        if len(completed) % 10 == 0:
            print(f'Cached {len(completed)}/{len(dev)} development frames in {perf_counter()-started:.1f} s.', flush=True)
    save_json(args.output / 'extraction_summary.json', {'development_frames': len(completed),
                                                       'extraction_wall_s': perf_counter() - started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=PROJECT_ROOT / 'data/nuscenes-mini')
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=PROJECT_ROOT / 'runs' / CHECKPOINT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
