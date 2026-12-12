"""Benchmark tile pruning before reprojection and ViT on the CPU."""
# render_selected adapts lord/views.py to reproject only selected tiles.
# LoRD. Copyright 2026 Valeo Comfort and Driving Assistance - valeo.ai.
# Adapted under Apache-2.0. See NOTICE.md and LICENSES/Apache-2.0.txt.

import argparse
import json
import os
import platform
from pathlib import Path
import resource
from threading import Event, Thread
from time import perf_counter

import cv2
import numpy as np
import torch
from lord.geometry.tiling import fixed_grid_tile_specs
from lord.geometry.virtual_pinhole import render_tiles
from lord.views import MEAN, PATCH, STD, plucker_rays

from compiler import array_digest
from eval_nuscenes_oracle import ego_inputs
from extract import compare, save_json, validate_references, write_csv
from holdout import PRIMARY, locked_inputs
from nuscenes_mini import CAMERAS, NuScenesMini
from oracle import trajectory_metrics
from smoke_rigsieve import CHECKPOINT, CHECKPOINT_SHA256, PROJECT_ROOT, load_cpu_planner


MODES = ('Full', PRIMARY)


def cpu_details():
    """Record resources visible to this process, without hostnames or user identifiers."""
    cpuinfo = Path('/proc/cpuinfo').read_text()
    model = next((line.split(':', 1)[1].strip() for line in cpuinfo.splitlines()
                  if line.startswith('model name') and ':' in line), 'unknown')
    quota = Path('/sys/fs/cgroup/cpu.max')
    cores = None
    if quota.is_file():
        limit, period = quota.read_text().split()
        if limit != 'max':
            cores = int(limit) / int(period)
    return {'cpu_model': model, 'architecture': platform.machine(),
            'affinity_count': len(os.sched_getaffinity(0)), 'cpu_quota': cores,
            'opencv': cv2.__version__, 'opencv_threads': cv2.getNumThreads(),
            'numpy': np.__version__, 'torch_interop_threads': torch.get_num_interop_threads()}


def render_selected(cameras, config, selected):
    """Render selected TileSpecs using LoRD rig_views conventions (Apache-2.0, see NOTICE.md)."""
    n_h, n_w = map(int, config.tile_patches)
    rendered, tile_intrinsics, ray_to_tiles = [], [], []
    index = 0
    for camera in CAMERAS:
        image, intrinsics, camera_pose = cameras[camera]
        height, width = image.shape[:2]
        specs = fixed_grid_tile_specs(intrinsics[0, 0], width, height, n_w, n_h, config.tiling_focal, patch_size=PATCH)
        selected_specs = [spec for i, spec in enumerate(specs, index) if i in selected]
        index += len(specs)
        if not selected_specs:
            continue
        for spec, (tile, _) in zip(selected_specs, render_tiles(image, intrinsics, selected_specs, allow_upsample=True), strict=True):
            tile_to_camera = np.eye(4)
            tile_to_camera[:3, :3] = spec.R_tile
            pixels = (tile.astype(np.float32) / 255.0 - MEAN) / STD
            rendered.append(torch.from_numpy(pixels).permute(2, 0, 1))
            tile_intrinsics.append(spec.K_tile)
            ray_to_tiles.append(np.linalg.inv(camera_pose @ tile_to_camera))
    if len(rendered) != len(selected) or not rendered:
        raise ValueError('Unexpected number of rendered tiles')
    images = torch.stack(rendered)
    start = perf_counter()
    rays = plucker_rays(tile_intrinsics, ray_to_tiles, n_w*PATCH, n_h*PATCH)
    return images, rays, (perf_counter() - start)*1000


def manifest_selection(root, rig, expected_hash, count):
    path = root/f'compiled_views_{rig}_{count:02}.json'
    if array_digest(path) != expected_hash:
        raise ValueError('Timed manifest changed after it was locked')
    manifest = json.loads(path.read_text())
    row = next(x for x in manifest['entries'] if x['method'] == PRIMARY)
    return set(row['view_indices'])


def sampled_rss_mib():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) / 1024
    raise ValueError('Process RSS unavailable')


@torch.inference_mode()
def direct_predict(root, dataset, planner, frame, rig, vi, n_selected, expected_hash, mode, ego):
    start = perf_counter()
    ids = set(range(vi)) if mode == 'Full' else manifest_selection(root, rig, expected_hash, n_selected)
    after_manifest = perf_counter()
    cameras = dataset.load_cameras(frame, float(planner._config.ray_origin_height_above_road))
    after_io = perf_counter()
    images, rays, ray_ms = render_selected(cameras, planner._config, ids)
    after_tiling = perf_counter()
    if len(images) != (vi if mode == 'Full' else n_selected):
        raise ValueError('ViT input count does not match the compiled view budget')
    patches = planner.hist_image_model.forward_features(images)['x_norm_patchtokens']
    after_vit = perf_counter()
    view_tokens = planner.hist_tokenizer(patches, rays, merge_views=-1)
    after_tokenizer = perf_counter()
    tokens = view_tokens.amax(dim=0, keepdim=True)
    after_pool = perf_counter()
    result = planner.predict_pooled(tokens, ego)
    finish = perf_counter()
    stages = {'manifest_ms': (after_manifest-start)*1000, 'image_io_ms': (after_io-after_manifest)*1000,
              'tiling_ms': (after_tiling-after_io)*1000-ray_ms, 'geometry_ms': ray_ms,
              'vit_ms': (after_vit-after_tiling)*1000, 'tokenizer_ms': (after_tokenizer-after_vit)*1000,
              'pool_ms': (after_pool-after_tokenizer)*1000, 'planner_ms': (finish-after_pool)*1000,
              'encoder_ms': (after_tokenizer-after_tiling)*1000, 'total_ms': (finish-start)*1000,
              'vit_calls': 1, 'views_rendered': len(images), 'views_encoded': len(images)}
    return tokens, result, stages


def timed_prediction(*args):
    observed = [sampled_rss_mib()]
    finished = Event()

    def sample_memory():
        while not finished.wait(.04):
            observed.append(sampled_rss_mib())

    sampler = Thread(target=sample_memory, daemon=True)
    sampler.start()
    try:
        pooled, result, timing = direct_predict(*args)
    finally:
        finished.set()
        sampler.join()
    timing['sampled_peak_rss_mib'] = max(*observed, sampled_rss_mib())
    timing['process_high_water_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    return pooled, result, timing


def evaluate_timing(rows, gate, config, root, *, replication=False):
    fields = ('manifest_ms', 'image_io_ms', 'tiling_ms', 'geometry_ms', 'vit_ms', 'tokenizer_ms', 'pool_ms',
              'planner_ms', 'encoder_ms', 'total_ms', 'sampled_peak_rss_mib')
    summary = {}
    for mode in MODES:
        group = [r for r in rows if r['mode'] == mode and not r['warmup']]
        summary[mode] = {k: float(np.median([row[k] for row in group])) for k in fields}
        for metric in ('ade_m', 'fde_m'):
            summary[mode][metric] = float(np.mean([row[metric] for row in group]))
    comparisons = {}
    for metric in ('total_ms', 'encoder_ms'):
        full, subset = (summary[m][metric] for m in MODES)
        comparisons[f'{metric}_reduction_fraction'] = (full-subset)/full
    full_fde = summary['Full']['fde_m']
    benchmark_delta_fde = summary[PRIMARY]['fde_m'] - full_fde
    benchmark_fraction = benchmark_delta_fde / full_fde if full_fde > 0 else None
    benchmark_targets = {
        'passes_absolute_fde_target': benchmark_delta_fde <= config['mean_fde_increase_max_m'],
        'passes_relative_fde_target': benchmark_fraction is not None and benchmark_fraction <= config['mean_fde_increase_max_fraction'],
        'delta_fde_m': benchmark_delta_fde, 'delta_fde_fraction': benchmark_fraction,
        'frames': len({r['sample_token'] for r in rows if not r['warmup']})
    }
    if replication:
        # This is a descriptive follow-up. Never change the original timing decision.
        final = {'frames': benchmark_targets['frames'], 'delta_fde_m': benchmark_delta_fde,
                 'timings': summary, **comparisons}
        save_json(root/'timing_summary.json', final)
        print(json.dumps(final, indent=2), flush=True)
        return
    final = {'gate_c_pass': gate['gate_b_pass'] and comparisons['total_ms_reduction_fraction'] > 0 and
             comparisons['encoder_ms_reduction_fraction'] >= config['gate_c_min_encoder_reduction'],
             'gate_b_pass': gate['gate_b_pass'], 'min_encoder_reduction': config['gate_c_min_encoder_reduction'],
             'gate_c_accuracy_scope': 'the complete 40-frame holdout',
             'same_frame_benchmark_accuracy': benchmark_targets,
             'timings': summary, **comparisons}
    save_json(root/'gate_c.json', final)
    print(json.dumps(final, indent=2), flush=True)


@torch.inference_mode()
def run(args):
    root = args.output
    replication = args.paired_output is not None
    output = args.paired_output if replication else root
    if replication and output.exists():
        raise FileExistsError(f'Choose a new paired output directory: {output}')
    config, profiles, split, manifests = locked_inputs(root)
    gate = json.loads((root/'gate_b.json').read_text())
    if not gate['gate_b_pass']:
        raise ValueError('Benchmarking requires a successful held-out evaluation')
    profile_for = {r['sample_token']: r['rig_id'] for r in split}
    holdout_ids = {r['sample_token'] for r in split if r['split'] == 'holdout'}
    lock = json.loads((root/'compiled_manifest_lock.json').read_text())
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(config['seed'])
    torch.use_deterministic_algorithms(True)
    dataset = NuScenesMini(args.data)
    frames = dataset.select_frames(100)
    validate_references(frames, args.reference)
    holdout = [f for f in frames if f.sample_token in holdout_ids]
    if len(holdout) != 40 or {f.sample_token for f in holdout} != holdout_ids:
        raise ValueError('Expected all 40 distinct held-out frames')
    measured, warmup = (holdout if replication else holdout[:10]), holdout[10:13]
    planner = load_cpu_planner(args.checkpoint)
    settings = {**cpu_details(), 'checkpoint_sha256': CHECKPOINT_SHA256,
                'python': platform.python_version(), 'torch': str(torch.__version__),
                'scope': 'paired_holdout' if replication else 'original_subset',
                'manifest_lock_sha256': array_digest(root/'compiled_manifest_lock.json'),
                'device': 'cpu', 'dtype': 'float32', 'threads': torch.get_num_threads(), 'batch_size': 1,
                'timing_source': 'perf_counter', 'image_io': 'same camera JPEG reads in both modes',
                'prefetch_jpegs_before_each_pair': replication,
                'memory': 'per-inference sampled process RSS (40 ms) and cumulative process high-water RSS',
                'measured_sample_tokens': [f.sample_token for f in measured], 'warmup_sample_tokens': [f.sample_token for f in warmup],
                'repeats': 3, 'warmup_per_mode': 3, 'physical_camera_readout': '4 cameras in both arms',
                'pruning_boundary': 'selected TileSpecs only, before upstream reprojection / DINO / LoRD tokenizer'}
    if replication:
        output.mkdir(parents=True, exist_ok=False)
    save_json(output/'benchmark_env.json', settings)
    rows = []
    plan = [(0, warmup), *((repeat, measured) for repeat in range(1, 4))]
    for repeat, group in plan:
        for index, frame in enumerate(group):
            rig = profile_for[frame.sample_token]
            view_count = len(profiles[rig]['views'])
            entry = next(row for row in manifests[rig][config['primary_nominal_budget']] if row['method'] == PRIMARY)
            selected = entry['view_indices']
            key = f'compiled_views_{rig}_{len(selected):02}.json'
            cache = torch.load(root/'holdout'/'per_view_tokens'/f'{frame.sample_token}.pt', weights_only=True, map_location='cpu')
            identity = (frame.sample_token, frame.scene, frame.timestamp_us, rig, CHECKPOINT_SHA256)
            if tuple(cache[k] for k in ('sample_token','scene','timestamp_us','rig_id','checkpoint_sha256')) != identity:
                raise ValueError('Cached inputs do not match this frame and checkpoint')
            np.testing.assert_array_equal(cache['ground_truth_xy'].numpy(), frame.ground_truth_xy)
            ego = cache['ego']
            for name, expected_value in ego_inputs(frame).items():
                torch.testing.assert_close(ego[name], expected_value, rtol=0, atol=0)
            if replication:
                # Both arms still read and decode the same JPEGs inside the timer.
                for camera in CAMERAS:
                    (dataset.root / frame.image_records[camera]['filename']).read_bytes()
            for mode in (MODES if (repeat+index) % 2 == 0 else MODES[::-1]):
                expected = cache['full_pooled'] if mode == 'Full' else cache['view_tokens'][selected].amax(dim=0, keepdim=True)
                pooled, result, timing = timed_prediction(root, dataset, planner, frame, rig, view_count, len(selected),
                                                          lock['files_sha256'][key], mode, ego)
                reference = planner.predict_pooled(expected, ego)
                checks = {'pooled': compare(pooled, expected), 'path': compare(result['trajectory'], reference['trajectory'])}
                if not all(s['allclose'] for s in checks.values()) or not torch.equal(result['pdm_score'].argmax(), reference['pdm_score'].argmax()):
                    raise ValueError(f'Direct and cached predictions differ for {frame.sample_token}: {checks}')
                ade, fde = trajectory_metrics(result['trajectory'][0].numpy(), frame.ground_truth_xy)
                rows.append({'sample_token': frame.sample_token, 'scene': frame.scene, 'rig_id': rig, 'repeat': repeat,
                             'warmup': repeat == 0, 'mode': mode, 'ade_m': float(ade), 'fde_m': float(fde),
                             'pooled_error_max': checks['pooled']['max_abs'], 'path_error_max': checks['path']['max_abs'], **timing})
            write_csv(output/'latency.csv', rows)
            if replication and (index+1) % 5 == 0:
                print(f'Repeat {repeat}/3 · {index+1}/{len(group)} pairs', flush=True)
        print(f'Benchmark {"warmups" if repeat == 0 else f"repeat {repeat}/3"} complete.', flush=True)
    evaluate_timing(rows, gate, config, output, replication=replication)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data', type=Path, default=PROJECT_ROOT/'data/nuscenes-mini')
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--paired-output', type=Path, metavar='NEW_DIRECTORY',
                        help='Measure all 40 held-out frames separately from the original ten-frame run')
    parser.add_argument('--checkpoint', type=Path, default=PROJECT_ROOT/'runs'/CHECKPOINT)
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
