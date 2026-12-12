"""Render the development coverage, attribution, and Oracle result figures."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


INK, MUTED, GRID, PAPER = '#173047', '#496273', '#dce6ed', '#f4f8fa'
COLORS = {'Token-L2 Oracle': '#14675d', 'Coverage Oracle': '#427aaa', 'Random': '#a35d46'}
CAMERAS = {'CAM_FRONT': 'Front', 'CAM_BACK': 'Rear', 'CAM_FRONT_LEFT': 'Front left', 'CAM_FRONT_RIGHT': 'Front right'}


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def header(fig, title, subtitle):
    fig.text(.072, .947, 'AutoCam-RigSieve', color='#14675d', fontsize=11, weight='bold')
    fig.text(.072, .877, title, color=INK, fontsize=19, weight='bold')
    fig.text(.072, .812, subtitle, color=MUTED, fontsize=10.5)


def axes_style(ax):
    ax.set_facecolor(PAPER)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis='y', color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', length=0, colors=MUTED)


def coverage_plot(root):
    coverage = read_csv(root/'coverage_by_frame_and_budget.csv')
    fig, ax = plt.subplots(figsize=(8.6, 5), facecolor=PAPER)
    fig.subplots_adjust(left=.105, right=.95, top=.74, bottom=.18)
    header(fig, 'How quickly do virtual views recover max-pooled cells?',
           'Greedy coverage in 60 development frames from 6 nuScenes Mini scenes')
    axes_style(ax)
    for tolerance, color, label in (('exact', '#14675d', 'Exact maximum'), ('near', '#427aaa', 'Within numeric tolerance')):
        scenes = defaultdict(lambda: defaultdict(list))
        for row in coverage:
            if row['tolerance'] == tolerance:
                scenes[row['scene']][int(row['views'])].append(float(row['coverage']))
        count = sorted(next(iter(scenes.values())))
        values = np.array([[np.mean(group[k]) for k in count] for group in scenes.values()])
        avg = values.mean(axis=0)
        ax.plot(count, avg, lw=2.2, color=color, label=label, linestyle='-' if tolerance == 'exact' else '--')
        ax.fill_between(count, values.min(axis=0), values.max(axis=0), alpha=.11, color=color, lw=0)
    for k in (12, 24, 36):
        ax.axvline(k, color='#a9bac4', linewidth=1, linestyle=':')
    ax.set_xlim(1, 47)
    ax.set_ylim(0, 1.025)
    ax.set_xticks([1, 12, 24, 36, 47])
    ax.set_xlabel('Virtual views retained (out of 47)', color=INK)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc='lower right', frameon=False, labelcolor=INK)
    fig.text(.072, .058, 'Bands span the six scene means. Near maximum uses atol 1e−5 and rtol 1e−4.', color=MUTED, fontsize=9.3)
    fig.savefig(root/'coverage_vs_budget.png', dpi=155)
    plt.close(fig)


def heatmap(root):
    data = read_csv(root/'view_attribution.csv')
    profiles = sorted({row['rig_id'] for row in data})
    groups = defaultdict(list)
    for row in data:
        groups[row['rig_id'], row['source_camera'], int(row['row']), int(row['column'])].append(float(row['winner_share_ties_split']))
    vmax = max(np.mean(values) for values in groups.values()) * 100
    fig, axs = plt.subplots(len(profiles), len(CAMERAS), figsize=(9.5, 6), facecolor=PAPER, squeeze=False)
    fig.subplots_adjust(left=.153, right=.9, top=.738, bottom=.134, wspace=.43, hspace=.55)
    header(fig, 'Which virtual views supply the pooled maxima?',
           'Mean share of token cells, split across tied winners within each frame')
    for i, rig in enumerate(profiles):
        for j, (camera, label) in enumerate(CAMERAS.items()):
            ax = axs[i, j]
            subset = {(y, x): float(np.mean(values)*100) for (r, c, y, x), values in groups.items() if (r, c) == (rig, camera)}
            matrix = np.array([[subset[y, x] for x in range(1+max(x for _, x in subset))] for y in range(1+max(y for y, _ in subset))])
            image = ax.imshow(matrix, vmin=0, vmax=vmax, cmap='Blues', aspect='equal')
            for (y, x), value in np.ndenumerate(matrix):
                ax.text(x, y, f'{value:.1f}', ha='center', va='center', color='white' if value > .66*vmax else INK, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(label, color=INK, fontweight='bold', fontsize=11)
            if j == 0:
                ax.set_ylabel(f'Profile {i+1}', color=INK, fontsize=10, rotation=0, ha='right', va='center', labelpad=12)
    scale = fig.add_axes([.92, .14, .013, .58])
    colorbar = fig.colorbar(image, cax=scale, format='%.1f%%')
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0, labelsize=8, colors=MUTED)
    fig.text(.072, .065, f'Profiles {profiles[0]} and {profiles[1]}. Tiles appear in camera grid order.', color=MUTED, fontsize=9)
    fig.savefig(root/'winner_heatmap.png', dpi=155)
    plt.close(fig)


def oracle_plot(root):
    data = [row for row in read_csv(root/'oracle_summary.csv') if row['rig_id'] == 'all']
    fig, axs = plt.subplots(1, 3, figsize=(12, 5.35), facecolor=PAPER)
    fig.subplots_adjust(left=.082, right=.96, top=.67, bottom=.205, wspace=.32)
    header(fig, 'How much can an offline per-frame Oracle retain?',
           'Frozen LoRD-S + DrivoR · CPU FP32 · 60 development frames · Full representation and trajectory as reference')
    plots = (('relative_l2', 'Relative token L2', .05), ('ade_m', 'ADE (m)', None), ('delta_fde_m', 'FDE change (m)', .2))
    for ax, (metric, label, rule) in zip(axs, plots, strict=True):
        axes_style(ax)
        ax.set_title(label, loc='left', color=INK, weight='bold', pad=8)
        if rule is not None:
            ax.axhline(rule, linestyle=':', color='#9e5e50', lw=1.3)
        if metric == 'delta_fde_m':
            ax.axhline(0, color='#8296a4', linewidth=1)
        for method, color in COLORS.items():
            rows = sorted((r for r in data if r['method'] == method), key=lambda r: int(r['views_used']))
            x = [int(r['views_used']) for r in rows]
            y = [float(r[metric]) for r in rows]
            ax.plot(x, y, color=color, marker='o', linewidth=1.8, markersize=4, label=method)
            if metric == 'delta_fde_m':
                ax.fill_between(x, [float(r['delta_fde_ci_lo_m']) for r in rows], [float(r['delta_fde_ci_hi_m']) for r in rows],
                                color=color, alpha=.11)
        ax.set_xticks([12, 24, 36, 47])
        ax.set_xlabel('Virtual views retained', color=MUTED)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc='upper left', bbox_to_anchor=(.067, .792), labelcolor=INK)
    fig.text(.072, .063, 'FDE change is paired against Full. Bands are scene bootstrap intervals. Dotted lines show the target thresholds.',
             fontsize=9.3, color=MUTED)
    fig.savefig(root/'oracle_curve.png', dpi=155)
    plt.close(fig)


def holdout_plot(root):
    rows = [r for r in read_csv(root/'holdout_summary.csv') if r['rig_id'] == 'all']
    palette = {'Random': '#a35d46', 'Uniform': '#596b93', 'Geometry': '#747b69',
               'Token-L2 Compiler': '#14675d', 'Winner-count': '#886da0',
               'Coverage Compiler': '#597f9d', 'Token-L2 Oracle': '#263c4a'}
    fig, axs = plt.subplots(1, 2, figsize=(10.7, 5.65), facecolor=PAPER)
    fig.subplots_adjust(left=.093, right=.95, top=.66, bottom=.22, wspace=.30)
    header(fig, 'Frozen view manifests on independent scenes',
           '40 frames · 4 holdout scenes · 2 calibrated rigs · Paired against the same full-view prediction')
    for ax, (metric, label, threshold) in zip(axs, (('relative_l2', 'Relative token L2', .05),
                                                    ('delta_fde_m', 'FDE change (m)', .2)), strict=True):
        axes_style(ax)
        ax.set_title(label, loc='left', color=INK, weight='bold')
        ax.axhline(threshold, color='#9e5e50', linestyle=':', linewidth=1.3)
        if metric == 'delta_fde_m':
            ax.axhline(0, color='#8296a4', linewidth=1)
        for method, color in palette.items():
            group = sorted((row for row in rows if row['method'] == method), key=lambda r: int(r['views_used']))
            ax.plot([int(r['views_used']) for r in group], [float(r[metric]) for r in group], color=color,
                    lw=2.5 if method == 'Token-L2 Compiler' else 1.2, marker='o', markersize=3,
                    linestyle='--' if method == 'Token-L2 Oracle' else '-', label=method)
            if metric == 'delta_fde_m' and method == 'Token-L2 Compiler':
                ax.fill_between([int(r['views_used']) for r in group], [float(r['delta_fde_ci_lo_m']) for r in group],
                                [float(r['delta_fde_ci_hi_m']) for r in group], color=color, alpha=.14)
        ax.set_xticks([12, 24, 36, 47])
        ax.set_xlabel('Virtual views retained', color=MUTED)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc='upper left', bbox_to_anchor=(.067, .793), labelcolor=INK)
    fig.text(.072, .062, 'The band is a 95% scene bootstrap interval for the Token-L2 Compiler. The Oracle reads every encoded view.',
             fontsize=9.1, color=MUTED)
    fig.savefig(root/'pareto_token_fde.png', dpi=155)
    plt.close(fig)


def latency_plots(root):
    data = json.loads((root/'gate_c.json').read_text())['timings']
    modes = ('Full', 'Token-L2 Compiler')
    stages = (('image_io_ms', 'Image I/O'), ('tiling_ms', 'Tiling'), ('geometry_ms', 'Rays'), ('vit_ms', 'ViT'),
              ('tokenizer_ms', 'Tokenizer'), ('planner_ms', 'DrivoR'), ('manifest_ms', 'Manifest'), ('pool_ms', 'Pooling'))
    colors = ('#92a1ab', '#76a7b3', '#546d88', '#14675d', '#427aaa', '#a35d46', '#d4b39a', '#9c86ad')
    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor=PAPER)
    fig.subplots_adjust(left=.19, right=.93, bottom=.26, top=.71)
    header(fig, 'Where the CPU time goes', 'Direct rendering and inference · Medians across 30 matched runs per method')
    axes_style(ax)
    left = np.zeros(len(modes))
    for (key, label), color in zip(stages, colors, strict=True):
        values = np.array([data[mode][key]/1000 for mode in modes])
        ax.barh(modes, values, left=left, color=color, label=label, height=.48)
        left += values
    ax.invert_yaxis()
    ax.set_xlabel('Median stage time (s)', color=MUTED)
    fig.legend(loc='lower left', bbox_to_anchor=(.075, .066), frameon=False, ncol=4, fontsize=8.9)
    fig.savefig(root/'runtime_breakdown.png', dpi=155)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor=PAPER)
    fig.subplots_adjust(left=.11, right=.94, bottom=.19, top=.71)
    header(fig, 'Direct CPU latency and trajectory error', 'FDE for the same ten benchmark frames · Median of 30 runs per method')
    axes_style(ax)
    for mode, color in zip(modes, ('#624880', '#14675d'), strict=True):
        ax.scatter(data[mode]['total_ms']/1000, data[mode]['fde_m'], color=color, s=74, label=mode)
    ax.set_xlabel('End-to-end wall time (s)', color=MUTED)
    ax.set_ylabel('FDE (m)', color=MUTED)
    ax.legend(frameon=False)
    fig.savefig(root/'latency_vs_fde.png', dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    root = parser.parse_args().output
    coverage_plot(root)
    heatmap(root)
    oracle_plot(root)
    if (root/'holdout_summary.csv').is_file():
        holdout_plot(root)
    if (root/'gate_c.json').is_file():
        latency_plots(root)


if __name__ == '__main__':
    main()
