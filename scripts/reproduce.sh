#!/usr/bin/env bash
# Run from the repository root. Only the explicitly requested study is run.
set -euo pipefail
source scripts/env.sh
export LORD_RUNS="$PWD/runs"
data=data/nuscenes-mini
camera=experiments/camera_removal
views=experiments/view_selection
reference=experiments/omission
fixed=runs/view_selection
sweep=runs/yaw_sweep
probe=runs/omission

fresh_directory() {
    if [[ -e "$1" || -L "$1" ]]; then
        echo "Output already exists at $1. Preserve it and start this step in a fresh checkout." >&2
        exit 1
    fi
    mkdir -p runs
    mkdir "$1"
}

case "${1:-help}" in
    sweep)
        python "$camera/eval_nuscenes_oracle.py" --data "$data" --camera CAM_FRONT \
            --yaw-deg 5 --output runs/front_plus5
        python "$camera/eval_nuscenes_oracle.py" --data "$data" --camera CAM_FRONT_LEFT \
            --yaw-deg 5 --output runs/left_plus5
        python "$camera/eval_nuscenes_yaw_sweep.py" --data "$data" \
            --front-plus5 runs/front_plus5 --left-plus5 runs/left_plus5 \
            --cameras CAM_FRONT CAM_BACK CAM_FRONT_LEFT CAM_FRONT_RIGHT \
            --angles -15 -10 -5 -3 -1 1 3 5 10 15 --output "$sweep"
        ;;
    cameras)
        python "$camera/eval_rigsieve_policy.py" --data "$data" --sweep "$sweep" --output runs/removal
        python "$camera/eval_rigsieve_camera_mask.py" --data "$data" \
            --signals runs/removal/signals.jsonl --output runs/mask.jsonl
        python "$camera/analyze_rigsieve_camera_importance.py" --policy runs/removal \
            --sweep "$sweep" --pixel-mask runs/mask.jsonl --output runs/importance
        ;;
    select)
        if [[ -e "$fixed" ]]; then
            echo "Use a fresh checkout for view selection to preserve existing results." >&2
            exit 1
        fi
        python "$views/extract.py" --reference "$sweep" --output "$fixed"
        python "$views/oracle.py" --output "$fixed"
        python "$views/compiler.py" "$fixed"
        python "$views/holdout.py" "$fixed" --reference "$sweep"
        python "$views/benchmark.py" "$fixed" --reference "$sweep"
        python "$views/report.py" "$fixed"
        ;;
    paired)
        python "$views/benchmark.py" "$fixed" --reference "$sweep" --paired-output runs/paired
        python scripts/summarize_views.py --selection "$fixed" --paired runs/paired \
            --output runs/paired/view_selection.json
        ;;
    restore)
        fresh_directory runs/restoration
        python -m restoration.run
        python -m restoration.margins
        python -m restoration.trace_check
        python -m restoration.stats
        python -m restoration.figures
        ;;
    prefixes)
        fresh_directory runs/early_exit
        python -m early_exit.collect
        python -m early_exit.evaluate
        ;;
    reference)
        fresh_directory "$probe"
        prefixes=$(python -c "from run_paths import study_dir; print(study_dir('early_exit'))")
        python "$reference/probe.py" --runs runs --out "$probe"
        python "$reference/evaluate.py" --prefixes "$prefixes" --run "$probe" --report "$probe/summary"
        python "$reference/explain.py" --runs runs --run "$probe"
        python "$reference/diagnostics.py" --prefixes "$prefixes" --run "$probe" --report "$probe/summary"
        ;;
    help|-h|--help)
        echo "Usage: bash scripts/reproduce.sh {sweep|cameras|select|paired|restore|prefixes|reference}"
        echo "Order: sweep -> select -> restore -> prefixes -> reference."
        echo "Optional after sweep: cameras. Optional after select: paired."
        ;;
    *)
        echo "Unknown study. Run bash scripts/reproduce.sh --help for the available commands." >&2
        exit 2
        ;;
esac
