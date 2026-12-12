# Source this file from the repository root in a Bash session.
if [[ ! -f src/rigsieve.py || ! -d experiments/view_selection ]]; then
    echo "Run 'source scripts/env.sh' from the AutoCam-RigSieve root." >&2
    return 1
fi
export PYTHONPATH="$PWD/src:$PWD/experiments:$PWD/experiments/camera_removal:$PWD/experiments/view_selection:$PWD/external/lord:$PWD/external/lord/planning/nav123d${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$PWD/.cache/torch"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
