# Source from a job after changing to the repository root.
# Set PIPELINE_ENV to a prepared Conda prefix, or use the active environment.
if [[ -n ${PIPELINE_ENV:-${CONDA_PREFIX:-}} ]]; then
    prefix=${PIPELINE_ENV:-${CONDA_PREFIX:-}}
    PYTHON="$prefix/bin/python"
    export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
else
    PYTHON=${PYTHON:-python}
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
run() {
    if [[ ${PIPELINE_DRY_RUN:-0} == 1 ]]; then
        printf '%q ' "$PYTHON" "$@"; printf '\n'
    else
        "$PYTHON" "$@"
    fi
}
