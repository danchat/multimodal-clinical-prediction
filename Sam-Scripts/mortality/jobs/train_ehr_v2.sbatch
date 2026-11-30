#!/bin/bash
#SBATCH --job-name=mort-ehr-v2
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-4%2
#SBATCH --output=logs/ehr-v2-%A_%a.out
#SBATCH --error=logs/ehr-v2-%A_%a.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts/mortality"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

V1_DATA="$WORK/derived/mortality"
V2_DATA="$WORK/derived/mortality_v2"

cd "$WORK/v2"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

FEATURE_SETS=(original missingness missingness expanded expanded)
CONFIGS=(regularized baseline regularized baseline regularized)

FEATURE_SET="${FEATURE_SETS[$SLURM_ARRAY_TASK_ID]}"
CONFIG="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"

echo "Started: $(date)"
echo "Feature set: $FEATURE_SET"
echo "Configuration: $CONFIG"

"$PYTHON" train_mortality_ehr_only_v2.py \
    --data-dir "$V2_DATA" \
    --v1-dir "$V1_DATA" \
    --outcome mortality_48h \
    --feature-set "$FEATURE_SET" \
    --config "$CONFIG" \
    --output-dir "$WORK/outputs/v2/ehr_only" \
    --n-jobs "$SLURM_CPUS_PER_TASK" \
    --seed 42

echo "Finished: $(date)"
