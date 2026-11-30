#!/bin/bash
#SBATCH --job-name=sam-ehr-v2
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-9%2
#SBATCH --output=logs/ehr-v2-%A_%a.out
#SBATCH --error=logs/ehr-v2-%A_%a.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts"
V1_DATA="$WORK/derived/multimodal"
V2_DATA="$WORK/derived/multimodal_v2"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

OUTCOMES=(pneumonia pneumothorax)

FEATURE_SETS=(
    original
    missingness
    missingness
    expanded
    expanded
)

CONFIGS=(
    regularized
    tuned
    regularized
    tuned
    regularized
)

OUTCOME="${OUTCOMES[$((SLURM_ARRAY_TASK_ID / 5))]}"
FEATURE_SET="${FEATURE_SETS[$((SLURM_ARRAY_TASK_ID % 5))]}"
CONFIG="${CONFIGS[$((SLURM_ARRAY_TASK_ID % 5))]}"

echo "Starting V2 EHR training"
echo "Outcome: $OUTCOME"
echo "Feature set: $FEATURE_SET"
echo "Configuration: $CONFIG"
date

"$PYTHON" train_ehr_only_v2.py \
    --data-dir "$V2_DATA" \
    --v1-dir "$V1_DATA" \
    --outcome "$OUTCOME" \
    --feature-set "$FEATURE_SET" \
    --config "$CONFIG" \
    --output-dir "$WORK/outputs/ehr_only_v2" \
    --n-jobs "$SLURM_CPUS_PER_TASK" \
    --seed 42

echo "V2 EHR training completed successfully"
date
