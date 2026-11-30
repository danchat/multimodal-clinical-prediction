#!/bin/bash
#SBATCH --job-name=sam-ehr
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ehr-%j.out
#SBATCH --error=logs/ehr-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts"
DATA="$WORK/derived/multimodal"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

for OUTCOME in pneumonia pneumothorax; do

    echo "Training EHR-only model: $OUTCOME"
    date

    "$PYTHON" train_ehr_only.py \
        --data-dir "$DATA" \
        --outcome "$OUTCOME" \
        --config tuned \
        --output-dir "$WORK/outputs/ehr_only/$OUTCOME" \
        --n-folds 5 \
        --seed 42 \
        --n-jobs "$SLURM_CPUS_PER_TASK"

done

echo "EHR-only training complete"
date
