#!/bin/bash
#SBATCH --job-name=sam-late
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/late-%j.out
#SBATCH --error=logs/late-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

for OUTCOME in pneumonia pneumothorax; do

    echo "Starting late fusion: $OUTCOME"
    date

    "$PYTHON" late_fusion.py \
        --outcome "$OUTCOME" \
        --image-dir "$WORK/outputs/image_only/$OUTCOME" \
        --ehr-dir "$WORK/outputs/ehr_only/$OUTCOME" \
        --config tuned \
        --image-weight 0.5 \
        --output-dir "$WORK/outputs/late_fusion/$OUTCOME" \
        --n-folds 5

    echo "Late fusion complete: $OUTCOME"
    date

done
