#!/bin/bash
#SBATCH --job-name=sam-late-v2
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/late-v2-%j.out
#SBATCH --error=logs/late-v2-%j.err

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

    echo "Starting late fusion V2: $OUTCOME"
    date

    "$PYTHON" late_fusion_v2.py \
        --outcome "$OUTCOME" \
        --image-dir "$WORK/outputs/image_only/$OUTCOME" \
        --ehr-dir "$WORK/outputs/ehr_only_v2/$OUTCOME/expanded" \
        --config regularized \
        --image-weight 0.5 \
        --output-dir "$WORK/outputs/late_fusion_v2/$OUTCOME" \
        --n-folds 5

done

echo "Late fusion V2 completed"
date
