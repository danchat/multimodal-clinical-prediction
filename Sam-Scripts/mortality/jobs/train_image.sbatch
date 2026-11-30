#!/bin/bash
#SBATCH --job-name=mort-image
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/image-%j.out
#SBATCH --error=logs/image-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts/mortality"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"
DATA="$WORK/derived/mortality"

cd "$WORK/v1"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

echo "Started: $(date)"
nvidia-smi

"$PYTHON" train_image_only.py \
    --data-dir "$DATA" \
    --outcome mortality_48h \
    --output-dir "$WORK/outputs/image_only/mortality_48h" \
    --epochs 3 \
    --batch-size 32 \
    --workers 4 \
    --lr 0.0001 \
    --folds 5 \
    --seed 42 \
    --weights imagenet \
    --selection-level image \
    --study-aggregation mean

echo "Finished: $(date)"
