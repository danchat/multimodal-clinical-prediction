#!/bin/bash
#SBATCH --job-name=mort-early-v1
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=logs/early-v1-%j.out
#SBATCH --error=logs/early-v1-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts/mortality"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

DATA="$WORK/derived/mortality"
CACHE="$WORK/derived/embedding_cache"

cd "$WORK/v1"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

echo "Started: $(date)"
nvidia-smi

"$PYTHON" early_fusion.py \
    --outcome mortality_48h \
    --data-dir "$DATA" \
    --image-checkpoint-dir "$WORK/outputs/image_only/mortality_48h" \
    --output-dir "$WORK/outputs/v1/early_fusion/mortality_48h" \
    --embedding-cache-dir "$CACHE" \
    --folds 5 \
    --epochs 30 \
    --patience 6 \
    --batch-size 64 \
    --workers 4 \
    --lr 0.001 \
    --seed 42

echo "Finished: $(date)"
