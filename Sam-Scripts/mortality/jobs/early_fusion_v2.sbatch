#!/bin/bash
#SBATCH --job-name=mort-early-v2
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/early-v2-%j.out
#SBATCH --error=logs/early-v2-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts/mortality"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK/v2"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

echo "Mortality V2 early fusion"
echo "Started: $(date)"

nvidia-smi

"$PYTHON" early_fusion_mortality_v2.py \
    --outcome mortality_48h \
    --data-dir "$WORK/derived/mortality_v2" \
    --image-data-dir "$WORK/derived/mortality" \
    --image-checkpoint-dir "$WORK/outputs/image_only/mortality_48h" \
    --output-dir "$WORK/outputs/v2/early_fusion/mortality_48h" \
    --embedding-cache-dir "$WORK/derived/embedding_cache" \
    --folds 5 \
    --epochs 30 \
    --patience 6 \
    --batch-size 64 \
    --workers 4 \
    --lr 0.001 \
    --seed 42

echo "Finished: $(date)"
