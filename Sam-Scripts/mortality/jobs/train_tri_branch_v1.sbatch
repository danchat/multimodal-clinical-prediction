#!/bin/bash
#SBATCH --job-name=mort-tnf-v1
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/tnf-v1-%j.out
#SBATCH --error=logs/tnf-v1-%j.err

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

"$PYTHON" train_tri_branch.py \
    --outcome mortality_48h \
    --data-dir "$DATA" \
    --image-checkpoint-dir "$WORK/outputs/image_only/mortality_48h" \
    --output-dir "$WORK/outputs/v1/tri_branch/mortality_48h" \
    --embedding-cache-dir "$CACHE" \
    --folds 5 \
    --epochs 60 \
    --patience 10 \
    --batch-size 64 \
    --workers 4 \
    --lr 0.001 \
    --seed 42 \
    --image-loss-weight 0.1 \
    --ehr-loss-weight 0.1 \
    --joint-loss-weight 0.8

echo "Finished: $(date)"
