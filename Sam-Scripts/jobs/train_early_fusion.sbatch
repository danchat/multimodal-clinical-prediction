#!/bin/bash
#SBATCH --job-name=sam-early
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/early-%A_%a.out
#SBATCH --error=logs/early-%A_%a.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts"
DATA="$WORK/derived/multimodal"
CACHE="$WORK/derived/embedding_cache"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

OUTCOMES=(pneumonia pneumothorax)
OUTCOME="${OUTCOMES[$SLURM_ARRAY_TASK_ID]}"

echo "Starting early fusion: $OUTCOME"
date

nvidia-smi

"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"

"$PYTHON" early_fusion.py \
    --outcome "$OUTCOME" \
    --data-dir "$DATA" \
    --image-checkpoint-dir "$WORK/outputs/image_only/$OUTCOME" \
    --output-dir "$WORK/outputs/early_fusion/$OUTCOME" \
    --embedding-cache-dir "$CACHE" \
    --folds 5 \
    --epochs 30 \
    --patience 6 \
    --batch-size 64 \
    --workers 6 \
    --lr 0.001 \
    --seed 42

echo "Early fusion complete: $OUTCOME"
date
