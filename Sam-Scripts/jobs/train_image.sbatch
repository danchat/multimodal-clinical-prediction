#!/bin/bash
#SBATCH --job-name=sam-image
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/image-%A_%a.out
#SBATCH --error=logs/image-%A_%a.err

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
export TORCH_HOME="$HOME/.cache/torch"

OUTCOMES=(pneumonia pneumothorax)
OUTCOME="${OUTCOMES[$SLURM_ARRAY_TASK_ID]}"

echo "Training image-only model: $OUTCOME"
date

nvidia-smi

"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"

"$PYTHON" train_image_only.py \
    --data-dir "$DATA" \
    --outcome "$OUTCOME" \
    --output-dir "$WORK/outputs/image_only/$OUTCOME" \
    --epochs 3 \
    --batch-size 32 \
    --workers 4 \
    --folds 5 \
    --seed 42 \
    --weights imagenet \
    --selection-level image \
    --study-aggregation mean

echo "Image-only training complete: $OUTCOME"
date
