#!/bin/bash
#SBATCH --job-name=sam-tnf-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/tnf-v2-%A_%a.out
#SBATCH --error=logs/tnf-v2-%A_%a.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts"
V1_DATA="$WORK/derived/multimodal"
V2_DATA="$WORK/derived/multimodal_v2"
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

echo "Starting tri-branch V2: $OUTCOME"
date
nvidia-smi

"$PYTHON" -c "import torch; assert torch.cuda.is_available()"

"$PYTHON" train_tri_branch_v2.py \
    --outcome "$OUTCOME" \
    --data-dir "$V2_DATA" \
    --image-data-dir "$V1_DATA" \
    --image-checkpoint-dir "$WORK/outputs/image_only/$OUTCOME" \
    --output-dir "$WORK/outputs/tri_branch_v2/$OUTCOME" \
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

echo "Tri-branch V2 completed: $OUTCOME"
date
