#!/bin/bash
#SBATCH --job-name=sam-test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/test-%A_%a.out
#SBATCH --error=logs/test-%A_%a.err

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

echo "Starting official test evaluation: $OUTCOME"
date

nvidia-smi

"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"

"$PYTHON" evaluate_on_test_set.py \
    --outcome "$OUTCOME" \
    --data-dir "$DATA" \
    --image-checkpoint-dir "$WORK/outputs/image_only/$OUTCOME" \
    --ehr-model-dir "$WORK/outputs/ehr_only/$OUTCOME/tuned" \
    --early-fusion-dir "$WORK/outputs/early_fusion/$OUTCOME" \
    --tri-branch-dir "$WORK/outputs/tri_branch/$OUTCOME" \
    --output-dir "$WORK/outputs/test_evaluation/$OUTCOME" \
    --embedding-cache-dir "$CACHE" \
    --folds 5 \
    --batch-size 32 \
    --workers 4 \
    --image-weight 0.5 \
    --threshold 0.5 \
    --bootstrap-samples 1000 \
    --seed 42

echo "Official test evaluation complete: $OUTCOME"
date
