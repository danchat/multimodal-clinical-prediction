#!/bin/bash
#SBATCH --job-name=sam-test-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/test-v2-%A_%a.out
#SBATCH --error=logs/test-v2-%A_%a.err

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

echo "Starting official test evaluation V2: $OUTCOME"
date
nvidia-smi

"$PYTHON" -c "import torch; assert torch.cuda.is_available()"

"$PYTHON" evaluate_on_test_set_v2.py \
    --outcome "$OUTCOME" \
    --data-dir "$V2_DATA" \
    --image-data-dir "$V1_DATA" \
    --image-checkpoint-dir "$WORK/outputs/image_only/$OUTCOME" \
    --ehr-model-dir "$WORK/outputs/ehr_only_v2/$OUTCOME/expanded/regularized" \
    --early-fusion-dir "$WORK/outputs/early_fusion_v2/$OUTCOME" \
    --tri-branch-dir "$WORK/outputs/tri_branch_v2/$OUTCOME" \
    --output-dir "$WORK/outputs/test_evaluation_v2/$OUTCOME" \
    --embedding-cache-dir "$CACHE" \
    --folds 5 \
    --batch-size 32 \
    --workers 4 \
    --image-weight 0.5 \
    --threshold 0.5 \
    --bootstrap-samples 1000 \
    --seed 42

echo "Official test evaluation V2 completed: $OUTCOME"
date
