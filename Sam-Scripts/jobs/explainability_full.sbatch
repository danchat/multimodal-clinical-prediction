#!/bin/bash
#SBATCH --job-name=sam-xai-full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-9%1
#SBATCH --output=logs/xai-full-%A_%a.out
#SBATCH --error=logs/xai-full-%A_%a.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts"
DATA="$WORK/derived/multimodal"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export MPLBACKEND=Agg

OUTCOMES=(pneumonia pneumothorax)
MODELS=(xgboost resnet50 late_fusion early_fusion tri_branch)

OUTCOME="${OUTCOMES[$((SLURM_ARRAY_TASK_ID / 5))]}"
MODEL="${MODELS[$((SLURM_ARRAY_TASK_ID % 5))]}"

EVAL="$WORK/outputs/test_evaluation/$OUTCOME"
OUT="$WORK/outputs/interpretability/$OUTCOME/$MODEL"

mkdir -p "$OUT"

echo "Starting full explainability experiment"
echo "Outcome: $OUTCOME"
echo "Model: $MODEL"
date

nvidia-smi

"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"

COMMON_ARGS=(
    --outcome "$OUTCOME"
    --model "$MODEL"
    --split test
    --data-dir "$DATA"
    --evaluation-dir "$EVAL"
    --image-checkpoint-dir "$WORK/outputs/image_only/$OUTCOME"
    --ehr-model-dir "$WORK/outputs/ehr_only/$OUTCOME/tuned"
    --early-fusion-dir "$WORK/outputs/early_fusion/$OUTCOME"
    --tri-branch-dir "$WORK/outputs/tri_branch/$OUTCOME"
    --cases-per-category 1
    --seed 42
    --device cuda
)

# SHAP: all architectures with EHR inputs
if [[ "$MODEL" != "resnet50" ]]; then

    mkdir -p "$OUT/shap"

    echo "Starting SHAP"
    date

    "$PYTHON" generate_shap.py \
        "${COMMON_ARGS[@]}" \
        --output-dir "$OUT/shap" \
        --method permutation \
        --samples 100 \
        --background-size 20 \
        --permutations 5 \
        --plotly

    echo "SHAP complete"
    date

fi

# Grad-CAM: all architectures with image inputs
if [[ "$MODEL" != "xgboost" ]]; then

    mkdir -p "$OUT/gradcam"

    CAM_ARGS=()

    # Reuse SHAP cases for multimodal models
    if [[ "$MODEL" != "resnet50" ]]; then
        CAM_ARGS+=(
            --case-manifest "$OUT/shap/case_manifest.csv"
        )
    fi

    echo "Starting Grad-CAM"
    date

    "$PYTHON" generate_gradcam.py \
        "${COMMON_ARGS[@]}" \
        "${CAM_ARGS[@]}" \
        --output-dir "$OUT/gradcam" \
        --save-fold-maps

    echo "Grad-CAM complete"
    date

fi

echo "Explainability experiment completed successfully"
echo "Outcome: $OUTCOME"
echo "Model: $MODEL"
date
