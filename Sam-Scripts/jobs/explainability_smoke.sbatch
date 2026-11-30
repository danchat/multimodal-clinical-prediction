#!/bin/bash
#SBATCH --job-name=sam-xai-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/xai-smoke-%j.out
#SBATCH --error=logs/xai-smoke-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts"
DATA="$WORK/derived/multimodal"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

OUTCOME=pneumonia
MODEL=tri_branch

EVAL="$WORK/outputs/test_evaluation/$OUTCOME"
OUT="$WORK/outputs/interpretability_smoke/$OUTCOME/$MODEL"

cd "$WORK"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export MPLBACKEND=Agg

mkdir -p "$OUT/shap" "$OUT/gradcam"

echo "Starting explainability smoke test"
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

echo "Starting SHAP smoke test"
date

"$PYTHON" generate_shap.py \
    "${COMMON_ARGS[@]}" \
    --output-dir "$OUT/shap" \
    --method permutation \
    --samples 5 \
    --background-size 5 \
    --permutations 2 \
    --plotly

echo "SHAP smoke test complete"
date

echo "Starting Grad-CAM smoke test"
date

"$PYTHON" generate_gradcam.py \
    "${COMMON_ARGS[@]}" \
    --output-dir "$OUT/gradcam" \
    --case-manifest "$OUT/shap/case_manifest.csv" \
    --save-fold-maps

echo "Grad-CAM smoke test complete"
date

echo "All explainability smoke tests completed successfully"
