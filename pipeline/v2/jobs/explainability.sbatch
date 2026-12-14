#!/bin/bash
#SBATCH --job-name=v2-explainability
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-14%1
#SBATCH --output=logs/v2-explainability-%j.out
#SBATCH --error=logs/v2-explainability-%j.err
set -euo pipefail
# Submit from the repository root, with logs/ already created.
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d pipeline/v1 && -d pipeline/v2 ]] || { echo 'Repository root required' >&2; exit 1; }
source pipeline/job_environment.sh
OUTCOMES=(pneumonia pneumothorax mortality_48h)
MODELS=(xgboost resnet50 late_fusion early_fusion tri_branch)
I=${SLURM_ARRAY_TASK_ID:-0}
O=${OUTCOMES[I/5]}; M=${MODELS[I%5]}
BASE="outputs/v2/interpretability/$O"
COMMON=(--outcome "$O" --model "$M" --split test --seed 42 --cases-per-category 1)
if [[ "$M" != resnet50 ]]; then
    run pipeline/v2/generate_shap.py "${COMMON[@]}" --method permutation --samples 100 --background-size 20 --permutations 5 --plotly
fi
if [[ "$M" != xgboost ]]; then
    MATCH=()
    if [[ "$M" != resnet50 ]]; then MATCH=(--case-manifest "$BASE/shap/$M/test/case_manifest.csv"); fi
    run pipeline/v2/generate_gradcam.py "${COMMON[@]}" --save-fold-maps "${MATCH[@]}"
fi
