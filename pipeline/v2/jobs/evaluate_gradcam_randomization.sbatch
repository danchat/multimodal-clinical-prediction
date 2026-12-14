#!/bin/bash
#SBATCH --job-name=v2-evaluate_gradcam_randomization
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-11%1
#SBATCH --output=logs/v2-evaluate_gradcam_randomization-%j.out
#SBATCH --error=logs/v2-evaluate_gradcam_randomization-%j.err
set -euo pipefail
# Submit from the repository root, with logs/ already created.
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d pipeline/v1 && -d pipeline/v2 ]] || { echo 'Repository root required' >&2; exit 1; }
source pipeline/job_environment.sh
OUTCOMES=(pneumonia pneumothorax mortality_48h)
MODELS=(resnet50 late_fusion early_fusion tri_branch)
I=${SLURM_ARRAY_TASK_ID:-0}
run pipeline/v2/evaluate_gradcam_randomization.py --outcome "${OUTCOMES[I/4]}" --model "${MODELS[I%4]}" --random-seeds 42 43 44
