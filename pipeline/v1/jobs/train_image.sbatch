#!/bin/bash
#SBATCH --job-name=v1-train_image
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-2%1
#SBATCH --output=logs/v1-train_image-%j.out
#SBATCH --error=logs/v1-train_image-%j.err
set -euo pipefail
# Submit from the repository root, with logs/ already created.
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d pipeline/v1 && -d pipeline/v2 ]] || { echo 'Repository root required' >&2; exit 1; }
source pipeline/job_environment.sh
OUTCOMES=(pneumonia pneumothorax mortality_48h)
O=${OUTCOMES[${SLURM_ARRAY_TASK_ID:-0}]}
run pipeline/v1/train_image_only.py --outcome "$O"
