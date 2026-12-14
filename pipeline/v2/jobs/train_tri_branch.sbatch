#!/bin/bash
#SBATCH --job-name=v2-train_tri_branch
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --array=0-2%1
#SBATCH --output=logs/v2-train_tri_branch-%j.out
#SBATCH --error=logs/v2-train_tri_branch-%j.err
set -euo pipefail
# Submit from the repository root, with logs/ already created.
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d pipeline/v1 && -d pipeline/v2 ]] || { echo 'Repository root required' >&2; exit 1; }
source pipeline/job_environment.sh
OUTCOMES=(pneumonia pneumothorax mortality_48h)
O=${OUTCOMES[${SLURM_ARRAY_TASK_ID:-0}]}
run pipeline/v2/train_tri_branch.py --outcome "$O"
