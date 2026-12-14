#!/bin/bash
#SBATCH --job-name=v2-train_ehr
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-14%2
#SBATCH --output=logs/v2-train_ehr-%j.out
#SBATCH --error=logs/v2-train_ehr-%j.err
set -euo pipefail
# Submit from the repository root, with logs/ already created.
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d pipeline/v1 && -d pipeline/v2 ]] || { echo 'Repository root required' >&2; exit 1; }
source pipeline/job_environment.sh
OUTCOMES=(pneumonia pneumothorax mortality_48h)
FEATURES=(original missingness missingness expanded expanded)
CONFIGS=(regularized tuned regularized tuned regularized)
I=${SLURM_ARRAY_TASK_ID:-0}
run pipeline/v2/train_ehr_only.py --outcome "${OUTCOMES[I/5]}" --feature-set "${FEATURES[I%5]}" --config "${CONFIGS[I%5]}" --n-jobs "${SLURM_CPUS_PER_TASK:-8}"
