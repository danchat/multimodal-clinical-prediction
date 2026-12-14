#!/bin/bash
#SBATCH --job-name=v2-prepare_ehr
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/v2-prepare_ehr-%j.out
#SBATCH --error=logs/v2-prepare_ehr-%j.err
set -euo pipefail
# Submit from the repository root, with logs/ already created.
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d pipeline/v1 && -d pipeline/v2 ]] || { echo 'Repository root required' >&2; exit 1; }
source pipeline/job_environment.sh
TASKS=(diagnosis mortality)
run pipeline/v2/build_ehr_features.py --task "${TASKS[${SLURM_ARRAY_TASK_ID:-0}]}" --root "${RAW_ROOT:-$PWD}" --include-icu
