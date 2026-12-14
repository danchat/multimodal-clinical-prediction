#!/bin/bash
#SBATCH --job-name=fairness-evaluate_age_sex
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/fairness-evaluate_age_sex-%j.out
#SBATCH --error=logs/fairness-evaluate_age_sex-%j.err
set -euo pipefail
# Submit from the repository root, with logs/ already created.
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d pipeline/v1 && -d pipeline/v2 ]] || { echo 'Repository root required' >&2; exit 1; }
source pipeline/job_environment.sh
COHORTS=(test oof)
run fairness_analysis/evaluate_age_sex.py --cohort "${COHORTS[${SLURM_ARRAY_TASK_ID:-0}]}" --bootstrap 1000
