#!/bin/bash
#SBATCH --job-name=v1-plot_evaluation
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/v1-plot_evaluation-%j.out
#SBATCH --error=logs/v1-plot_evaluation-%j.err
set -euo pipefail
# Submit from the repository root, with logs/ already created.
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d pipeline/v1 && -d pipeline/v2 ]] || { echo 'Repository root required' >&2; exit 1; }
source pipeline/job_environment.sh
run pipeline/v1/plot_model_evaluation.py
