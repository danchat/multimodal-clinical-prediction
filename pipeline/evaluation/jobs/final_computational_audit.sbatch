#!/bin/bash
#SBATCH --job-name=evaluation-final_computational_audit
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/evaluation-final_computational_audit-%j.out
#SBATCH --error=logs/evaluation-final_computational_audit-%j.err
set -euo pipefail
# Submit from the repository root, with logs/ already created.
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -d pipeline/v1 && -d pipeline/v2 ]] || { echo 'Repository root required' >&2; exit 1; }
source pipeline/job_environment.sh
OUT=outputs/final_computational_audit
if [[ ${PIPELINE_DRY_RUN:-0} != 1 ]]; then mkdir -p outputs; mkdir "$OUT"; fi
for SCRIPT in audit_final_artifacts evaluate_calibration evaluate_tribranch_components compare_model_performance; do
    run "pipeline/evaluation/$SCRIPT.py" --output-dir "$OUT/$SCRIPT" --bootstrap 1000 --seed 42
done
if [[ ${PIPELINE_DRY_RUN:-0} != 1 ]]; then touch "$OUT/COMPLETE"; fi
