#!/bin/bash
#SBATCH --job-name=sam-ehr-v2-test
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/ehr-v2-test-%j.out
#SBATCH --error=logs/ehr-v2-test-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts"
V1_DATA="$WORK/derived/multimodal"
V2_DATA="$WORK/derived/multimodal_v2"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

for OUTCOME in pneumonia pneumothorax; do

    echo "Evaluating expanded EHR model: $OUTCOME"
    date

    "$PYTHON" train_ehr_only_v2.py \
        --data-dir "$V2_DATA" \
        --v1-dir "$V1_DATA" \
        --outcome "$OUTCOME" \
        --feature-set expanded \
        --config regularized \
        --output-dir "$WORK/outputs/ehr_only_v2" \
        --n-jobs "$SLURM_CPUS_PER_TASK" \
        --seed 42 \
        --evaluate-test

done

echo "V2 EHR test evaluation completed"
date
