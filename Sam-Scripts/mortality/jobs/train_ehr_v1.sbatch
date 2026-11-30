#!/bin/bash
#SBATCH --job-name=mort-ehr-v1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ehr-v1-%j.out
#SBATCH --error=logs/ehr-v1-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts/mortality"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"
DATA="$WORK/derived/mortality"

cd "$WORK/v1"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

echo "Started: $(date)"

"$PYTHON" train_ehr_only.py \
    --data-dir "$DATA" \
    --outcome mortality_48h \
    --config baseline \
    --output-dir "$WORK/outputs/v1/ehr_only/mortality_48h" \
    --n-folds 5 \
    --seed 42 \
    --n-jobs "$SLURM_CPUS_PER_TASK"

echo "Finished: $(date)"
