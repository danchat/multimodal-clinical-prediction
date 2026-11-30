#!/bin/bash
#SBATCH --job-name=sam-prepare
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/prepare-%j.out
#SBATCH --error=logs/prepare-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts"
DATA="$WORK/derived/multimodal"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

echo "Starting EHR feature extraction"
date

"$PYTHON" build_ehr_features.py \
    --root "$ROOT" \
    --out-dir "$DATA"

echo "Starting multimodal dataset construction"
date

"$PYTHON" build_multimodal_dataset.py \
    --root "$ROOT" \
    --ehr-dir "$DATA" \
    --output-dir "$DATA" \
    --splits "$DATA/official_study_splits.csv" \
    --n-splits 5 \
    --seed 42

echo "Dataset preparation complete"
date
