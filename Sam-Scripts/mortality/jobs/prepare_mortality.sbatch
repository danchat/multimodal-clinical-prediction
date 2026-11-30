#!/bin/bash
#SBATCH --job-name=mort-prep
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/prepare-%j.out
#SBATCH --error=logs/prepare-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
SAM="$ROOT/Capstone/Sam-Scripts"
WORK="$SAM/mortality"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

EHR="$WORK/derived/ehr_v1"
DATA="$WORK/derived/mortality"
SPLITS="$SAM/derived/multimodal/official_study_splits.csv"

cd "$WORK/v1"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

echo "========================================"
echo "Mortality data preparation"
echo "Started: $(date)"
echo "========================================"

test -x "$PYTHON"
test -f "$SPLITS"

echo "Step 1: Build EHR features and mortality labels"

"$PYTHON" build_ehr_features.py \
    --root "$ROOT" \
    --out-dir "$EHR" \
    --window-hours 24 \
    --chunksize 1000000

echo "Step 1 completed: $(date)"

echo "Step 2: Build mortality cohort and CV folds"

"$PYTHON" build_mortality_dataset.py \
    --root "$ROOT" \
    --ehr-dir "$EHR" \
    --splits "$SPLITS" \
    --output-dir "$DATA" \
    --n-splits 5 \
    --seed 42

echo "Step 2 completed: $(date)"

echo "========================================"
echo "Mortality preparation completed"
echo "Finished: $(date)"
echo "========================================"
