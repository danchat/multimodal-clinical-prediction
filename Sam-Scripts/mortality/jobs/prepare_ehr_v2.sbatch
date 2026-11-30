#!/bin/bash
#SBATCH --job-name=mort-prep-v2
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/prepare-v2-%j.out
#SBATCH --error=logs/prepare-v2-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts/mortality"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

V1_DATA="$WORK/derived/mortality"
V2_DATA="$WORK/derived/mortality_v2"

cd "$WORK/v2"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

echo "Mortality V2 EHR feature extraction"
echo "Started: $(date)"

"$PYTHON" build_mortality_ehr_features_v2.py \
    --root "$ROOT" \
    --v1-dir "$V1_DATA" \
    --output-dir "$V2_DATA" \
    --include-icu \
    --chunksize 1000000

echo "Finished: $(date)"
