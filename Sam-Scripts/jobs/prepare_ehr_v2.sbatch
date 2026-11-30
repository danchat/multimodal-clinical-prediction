#!/bin/bash
#SBATCH --job-name=sam-ehr-v2-prep
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ehr-v2-prep-%j.out
#SBATCH --error=logs/ehr-v2-prep-%j.err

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

echo "Starting expanded EHR feature extraction"
echo "Original data: $V1_DATA"
echo "Expanded data: $V2_DATA"
date

"$PYTHON" build_ehr_features_v2.py \
    --root "$ROOT" \
    --v1-dir "$V1_DATA" \
    --output-dir "$V2_DATA" \
    --include-icu \
    --chunksize 1000000

echo "Expanded EHR feature extraction completed"
date
