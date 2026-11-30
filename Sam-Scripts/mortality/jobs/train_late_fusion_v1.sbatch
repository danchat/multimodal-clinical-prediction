#!/bin/bash
#SBATCH --job-name=mort-late-v1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/late-v1-%j.out
#SBATCH --error=logs/late-v1-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts/mortality"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK/v1"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

echo "Started: $(date)"

"$PYTHON" late_fusion.py \
    --outcome mortality_48h \
    --image-dir "$WORK/outputs/image_only/mortality_48h" \
    --ehr-dir "$WORK/outputs/v1/ehr_only/mortality_48h" \
    --config baseline \
    --image-weight 0.5 \
    --output-dir "$WORK/outputs/v1/late_fusion/mortality_48h" \
    --n-folds 5

echo "Finished: $(date)"
