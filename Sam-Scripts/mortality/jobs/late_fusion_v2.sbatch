#!/bin/bash
#SBATCH --job-name=mort-late-v2
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/late-v2-%j.out
#SBATCH --error=logs/late-v2-%j.err

set -euo pipefail

ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts/mortality"
ENV="$ROOT/Capstone/.conda-env"
PYTHON="$ENV/bin/python"

cd "$WORK/v2"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

echo "Started: $(date)"

"$PYTHON" late_fusion_mortality_v2.py \
    --outcome mortality_48h \
    --image-dir "$WORK/outputs/image_only/mortality_48h" \
    --ehr-dir "$WORK/outputs/v2/ehr_only/mortality_48h/expanded" \
    --config regularized \
    --image-weight 0.5 \
    --output-dir "$WORK/outputs/v2/late_fusion/mortality_48h" \
    --n-folds 5

echo "Finished: $(date)"
