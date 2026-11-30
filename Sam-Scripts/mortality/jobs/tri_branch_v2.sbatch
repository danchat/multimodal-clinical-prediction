#!/bin/bash
#SBATCH --job-name=mort-tnf-v2
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/tnf-v2-%j.out
#SBATCH --error=logs/tnf-v2-%j.err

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

echo "Mortality V2 tri-branch fusion"
echo "Started: $(date)"

nvidia-smi

"$PYTHON" train_tri_branch_mortality_v2.py \
    --outcome mortality_48h \
    --data-dir "$WORK/derived/mortality_v2" \
    --image-data-dir "$WORK/derived/mortality" \
    --image-checkpoint-dir "$WORK/outputs/image_only/mortality_48h" \
    --output-dir "$WORK/outputs/v2/tri_branch/mortality_48h" \
    --embedding-cache-dir "$WORK/derived/embedding_cache" \
    --folds 5 \
    --epochs 60 \
    --patience 10 \
    --batch-size 64 \
    --workers 4 \
    --lr 0.001 \
    --seed 42 \
    --image-loss-weight 0.1 \
    --ehr-loss-weight 0.1 \
    --joint-loss-weight 0.8

echo "Finished: $(date)"
