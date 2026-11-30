#!/bin/bash
#SBATCH --job-name=mort-test-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/test-v2-%j.out
#SBATCH --error=logs/test-v2-%j.err
set -euo pipefail
ROOT=/nfs/turbo/si-acastel/mimic-project
WORK="$ROOT/Capstone/Sam-Scripts/mortality"
ENV="$ROOT/Capstone/.conda-env"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$WORK/v2"
OUT="$WORK/outputs/v2/test_evaluation/mortality_48h"
if [[ -e "$OUT" ]]; then echo "Output already exists: $OUT" >&2; exit 1; fi
"$ENV/bin/python" evaluate_on_test_set_mortality_v2.py \
  --outcome mortality_48h \
  --models resnet50 xgboost late_fusion early_fusion tri_branch \
  --data-dir "$WORK/derived/mortality_v2" \
  --image-data-dir "$WORK/derived/mortality" \
  --image-checkpoint-dir "$WORK/outputs/image_only/mortality_48h" \
  --ehr-model-dir "$WORK/outputs/v2/ehr_only/mortality_48h/expanded/regularized" \
  --early-fusion-dir "$WORK/outputs/v2/early_fusion/mortality_48h" \
  --tri-branch-dir "$WORK/outputs/v2/tri_branch/mortality_48h" \
  --output-dir "$OUT" \
  --embedding-cache-dir "$WORK/derived/embedding_cache" \
  --folds 5 --batch-size 32 --workers 4 \
  --image-weight 0.5 --threshold 0.5 --bootstrap-samples 1000 --seed 42
