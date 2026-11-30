#!/bin/bash
#SBATCH --job-name=early-fusion
#SBATCH --account=eegg0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=Capstone/results/early-fusion-%j.out
#SBATCH --error=Capstone/results/early-fusion-%j.err
set -euo pipefail
cd /nfs/turbo/si-acastel/mimic-project
export LD_LIBRARY_PATH="$PWD/Capstone/.conda-env/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4
Capstone/.conda-env/bin/python -u Capstone/scripts/train_early_fusion_pneumonia.py --workers 4 --batch-size 64
