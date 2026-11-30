#!/bin/bash
#SBATCH --job-name=pneumonia-final-test
#SBATCH --account=eegg0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=Capstone/results/pneumonia-test-%j.out
#SBATCH --error=Capstone/results/pneumonia-test-%j.err
set -euo pipefail
cd /nfs/turbo/si-acastel/mimic-project
export LD_LIBRARY_PATH="$PWD/Capstone/.conda-env/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4
Capstone/.conda-env/bin/python -u Capstone/scripts/evaluate_five_models_pneumonia.py --mode evaluate --bootstrap 2000 --batch-size 64 --workers 4
