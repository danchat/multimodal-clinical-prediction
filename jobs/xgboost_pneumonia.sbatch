#!/bin/bash
#SBATCH --job-name=xgboost-pneumonia
#SBATCH --output=Capstone/results/xgboost-%j.out
#SBATCH --error=Capstone/results/xgboost-%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G

set -euo pipefail
cd /nfs/turbo/si-acastel/mimic-project
export LD_LIBRARY_PATH="$PWD/Capstone/.conda-env/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
Capstone/.conda-env/bin/python Capstone/scripts/train_xgboost_pneumonia.py --n-jobs "${SLURM_CPUS_PER_TASK:-4}"
