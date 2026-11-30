#!/bin/bash
#SBATCH --job-name=shap-xgboost
#SBATCH --partition=standard
#SBATCH --account=eegg0
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/nfs/turbo/si-acastel/mimic-project/Capstone/results/shap-xgboost-%j.out
#SBATCH --error=/nfs/turbo/si-acastel/mimic-project/Capstone/results/shap-xgboost-%j.err
set -euo pipefail
cd /nfs/turbo/si-acastel/mimic-project
export LD_LIBRARY_PATH="$PWD/Capstone/.conda-env/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4
Capstone/.conda-env/bin/python Capstone/scripts/generate_shap_xgboost_pneumonia.py
