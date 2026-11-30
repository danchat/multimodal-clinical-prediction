#!/bin/bash
#SBATCH --job-name=gradcam-pneumonia
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=Capstone/results/gradcam-%j.out
#SBATCH --error=Capstone/results/gradcam-%j.err

set -e

cd /nfs/turbo/si-acastel/mimic-project

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="/nfs/turbo/si-acastel/mimic-project/Capstone/.conda-env/lib:${LD_LIBRARY_PATH:-}"

Capstone/.conda-env/bin/python Capstone/scripts/generate_gradcam_pneumonia.py
