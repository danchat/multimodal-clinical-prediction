#!/bin/bash
#SBATCH --job-name=resnet-val-inference
#SBATCH --account=eegg0
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=Capstone/results/resnet-val-%j.out
#SBATCH --error=Capstone/results/resnet-val-%j.err
set -euo pipefail
cd /nfs/turbo/si-acastel/mimic-project
export LD_LIBRARY_PATH="$PWD/Capstone/.conda-env/lib:${LD_LIBRARY_PATH:-}"
Capstone/.conda-env/bin/python Capstone/scripts/predict_resnet_pneumonia.py --batch-size 32 --workers 4
