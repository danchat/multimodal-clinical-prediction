#!/bin/bash
#SBATCH --job-name=late-fusion
#SBATCH --account=eegg0
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=Capstone/results/late-fusion-%j.out
#SBATCH --error=Capstone/results/late-fusion-%j.err
set -euo pipefail
cd /nfs/turbo/si-acastel/mimic-project
export LD_LIBRARY_PATH="$PWD/Capstone/.conda-env/lib:${LD_LIBRARY_PATH:-}"
Capstone/.conda-env/bin/python Capstone/scripts/evaluate_late_fusion_pneumonia.py
