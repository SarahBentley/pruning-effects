#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --job-name=wm-verify-std
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-logs/%x-%j.out
module load miniforge
cd /home/sbentley/tinyml-world-models
source .venv/bin/activate
python scripts/verify_standardized.py
