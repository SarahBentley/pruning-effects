#!/bin/bash -l
# Score alignment between cached feature files. Usage:
#   sbatch slurm/align.sbatch --x features/qwen3-*/none_s0.00_seed0.pt --y ... --out results/x.csv
#SBATCH -J align
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out

module load miniforge
conda activate pruning-rep
cd "$SLURM_SUBMIT_DIR"
python scripts/align.py "$@"
