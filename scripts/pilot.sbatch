#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --job-name=wm-pilot
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-logs/%x-%j.out
module load miniforge
cd /home/sbentley/tinyml-world-models
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
# Dense model, reduced trial counts, to check against the paper and time each metric.
python run_experiment.py --method none --run-name pilot_dense \
  --compression-trials 50 --distinction-trials 50 --detour-trials 20
# One pruned run (exercises calibration + pruning on the real model), cheap metrics only.
python run_experiment.py --method wanda_output --sparsity 0.5 --run-name pilot_wanda_output_s50 \
  --metrics next_token traversal
