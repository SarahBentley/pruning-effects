#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --job-name=wm-strip
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-logs/%x-%j.out
module load miniforge
cd /home/sbentley/tinyml-world-models
source .venv/bin/activate
python scripts/strip_ckpt.py random-walks
