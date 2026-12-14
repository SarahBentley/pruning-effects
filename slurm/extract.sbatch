#!/bin/bash -l
# One (model, method, sparsity) per job. Usage:
#   sbatch slurm/extract.sbatch --model qwen3-0.6b --method wanda-c4 --sparsity 0.5
#SBATCH -J extract
#SBATCH -p mit_normal_gpu        # check `sinfo` for your allocation's GPU partition
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out

module load miniforge
conda activate pruning-rep

# keep model weights + datasets off the home quota
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf}

cd "$SLURM_SUBMIT_DIR"
python scripts/extract.py "$@"
