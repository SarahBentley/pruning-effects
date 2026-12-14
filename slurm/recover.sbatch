#!/bin/bash -l
#SBATCH -p ou_sloan_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
# Recovering alignment after pruning (recover.py). Arguments are passed to recover.py:
#   sbatch -J rec-pruned slurm/recover.sbatch --model qwen3-1.7b --method wanda-c4 --match qwen3-0.6b
#   sbatch -J rec-dense  slurm/recover.sbatch --model qwen3-0.6b
# Data: data/fineweb_edu_qwen3.u32 from prepare_fineweb.py (run it first, CPU only).
module load miniforge
conda activate pruning-rep
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf}
cd "$SLURM_SUBMIT_DIR"
python scripts/recover.py "$@"
