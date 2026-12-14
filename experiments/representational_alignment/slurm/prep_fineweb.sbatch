#!/bin/bash -l
#SBATCH -J prep-fineweb
#SBATCH -p ou_sloan_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Tokenize FineWeb-Edu (sample-10BT, shards in order) for the recovery runs. Arguments go to prepare_fineweb.py:
#   sbatch slurm/prep_fineweb.sbatch --tokens 1_050_000_000 --out data/fineweb_edu_qwen3_1b.u32
# CPU work, but it runs on the GPU partition: on Engaging the CPU nodes lack the C++ runtime our numpy build needs.
# The stream is deterministic, so a longer file starts with exactly the tokens of a shorter one.
module load miniforge
conda activate pruning-rep
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf}
cd "$SLURM_SUBMIT_DIR"
python scripts/prepare_fineweb.py "$@"
