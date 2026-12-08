#!/bin/bash
#SBATCH --job-name=pruneib
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# One array task = one line (condition id) of LIST. Submit with slurm/submit.sh.
set -euo pipefail
REPO="${PRUNEIB_REPO:?submit through slurm/submit.sh}"
source "$REPO/env.sh"
LIST="$1"
shift
ID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
echo "$(date -Is) $(hostname) task ${SLURM_ARRAY_TASK_ID}: $ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
exec "$REPO/.venv/bin/python" -m pruneib.cli run "$ID" --device cuda "$@"
