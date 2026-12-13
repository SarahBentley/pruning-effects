#!/bin/bash
#SBATCH --job-name=pruneib
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
# One array task of reproduce.sh --slurm: runs every TASKS-th condition of LIST, starting at its
# index. A condition that fails or runs out of time is picked up again by the next round.
#   sbatch --array=0-$((TASKS - 1)) scripts/run_list.sbatch LIST TASKS [pruneib run options]
set -euo pipefail
LIST=$1; TASKS=$2; shift 2
echo "$(date -Is) $(hostname) task $SLURM_ARRAY_TASK_ID of $TASKS, list $LIST"
nvidia-smi --query-gpu=name --format=csv,noheader || true
exec .venv/bin/python -m pruneib.cli run $(awk -v i="$SLURM_ARRAY_TASK_ID" -v t="$TASKS" '(NR - 1) % t == i' "$LIST") \
    --device cuda "$@"
