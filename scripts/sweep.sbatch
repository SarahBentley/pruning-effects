#!/bin/bash
# One-shot pruning sweep: one array task per line of scripts/conditions.txt. Submitted by run_all.sh.
# Finished metrics are skipped, so a failed or timed-out task can simply be resubmitted.
#SBATCH --job-name=wm-sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-logs/%x-%A_%a.out
cd "$SLURM_SUBMIT_DIR"
[ -f .venv/bin/activate ] && source .venv/bin/activate
COND=$(sed -n "${SLURM_ARRAY_TASK_ID}p" scripts/conditions.txt)
echo "task ${SLURM_ARRAY_TASK_ID}: ${COND}"
python run_experiment.py ${COND}
