#!/bin/bash
# Retraining after pruning: one array task per line of scripts/retrain_conditions.txt. Submitted by
# run_all.sh. Resumable: rerunning continues from the last checkpoint and skips finished evaluations.
#SBATCH --job-name=wm-retrain
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-logs/%x-%A_%a.out
cd "$SLURM_SUBMIT_DIR"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COND=$(sed -n "${SLURM_ARRAY_TASK_ID}p" scripts/retrain_conditions.txt)
echo "task ${SLURM_ARRAY_TASK_ID}: ${COND}"
python retrain.py ${COND}
