#!/bin/bash
# Retraining after pruning: one array task per non-comment line of $CONDITIONS (see EXPERIMENTS.md,
# "Retraining after pruning"). Preemption-safe: retrain.py resumes from its scratch checkpoint and
# skips finished evaluations, so requeued / resubmitted tasks just continue.
#
#   smoke : sbatch --array=1 --time=01:00:00 --export=ALL,CONDITIONS=scripts/retrain_smoke.txt scripts/retrain.sbatch
#   pilot : sbatch --array=1-3 -p mit_preemptable --requeue --gres=gpu:1 --export=ALL,CONDITIONS=scripts/retrain_pilot.txt scripts/retrain.sbatch
#   main  : sbatch --array=1-3 -p mit_preemptable --requeue --gres=gpu:1 --time=1-00:00:00 \
#             --dependency=afterok:<pilot job> --export=ALL,PICK_LR=1 scripts/retrain.sbatch
#SBATCH -p mit_normal_gpu
#SBATCH --job-name=wm-retrain
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-logs/%x-%A_%a.out
module load miniforge
cd /home/sbentley/tinyml-world-models
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COND=$(grep -v '^#' ${CONDITIONS:-scripts/retrain_conditions.txt} | sed -n "${SLURM_ARRAY_TASK_ID}p")
GPUMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
MB=12; [ "$GPUMEM" -lt 60000 ] && MB=6; [ "$GPUMEM" -lt 30000 ] && { echo "GPU too small ($GPUMEM MiB)"; exit 1; }
if [ -n "$PICK_LR" ]; then LR=$(python scripts/pick_lr.py) || exit 1; EXTRA="--lr $LR $EXTRA"; fi
echo "task ${SLURM_ARRAY_TASK_ID} on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ${GPUMEM}MiB: ${COND} --micro-batch $MB ${EXTRA}"
python retrain.py ${COND} --micro-batch $MB ${EXTRA}
