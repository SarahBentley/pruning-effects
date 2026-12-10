#!/bin/bash
# One array task per line of scripts/conditions.txt (82 runs, the shared grid):
#   sbatch --array=1-82%2 scripts/sweep.sbatch
# Extra run_experiment.py flags (e.g. trial counts) can be passed via $EXTRA:
#   sbatch --array=1-82%2 --export=ALL,EXTRA="--compression-trials 1000" scripts/sweep.sbatch
# Another conditions file: --export=ALL,CONDITIONS=scripts/conditions_mlp.txt
# Finished metrics are skipped, so failed/timed-out tasks can be resubmitted as-is.
#SBATCH -p mit_normal_gpu
#SBATCH --job-name=wm-sweep
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-logs/%x-%A_%a.out
module load miniforge
cd /home/sbentley/tinyml-world-models
source .venv/bin/activate
COND=$(sed -n "${SLURM_ARRAY_TASK_ID}p" ${CONDITIONS:-scripts/conditions.txt})
echo "task ${SLURM_ARRAY_TASK_ID}: ${COND} ${EXTRA}"
python run_experiment.py ${COND} ${EXTRA}
