#!/bin/bash
# Map reconstruction, step 1 (GPU): sample 6,400 routes from one model per array task
# (lines of scripts/map_conditions.txt). Submitted by run_all.sh.
#SBATCH --job-name=wm-map-samples
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-logs/%x-%A_%a.out
cd "$SLURM_SUBMIT_DIR"
[ -f .venv/bin/activate ] && source .venv/bin/activate
read -r NAME FLAGS <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" scripts/map_conditions.txt)"
bash scripts/make_map.sh samples "$NAME" $FLAGS
