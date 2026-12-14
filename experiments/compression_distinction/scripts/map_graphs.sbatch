#!/bin/bash
# Map reconstruction, step 2 (CPU, a few hours): rebuild the street map from 1,000 sampled routes,
# one model per array task (lines of scripts/map_conditions.txt). Submitted by run_all.sh.
#SBATCH --job-name=wm-map-graphs
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-logs/%x-%A_%a.out
cd "$SLURM_SUBMIT_DIR"
[ -f .venv/bin/activate ] && source .venv/bin/activate
read -r NAME FLAGS <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" scripts/map_conditions.txt)"
bash scripts/make_map.sh graph "$NAME"
