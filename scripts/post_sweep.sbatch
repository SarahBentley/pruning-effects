#!/bin/bash
# Runs after the sweep finishes: aggregate results and generate plots.
# Submit with: sbatch --dependency=afterany:31198514:31198979 scripts/post_sweep.sbatch
#SBATCH -p mit_normal
#SBATCH --job-name=wm-post
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-logs/%x-%j.out
module load miniforge
cd /home/sbentley/tinyml-world-models
source .venv/bin/activate
echo "=== Sweep status ==="
sacct -j 31198514,31198979 -X -o JobID,State,Elapsed --parsable2 | grep -E "COMPLETED|FAILED|TIMEOUT|PREEMPTED"
echo "=== Aggregating ==="
python scripts/aggregate.py
echo "=== Plotting ==="
python scripts/plot_results.py
echo "=== Done ==="
ls -la results/summary.csv results/figures/
