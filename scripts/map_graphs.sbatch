#!/bin/bash
# Reconstruct Manhattan from each model's sampled routes (paper defaults: 1000 routes, degree 4,
# 0.5 mi), then draw the static maps. Needs the osmnx cache in mapping/cache (download once on the
# login node: cd mapping && python -c "import osmnx as ox; ox.graph_from_place('Manhattan, New York City, New York, USA', network_type='drive')").
#   sbatch scripts/map_graphs.sbatch
#SBATCH -p mit_normal
#SBATCH --job-name=wm-mapgraph
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-logs/%x-%j.out
module load miniforge
cd /home/sbentley/tinyml-world-models
source .venv/bin/activate
mkdir -p mapping/graphs
for name in $(cut -d' ' -f1 ${MAPLIST:-scripts/map_conditions.txt}); do
  [ -f mapping/sequences/$name/samples.txt ] || { echo "missing $name"; continue; }
  [ -f mapping/graphs/${name}_seq1000_deg4_dist0.5_randerr-1.pkl ] && continue
  echo "=== $name"
  (cd mapping && python make_graphs.py --dataset $name --nsequences 1000)
done
echo ALL DONE
