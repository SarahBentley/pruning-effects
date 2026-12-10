#!/bin/bash
# Sample 6400 free-running routes (paper's map protocol) from dense and pruned models, for
# Manhattan map reconstruction. Output: mapping/sequences/<name>/samples.txt
#   sbatch scripts/map_samples.sbatch      (conditions: scripts/map_conditions.txt; finished ones are skipped)
#SBATCH -p mit_normal_gpu
#SBATCH --job-name=wm-maps
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-logs/%x-%j.out
module load miniforge
cd /home/sbentley/tinyml-world-models
source .venv/bin/activate
while read name flags; do
  [ -f mapping/sequences/$name/samples.txt ] && { echo "skip $name"; continue; }
  echo "=== $name: $flags"
  python generate_sequences_for_map.py --data random-walks $flags \
    --out mapping/sequences/$name/samples.txt.tmp && \
    mv mapping/sequences/$name/samples.txt.tmp mapping/sequences/$name/samples.txt
  cp mapping/sequences/random/{node_and_direction_to_neighbor,valid_turns}.pkl mapping/sequences/$name/
done < ${MAPLIST:-scripts/map_conditions.txt}
echo ALL DONE
