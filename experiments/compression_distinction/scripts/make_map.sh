#!/bin/bash
# Map reconstruction for one model; skips steps whose output already exists.
#   scripts/make_map.sh samples NAME [pruning flags]   sample routes (GPU) -> mapping/sequences/NAME/
#   scripts/make_map.sh graph NAME                     rebuild the map (CPU) -> mapping/graphs/
#   scripts/make_map.sh all NAME [pruning flags]       both
#   e.g. scripts/make_map.sh all wanda_s75 --method wanda --sparsity 0.75
set -e
STEP=$1; NAME=$2; shift 2
if [ "$STEP" != graph ] && [ ! -f mapping/sequences/$NAME/samples.txt ]; then
  python generate_sequences_for_map.py --name "$NAME" "$@"
fi
if [ "$STEP" != samples ] && [ ! -f mapping/graphs/${NAME}_seq1000_deg4_dist0.5_randerr-1.pkl ]; then
  mkdir -p mapping/graphs
  (cd mapping && python make_graphs.py --dataset "$NAME" --nsequences 1000)
fi
