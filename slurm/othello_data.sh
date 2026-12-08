#!/bin/bash
# Build the Othello data: 4 nodes make the synthetic games, a 5th runs the opening search for the
# probe's evaluation set, then one job splits, labels and writes the rest (~2 h, 96-core nodes).
#   slurm/othello_data.sh            (on PRUNEIB_CPU_RES from env.sh if set, else on mit_normal)
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
RES=(-p mit_normal)
if [[ -n "${PRUNEIB_CPU_RES:-}" ]]; then
    RES+=(--account=rres_acc_$PRUNEIB_CPU_RES --qos=rres_qos_$PRUNEIB_CPU_RES --reservation=rres_$PRUNEIB_CPU_RES)
fi
LOGS=$PRUNEIB_ROOT/logs; mkdir -p "$LOGS"
PY=$PWD/.venv/bin/pruneib
PARTS=4
games=$(sbatch --parsable "${RES[@]}" -J othello-games --array=0-$((PARTS - 1)) -N1 -c 96 --mem=60G \
  --time=02:00:00 -o "$LOGS/%x-%A_%a.out" \
  --chdir="$PWD" --wrap ". ./env.sh; $PY othello-games --part \$SLURM_ARRAY_TASK_ID --parts $PARTS --workers 96")
evalset=$(sbatch --parsable "${RES[@]}" -J othello-eval -N1 -c 96 --mem=300G --time=02:00:00 \
  -o "$LOGS/%x-%j.out" --chdir="$PWD" --wrap ". ./env.sh; $PY othello-eval --workers 96")
finish=$(sbatch --parsable "${RES[@]}" -J othello-finish -N1 -c 8 --mem=120G --time=02:00:00 \
  --dependency=afterok:$games:$evalset -o "$LOGS/%x-%j.out" --chdir="$PWD" --wrap ". ./env.sh; $PY othello-finish")
echo "games $games, eval set $evalset, finish $finish"
