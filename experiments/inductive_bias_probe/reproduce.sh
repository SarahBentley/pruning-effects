#!/bin/bash
# Reproduce the inductive-bias-probe results of the paper (Section 3.2; Figures 1, 5 and 6).
#
#   ./reproduce.sh                  redraw the figures from the committed results/results.csv (CPU, ~1 min)
#   ./reproduce.sh --full           rerun everything: data, the 447 conditions, results.csv, figures
#   ./reproduce.sh --full --slurm   the same, each stage as a Slurm GPU array (run it inside tmux)
#   ./reproduce.sh --full --smoke   the whole pipeline with tiny models and short training (~30 min
#                                   on 4 GPUs), to check the setup; use a separate PRUNEIB_ROOT
#
# --full needs about 210 GPU-hours (L40S; most of it Othello pretraining) and ~90 GB under
# PRUNEIB_ROOT. It writes $PRUNEIB_ROOT/results/{results.csv, figures} and leaves the committed
# results/ alone. Every step skips what is already done, so rerun the same command to continue.
# Settings: env.sh (copy env.sh.example).
set -euo pipefail
cd "$(dirname "$0")"
[[ -f env.sh ]] && source env.sh

FULL=0 SLURM=0 SMOKE=()
for arg in "$@"; do
    case $arg in
        --full) FULL=1 ;;
        --slurm) SLURM=1 ;;
        --smoke) SMOKE=(--n-embd 48 --n-layer 2 --pretrain-iters 200 --recover-iters 50 --probe-iters 20) ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "unknown option $arg (see --help)"; exit 2 ;;
    esac
done
[[ -x .venv/bin/python ]] || uv sync
PY=$PWD/.venv/bin/python

if (( ! FULL )); then
    $PY scripts/diagram.py --out results
    $PY scripts/figures.py --results results/results.csv --out results
    exit 0
fi

export PRUNEIB_ROOT=${PRUNEIB_ROOT:-$PWD/outputs}
DATA=${PRUNEIB_DATA:-$PRUNEIB_ROOT/data}
LOGS=$PRUNEIB_ROOT/logs
mkdir -p "$LOGS"
GPU_SBATCH=(${PRUNEIB_GPU_SBATCH:--p mit_normal_gpu})   # extra sbatch options for the GPU arrays
CPU_SBATCH=(${PRUNEIB_CPU_SBATCH:--p mit_normal})       # ... and for the Othello data jobs
MAX_TASKS=${PRUNEIB_MAX_TASKS:-32}  # array tasks per round (per-user job limits count each task)
MAX_ROUNDS=${PRUNEIB_MAX_ROUNDS:-6}

# 1. Data. Lattice: seconds. Othello: 20M games, the evaluation set and the probe datasets
#    (~2 h on five 96-core nodes with --slurm; much longer on one machine).
[[ -f $DATA/lattice/5-states/white_noise_K100_n100.npz ]] || $PY -m pruneib.cli gen-data
if [[ ! -f $DATA/othello/white_noise_K100_n100.npz ]]; then
    if (( SLURM )); then
        games=$(sbatch --parsable "${CPU_SBATCH[@]}" -J othello-games --array=0-3 -c 96 --mem=60G --time=04:00:00 \
            -o "$LOGS/%x-%A_%a.out" --wrap "$PY -m pruneib.cli othello-games --part \$SLURM_ARRAY_TASK_ID --parts 4 --workers 96")
        evalset=$(sbatch --parsable "${CPU_SBATCH[@]}" -J othello-eval -c 96 --mem=300G --time=04:00:00 \
            -o "$LOGS/%x-%j.out" --wrap "$PY -m pruneib.cli othello-eval --workers 96")
        sbatch --wait "${CPU_SBATCH[@]}" -J othello-finish -c 8 --mem=120G --time=02:00:00 \
            --dependency=afterok:$games:$evalset -o "$LOGS/%x-%j.out" --wrap "$PY -m pruneib.cli othello-finish"
    else
        $PY -m pruneib.cli othello-games --part 0 --parts 1
        $PY -m pruneib.cli othello-eval
        $PY -m pruneib.cli othello-finish
    fi
fi

# 2. The conditions: pretraining (27), then pruning (420), each until every condition has ib.json.
run_list() {
    local name=$1 round todo n tasks
    for (( round = 1; ; round++ )); do
        $PY -m pruneib.cli lists --todo > /dev/null
        todo=$PRUNEIB_ROOT/lists/${name}_todo.txt
        n=$(wc -l < "$todo")
        (( n == 0 )) && { echo "$name: done"; return; }
        (( round > MAX_ROUNDS )) && { echo "$name: $n conditions still unfinished after $MAX_ROUNDS rounds; see $LOGS"; exit 1; }
        echo "$(date -Is) $name: $n conditions to run (round $round)"
        if (( SLURM )); then
            cp "$todo" "$todo.round$round"  # the array reads a fixed copy
            tasks=$(( n < MAX_TASKS ? n : MAX_TASKS ))
            sbatch --wait "${GPU_SBATCH[@]}" -J "pruneib-$name" --array=0-$((tasks - 1)) -o "$LOGS/%x-%A_%a.out" \
                scripts/run_list.sbatch "$todo.round$round" "$tasks" "${SMOKE[@]}" || true
        else
            $PY -m pruneib.cli run "@$todo" "${SMOKE[@]}" || true
        fi
    done
}
run_list pretrain
run_list prune

# 3. results.csv and the figures, from the new runs.
mkdir -p "$PRUNEIB_ROOT/results"
$PY -m pruneib.cli summarize -o "$PRUNEIB_ROOT/results/results.csv"
$PY scripts/diagram.py --out "$PRUNEIB_ROOT/results"
$PY scripts/figures.py --results "$PRUNEIB_ROOT/results/results.csv" --out "$PRUNEIB_ROOT/results"
