#!/bin/bash
# Submit one array task per condition id in LIST.
#
#   slurm/submit.sh LIST [--res] [sbatch options ...] [-- pruneib run options ...]
#
# --res   run on the rented reservation named by PRUNEIB_RES in env.sh (the part after
#         "rres_", e.g. <user>_<date>_<id>); adds the partition, account, QOS and
#         reservation flags and caps --time so the job ends before the reservation does.
#
# Examples
#   slurm/submit.sh lists/pretrain.txt --res --array=0-29%12
#   slurm/submit.sh lists/prune.txt --dependency=afterok:<jobid>
#   slurm/submit.sh lists/prune.txt --partition=mit_preemptable --requeue --constraint=rocky8
#   slurm/submit.sh lists/pilot.txt -- --recover-iters 2000
#
# Tasks resume from whatever is already on disk, so resubmitting a list is safe.
# mit_normal_gpu allows 2 GPUs per user at a time (6 h limit); mit_preemptable allows 4.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/env.sh"
LIST="$(realpath "$1")"
shift
SBATCH_ARGS=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
    if [[ "$1" == "--res" ]]; then
        RES="${PRUNEIB_RES:?set PRUNEIB_RES in env.sh}"
        END=$(scontrol show reservation "rres_$RES" | grep -oE 'EndTime=[^ ]+' | cut -d= -f2)
        LEFT=$(( ($(date -d "$END" +%s) - $(date +%s)) / 60 - 10 ))
        (( LEFT >= 30 )) || { echo "reservation rres_$RES ends at $END: too little time left" >&2; exit 1; }
        SBATCH_ARGS+=(--partition=mit_normal_gpu "--account=rres_acc_$RES" "--qos=rres_qos_$RES"
                      "--reservation=rres_$RES" "--time=$(( LEFT < 360 ? LEFT : 360 ))")
    else
        SBATCH_ARGS+=("$1")
    fi
    shift
done
[[ "${1:-}" == "--" ]] && shift
N=$(grep -c . "$LIST")
HAS_ARRAY=0
for a in "${SBATCH_ARGS[@]+"${SBATCH_ARGS[@]}"}"; do [[ "$a" == --array=* ]] && HAS_ARRAY=1; done
[[ $HAS_ARRAY == 0 ]] && SBATCH_ARGS+=("--array=0-$((N - 1))")
mkdir -p "$PRUNEIB_ROOT/logs"
export PRUNEIB_REPO="$REPO"
sbatch --parsable --output="$PRUNEIB_ROOT/logs/%x-%A_%a.out" \
    "${SBATCH_ARGS[@]}" "$REPO/slurm/run.sbatch" "$LIST" "$@"
