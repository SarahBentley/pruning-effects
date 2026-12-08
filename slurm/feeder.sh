#!/bin/bash
# Submit LIST in array chunks, staying under the per-user submit limit of mit_normal_gpu
# (MaxSubmitPU = 64 queued jobs, array tasks counted one by one).
#
#   nohup setsid slurm/feeder.sh LIST [submit.sh options ...] [-- pruneib run options ...] \
#       > "$PRUNEIB_ROOT/logs/feeder-NAME.log" 2>&1 &
#
# Environment:
#   WAIT_FOR    job id(s), comma-separated; nothing is submitted while any is still queued
#   FEED_LIMIT  keep at most this many of my jobs in mit_normal_gpu (default 60)
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/env.sh"
LIST="$(realpath "$1")"
shift
SB=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
    SB+=("$1")
    shift
done
[[ "${1:-}" == "--" ]] && shift
RUN=("$@")
LIMIT="${FEED_LIMIT:-60}"
N=$(grep -c . "$LIST")
next=0
echo "$(date -Is) feeding $N conditions from $LIST (limit $LIMIT)"
while (( next < N )); do
    if [[ -n "${WAIT_FOR:-}" ]] && squeue -h -j "$WAIT_FOR" 2>/dev/null | grep -q .; then
        sleep 60
        continue
    fi
    used=$(squeue -u "$USER" -p mit_normal_gpu -h -r 2>/dev/null | wc -l)
    room=$(( LIMIT - used ))
    if (( room > 0 )); then
        end=$(( next + room - 1 ))
        (( end > N - 1 )) && end=$(( N - 1 ))
        if jid=$("$REPO/slurm/submit.sh" "$LIST" "${SB[@]+"${SB[@]}"}" "--array=$next-$end" -- "${RUN[@]+"${RUN[@]}"}" 2>&1); then
            echo "$(date -Is) submitted tasks $next-$end as job $jid"
            next=$(( end + 1 ))
        else
            echo "$(date -Is) submit of $next-$end failed, retrying: $jid"
        fi
    fi
    sleep 60
done
echo "$(date -Is) all $N submitted"
