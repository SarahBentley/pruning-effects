#!/bin/bash
# Run feeder.sh on a second list once an earlier feeder has submitted all of its jobs and
# those jobs have left the queue (finished or failed).
#
#   nohup setsid slurm/after_feeder.sh EARLIER_FEEDER_LOG LIST [feeder.sh arguments ...] \
#       > "$PRUNEIB_ROOT/logs/feeder-NAME.log" 2>&1 &
#
# Example (mask-released probe after the Othello prune stage):
#   slurm/after_feeder.sh $PRUNEIB_ROOT/logs/feeder-othello-prune.log \
#       $PRUNEIB_ROOT/lists/othello_unmasked.txt --res --job-name=othello-unmasked -- --release-mask
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$1"
shift
echo "$(date -Is) waiting until $LOG reports that everything was submitted"
until grep -qE " all [0-9]+ submitted$" "$LOG"; do
    sleep 60
done
JOBS=$(grep -oE " as job [0-9]+" "$LOG" | awk '{print $3}' | paste -sd,)
echo "$(date -Is) then waiting for jobs $JOBS"
WAIT_FOR="$JOBS" exec "$REPO/slurm/feeder.sh" "$@"
