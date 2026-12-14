#!/bin/bash
# Run every experiment in the paper, then rebuild the figures.
#
#   ./run_all.sh                 submit everything to Slurm (sweep, retraining and maps run in
#                                parallel; the figures are rebuilt once all of them succeed)
#   ./run_all.sh --local         run everything one after another on this machine's GPU
#   ./run_all.sh figures         only rebuild summary.csv and the figures from the saved results
#   ./run_all.sh [--local] sweep retrain maps figures     any subset of the stages
#
# Stages:
#   sweep    one-shot pruning: 6 methods x 8 sparsities (+ the unpruned model; random methods with
#            3 seeds) = 81 runs of run_experiment.py, ~1.2 GPU-hours each   -> results/<run>/
#   retrain  retraining after pruning, 5 runs of retrain.py, ~6 GPU-hours each -> results/retrain/
#   maps     map reconstruction for 4 models (GPU sampling, then a few CPU-hours each to rebuild the map)
#                                                                -> mapping/sequences, mapping/graphs
#   figures  results/summary.csv and results/figures/                          (CPU, ~1 minute)
#
# Every stage skips work whose output already exists, so an interrupted run can just be restarted.
# Slurm: extra sbatch flags (partition, account, GPU type, ...) go in $SBATCH_ARGS; GPU flags are
# dropped for the CPU-only jobs. E.g.
#   SBATCH_ARGS="-p gpu --gres=gpu:a100:1" ./run_all.sh
set -e
cd "$(dirname "$0")"

MODE=slurm
STAGES=()
for a in "$@"; do
  case $a in
    --local) MODE=local ;;
    sweep|retrain|maps|figures) STAGES+=("$a") ;;
    -h|--help) sed -n '2,/^set -e/p' "$0" | grep '^#' | cut -c3-; exit 0 ;;
    *) echo "unknown argument: $a (see ./run_all.sh --help)"; exit 1 ;;
  esac
done
[ ${#STAGES[@]} -eq 0 ] && STAGES=(sweep retrain maps figures)
has() { [[ " ${STAGES[*]} " == *" $1 "* ]]; }
mkdir -p slurm-logs

if [ "$MODE" = local ] || [ "${STAGES[*]}" = figures ]; then
  if has sweep; then
    while read -r cond <&3; do python run_experiment.py $cond; done 3< scripts/conditions.txt
  fi
  if has retrain; then
    while read -r cond <&3; do python retrain.py $cond; done 3< scripts/retrain_conditions.txt
  fi
  if has maps; then
    while read -r cond <&3; do bash scripts/make_map.sh all $cond; done 3< scripts/map_conditions.txt
  fi
  has figures && bash scripts/make_figures.sh
  exit 0
fi

submit() {  # submit <conditions file> <sbatch script> [extra sbatch flags]: one array task per line
  local n; n=$(grep -c . "$1")
  sbatch --parsable --array=1-"$n" "${@:3}" "$2"
}
CPU_ARGS=$(echo "$SBATCH_ARGS" | sed -E 's/--gres[= ][^ ]+//g')   # CPU jobs: no GPU request
JOBS=()
if has sweep; then
  JOBS+=("$(submit scripts/conditions.txt scripts/sweep.sbatch $SBATCH_ARGS)"); echo "sweep: job ${JOBS[-1]}"
fi
if has retrain; then
  JOBS+=("$(submit scripts/retrain_conditions.txt scripts/retrain.sbatch $SBATCH_ARGS)"); echo "retrain: job ${JOBS[-1]}"
fi
if has maps; then
  s=$(submit scripts/map_conditions.txt scripts/map_samples.sbatch $SBATCH_ARGS)
  JOBS+=("$(submit scripts/map_conditions.txt scripts/map_graphs.sbatch $CPU_ARGS --dependency=aftercorr:$s)")
  echo "maps: jobs $s (sampling) and ${JOBS[-1]} (reconstruction)"
fi
if has figures; then
  DEP=""
  [ ${#JOBS[@]} -gt 0 ] && DEP="--dependency=afterok:$(IFS=:; echo "${JOBS[*]}")"
  id=$(sbatch --parsable $DEP $CPU_ARGS --job-name=wm-figures --cpus-per-task=2 --mem=16G --time=01:00:00 \
       --output=slurm-logs/%x-%j.out --wrap="cd $PWD && { [ -f .venv/bin/activate ] && source .venv/bin/activate; } ; bash scripts/make_figures.sh")
  echo "figures: job $id (starts after the jobs above succeed)"
fi
echo "Logs: slurm-logs/"
