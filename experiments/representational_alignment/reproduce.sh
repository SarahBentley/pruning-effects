#!/bin/bash
# One command to reproduce the results of this branch.
#
#   bash reproduce.sh               # = figures: rebuild every figure from the committed result CSVs (CPU, ~2 min)
#   bash reproduce.sh test          # unit tests (alignment metrics, pruning library)
#   bash reproduce.sh experiments   # rerun every experiment from scratch on a Slurm cluster, then rebuild the figures
#
# `experiments` submits GPU jobs and waits for them, so run it inside tmux/screen on a login node. It takes days of
# GPU time in total (most of it the pruning sweep: 11 models x 82 configs, plus ImageNet and HellaSwag). Extra
# arguments are passed to every sbatch call, e.g. `bash reproduce.sh experiments -p <partition>`. Steps that are
# already done are skipped by the job scripts, so the command can be rerun after an interruption.
#
# Python: the `pruning-rep` conda environment (see README.md), or set PYTHON=/path/to/python.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
mode=${1:-figures}
[ $# -gt 0 ] && shift

step() { printf '\n=== %s\n' "$*"; }

figures() {
  step "PRH replication figures (results/reports/prh_replication.md)"
  for m in mutual_knn cka; do $PY scripts/plot_prh.py --metric $m; done
  $PY scripts/plot_prh_vit7b.py > /dev/null
  step "Pruning-effects figures (results/reports/pruning_effects.md)"
  for m in mutual_knn cka; do
    $PY scripts/plot_pruning_sizes.py --metric $m > /dev/null   # sparsity grids, Pareto frontiers, collapse table
    $PY scripts/plot_dualaxis.py --metric $m                    # alignment and performance vs. sparsity
    $PY scripts/plot_hs_alignment.py --metric $m                # alignment vs. HellaSwag accuracy (Qwen3)
    $PY scripts/plot_acc_alignment.py --metric $m               # alignment vs. ImageNet accuracy (DINOv3)
    $PY scripts/plot_coco.py --metric $m                        # COCO-5k robustness (headline pair)
    $PY scripts/plot_recover.py --metric $m                     # recovery by continued pretraining
  done
  step "done: figures/ (png + pdf); derived tables in results/"
}

# Wait for Slurm jobs (comma-separated ids) to leave the queue; fail if any did not complete.
wait_jobs() {
  local ids=$1
  echo "waiting for jobs $ids"
  while [ -n "$(squeue -h -j "$ids" 2>/dev/null)" ]; do sleep 300; done
  local bad
  bad=$(sacct -n -X -P -j "$ids" -o JobID,State | grep -v COMPLETED || true)
  if [ -n "$bad" ]; then echo "jobs did not complete (see logs/):"; echo "$bad"; exit 1; fi
}

# Run a launcher that prints JOBS=<ids> as its last line, then wait for those jobs.
launch() {
  local out
  out=$("$@")
  echo "$out"
  wait_jobs "$(echo "$out" | sed -n 's/^JOBS=//p')"
}

experiments() {
  mkdir -p logs results
  step "parameter counts (meta device, no weights)"
  $PY scripts/param_counts.py
  step "1/5 PRH replication: dense features, alignment, dense ImageNet (slurm/prh.sh)"
  launch bash slurm/prh.sh "$@"
  step "2/5 pruning sweep: features, ImageNet, alignment, HellaSwag (slurm/manage.py, checked every 20 min)"
  while true; do
    out=$($PY slurm/manage.py)
    echo "$out" | tail -8
    if echo "$out" | grep -q "ALL DONE"; then break; fi
    if echo "$out" | grep -q "STUCK"; then echo "a unit failed 3 times: see logs/ and slurm/manage.py"; exit 1; fi
    sleep 1200
  done
  step "3/5 extra alignment rows and bootstrap error bars"
  ids="$(sbatch --parsable "$@" slurm/pruning_extras.sbatch),$(sbatch --parsable "$@" slurm/bootstrap.sbatch)"
  wait_jobs "$ids"
  step "4/5 recovery by continued pretraining (slurm/recover.sh)"
  launch bash slurm/recover.sh "$@"
  step "5/5 figures"
  figures
}

case $mode in
  figures) figures ;;
  test) $PY -m pytest -q tests ;;
  experiments) experiments "$@" ;;
  *) echo "usage: bash reproduce.sh [figures|test|experiments [sbatch args]]"; exit 2 ;;
esac
