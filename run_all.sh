#!/bin/bash
# Reproduce the paper: runs each experiment folder's own entry point.
#
#   ./run_all.sh                          rebuild every figure from the saved results (CPU, ~5 min)
#   ./run_all.sh experiments [sbatch args] rerun every experiment on Slurm, then rebuild the figures
#
# `experiments` checks each folder's one-time setup first (see README.md), then starts the three
# experiments in parallel. It takes days and waits for the Slurm jobs, so run it inside tmux or
# screen on a login node. Extra arguments (e.g. `-p <partition>`) are passed to the sbatch calls of
# compression_distinction and representational_alignment; inductive_bias_probe reads its Slurm
# options from its env.sh. Every step skips work that is already done, so the same command
# continues after an interruption. Logs: logs/<experiment>.log.
#
# Environments: compression_distinction uses its .venv, inductive_bias_probe its uv environment
# (made automatically; needs `uv`), and representational_alignment the `pruning-rep` conda
# environment (or set RA_PYTHON=/path/to/python).
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
MODE=${1:-figures}
[ $# -gt 0 ] && shift

CD=experiments/compression_distinction
IB=experiments/inductive_bias_probe
RA=experiments/representational_alignment

ra_python() {
  if [ -n "${RA_PYTHON:-}" ]; then echo "$RA_PYTHON"; return; fi
  command -v conda > /dev/null && conda run -n pruning-rep python -c 'import sys; print(sys.executable)' 2> /dev/null
}

run_cd() (cd "$CD"; [ -f .venv/bin/activate ] && source .venv/bin/activate; "$@")
run_ib() (cd "$IB"; "$@")
run_ra() (
  py=$(ra_python) || { echo "representational_alignment: create the pruning-rep conda env or set RA_PYTHON" >&2; exit 1; }
  cd "$RA"; PYTHON=$py "$@"
)

case $MODE in
  figures)
    echo "=== compression_distinction";   run_cd ./run_all.sh figures
    echo "=== inductive_bias_probe";      run_ib ./reproduce.sh
    echo "=== representational_alignment"; run_ra bash reproduce.sh figures
    echo "Done. Figures are in each experiment's folder (results/figures, results, figures)."
    ;;

  experiments)
    missing=()
    [ -f $CD/data/random-walks/train_sequences.txt ] && { [ -f $CD/ckpts/random-walks/weights.pt ] || [ -f $CD/ckpts/random-walks/model.ckpt ]; } \
      || missing+=("compression_distinction: download data/ and ckpts/ (see $CD/README.md)")
    [ -f $IB/env.sh ] || missing+=("inductive_bias_probe: copy env.sh.example to env.sh and set PRUNEIB_ROOT (see $IB/README.md)")
    command -v uv > /dev/null || missing+=("inductive_bias_probe: install uv (https://docs.astral.sh/uv/)")
    ra_python > /dev/null || missing+=("representational_alignment: set up the pruning-rep environment (see $RA/README.md)")
    if [ ${#missing[@]} -gt 0 ]; then
      echo "Set up first:"; printf '  - %s\n' "${missing[@]}"; exit 1
    fi
    echo "representational_alignment also needs Hugging Face access to DINOv3 and ImageNet, and COCO-5k (see $RA/README.md)."

    mkdir -p logs
    # compression_distinction submits its jobs (figures included) and returns; the other two wait for theirs
    run_cd env SBATCH_ARGS="$*" ./run_all.sh 2>&1 | tee logs/compression_distinction.log
    run_ib ./reproduce.sh --full --slurm > logs/inductive_bias_probe.log 2>&1 & ib=$!
    run_ra bash reproduce.sh experiments "$@" > logs/representational_alignment.log 2>&1 & ra=$!
    echo "inductive_bias_probe and representational_alignment running (logs/); waiting..."
    status=0
    wait $ib || { echo "inductive_bias_probe failed: see logs/inductive_bias_probe.log"; status=1; }
    wait $ra || { echo "representational_alignment failed: see logs/representational_alignment.log"; status=1; }
    echo "compression_distinction: check its Slurm jobs (squeue -u \$USER); its figures job runs when they finish."
    exit $status
    ;;

  -h|--help) sed -n '2,/^set -e/p' "$0" | grep '^#' | cut -c3- ;;
  *) echo "unknown mode: $MODE (see ./run_all.sh --help)"; exit 1 ;;
esac
