#!/bin/bash
#SBATCH --job-name=pruneib-smoke
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# GPU check and timings on real-size models. Writes to a throwaway root next to
# PRUNEIB_ROOT that links the real data; delete it afterwards.
#   PRUNEIB_REPO=$PWD sbatch --output=... slurm/smoke.sbatch
set -euo pipefail
REPO="${PRUNEIB_REPO:?set PRUNEIB_REPO to the repo path}"
source "$REPO/env.sh"
DATA="$PRUNEIB_ROOT/data"
export PRUNEIB_ROOT="${PRUNEIB_ROOT}-smoke-${SLURM_JOB_ID}"
mkdir -p "$PRUNEIB_ROOT"
ln -s "$DATA" "$PRUNEIB_ROOT/data"
echo "host $(hostname), root $PRUNEIB_ROOT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
PY="$REPO/.venv/bin/python"
$PY -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
RUN=("$PY" -m pruneib.cli run --device cuda --pretrain-iters 500 --recover-iters 100 --probe-datasets 0:10)
for arch in gpt lstm; do
    "${RUN[@]}" "lattice-S5/$arch/seed0/dense"
    for m in random magnitude wanda structured; do
        "${RUN[@]}" --no-probe "lattice-S5/$arch/seed0/oneshot/$m/s50"
    done
    "${RUN[@]}" "lattice-S5/$arch/seed0/oneshot/wanda/s75"
    "${RUN[@]}" "lattice-S5/$arch/seed0/retrained/structured/s50"
done
echo "done $(date -Is)"
