#!/bin/bash -l
# All pruning configs for one model, sequentially (one GPU allocation per model).
#   sbatch slurm/prune_model.sbatch qwen3-4b                 # magnitude, wanda, random (3 seeds)
#   sbatch slurm/prune_model.sbatch qwen3-4b "wanda-c4"      # only the listed methods
#   (random / ch-random: seeds 0-2; zero / ch-zero: a single 100% config; ch-*: sparsity = MLP channel fraction c)
# Sparsity list via the SPARSITIES env var (default: the shared grid in pruning_spec.md,
#   "0.05 0.10 0.15 0.20 0.25 0.50 0.75 0.90"; the dense model is method none).
# Seeds for random / ch-random via the SEEDS env var (default "0 1 2"), e.g. --export=ALL,SEEDS=1 for one seed per job.
# Extra extract.py args via the EXTRA env var, e.g. sbatch --export=ALL,EXTRA="--eval-set 1" ...
# Existing feature files are skipped, so this is safe to resubmit after a failure.
#SBATCH -J prune
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out

module load miniforge
conda activate pruning-rep
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf}
cd "$SLURM_SUBMIT_DIR"

model=$1
methods=${2:-"magnitude wanda random"}
fail=0
run() { echo "=== $model $EXTRA $*"; python extract.py --model "$model" $EXTRA "$@" || { echo "FAILED: $model $*"; fail=1; }; }
for method in $methods; do
  case $method in
    zero|ch-zero) run --method $method; continue ;;           # 100% endpoints: one config
    random|ch-random) seeds=${SEEDS:-0 1 2} ;;                        # stochastic: 3 seeds
    *) seeds=0 ;;
  esac
  for seed in $seeds; do
    for s in ${SPARSITIES:-0.05 0.10 0.15 0.20 0.25 0.50 0.75 0.90}; do run --method $method --sparsity $s --seed $seed; done
  done
done
exit $fail
