#!/bin/bash -l
# ImageNet k-NN top-1 for one DINOv3 model over pruning configs, sequentially.
#   sbatch slurm/imagenet_model.sbatch dinov3-vitb16                  # none, magnitude, wanda-in, random (3 seeds)
#   sbatch slurm/imagenet_model.sbatch dinov3-vit7b16 "random"        # only the listed methods
# Sparsity list via the SPARSITIES env var (default: the shared grid in pruning_spec.md,
#   "0.05 0.10 0.15 0.20 0.25 0.50 0.75 0.90"; the dense model is method none).
# Seeds for random / ch-random via the SEEDS env var (default "0 1 2"), e.g. --export=ALL,SEEDS=1 for one seed per job.
# Configs already in results/imagenet/<model>/<method>.csv are skipped: safe to resubmit.
#SBATCH -J imnet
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
methods=${2:-"none magnitude wanda-in random"}
fail=0
run() { echo "=== $model $*"; python scripts/eval_imagenet.py --model "$model" "$@" || { echo "FAILED: $model $*"; fail=1; }; }
for method in $methods; do
  case $method in
    none|zero|ch-zero) run --method $method; continue ;;           # 100% endpoints: one config
    random|ch-random) seeds=${SEEDS:-0 1 2} ;;                        # stochastic: 3 seeds
    *) seeds=0 ;;
  esac
  for seed in $seeds; do
    for s in ${SPARSITIES:-0.05 0.10 0.15 0.20 0.25 0.50 0.75 0.90}; do run --method $method --sparsity $s --seed $seed; done
  done
done
exit $fail
