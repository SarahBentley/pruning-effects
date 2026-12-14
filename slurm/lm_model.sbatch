#!/bin/bash -l
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -o logs/%x-%j.out
# Downstream tasks (eval_lm.py: HellaSwag zero-shot, full validation set; optionally GSM8K) for one Qwen3 model over configs.
#   sbatch slurm/lm_model.sbatch qwen3-4b "magnitude wanda-c4"
#   sbatch --export=ALL,TASKS="hellaswag gsm8k" slurm/lm_model.sbatch qwen3-14b random
# Sparsity list via SPARSITIES (default: the shared grid), seeds for random / ch-random via SEEDS (default "0 1 2").
# Configs already in results/<task>/<model>/<method>.csv are skipped: safe to resubmit.

module load miniforge
conda activate pruning-rep
export HF_HOME=${HF_HOME:-$HOME/orcd/pool/hf}
cd "$SLURM_SUBMIT_DIR"

model=$1
methods=${2:-"none"}
tasks=${TASKS:-hellaswag}
fail=0
run() { echo "=== $model $*"; python scripts/eval_lm.py --model "$model" "$@" || { echo "FAILED: $model $*"; fail=1; }; }
for method in $methods; do
  case $method in
    none|zero|ch-zero) run --method $method --tasks $tasks; continue ;;   # dense / 100% endpoints: one config
    random|ch-random) seeds=${SEEDS:-0 1 2} ;;
    *) seeds=0 ;;
  esac
  for seed in $seeds; do
    for s in ${SPARSITIES:-0.05 0.10 0.15 0.20 0.25 0.50 0.75 0.90}; do
      run --method $method --sparsity $s --seed $seed --tasks $tasks
    done
  done
done
exit $fail
