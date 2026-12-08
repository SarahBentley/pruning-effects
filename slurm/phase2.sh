#!/bin/bash
# Phase 2: prune every phase-1 model (magnitude / wanda / random x 25-90% sparsity;
# random with 3 seeds; wanda-c4 for LLMs), then score alignment once all pruning jobs have ended.
#   bash slurm/phase2.sh            # extra sbatch args go after, e.g. -p sched_mit_sloan_gpu_r8
set -e
mkdir -p logs results
MODELS="qwen3-0.6b qwen3-1.7b qwen3-4b qwen3-8b qwen3-14b
        dinov3-vits16 dinov3-vits16plus dinov3-vitb16 dinov3-vitl16 dinov3-vith16plus dinov3-vit7b16"
ids=()
for m in $MODELS; do ids+=($(sbatch --parsable "$@" slurm/prune_model.sbatch "$m")); done
for m in $MODELS; do  # Wanda with C4 calibration (Sun et al. setup), language models only
  [[ $m == qwen3-* ]] && ids+=($(sbatch --parsable "$@" slurm/prune_model.sbatch "$m" "wanda-c4"))
done
# afterany: a failed config shouldn't block alignment for the other ~200 files
sbatch --dependency="afterany:$(IFS=:; echo "${ids[*]}")" "$@" slurm/phase2_align.sbatch
echo "submitted ${#ids[@]} pruning jobs + 1 alignment job"
