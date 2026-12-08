#!/bin/bash
# Phase 1: replicate Huh et al. with dense Qwen3 + DINOv3 across sizes.
# Extracts features (+ WikiText-2 ppl/bpb for LLMs) for every model, then one
# alignment job (after all extractions succeed) scores every pair:
#   cross-modal (LLM x ViT), and within-modality (LLM x LLM, ViT x ViT).
#   bash slurm/phase1.sh            # extra sbatch args go after, e.g. -p sched_mit_sloan_gpu_r8
set -e
mkdir -p logs results
LLMS="qwen3-0.6b qwen3-1.7b qwen3-4b qwen3-8b qwen3-14b"
VITS="dinov3-vits16 dinov3-vits16plus dinov3-vitb16 dinov3-vitl16 dinov3-vith16plus dinov3-vit7b16"
ids=()
for m in $LLMS $VITS; do
  ids+=($(sbatch --parsable "$@" slurm/extract.sbatch --model "$m" --method none))
done
dep="afterok:$(IFS=:; echo "${ids[*]}")"
f() { for m in $1; do printf "features/%s/none_s0.00_seed0.pt " "$m"; done; }
sbatch --dependency="$dep" "$@" slurm/align.sbatch --x $(f "$LLMS") --y $(f "$VITS") --out results/phase1_cross.csv --overwrite
sbatch --dependency="$dep" "$@" slurm/align.sbatch --x $(f "$LLMS") --y $(f "$LLMS") --out results/phase1_llm.csv --overwrite
sbatch --dependency="$dep" "$@" slurm/align.sbatch --x $(f "$VITS") --y $(f "$VITS") --out results/phase1_vit.csv --overwrite
echo "submitted ${#ids[@]} extraction jobs + 3 alignment jobs"
