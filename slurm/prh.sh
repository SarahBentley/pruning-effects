#!/bin/bash
# PRH replication: dense Qwen3 (5 sizes) + DINOv3 (6 sizes), as in Huh et al. (2024).
#   1. features on WIT eval set 0 (+ WikiText-2 perplexity / bits-per-byte for the LLMs), one job per model;
#   2. once all of them succeed: alignment of every pair -> results/prh_{cross,llm,vit}.csv;
#   3. dense features on eval sets 1, 2 and COCO-5k (error bars, robustness; scored by slurm/pruning_extras.sbatch)
#      and dense ImageNet k-NN accuracy for every DINOv3.
#   bash slurm/prh.sh            # extra sbatch args go after, e.g. -p <partition>
# Last line printed: JOBS=<all job ids>, for reproduce.sh to wait on.
set -e
mkdir -p logs results
LLMS="qwen3-0.6b qwen3-1.7b qwen3-4b qwen3-8b qwen3-14b"
VITS="dinov3-vits16 dinov3-vits16plus dinov3-vitb16 dinov3-vitl16 dinov3-vith16plus dinov3-vit7b16"
ids=(); all=()
for m in $LLMS $VITS; do
  ids+=($(sbatch --parsable "$@" slurm/extract.sbatch --model "$m" --method none))
done
all+=("${ids[@]}")
dep="afterok:$(IFS=:; echo "${ids[*]}")"
f() { for m in $1; do printf "features/%s/none_s0.00_seed0.pt " "$m"; done; }
all+=($(sbatch --parsable --dependency="$dep" "$@" slurm/align.sbatch --x $(f "$LLMS") --y $(f "$VITS") --out results/prh_cross.csv --overwrite))
all+=($(sbatch --parsable --dependency="$dep" "$@" slurm/align.sbatch --x $(f "$LLMS") --y $(f "$LLMS") --out results/prh_llm.csv --overwrite))
all+=($(sbatch --parsable --dependency="$dep" "$@" slurm/align.sbatch --x $(f "$VITS") --y $(f "$VITS") --out results/prh_vit.csv --overwrite))
for s in 1 2 coco5k; do
  for m in $LLMS $VITS; do
    all+=($(sbatch --parsable "$@" slurm/extract.sbatch --model "$m" --method none --eval-set $s --no-ppl))
  done
done
for m in $VITS; do
  all+=($(sbatch --parsable "$@" slurm/imagenet_model.sbatch "$m" none))
done
echo "submitted ${#all[@]} jobs"
echo "JOBS=$(IFS=,; echo "${all[*]}")"
