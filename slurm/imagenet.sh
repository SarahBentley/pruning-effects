#!/bin/bash
# Submit the ImageNet k-NN sweep for every DINOv3 model (dense + magnitude/wanda-in at 4 sparsities + random x 3 seeds).
# ViT-7B is split one job per method so each stays well under the 6 h limit.
#   bash slurm/imagenet.sh [extra sbatch args]
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
for m in dinov3-vits16 dinov3-vits16plus dinov3-vitb16 dinov3-vitl16 dinov3-vith16plus; do
  sbatch "$@" -J imnet-$m slurm/imagenet_model.sbatch $m
done
for meth in none magnitude wanda-in random; do
  sbatch "$@" -J imnet-7b-$meth slurm/imagenet_model.sbatch dinov3-vit7b16 $meth
done
