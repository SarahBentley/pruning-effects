#!/bin/bash -l
#SBATCH -J bootstrap
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Paired item-bootstrap of the fixed-layer alignment (bootstrap.py) -> results/bootstrap/*.npz:
#   every model of each family on eval set 0, and the headline models (Qwen3-14B, ViT-7B) on eval sets 0, 1, 2.
# Needs the pruned feature files (the pruning sweep, slurm/manage.py) to be finished.
module load miniforge
conda activate pruning-rep
cd "$SLURM_SUBMIT_DIR"
set -e
python scripts/bootstrap.py --features features --family llm
python scripts/bootstrap.py --features features --family vit
for s in 0 1 2; do
  F=features; [ $s != 0 ] && F=features_set$s
  python scripts/bootstrap.py --features $F --family llm --models qwen3-14b --include-zero --out results/bootstrap/headline_set${s}_llm.npz
  python scripts/bootstrap.py --features $F --family vit --models dinov3-vit7b16 --include-zero --out results/bootstrap/headline_set${s}_vit.npz
done
