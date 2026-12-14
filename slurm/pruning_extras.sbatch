#!/bin/bash -l
#SBATCH -J align-extras
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Rows pruning_align.sbatch leaves out, for results/reports/pruning_effects.md:
#   embeddings-only baseline (method zero) vs. every dense model of the other family: set 0 for all sizes,
#     sets 1/2 and coco5k for the headline pair        -> results/pruning[_<set>]_zero_{llm,vit}.csv
#   dense vs. dense of the other family on sets 1/2 and coco5k (prh_cross.csv is set 0 only), for Δ
#                                                       -> results/pruning_<set>_dense.csv
#   k = 5 / 20 mutual k-NN for Qwen3-14B magnitude / Wanda-C4 at 50% (and dense) vs. dense ViT-7B -> results/pruning_cross_llm_k{5,20}.csv
module load miniforge
conda activate pruning-rep
cd "$SLURM_SUBMIT_DIR"
set -e
for F in features features_set1 features_set2 features_coco5k; do
  tag=${F#features}; tag=${tag:+_${tag#_}}
  python scripts/align.py --x $F/qwen3-*/zero_s1.00_seed0.pt --y $F/dinov3-*/none_s0.00_seed0.pt \
    --fixed-from results/prh_cross.csv --out results/pruning${tag}_zero_llm.csv --overwrite
  python scripts/align.py --x $F/dinov3-*/zero_s1.00_seed0.pt --y $F/qwen3-*/none_s0.00_seed0.pt \
    --fixed-from results/prh_cross.csv --out results/pruning${tag}_zero_vit.csv --overwrite
  [ -n "$tag" ] && python scripts/align.py --x $F/qwen3-*/none_s0.00_seed0.pt --y $F/dinov3-*/none_s0.00_seed0.pt \
    --fixed-from results/prh_cross.csv --out results/pruning${tag}_dense.csv --overwrite
done
for k in 5 20; do
  python scripts/align.py --x features/qwen3-14b/{none_s0.00,magnitude_s0.50,wanda-c4_s0.50}_seed0.pt --y features/dinov3-vit7b16/none_s0.00_seed0.pt \
    --metrics mutual_knn --topk $k --fixed-from results/prh_cross.csv --out results/pruning_cross_llm_k$k.csv --overwrite
done
