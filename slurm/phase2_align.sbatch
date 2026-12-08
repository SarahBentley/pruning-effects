#!/bin/bash -l
# Phase-2 alignment over whatever pruned feature files exist (globbed at run time).
#   cross_llm: pruned Qwen3   (x) vs. every dense DINOv3 (y), max over layer pairs
#   cross_vit: pruned DINOv3  (x) vs. every dense Qwen3  (y), max over layer pairs
#   (cross_*: score = max over layer pairs; score_fixed = at the dense pair's best layers from phase1_cross.csv)
#   drift:     pruned model   (x) vs. its own dense model (y), matched layers (diag)
#SBATCH -J align2
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out

module load miniforge
conda activate pruning-rep
cd "$SLURM_SUBMIT_DIR"
shopt -s nullglob
pruned() { local fs=(features/$1/{magnitude,wanda,wanda-c4,wanda-in,random,ch-*}_*.pt); printf "%s\n" "${fs[@]}"; }  # nullglob: no match -> nothing (bare ls would list cwd)

python align.py --x $(for m in features/qwen3-*; do pruned ${m#features/}; done) \
  --y features/dinov3-*/none_s0.00_seed0.pt --fixed-from results/phase1_cross.csv \
  --out results/phase2_cross_llm.csv --overwrite
python align.py --x $(for m in features/dinov3-*; do pruned ${m#features/}; done) \
  --y features/qwen3-*/none_s0.00_seed0.pt --fixed-from results/phase1_cross.csv \
  --out results/phase2_cross_vit.csv --overwrite
rm -f results/phase2_drift.csv
for m in features/*/; do
  m=$(basename $m); files=$(pruned $m)
  [ -n "$files" ] && python align.py --x $files --y features/$m/none_s0.00_seed0.pt --pairing diag \
    --out results/phase2_drift.csv
done
