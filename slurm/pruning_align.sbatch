#!/bin/bash -l
# Pruning-effects alignment over whatever pruned feature files exist (globbed at run time).
#   sbatch slurm/pruning_align.sbatch                    # eval set 0: features/        -> results/pruning_*.csv
#   sbatch slurm/pruning_align.sbatch features_set1      # other eval sets              -> results/pruning_set1_*.csv
#   cross_llm: pruned Qwen3   (x) vs. every dense DINOv3 (y), max over layer pairs
#   cross_vit: pruned DINOv3  (x) vs. every dense Qwen3  (y), max over layer pairs
#   (cross_*: score = max over layer pairs; score_fixed = at the dense pair's best layers from prh_cross.csv,
#    i.e. chosen on eval set 0, so held out on the other sets)
#   drift:     pruned model   (x) vs. its own dense model (y), matched layers (diag)
#SBATCH -J align2
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out

module load miniforge
conda activate pruning-rep
cd "$SLURM_SUBMIT_DIR"
shopt -s nullglob
F=${1:-features}
tag=${F#features}; tag=${tag:+_${tag#_}}   # features -> "", features_set1 -> _set1, features_coco5k -> _coco5k
pruned() { local fs=($F/$1/{magnitude,wanda-c4,wanda-in,random,ch-*}_*.pt); printf "%s\n" "${fs[@]}"; }  # nullglob: no match -> nothing (bare ls would list cwd)
fail=0

cross() {  # cross <pruned family glob> <dense family glob> <out name>
  local xs=() ys=($F/$2/none_s0.00_seed0.pt)
  for m in $F/$1; do xs+=($(pruned ${m#$F/})); done
  if [ ${#xs[@]} -eq 0 ] || [ ${#ys[@]} -eq 0 ]; then echo "skip $3: no pruned or no dense files in $F"; return; fi
  python align.py --x "${xs[@]}" --y "${ys[@]}" --fixed-from results/prh_cross.csv \
    --out results/pruning${tag}_$3.csv --overwrite || { echo "FAILED: $3"; fail=1; }
}
cross "qwen3-*" "dinov3-*" cross_llm
cross "dinov3-*" "qwen3-*" cross_vit

rm -f results/pruning${tag}_drift.csv
for m in $F/*/; do
  m=$(basename $m); files=$(pruned $m)
  [ -n "$files" ] && [ -f $F/$m/none_s0.00_seed0.pt ] && { python align.py --x $files --y $F/$m/none_s0.00_seed0.pt \
    --pairing diag --out results/pruning${tag}_drift.csv || { echo "FAILED: drift $m"; fail=1; }; }
done
exit $fail
