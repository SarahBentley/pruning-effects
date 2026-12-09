#!/bin/bash
# Re-run every pruned config with the shared pruning library (standardized_pruning.py, pruning_spec.md)
# on the shared sparsity grid (0.05 0.10 0.15 0.20 0.25 0.50 0.75 0.90; dense = method none).
#
#   DRY_RUN=1 bash slurm/rerun_standardized.sh     # print what would happen, change nothing
#   bash slurm/rerun_standardized.sh               # extra sbatch args go after, e.g. -p sched_mit_sloan_gpu_r8
#   SKIP_MOVE=1 bash slurm/rerun_standardized.sh   # resubmit only (results already moved); finished configs
#                                                  # are skipped by extract.py / eval_imagenet.py
#
# 1. Old pruned results move to *_legacy/: features{,_set1,_set2,_coco5k}/ -> *_legacy/, and
#    results/phase2*.csv + results/imagenet/ -> results_legacy/. Dense results are copied back
#    (features*/*/none_s0.00_seed0.pt, results/imagenet/*/none.csv): pruning doesn't touch them.
#    results/phase1_*.csv (dense alignment, used for score_fixed) stays where it is.
# 2. Submits one job per (model, method[, seed]) so every job stays under the 6 h limit:
#      eval set 0          all 11 models: extraction + WikiText-2 ppl
#      sets 1, 2, coco5k   Qwen3-14B and DINOv3 ViT-7B (the headline models): extraction
#      ImageNet k-NN       all 6 DINOv3 models
# 3. One alignment job per eval set, after that set's extraction jobs have all ended (afterany).
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

LLMS="qwen3-0.6b qwen3-1.7b qwen3-4b qwen3-8b qwen3-14b"
VITS="dinov3-vits16 dinov3-vits16plus dinov3-vitb16 dinov3-vitl16 dinov3-vith16plus dinov3-vit7b16"
HEADLINE="qwen3-14b dinov3-vit7b16"
EXTRA_SETS="1 2 coco5k"
DRY=${DRY_RUN:-0}
COUNT=$(mktemp); trap 'rm -f "$COUNT"' EXIT

run() { if [ "$DRY" = 1 ]; then echo "    $*"; else "$@"; fi; }
sb() {  # submit; print the job id (a fake one in a dry run)
  echo >> "$COUNT"
  if [ "$DRY" = 1 ]; then echo "    sbatch $*" >&2; wc -l < "$COUNT" | tr -d ' '; else sbatch --parsable "$@"; fi
}
featdir() { case $1 in 0) echo features ;; coco5k) echo features_coco5k ;; *) echo "features_set$1" ;; esac; }

# --- 1. move old results aside ---------------------------------------------------------------
[ "${SKIP_MOVE:-0}" = 1 ] && echo "SKIP_MOVE=1: not moving anything"
for set in $([ "${SKIP_MOVE:-0}" = 1 ] || echo 0 $EXTRA_SETS); do
  d=$(featdir $set)
  [ -d "$d" ] || continue
  if [ -e "${d}_legacy" ]; then echo "ERROR: ${d}_legacy already exists; move it away first" >&2; exit 1; fi
  echo "move $d -> ${d}_legacy, copy its dense files back"
  run mv "$d" "${d}_legacy"
  src=$([ "$DRY" = 1 ] && echo "$d" || echo "${d}_legacy")
  for f in "$src"/*/none_s0.00_seed0.pt; do
    [ -e "$f" ] || continue
    m=$(basename "$(dirname "$f")")
    run mkdir -p "$d/$m"; run cp -p "${d}_legacy/$m/none_s0.00_seed0.pt" "$d/$m/"
  done
done
if [ "${SKIP_MOVE:-0}" != 1 ] && { compgen -G "results/phase2*.csv" >/dev/null || [ -d results/imagenet ]; }; then
  if [ -e results_legacy ]; then echo "ERROR: results_legacy already exists; move it away first" >&2; exit 1; fi
  echo "move results/phase2*.csv and results/imagenet -> results_legacy/, copy dense ImageNet rows back"
  run mkdir -p results_legacy
  for f in results/phase2*.csv; do [ -e "$f" ] && run mv "$f" results_legacy/; done
  if [ -d results/imagenet ]; then
    run mv results/imagenet results_legacy/imagenet
    src=$([ "$DRY" = 1 ] && echo results/imagenet || echo results_legacy/imagenet)
    for f in "$src"/*/none.csv; do
      [ -e "$f" ] || continue
      m=$(basename "$(dirname "$f")")
      run mkdir -p "results/imagenet/$m"; run cp -p "results_legacy/imagenet/$m/none.csv" "results/imagenet/$m/"
    done
  fi
fi

# --- 2. submit ---------------------------------------------------------------------------------
jobs_for() {  # one job per entry; "method:seed" pins one seed
  local x=$([[ $1 == qwen3-* ]] && echo c4 || echo in)
  echo "magnitude wanda wanda-$x ch-magnitude ch-wanda ch-wanda-$x" \
       "random:0 random:1 random:2 ch-random:0 ch-random:1 ch-random:2 zero+ch-zero"
}
submit_model() {  # submit_model <prefix> <export extra> <script> <model> <sbatch args...>  -> job ids
  local prefix=$1 extra=$2 script=$3 m=$4; shift 4
  for job in $(jobs_for "$m"); do
    local meth=${job%%:*} exp=ALL
    [ "$meth" != "$job" ] && exp="ALL,SEEDS=${job#*:}"
    sb --export="$exp${extra:+,$extra}" -J "$prefix-$m-${job/:/-s}" "$@" "$script" "$m" "${meth//+/ }"
  done
}

echo "eval set 0: all models"
ids=()
for m in $LLMS $VITS; do ids+=($(submit_model std "" slurm/prune_model.sbatch "$m" "$@")); done
sb --dependency="afterany:$(IFS=:; echo "${ids[*]}")" -J std-align "$@" slurm/phase2_align.sbatch features >/dev/null

for set in $EXTRA_SETS; do
  echo "eval set $set: $HEADLINE"
  ids=()
  for m in $HEADLINE; do ids+=($(submit_model "std$set" "EXTRA=--eval-set $set" slurm/prune_model.sbatch "$m" "$@")); done
  sb --dependency="afterany:$(IFS=:; echo "${ids[*]}")" -J "std$set-align" "$@" slurm/phase2_align.sbatch "$(featdir $set)" >/dev/null
done

echo "ImageNet k-NN: all DINOv3 models"
for m in $VITS; do submit_model imnet "" slurm/imagenet_model.sbatch "$m" "$@" >/dev/null; done

echo "submitted $(wc -l < "$COUNT" | tr -d ' ') jobs$([ "$DRY" = 1 ] && echo ' (dry run: nothing submitted, nothing moved)')"
