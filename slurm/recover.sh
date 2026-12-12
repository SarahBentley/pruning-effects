#!/bin/bash
# Recovery experiment (results/reports/pruning_effects.md, "Recovering alignment after pruning"):
#   1. tokenize 1.05B FineWeb-Edu tokens (slurm/prep_fineweb.sbatch);
#   2. 8 runs to 99.9M tokens: {dense Qwen3-0.6B, dense Qwen3-1.7B, Qwen3-1.7B Wanda-C4-pruned to 0.6B's total
#      parameters (79.8%), and to 0.6B's prunable weights (68.75%)} x learning rate {1e-4, 1e-5};
#   3. the lr 1e-4 runs except dense 1.7B continue to 1B tokens (--resume, fresh optimizer).
#   bash slurm/recover.sh        # extra sbatch args go after, e.g. -p <partition>
# Last line printed: JOBS=<all job ids>.
set -e
mkdir -p logs data
DATA=data/fineweb_edu_qwen3_1b.u32
E1=0,1e6,5e6,10e6,20e6,30e6,40e6,60e6,80e6,99942400
E2=150e6,200e6,300e6,400e6,500e6,700e6,1000e6
ENV=--export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
prep=$(sbatch --parsable "$@" slurm/prep_fineweb.sbatch --tokens 1_050_000_000 --out $DATA)
all=($prep)
run() {  # run <name> <long: 1 = continue to 1B> <recover.py model args...>
  local name=$1 long=$2; shift 2
  local j=$(sbatch --parsable -J rec-$name --dependency=afterok:$prep $ENV "${SB[@]}" slurm/recover.sbatch "$@" \
            --data $DATA --micro 2 --tokens 99942400 --eval-at $E1)
  all+=($j)
  if [ $long = 1 ]; then
    all+=($(sbatch --parsable -J rec1b-$name --dependency=afterok:$j -t 24:00:00 $ENV "${SB[@]}" slurm/recover.sbatch "$@" \
            --data $DATA --micro 2 --resume --tokens 1000e6 --eval-at $E2))
  fi
}
SB=("$@")
PRUNED="--model qwen3-1.7b --method wanda-c4"
for lr in 1e-4 1e-5; do
  long=0; [ $lr = 1e-4 ] && long=1
  run d06-$lr $long --model qwen3-0.6b --lr $lr
  run d17-$lr 0     --model qwen3-1.7b --lr $lr
  run tot-$lr $long $PRUNED --match qwen3-0.6b --lr $lr
  run pru-$lr $long $PRUNED --sparsity 0.6875 --lr $lr
done
echo "submitted ${#all[@]} jobs"
echo "JOBS=$(IFS=,; echo "${all[*]}")"
