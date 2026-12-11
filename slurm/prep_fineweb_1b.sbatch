#!/bin/bash
#SBATCH -J prep-fineweb-1b
#SBATCH -p ou_sloan_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/prep-fineweb-1b-%j.out
# Tokenize ~1B FineWeb-Edu tokens for the long recovery runs (CPU work; run on the GPU partition because its nodes have
# the runtime libraries our env needs). Then check that the first 99,942,400 tokens equal the 100M file the earlier
# runs trained on, so --resume continues on new data without repeats. Fails (no dependent training) on any mismatch.
set -euo pipefail
cd /home/rachelli/projects/pruning-effects
PY=~/.conda/envs/pruning-rep/bin/python
$PY prepare_fineweb.py --tokens 1_050_000_000 --out data/fineweb_edu_qwen3_1b.u32
$PY - <<'PYEOF'
import numpy as np
old = np.memmap("data/fineweb_edu_qwen3.u32", dtype=np.uint32, mode="r")
new = np.memmap("data/fineweb_edu_qwen3_1b.u32", dtype=np.uint32, mode="r")
n = 99_942_400
assert len(new) >= 1_000_000_000, len(new)
same = all(np.array_equal(old[i:i + 10_000_000], new[i:i + 10_000_000]) for i in range(0, n, 10_000_000))
print(f"old {len(old)} tokens, new {len(new)} tokens; first {n} identical: {same}")
assert same, "prefix mismatch"
PYEOF
