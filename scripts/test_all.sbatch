#!/bin/bash
# CPU tests: shared library, pruning wrapper, retraining, targeted pruning.
#SBATCH -p mit_normal
#SBATCH --job-name=wm-tests
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=slurm-logs/%x-%j.out
module load miniforge
cd /home/sbentley/tinyml-world-models
source .venv/bin/activate
set -e
# The library's tests also build Qwen3 / DINOv3 models (other branches), which our transformers
# (4.41) does not have. Those may fail with exactly that error; any other failure stops the job.
python -m pytest -q tests/test_standardized_pruning.py > /tmp/std_tests_$SLURM_JOB_ID.log 2>&1 || true
tail -3 /tmp/std_tests_$SLURM_JOB_ID.log
if grep "^E  " /tmp/std_tests_$SLURM_JOB_ID.log | grep -vq "has no attribute \(Qwen3Config\|DINOv3ViTConfig\)"; then
  grep "^E  " /tmp/std_tests_$SLURM_JOB_ID.log | sort | uniq -c; echo "LIBRARY TESTS FAILED"; exit 1
fi
grep -q "passed" /tmp/std_tests_$SLURM_JOB_ID.log || { echo "LIBRARY TESTS DID NOT RUN"; exit 1; }
echo "library tests ok (only Qwen3/DINOv3 tests unavailable here)"
python scripts/test_pruning.py
python scripts/test_retrain.py
python scripts/test_targeted.py
echo "ALL SUITES PASSED"
