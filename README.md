# Pruning × World-Model Metrics (branch: `sarah-world-models`)

This branch is **part 1** of our project *Effects of Pruning on Model Representations* (the full
proposal is the README on [`main`](../../tree/main)). It asks:

> Does pruning preserve, damage, or improve the world model implicit in a transformer, as measured by
> the **compression** and **distinction** metrics of Vafa et al. (2024)?

We take the paper's 1.5B-parameter GPT-2 trained on **random walks** through Manhattan's street graph,
prune it with six methods at four sparsity levels, and measure each pruned model on next-token
validity, valid traversals, compression, distinction, and robustness to detours.

The experiment design, the decisions behind it, the pilot results, and (once the sweep finishes) the
results are in **[EXPERIMENTS.md](EXPERIMENTS.md)**.

## What's in this branch

| Path | What it is |
|---|---|
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Experiment design, pilot results, results |
| [`standardized_pruning.py`](standardized_pruning.py), [`pruning_spec.md`](pruning_spec.md) | The project's shared pruning library and its spec, copied unchanged from `main` |
| [`pruning.py`](pruning.py) | Thin wrapper: applies the shared library to our GPT-2 (calibration routes, run names, MLP-only ablation), plus the targeted-pruning extras |
| [`METHODS.md`](METHODS.md) | Methods write-up: pruning, metrics, retraining |
| [`retrain.py`](retrain.py), [`targeted.py`](targeted.py) | Retraining with fixed masks; targeted pruning (extras) |
| [`metrics.py`](metrics.py) | The paper's metric scripts as functions (logic unchanged), so one pruned model is scored on all of them |
| [`run_experiment.py`](run_experiment.py) | Entry point: load → prune → run metrics → save JSONs |
| [`scripts/`](scripts/) | Slurm jobs, condition lists, aggregation, plotting, tests |
| `results/` | One folder of JSONs per run, `summary.csv`, and `figures/` |
| `results_legacy/` | Results no longer used: random masks drawn before the shared library (GPU generator), the per-matrix Wanda variant, the first pilot |
| [`lab2_pruning (1).ipynb`](lab2_pruning%20(1).ipynb) | The course lab the pruning methods come from (Gemma-3-270M) |
| [`world_models.md`](world_models.md) | The original README of the paper's code, which everything else here builds on |
| `*_test.py`, `model.py`, `utils.py`, `mapping/`, `othello_world/`, … | The paper's code ([keyonvafa/world-model-evaluation](https://github.com/keyonvafa/world-model-evaluation)). `utils.load_model` now uses the weights-only checkpoint when it exists |

## Pruning methods

All pruning goes through the shared library [`standardized_pruning.py`](standardized_pruning.py); the
conventions are in [`pruning_spec.md`](pruning_spec.md) and the write-up in [`METHODS.md`](METHODS.md).
One-shot (no fine-tuning) is the shared condition. Sparsity levels: **0, 5, 10, 15, 20, 25, 50, 75, 90%**.

| Method | Prunes | Score |
|---|---|---|
| `random` (seeds 0, 1, 2) | all block weight matrices, per matrix | random (CPU generator) |
| `magnitude` | all block weight matrices, per matrix | \|W\| |
| `wanda` | all block weight matrices, per output row | \|W\| · ‖X‖ (norms from one pass through the dense model) |
| `ch-random` (seeds 0, 1, 2) | whole MLP channels (zeroed) | random |
| `ch-magnitude` | whole MLP channels (zeroed) | ‖outgoing weights‖₂ |
| `ch-wanda` | whole MLP channels (zeroed) | ‖activation‖ · ‖outgoing weights‖₂ |

- "Block weight matrices" means Q, K and V (split out of GPT-2's fused `c_attn`), the attention output
  projection, and both MLP matrices. Every matrix gets the same sparsity.
- Channel pruning only removes MLP channels, so plots use the *fraction of block weights removed* on
  the x-axis.
- Old run names are still accepted: `wanda_output` → `wanda`, `channel_magnitude` → `ch-magnitude`,
  `channel_wanda` → `ch-wanda`. The library reproduces our earlier masks for these methods
  (`scripts/verify_standardized.py`), so those 25–90% results are reused.
- Extras, outside the shared spec: the MLP-only ablation (`--scope mlp`), retraining after pruning
  (`retrain.py`), and targeted pruning (`taylor_*`, `targeted_*`). See [EXPERIMENTS.md](EXPERIMENTS.md).

## Setup (MIT Engaging)

```bash
# Python 3.11 (the pinned torch 2.3 / numpy 1.26 don't support the miniforge default, 3.14)
module load miniforge
mamba create -y -n wm311 python=3.11
~/.conda/envs/wm311/bin/python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt gdown
```

**Data and checkpoint (random-walks only, about 33 GB):**

```bash
mkdir -p data/random-walks ckpts/random-walks
python - <<'EOF'
import gdown
files = {
 'data/random-walks/all_nodes.pkl': '1c1Ei9VFYGlJt4v0SZ0495EuvzdigNDvz',
 'data/random-walks/all_pairs.pkl': '1Eyq3_s4V0HzHSgCB52WqR0vc7PmJ1RUp',
 'data/random-walks/heldout_sequences.txt': '19ehdLHSLvtSiw2ZgnMB6CeQkTEAc_ZSB',
 'data/random-walks/node_and_direction_to_neighbor.pkl': '1yUuc_RFKAQpVVny2oGKvU3eMqPAZ8fpr',
 'data/random-walks/node_and_neighbor_to_direction.pkl': '1LX3tt-m339KX-bnKRCgc2HDA8ENmcP4h',
 'data/random-walks/shortest_paths.pkl': '1k0PiYf-W2Dx87rmSJdiC2ZEc0Ew_31GO',
 'data/random-walks/tokenizer.pt': '1i1wY5VJ2tMnslLL7QfwvdSAqU31kt6Yh',
 'data/random-walks/valid_turns.pkl': '1ViB6H0YtuicVFOLN3MSkqcnkMPWq6JXX',
 'data/random-walks/train_sequences.txt': '1uybMXRRynvzm-B1hoveEWHGEs2rrMRIV',   # 14.5 GB, used only for Wanda calibration
 'ckpts/random-walks/model.ckpt': '1RkR6PbUGW5aSheJpKFzk-kEdVa6O9P9X',          # 17.8 GB (includes optimizer state)
}
for out, fid in files.items():
    gdown.download(id=fid, output=out, resume=True)
EOF

# One-time: save the weights alone (6 GB). Jobs then load faster and need less memory.
sbatch scripts/strip_ckpt.sbatch
```

`data/` and `ckpts/` are git-ignored.

## Running

Every job runs on a GPU node through Slurm. Don't run models on the login node.

```bash
# Tests (CPU job): shared library, pruning wrapper, retraining, targeted pruning
sbatch scripts/test_all.sbatch

# One condition (on a GPU node)
python run_experiment.py --method wanda --sparsity 0.5

# Full shared grid: scripts/conditions.txt (82 runs: untrained, dense, 6 methods x 8 sparsities,
# random / ch-random x 3 seeds). What was actually run after switching to the shared library is
# scripts/conditions_std.txt: the runs not covered by reused 25-90% results (lines 1-64), and the two
# newer metrics on the reused runs (lines 65-81). The original 34-run grid is conditions_legacy.txt.
# ~70 L40S-minutes per run.
# The per-user GPU caps are 2 on mit_normal_gpu and 4 on mit_preemptable, so lists are split.
sbatch --array=1-20%2 --export=ALL,CONDITIONS=scripts/conditions_std.txt scripts/sweep.sbatch
sbatch -p mit_preemptable --requeue --open-mode=append --gres=gpu:1 --time=08:00:00 --array=21-81%4 \
  --export=ALL,CONDITIONS=scripts/conditions_std.txt scripts/sweep.sbatch

# After the sweep: results/summary.csv and results/figures/
python scripts/aggregate.py
python scripts/plot_results.py
```

Each metric is saved as soon as it finishes, and finished metrics are skipped when a run restarts, so
a failed, timed-out or preempted task can just be resubmitted.

## Reference

Built on the code for Vafa, Chen, Rambachan, Kleinberg & Mullainathan, *Evaluating the World Model
Implicit in a Generative Model*, NeurIPS 2024 ([arXiv:2406.03689](https://arxiv.org/abs/2406.03689)).
Their original README is preserved in [world_models.md](world_models.md).