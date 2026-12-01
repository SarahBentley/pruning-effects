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
| [`pruning.py`](pruning.py) | The six pruning methods, adapted from our lab 2 notebook to GPT-2 |
| [`metrics.py`](metrics.py) | The paper's metric scripts as functions (logic unchanged), so one pruned model is scored on all of them |
| [`run_experiment.py`](run_experiment.py) | Entry point: load → prune → run metrics → save JSONs |
| [`scripts/`](scripts/) | Slurm jobs, the 34-run grid (`conditions.txt`), aggregation, plotting, pruning unit tests |
| `results/` | One folder of JSONs per run, `summary.csv`, and `figures/` |
| [`lab2_pruning (1).ipynb`](lab2_pruning%20(1).ipynb) | The course lab the pruning methods come from (Gemma-3-270M) |
| [`world_models.md`](world_models.md) | The original README of the paper's code, which everything else here builds on |
| `*_test.py`, `model.py`, `utils.py`, `mapping/`, `othello_world/`, … | The paper's code ([keyonvafa/world-model-evaluation](https://github.com/keyonvafa/world-model-evaluation)). `utils.load_model` now uses the weights-only checkpoint when it exists |

## Pruning methods

All one-shot, with no fine-tuning afterwards. Sparsity levels: 25, 50, 75, 90%.

| Method | Prunes | Score |
|---|---|---|
| `random` (3 seeds) | all block linear layers | random |
| `magnitude` | all block linear layers | \|W\| |
| `wanda_matrix` | all block linear layers, one cut per matrix (notebook variant) | \|W\| · ‖X‖ |
| `wanda_output` | all block linear layers, one cut per output neuron (paper variant) | \|W\| · ‖X‖ |
| `channel_magnitude` | whole MLP neurons | ‖outgoing weights‖ |
| `channel_wanda` | whole MLP neurons | ‖activation‖ · ‖outgoing weights‖ |

"All block linear layers" (attention Q/K/V/out and both MLP layers) is standard practice for LLM
pruning. Channel pruning only removes MLP neurons, so plots use *fraction of block weights removed* on
the x-axis. See [EXPERIMENTS.md](EXPERIMENTS.md) for details.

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
# Unit tests for the pruning code (tiny model, CPU, a few seconds)
python scripts/test_pruning.py

# One condition (on a GPU node)
python run_experiment.py --method wanda_output --sparsity 0.5

# Full grid: 34 runs, ~70 L40S-minutes each. The per-user GPU caps are 2 on mit_normal_gpu and 4 on
# mit_preemptable, so the grid is split across both partitions.
sbatch --array=1-12%2 scripts/sweep.sbatch
sbatch -p mit_preemptable --requeue --open-mode=append --time=08:00:00 --array=13-34%4 scripts/sweep.sbatch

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