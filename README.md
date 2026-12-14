# Pruning and World Models

Code and results for the compression-and-distinction part of *The Effects of Pruning on Model
Representations*. We ask how one-shot pruning changes the world model implicit in a transformer,
measured with the metrics of [Vafa et al. (2024)](https://arxiv.org/abs/2406.03689).

We prune their 1.5B-parameter GPT-2 model, trained on random walks through Manhattan, with six
methods at sparsities from 5% to 90%. Before and after pruning we measure next-token accuracy,
compression and distinction (the world-model metrics), valid traversals, and robustness to
detours. We also retrain some pruned models, and reconstruct the street map each model implies.

**Run every command in this README from this folder** (`experiments/compression_distinction/`).
All paths, including `data/` and `ckpts/`, are relative to it.

## Contents

| Path | What it is |
|---|---|
| `run_all.sh` | Runs every experiment, then rebuilds the figures |
| `run_experiment.py` | Prunes the model once, then computes all metrics → `results/<run>/` |
| `retrain.py` | Prunes, retrains with the pruned weights held at zero, re-evaluates → `results/retrain/<run>/` |
| `generate_sequences_for_map.py`, `mapping/` | Samples routes from a model and reconstructs its street map |
| `pruning.py` | Applies the pruning library to this model (Wanda calibration data, sparsity accounting) |
| `standardized_pruning.py`, `pruning_spec.md` | The pruning library shared across our project, and its conventions |
| `metrics.py` | The metrics, as functions. The original metrics are copied from Vafa et al. unchanged; the illegal-move statistics are new |
| `model.py`, `utils.py` | Model and data loading, from Vafa et al. |
| `scripts/` | Run lists, Slurm job scripts, aggregation, plotting |
| `tests/` | Tests of the pruning library, the pruning wrapper and retraining |
| `results/` | Saved results: one folder of JSON files per run, `summary.csv`, `retrain/`, `figures/` |
| `mapping/sequences/`, `mapping/graphs/` | Sampled routes and reconstructed maps for the map figures |

## Pruning methods

All pruning is one-shot: a mask is computed once from the unpruned model and applied, with no
fine-tuning. Sparsities: 5, 10, 15, 20, 25, 50, 75 and 90%.

| Method | What is removed | Score |
|---|---|---|
| `random` (seeds 0–2) | weights of every block matrix, same fraction per matrix | random |
| `magnitude` | weights of every block matrix, same fraction per matrix | \|W\| |
| `wanda` | weights, same fraction per output row | \|W\| · ‖X‖ (input norms from one pass through the unpruned model) |
| `ch-random` (seeds 0–2) | whole MLP channels | random |
| `ch-magnitude` | whole MLP channels | ‖outgoing weights‖₂ |
| `ch-wanda` | whole MLP channels | ‖X‖ · ‖outgoing weights‖₂ |

"Block matrices" are Q, K and V (split out of GPT-2's fused `c_attn`), the attention output
projection and both MLP matrices. Channel methods only prune the MLPs. The figures therefore plot
the fraction of all block weights removed. Details are in [`pruning_spec.md`](pruning_spec.md).

## Setup

Requires Python 3.11 and an NVIDIA GPU; we used one 48 GB L40S per job.

```bash
cd experiments/compression_distinction
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt gdown
```

Download the data and checkpoint released by Vafa et al. (random-walks model only, about 33 GB) into
`data/` and `ckpts/` inside this folder. Both are gitignored. If you already have them elsewhere,
symlink them instead (`ln -s /path/to/data data`, `ln -s /path/to/ckpts ckpts`).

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
 'data/random-walks/train_sequences.txt': '1uybMXRRynvzm-B1hoveEWHGEs2rrMRIV',  # 14.5 GB: Wanda calibration, retraining
 'ckpts/random-walks/model.ckpt': '1RkR6PbUGW5aSheJpKFzk-kEdVa6O9P9X',         # 17.8 GB, includes optimizer state
}
for out, fid in files.items():
    gdown.download(id=fid, output=out, resume=True)
EOF

# Optional: save the weights alone (6 GB) so that every job loads faster and uses less memory
python scripts/strip_ckpt.py
```

Map reconstruction downloads Manhattan's street network from OpenStreetMap (via `osmnx`) the first
time it runs, so the machine needs internet access then.

## Running

```bash
./run_all.sh figures      # rebuild results/summary.csv and all figures from the saved results (CPU, ~1 min)
./run_all.sh              # rerun every experiment on Slurm, then rebuild the figures
./run_all.sh --local      # rerun every experiment on this machine, one after another
./run_all.sh sweep maps   # any subset of the stages: sweep, retrain, maps, figures
```

| Stage | What it runs | Output | Cost |
|---|---|---|---|
| `sweep` | 81 one-shot runs: the unpruned model and 6 methods × 8 sparsities, with 3 seeds for the random methods (`scripts/conditions.txt`) | `results/<run>/` | ~1.2 GPU-hours each |
| `retrain` | 1M routes of retraining for the unpruned model, and for Wanda and channel magnitude at 75% and 90% (`scripts/retrain_conditions.txt`) | `results/retrain/<run>/` | ~6 GPU-hours each |
| `maps` | Route sampling and map reconstruction for the unpruned model and Wanda at 50, 75 and 90% (`scripts/map_conditions.txt`) | `mapping/sequences/`, `mapping/graphs/` | a few minutes of GPU, then a few CPU-hours each |
| `figures` | `scripts/make_figures.sh` | `results/summary.csv`, `results/figures/` | ~1 CPU-minute |

On Slurm, the sweep, retraining and maps run as parallel job arrays, and the figures are rebuilt
once they all succeed. Put cluster-specific `sbatch` flags in `SBATCH_ARGS`, for example
`SBATCH_ARGS="-p gpu --account=mylab" ./run_all.sh`. Every stage skips work whose output already
exists, so after a failure or timeout you can simply run the same command again.

Single runs:

```bash
python run_experiment.py --method wanda --sparsity 0.5            # -> results/wanda_s50_seed0/
python run_experiment.py --method random --sparsity 0.5 --seed 1   # -> results/random_s50_seed1/
python retrain.py --method wanda --sparsity 0.75                   # -> results/retrain/wanda_s75_seed0__ft1000k_lr0.0001_rs0/
scripts/make_map.sh all wanda_s75 --method wanda --sparsity 0.75   # -> mapping/graphs/wanda_s75_*.pkl
```

All metrics use the same evaluation seed, so every model is tested on the same held-out routes and
the same sampled test cases. Retraining writes large checkpoints to `ckpts/retrain/`; change this
with `--ckpt-dir`.

## Results

| Figure | Shows |
|---|---|
| `story_metrics` | Wanda: next-token accuracy against compression and distinction precision |
| `core_metrics` | Every metric for every pruning method |
| `maps_far_wanda`, `maps_zoom_wanda` | Reconstructed maps of the unpruned model and Wanda at 50, 75 and 90% |
| `retraining` | Metrics during retraining |
| `detours` | Detour robustness for every pruning method |

Each `results/<run>/` holds one JSON file per metric: `next_token`, `illegal_moves`, `traversal`,
`compression`, `distinction`, `detour_<type>_p<p>`, plus `prune_report` with the achieved sparsity.
`results/summary.csv` collects the headline numbers of every run.

## Tests

```bash
pytest tests/test_standardized_pruning.py   # pruning library, on tiny models
python tests/test_pruning.py                # pruning wrapper (needs data/random-walks)
python tests/test_retrain.py                # masks and data stream used in retraining (needs data/random-walks)
```

All tests run on the CPU in seconds. The pruning library's tests also cover Qwen3 and DINOv3 models
used elsewhere in our project; those cases are skipped unless a newer `transformers` is installed.

## Acknowledgments

This repository builds on the code of Vafa et al. (2024),
[keyonvafa/world-model-evaluation](https://github.com/keyonvafa/world-model-evaluation), released
under the MIT license (see [`LICENSE`](LICENSE)). The model checkpoint, data, metric code, map
reconstruction (`mapping/`), `model.py` and `utils.py` come from there. If you use this code, please
also cite their paper:

```bibtex
@inproceedings{vafa2024evaluating,
  title     = {Evaluating the World Model Implicit in a Generative Model},
  author    = {Vafa, Keyon and Chen, Justin Y. and Rambachan, Ashesh and Kleinberg, Jon and Mullainathan, Sendhil},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024}
}
```
