# Inductive bias probe (Section 3.2)

How pruning changes the world-model metrics of the inductive bias probe
([Vafa et al., 2025](https://arxiv.org/abs/2507.06952)). This folder makes Figures 1, 5 and 6 of
the paper and every number in Section 3.2.

## Reproducing

```bash
cd experiments/inductive_bias_probe
./reproduce.sh                   # redraw the figures from results/results.csv (CPU, ~1 min)
```

To rerun the experiments themselves:

```bash
cp env.sh.example env.sh         # set PRUNEIB_ROOT to ~90 GB of storage (and Slurm options)
./reproduce.sh --full --slurm    # data, 447 conditions, results.csv, figures (run inside tmux)
```

`--full` takes about 210 GPU-hours on L40S GPUs: about 70 for the lattice and 140 for Othello,
most of it Othello pretraining. Without `--slurm` it runs everything on the local GPU. Every
step skips what is already done, so the same command continues after an interruption. The new
`results.csv` and figures go to `$PRUNEIB_ROOT/results/`; the committed ones are left as they are.
`./reproduce.sh --full --smoke` runs the whole pipeline with tiny models, to check a setup
first (about 30 minutes on 4 GPUs; use a separate `PRUNEIB_ROOT`, and `PRUNEIB_DATA` can point
at existing data).

The environment is pinned in `uv.lock` (Python 3.12, PyTorch 2.13 with CUDA 13.0) and made by
`uv sync`, which `reproduce.sh` runs if needed. Tests: `.venv/bin/python -m pytest -q` (63 tests,
CPU, ~35 s).

## What is run

| | Lattice | Othello |
|---|---|---|
| Data | 100,000 random walks of 100 moves on 5 positions | 20M games of uniformly random legal moves |
| Model | GPT, 12 layers, width 768, 12 heads (85M parameters); 3 seeds | the same |
| Pretraining | 10,000 steps, batch 128 | 350,000 steps, batch 256 |
| Pruning | 6 methods × 5, 10, 15, 20, 25, 50, 75, 90% | the same |
| Retraining, mask fixed | 25–90%, 1,000 steps | 50–90%, 5,000 steps |
| Smaller dense models | widths 660, 540, 384, 240 (25–90%) | widths 540, 384, 240 (50–90%) |
| Accuracy | legal-set accuracy, 1,000 held-out walks | top-1 move legal, 2,000 held-out games |
| Probe inputs | every position of 100 held-out walks | boards after moves 6–10 of 210 openings |

- **Pruning** uses the project's shared library (`standardized_pruning.py` and `pruning_spec.md`
  at the repo root): random, magnitude, Wanda, and the three channel methods, which remove MLP
  neurons. For the channel methods the sparsity in a condition's name is the share of neurons;
  the figures plot the share of block weights removed (two-thirds of it).
- **The probe** follows the paper's code: 100 datasets, each labelling 100 training sequences
  with a random function of the state at one position; a fresh two-way head; 100 full-batch AdamW
  steps (learning rate 6e-4); then predictions on the probe inputs. R-IB = `same_state_ib`,
  D-IB = `diff_state_loss`. Pruned weights stay at zero throughout.
- Optimizer everywhere: AdamW, β = (0.9, 0.95), weight decay 0.1, gradient clipping 1.0,
  constant learning rate 6e-4. Pretraining and retraining keep the weights with the lowest
  validation loss.

## Results

- `results/results.csv`: one row per condition and seed. `kind` is `dense`, `small`, `oneshot`
  or `retrained` (`retrained/none` is the unpruned model given the same retraining).
  `prunable_sparsity` is the share of block weights removed. Accuracy: `ntp_legal_set_acc`
  (lattice), `ntp_top1_legal` (Othello). Probe: `ib_same_state_ib` (R-IB), `ib_diff_state_loss`
  (D-IB), and their standard errors across the 100 probe datasets; `fit_acc_mean` is the probe
  fits' accuracy on their own training points.
- `results/ib_probe_diagram`, `ib_oneshot`, `ib_retrained`: Figures 1, 5 and 6 (PDF, PNG, and
  the CSV of plotted values: means and standard errors over the three seeds).

## Reproducibility notes

- The data regenerate exactly, and masks are computed on the CPU, so they do not depend on the GPU.
- GPU training is not bit-reproducible (some PyTorch kernels are not deterministic), so a rerun
  is another draw of the same experiment. In a rerun of four conditions with this code, the
  masks and one-shot accuracies were identical to the stored runs, and the probe metrics of
  models built from the stored dense models agreed within one standard error (0.01 or less). A
  model pretrained again from scratch (lattice, smaller dense model at 90%) reached the same
  accuracy but R-IB 0.62 instead of 0.54 (its three seeds: 0.54–0.56). The findings rest on
  means over three seeds.
- 42 random-pruning conditions (lattice 25–90%, Othello 50–90%, one-shot and retrained) were run
  before this code moved to the shared library, with uniform masks over each whole weight matrix
  from another random generator. A rerun draws the library's masks instead: the same kind of mask
  (the shared library treats query, key and value as separate matrices), different draws.

## Differences from the paper's code

The model code and the Othello board engine are copied unchanged into `src/pruneib/upstream/`
([inductive-bias-probes](https://github.com/keyonvafa/inductive-bias-probes) at `75152cc` and
[othello_world](https://github.com/likenneth/othello_world); MIT licences). Data generation and
metrics are ported and tested against that code (`tests/`). Differences:

- Pruned weights are held at zero during retraining and the probe.
- R-IB and D-IB use every probe input instead of a random 2,000; the pair counts are exact.
- Each probe head is initialised from seed 1337 + dataset index, the same for every model.
- Othello models are pretrained for 350,000 steps instead of 1.6M.

## Layout

```
reproduce.sh            the one entry point
src/pruneib/
  conditions.py         the 447 conditions and their ids, e.g. lattice-S5/gpt/seed0/retrained/wanda/s75
  run.py                one condition end to end: pretrain or prune, retrain, accuracy, probe
  probe.py, metrics.py  the probe and R-IB / D-IB
  training.py           next-token training with the mask held fixed
  pruning.py            masks from the shared library
  lattice.py, othello.py, models.py, results.py, cli.py
  upstream/             vendored model code and Othello engine
scripts/                figures.py (Figures 5, 6), diagram.py (Figure 1), run_list.sbatch (Slurm array task)
tests/
results/
```
