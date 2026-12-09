# Pruning × inductive-bias probe (branch: `peter-ib-probe`)

This branch is the **inductive-bias-probe part** of our project *Effects of Pruning on Model
Representations*. The full proposal is the README on [`main`](../../tree/main). The question:

> Does pruning preserve, damage, or improve a model's world model, as measured by the
> **inductive-bias probe** of Vafa, Chang, Rambachan & Mullainathan (2025)?

We pretrain transformers and LSTMs on the paper's **lattice** task and transformers on **Othello**.
Each model is pruned with random, magnitude, Wanda, structured and channel pruning at 25–90%
sparsity, used either as is (one-shot) or after brief retraining. We then measure next-token
accuracy and the probe's two metrics, **R-IB** (inputs in the same state get the same prediction)
and **D-IB** (inputs in different states get different predictions). All results are 3 seeds.

The model code is copied unchanged from
[keyonvafa/inductive-bias-probes](https://github.com/keyonvafa/inductive-bias-probes) at `75152cc`
(`src/pruneib/upstream/`, MIT licence). Data generation, probe settings and metric definitions
follow that repo, so the dense results reproduce the paper's.

## Results

All numbers and figures are in [`results/`](results/). `results.csv` has one row per condition
and seed, and `summary.csv` has the mean and SE over seeds. Every figure can be redrawn from these
two files alone (see [Redrawing the figures](#redrawing-the-figures)).

The figures below are transformers on the lattice unless noted. R-IB and D-IB are 1 for the true
world model and 0 when uninformative.

1. **Dense models match the paper.** Transformer R-IB 0.45 and D-IB 0.79 (paper Fig. 5: about 0.52
   and 0.76). LSTM 0.68 and 0.88. The paper reads about 0.56 and 0.84 for the LSTM, but upstream's
   own scripts at `75152cc` give 0.68 on the same data.
2. **One-shot pruning.** Magnitude and Wanda pruning *raise* both metrics at moderate sparsity
   while next-token accuracy falls. Magnitude at 75% gives R-IB 0.75 and D-IB 0.91 at legal-set
   accuracy 0.82. At 90% the metrics are back near the dense values. Random pruning lowers R-IB
   (0.28 at 90%). See `fig1_vs_sparsity.png`, `poster_oneshot_curves*.png`.
3. **Retraining** (1,000 steps, pruning mask kept fixed) restores accuracy to 1.00. With the main
   probe, both metrics stay far above those of the dense model given the same retraining.
   Magnitude at 90% gives R-IB 0.86 and D-IB 0.96, against 0.47 and 0.76. A small dense model with
   the same number of nonzero weights gives 0.55 and 0.89. See `poster_pruning_ib.png`.
4. **…but this gain comes from the probe, not from the pruned model**
   ([`fig5_dense_frozen.png`](results/fig5_dense_frozen.png)). The main probe can only update
   the weights that survived pruning. If the *dense* model is probed with the same weights
   trainable and the rest frozen, it scores as high. Magnitude at 90% gives 0.89 and 0.96, and
   overall the dense model reproduces 113% of the R-IB gain and 97% of the D-IB gain.
   - Against that matched control, magnitude and Wanda pruning change neither metric beyond the
     seed-to-seed noise. Random pruning lowers R-IB by 0.06–0.13.
   - If the probe may update every weight, pruned ones included, the gain disappears: R-IB
     0.24–0.47 and D-IB 0.76–0.79 (`fig4_mask_released.png`).
   - The one-shot models in point 2 use the same restricted probe. Their matched control (the dense
     model with the same masks, `--dense-frozen` on the one-shot lists) has not been run.
5. **Other methods and models.**
   - Structured pruning (whole heads and MLP neurons) lowers transformer R-IB after retraining:
     0.33–0.34 at 75–90%, against 0.47.
   - Channel pruning (MLP neurons only, as in the world-model branch) leaves retrained models at
     the control level.
   - LSTM: after retraining, R-IB is 0.00–0.11 above its control, about what small dense LSTMs
     gain (0.70–0.75 against 0.68).
6. **Othello** (`othello_fig*.png`). Dense: top-1 move legal 0.995, R-IB 0.76, D-IB 0.64.
   - At 75% one-shot sparsity, magnitude and Wanda give the same accuracy (0.92) but trade the two
     metrics: R-IB 0.78 and D-IB 0.64 against 0.61 and 0.85.
   - Random pruning at 50% drops accuracy to 0.20 while R-IB and D-IB stay at the dense level.
   - After retraining, R-IB is within −0.03 to +0.09 of the dense model given the same retraining,
     and D-IB within −0.01 to +0.13.

## What's in this branch

| Path | What it is |
|---|---|
| `src/pruneib/` | The package. See [Code](#code) |
| `scripts/poster_*.py` | The poster figures (`poster_pruning_ib`, `poster_oneshot_curves`, `poster_oneshot_curves_rib_dib`) |
| `slurm/` | Array submission (`submit.sh`, `run.sbatch`), a feeder for the per-user submit limit (`feeder.sh`, `after_feeder.sh`), Othello data jobs, a GPU smoke test |
| `tests/` | 90 CPU tests: metrics against upstream's pairwise code, pruning masks, Othello, end-to-end tiny runs |
| `results/` | `results.csv`, `summary.csv`, and every figure |
| `pyproject.toml`, `uv.lock` | Exact environment (Python 3.12, torch 2.13.0 + CUDA 13.0) |

## Setup

```bash
uv sync                          # Python 3.12, torch 2.13 + CUDA 13.0, pytest (pinned in uv.lock)
cp env.sh.example env.sh         # set PRUNEIB_ROOT to large storage (about 40 GB for the full study)
source env.sh
.venv/bin/python -m pytest -q    # 90 CPU tests, ~40 s
```

Everything large (data, checkpoints, masks, probe outputs, logs) goes under `$PRUNEIB_ROOT`.
Without it, a gitignored `outputs/` folder in the repo is used.

## Redrawing the figures

No GPU or run folders needed:

```bash
.venv/bin/pruneib figures --results results/results.csv -o results
.venv/bin/python scripts/poster_pruning_ib.py --results results/results.csv --out results
.venv/bin/python scripts/poster_oneshot_curves.py --results results/results.csv --out results
```

Drop `--results ...` to rebuild `results.csv` from the run folders under `$PRUNEIB_ROOT/runs`.
Without `-o`/`--out`, the output goes to `$PRUNEIB_ROOT/figures`. The redrawn PNGs and CSVs are
identical to the committed ones.

## Reproducing the runs

Every list of conditions the study ran is defined in `conditions.run_lists()`:

```bash
source env.sh
.venv/bin/pruneib gen-data      # lattice walks (S = 2..5) and 100 probe datasets per S, ~5 s
slurm/othello_data.sh           # Othello games, evaluation set, probe datasets (Slurm CPU jobs, ~2 h)
.venv/bin/pruneib lists         # writes $PRUNEIB_ROOT/lists/<name>.txt for every stage below
```

Submit each list once the lists it depends on are done. Each condition is one GPU array task.

| List | Conditions | Run with | After | Cost per condition (L40S) |
|---|---:|---|---|---|
| `dense`, `small` | 6 + 24 | | | lattice pretraining ~22 min (GPT), plus probe |
| `oneshot`, `retrained` | 96 + 102 | | `dense` | probe ~16 min (GPT), ~2 min (LSTM) |
| `unmasked` | 27 | `--release-mask` | `retrained` | ~16 min |
| `dense_frozen` | 27 | `--dense-frozen` | `retrained` | ~16 min |
| `channel_lattice` | 48 | | `dense` | ~16 min |
| `othello_pretrain` | 12 | | | ~13.5 h (350k steps) |
| `othello_prune` | 57 | | `othello_pretrain` | probe plus 5k retraining steps |
| `othello_unmasked` | 27 | `--release-mask` | `othello_prune` | |
| `channel_othello` | 36 | | `othello_pretrain` | |

```bash
slurm/submit.sh $PRUNEIB_ROOT/lists/dense.txt                    # one array task per line
slurm/submit.sh $PRUNEIB_ROOT/lists/unmasked.txt -- --release-mask
# mit_normal_gpu allows 64 queued jobs per user, so feed long lists instead:
nohup setsid slurm/feeder.sh $PRUNEIB_ROOT/lists/oneshot.txt > $PRUNEIB_ROOT/logs/feeder-oneshot.log 2>&1 &
WAIT_FOR=<job ids> nohup setsid slurm/feeder.sh ...   # waits for earlier jobs to leave the queue first
.venv/bin/pruneib status $PRUNEIB_ROOT/lists/oneshot.txt -v     # progress
.venv/bin/pruneib figures                                        # results.csv, summary.csv, figures
```

Every step writes its own file and is skipped if the file exists. A job that times out or is
preempted can therefore be resubmitted with the same list. That includes Othello pretraining,
which saves its whole training state every 10,000 steps and continues exactly.

- The probe saves every 10 datasets. A condition can be split across jobs with
  `--probe-datasets 0:50` and `--probe-datasets 50:100`; run `pruneib finalize <id>` if neither
  job wrote `ib.json`.
- `settings.json` in each condition records its settings, and a rerun with different settings is
  refused.
- `slurm/submit.sh --res` runs on a rented reservation (`PRUNEIB_RES` in `env.sh`).
- Limits on MIT Engaging: `mit_normal_gpu` allows 2 GPUs per user at a time, with 6 h per job.
  `mit_preemptable` allows 4 (add `--requeue --constraint=rocky8`).

### Seeds and determinism

- Data, masks, Wanda calibration samples, retraining batches and probe heads all come from fixed
  seeds (`run.py`, `lattice.py`, `othello.py`).
- `pruneib gen-data` rewrites the lattice data byte for byte.
- The Othello games regenerate exactly (checked on two 10,000-game chunks).
- `pruneib lists` writes exactly the lists that were run.
- **GPU runs are not bit-reproducible by default, and the study's runs used the default.** Some
  kernels (attention and embedding backward passes, cuBLAS reductions) differ slightly from run
  to run, and training amplifies the differences. Checks on an L40S with the stored seed-0 models:
  - Two probe runs on the same stored model agree on 95.5% of predictions, and each agrees with
    the stored probe about as often (94%).
  - Rerunning dense pretraining ends at different weights with the same accuracy (validation loss
    0.9722 against 0.9720).
  - One-shot Wanda at 75% on that rerun model reaches legal-set accuracy 0.91, against 0.82 stored.

  So a rerun gives another draw of the same experiment, with differences per condition on the
  order of the differences between seeds. The findings rest on means over 3 seeds.
- **`--deterministic`** (any `pruneib run`; through Slurm, `slurm/submit.sh LIST -- --deterministic`)
  makes reruns on the same hardware bit-identical, at about 20% more time. It switches on PyTorch's
  deterministic algorithms and the plain attention kernel (`training.configure_torch`).
  - Checked by running two short passes through pretraining, one-shot pruning, retraining and the
    probe, for the transformer and the LSTM. All models, masks, next-token metrics and probe
    predictions were identical.
  - It is recorded in `settings.json`, so a condition is never continued in the other mode.
  - The study's results were not made with it, so it does not recover their exact numbers.

## Design

| | |
|---|---|
| Task | lattice with S = 5 positions (upstream's default; dense metrics are mid-range there); Othello (transformer only) |
| Models | GPT 768 × 12 layers × 12 heads (85M prunable weights); LSTM 768 × 2 layers (9.4M); upstream sizes |
| Pretraining | lattice: 10k steps, batch 128, AdamW lr 6e-4, wd 0.1; keep the best-validation weights (as upstream). Othello: 350k steps, batch 256 (upstream: 1.6M) |
| Prunable | weight matrices in the blocks / recurrent core. Embeddings, output head, norms, biases stay dense |
| Methods | `random`, `magnitude`, `wanda` (per output row, 128 calibration walks, layers pruned in order), `structured` (GPT MLP neurons + heads, LSTM hidden units, ranked by weight norm); GPT also `channel_magnitude`, `channel_wanda` |
| Sparsity | 25, 50, 75, 90% (Othello and follow-ups: 50, 75, 90%); the same in every layer |
| Arms | `oneshot` (prune, evaluate as is); `retrained` (prune, then next-token training with the mask fixed: lattice 1,000 steps, Othello 5,000) |
| Controls | `retrained/none/s00`: dense model given the same extra training. `small/sNN`: dense model trained from scratch, width √(1−s) × 768, matching the pruned model's nonzeros |
| Probe | upstream settings: 100 datasets × 100 sequences, one labelled position each, 100 full-batch AdamW steps with a fresh 2-way head |
| Seeds | 3 pretraining seeds per architecture |

### Probe variants

| Variant | Flag | Output | The probe fine-tunes |
|---|---|---|---|
| main | | `probe/`, `ib.json` | the pruned model; pruned weights stay zero (masked gradients zeroed before clipping, mask re-applied after each step, checked after every fit) |
| mask released | `--release-mask` | `probe_unmasked/`, `ib_unmasked.json` | the pruned model; every weight trains, pruned ones start at zero |
| dense, frozen | `--dense-frozen` | `probe_dense_frozen/`, `ib_dense_frozen.json` | the unpruned counterpart (dense model given the same retraining, or the dense model for one-shot) through this condition's mask: kept entries train, pruned entries stay at their dense values |

Each fit also records its accuracy on its own 100 labelled points, so a failed fit can be told
apart from a different extrapolation. For dense and small models the mask keeps every weight, so
the main and released probes are identical (tested).

### Othello arm

Transformer only (upstream GPT 768 × 12): dense, small dense, and random, magnitude and Wanda
pruning at 50, 75 and 90%, one-shot and retrained. The code in `src/pruneib/othello.py` follows
upstream `experiments/othello`.

- **Training data:** 20M synthetic games from upstream's own generator (othello_world
  `get_ood_game`, uniformly random legal moves; vendored in `upstream/othello_world.py`), seeded
  per 10,000 games. Duplicates removed, random split, 10,000 validation games.
- **Probe datasets:** as upstream, 100 × 100 training games, a random bit per distinct board, one
  labelled position per game.
- **Evaluation set:** as upstream, the 5th most common board after 10 moves, plus every 10-move
  opening that reaches the same board. IB is computed over the boards after moves 6–10
  (`eval_set.json` records the search). The 5th most common board is tied with others at 62
  openings, so it may not be the paper's board.
- **Pseudo-states:** upstream's legal moves with black to move, whatever the side to move.
  `ib.json` → `pseudo_to_move` has the split by the side actually to move.
- **Next-token metrics:** `top1_legal` (upstream Table 6), `kl` to uniform-over-legal,
  `illegal_mass`.

### Channel pruning as in the world-model branch

To prune the same way as the compression/distinction branch (`sarah-world-models`, `pruning.py`),
GPT runs also have its two channel methods:

| Method | Removes | Score per MLP neuron |
|---|---|---|
| `channel_magnitude` | MLP hidden neurons only (c_fc row + bias, c_proj column); attention untouched | L2 norm of outgoing weights (c_proj column) |
| `channel_wanda` | the same | that × ‖X_j‖₂, the neuron's activation norm over the 128 calibration sequences, measured on the dense model in one pass |

The sparsity in the condition id is the fraction of MLP neurons removed in every block, as in
that branch. The fraction of block weights removed is 2/3 of it (`ntp.json` →
`prunable_sparsity`), and both branches use that on the x-axis. `tests/test_pruning.py` checks
the masks against an independent recomputation of that branch's scores. Our unstructured methods
match that branch's (our `wanda` is its `wanda_output`).

## Outputs per condition

`$PRUNEIB_ROOT/runs/<condition id>/`, e.g. `runs/lattice-S5/gpt/seed0/retrained/wanda/s75/`:

- `settings.json`: effective settings
- `model.pt` (dense, small, retrained), `masks.pt` (pruned; one-shot and retrained share the mask)
- `ntp.json`: next-token metrics (`kl` to the true next-move distribution, `legal_set_acc`
  at p > 0.1, `illegal_mass`, `val_loss`; Othello `top1_legal`), sparsity report, parameter counts
- `probe/chunk_*.npz`: per-dataset predictions (int8), P(label 1) (float16), fit accuracy and loss, seconds
- `ib.json`: IB metrics, written when all 100 probe datasets are done (and the variants above)

### Metric names

`ib.json` keeps upstream's keys: **R-IB = `same_state_ib`, D-IB = `diff_state_loss`** (the
paper's Figure 5 plots exactly these). D-IB is also split by whether the two positions share
a legal-move set: `diff_state_same_pseudo_state_loss` and `diff_state_diff_pseudo_state_loss`.
Values are means over the 100 datasets; `*_stderr` is the standard error across datasets.

Two versions are stored. `all_points` uses all 100 × 99 evaluation positions, and
`upstream_subsample` uses the same 2,000 positions upstream's script samples, for direct
comparison with the paper. The pair counting is exact (it reproduces upstream's pairwise code;
see `tests/test_metrics.py`), so using all points costs nothing.

In `results.csv` the columns are prefixed: `ntp_` (next-token), `ib_` (main probe), `ibu_` (mask
released), `ibd_` (dense, frozen), `ibup_` (main probe, upstream subsample). The poster figures
summarise the two metrics as R-IB / (1 − D-IB), the paper's ratio (Section 4), computed per seed.

## Differences from upstream

- The mask is held fixed during probe and recovery training (upstream has no pruning).
- The probe head is initialised from seed `1337 + dataset index`, the same in every condition,
  so conditions are compared on identical probe fits.
- Pseudo-states (legal-move sets) work for any S; upstream hard-codes the right end as state 4.
- Probe datasets are stored as one `.npz` per lattice size; the contents are as upstream's.
- No `torch.compile`, no wandb, single GPU.

## Code

```
src/pruneib/
  lattice.py      data and probe datasets (ported), legal moves, pseudo-states
  othello.py      Othello games, evaluation set, probe datasets, metrics
  models.py       configs with upstream defaults, checkpoints, prunable weights
  pruning.py      the pruning methods, mask utilities
  training.py     next-token training with masks; training budgets
  probe.py        the IB probe and its variants
  metrics.py      IB metrics (exact pair counts), next-token metrics
  conditions.py   condition ids, the grid, the lists the study ran
  run.py          one condition end to end
  analysis.py     results.csv, summary.csv, figures
  cli.py          pruneib gen-data | othello-* | grid | lists | run | finalize | status | summarize | figures
  upstream/       model.py, nanogpt.py, mamba.py from inductive-bias-probes@75152cc; othello_world generator
scripts/          poster figures
slurm/            submit.sh + run.sbatch, feeder.sh, after_feeder.sh, othello_data.sh, smoke.sbatch
tests/
```
