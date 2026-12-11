# Pruning × World-Model Metrics (Manhattan navigation, random-walks model)

Branch 1 of the project: does pruning preserve, damage, or improve the world model implicit in a
transformer, as measured by the compression / distinction metrics of Vafa et al. (2024,
arXiv:2406.03689)? All experiments use the paper's **random-walks** checkpoint.

## Model

- `ckpts/random-walks/model.ckpt`: GPT-2, 48 layers, d_model = 1600, 25 heads (~1.5B params), trained on
  random walks over the Manhattan street graph. Vocab = 4,587 tokens (intersection ids, 8 directions,
  `end`, `<pad>`).
- The Lightning checkpoint (17.8 GB) includes optimizer state. A one-time job (`scripts/strip_ckpt.py`)
  writes the weights alone to `ckpts/random-walks/weights.pt` (~6 GB). `utils.load_model` uses it if
  present. The original checkpoint is left untouched.
- No fine-tuning after pruning: every result is a one-shot pruned model.

## Pruning scope: standard practice

We follow standard LLM pruning practice (Wanda, SparseGPT, LLM-Pruner) rather than the MLP-only scope
of the lab notebook:

- **Unstructured methods** prune *every linear layer inside the transformer blocks*: attention
  `c_attn` (Q, K, V) and `c_proj`, plus MLP `c_fc` and `c_proj`. Embeddings, LM head (tied to the
  embedding), LayerNorms and biases are not pruned. Every matrix gets the same sparsity. The fused
  `c_attn` matrix is treated as three separate matrices (Q, K, V), matching how these methods treat
  Llama-style `q_proj/k_proj/v_proj`.
- **Structured (channel) pruning** removes MLP hidden neurons (columns of `c_fc` and its bias, and
  the matching rows of `c_proj`). Attention heads are not removed.
- Block linear weights are ~99.5% of all parameters. MLP is 2/3 of block weights and attention 1/3.
  So channel pruning at s% of MLP neurons removes ≈ (2/3)·s% of block weights. **Plots use "fraction
  of block linear weights removed" on the x-axis** so that structured and unstructured runs are
  compared at equal parameter cost. Nominal sparsity is also recorded.

## Pruning methods

Adapted from `lab2_pruning (1).ipynb` (written for Gemma-3-270M) to GPT-2's `Conv1D` layers, which
store weights as `[in, out]`. Implementation: `pruning.py`.

| ID | Method | Score | Weights compared against each other |
|---|---|---|---|
| `random` | Random pruning (Liu et al. 2022) | uniform random | per matrix |
| `magnitude` | Fine-grained magnitude (Han et al. 2015) | \|W\| | per matrix |
| `wanda_matrix` | Wanda, notebook variant | \|W\| · ‖X_j‖₂ | per matrix (as in the notebook) |
| `wanda_output` | Wanda, paper variant (Sun et al. 2024) | \|W\| · ‖X_j‖₂ | per output neuron (as in the paper) |
| `channel_magnitude` | Channel pruning, magnitude score | ‖`c_proj` row j‖₂ | MLP neurons in a layer |
| `channel_wanda` | Channel pruning, Wanda score | ‖X_j‖₂ · ‖`c_proj` row j‖₂ | MLP neurons in a layer |

Details:
- ‖X_j‖₂ is the L2 norm of input feature j to that layer over all non-pad tokens of the calibration
  set. **Calibration set:** 128 sequences sampled uniformly from `train_sequences.txt` (seed 0),
  disjoint from the held-out evaluation sequences.
- **Per matrix vs. per output:** each cut prunes exactly `round(s · N)` weights with the lowest scores.
  *Per matrix*: N = all weights in the matrix (one global cut). *Per output*: N = the inputs of each
  output neuron, so every output neuron keeps the same number of inputs. Comparing `wanda_matrix`
  against `wanda_output` tests the comparison-group choice the Wanda paper identified as important.
- **Two channel scores:** the magnitude score measures how strongly a neuron writes to the residual
  stream. The Wanda score multiplies that by how active the neuron is on real routes. Neurons with
  large weights that rarely fire are kept by the first and pruned by the second.
- **Random pruning** uses 3 mask seeds (0, 1, 2). All other methods are deterministic.

**Sparsity levels:** 0 (dense), 25, 50, 75, 90%. For channel methods this is the fraction of MLP
neurons removed.

**Run grid:** 6 methods × 4 sparsities = 24 runs, plus 2 extra random seeds × 4 sparsities = 8 more,
plus the dense model and the untrained model as reference rows. That is 34 runs.

## Metrics

Settings follow the paper wherever it states them. All metric code is copied from the repo's
scripts into `metrics.py` so the model loads and prunes once per run. The logic is unchanged.
Evaluation randomness uses a fixed seed (0) for every run, so every condition is tested on the
**same sampled prefixes / state pairs** (a paired comparison). The original scripts did not seed.

| Metric | Source script | Settings |
|---|---|---|
| Next-token test | `next_token_test.py` | 1,000 held-out sequences, top-1 validity |
| Valid traversals | `evaluate_traversal_capabilities.py` | 1,000 held-out (origin, destination) prompts, greedy decoding |
| Compression precision | `compression_test.py` | ε = 0.01, 30 model suffix samples, 1,000 trials\* |
| Distinction precision / recall | `distinction_test.py` | ε = 0.01, 30 model suffix samples, true-boundary suffix length 5, 1,000 trials\* |
| Detour robustness | `detour_analysis.py` | p ∈ {0.01, 0.1, 0.5, 0.75} × {`random_valid`, `least_likely` (= "adversarial")}, 100 trials each\* |

\* Trial counts are provisional until the pilot measures runtime. The paper averages distinction over
1,000 state pairs and does not state counts for compression or detours. The scripts' defaults (100
trials, and only 5 suffix samples for distinction) are smaller than the paper's.

Trials that raise an exception (e.g. prefix sampling hits a sink) are skipped, as in the original
scripts. We also record how many were skipped.

**Paper reference values (dense random-walks model)**, which the pilot should reproduce:
next-token 1.00, compression precision 0.50 (0.02), distinction precision 0.99 (0.00), distinction
recall 1.00 (0.00). Valid traversal under detours: random detours 0.99 / 0.99 / 1.00 / 0.97 / 0.74 and
adversarial 0.99 / 1.00 / 1.00 / 0.93 / 0.51 at p = 0 / 0.01 / 0.1 / 0.5 / 0.75.

## Execution

- Engaging, following `engaging_workflow.md`: `module load miniforge`, then `source .venv/bin/activate`.
  `.venv` is Python 3.11 built from the miniforge env `wm311`, because the pinned torch 2.3 / numpy 1.26
  do not support the module's default Python 3.14.
- Jobs: `sbatch` on `mit_normal_gpu`, 1 GPU per job (6 h limit), one Slurm array task per run.
  Entry point: `python run_experiment.py --method M --sparsity S --seed K`.
- Outputs: `results/<method>_s<sparsity>_seed<K>/`, containing `prune_report.json` (achieved sparsity
  per layer group) and one JSON per metric. Each metric is written as soon as it finishes, and finished
  metrics are skipped on resubmission.

### Order of work
1. Strip the checkpoint to weights only (CPU job).
2. Pilot: the dense model on all metrics. Check against the paper values and time each metric.
3. Fix trial counts from the pilot timings, then submit the full grid as a job array.
4. Aggregate into `results/summary.csv`, then plot each metric against fraction of block weights
   removed, one line per method (random: mean ± range over seeds).

## Notes / deviations from the paper's code

- The original metrics run as separate processes. Some mutate shared tokenizer maps
  (`compression_test.py`/`distinction_test.py` add `end` transitions, and
  `utils.get_all_suffixes_from_state` appends to `valid_turns` in place). `metrics.py` gives each metric
  a fresh deep copy of these maps, so metrics run in one process behave exactly as they would
  separately.
- Within-metric behavior, including the in-place mutation above, is unchanged so that results stay
  comparable to the paper.

## Pilot (job 31196809, 1× L40S, 2026-12-01)

Dense model, reduced trial counts (50 compression / 50 distinction / 20 per detour setting):

| Metric | Pilot | Paper | Time (pilot) |
|---|---|---|---|
| Next-token valid | 0.99998 (50,359 / 50,360) | 1.00 | 14 s |
| Valid traversals | 0.990 (0.003) | 0.96–0.99 | 26 s |
| Compression precision | 0.47 (0.08), n = 38, 12 failed | 0.50 (0.02) | 77 s |
| Distinction precision / recall | 0.998 (0.002) / 0.969 (0.015), n = 41, 9 failed | 0.99 / 1.00 | 104 s |
| Detour, random, p = .01 / .1 / .5 / .75 | 1.00 / 1.00 / 1.00 / 0.50 (0.11) | 0.99 / 1.00 / 0.97 / 0.74 | 68 s total |
| Detour, adversarial, p = .01 / .1 / .5 / .75 | 1.00 / 1.00 / 0.95 / 0.60 (0.11) | 1.00 / 1.00 / 0.93 / 0.51 | 68 s total |

The pilot reproduces the paper within noise (the 75% detours have only 20 trials).
`wanda_output` at 50% on the real model reached exactly 50.0% attention and MLP sparsity, pruning
took 2.9 s, next-token validity was unchanged (0.99998), and valid traversals were 0.988.

**Skipped trials:** 24% (compression) and 18% (distinction) of trials raised exceptions, which the
original scripts skip silently. Prefix sampling uses only the `random`/`numpy` RNG streams, which are
seeded identically for every run, so model-independent failures (e.g. sinks, identical prefixes) occur
on the same trials in every run. From the sweep onward, `failure_reasons` is recorded per metric so
any model-dependent failures can be identified.
*Confirmed in the sweep's dense run:* all 225 / 1,000 compression failures were model-independent
(197 `IndexError` from reverse prefix sampling reaching a node with no predecessors, 27 identical
prefixes, 1 shortest path too long for any prefix). All of them happen before the model is queried,
so every condition is evaluated on the same 775 trials.

**Sweep:** 1,000 / 1,000 / 100 trials. Per-user GPU caps are 2 on `mit_normal_gpu` and 4 on
`mit_preemptable`, so the grid is split: tasks 1–12 run as job 31198514 on `mit_normal_gpu` (2 at a time),
and tasks 13–34 run as job 31198979 on `mit_preemptable` (4 at a time, `--requeue`). A preempted
task restarts and skips metrics already saved.

**Projected full-run cost:** ~73 GPU-minutes per run on an L40S at 1,000 compression / 1,000
distinction / 100 detour trials. The 34 runs total ~41 GPU-hours.

## Results

All 34 runs finished (2026-12-01). No failures or preemptions. Data: `results/summary.csv`. Figures:
`results/figures/` (`core_metrics`, `by_method`, `detours`; PNG and PDF).

**Paired design.** Every run is scored on the same 775 compression trials and 788 distinction trials.
The skipped trials all fail before the model is queried (see the Pilot section).

| Run | Block wts removed | Next-token | Valid trav. | Compression | Dist. precision | Dist. recall |
|---|---|---|---|---|---|---|
| dense | 0 | 1.000 | 0.990 | 0.458 | 0.994 | 0.991 |
| magnitude 25 / 50 / 75 / 90 | .25/.50/.75/.90 | 1.00 / 1.00 / 0.96 / 0.57 | 0.99 / 0.99 / 0.21 / 0.00 | 0.48 / 0.45 / 0.00 / 0.01 | 0.99 / 0.99 / 0.38 / 0.02 | 0.99 / 0.99 / 0.53 / 0.10 |
| wanda_matrix 25 / 50 / 75 / 90 | .25/.50/.75/.90 | 1.00 / 1.00 / 0.95 / 0.57 | 0.99 / 0.99 / 0.57 / 0.00 | 0.49 / 0.41 / 0.02 / *0.52* | 0.99 / 0.99 / 0.46 / *0.46* | 0.99 / 0.99 / 0.58 / 0.03 |
| wanda_output 25 / 50 / 75 / 90 | .25/.50/.75/.90 | 1.00 / 1.00 / 0.95 / 0.59 | 0.99 / 0.99 / 0.52 / 0.00 | 0.46 / 0.40 / 0.01 / 0.04 | 0.99 / 0.99 / 0.57 / 0.03 | 0.99 / 0.99 / 0.68 / 0.06 |
| channel_magnitude 25 / 50 / 75 / 90 | .17/.33/.50/.60 | 1.00 / 1.00 / 0.89 / 0.63 | 0.99 / 0.91 / 0.15 / 0.00 | 0.40 / 0.09 / 0.01 / 0.18 | 0.99 / 0.89 / 0.09 / 0.11 | 0.99 / 0.89 / 0.27 / 0.10 |
| channel_wanda 25 / 50 / 75 / 90 | .17/.33/.50/.60 | 1.00 / 1.00 / 0.87 / 0.72 | 0.98 / 0.81 / 0.24 / 0.08 | 0.36 / 0.08 / 0.09 / 0.13 | 0.99 / 0.75 / 0.17 / 0.09 | 0.98 / 0.79 / 0.31 / 0.19 |
| random 25 / 50 / 75 / 90 (mean of 3 seeds) | .25/.50/.75/.90 | 0.99 / 0.66 / 0.21 / 0.03 | 0.88 / 0.00 / 0.00 / 0.01 | 0.06 / 0.00 / *0.89* / *0.95* | 0.83 / 0.02 / *0.86* / *0.95* | 0.85 / 0.12 / 0.01 / 0.00 |

*Italics:* collapsed models (valid traversals ≈ 0) whose compression or distinction-precision score is
high but vacuous. Distinction recall is ≈ 0 for these, so they fail the distinction test overall.

### Findings (draft)

1. **Next-token accuracy hides world-model damage.** Every method keeps next-token validity ≥ 0.95 well
   past the point where compression has collapsed. For example: random 25% has next-token 0.99 but
   compression 0.06 (dense 0.46); channel_magnitude at 33% removed has next-token 1.00 but compression
   0.09; magnitude/Wanda at 75% have next-token 0.95–0.96 but compression ≤ 0.02. Compression is the
   first metric to break for every method, before valid traversals and distinction.
2. **No method improves the world model.** Up to 50% sparsity, magnitude and both Wanda variants stay
   within noise of the dense model on every metric (compression 0.40–0.49 vs 0.46, SE ≈ 0.02). There is
   no clear improvement anywhere.
3. **The ranking matches the accuracy literature.** Magnitude ≈ Wanda > channel > random at equal
   parameters removed. Random pruning damages the world model at only 25%.
4. **Wanda (per matrix) vs. Wanda (per output):** indistinguishable up to 50%. At 75% they trade off:
   per-matrix has more valid traversals (0.57 vs 0.52), while per-output has higher distinction (precision
   0.57 vs 0.46, recall 0.68 vs 0.58). Wanda beats magnitude only at 75% (valid traversals 0.52–0.57 vs
   0.21).
5. **Channel (magnitude) vs. channel (Wanda):** similar overall. Wanda scoring degrades more gracefully
   at high sparsity, magnitude scoring slightly better at 33%.
6. **Collapsed models score high on compression by default.** When a model can no longer distinguish
   states, it accepts the same continuations after every prefix. That gives a high compression score, and
   an empty model boundary counts as distinction precision 1 in the paper's code. Compression must always
   be read alongside distinction recall.
7. **Detours:** the same pattern. At p = 0.75 random detours, mildly pruned models score 0.69–0.76 vs the
   dense model's 0.64 (SE ≈ 0.05). But the paper's dense model scored 0.74, so this is most likely
   noise in our dense run, not a regularization effect. It would need more trials to claim.

8. **Channel pruning's gap is about granularity, not location.** Pruning only the MLP by magnitude
   (`--scope mlp`), so the same weights are touched as by channel pruning but removed one at a time,
   is far better than removing whole neurons:

   | MLP weights removed | magnitude, MLP only (compression / traversal) | channel_magnitude (compression / traversal) |
   |---|---|---|
   | 50% | 0.450 / 0.983 | 0.089 / 0.914 |
   | 75% | 0.059 / 0.824 | 0.005 / 0.149 |

   MLP-only magnitude at 75% also beats all-layer magnitude at 75% on traversals (0.82 vs 0.21), so
   most of the high-sparsity damage comes from pruning attention.
   *Attention-only ablation: skipped* (job 32240349 cancelled before any task ran; `--scope attn` remains available, `scripts/conditions_attn.txt`, `--scope attn`): magnitude
   pruning of only Q, K, V and the attention output projection at 25/50/75/90% of attention weights
   (= 1/3 of that share of block weights). The complement of the MLP-only runs; it tests that claim directly.

## Retraining after pruning

**Question:** does a short retraining phase recover the world model, or only next-token accuracy? Finding
1 suggests next-token accuracy recovers easily. The open question is whether compression and distinction
come back along with it.

### Design (reduced to fit the time we have, 2026-12-07)

| Decision | Choice | Why |
|---|---|---|
| Conditions | **wanda_output 90%**, **channel_magnitude 90%** (nominal, as in the one-shot plots), and a **dense control** | Wanda is the poster's method and the best one-shot method. Channel pruning is the structured, actually-faster method and tests the granularity finding (8). The dense control separates recovery from "any extra training changes the metrics". Cut for time: magnitude (≈ Wanda), random (known floor), 75%. |
| Seeds | 1 retraining seed (data order seed 0) | Time. Small differences between retrained models are suggestive only. |
| What is trained | full fine-tuning of all weights; pruned weights held at exactly zero | Gradient hooks zero the gradients of pruned weights, and the mask is re-applied after every AdamW step as a safeguard (the hook alone keeps them at zero; the test checks both). Channel-pruned models are physically smaller, so they need no mask. Sparsity is re-checked before every evaluation. |
| Data | the model's own training set, streamed from a seed-dependent offset | Recovery, not new knowledge. The 1000 test routes and 2000 validation routes are held out. |
| Batching | 48 routes per step (= the original 6 × 8 GPUs), split into micro-batches of 12, or 6 on GPUs under 60 GB. **Length-bucketed**: chunks of 64 batches are sorted by length and the batch order is shuffled. | Routes average 52 tokens but go up to ~102, so random batches were about half padding (measured ~54 routes/s on an L40S without bucketing). The micro-batch split does not change the gradient. |
| Budget | **1M routes ≈ 1.1% of an epoch**, evaluated at 0.5M and 1M | What fits the time left. In the smoke test, the Wanda 75% validation loss fell from 6.66 to 0.57 within 960 routes, so most of the next-token recovery is fast; the question is the world-model metrics. |
| Optimizer | AdamW, weight decay 0.01, grad clip 1.0, bf16 autocast with fp32 master weights | As in the original training except for the schedule. |
| Schedule | linear warmup over 2%, cosine decay to 10% of peak; peak chosen by the pilot from {1e-5, 3e-5, 1e-4} | The original lr was 1e-4 (constant). Fine-tuning usually starts lower. |
| Evaluation | in the job. At 0.5M: next-token, traversal, compression, distinction (300 trials). At 1M: the full suite with 1000 trials and detours, same code as `run_experiment.py` | Directly comparable with the one-shot numbers. During evaluations the optimizer state is moved to the CPU. |
| Storage | `results/retrain/<run>/at<N>/*.json`. Resume checkpoints (~18 GB) in `~/orcd/scratch/tinyml-retrain`, deleted at the end; final bf16 weights (~3 GB) kept there for maps | |

### Code

- `retrain.py`: pruning, masks, training, resume, and evaluation (design notes in its docstring).
  - Run names look like `wanda_output_s90_seed0__ft1000k_lr3e-05_rs0`.
  - Preemption-safe: a checkpoint holds weights, optimizer, step, data-stream state and RNG. It is
    written every 45 min and before each evaluation, and finished evaluations are skipped.
- `scripts/test_retrain.py` (CPU, tiny model) checks that:
  - pruned weights stay exactly zero through AdamW for every method;
  - both data streams are deterministic per seed and resume at the same batch;
  - the learning-rate schedule is correct.
  - **Passes.**
- `scripts/retrain.sbatch`; condition files `scripts/retrain_{smoke,pilot,conditions}.txt`.
- `scripts/pick_lr.py`: prints the pilot learning rate with the lowest validation loss.

### Runs

1. Smoke test (job 32164992): passed end to end (train, checkpoint, evaluate, resume, final evaluation,
   cleanup). Two earlier attempts ran out of GPU memory: one at batch 48 without micro-batches, one
   during evaluation with the optimizer state still on the GPU. Both are fixed.
2. Learning-rate pilot (job 32166000, `mit_preemptable`): Wanda 90%, 200k routes each at 1e-5, 3e-5 and 1e-4.
3. Main runs (job 32166001, `mit_preemptable`, `--requeue`): start when the pilot ends
   (`afterany`) and use the pilot's best learning rate (`PICK_LR=1`).
4. 75% follow-up (job 32239194, tasks 4–5 of `retrain_conditions.txt`): wanda_output 75% and
   channel_magnitude 75%, same settings, lr 1e-4 (the pilot's pick; no new pilot).
5. Then: aggregate, and plot one-shot vs. retrained (0 / 0.5M / 1M routes).

### Results (lr 1e-4, one retraining seed)

Figure: `results/figures/retraining.{png,pdf}` (`scripts/plot_retrain.py`): next-token, compression, distinction precision and recall,
valid sampled routes and adversarial detours (p = 0.75) at 0 / 0.5M / 1M routes for all five runs.

Compression and distinction use 300 trials at 0.5M and 1000 at 1M; detours (p = 0.75, random /
adversarial) are at 1M only. One-shot values come from `results/summary.csv`.

| Model | One-shot compression | Compression 0.5M | Compression 1M | Distinction P / R (1M) | Detours p=0.75 rand / adv (1M) | Validation loss |
|---|---|---|---|---|---|---|
| Dense | 0.458 | 0.327 | 0.439 | 0.994 / 0.992 | 0.77 / 0.64 | 0.420 |
| Wanda (per output) 75% | 0.008 | 0.354 | 0.476 | 0.993 / 0.993 | 0.77 / 0.64 | 0.420 |
| Channel 75% | 0.005 | 0.243 | 0.391 | 0.993 / 0.993 | 0.70 / 0.58 | 0.420 |
| Wanda (per output) 90% | 0.043 | 0.142 | 0.218 | 0.985 / 0.981 | 0.52 / 0.42 | 0.421 |
| Channel 90% | 0.182* | 0.106 | 0.274 | 0.989 / 0.983 | 0.62 / 0.48 | 0.420 |

- \* One-shot channel 90% has 0 valid traversals (next-token 0.63), so its 0.18 compression does not reflect a working world model.
- Next-token validity ≥ 0.9995 and valid traversals ≥ 0.979 for every run at both checkpoints.
- All runs reach the same validation loss (≈ 0.42) but differ in world-model metrics. Lower loss alone
  does not restore the world model: at 90% sparsity, compression stays at half of dense or less.
- Compression for all models (dense too) dips at 0.5M and partly recovers by 1M. Read the 0.5M values as
  mid-schedule (high learning rate), not as converged.
- At 75%, Wanda recovers fully (0.476 vs. dense 0.439, a gap of about 1.5 combined std errors, so "equal to dense"; detours identical) and channel recovers to 0.39 (89% of dense retrained), even though their one-shot
  compression was 0.008 and 0.005. Retraining recovers far more at 75% than at 90%.
- The 75% runs started before `illegal_moves` / `sampled_routes` were added to the evaluation. They were
  measured afterwards with `scripts/targeted_step0.py` (job 32292545):

  | Model | Illegal positions (true prefix, ε 0.01) | Routes with illegal | Sampled valid | Distinct false roads | Early-end intersections |
  |---|---|---|---|---|---|
  | Dense (one-shot, step 2 run) | 0.034% | 1.2% | 62.2% | 195 | 163 |
  | Wanda 75%, retrained | 0.016% | 0.5% | 63.0% | 203 | 151 |
  | Channel 75%, retrained | 0.050% | 1.5% | 61.7% | 235 | 138 |

  For comparison, the 90% retrained models accept illegal moves at 0.10% (Wanda) and 0.19% (channel) of
  positions. Their sampled valid rates are 52.5% and 55.5%. Their false-road counts used the older
  combined metric, so they are not comparable here.
  Wanda 75% retrained is at dense level on every false-road measure, with fewer teacher-forced illegal
  moves; channel 75% is slightly worse. This matches the compression results.

## Targeted pruning (2026-12-08)

**Question:** can pruning *remove* the parts of the model responsible for its world-model errors
(false roads, history-dependent predictions), rather than only trading accuracy for size?

### Design (decided before any results)

| Decision | Choice |
|---|---|
| Options | **1. Neurons vs. false roads:** remove MLP neurons that raise the probability of illegal moves. **2. Heads vs. compression:** remove attention heads that make predictions depend on the route taken to an intersection. |
| Score | S = R / mean\|R\| − λ · B / mean\|B\|, prune the lowest. R = importance for ordinary next-token prediction (Taylor; Molchanov et al. 2017 for neurons, head gates as in Michel et al. 2019). B = first-order estimate of how much removing the unit reduces the bad behavior. **λ = 0 is the matched baseline** (`taylor_*`); **λ = 1 is targeted** (`targeted_*`). λ = 1 was fixed in advance. |
| Option 1 B | gradient of the illegal-move probability mass, on the model's own sampled routes (see step 0), up to each route's first illegal move |
| Option 2 B | C − D. C = mismatch between move-token log-probs (floored at 1e-4) after two different routes to the **same** state, along a shared 5-move continuation. D = the same mismatch for **different** states, subtracted so the score does not reward collapse (a collapsed model has perfect compression). |
| Amount | sparsity = fraction of units (neurons of 307,200, heads of 1,200), ranked across the whole model |
| Calibration | 512 training routes (seed 1), 2,048 sampled routes (seed 777), 512 + 512 state pairs (seeds 12345/12346). All disjoint from evaluation samples (seed 0) and the 1,000 test routes. |
| Step 2 (screen) | one-shot, {neuron, head} × {taylor, targeted} × {2, 5, 10}%, plus dense. 300 compression/distinction trials, no detours. |
| Step 3 (retrain) | **5% fixed in advance** for all four methods, whatever the screen shows (avoids picking the luckiest screen point). Same recipe as the other retraining runs: 1M routes, lr 1e-4, evaluations at 0.5M and 1M. |
| New metrics | `illegal_moves` (illegal moves accepted at p > 0.01 given the true prefix, held-out routes) and `sampled_routes` (1,000 routes sampled as for the maps: fraction valid / illegal / unfinished, distinct false roads). Unlike the map reconstruction, neither is capped. |

Code: `targeted.py` (metrics and scores), `pruning.py` (`taylor_neuron`, `targeted_neuron`,
`taylor_head`, `targeted_head`), `scripts/targeted_step0.py`, `scripts/targeted_scores.py`,
`scripts/conditions_targeted_screen.txt`. `scripts/test_targeted.py` (CPU, tiny model) **passes**. It checks:
- legality and route classification;
- score shapes;
- zeroing a head gives exactly the same output as gating it off with `head_mask`, and it stays off through a masked training step;
- neuron counts.

### Step 0: how often does the model accept illegal moves? (job 32241925)

Given the **true** prefix (1,000 held-out routes, ≈50k positions):

| Model | Positions with an illegal move at p > 0.01 | Routes with one | Distinct false roads |
|---|---|---|---|
| Dense | 0.03% | 1.2% | 19 |
| Dense, retrained 1M | 0.04% | 0.8% | 18 |
| Wanda 90%, retrained 1M | 0.10% | 1.5% | 51 |
| Channel 90%, retrained 1M | 0.18% | 2.3% | 87 |

Non-move tokens (intersection ids) are never accepted. **Given the true route, illegal moves are rare.**
In the map runs, however, only 62% of the dense model's freely *sampled* routes were valid
(`wm-maps-31348657`). So the false roads in the maps arise in the model's own trajectories, where small
errors compound, not under teacher forcing. **Change from the plan:** option 1's B is computed on the
model's own sampled routes (generated exactly as for the maps), not on training routes, where the
signal would be ~10 positions in 27k.

**Step 0b: the model's own sampled routes** (job 32243160; 1,000 routes sampled as for the maps,
eval seed 0):

| Model | Valid | Illegal | First illegal word: wrong direction / `end` too early / other | Distinct (intersection, illegal word) pairs, including early ends* |
|---|---|---|---|---|
| Dense | 62.2% | 37.8% | 200 / 178 / 0 | 358 |
| Dense, retrained 1M | 61.0% | 39.0% | 223 / 167 / 0 | 382 |
| Wanda 90%, retrained 1M | 52.5% | 47.5% | 332 / 137 / 6 | 465 |
| Channel 90%, retrained 1M | 55.5% | 44.5% | 312 / 133 / 0 | 438 |

\* Measured before the metric was split. From step 2 on, `sampled_routes` reports
`distinct_false_roads` (wrong directions only) and `distinct_early_end_intersections` separately.

- **Sampled routes go wrong far more often than the true-prefix check suggests.** Free sampling at
  temperature 1 gives illegal routes 38% of the time for the dense model, against 1.2% of true routes
  that contain any accepted illegal move. No route ran out of length.
- **Almost half of the dense model's failures are `end` too early:** the model ends the route before
  reaching the destination. The rest are moves along streets that do not exist.
- **Retraining does not remove false roads.** Retrained pruned models make more of them than the dense
  model (465 and 438 vs. 358), mostly wrong directions, even though their valid traversals under
  greedy decoding are ≈ 1.00.

Step 1, first attempt (job 32243310): ran out of GPU memory in the first scoring forward pass. Fix:
freeze the weights during scoring and start the autograd graph at the embedding output, so no memory
is spent on weight gradients. The rerun (job 32244352) waits for the CPU test (job 32244350).

### Step 1: scores (job 32247014, 2.5 min on one L40S)

Two earlier attempts ran out of memory. The cause was a leak: the running score totals were built
from activations that require gradients, so every batch's graph stayed attached. Fixed by detaching,
and the weights are now frozen during scoring. Memory stays flat at ≈ 7.5 GB.

Forget set: 2,048 sampled routes, of which 808 contain an illegal move.

| | Neurons | Heads |
|---|---|---|
| corr(R, B) | 0.02 | 0.02 |
| Fraction with B > 0 (removal would reduce the bad behavior) | 54% | 58% |
| Overlap of the removed sets, targeted vs. baseline, at 2 / 5 / 10% | 0 / 0 / 0.6% | 0 / 0 / 0 |
| Where the 5% removals fall | baseline: mostly the last 10 layers; targeted: mostly the first 10 | baseline: layers 24–47; targeted: layers 0–20 |
| Median z(R) of removed units (all units: 0.38 neurons, 0.37 heads) | baseline 0.008; **targeted 1.23** | baseline 0.015; **targeted 1.92** |

**Problem found before any screen ran:** with λ = 1 and mean-|·| normalization, the heavy-tailed B
term dominates. The targeted rankings remove units that are *more* important than average for
ordinary prediction, so a screen would mostly measure "removing important units hurts". The score
combination needs to change before step 2. No outcome has been seen yet, so this does not bias the
comparison.

**Score fix (chosen 2026-12-08, before any screen): "cheap pool".** For a budget of k units:
- **Baseline** (`taylor_*`) removes the k lowest-R units.
- **Targeted** (`targeted_*`) takes the 2k lowest-R units and removes the k of them with the largest B.

Targeted pruning therefore only removes units the baseline also considers cheap; the two differ only
in which cheap units go. Implemented as `pruning.targeted_removal`. Summary from the same saved
scores (`scripts/targeted_scores.py --summary-only`):

| | k at 2 / 5 / 10% | Overlap with baseline | Median z(R) removed, baseline / targeted (5%) | Mean z(B) removed, baseline / targeted (5%) |
|---|---|---|---|---|
| Neurons | 6,144 / 15,360 / 30,720 | 46–47% | 0.008 / 0.011 | 0.000 / 0.006 |
| Heads | 24 / 60 / 120 | 46–51% | 0.015 / 0.017 | 0.000 / 0.002 |

**Caveat:** in the cheap pool B is tiny. The targeted removals carry ~0.006 of an average unit's
benefit, so the two selections may behave almost identically. The overlap is close to the 50%
expected if targeted chose at random within the pool, so B is nearly independent of R there.

Step 2 screen: job 32266354, 13 tasks on `mit_preemptable`; it starts only after the CPU test (job 32266347) passes.
- CPU test job 32266347: **all tests passed**, including the new cheap-pool check.
- `sampled_routes` (option 1's main outcome: false roads on the model's own routes) was added to all 13
  screen conditions before any task started.

### Step 3: retraining at the preset 5% (job 32275483)

- `scripts/retrain_targeted.txt`: taylor_neuron, targeted_neuron, taylor_head and targeted_head at 5%.
- Same recipe as the main retraining runs: 1M routes, lr 1e-4, train seed 0, evaluations at 0.5M and 1M
  (including `illegal_moves` and `sampled_routes`).
- Control: the dense retrained run (`dense__ft1000k_lr0.0001_rs0`).
- Submitted without waiting for the screen, because the 5% fraction was fixed in advance.

### Step 2 results: one-shot screen (job 32266354, all 13 tasks completed, ~20 min each)

Compression and distinction use 300 trials (compression std error ≈ 0.033). Illegal moves are under true
prefixes on 1000 held-out routes (ε = 0.01). Sampled routes are 1000 free samples, as for the maps.

| Run | Next-token | Traversal | Compression | Distinction P / R | Illegal positions | Routes with illegal | Sampled valid | Sampled false roads (distinct) | Early-end intersections |
|---|---|---|---|---|---|---|---|---|---|
| dense | 1.0000 | 0.990 | 0.434 | 0.993 / 0.992 | 0.034% | 1.2% | 62.2% | 195 | 163 |
| taylor_neuron 2% | 1.0000 | 0.990 | 0.434 | 0.993 / 0.992 | 0.034% | 1.2% | 62.2% | 196 | 162 |
| taylor_neuron 5% | 1.0000 | 0.990 | 0.438 | 0.993 / 0.992 | 0.034% | 1.2% | 62.2% | 193 | 163 |
| taylor_neuron 10% | 1.0000 | 0.990 | 0.442 | 0.993 / 0.992 | 0.034% | 1.2% | 62.3% | 193 | 162 |
| targeted_neuron 2% | 1.0000 | 0.990 | 0.438 | 0.993 / 0.992 | 0.034% | 1.2% | 62.2% | 194 | 164 |
| targeted_neuron 5% | 1.0000 | 0.990 | 0.442 | 0.993 / 0.992 | 0.034% | 1.2% | 62.3% | 191 | 163 |
| targeted_neuron 10% | 1.0000 | 0.990 | 0.429 | 0.992 / 0.992 | 0.034% | 1.2% | 62.3% | 192 | 162 |
| taylor_head 2% | 1.0000 | 0.990 | 0.434 | 0.993 / 0.992 | 0.034% | 1.2% | 62.2% | 195 | 163 |
| taylor_head 5% | 1.0000 | 0.990 | 0.438 | 0.993 / 0.992 | 0.034% | 1.2% | 62.2% | 194 | 164 |
| taylor_head 10% | 1.0000 | 0.990 | 0.438 | 0.993 / 0.992 | 0.034% | 1.2% | 62.3% | 192 | 165 |
| targeted_head 2% | 1.0000 | 0.990 | 0.434 | 0.993 / 0.992 | 0.034% | 1.2% | 62.2% | 194 | 164 |
| targeted_head 5% | 1.0000 | 0.990 | 0.434 | 0.993 / 0.992 | 0.034% | 1.2% | 62.3% | 194 | 164 |
| targeted_head 10% | 1.0000 | 0.990 | 0.438 | 0.993 / 0.992 | 0.034% | 1.2% | 62.3% | 190 | 167 |

- **Null result: every condition matches dense within noise.**
  - Compression ranges 0.429–0.442 (dense 0.434), well inside one std error (0.033).
  - Sampled-route false roads range 190–196 (dense 195).
  - Teacher-forced illegal moves are identical to three decimals.
- Pruning really happened: at 10%, 30,720 MLP neurons or 120 heads were removed, and outputs shift slightly
  (e.g. mean illegal mass 7.52e-5 → 7.49e-5 for targeted_head 10%).
- **Interpretation.** The cheapest 10% of neurons and of heads are close to redundant: removing them changes
  almost nothing, false roads included. The cheap pool keeps pruning safe, but within it the B score cannot
  pick out units that matter for false roads; the units that do matter are not cheap. This is the caveat
  from step 1, now confirmed.
- **Consequence for step 3.** Retraining at 5% will most likely track the dense retrained control. It still
  runs as planned (fixed in advance), to check whether masked units change what retraining learns.
- Possible follow-ups (not run):
  - larger fractions (25–50%), where the pool includes units that matter;
  - a wider pool (e.g. 4k instead of 2k), letting B trade off more next-token cost for false-road reduction.

### Step 3 status (2026-12-09)

- taylor_neuron 5% and taylor_head 5% completed. targeted_neuron and targeted_head crashed when
  resuming after preemption (`torch.set_rng_state` got a GPU tensor). Fixed in `retrain.py` with `.cpu()`
  on both RNG states. Their checkpoints are intact and they have not been resubmitted.

| Run (1M routes) | Compression | Distinction P / R | Detours p=0.75 rand / adv | Illegal positions | Sampled valid | Distinct false roads | Validation loss |
|---|---|---|---|---|---|---|---|
| Dense, retrained | 0.439 | 0.994 / 0.992 | 0.77 / 0.64 | — | — | — | 0.420 |
| taylor_neuron 5% | 0.452 | 0.993 / 0.997 | 0.76 / 0.66 | 0.026% | 64.2% | 200 | 0.420 |
| taylor_head 5% | 0.485 | 0.994 / 0.994 | 0.75 / 0.61 | 0.018% | 62.1% | 208 | 0.420 |

Both baselines are at dense-retrained level (compression std error ≈ 0.018 each).

## Switch to the shared pruning library (2026-12-09)

The project standardized pruning across branches (`main`: `standardized_pruning.py`,
`pruning_spec.md`). This branch now uses that library unchanged; `pruning.py` is a thin wrapper. Method
names follow the spec: `wanda_output` → `wanda`, `channel_magnitude` → `ch-magnitude`, `channel_wanda` →
`ch-wanda`. The old names are still accepted as aliases. Earlier sections of this file use the old names.
The retraining recipe is unchanged (decision 2026-12-09).

**Check on the real model** (`scripts/verify_standardized.py`, job 32464875,
`results/standardization_check.json`): library masks vs. our earlier code at 25/50/75/90%.

| Method | Decisions that differ |
|---|---|
| `ch-magnitude`, `ch-wanda` | 0 of 307,200 channels at every sparsity |
| `magnitude` | 16–32 of 1.47 billion weights (≤ 2.2·10⁻⁸) |
| `wanda` | 2–28 of 1.47 billion weights (≤ 1.9·10⁻⁸) |
| Wanda input norms | max relative difference 1.6·10⁻⁷ (fp32 vs fp64 accumulation) |

The weight differences are exact ties at the cutoff (`topk` vs. the library's stable sort), so the
reused results are effectively the library's results.

**What changed in the results folders**
- Renamed to the new method names: `results/` runs, `results/retrain/` runs and their scratch
  checkpoints. The `method` field in the JSONs was updated; `method_legacy_name` keeps the old one.
- Moved to `results_legacy/`:
  - old random masks: the GPU generator gives different masks from the library's CPU generator;
  - `wanda_matrix`: not in the spec;
  - the first pilot.
- Channel-pruned retrained checkpoints were saved with sliced matrices.
  `pruning.load_pruned_state_dict` loads them into the zeroed layout; this is tested.
- Tests: `scripts/test_all.sbatch`, all passed (job 32464874).
  - The library's own tests pass, except those that build Qwen3 or DINOv3 models: transformers 4.41
    does not have those.
  - `scripts/test_pruning.py` now also checks that the library gives the same masks and outputs as
    the earlier code (`scripts/legacy_pruning.py`).

**Runs** (`scripts/conditions_std.txt`):
- Tasks 1–64 (jobs 32464877 on `mit_normal_gpu` and 32464878 on `mit_preemptable`):
  - `magnitude`, `wanda`, `ch-magnitude`, `ch-wanda` at 5/10/15/20%;
  - `random` and `ch-random` at all 8 sparsities × seeds 0/1/2.
  - All metrics: compression and distinction with 1000 trials, plus `illegal_moves` and
    `sampled_routes`.
- Tasks 65–81 (job 32465217): backfill `illegal_moves` and `sampled_routes` on the dense model and the
  16 reused runs. Finished metrics are skipped, so only these two run.

**Retraining:** no new runs. The 75% and 90% `wanda` / `ch-magnitude` retrained runs and the dense
control use masks identical to the library's, so they stand. The two unfinished targeted 5% retraining
runs (step 3) were dropped: the screen already showed targeted ≈ baseline.

### Results of the standardized one-shot sweep (completed 2026-12-10)

All 81 tasks of `scripts/conditions_std.txt` completed; every run of the shared grid has every metric
(`results/summary.csv`). Figures regenerated: `results/figures/{core_metrics,detours,by_method,story_metrics,story_methods}`.
Sparsity is nominal: for `ch-*` it is the fraction of MLP channels, ≈ 2/3 of that in block weights.
Random-type methods: mean over 3 seeds (range in brackets for compression). † = collapsed model (valid
traversals < 0.1), so compression / distinction precision are vacuous. Compression std error ≈ 0.016–0.018
at 1000 trials.

**Compression precision** (dense: 0.458)

| Sparsity | magnitude | wanda | random | ch-magnitude | ch-wanda | ch-random |
|---|---|---|---|---|---|---|
| 5% | 0.479 | 0.459 | 0.473 (0.463–0.483) | 0.485 | 0.462 | 0.429 (0.414–0.443) |
| 10% | 0.446 | 0.477 | 0.436 (0.426–0.452) | 0.459 | 0.441 | 0.397 (0.387–0.417) |
| 15% | 0.455 | 0.472 | 0.328 (0.323–0.337) | 0.453 | 0.431 | 0.335 (0.308–0.360) |
| 20% | 0.465 | 0.461 | 0.167 (0.165–0.170) | 0.430 | 0.397 | 0.279 (0.257–0.306) |
| 25% | 0.475 | 0.457 | 0.068 (0.058–0.075) | 0.396 | 0.363 | 0.197 (0.185–0.210) |
| 50% | 0.450 | 0.399 | 0.001 (0.000–0.003)† | 0.089 | 0.075 | 0.006 (0.004–0.006) |
| 75% | 0.001 | 0.008 | 0.850 (0.809–0.874)† | 0.005 | 0.085 | 0.000 (0.000–0.001)† |
| 90% | 0.010† | 0.043† | 0.985 (0.975–1.000)† | 0.182† | 0.129† | 0.000 (0.000–0.000)† |

**Next-token validity** (dense: 1.000)

| Sparsity | magnitude | wanda | random | ch-magnitude | ch-wanda | ch-random |
|---|---|---|---|---|---|---|
| 5% | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 10% | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 15% | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 20% | 1.000 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 |
| 25% | 1.000 | 1.000 | 0.994 | 1.000 | 1.000 | 1.000 |
| 50% | 1.000 | 1.000 | 0.679 | 0.999 | 0.995 | 0.972 |
| 75% | 0.957 | 0.954 | 0.088 | 0.891 | 0.871 | 0.743 |
| 90% | 0.565 | 0.588 | 0.037 | 0.634 | 0.718 | 0.549 |

**Valid traversals** (dense: 0.990)

| Sparsity | magnitude | wanda | random | ch-magnitude | ch-wanda | ch-random |
|---|---|---|---|---|---|---|
| 5% | 0.990 | 0.990 | 0.991 | 0.990 | 0.991 | 0.985 |
| 10% | 0.992 | 0.990 | 0.986 | 0.993 | 0.991 | 0.981 |
| 15% | 0.992 | 0.990 | 0.981 | 0.989 | 0.987 | 0.976 |
| 20% | 0.992 | 0.991 | 0.966 | 0.985 | 0.988 | 0.969 |
| 25% | 0.992 | 0.992 | 0.905 | 0.987 | 0.981 | 0.952 |
| 50% | 0.992 | 0.988 | 0.012 | 0.914 | 0.808 | 0.571 |
| 75% | 0.207 | 0.518 | 0.003 | 0.149 | 0.241 | 0.033 |
| 90% | 0.000 | 0.001 | 0.009 | 0.000 | 0.081 | 0.000 |

**Sampled routes valid** (dense: 0.622)

| Sparsity | magnitude | wanda | random | ch-magnitude | ch-wanda | ch-random |
|---|---|---|---|---|---|---|
| 5% | 0.623 | 0.623 | 0.628 | 0.625 | 0.623 | 0.618 |
| 10% | 0.621 | 0.621 | 0.616 | 0.614 | 0.625 | 0.608 |
| 15% | 0.618 | 0.619 | 0.573 | 0.616 | 0.615 | 0.580 |
| 20% | 0.621 | 0.621 | 0.412 | 0.606 | 0.599 | 0.541 |
| 25% | 0.616 | 0.617 | 0.183 | 0.597 | 0.565 | 0.485 |
| 50% | 0.592 | 0.548 | 0.000 | 0.281 | 0.109 | 0.022 |
| 75% | 0.003 | 0.021 | 0.000 | 0.000 | 0.005 | 0.000 |
| 90% | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.000 |

**Distinction recall** (dense: 0.991)

| Sparsity | magnitude | wanda | random | ch-magnitude | ch-wanda | ch-random |
|---|---|---|---|---|---|---|
| 5% | 0.991 | 0.991 | 0.991 | 0.993 | 0.991 | 0.992 |
| 10% | 0.991 | 0.991 | 0.986 | 0.990 | 0.991 | 0.989 |
| 15% | 0.993 | 0.993 | 0.978 | 0.990 | 0.990 | 0.984 |
| 20% | 0.991 | 0.993 | 0.946 | 0.987 | 0.986 | 0.979 |
| 25% | 0.991 | 0.993 | 0.862 | 0.985 | 0.980 | 0.969 |
| 50% | 0.986 | 0.986 | 0.112 | 0.886 | 0.787 | 0.681 |
| 75% | 0.529 | 0.681 | 0.011 | 0.266 | 0.314 | 0.331 |
| 90% | 0.100 | 0.060 | 0.003 | 0.095 | 0.192 | 0.254 |

**Adversarial detours, p = 0.75** (dense: 0.63)

| Sparsity | magnitude | wanda | random | ch-magnitude | ch-wanda | ch-random |
|---|---|---|---|---|---|---|
| 5% | 0.57 | 0.61 | 0.61 | 0.66 | 0.58 | 0.61 |
| 10% | 0.62 | 0.62 | 0.58 | 0.67 | 0.59 | 0.53 |
| 15% | 0.63 | 0.54 | 0.52 | 0.57 | 0.62 | 0.54 |
| 20% | 0.56 | 0.55 | 0.33 | 0.60 | 0.55 | 0.43 |
| 25% | 0.60 | 0.55 | 0.11 | 0.54 | 0.45 | 0.35 |
| 50% | 0.67 | 0.60 | 0.02 | 0.22 | 0.14 | 0.06 |
| 75% | 0.00 | 0.07 | 0.01 | 0.02 | 0.03 | 0.01 |
| 90% | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 |

**Findings**
1. **Random pruning degrades the world model while next-token accuracy is still perfect.**
   - Next-token validity stays ≥ 0.999 up to 20% and valid traversals stay ≥ 0.96.
   - Meanwhile compression falls from 0.47 (5%) to 0.33 (15%) and 0.17 (20%).
   - Valid sampled routes fall from 62% to 40% over the same range.
   - The new 5–20% points show this regime; the old grid started at 25%, already past it.
2. **Magnitude and Wanda leave every metric at dense level up to 25%.** This covers compression,
   distinction, sampled routes and detours. Magnitude also holds at 50%; Wanda starts slipping at 50%
   (compression 0.399, sampled valid 55%).
3. **Channel pruning declines gradually from about 20% of channels.**
   - At low sparsity `ch-wanda` is slightly worse than `ch-magnitude` (0.363 vs 0.396 at 25%).
   - `ch-random` declines from the first point (0.43 at 5%).
   - Score-based channel selection protects the world model compared with random selection.
4. **High compression at 75–90% random (0.85–0.99) is vacuous.** Those models complete almost no valid
   walks, and their distinction recall is ≈ 0.01.

## Follow-ups to targeted pruning (2026-12-11, decided before any results)

### 1. Harmful units without the cost restriction, then retraining

Rationale: the false-road score B and the cost score R are uncorrelated (r = 0.02), so the
cheap-unit pool contained no harmful units. Retraining restores next-token accuracy and validation
loss within about 100k routes, even from 75% sparsity. So we now remove the most harmful units
regardless of cost and let retraining repair next-token prediction.

- New selection rules (`pruning.py`):
  - `harm_neuron` / `harm_head`: the k units with the largest B (same scores as before, `results/targeted/scores.pt`).
  - `rand_neuron` / `rand_head`: k random units (CPU generator, seed). This is the size-matched control.
- **Step A, one-shot screen** (job 32643028, `scripts/conditions_harm_screen.txt`, 24 runs, output in
  `results/targeted/screen_harm/`):
  - fractions 0.5, 1, 2 and 5% of units;
  - harm at seed 0; random at seeds 0 and 1;
  - metrics as in the first screen: next-token, illegal moves, sampled routes, traversal, and
    compression and distinction with 300 trials. The comparator is `results/targeted/screen/dense`.
- **Decision rule for step B (per unit type).** At some fraction, harm must beat **both** dense and
  **both** random seeds on two counts:
  - fewer teacher-forced illegal positions (ε = 0.01);
  - fewer distinct sampled false roads.

  If so, retrain harm and random (seed 0) at the fraction with the largest harm-vs-random reduction,
  with the same 1M-route recipe. If no fraction qualifies, the score is not causal for false roads and
  we stop.

### 2. Does sparsity + retraining beat dense? Extra retraining seeds

- After retraining, Wanda 75% compression is 0.476 vs. 0.439 for dense, with one seed each (about 1.5 SE).
- Job 32643036 (`scripts/retrain_seeds.txt`) adds train seeds 1 and 2 for dense and Wanda 75%, same
  recipe. A train seed sets the data order and dropout and is shared across methods, so comparisons
  are paired.
- Comparison: paired differences (Wanda 75% − dense) in compression, sampled-route validity and
  adversarial detours at 1M routes, over 3 seeds.

### Result of step A: harm screen (job 32643028, all 24 runs completed)

Dense (`results/targeted/screen/dense`): illegal positions 0.034%, valid sampled routes 62.2%,
195 distinct sampled false roads, 163 early-end intersections, compression 0.434. Random columns are
the two seeds.

| Unit, fraction | harm: illegal pos. | rand | harm: sampled valid | rand | harm: false roads / early ends | rand | harm: compression | rand |
|---|---|---|---|---|---|---|---|---|
| neuron 0.5% | 0.052% | 0.034 / 0.040% | 45.8% | 62.0 / 63.1% | 154 / 349 | 192 / 163, 194 / 156 | 0.336 | 0.447 / 0.442 |
| neuron 1% | 0.105% | 0.034 / 0.042% | 35.9% | 61.8 / 62.6% | 228 / 365 | 193 / 165, 196 / 157 | 0.235 | 0.473 / 0.544 |
| neuron 2% | 0.300% | 0.042 / 0.050% | 23.6% | 62.1 / 62.8% | 348 / 341 | 207 / 152, 195 / 158 | 0.075 | 0.456 / 0.460 |
| neuron 5% | 1.237% | 0.054 / 0.066% | 4.9% | 61.5 / 61.9% | 605 / 165 | 216 / 152, 201 / 164 | 0.004 | 0.465 / 0.478 |
| head 0.5% | 0.052% | 0.032 / 0.036% | 47.1% | 61.7 / 62.1% | 186 / 319 | 210 / 160, 183 / 173 | 0.367 | 0.456 / 0.460 |
| head 1% | 0.087% | 0.036 / 0.038% | 42.2% | 61.7 / 62.5% | 199 / 340 | 217 / 149, 185 / 170 | 0.376 | 0.442 / 0.496 |
| head 2% | 0.125% | 0.034 / 0.042% | 40.8% | 61.1 / 62.4% | 240 / 315 | 222 / 148, 191 / 163 | 0.350 | 0.465 / 0.496 |
| head 5% | 1.650% | 0.091 / 0.099% | 31.8% | 61.1 / 62.6% | 420 / 233 | 249 / 120, 211 / 145 | 0.128 | 0.416 / 0.491 |

- **Decision rule: fails at every fraction for both unit types, so step B (retraining) is not run.**
- **The harm score finds high-leverage units, but with the wrong sign.**
  - Removing 0.5% of harm-ranked units changes behavior far more than removing 5% of random ones.
  - Next-token validity stays ≥ 0.999 up to 2%.
  - Yet the change goes the wrong way: illegal-move acceptance rises, valid sampled routes fall, and
    compression falls.
  - The score's sign convention was checked: B > 0 means removal should lower the illegal mass to
    first order. For these units the first-order prediction does not hold.
  - The only "improvement", 154 vs. ~193 false roads for neurons at 0.5%, comes with twice as many
    early ends (349 vs. ~160). Routes stop early instead of taking false roads.
- **Interpretation.** In this model, the units whose gradients point at false roads are units the
  navigation behavior depends on, not separable false-road units. Together with the cheap-pool null
  result, unit-level pruning as tested here does not remove false roads selectively.
- **Random units are a strong null.** Removing up to 5% of random neurons or heads leaves every metric
  at dense level, with only slightly more illegal acceptance at 5%.
