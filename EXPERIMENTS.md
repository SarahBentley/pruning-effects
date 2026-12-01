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

_To be filled in._
