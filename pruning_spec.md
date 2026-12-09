# Pruning spec

Shared pruning conventions for the pruning-effects project. `standardized_pruning.py` implements
everything here; `test_standardized_pruning.py` checks it.

## Shared condition

One-shot pruning: a mask is computed once from the dense model and multiplied into the weights.
There is no fine-tuning and no weight reconstruction.

Evaluated sparsities: **0%, 5%, 10%, 15%, 20%, 25%, 50%, 75% and 90%** (`sp.SPARSITIES`).
0% is the dense model. The 5–20% steps cover the low-sparsity range in more detail.
Sparsity **1.0** gives the "everything pruned" baselines. Runs with retraining are allowed as extras,
but the one-shot condition is the one every analysis is compared on.

## Conventions

| Convention | Rule |
|---|---|
| What is pruned | Every linear weight matrix inside the transformer blocks (`nn.Linear` or HF `Conv1D`). Embeddings, the LM/output head, norms and biases stay dense. The one exception is the biases of removed MLP channels; see channel pruning below. |
| Sparsity across layers | Uniform: every pruned matrix gets the same target fraction. No global allocation. |
| Q / K / V | Always three separate matrices. Fused projections (`c_attn`, `qkv`, `W_pack`) are split into equal Q, K, V thirds before pruning. |
| Layout | All scoring is done on the weight in [out, in] layout (Conv1D weights are transposed). |
| Count | `round(s * n)` weights (or channels) per comparison group. |
| Ties | Stable `argsort`: equal scores are broken by index. |
| Random | One CPU `torch.Generator(seed)`, consumed in a fixed order (blocks, then modules in each block). Masks do not depend on the device. Seeds 0, 1, 2. |
| Calibration | 128 in-distribution samples. The source depends on the task (e.g. WIT/C4/ImageNet, or the training sequences). Padded positions are excluded. |
| Input norms | ‖X_j‖₂ = sqrt(max(Σ x_j², 1e-12)) over all calibration tokens, accumulated in fp64. Computed in **one pass through the dense model** for all layers at once, and shared by `wanda` and `ch-wanda`. |

## Unstructured methods

| Method | Score S_ij | Comparison group | Weights zeroed per group |
|---|---|---|---|
| `random` | U(0, 1) | whole matrix | round(s · d_out · d_in) |
| `magnitude` | \|W_ij\| | whole matrix | round(s · d_out · d_in) |
| `wanda` | \|W_ij\| · ‖X_j‖₂ | each output row | round(s · d_in) |

`random` is from Liu et al. 2022, `magnitude` from Han et al. 2015 and `wanda` from Sun et al. 2024.

**Difference from the reference Wanda code.** The reference code recomputes each block's input
norms on a model whose earlier blocks are already pruned. Here the norms come from the dense model.
We chose this because each layer's scores then depend only on that layer and the dense model, so:
- a layer's mask is the same whether one layer or all layers are pruned;
- masks are nested across sparsities (anything removed at 50% is also removed at 75%);
- one set of norms serves every sparsity.

The gap to the reference version is likely larger at 75–90%. Name the method "Wanda with
dense-model calibration" in write-ups.

## MLP channel pruning (structured)

A channel is one MLP hidden neuron: a row of each input projection (`up`/`gate`, `c_fc`, `fc1`)
and a column of the output projection (`down`, `c_proj`, `fc2`). Attention is untouched.

- **Fraction.** `sparsity` = c, the fraction of channels removed from *every* MLP: round(c · d_ff)
  per block. Block-weight sparsity is then c × (MLP share of block weights).
- **Removal.** Removed channels are **zeroed, not sliced**. That means their input-projection rows,
  the input-projection biases, and their output-projection column. The output-projection bias stays.
  This gives the same outputs as deleting the channel (tested), and keeps every matrix and
  representation the same shape.
- **Scores.** The lowest-scoring channels are removed:

| Method | Channel score |
|---|---|
| `ch-random` | U(0, 1) |
| `ch-magnitude` | ‖W_out[:, j]‖₂, the L2 norm of the channel's outgoing weights |
| `ch-wanda` | ‖X_j‖₂ · ‖W_out[:, j]‖₂, where X_j is the channel's activation entering the output projection |

`ch-wanda` is exactly `ch-magnitude` times the activation norm, so comparing the two isolates the
effect of the activation term, just as `magnitude` vs `wanda` does for unstructured pruning.
Published Wanda-sp definitions vary between summing (L1) and the L2 norm of the outgoing weights;
we use L2.

## Reporting

`sparsity_report(model)` gives the fraction of exactly-zero weights over the pruned matrices
(`block_weight_sparsity`), split into MLP and non-MLP, plus a per-matrix breakdown. This is the
shared x-axis across methods.

## Usage

```python
import standardized_pruning as sp

calib = [{"input_ids": ids} for ids in batches]   # or {"pixel_values": ...}, or raw tensors
norms = sp.input_norms(dense_model, calib)        # once, on the DENSE model

model = load_dense_model()
masks = sp.prune(model, "wanda", 0.5, norms=norms, seed=0)   # in place; returns keep-masks
report = sp.sparsity_report(model)

# Retraining with a fixed mask: re-apply after every optimizer step
sp.apply_masks(model, masks)
```

- Pass the module that holds the transformer blocks. For example, Sarah's Lightning wrapper is
  `model.model` (the HF `GPT2LMHeadModel`).
- A calibration batch can be a kwargs dict (`model(**b)`), a tuple (`model(*b)`) or a tensor
  (`model(b)`). If a dict batch has an `attention_mask`, padded tokens are excluded.
- `input_norms` refuses a model whose block weights are already more than 1% zero, so norms always
  come from the dense model.
- Calibration sources such as `wanda-c4` and `wanda-in` are not separate methods here: pass the
  matching `calib` batches to `wanda`.

**Scope.** Transformers whose blocks are in an `nn.ModuleList` (Qwen3, DINOv3, GPT-2, nanoGPT). The
library refuses recurrent models (LSTM/RNN/GRU) and fused layouts it cannot split correctly
(`query_key_value`, `qkv_proj`, `gate_up_proj`) instead of pruning them wrongly.

## Changes needed in each branch

| Convention | rachel-alignment | sarah-world-models | peter-ib-probe |
|---|---|---|---|
| Q/K/V separate | ✓ | ✓ | split `c_attn` |
| `round()` count | `int()` → `round()` | ✓ | ✓ |
| Stable ties | switch | switch | ✓ |
| CPU random generator | ✓ | move generator to CPU | ✓ |
| `wanda` per output row only | ✓ | rename `wanda_output`; drop `wanda_matrix` | ✓ |
| Dense one-pass norms | ✓ | ✓ | change (one-shot and retrained) |
| Channel removal by zeroing | ✓ | slice → zero | ✓ |
| `ch-magnitude` = outgoing L2 | change | ✓ (rename) | ✓ (rename) |
| `ch-wanda` = ‖X‖ · outgoing L2 | L1 → L2 | ✓ (rename) | ✓ (rename) |
| `ch-random` | ✓ | add | add |

**Runs to redo:**
- Everyone: add 5%, 10%, 15% and 20% for every method, unstructured and channel. None of the
  branches ran these yet.
- Rachel: `ch-magnitude` and `ch-wanda`. The rounding change moves at most one weight per row.
- Sarah: none for the shared methods. Add `ch-random`. Random masks will change because the
  generator moves to the CPU.
- Peter: `magnitude` (Q/K/V split) and `wanda` (dense norms), including the retrained conditions.
  Add `ch-random`.

## Check against each branch

These numbers come from running the library and each branch's own pruning code on the same tiny,
randomly initialized model and comparing the masks. They show the implementations agree; they
don't say how large the differences would be in trained models.

- **rachel-alignment** (Qwen3): `random`, `magnitude`, `wanda` and `ch-random` are identical at
  25–75%. At 90%, about 0.05–3% of decisions differ, from `int()` vs `round()`. `ch-magnitude`
  differs a lot (Jaccard 0.31–0.90), as expected from the definition change. `ch-wanda` differs
  a little (Jaccard 0.91–0.97, L1 vs L2).
- **sarah-world-models** (GPT-2): `magnitude`, `wanda`, `ch-magnitude` and
  `ch-wanda` are identical. `random` differs because the random numbers are drawn in a different
  layout.
- **peter-ib-probe** (nanoGPT): `ch-magnitude` and `ch-wanda` are identical. `magnitude` agrees on
  99.7–99.9% of decisions; the difference is the fused Q/K/V. `wanda` is identical in block 0 and
  differs after it (block-by-block norms). `random` differs (`randperm`).
