# Pruning methodology

> **2026-12-09: switched to the shared library.** `prune.py` is now a thin wrapper around
> `standardized_pruning.py`; the conventions are in `pruning_spec.md`, which takes precedence over
> this file. What changed for this branch: the pruned count is `round(s·n)` instead of `⌊s·n⌋`;
> ties are broken by a stable sort; `ch-magnitude` scores a channel by the L2 norm of its
> **outgoing** (`down_proj`) weights only; `ch-wanda` uses the **L2** (not L1) norm of those weights;
> the sparsity grid is 0, 5, 10, 15, 20, 25, 50, 75, 90%. Everything else below still holds.
> All pruned configs were re-run with the new library (`slurm/rerun_standardized.sh`); earlier
> results are in `*_legacy/`.

Code: `prune.py` (masks), `calib.py` (Wanda calibration data). Invoked by `extract.py` and `eval_imagenet.py`.

## Setting

- **One-shot, unstructured.** A binary mask is computed once and multiplied into the weights in place.
  There is no fine-tuning, no weight reconstruction (unlike SparseGPT) and no N:M structure.
- **Precision.** Models are loaded in bf16 on GPU. Scores are computed in fp32.
- **Sparsity levels:** 0 (dense), 0.25, 0.50, 0.75, 0.90.
- **Models:** all 11: Qwen3-{0.6B, 1.7B, 4B, 8B, 14B}-Base and DINOv3 ViT-{S, S+, B, L, H+, 7B}/16 (LVD-1689M).

## What is pruned

Every `nn.Linear` weight matrix except `lm_head`:

| | pruned | left dense |
|---|---|---|
| Qwen3 | attention `q/k/v/o_proj`; MLP `gate/up/down_proj` | token embeddings, `lm_head` (tied to the embeddings in 0.6B–4B), RMSNorms |
| DINOv3 | attention `q/k/v/o_proj`; MLP `up/down_proj` (+ `gate_proj` in gated-MLP variants) | patch-embedding conv, CLS/register tokens, LayerNorms, LayerScale |

Biases are never pruned. Sparsity is uniform: every pruned matrix gets the same target fraction, with no
global allocation across layers. Achieved sparsity over the pruned matrices equals the target up to integer
rounding (e.g. 0.8999995). Sparsity over *all* parameters is lower because embeddings stay dense.

## Methods

Let W ∈ ℝ^{d_out × d_in} be a pruned matrix, s the sparsity, and S a score matrix. Weights with the lowest scores
are zeroed within the comparison group.

| method | score S_ij | comparison group | weights zeroed per group | reference |
|---|---|---|---|---|
| `random` | U(0,1) | whole matrix | ⌊s·d_out·d_in⌋ | Liu et al. 2022 |
| `magnitude` | \|W_ij\| | whole matrix | ⌊s·d_out·d_in⌋ | Han et al. 2015 |
| `wanda` | \|W_ij\| · ‖X_j‖₂ | each output row i | ⌊s·d_in⌋ | Sun et al. 2024 |
| `wanda-c4` | as `wanda` | each output row i | ⌊s·d_in⌋ | Sun et al. 2024 |
| `wanda-in` | as `wanda` | each output row i | ⌊s·d_in⌋ | Sun et al. 2024 |
| `zero` | — | — | all (s = 1) | embeddings-only baseline |

- **random.** One CPU `torch.Generator` seeded with `seed` is consumed sequentially over layers in
  `named_modules()` order, so masks are device-independent. Seeds: 0, 1, 2.
- **magnitude.** Deterministic, seed 0 only.
- **zero (100%).** Every pruned matrix is set to 0; at s = 1 all methods give this same model. Each block then adds
  only its (unpruned) biases to the residual stream:
  - **Qwen3** (no biases): every hidden state equals the token embedding, so mean-pooled features are a bag of
    word embeddings; the last layer adds the final RMSNorm.
  - **DINOv3**: the CLS token never mixes with patch tokens, so CLS features are identical for every image.
    Cross-modal alignment is undefined (degenerate), not a floor.
- **Wanda.** ‖X_j‖₂ is the L2 norm of input feature j to that layer, taken over every calibration token
  (and over all images × all tokens for ViTs: CLS, register and patch tokens). Squared sums are accumulated in fp32
  via forward hooks during **one forward pass through the dense model**, for all layers at once.
  - Deviation from the reference implementation, which recomputes inputs layer by layer through the partially
    pruned model: later layers' norms here come from dense rather than pruned upstream activations. The
    difference is likely small at 50% and larger at 75–90%.

## MLP channel pruning (structured)

Removes whole MLP intermediate channels (neurons). Attention is untouched.

- **Parameter.** c = fraction of MLP channels removed in *every* block (uniform), swept over {0.25, 0.5, 0.75, 0.9}, plus
  the endpoint c = 1 (`ch-zero`: all MLP channels removed, so each block is attention-only). The file field `sparsity` stores c.
- **Block-weight sparsity.** `achieved_sparsity` is the fraction of zero weights over all block linears, i.e.
  c · f_MLP, where f_MLP is the MLP share of block linear weights. This is the axis shared with the unstructured
  methods, for which block-weight sparsity = s.
- **Removal.** For channel j: rows j of `up_proj` (and `gate_proj`, if gated) and their biases are set to 0, and column j
  of `down_proj` is set to 0. The `down_proj` bias stays. This is exactly equivalent to deleting the channel
  (GELU(0) = SiLU(0)·0 = 0), and matrices keep their shapes.
- **Scores.** In each MLP, the ⌊c · d_ff⌋ lowest-scoring channels are removed.

| method | channel score | calibration |
|---|---|---|
| `ch-random` | U(0,1), seeds 0–2 | — |
| `ch-magnitude` | L2 norm of all of the channel's weights (gate/up rows + down column) | — |
| `ch-wanda` | ‖X_j‖₂ · Σ_i \|W_down[i, j]\| (Wanda-sp, An et al. 2024); X_j = channel activation entering `down_proj` | WIT |
| `ch-wanda-c4` | as `ch-wanda` (Qwen3 only) | C4 |
| `ch-wanda-in` | as `ch-wanda` (DINOv3 only) | ImageNet |
| `ch-zero` | — (c = 1) | — |

The Wanda variants use the same calibration batches and the same one-pass dense-model activation norms as their
unstructured counterparts.

## Wanda calibration data

| method | modality | data | size |
|---|---|---|---|
| `wanda` | language | WIT captions (`minhuh/prh`, `wit_4096`): the first 128 in dataset order that are not in the eval set `wit_1024` | 128 captions, batch size 1 (no padding tokens in the norms), ≈ a few thousand tokens |
| `wanda` | vision | the same 128 WIT pairs' images, through the model's HF image processor | 128 images, batch size 16 |
| `wanda-c4` | language only | `allenai/c4` `en/c4-train.00000-of-01024`: sample documents uniformly (`random.Random(0)`), keep those longer than 2048 tokens, take one uniformly placed 2048-token window from each | 128 × 2048 = 262,144 tokens (as Sun et al.) |
| `wanda-in` | vision only | ImageNet-1k (`ILSVRC/imagenet-1k`) train shard `train-00293-of-00294`: 128 images sampled uniformly (`random.Random(0)`), through the model's HF image processor | 128 images, batch size 16 |

Calibration pairs never overlap any alignment eval set (sets 0–2, `calib.eval_set`).
WIT calibration is in-distribution for the alignment eval. C4 (LLMs) and ImageNet (ViTs) are out of sample for
it. C4 matches the reference setup. The ImageNet calibration shard is disjoint from the ImageNet k-NN bank (train shards
0–11) and queries (val).

## Reproducibility

Pruned weights are not saved. Each script re-prunes from `(model, method, sparsity, seed)`.
- random and magnitude: bit-reproducible.
- Wanda: depends on GPU forward numerics. An independent re-run gave bit-identical features. Everything ran on
  `mit_normal_gpu`, which mixes GPU types (H100/H200/L40S/B200). Across types, bf16 rounding in the norms could flip
  a negligible number of near-tied weights.

## Measured after pruning

- Alignment features (mutual k-NN, CKA) on the WIT eval sets.
- LLMs: WikiText-2 perplexity and bits-per-byte (2048-token non-overlapping windows).
- ViTs: ImageNet k-NN top-1.
