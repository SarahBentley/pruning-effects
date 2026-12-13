# Pruning effects on the PRH: pruning vs. cross-modal alignment

Does one-shot pruning preserve a model's alignment with the dense model of the other modality?

All pruned models come from the shared pruning library (`standardized_pruning.py`, verbatim from `main`, wrapped by
`prune.py`).

## Setup

- **Pruning.** One-shot; every `nn.Linear` except `lm_head`. Full details in `methods/pruning.md`.
  - **Unstructured:** magnitude; **Wanda** with out-of-sample calibration (C4 text for Qwen3, **Wanda-C4**; ImageNet
    images for DINOv3, **Wanda-IN**); random (seeds 0–2).
  - **MLP channel pruning** (structured): the channel versions of all three (section below).
  - Sparsities 5 / 10 / 15 / 20 / 25 / 50 / 75 / 90%, applied to all 11 PRH-replication models.
- **Comparison.** One side pruned, the other dense: pruned Qwen3 vs. dense DINOv3 ViT-7B, and pruned DINOv3 vs. dense
  Qwen3-14B. Mutual k-NN (k = 10) and linear CKA on WIT, as in the PRH replication.
  - **fixed** (used throughout): the score at the layer pair that was best for the two dense models, so a damaged
    model cannot fall back to its shallow layers. **max** (Huh et al.) is the max over layer pairs; it differs from
    fixed by > 0.005 almost only for collapsed models, where it measures near-embedding layers.
  - **Δ** = fixed(pruned) − fixed(dense), averaged over 3 disjoint 1,024-pair eval sets; ± is a paired bootstrap SE
    (1,000 resamples per set; `bootstrap.py`). Random pruning: seed 0. Only Qwen3-14B and ViT-7B are pruned on eval
    sets 1–2. Every SE is ≤ 0.005.
- **Competence.** WikiText-2 perplexity and HellaSwag for LLMs, ImageNet k-NN top-1 for ViTs.

## Results

**Table 1. Pruned Qwen3-14B vs. dense ViT-7B.** Dense: mutual k-NN 0.161, CKA 0.513, ppl 6.38. Random: mean over 3
seeds (ppl: median).

| method | sparsity | mkNN | CKA | Δ mkNN | WikiText ppl |
|---|---|---|---|---|---|
| magnitude | 25% | 0.159 | 0.518 | −0.001 ± 0.001 | 47.6 |
|  | 50% | 0.158 | 0.516 | −0.007 ± 0.002 | 303 |
|  | 75% | 0.035 | 0.386 | −0.130 ± 0.005 | 1.7e6 |
|  | 90% | 0.026 | 0.148 | −0.140 ± 0.005 | 1.2e6 |
| Wanda-C4 | 25% | 0.161 | 0.513 | −0.001 ± 0.001 | 6.47 |
|  | 50% | 0.154 | 0.491 | −0.008 ± 0.002 | 7.59 |
|  | 75% | 0.079 | 0.333 | −0.084 ± 0.004 | 65.2 |
|  | 90% | 0.028 | 0.085 | −0.136 ± 0.005 | 1882 |
| random | 25% | 0.032 | 0.297 | −0.128 ± 0.005 | 5694 |
|  | 50% | 0.023 | 0.185 | −0.139 ± 0.005 | 6.6e6 |
| embeddings only | 100% | 0.039 | 0.259 | −0.123 ± 0.005 | 1.6e8 |

**Table 2. Pruned ViT-7B vs. dense Qwen3-14B.** Dense: mutual k-NN 0.161, CKA 0.513, ImageNet 82.5%.

| method | sparsity | mkNN | CKA | Δ mkNN | ImageNet k-NN |
|---|---|---|---|---|---|
| magnitude | 25% | 0.161 | 0.512 | +0.001 ± 0.001 | 82.7% |
|  | 50% | 0.160 | 0.509 | −0.000 ± 0.002 | 82.9% |
|  | 75% | 0.133 | 0.434 | −0.029 ± 0.004 | 73.0% |
|  | 90% | 0.053 | 0.178 | −0.109 ± 0.005 | 8.1% |
| Wanda-IN | 25% | 0.160 | 0.513 | +0.001 ± 0.001 | 82.6% |
|  | 50% | 0.157 | 0.511 | −0.001 ± 0.002 | 82.7% |
|  | 75% | 0.137 | 0.465 | −0.022 ± 0.003 | 76.8% |
|  | 90% | 0.061 | 0.231 | −0.101 ± 0.005 | 14.1% |
| random | 25% | 0.091 | 0.187 | −0.072 ± 0.004 | 59.3% |
|  | 50% | 0.044 | 0.151 | −0.119 ± 0.005 | 6.1% |
| embeddings only | 100% | 0.011 | 0.000 | −0.153 ± 0.005 | 0.1% |

**Table 3. All Qwen3 sizes at 50% sparsity.** Fixed mutual k-NN vs. dense ViT-7B / WikiText ppl.

| | dense | magnitude | Wanda-C4 |
|---|---|---|---|
| 0.6B | 0.123 / 12.7 | 0.049 / 1368 | 0.102 / 22.6 |
| 1.7B | 0.145 / 9.40 | 0.088 / 269 | 0.126 / 14.4 |
| 4B | 0.154 / 7.90 | 0.135 / 115 | 0.143 / 10.4 |
| 8B | 0.160 / 7.00 | 0.141 / 29.7 | 0.149 / 8.77 |
| 14B | 0.161 / 6.38 | 0.158 / 303 | 0.154 / 7.59 |

**Table 4. All DINOv3 sizes.** ImageNet k-NN top-1 / max mutual k-NN vs. dense Qwen3-14B (fixed is within 0.011).

| | dense | mag 50% | Wanda-IN 50% | mag 75% | Wanda-IN 75% |
|---|---|---|---|---|---|
| S | 68.7% / 0.114 | 36.7% / 0.082 | 53.6% / 0.104 | 3.4% / 0.034 | 5.5% / 0.043 |
| S+ | 71.3% / 0.117 | 49.9% / 0.098 | 60.8% / 0.108 | 3.3% / 0.043 | 9.4% / 0.058 |
| B | 77.0% / 0.139 | 19.6% / 0.054 | 71.5% / 0.121 | 5.7% / 0.048 | 11.7% / 0.061 |
| L | 81.7% / 0.152 | 78.2% / 0.139 | 80.0% / 0.140 | 7.6% / 0.054 | 15.9% / 0.068 |
| H+ | 82.6% / 0.142 | 82.3% / 0.143 | 82.6% / 0.145 | 29.5% / 0.087 | 56.0% / 0.107 |
| 7B | 82.5% / 0.161 | 82.9% / 0.160 | 82.7% / 0.161 | 73.0% / 0.135 | 76.8% / 0.139 |

**Figure 1. Alignment vs. sparsity: pruned Qwen3 (top) and pruned DINOv3 (bottom), unstructured pruning.** One line
per model size, starting from the dense model at sparsity 0. Fixed layers, eval set 0.

![Sparsity, unstructured, both families](../../figures/pruning_sparsity_combined_mutual_knn.png)

**Table C1. Collapse sparsity s½, Qwen3 vs. dense ViT-7B.** s½ is the midpoint of a sigmoid fitted per size from the
dense alignment down to the collapse floor; "<x": collapsed before the first pruned point x
(`results/pruning_collapse_*.csv`).

| method | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| magnitude | 0.41 | 0.50 | 0.51 | 0.58 | 0.65 |
| Wanda-C4 | 0.56 | 0.58 | 0.62 | 0.68 | 0.73 |
| random | 0.09 | 0.09 | 0.12 | 0.12 | 0.15 |
| channel magnitude | <0.03 | <0.04 | 0.05 | <0.04 | 0.29 |
| channel Wanda-C4 | 0.20 | 0.32 | 0.38 | 0.41 | 0.51 |
| channel random | 0.18 | 0.17 | 0.24 | 0.27 | 0.32 |

**Table C2. Collapse sparsity s½, DINOv3 vs. dense Qwen3-14B.**

| method | S | S+ | B | L | H+ | 7B |
|---|---|---|---|---|---|---|
| magnitude | 0.53 | 0.60 | 0.42 | 0.65 | 0.73 | 0.82 |
| Wanda-IN | 0.64 | 0.65 | 0.66 | 0.69 | 0.80 | 0.83 |
| random | 0.07 | 0.12 | 0.12 | 0.15 | 0.20 | 0.25 |
| channel magnitude | 0.07 | 0.12 | 0.06 | 0.15 | 0.32 | 0.26 |
| channel Wanda-IN | 0.28 | 0.34 | 0.22 | 0.27 | 0.50 | 0.48 |
| channel random | 0.15 | 0.25 | 0.24 | 0.26 | 0.44 | 0.49 |

**Figure 2. Pareto frontier of alignment vs. effective size, magnitude pruning.** Effective size = non-zero
parameters except `lm_head` (log x). Black: the dense frontier. Dashed gold: the frontier expanded with the pruned
configs; the gold area is the gain from pruning. Pruned configs with sparsity ≤ 25%; effective size ≥ 500M (Qwen3)
and ≥ 11M, half of ViT-S (DINOv3). Wanda and all-configs versions: Appendix.

![Pareto frontier, magnitude pruning](../../figures/pruning_frontier_magnitude_mutual_knn.png)

**Findings**

1. **Alignment is preserved to 50% sparsity by magnitude and Wanda.** |Δ| ≤ 0.009 for Qwen3-14B (≤ 0.001 at 5–25%)
   and ≤ 0.002 for ViT-7B.
2. **For LLMs, magnitude pruning decouples alignment from language modelling.**
   - Qwen3-14B at 50% magnitude sparsity has perplexity 303 vs. 7.59 for Wanda-C4, yet the same alignment
     (magnitude − Wanda-C4 = +0.001 ± 0.002). It still beats the dense Qwen3-0.6B (ppl 12.7) by +0.035 ± 0.006.
   - At 25%, magnitude multiplies perplexity by 7.5× (6.38 → 47.6) with Δ = −0.001.
   - The effect holds at k = 5 and 20 (magnitude 50% keeps 1.00 and 0.97 of dense alignment).
   - There is no vision counterpart: for pruned ViTs, alignment falls with ImageNet accuracy.
3. **Past 50%, Wanda beats magnitude, and vision models last longer than language models.** At 75%, Qwen3-14B keeps
   0.49 (Wanda-C4) and 0.22 (magnitude) of its alignment; ViT-7B keeps 0.85 and 0.82. Random pruning collapses
   Qwen3-14B already at 25% (Δ = −0.128), while ViT-7B keeps 0.57 of its alignment.
4. **Bigger models collapse later** (Tables C1–C2). Unstructured, s½ is Wanda > magnitude ≫ random at every size and
   rises with size (Qwen3 Wanda-C4 0.56 → 0.73; DINOv3 Wanda-IN 0.64 → 0.83). Channel pruning collapses at 55–70% of
   the unstructured block sparsity.
5. **Pruning matches the dense Pareto frontier but does not beat it beyond noise** (Figure 2). Gap = best pruned
   alignment at or below each dense model's size − that dense model's alignment (non-collapsed configs):

   | method | Qwen3 (0.6B → 14B) | DINOv3 (S → 7B) |
   |---|---|---|
   | magnitude | −0.000 to +0.003 | −0.001 to +0.011 |
   | Wanda (C4 / IN) | −0.000 to +0.001 | −0.000 to +0.010 |
   | random | −0.022 to −0.006 | −0.011 to +0.005 |
   | channel magnitude | none non-collapsed | −0.029 to +0.010 |
   | channel Wanda | −0.006 to +0.001 | −0.007 to +0.007 |
   | channel random | −0.008 to −0.003 | −0.004 to +0.009 |

   - For Qwen3 the gain is within eval-set noise (sd ≈ 0.005): pruning buys the same alignment per parameter as
     choosing a smaller dense model, not more. The DINOv3 gains of +0.010–0.011 are all at ViT-H+, which is itself off
     the dense frontier (the smaller ViT-L aligns better).
   - Heavy pruning is worse than a smaller dense model: Qwen3-14B at 75% sparsity (29% of full size, the same size as
     dense 4B at 0.154) scores 0.079 (Wanda-C4) and 0.035 (magnitude).
   - Under CKA, moderate pruning does sit above the dense frontier (Qwen3 up to +0.023, DINOv3 up to +0.019;
     single eval set).
6. **Collapsed language models sit on a token-identity floor.** The embeddings-only Qwen3-14B (every linear layer
   zeroed) scores 0.039, and every collapsed config is at or below it. Under CKA this floor is high (0.259 of the dense
   0.513), so CKA differences below ≈ 0.26 say little beyond lexical overlap. The vision counterpart is at chance
   (0.011).
7. **CKA agrees with mutual k-NN on findings 1–4** (Tables 1–2), but is not monotone for collapsed models.

### Alignment vs. performance as you prune

One panel per model size; x = sparsity. Blue (left axis): alignment with the headline dense partner. Orange (right
axis): task performance, up = better (WikiText-2 perplexity on an inverted log axis for Qwen3; ImageNet k-NN top-1
accuracy for DINOv3). `plot_dualaxis.py`.

![Qwen3, unstructured: alignment and perplexity vs. sparsity](../../figures/pruning_dualaxis_llm_mutual_knn.png)

![DINOv3, unstructured: alignment and ImageNet accuracy vs. sparsity](../../figures/pruning_dualaxis_vit_mutual_knn.png)

- **DINOv3: alignment and ImageNet accuracy collapse together** for every size and method.
- **Qwen3, magnitude: language modelling breaks first** (Qwen3-14B at 50%: perplexity 303 with alignment 0.158).
- **Qwen3, Wanda-C4 and channel pruning: alignment drops first**, while perplexity barely moves.

### Alignment vs. HellaSwag accuracy (Qwen3)

HellaSwag: zero-shot, full validation set, `acc_norm`. Figure (alignment vs. HellaSwag accuracy, all sizes): Appendix A4.

**Table H1. HellaSwag accuracy (acc_norm, %).** Chance 25%.

| model | dense | mag 25% | Wanda 25% | rand 25% | mag 50% | Wanda 50% |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 53.8 | 45.6 | 52.4 | 26.1 | 27.8 | 41.6 |
| Qwen3-1.7B | 66.4 | 60.8 | 65.6 | 26.2 | 30.1 | 53.4 |
| Qwen3-4B | 73.8 | 71.2 | 72.8 | 26.2 | 43.7 | 65.4 |
| Qwen3-8B | 78.6 | 76.3 | 77.7 | 26.3 | 57.4 | 70.8 |
| Qwen3-14B | 81.3 | 59.8 | 81.0 | 26.6 | 40.9 | 75.8 |

- **Alignment is not a function of performance alone: the method matters.** At the same perplexity (≈ 300),
  Qwen3-14B keeps 0.158 under magnitude pruning but only 0.08–0.09 under Wanda-C4 or random. On HellaSwag the same:
  magnitude 50% keeps 0.158 at 40.9% accuracy, while random pruning at a similar 44.8% is down to 0.094.
- **The gap grows with model size**; on Qwen3-0.6B the methods lie close to one curve.
- **Wanda-C4 keeps HellaSwag best** (50%: 5.5–8.4 points below dense on 4B–14B, vs. 21–40 for magnitude).

### Alignment vs. ImageNet accuracy (DINOv3)

Figure (alignment vs. ImageNet k-NN top-1 accuracy, all sizes): Appendix A4.

- **For vision models, alignment follows accuracy closely, whatever the method** (r = 0.98 over all 390 pruned
  DINOv3 configs; the methods lie on one curve in most panels).

## MLP channel pruning (structured)

Removes a fraction c of each MLP's hidden channels (gate/up rows and down columns), scored by magnitude (L2 norm of
the outgoing `down_proj` weights), Wanda-style ‖X_j‖·‖W_down[:, j]‖₂, or random. Attention is untouched. Block-weight
sparsity = c × MLP share (Qwen3-14B 0.81, ViT-7B 0.60). `ch-zero` removes every MLP. Figures: Appendix.

**Table 5. Qwen3-14B vs. dense ViT-7B.** Fixed mutual k-NN / WikiText ppl. Dense: 0.161 / 6.38.

| c (block) | ch-magnitude | ch-Wanda-C4 | ch-random |
|---|---|---|---|
| 0.25 (0.20) | 0.131 / 1400 | 0.155 / 8.09 | 0.135 / 12.4 |
| 0.50 (0.40) | 0.050 / 2.2e4 | 0.148 / 13.7 | 0.062 / 124 |
| 0.75 (0.61) | 0.026 / 2.8e6 | 0.043 / 437 | 0.030 / 1.0e6 |
| 1 (0.81): ch-zero | 0.030 / 9.0e7 | | |

**Table 6. ViT-7B vs. dense Qwen3-14B.** Fixed mutual k-NN / ImageNet k-NN. Dense: 0.161 / 82.5%.

| c (block) | ch-magnitude | ch-Wanda-IN | ch-random |
|---|---|---|---|
| 0.25 (0.15) | 0.145 / 81.1% | 0.153 / 82.5% | 0.156 / 82.8% |
| 0.50 (0.30) | 0.068 / 50.5% | 0.134 / 80.7% | 0.148 / 82.2% |
| 0.75 (0.45) | 0.048 / 14.0% | 0.106 / 68.8% | 0.110 / 65.4% |
| 1 (0.60): ch-zero | 0.042 / 6.6% | | |

**Findings**

1. **Per unit of block-weight sparsity, channel pruning costs more alignment than unstructured pruning**
   (Qwen3-14B ch-Wanda-C4 at block 0.40: 0.148; unstructured Wanda-C4 at 0.50: 0.154).
2. **Removing every MLP puts both models at the collapse floor** (Qwen3-14B 0.030, ViT-7B 0.042): attention plus
   embeddings alone carry almost no cross-modal alignment.
3. **Channel magnitude briefly decouples alignment from perplexity even more than unstructured magnitude** (Qwen3-14B:
   0.150 at c = 0.15 with 2.2× the dense 0.6B's bpb), then collapses by c = 0.5.

## Robustness on COCO-5k

Same comparisons on the COCO Karpathy 5k test split (5,000 pairs) for every pruned config of Qwen3-14B and ViT-7B,
at the layers chosen on WIT. Dense Qwen3-14B × ViT-7B: mutual k-NN 0.104. Chance 0.002.

**Table 7. COCO-5k, fixed mutual k-NN** (Δ vs. dense in parentheses).

| pruned | sparsity | magnitude | Wanda-C4 / -IN | random |
|---|---|---|---|---|
| Qwen3-14B | 50% | 0.104 (+0.001) | 0.106 (+0.002) | 0.023 (−0.081) |
|  | 75% | 0.044 (−0.060) | 0.082 (−0.022) | 0.017 (−0.087) |
|  | 100% (embeddings only) | 0.070 (−0.034) | | |
| ViT-7B | 50% | 0.105 (+0.001) | 0.106 (+0.003) | 0.015 (−0.088) |
|  | 75% | 0.095 (−0.008) | 0.105 (+0.002) | 0.007 (−0.097) |

- **The main findings replicate**: alignment is preserved to 50% in both directions (|Δ| ≤ 0.003), magnitude and
  Wanda-C4 match at 50% despite ppl 303 vs. 7.59, Wanda beats magnitude at 75%, and ViT-7B lasts longer.
- **The token-identity floor is higher on COCO** (embeddings-only 0.070, 0.67 of dense vs. 0.24 on WIT): short,
  literal captions are largely matched by which words they contain.
- Figure: Appendix A7.

## Recovering alignment after pruning (continued pretraining)

**Question.** Can the alignment a model acquires by being trained large be kept at a much smaller parameter count?
Prune Qwen3-1.7B (Wanda-C4) to Qwen3-0.6B's size, keep the mask fixed, continue pretraining with next-token
prediction, and compare with the dense 0.6B trained on exactly the same tokens.

**Setup** (`recover.py`, `plot_recover.py`; launched by `slurm/recover.sh`).
- **Two ways of matching 0.6B's size** (Qwen3-1.7B's never-pruned embedding table is twice the 0.6B's):
  - *Prunable-matched* (68.75% sparsity): the same attention + MLP weights as the 0.6B (440M; 751M in total).
  - *Total-matched* (79.8%): the same total parameters (596M), leaving only 285M attention + MLP weights.
- **Training:** FineWeb-Edu, the same tokens in the same order for every run; AdamW, constant learning rate 1e-4
  after a short warmup, 65k tokens per step; masked weights stay zero. Dense Qwen3-0.6B and 1.7B trained the same way
  are the controls. Evaluated on mutual k-NN with dense ViT-7B (fixed layers), WikiText-2 perplexity and HellaSwag.
  Runs go to 100M tokens; dense 0.6B and both pruned models continue to 1B. A lower learning rate (1e-5) was also
  run to 100M; the pruned models recovered more slowly there (prunable-matched 0.113 at 100M).

**Figure 3. Recovering alignment after pruning.** Qwen3-1.7B is pruned with Wanda-C4 to Qwen3-0.6B's attention + MLP weight count (68.75% sparsity), then trained on FineWeb-Edu with its sparsity mask fixed (purple). Dashed: dense Qwen3-0.6B and Qwen3-1.7B trained on the same tokens with the same settings (learning rate 1e-4); the dense 1.7B was trained to 100M tokens only. Solid horizontal lines: the original dense models before any training. Top: alignment (mutual k-NN) with dense DINOv3 ViT-7B at the fixed layers, WIT eval set 0. Bottom: WikiText-2 perplexity (log scale). x: continued-training tokens (linear below 1M, log above). The total-matched version is in Appendix A3.

![Recovery, prunable-matched: alignment](../../figures/recover_prunable_mutual_knn.png)

![Recovery, prunable-matched: perplexity](../../figures/recover_prunable_ppl.png)

**Table R1. Fixed mutual k-NN / WikiText-2 perplexity during training.**

| run | 0 | 1M | 10M | 100M | 400M | 1B | HellaSwag 0 → 1B |
|---|---|---|---|---|---|---|---|
| Dense Qwen3-0.6B (control) | 0.123 / 12.7 | 0.126 / 14.4 | 0.119 / 15.8 | 0.117 / 16.9 | 0.117 / 17.8 | 0.115 / 19.3 | 53.8% → 47.3% |
| Dense Qwen3-1.7B (to 100M) | 0.145 / 9.4 | 0.145 / 10.3 | 0.136 / 11 | 0.137 / 12 | | | 66.5% → 60.4% (100M) |
| 1.7B pruned, total-matched | 0.034 / 2.0e4 | 0.049 / 124 | 0.087 / 31 | 0.103 / 21.4 | 0.117 / 18.9 | 0.117 / 18.8 | 27.0% → 47.6% |
| 1.7B pruned, prunable-matched | 0.045 / 487 | 0.102 / 24.1 | 0.110 / 17.9 | 0.121 / 15.6 | 0.125 / 14.7 | 0.126 / 15.7 | 29.8% → 54.4% |

**Findings**

1. **The prunable-matched model reaches, but does not clearly exceed, the original dense 0.6B's alignment**: 0.126
   at 1B vs. 0.123, within noise, and far below the original 1.7B (0.145). Alignment recovers fast (0.102 after 1M
   tokens) and plateaus by ≈ 400M.
2. **It beats the dense 0.6B given the same training** (alignment 0.126 vs. 0.115, perplexity 15.7 vs. 19.3,
   HellaSwag 54.4% vs. 47.3%), and passes the original 0.6B on HellaSwag (53.8%) though not on perplexity (12.7).
   Part of this lead is the control getting worse: continued training at this learning rate slowly hurts the dense
   models.
3. **Prunable-matched recovers far better than total-matched**, which only catches up with the trained 0.6B (0.117
   at 1B). Matching total parameters leaves 35% fewer attention + MLP weights than the 0.6B.

## Appendix

**A1. Pareto frontier, Wanda pruning** (same filter as Figure 2).

![Pareto frontier, Wanda pruning](../../figures/pruning_frontier_wanda_mutual_knn.png)

**A2. Pareto frontier, all configs.** Every pruned config up to 90% sparsity (Qwen3 still ≥ 500M), collapsed ones
included; alignment below the axis break is compressed 4×.

![Pareto frontier, magnitude, all configs](../../figures/pruning_frontier_magnitude_all_mutual_knn.png)

![Pareto frontier, Wanda, all configs](../../figures/pruning_frontier_wanda_all_mutual_knn.png)

**A3. Recovering alignment after pruning, total-matched.** As Figure 3, but Qwen3-1.7B is pruned to Qwen3-0.6B's total parameter count (79.8% sparsity), which leaves it 35% fewer attention + MLP weights than the 0.6B (red).

![Recovery, total-matched: alignment](../../figures/recover_total_mutual_knn.png)

![Recovery, total-matched: perplexity](../../figures/recover_total_ppl.png)

**A4. Representational alignment vs. model performance, all model sizes.** `plot_hs_alignment.py`,
`plot_acc_alignment.py`.

![Qwen3, unstructured: alignment vs. HellaSwag accuracy](../../figures/pruning_hs_alignment_mutual_knn.png)

*Figure A4a. Alignment vs. performance for pruned language models.* Each panel is one Qwen3 size, pruned with
magnitude, Wanda (calibrated on C4) or random pruning (mean of 3 seeds) at 5–90% sparsity. x: zero-shot HellaSwag
accuracy (dotted line: chance, 0.25). y: alignment (mutual k-NN) with the dense DINOv3 ViT-7B on WIT. Each line starts
at the dense model (star) and follows increasing sparsity.

![DINOv3, unstructured: alignment vs. ImageNet accuracy](../../figures/pruning_acc_alignment_mutual_knn.png)

*Figure A4b. Alignment vs. performance for pruned vision models.* Each panel is one DINOv3 size, pruned with magnitude,
Wanda (calibrated on ImageNet) or random pruning (mean of 3 seeds) at 5–90% sparsity. x: ImageNet k-NN top-1 accuracy.
y: alignment (mutual k-NN) with the dense Qwen3-14B on WIT. Each line starts at the dense model (star) and follows
increasing sparsity.

**A5. MLP channel pruning figures.** x = block-weight sparsity (sparsity figure) or channel fraction c.

![Sparsity, MLP channel, both families](../../figures/pruning_sparsity_combined_channel_mutual_knn.png)

![Qwen3, channel: alignment and perplexity vs. channel fraction](../../figures/pruning_dualaxis_llm_channel_mutual_knn.png)

![DINOv3, channel: alignment and ImageNet accuracy vs. channel fraction](../../figures/pruning_dualaxis_vit_channel_mutual_knn.png)

![Qwen3, MLP channel: alignment vs. HellaSwag accuracy](../../figures/pruning_hs_alignment_channel_mutual_knn.png)

*As Figure A4a, but with MLP channel pruning; points are channel fractions c = 5–90%.*

![DINOv3, MLP channel: alignment vs. ImageNet accuracy](../../figures/pruning_acc_alignment_channel_mutual_knn.png)

*As Figure A4b, but with MLP channel pruning; points are channel fractions c = 5–90%.*

**A6. CKA versions** of the main figures.

![Sparsity, unstructured (CKA)](../../figures/pruning_sparsity_combined_cka.png)

![Pareto frontier, magnitude (CKA)](../../figures/pruning_frontier_magnitude_cka.png)

![Pareto frontier, Wanda (CKA)](../../figures/pruning_frontier_wanda_cka.png)

![Qwen3, unstructured (CKA)](../../figures/pruning_dualaxis_llm_cka.png)

![DINOv3, unstructured (CKA)](../../figures/pruning_dualaxis_vit_cka.png)

![Qwen3, alignment vs. HellaSwag accuracy (CKA)](../../figures/pruning_hs_alignment_cka.png)

*As Figure A4a, with alignment measured by linear CKA.*

![DINOv3, alignment vs. ImageNet accuracy (CKA)](../../figures/pruning_acc_alignment_cka.png)

*As Figure A4b, with alignment measured by linear CKA.*

![Recovery, prunable-matched (CKA)](../../figures/recover_prunable_cka.png)

**A7. COCO-5k.** Alignment vs. sparsity for the headline pair on COCO-5k (solid) and WIT (faint dashed), at the layers
chosen on WIT. Left: pruned Qwen3-14B vs. dense ViT-7B; right: pruned ViT-7B vs. dense Qwen3-14B. Top: unstructured
pruning; bottom: MLP channel pruning (x = channel fraction c). Grey dotted: COCO embeddings-only floor. Absolute scores
are lower on COCO (dense 0.104 vs. 0.160), but each curve has the same shape as on WIT (e.g. unstructured magnitude
and Wanda flat to 50%, random dropping early). `plot_coco.py`.

![COCO-5k, alignment vs. sparsity](../../figures/pruning_coco5k_mutual_knn.png)

![COCO-5k, alignment vs. sparsity (CKA)](../../figures/pruning_coco5k_cka.png)

## Artifacts

- `results/pruning_cross_{llm,vit}.csv`: cross-modal alignment, eval set 0 (`score` = max, `score_fixed`). Rows with
  method `wanda` / `ch-wanda` are WIT-calibrated Wanda, not used here.
- `results/pruning_{set1,set2,coco5k}_*.csv`: other eval sets; `results/pruning[_*]_zero_{llm,vit}.csv`:
  embeddings-only; `results/pruning_cross_llm_k{5,20}.csv`: k = 5 / 20; `results/bootstrap/`: Δ ± values
- `results/imagenet/`, `results/hellaswag/`: competence; `results/recover/`: recovery evaluations and training loss
- `results/pruning_{collapse,frontier}_{mutual_knn,cka}.csv`, `results/param_counts.csv`: derived tables
- Figures are made by `reproduce.sh figures`; jobs: `slurm/manage.py`, `slurm/pruning_extras.sbatch`,
  `slurm/bootstrap.sbatch`, `slurm/recover.sh`.
