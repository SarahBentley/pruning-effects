# Pruning effects on the PRH: pruning vs. cross-modal alignment

Does one-shot pruning preserve a model's alignment with the dense model of the other modality?

All pruned results below come from the standardized pruning library (`standardized_pruning.py`, verbatim from `main`,
wrapped by `prune.py`), rerun in December 2026. The pre-standardization results were removed from this branch; they are in git history
(`git show 322ba6e:results_legacy/`). Unstructured results agree with them to rounding. The changes are in channel pruning (`ch-magnitude` now scores a channel by its
outgoing weights only, channel Wanda uses the L2 norm) and in the sparsity grid, which now includes 5–20% for every method.

## Setup

- **Pruning.** One-shot; every `nn.Linear` except `lm_head`. Full details in `methods/pruning.md`.
  - **Main methods (unstructured):**
    - magnitude;
    - **Wanda with out-of-sample calibration:** C4 text for Qwen3 (**Wanda-C4**), ImageNet images for DINOv3 (**Wanda-IN**);
    - random (seeds 0–2).
  - **MLP channel pruning** (structured): the channel versions of all three (section below).
  - Sparsities: 5 / 10 / 15 / 20 / 25 / 50 / 75 / 90%. All 11 PRH-replication models are pruned.
- **Comparison.** One side is pruned and the other is dense: a pruned Qwen3 vs. a dense DINOv3, and vice versa.
  The headline pairs are Qwen3-14B and DINOv3 ViT-7B. The metric is mutual k-NN (k = 10) and linear CKA on WIT, as in the PRH replication.
  - **max**: the max over layer pairs (Huh et al.).
  - **fixed**: the score at the layer pair that was best for the two dense models. It can't fall back to shallow layers.
  - **Δ**: fixed(pruned) − fixed(dense), computed on the same eval set and averaged over 3 disjoint 1,024-pair eval sets.
    ± is a paired bootstrap SE: on each eval set, the 1,024 items are resampled with replacement 1,000 times, both
    scores are recomputed on the same resampled items, and the sd of their difference is that set's SE; the three are
    combined as √(SE₀² + SE₁² + SE₂²) / 3. Differences between two pruned configs use the same procedure.
    (`bootstrap.py`; `results/bootstrap/headline_set{0,1,2}_{llm,vit}.npz`.)
    For random pruning, Δ uses seed 0. Only Qwen3-14B and ViT-7B are pruned on eval sets 1–2.
- **Competence.** WikiText-2 perplexity for LLMs, ImageNet k-NN top-1 for ViTs, with the PRH-replication protocols.

## Results

**Table 1. Pruned Qwen3-14B vs. dense ViT-7B.** Dense: mutual k-NN 0.161, CKA 0.513 (fixed = max), ppl 6.38.
Random-pruning values are the mean over 3 seeds; ppl is their median. **Bold**: max over layers exceeds the fixed-layer
score by > 0.005 (see "Fixed layers vs. max over layers" below).

| method | sparsity | mkNN max | mkNN fixed | CKA max | CKA fixed | Δ mkNN fixed | WikiText ppl |
|---|---|---|---|---|---|---|---|
| magnitude | 25% | 0.159 | 0.159 | 0.518 | 0.518 | −0.001 ± 0.001 | 47.6 |
|  | 50% | 0.158 | 0.158 | 0.516 | 0.516 | −0.007 ± 0.002 | 303 |
|  | 75% | **0.059** | **0.035** | **0.410** | **0.386** | −0.130 ± 0.005 | 1.7e6 |
|  | 90% | **0.040** | **0.026** | **0.173** | **0.148** | −0.140 ± 0.005 | 1.2e6 |
| Wanda-C4 | 25% | 0.161 | 0.161 | 0.513 | 0.513 | −0.001 ± 0.001 | 6.47 |
|  | 50% | 0.155 | 0.154 | 0.491 | 0.491 | −0.008 ± 0.002 | 7.59 |
|  | 75% | 0.080 | 0.079 | 0.333 | 0.333 | −0.084 ± 0.004 | 65.2 |
|  | 90% | **0.037** | **0.028** | **0.168** | **0.085** | −0.136 ± 0.005 | 1882 |
| random | 25% | **0.048** | **0.032** | **0.338** | **0.297** | −0.128 ± 0.005 | 5694 |
|  | 50% | **0.038** | **0.023** | **0.276** | **0.185** | −0.139 ± 0.005 | 6.6e6 |
|  | 75% | **0.037** | **0.025** | **0.178** | **0.093** | −0.140 ± 0.005 | 2.6e5 |
|  | 90% | **0.037** | **0.028** | **0.324** | **0.189** | −0.137 ± 0.005 | 3.5e7 |
| embeddings only | 100% | 0.040 | 0.039 | **0.403** | **0.259** | −0.123 ± 0.005 | 1.6e8 |

**Table 2. Pruned ViT-7B vs. dense Qwen3-14B.** Dense: mutual k-NN 0.161, CKA 0.513, ImageNet 82.5%. Bold as in Table 1.

| method | sparsity | mkNN max | mkNN fixed | CKA max | CKA fixed | Δ mkNN fixed | ImageNet k-NN |
|---|---|---|---|---|---|---|---|
| magnitude | 25% | 0.161 | 0.161 | 0.512 | 0.512 | +0.001 ± 0.001 | 82.7% |
|  | 50% | 0.160 | 0.160 | 0.509 | 0.509 | −0.000 ± 0.002 | 82.9% |
|  | 75% | 0.135 | 0.133 | 0.438 | 0.434 | −0.029 ± 0.004 | 73.0% |
|  | 90% | **0.059** | **0.053** | **0.183** | **0.178** | −0.109 ± 0.005 | 8.1% |
| Wanda-IN | 25% | 0.160 | 0.160 | 0.513 | 0.513 | +0.001 ± 0.001 | 82.6% |
|  | 50% | 0.161 | 0.157 | 0.511 | 0.511 | −0.001 ± 0.002 | 82.7% |
|  | 75% | 0.139 | 0.137 | 0.466 | 0.465 | −0.022 ± 0.003 | 76.8% |
|  | 90% | **0.067** | **0.061** | **0.266** | **0.231** | −0.101 ± 0.005 | 14.1% |
| random | 25% | **0.110** | **0.091** | **0.386** | **0.187** | −0.072 ± 0.004 | 59.3% |
|  | 50% | **0.051** | **0.044** | **0.164** | **0.151** | −0.119 ± 0.005 | 6.1% |
|  | 75% | 0.033 | 0.033 | **0.081** | **0.072** | −0.135 ± 0.005 | 1.5% |
|  | 90% | 0.028 | 0.026 | **0.076** | **0.070** | −0.139 ± 0.005 | 0.6% |
| embeddings only | 100% | 0.014 | 0.011 | 0.000 | 0.000 | −0.153 ± 0.005 | 0.1% |

**Table 3. All Qwen3 sizes at 50% sparsity.** Each cell is fixed mutual k-NN vs. dense ViT-7B / WikiText ppl.

| | dense | magnitude | Wanda-C4 |
|---|---|---|---|
| 0.6B | 0.123 / 12.7 | 0.049 / 1368 | 0.102 / 22.6 |
| 1.7B | 0.145 / 9.40 | 0.088 / 269 | 0.126 / 14.4 |
| 4B | 0.154 / 7.90 | 0.135 / 115 | 0.143 / 10.4 |
| 8B | 0.160 / 7.00 | 0.141 / 29.7 | 0.149 / 8.77 |
| 14B | 0.161 / 6.38 | 0.158 / 303 | 0.154 / 7.59 |

**Table 4. All DINOv3 sizes.** Each cell is ImageNet k-NN top-1 / **max** mutual k-NN vs. dense Qwen3-14B. The fixed-layer
score is lower by ≤ 0.011 in every cell (most ≤ 0.004), except ViT-7B random 25% (max 0.110, fixed 0.091).

| | dense | mag 50% | Wanda-IN 50% | mag 75% | Wanda-IN 75% | random 25% |
|---|---|---|---|---|---|---|
| S | 68.7% / 0.114 | 36.7% / 0.082 | 53.6% / 0.104 | 3.4% / 0.034 | 5.5% / 0.043 | 2.9% / 0.038 |
| S+ | 71.3% / 0.117 | 49.9% / 0.098 | 60.8% / 0.108 | 3.3% / 0.043 | 9.4% / 0.058 | 5.3% / 0.048 |
| B | 77.0% / 0.139 | 19.6% / 0.054 | 71.5% / 0.121 | 5.7% / 0.048 | 11.7% / 0.061 | 7.2% / 0.052 |
| L | 81.7% / 0.152 | 78.2% / 0.139 | 80.0% / 0.140 | 7.6% / 0.054 | 15.9% / 0.068 | 9.0% / 0.056 |
| H+ | 82.6% / 0.142 | 82.3% / 0.143 | 82.6% / 0.145 | 29.5% / 0.087 | 56.0% / 0.107 | 15.6% / 0.071 |
| 7B | 82.5% / 0.161 | 82.9% / 0.160 | 82.7% / 0.161 | 73.0% / 0.135 | 76.8% / 0.139 | 59.3% / 0.110 |

**Table 5. Within-model alignment: pruned model vs. its own dense model.** Mean over matched layers
(layer i ↔ layer i, all hidden states; for Qwen3 this includes the never-pruned embedding layer, about 1/40 of the mean).
Eval set 0. Random-pruning values are the mean over 3 seeds. Source: `results/pruning_drift.csv` (all 11 models).

| model | method | mkNN 25% | 50% | 75% | 90% | CKA 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| 14B | magnitude | 0.889 | 0.760 | 0.245 | 0.103 | 0.993 | 0.968 | 0.722 | 0.299 |
|  | Wanda-C4 | 0.935 | 0.799 | 0.387 | 0.137 | 0.998 | 0.982 | 0.800 | 0.269 |
|  | random | 0.246 | 0.129 | 0.100 | 0.121 | 0.708 | 0.363 | 0.207 | 0.324 |
| 7B | magnitude | 0.936 | 0.824 | 0.570 | 0.253 | 0.998 | 0.984 | 0.892 | 0.459 |
|  | Wanda-IN | 0.964 | 0.874 | 0.638 | 0.363 | 0.999 | 0.991 | 0.918 | 0.661 |
|  | random | 0.445 | 0.186 | 0.112 | 0.090 | 0.765 | 0.472 | 0.378 | 0.356 |
| 0.6B | magnitude | 0.729 | 0.309 | 0.107 | 0.095 | 0.971 | 0.758 | 0.267 | 0.177 |
|  | Wanda-C4 | 0.859 | 0.524 | 0.148 | 0.140 | 0.993 | 0.853 | 0.278 | 0.366 |
| S | magnitude | 0.725 | 0.382 | 0.145 | 0.100 | 0.962 | 0.752 | 0.364 | 0.343 |
|  | Wanda-IN | 0.819 | 0.500 | 0.149 | 0.045 | 0.988 | 0.851 | 0.387 | 0.109 |

**Figures.** Every pruned model of every size, coloured by size; each pruned Qwen3 vs. dense ViT-7B and each pruned
DINOv3 vs. dense Qwen3-14B (fixed layers, eval set 0). Each figure type comes in two files: unstructured pruning
(`..._{llm,vit}_<metric>.png`) and MLP channel pruning (`..._{llm,vit}_channel_<metric>.png`); panels magnitude /
out-of-sample Wanda (C4 or IN) / random. The CKA versions (`_cka`) follow the mutual k-NN ones below.
- **Sparsity figures** (first four): alignment vs. block-weight sparsity, every config (collapsed ones included).
  One line per pruned size, connecting its configs in order of sparsity, starting from the dense model at sparsity 0.
  The collapse sparsity s½ in Tables C1–C2 is not drawn: it is the midpoint of a sigmoid fitted per size from the
  dense alignment (sparsity 0) to the collapse floor (mean random-pruning score at ≥ 75% block sparsity).
  Where s½ falls outside the sampled sparsities, the tables give it as a bound ("<x"). Source:
  `results/pruning_collapse_{mutual_knn,cka}.csv`.
- **Capability (no figures):** the dense family's alignment is fitted linearly on 1 − WikiText-2 bpb (Qwen3; the
  Huh et al. Fig. 3 relation) or on ImageNet k-NN accuracy (DINOv3), and each pruned config is compared with that
  line at its own capability (finding 10). Configs at sparsity (channel fraction c) 5, 10, 15, 20, 25 and 50%.
  Per-config distance to the line (all configs, `shown` column): `results/pruning_capability_line_{mutual_knn,cka}.csv`.
- **Size figures** (Pareto): **Pareto frontiers** of alignment vs. effective size (parameters, log x), where
  effective size = non-zero parameters used for features (all parameters except `lm_head`, minus pruned weights;
  `results/param_counts.csv`). Panels: magnitude and out-of-sample Wanda (random left out). Black (solid): the dense
  family's frontier (labelled; ViT-H+ drops out because ViT-L, smaller, aligns better). Dashed (gold): the frontier **expanded** by adding that method's pruned configs (all sizes, including the 5–20% runs)
  to the dense models, drawn as the upper envelope of the two smoothed curves (PCHIP in log size); the gold shaded area is
  the gain from pruning. Solid markers: pruned configs on the expanded frontier; faded: pruned configs below it.
  Only configs below 50% sparsity (5–25%) are included. Qwen3 axis and configs cut at 500M effective parameters; DINOv3
  configs below half the smallest dense model omitted. Unstructured pruning only (no Pareto figures for channel
  pruning; its frontier flags are still in the CSV). **"All configs" version:** the same figure with every pruned
  config drawn (all sparsities up to 90% and all sizes, including models whose alignment has collapsed), and the
  expanded frontier taken over all of them.
  Frontier membership: `on_pareto` (pruned only) and `on_pareto_expanded` (with dense) in
  `results/pruning_frontier_{mutual_knn,cka}.csv`.

**Figure S. Alignment vs. sparsity: pruned Qwen3 (top, blue) and pruned DINOv3 (bottom, orange).** Unstructured
pruning, then MLP channel pruning. x = block-weight sparsity (for channel pruning, the fraction of all block weights
removed, not the channel fraction c).

![Sparsity, unstructured, both families](../../figures/pruning_sparsity_combined_mutual_knn.png)

![Sparsity, MLP channel, both families](../../figures/pruning_sparsity_combined_channel_mutual_knn.png)

**Table C1. Collapse sparsity s½ (block-weight sparsity), Qwen3 vs. dense ViT-7B, mutual k-NN.** "<x": collapsed before
the first pruned point x.

| method | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| magnitude | 0.41 | 0.50 | 0.51 | 0.58 | 0.65 |
| Wanda-C4 | 0.56 | 0.58 | 0.62 | 0.68 | 0.73 |
| random | 0.09 | 0.09 | 0.12 | 0.12 | 0.15 |
| channel magnitude | <0.03 | <0.04 | 0.05 | <0.04 | 0.29 |
| channel Wanda-C4 | 0.20 | 0.32 | 0.38 | 0.41 | 0.51 |
| channel random | 0.18 | 0.17 | 0.24 | 0.27 | 0.32 |

**Table C2. Collapse sparsity s½, DINOv3 vs. dense Qwen3-14B, mutual k-NN.**

| method | S | S+ | B | L | H+ | 7B |
|---|---|---|---|---|---|---|
| magnitude | 0.53 | 0.60 | 0.42 | 0.65 | 0.73 | 0.82 |
| Wanda-IN | 0.64 | 0.65 | 0.66 | 0.69 | 0.80 | 0.83 |
| random | 0.07 | 0.12 | 0.12 | 0.15 | 0.20 | 0.25 |
| channel magnitude | 0.07 | 0.12 | 0.06 | 0.15 | 0.32 | 0.26 |
| channel Wanda-IN | 0.28 | 0.34 | 0.22 | 0.27 | 0.50 | 0.48 |
| channel random | 0.15 | 0.25 | 0.24 | 0.26 | 0.44 | 0.49 |

![Qwen3 Pareto, unstructured](../../figures/pruning_frontier_llm_mutual_knn.png)
![Qwen3 Pareto, unstructured, all configs](../../figures/pruning_frontier_llm_all_mutual_knn.png)
![DINOv3 Pareto, unstructured](../../figures/pruning_frontier_vit_mutual_knn.png)
![DINOv3 Pareto, unstructured, all configs](../../figures/pruning_frontier_vit_all_mutual_knn.png)

**The same figures under CKA** (fixed layers, eval set 0; collapse floor and dense references recomputed under CKA).

![Sparsity, unstructured, both families (CKA)](../../figures/pruning_sparsity_combined_cka.png)
![Sparsity, MLP channel, both families (CKA)](../../figures/pruning_sparsity_combined_channel_cka.png)
![Qwen3 Pareto, unstructured (CKA)](../../figures/pruning_frontier_llm_cka.png)
![Qwen3 Pareto, all configs (CKA)](../../figures/pruning_frontier_llm_all_cka.png)
![DINOv3 Pareto, unstructured (CKA)](../../figures/pruning_frontier_vit_cka.png)
![DINOv3 Pareto, all configs (CKA)](../../figures/pruning_frontier_vit_all_cka.png)

**Findings**

1. **Alignment is preserved to 50% sparsity by magnitude and out-of-sample Wanda.**
   |Δ| ≤ 0.009 for Qwen3-14B (magnitude and Wanda-C4; ≤ 0.001 at 5–25%) and ≤ 0.002 for ViT-7B (magnitude and Wanda-IN).
2. **For LLMs, magnitude pruning decouples alignment from language modelling.**
   - Qwen3-14B at 50% magnitude sparsity has perplexity 303, vs. 7.59 for Wanda-C4 at 50%, yet the same alignment:
     magnitude − Wanda-C4 = +0.001 ± 0.002.
   - It also exceeds the dense Qwen3-0.6B (ppl 12.7) by +0.035 ± 0.006 (eval set 0).
   - At 25%, magnitude multiplies perplexity by 7.5× (6.38 → 47.6) with Δ = −0.001.
   - The worst dense model has bpb 0.845 and alignment 0.123. Unstructured pruned models with worse bpb but higher
     alignment: magnitude at 50% for 4B, 8B and 14B, at 20–25% for 1.7B and 14B. For Wanda-C4 only 1.7B at 50% (by
     +0.003) and 0.6B at 15–20% (by +0.001). Channel magnitude goes further (below).
   - The effect holds at k = 5 and k = 20: Qwen3-14B magnitude 50% keeps 1.00 and 0.97 (Wanda-C4: 0.99 and 0.97) of dense alignment (fixed).
3. **At 75%, out-of-sample Wanda beats magnitude in alignment.** Qwen3-14B: Wanda-C4 − magnitude = +0.046 ± 0.003
   (fixed). ViT-7B: Wanda-IN − magnitude = +0.007 ± 0.002 at 75% and +0.009 ± 0.002 at 90%; the gap is smaller
   because magnitude-pruned ViT-7B is still accurate at 75% (73.0% vs. 76.8% ImageNet).
4. **Vision models degrade later than language models.**
   - Fraction of dense alignment kept at 75% (fixed): ViT-7B 0.82 (magnitude) and 0.85 (Wanda-IN); Qwen3-14B 0.22
     (magnitude) and 0.49 (Wanda-C4).
   - Random 25%: ViT-7B keeps 0.57 of its alignment and 59.3% ImageNet; Qwen3-14B collapses (ppl 5.7e3, Δ = −0.128 ± 0.005).
5. **Robustness to pruning grows with ViT size** (Table 4).
   - Magnitude at 50%: ViT-B drops to 19.6% ImageNet accuracy; ViT-L keeps 78.2% and ViT-H+ 82.3%.
   - Magnitude at 75%: accuracy rises from 3.4% (S) to 29.5% (H+).
   - Wanda-IN beats magnitude in ImageNet accuracy at every size at 50% and 75% (ViT-B at 50%: 71.5% vs. 19.6%;
     ViT-H+ at 75%: 56.0% vs. 29.5%), except ViT-7B at 50% (82.7% vs. 82.9%). Its alignment is equal or higher in
     every one of those cells.
   - For pruned ViTs, alignment falls with ImageNet accuracy. No vision analogue of finding 2 is seen.
6. **Collapsed models sit on a floor, and the max score overstates it.**
   - Collapsed Qwen3-14B configs (magnitude 75–90%, Wanda 90%, random 25–90%) score max 0.036–0.059 by falling back to
     hidden states 0–6, but fixed 0.015–0.036.
   - Chance is k/N ≈ 0.010.
   - The embeddings-only baseline (100% pruned: every hidden state is the mean token embedding up to RMSNorm) scores
     0.039 fixed / 0.040 max (Δ = −0.123 ± 0.005). Every collapsed config is at or below it (fixed), so the floor is token
     identity alone; collapsed pruned layers add nothing. It is flat across sizes (0.040–0.045 max, all 5 Qwen3).
   - Under CKA the embeddings-only floor is high: 0.259 fixed / 0.403 max for Qwen3-14B (dense 0.513). CKA differences
     below ≈ 0.26–0.40 therefore say little about anything beyond lexical overlap.
   - The vision counterpart (ViT-7B with every block zeroed: patch embeddings only) is at chance: mutual k-NN 0.011,
     CKA 0.000, 0.1% ImageNet.
7. **Within-model alignment (Table 5) falls well before cross-modal alignment does.** At 50% (mutual k-NN):
   - Qwen3-14B: Wanda-C4 0.80, magnitude 0.76, random 0.13. ViT-7B: magnitude 0.82, random 0.19.
   - CKA is ≥ 0.97 for magnitude and Wanda-C4: CKA is dominated by high-variance directions, which pruning preserves,
     while local neighbourhoods (mutual k-NN) change.
   - Smaller models drift more (Qwen3-0.6B magnitude 50%: 0.31; ViT-S: 0.38).
   - So magnitude-pruned Qwen3-14B changes its own neighbourhoods more than Wanda-C4 (0.76 vs. 0.80) while keeping
     the same cross-modal alignment.
8. **CKA agrees with mutual k-NN on these claims (Tables 1–2).**
   - Magnitude keeps CKA at the dense level to 50% (Qwen3-14B: 0.516 vs. dense 0.513); Wanda-C4 reaches 0.491.
   - Caveat: CKA is not monotone for collapsed models (random Qwen3-14B: 0.185 at 50%, 0.093 at 75%, 0.189 at 90%,
     fixed), so CKA differences between collapsed configs are not meaningful.
9. **Noise.**
   - Δ: bootstrap SE ≤ 0.005 for every config (median 0.002); the largest SEs are for collapsed configs.
   - Random-seed spread (max − min over 3 seeds, fixed): ≤ 0.004 for Qwen3-14B and ViT-7B away from the collapse
     transition, but larger on it: up to 0.023 (Qwen3-14B random 15%), 0.048 (Qwen3-14B channel random c = 0.5) and
     0.034 (ViT-7B random 15%). Seed-means near the transition are correspondingly uncertain.
   - max and fixed differ (by > 0.005) almost only for collapsed models.
10. **At 5–50% sparsity, pruned LLMs sit on or slightly above the dense scaling line; pruned ViTs sit on it**
    (dense linear fit of alignment on 1 − bpb or on ImageNet accuracy; 5, 10, 15, 20, 25 and 50% configs, every method;
    `results/pruning_capability_line_*.csv`).
    - Within the dense capability range (bpb 0.617–0.845), 57/72 pruned Qwen3 configs lie above the dense fit (median
      +0.002; largest: Qwen3-14B magnitude 15% +0.020, Qwen3-8B / 4B magnitude 25% +0.015 / +0.012). Wanda-C4 tracks
      the line (15/23 above, median +0.001). The 5–20% configs alone: 47/60 above, median +0.002, i.e. light pruning
      moves a model along the dense line, slightly above it.
    - Magnitude is above the line in 15/16 in-range configs (median +0.005), and the 25–50% ones lie far to its left:
      Qwen3-14B keeps 0.159 at bpb 1.29 (25%) and 0.158 at 1.90 (50%), i.e. dense-level alignment at 2–3× the dense
      bpb (finding 2).
    - DINOv3: within the dense range (68.7–82.6% ImageNet), 54/100 configs lie above the fit, median +0.001.
      Magnitude and Wanda-IN sit on the line (median +0.002 / +0.001); channel Wanda-IN slightly below
      (8/20, −0.002). Below the dense range the line is an extrapolation (it reaches 0.02 at ≈ 37% accuracy) and the
      low-accuracy configs sit above it. No vision counterpart of finding 2.
    - Collapsed configs (random; channel magnitude for Qwen3) sit above the extended line only because alignment
      bottoms out at the collapse floor (≈ 0.02–0.04; finding 6) while the line goes negative.
    - CKA: within the dense range, Qwen3 62/72 above the line (median +0.014); DINOv3 39/100 (median −0.007), so
      under CKA pruned ViTs fall slightly below the dense line.
11. **The pruned Pareto frontier matches the dense one but does not beat it by more than eval-set noise** (size
    figures). Gap = best pruned alignment at or below each dense model's size − that dense model's alignment, over
    the non-collapsed configs (capability ≥ 0.75 × the weakest dense model), mutual k-NN:

    | method | Qwen3 (0.6B → 14B) | DINOv3 (S → 7B) |
    |---|---|---|
    | magnitude | −0.000 to +0.003 | −0.001 to +0.011 |
    | out-of-sample Wanda (C4 / IN) | −0.000 to +0.001 | −0.000 to +0.010 |
    | random | −0.022 to −0.006 | −0.011 to +0.005 |
    | channel magnitude | none non-collapsed | −0.029 to +0.010 |
    | channel out-of-sample Wanda | −0.006 to +0.001 | −0.007 to +0.007 |
    | channel random | −0.008 to −0.003 | −0.004 to +0.009 |

    - With the 5–20% configs in the grid, every method that is harmless at 5% reaches the dense frontier: a 5%-pruned
      model sits just left of its dense parent at nearly the same alignment. So the frontier gap no longer separates
      methods much; the per-config excess below does.
    - Unstructured magnitude / Wanda: the pruned frontier sits on the dense one (Qwen3 within +0.003, i.e. inside
      eval-set noise, sd ≈ 0.005). Pruning buys the same alignment per parameter as choosing a smaller dense model,
      not more. The large DINOv3 positives (+0.010 to +0.011) are all at ViT-H+, which is off the dense frontier itself (ViT-L,
      smaller, aligns better), so a pruned ViT-7B beats ViT-H+ but not ViT-L.
    - Random pruning stays below the dense frontier for Qwen3 even at 5% (−0.006 to −0.022).
    - CKA: the same picture (gaps within −0.008 to +0.006, except random Qwen3, −0.026 to −0.013, and channel
      magnitude DINOv3, down to −0.024).
    - Per config, against the dense line interpolated log-linearly at the same effective size
      (`results/pruning_frontier_mutual_knn.csv`, `excess`):
    - Qwen3-14B, unstructured, at 76% and 53% of full size (25% / 50% sparsity): magnitude −0.001 / −0.002,
      Wanda-C4 +0.000 / −0.006. Within eval-set noise (sd ≈ 0.005): the pruned 14B aligns
      like a dense model of its size (8B is at 54%), not better.
    - At 29% of full size (75% sparsity; dense 4B is also at 29%), the pruned 14B falls far below dense 4B (0.154):
      Wanda-C4 0.079 (−0.075), magnitude 0.035 (−0.119). Below half size, a smaller dense
      model is better aligned than a heavily pruned large one.
    - Channel pruning is below the dense line at every size (channel Wanda-C4 at 62% of full size: −0.012).
    - ViT-7B: at 75% / 50% of full size, magnitude and Wanda-IN are +0.002 to +0.005 above the line. This
      is partly an artefact: the line between ViT-H+ (13%) and ViT-7B dips because ViT-H+ aligns below ViT-L. At 25%,
      down to −0.015 (magnitude); at 10% (90% sparsity), −0.08 to −0.09.
    - Over all non-collapsed pruned configs inside the dense size range, the same holds: Qwen3 28/91 above the line,
      only one by > 0.005 (max +0.005, Qwen3-4B magnitude 20%); DINOv3 50/142, two by > 0.005 (max +0.005, ViT-7B
      magnitude 50%).
    - **CKA differs:** Qwen3 48/91 above the CKA frontier (21 by > 0.005, max +0.023: Qwen3-8B magnitude 25%);
      DINOv3 90/142 (23 by > 0.005, max +0.019: ViT-L magnitude 50%). Under CKA, pruning at moderate sparsity keeps
      more alignment than shrinking the dense model does. These excesses are single-eval-set values (only Qwen3-14B and
      ViT-7B were pruned on sets 1–2).

12. **When alignment collapses (Tables C1–C2, sparsity figures).**
    - Unstructured, at every size: Wanda > magnitude ≫ random. Qwen3-14B: s½ = 0.73 / 0.65 / 0.15; ViT-7B: 0.83 /
      0.82 / 0.25. Magnitude and Wanda are close for ViT-7B but 0.08 apart
      for Qwen3-14B.
    - Bigger models collapse later. For Qwen3, s½ never decreases with size for magnitude and Wanda
      (e.g. Wanda-C4 0.56 → 0.73, magnitude 0.41 → 0.65). DINOv3 follows this for Wanda-IN (0.64 → 0.83),
      but ViT-B is fragile under magnitude (0.42) and under every channel method (0.06–0.24).
    - Random unstructured pruning collapses early: s½ = 0.09–0.15 for Qwen3 and 0.07–0.25 for DINOv3 (now resolved
      by the 5–20% points), again later for bigger models. Random *channel* pruning lasts longer for Qwen3 (s½ 0.17–0.32):
      removing whole MLP channels at random hurts less than removing random weights everywhere.
    - Channel pruning collapses at 55–70% of the unstructured block sparsity (Qwen3-14B channel Wanda-C4 0.51
      vs. Wanda-C4 0.73; ViT-7B channel Wanda-IN 0.48 vs. Wanda-IN 0.83).
    - Channel magnitude (outgoing-weight norm) is now the worst channel method: Qwen3 collapses before the first pruned point
      (c = 0.05, block ≈ 0.03–0.04) for 0.6B, 1.7B and 8B and at 0.05 for 4B; only Qwen3-14B lasts (0.29). For DINOv3 it collapses at
      0.06–0.32, at or below channel random everywhere.

### Alignment vs. performance as you prune

One panel per model size; x = sparsity (channel fraction c for channel pruning), shared by both curves. Blue (left
axis): alignment with the headline dense partner at the fixed layers, eval set 0. Orange (right axis): performance
degradation, up = worse, as in the other performance plots: ImageNet error (1 − k-NN top-1) for DINOv3; WikiText-2
perplexity (log scale) for Qwen3. Collapse shows as alignment falling while the orange curve rises. Sparsity 0 is
the dense model. Random / channel random: mean over 3 seeds (perplexity: median). `plot_dualaxis.py`.

![Qwen3, unstructured: alignment and perplexity vs. sparsity](../../figures/pruning_dualaxis_llm_mutual_knn.png)
![Qwen3, channel: alignment and perplexity vs. channel fraction](../../figures/pruning_dualaxis_llm_channel_mutual_knn.png)
![DINOv3, unstructured: alignment and ImageNet vs. sparsity](../../figures/pruning_dualaxis_vit_mutual_knn.png)
![DINOv3, channel: alignment and ImageNet vs. channel fraction](../../figures/pruning_dualaxis_vit_channel_mutual_knn.png)

- **DINOv3: alignment and ImageNet accuracy collapse together**, at nearly the same sparsity, for every size and
  method; the two curves almost overlap.
- **Qwen3, magnitude: language modelling breaks first.** Qwen3-14B at 50% has perplexity 303 (dense 6.38) with
  unchanged alignment (0.158 vs. 0.161); alignment only falls at 75% (finding 2).
- **Qwen3, Wanda-C4 and channel pruning: alignment drops first.** E.g. channel Wanda-C4 on Qwen3-0.6B to 4B loses
  alignment steadily from c = 0.05 while perplexity barely moves until c = 0.75.
- **Random pruning:** both collapse at 10–20% sparsity, alignment slightly earlier.
- Caveat: perplexity has no natural "collapsed" level, so where the orange Qwen3 curve appears to fall depends on its
  log axis (it spans 10 to 10¹⁰ because of collapsed configs). ImageNet accuracy (0–100%) does not have this issue.

CKA versions:

![Qwen3, unstructured (CKA)](../../figures/pruning_dualaxis_llm_cka.png)
![Qwen3, channel (CKA)](../../figures/pruning_dualaxis_llm_channel_cka.png)
![DINOv3, unstructured (CKA)](../../figures/pruning_dualaxis_vit_cka.png)
![DINOv3, channel (CKA)](../../figures/pruning_dualaxis_vit_channel_cka.png)

### Alignment vs. perplexity (Qwen3)

Same data as above with sparsity taken out. x = WikiText-2 perplexity (log scale; lower is better). In this and the
next two figures x is performance *degradation* (perplexity, 1 − HellaSwag accuracy, 1 − ImageNet accuracy), so the
dense model is at the left and worse models lie to the right. y = alignment with dense ViT-7B at the fixed layers, eval set 0. One panel
per model size, colour = pruning method. Each line runs from the dense model (star) through 5% → 90% sparsity
(channel fraction c for channel pruning). Random: mean over 3 seeds (of alignment and of log-perplexity).
`plot_ppl_alignment.py`.

![Qwen3, unstructured: alignment vs. perplexity](../../figures/pruning_ppl_alignment_mutual_knn.png)
![Qwen3, MLP channel: alignment vs. perplexity](../../figures/pruning_ppl_alignment_channel_mutual_knn.png)

- **Alignment is not a function of perplexity alone: the pruning method matters.** At the same perplexity, magnitude
  pruning keeps much more alignment than Wanda-C4 or random. Qwen3-14B at perplexity ≈ 300: magnitude 0.158,
  Wanda-C4 and random 0.08–0.09.
- **The gap grows with size.** On Qwen3-0.6B the methods lie close to one curve; on 8B and 14B the magnitude curves
  (blue) run far right before they fall.
- **Channel pruning:** for 14B, channel magnitude again keeps alignment at high perplexity (0.158 → 0.131 while
  perplexity goes 39 → 1,400, c = 0.05–0.25). For smaller models it collapses almost at once: 0.6B, 1.7B and 8B by
  c = 0.05, 4B by c = 0.1. Channel Wanda-C4 loses alignment at low perplexity: on
  Qwen3-0.6B it drops from 0.12 to 0.05 while perplexity is still under 100.
- Every method ends at the same floor (≈ 0.02–0.03) once perplexity passes ≈ 10⁵.

CKA versions:

![Qwen3, unstructured (CKA)](../../figures/pruning_ppl_alignment_cka.png)
![Qwen3, MLP channel (CKA)](../../figures/pruning_ppl_alignment_channel_cka.png)

### Alignment vs. HellaSwag error (Qwen3)

A downstream task in place of perplexity. HellaSwag (sentence completion, 4 choices, chance 25%), zero-shot, on the
full validation set (10,042 items), with lm-evaluation-harness; we report `acc_norm` (length-normalized). Every pruned
Qwen3 config was evaluated (`eval_lm.py`, `results/hellaswag/<model>/<method>.csv`; random: 3 seeds). Same layout as
above: x = HellaSwag error (1 − accuracy; higher = worse, chance 0.75), y = alignment with dense ViT-7B at the fixed layers, eval set 0. `plot_hs_alignment.py`.

![Qwen3, unstructured: alignment vs. HellaSwag](../../figures/pruning_hs_alignment_mutual_knn.png)
![Qwen3, MLP channel: alignment vs. HellaSwag](../../figures/pruning_hs_alignment_channel_mutual_knn.png)

**Table H1. HellaSwag accuracy (acc_norm, %)** at selected sparsities (unstructured) and channel fractions (channel).
All-zero models score 25.9–26.3%.

| model | dense | mag 25% | Wanda 25% | rand 25% | mag 50% | Wanda 50% | rand 50% | ch-mag c=0.1 | ch-Wanda c=0.1 | ch-rand c=0.1 | ch-mag c=0.25 | ch-Wanda c=0.25 | ch-rand c=0.25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 53.8 | 45.6 | 52.4 | 26.1 | 27.8 | 41.6 | 26.4 | 26.6 | 49.9 | 47.5 | 26.1 | 41.9 | 37.7 |
| Qwen3-1.7B | 66.4 | 60.8 | 65.6 | 26.2 | 30.1 | 53.4 | 26.3 | 27.6 | 63.2 | 51.5 | 26.7 | 52.5 | 39.9 |
| Qwen3-4B | 73.8 | 71.2 | 72.8 | 26.2 | 43.7 | 65.4 | 26.6 | 30.4 | 72.3 | 67.2 | 26.2 | 66.6 | 54.9 |
| Qwen3-8B | 78.6 | 76.3 | 77.7 | 26.3 | 57.4 | 70.8 | 26.4 | 39.6 | 77.0 | 72.7 | 27.1 | 71.9 | 59.7 |
| Qwen3-14B | 81.3 | 59.8 | 81.0 | 26.6 | 40.9 | 75.8 | 26.3 | 62.6 | 80.7 | 77.0 | 47.0 | 77.1 | 66.7 |

- **Alignment and HellaSwag fall together.** Across all pruned Qwen3 configs (3 methods × 5 sizes × 8 levels), the
  rank correlation of alignment with HellaSwag is 0.92 (unstructured) and 0.96 (channel), about as tight as with
  perplexity (0.91, 0.92). Every method ends at chance (≈ 26%) with alignment at the floor (≈ 0.02–0.03).
- **As with perplexity, magnitude pruning keeps alignment while the task degrades,** most strongly on Qwen3-14B: at
  50% sparsity it still has 0.158 alignment (dense 0.161) while HellaSwag has dropped from 81.3% to 40.9%; random
  pruning at a similar HellaSwag (44.8%, 15%) is down to 0.094. Channel magnitude on 14B does the same (c = 0.15:
  59.9%, alignment 0.150).
- **Wanda-C4 keeps HellaSwag best** (unstructured 50%: 5.5–8.4 points below dense on 4B–14B, vs. 21–40 for magnitude), and its points stay
  close to the random-pruning curve: it preserves both together rather than one at the other's expense.
- **Exception:** on Qwen3-8B, channel magnitude loses alignment *faster* than HellaSwag (c = 0.1: 39.6%, alignment
  0.052, where channel random at 72.7% keeps 0.150).

CKA versions:

![Qwen3, unstructured (CKA)](../../figures/pruning_hs_alignment_cka.png)
![Qwen3, MLP channel (CKA)](../../figures/pruning_hs_alignment_channel_cka.png)

### Alignment vs. ImageNet error (DINOv3)

The vision counterpart of the figure above. x = ImageNet error (1 − k-NN top-1 accuracy; higher = worse); y = alignment with
dense Qwen3-14B at the fixed layers, eval set 0. One panel per model size, colour = pruning method; each line runs from
the dense model (star) through 5% → 90% sparsity (channel fraction c for channel pruning). Random: mean over 3 seeds.
`plot_acc_alignment.py`.

![DINOv3, unstructured: alignment vs. ImageNet accuracy](../../figures/pruning_acc_alignment_mutual_knn.png)
![DINOv3, MLP channel: alignment vs. ImageNet accuracy](../../figures/pruning_acc_alignment_channel_mutual_knn.png)

- **For vision models, alignment follows accuracy closely, whatever the method.** Over all 390 pruned DINOv3 configs
  (6 sizes, unstructured and channel), alignment and ImageNet accuracy correlate at r = 0.98, and in most panels the
  three methods lie on one curve. This differs from Qwen3, where at the same perplexity magnitude pruning keeps much
  more alignment than the other methods.
- The visible exceptions are on ViT-7B, where unstructured random and channel magnitude sit below the other methods
  at intermediate accuracy (random at 59% accuracy: 0.091; channel magnitude at 50%: 0.068).

CKA versions:

![DINOv3, unstructured (CKA)](../../figures/pruning_acc_alignment_cka.png)
![DINOv3, MLP channel (CKA)](../../figures/pruning_acc_alignment_channel_cka.png)

### Fixed layers vs. max over layers

Every cross-modal score is computed two ways (Setup): **max** over all layer pairs, as in Huh et al., and **fixed** at
the layer pair that is best for the two dense models (chosen on eval set 0). For dense pairs the two are equal by
construction. Tables 1–2 give both, and Table 4 gives max; every other table, figure and finding uses fixed.
Over all 715 pruned configs (pruned model vs. the headline dense partner, eval set 0):

- **Mutual k-NN: max ≈ fixed except for collapsed models.** Median max − fixed is 0.0004 (Qwen3) and 0.0009 (DINOv3).
  The difference exceeds 0.005 in 170 configs and 0.02 in 57, nearly all collapsed (fixed < 0.1). In those, the max
  falls back to early layers: e.g. Qwen3-4B channel magnitude c = 0.10 scores 0.077 at Qwen3 layer 8 but 0.037 at the
  fixed layer 31; ViT-7B channel magnitude c = 0.5 scores 0.098 at ViT layer 29 vs. 0.068 at the fixed layer 36.
  This is why the report uses fixed: the max of a collapsed model measures its shallow, near-embedding layers.
- **Non-collapsed exceptions (mutual k-NN, max − fixed > 0.005):** ViT-H+ channel magnitude c = 0.15 / 0.20 / 0.25
  (max 0.136 / 0.136 / 0.133 vs. fixed 0.130 / 0.121 / 0.106; the best ViT layer moves from 31 to 25–26),
  ViT-7B channel random c = 0.75 (0.119 vs. 0.110) and Qwen3-1.7B channel
  random c = 0.10 (0.110 vs. 0.103). Here pruning moves the best-aligned layer, so fixed understates how much
  alignment the model still has somewhere.
- **CKA: max and fixed differ much more often.** max − fixed > 0.005 in 220 configs, > 0.02 in 155. The largest gaps
  are collapsed configs (ViT-7B random 25%: max 0.386, fixed 0.187; ViT-7B channel magnitude c = 0.5: 0.311 vs. 0.134),
  but non-collapsed ones differ too: ViT-7B random 20% (0.435 vs. 0.341), ViT-H+ channel magnitude c = 0.25 (0.401 vs. 0.326), Qwen3-4B / 8B magnitude 75% (0.406 vs. 0.341;
  0.445 vs. 0.415), Qwen3-14B channel magnitude c = 0.15–0.25 (+0.007) and c = 0.5 (0.375 vs. 0.331).
  Under CKA the best layer pair often moves: for pruned Qwen3 the dense ViT-7B side shifts to its last layer (39 instead
  of 36–37); for pruned DINOv3 the dense Qwen3-14B side shifts earlier (32 instead of 36).
- **The pruning gains discussed in findings 10–11 are fixed-layer gains**, so they are not an artefact of the layer
  search: e.g. Qwen3-14B magnitude CKA 0.516 at 50% is the same at max and fixed (Table 1).

## MLP channel pruning (structured)

Removes a fraction c ∈ {0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 0.9} of each MLP's hidden channels (gate/up rows and
down columns). Scores: magnitude = L2 norm of the channel's outgoing (`down_proj`) weights; Wanda-style
‖X_j‖·‖W_down[:, j]‖₂ (calibrated as above: C4 / ImageNet); or random (3 seeds). Attention is untouched.
Block-weight sparsity = c × MLP share (Qwen3-14B 0.81, ViT-7B 0.60), so c = 0.5 is 0.40 / 0.30 block-weight sparsity.
`ch-zero` removes every MLP (c = 1). Details: `methods/pruning.md`.

**Table 9. Qwen3-14B vs. dense ViT-7B.** Each cell: fixed mutual k-NN / WikiText ppl. Unstructured Wanda-C4 at 50%
(block 0.50): 0.154 / 7.59. Dense: 0.161 / 6.38.

| c (block) | ch-magnitude | ch-Wanda-C4 | ch-random |
|---|---|---|---|
| 0.25 (0.20) | 0.131 / 1400 | 0.155 / 8.09 | 0.135 / 12.4 |
| 0.50 (0.40) | 0.050 / 2.2e4 | 0.148 / 13.7 | 0.062 / 124 |
| 0.75 (0.61) | 0.026 / 2.8e6 | 0.043 / 437 | 0.030 / 1.0e6 |
| 0.90 (0.73) | 0.024 / 6.4e6 | 0.026 / 4175 | 0.029 / 2.3e6 |
| 1 (0.81): ch-zero, all MLPs removed | 0.030 / 9.0e7 (any score) | | |

**Table 10. ViT-7B vs. dense Qwen3-14B.** Each cell: fixed mutual k-NN / ImageNet k-NN. Dense: 0.161 / 82.5%.

| c (block) | ch-magnitude | ch-Wanda-IN | ch-random |
|---|---|---|---|
| 0.25 (0.15) | 0.145 / 81.1% | 0.153 / 82.5% | 0.156 / 82.8% |
| 0.50 (0.30) | 0.068 / 50.5% | 0.134 / 80.7% | 0.148 / 82.2% |
| 0.75 (0.45) | 0.048 / 14.0% | 0.106 / 68.8% | 0.110 / 65.4% |
| 0.90 (0.54) | 0.037 / 6.3% | 0.075 / 24.8% | 0.079 / 26.4% |
| 1 (0.60): ch-zero, all MLPs removed | 0.042 / 6.6% (any score) | | |

ch-random: mean of 3 seeds (ImageNet seed range at c = 0.75: 63.2–69.0%).

**Table 9b. Δ fixed mutual k-NN for channel pruning** (mean of eval sets 0–2 ± bootstrap SE; random seed 0). Qwen3-14B | ViT-7B.

| c | ch-magnitude | ch-Wanda-C4 / -IN | ch-random |
|---|---|---|---|
| 0.25 | −0.031 ± 0.003 \| −0.015 ± 0.002 | −0.004 ± 0.002 \| −0.005 ± 0.002 | −0.030 ± 0.003 \| −0.003 ± 0.002 |
| 0.5 | −0.115 ± 0.005 \| −0.094 ± 0.004 | −0.019 ± 0.003 \| −0.024 ± 0.003 | −0.086 ± 0.004 \| −0.011 ± 0.003 |
| 0.75 | −0.139 ± 0.005 \| −0.116 ± 0.005 | −0.120 ± 0.005 \| −0.057 ± 0.004 | −0.135 ± 0.005 \| −0.058 ± 0.004 |
| 0.9 | −0.140 ± 0.005 \| −0.127 ± 0.005 | −0.139 ± 0.005 \| −0.087 ± 0.004 | −0.136 ± 0.005 \| −0.089 ± 0.005 |
| 1 (ch-zero) | −0.135 ± 0.005 \| −0.119 ± 0.005 |

**Findings**

1. **Per unit of block-weight sparsity, channel pruning costs more alignment than unstructured pruning.**
   Qwen3-14B ch-Wanda-C4 at block 0.40 scores 0.148 (ppl 13.7); unstructured Wanda-C4 at block 0.50 scores 0.154 (ppl 7.59).
   ViT-7B ch-Wanda-IN at block 0.45 scores 0.106 (68.8%); unstructured Wanda-IN at 0.50 scores 0.157 (82.7%).
2. **Removing every MLP puts both models at the collapse floor:** Qwen3-14B 0.030, below embeddings-only (0.039; random unstructured
   0.023–0.032); ViT-7B 0.042 at 6.6% ImageNet. Attention plus embeddings alone carry almost no cross-modal alignment.
3. **Channel magnitude decouples alignment from perplexity even more than unstructured magnitude, but only briefly.**
   Qwen3-14B ch-magnitude keeps 0.158 at c = 0.05 (bpb 1.22) and 0.150 at c = 0.15 (bpb 1.85), above the dense
   Qwen3-0.6B (0.123 at bpb 0.845) with 1.4–2.2× its bpb. At c = 0.25 it is at 0.131 with ppl 1400, below ch-Wanda-C4
   (0.155 at ppl 8.09), and at c = 0.5 it has collapsed (0.050, ppl 2.2e4). Scoring by outgoing weights only is much
   worse than the pre-standardization score (all of the channel's weights: 0.150 / ppl 112 at c = 0.25, 0.104 at 0.5).
4. **For ViT-7B, random channel selection is as good as any score.** ch-random matches or beats ch-Wanda-IN in alignment
   at every c ≥ 0.25 (0.148 vs. 0.134 at c = 0.5) and in accuracy at every c except 0.75 (65.4% vs. 68.8%). ch-magnitude
   is clearly worst (0.068 / 50.5% at c = 0.5), and its CKA collapses earliest (0.134 at c = 0.5 vs. 0.501 for
   ch-Wanda-IN). For ViTs, alignment still tracks ImageNet accuracy across methods.
5. **Small models collapse almost immediately.** Qwen3-0.6B at c = 0.25: ch-magnitude 0.032 (ppl 2.7e5),
   ch-Wanda-C4 0.091 (ppl 26); ViT-S at c = 0.25: 43% ImageNet for the Wanda scores, 2.8% for ch-magnitude.

## Robustness on COCO-5k

Same comparisons on the COCO Karpathy 5k test split (5,000 pairs; Balestriero & LeCun 2026), for all dense models
and every pruned config of Qwen3-14B and ViT-7B. Layers are fixed to the dense best layers chosen on WIT. One eval
set, so no ±. Chance is k/N = 0.002. Dense Qwen3-14B × ViT-7B on COCO: mutual k-NN 0.104 (fixed = max), CKA 0.431 fixed / 0.483 max.

**Table 11. COCO-5k, fixed mutual k-NN** (Δ vs. dense 0.104 in parentheses). Random: mean of 3 seeds.

| pruned | sparsity | magnitude | Wanda-C4 / -IN | random |
|---|---|---|---|---|
| Qwen3-14B | 25% | 0.104 (+0.001) | 0.104 (−0.000) | 0.038 (−0.066) |
|  | 50% | 0.104 (+0.001) | 0.106 (+0.002) | 0.023 (−0.081) |
|  | 75% | 0.044 (−0.060) | 0.082 (−0.022) | 0.017 (−0.087) |
|  | 90% | 0.018 (−0.086) | 0.033 (−0.071) | 0.030 (−0.074) |
| | 100% (embeddings only) | 0.070 (−0.034) | | |
| ViT-7B | 25% | 0.104 (+0.001) | 0.104 (+0.000) | 0.069 (−0.034) |
|  | 50% | 0.105 (+0.001) | 0.106 (+0.003) | 0.015 (−0.088) |
|  | 75% | 0.095 (−0.008) | 0.105 (+0.002) | 0.007 (−0.097) |
|  | 90% | 0.018 (−0.085) | 0.026 (−0.077) | 0.004 (−0.099) |

**Findings**

1. **The main findings replicate on COCO.**
   - Alignment is preserved to 50% by magnitude and Wanda, in both directions (|Δ| ≤ 0.003).
   - Finding 2 holds: Qwen3-14B magnitude − Wanda-C4 at 50% = −0.002 (WIT: +0.001 ± 0.002), at ppl 303 vs. 7.59.
   - Finding 3 holds: at 75%, Wanda-C4 − magnitude = +0.038 for Qwen3-14B (WIT: +0.046) and Wanda-IN − magnitude
     = +0.010 for ViT-7B (WIT: +0.007).
   - Finding 4 holds: ViT-7B keeps alignment longer (Wanda-IN at 75%: Δ = +0.002; Qwen3-14B Wanda-C4: −0.022).
2. **The token-embedding floor is much higher on COCO.** Embeddings-only Qwen3-14B scores 0.070 fixed / 0.085 max,
   0.67 of dense (0.24 on WIT). Short, literal COCO captions are largely matched by which words they contain.
   Collapsed pruned Qwen3-14B (magnitude 75–90%, random) falls *below* this floor (0.017–0.044): its broken layers
   destroy even the lexical signal.
3. **CKA is erratic on COCO.** Pruning raises fixed CKA for ViT-7B at 75% (magnitude 0.496, Wanda-IN 0.509 vs. dense
   0.431), and the dense family is not monotone in LLM size (see the PRH replication). CKA conclusions above rest on WIT only.

## Recovering alignment after pruning (continued pretraining)

**Question.** Can the alignment a model acquires by being trained large be kept at a much smaller parameter count?
Prune Qwen3-1.7B (Wanda-C4) down to Qwen3-0.6B's size, keep the sparsity mask fixed, continue pretraining it with
next-token prediction, and compare with the dense 0.6B trained on exactly the same tokens.

**Setup** (`recover.py`, `prepare_fineweb.py`, `slurm/recover.sbatch`, `plot_recover.py`).
- **Two ways of matching 0.6B's size.** Qwen3-1.7B's embedding table (311M, never pruned) is twice the 0.6B's (156M).
  - *Total-matched* (79.8% sparsity): same total parameters (596M). The pruned 1.7B is then left with 285M
    attention + MLP weights, vs. the 0.6B's 440M.
  - *Prunable-matched* (68.75%): same attention + MLP weights (440M); 751M in total.
- **Data:** FineWeb-Edu (`sample-10BT`, first shard), tokenized with the Qwen3 tokenizer (shared by both sizes); every
  run reads the same 99.9M tokens in the same order.
- **Training:** AdamW, short warmup then constant learning rate, 32 × 2048 = 65k tokens per step, fp32 weights with
  bf16 compute. Masked weights and their gradients are re-zeroed every step. Two learning rates: 1e-4 and 1e-5.
  Runs were trained in stretches (time limits) and resumed from checkpoints with a fresh optimizer state.
- **Controls:** dense Qwen3-0.6B and dense Qwen3-1.7B, trained on the same tokens with the same settings.
- **All eight runs** (4 models × 2 learning rates) are trained to 99.9M tokens and evaluated at 0, 1, 5, 10, 20, 30,
  40, 60, 80M and 99.9M: mutual k-NN and CKA with dense ViT-7B at the fixed layers (eval set 0), WikiText-2
  perplexity, HellaSwag zero-shot (full validation set).
- **Extension to 1B tokens (learning rate 1e-4 only, the better setting for the pruned models):** dense 0.6B and both
  pruned models were resumed from 99.9M on a longer token stream (`data/fineweb_edu_qwen3_1b.u32`, first two shards;
  its first 99.9M tokens are identical to the original file, so no data is repeated) and evaluated at 150, 200, 300,
  400, 500, 700M and 1B. The dense 1.7B was not extended.

![Recovery: alignment and perplexity vs. training tokens](../../figures/recover_mutual_knn.png)

**Table R1. Learning rate 1e-4.** Each cell: fixed mutual k-NN with ViT-7B / WikiText-2 perplexity.

| run | 0 | 1M | 10M | 40M | 100M | HellaSwag 0 → 100M |
|---|---|---|---|---|---|---|
| Dense Qwen3-0.6B (control) | 0.123 / 12.7 | 0.126 / 14.4 | 0.119 / 15.8 | 0.118 / 16.2 | 0.117 / 16.9 | 53.8% → 48.1% |
| Dense Qwen3-1.7B | 0.145 / 9.4 | 0.145 / 10.3 | 0.136 / 11 | 0.138 / 11.6 | 0.137 / 12 | 66.5% → 60.4% |
| 1.7B pruned, total-matched (79.8%) | 0.034 / 2.0e+04 | 0.049 / 124 | 0.087 / 31 | 0.096 / 24.5 | 0.103 / 21.4 | 27.0% → 41.2% |
| 1.7B pruned, prunable-matched (68.75%) | 0.045 / 487 | 0.102 / 24.1 | 0.110 / 17.9 | 0.114 / 16.2 | 0.121 / 15.6 | 29.8% → 50.8% |

**Table R2. Learning rate 1e-5.**

| run | 0 | 1M | 10M | 40M | 100M | HellaSwag 0 → 100M |
|---|---|---|---|---|---|---|
| Dense Qwen3-0.6B (control) | 0.123 / 12.7 | 0.124 / 12.7 | 0.126 / 12.9 | 0.127 / 13.2 | 0.125 / 13.3 | 53.8% → 53.1% |
| Dense Qwen3-1.7B | 0.145 / 9.4 | 0.144 / 9.39 | 0.144 / 9.49 | 0.146 / 9.71 | 0.142 / 9.73 | 66.5% → 65.7% |
| 1.7B pruned, total-matched (79.8%) | 0.034 / 2.0e+04 | 0.035 / 963 | 0.047 / 62.5 | 0.055 / 40.1 | 0.067 / 33.1 | 27.1% → 34.6% |
| 1.7B pruned, prunable-matched (68.75%) | 0.045 / 486 | 0.052 / 87.8 | 0.103 / 20.3 | 0.109 / 17.9 | 0.113 / 16.8 | 29.7% → 48.2% |

**Table R3. Learning rate 1e-4, continued to 1B tokens.** Fixed mutual k-NN / WikiText-2 perplexity; HellaSwag at 1B.

| run | 100M | 200M | 400M | 500M | 700M | 1B | HellaSwag 1B |
|---|---|---|---|---|---|---|---|
| Dense Qwen3-0.6B (control) | 0.117 / 16.9 | 0.117 / 17.0 | 0.117 / 17.8 | 0.116 / 18.4 | 0.114 / 19.3 | 0.115 / 19.3 | 47.3% |
| 1.7B pruned, total-matched (79.8%) | 0.103 / 21.4 | 0.110 / 19.4 | 0.117 / 18.9 | 0.111 / 18.9 | 0.118 / 18.5 | 0.117 / 18.8 | 47.6% |
| 1.7B pruned, prunable-matched (68.75%) | 0.121 / 15.6 | 0.122 / 14.9 | 0.125 / 14.7 | 0.127 / 14.9 | 0.126 / 15.2 | 0.126 / 15.7 | 54.4% |

Reference: original (untrained) dense 0.6B 0.123 / 12.7 / 53.8%; original dense 1.7B 0.145 / 9.4 / 66.5%.

**Findings at 1B tokens (learning rate 1e-4)**

1. **The prunable-matched model reaches, but does not clearly exceed, the original dense 0.6B's alignment.** It climbs
   from 0.121 (100M) to 0.125–0.127 (400M on) and then levels off: 0.126 at 1B vs. 0.123 for the original 0.6B. The
   gap (≈ 0.003) is within the bootstrap noise of a cross-model difference. It stays far below the original 1.7B
   (0.145): ten times more training recovered only ≈ 0.005 of the remaining ≈ 0.024 gap.
2. **It does beat the dense 0.6B given the same training.** At 1B: alignment 0.126 vs. 0.115, perplexity 15.7 vs. 19.3,
   HellaSwag 54.4% vs. 47.3%. Its HellaSwag also passes the original 0.6B (53.8%), though its perplexity does not
   (15.7 vs. 12.7).
3. **Continued training at this learning rate slowly hurts the dense 0.6B.** From 100M to 1B its alignment stays at
   0.115–0.117 (below its original 0.123) and its perplexity rises from 16.9 to 19.3, so part of the pruned model's
   lead over this control is the control getting worse, not the pruned model getting better.
4. **Total-matched catches up with the trained 0.6B but no further.** It rises from 0.103 to ≈ 0.117 by 400M and is
   flat (0.111–0.118) after that; at 1B it matches the trained 0.6B on alignment (0.117 vs. 0.115) and HellaSwag (47.6%
   vs. 47.3%), with perplexity 18.8 vs. 19.3, and stays below the original 0.6B.
5. **Alignment plateaus well before 1B tokens** for all three runs (no gain after ≈ 400–500M), while the pruned
   models' HellaSwag keeps rising slightly. Perplexity rises slightly late in training for all three, which suggests
   the constant 1e-4 learning rate is too high for this long a run without decay.

**Findings (at 100M tokens)**

1. **No pruned model clearly beats the dense 0.6B.** The best run, prunable-matched at learning rate 1e-4, ends at
   0.121, vs. 0.117 for the 0.6B trained the same way and 0.123 for the original 0.6B. Both differences (≈ 0.004)
   are within the bootstrap noise of a cross-model difference. At 1e-5 it ends at 0.113, below the 0.6B control
   (0.125). So the hypothesis (the pruned 1.7B recovers *higher* alignment than the dense 0.6B) is not supported;
   at best the pruned model matches it.
2. **At learning rate 1e-4, the prunable-matched model matches or beats the same-trained 0.6B on every measure**:
   alignment 0.121 vs. 0.117, perplexity 15.6 vs. 16.9, HellaSwag 50.8% vs. 48.1%. But this training also hurts the
   dense 0.6B (perplexity 12.7 → 16.9, HellaSwag 53.8% → 48.1%), and the pruned model does not reach the *original*
   0.6B on perplexity or HellaSwag.
3. **Prunable-matched recovers far better than total-matched.** It starts less damaged (perplexity 487 vs. 2.0e4)
   and reaches in 1M tokens (0.102 at 1e-4) what total-matched reaches only after 60M; total-matched ends at 0.103
   (1e-4) and 0.067 (1e-5). Matching total parameters leaves the pruned 1.7B 35% fewer attention + MLP weights than
   the 0.6B, which is the likely reason.
4. **Alignment recovers fast, then slowly.** Most of the gain comes in the first 1–5M tokens; from 10M to 100M the
   prunable-matched runs gain only ≈ 0.01, while perplexity keeps improving. The exception is total-matched at 1e-5,
   which recovers slowly throughout and was still rising at the end of the data (0.062 → 0.067 from 80M to 100M).
5. **Learning rate.** At 1e-4 the dense controls lose some alignment (0.6B: 0.123 → 0.117; 1.7B: 0.145 → 0.137) and
   perplexity; at 1e-5 they stay put (0.125 and 0.142, perplexity 13.3 and 9.7). The pruned models recover faster at
   1e-4.

## Artifacts

- `results/hellaswag/<model>/<method>.csv` (HellaSwag zero-shot, full validation set), `figures/pruning_hs_alignment[_channel]_{mutual_knn,cka}.{png,pdf}`
- `results/recover/<run>.csv` (evaluations) and `<run>_loss.csv` (training loss), `figures/recover_{mutual_knn,cka}.{png,pdf}`; checkpoints in `checkpoints/recover/` and features in `features_recover/` (scratch)
- `results/pruning_cross_{llm,vit}.csv` (columns `score`, `score_fixed`; rows with `method = wanda` / `ch-wanda` are the removed WIT-calibrated Wanda and are not used), `results/pruning_drift.csv`
- `results/pruning_{set1,set2,coco5k}_{cross_llm,cross_vit,drift}.csv` (Qwen3-14B and ViT-7B only), `results/pruning_{set1,set2,coco5k}_dense.csv`
- `results/pruning[_{set1,set2,coco5k}]_zero_{llm,vit}.csv` (embeddings-only baseline)
- `results/pruning_cross_llm_k{5,20}.csv`
- `results/imagenet/<model>/<method>.csv`
- `figures/pruning_frontier_{llm,vit}[_all]_{mutual_knn,cka}.png`, `figures/pruning_sparsity_combined[_channel]_{mutual_knn,cka}.png` (`plot_pruning_sizes.py`; frontier = Pareto figures)
- `figures/pruning_dualaxis_{llm,vit}[_channel]_{mutual_knn,cka}.png` (`plot_dualaxis.py`)
- `figures/pruning_ppl_alignment[_channel]_{mutual_knn,cka}.png` (`plot_ppl_alignment.py`)
- `results/pruning_capability_line_{mutual_knn,cka}.csv`, `results/pruning_collapse_{mutual_knn,cka}.csv`
- `results/pruning_frontier_{mutual_knn,cka}.csv`, `results/param_counts.csv` (`param_counts.py`)
- Jobs: `slurm/manage.py` (extraction, ImageNet, alignment), `slurm/pruning_extras.sbatch` (dense pairs on sets 1/2/coco5k, embeddings-only, k = 5/20)
