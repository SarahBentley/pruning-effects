# Phase 2: Pruning vs. cross-modal alignment

Does one-shot pruning preserve a model's alignment with the dense model of the other modality?

## Setup

- **Pruning.** One-shot, unstructured; every `nn.Linear` except `lm_head`. Full details in `methods/pruning.md`.
  - **Main methods:**
    - magnitude;
    - **Wanda with out-of-sample calibration:** C4 text for Qwen3 (**Wanda-C4**), ImageNet images for DINOv3 (**Wanda-IN**);
    - random (seeds 0–2).
  - **Separately:** Wanda with *paired, in-distribution* calibration on WIT (**Wanda-WIT**): WIT captions for Qwen3, WIT
    images for DINOv3, from pairs disjoint from the eval set. It is in-distribution for both modalities' alignment eval.
  - Sparsities: 25 / 50 / 75 / 90%. All 11 phase-1 models are pruned.
- **Comparison.** One side is pruned and the other is dense: a pruned Qwen3 vs. a dense DINOv3, and vice versa.
  The headline pairs are Qwen3-14B and DINOv3 ViT-7B. The metric is mutual k-NN (k = 10) and linear CKA on WIT, as in phase 1.
  - **max**: the max over layer pairs (Huh et al.).
  - **fixed**: the score at the layer pair that was best for the two dense models. It can't fall back to shallow layers.
  - **Δ**: fixed(pruned) − fixed(dense), computed on the same eval set. ± is the sd over 3 disjoint 1,024-pair eval sets (n = 3).
    For random pruning, Δ uses seed 0.
- **Competence.** WikiText-2 perplexity for LLMs, ImageNet k-NN top-1 for ViTs, with the phase-1 protocols.

## Results

**Table 1. Pruned Qwen3-14B vs. dense ViT-7B.** Dense: mutual k-NN 0.161, CKA 0.513 (fixed = max), ppl 6.38.
Random-pruning values are the mean over 3 seeds; ppl is their median.

| method | sparsity | mkNN max | mkNN fixed | CKA max | CKA fixed | Δ mkNN fixed | WikiText ppl |
|---|---|---|---|---|---|---|---|
| magnitude | 25% | 0.159 | 0.159 | 0.518 | 0.518 | −0.001 ± 0.001 | 47.6 |
| | 50% | 0.159 | 0.159 | 0.517 | 0.517 | −0.007 ± 0.004 | 303 |
| | 75% | 0.059 | 0.036 | 0.409 | 0.385 | −0.128 ± 0.003 | 1.7e6 |
| | 90% | 0.040 | 0.026 | 0.173 | 0.149 | −0.140 ± 0.005 | 1.2e6 |
| Wanda-C4 | 25% | 0.161 | 0.161 | 0.513 | 0.513 | −0.001 ± 0.002 | 6.47 |
| | 50% | 0.155 | 0.154 | 0.491 | 0.491 | −0.008 ± 0.002 | 7.59 |
| | 75% | 0.080 | 0.079 | 0.333 | 0.333 | −0.084 ± 0.002 | 65.3 |
| | 90% | 0.037 | 0.028 | 0.168 | 0.085 | −0.136 ± 0.003 | 1882 |
| random | 25% | 0.048 | 0.033 | 0.338 | 0.297 | −0.128 ± 0.003 | 5.7e3 |
| | 50% | 0.038 | 0.023 | 0.276 | 0.185 | −0.139 ± 0.003 | 6.6e6 |
| | 75% | 0.037 | 0.025 | 0.178 | 0.092 | −0.140 ± 0.004 | 2.6e5 |
| | 90% | 0.037 | 0.028 | 0.324 | 0.189 | −0.137 ± 0.003 | 3.4e7 |
| embeddings only | 100% | 0.040 | 0.039 | 0.403 | 0.259 | −0.123 ± 0.002 | 1.6e8 |

**Table 2. Pruned ViT-7B vs. dense Qwen3-14B.** Dense: mutual k-NN 0.161, CKA 0.513, ImageNet 82.5%.

| method | sparsity | mkNN max | mkNN fixed | CKA max | CKA fixed | Δ mkNN fixed | ImageNet k-NN |
|---|---|---|---|---|---|---|---|
| magnitude | 25% | 0.161 | 0.161 | 0.512 | 0.512 | +0.001 ± 0.001 | 82.7% |
| | 50% | 0.160 | 0.160 | 0.509 | 0.509 | −0.000 ± 0.001 | 82.9% |
| | 75% | 0.135 | 0.133 | 0.438 | 0.434 | −0.029 ± 0.003 | 73.1% |
| | 90% | 0.059 | 0.053 | 0.183 | 0.178 | −0.110 ± 0.004 | 8.0% |
| Wanda-IN | 25% | 0.160 | 0.160 | 0.513 | 0.513 | +0.001 ± 0.001 | 82.5% |
| | 50% | 0.160 | 0.157 | 0.511 | 0.511 | −0.001 ± 0.003 | 82.7% |
| | 75% | 0.139 | 0.137 | 0.466 | 0.465 | −0.022 ± 0.004 | 76.8% |
| | 90% | 0.066 | 0.061 | 0.266 | 0.231 | −0.101 ± 0.005 | 14.1% |
| random | 25% | 0.110 | 0.091 | 0.386 | 0.187 | −0.072 ± 0.004 | 59.4% |
| | 50% | 0.051 | 0.044 | 0.164 | 0.151 | −0.119 ± 0.003 | 6.0% |
| | 75% | 0.033 | 0.033 | 0.081 | 0.072 | −0.135 ± 0.006 | 1.5% |
| | 90% | 0.028 | 0.027 | 0.076 | 0.070 | −0.141 ± 0.004 | 0.7% |

**Table 3. All Qwen3 sizes at 50% sparsity.** Each cell is fixed mutual k-NN vs. dense ViT-7B / WikiText ppl.

| | dense | magnitude | Wanda-C4 |
|---|---|---|---|
| 0.6B | 0.123 / 12.7 | 0.049 / 1368 | 0.102 / 22.6 |
| 1.7B | 0.145 / 9.40 | 0.089 / 269 | 0.126 / 14.4 |
| 4B | 0.154 / 7.90 | 0.135 / 115 | 0.144 / 10.4 |
| 8B | 0.160 / 7.00 | 0.141 / 29.7 | 0.149 / 8.76 |
| 14B | 0.161 / 6.38 | 0.159 / 303 | 0.154 / 7.59 |

**Table 4. All DINOv3 sizes.** Each cell is ImageNet k-NN top-1 / max mutual k-NN vs. dense Qwen3-14B.

| | dense | mag 50% | Wanda-IN 50% | mag 75% | Wanda-IN 75% | random 25% |
|---|---|---|---|---|---|---|
| S | 68.7% / 0.114 | 36.7% / 0.082 | 53.6% / 0.104 | 3.4% / 0.034 | 5.5% / 0.042 | 2.9% / 0.038 |
| S+ | 71.3% / 0.117 | 49.9% / 0.098 | 60.7% / 0.107 | 3.3% / 0.043 | 9.5% / 0.057 | 5.3% / 0.048 |
| B | 77.0% / 0.139 | 19.6% / 0.054 | 71.4% / 0.121 | 5.7% / 0.048 | 11.7% / 0.062 | 7.2% / 0.052 |
| L | 81.7% / 0.152 | 78.2% / 0.139 | 79.9% / 0.140 | 7.5% / 0.054 | 16.1% / 0.068 | 9.0% / 0.056 |
| H+ | 82.6% / 0.142 | 82.3% / 0.143 | 82.6% / 0.144 | 29.6% / 0.087 | 56.1% / 0.106 | 15.7% / 0.072 |
| 7B | 82.5% / 0.161 | 82.9% / 0.160 | 82.7% / 0.160 | 73.1% / 0.135 | 76.8% / 0.139 | 59.4% / 0.110 |

**Table 5. Within-model alignment: pruned model vs. its own dense model.** Mean over matched layers
(layer i ↔ layer i, all hidden states; for Qwen3 this includes the never-pruned embedding layer, about 1/40 of the mean).
Eval set 0. Random-pruning values are the mean over 3 seeds. Source: `results/phase2_drift.csv` (all 11 models).

| model | method | mkNN 25% | 50% | 75% | 90% | CKA 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-14B | magnitude | 0.889 | 0.760 | 0.245 | 0.103 | 0.993 | 0.968 | 0.722 | 0.300 |
| | Wanda-C4 | 0.935 | 0.799 | 0.387 | 0.137 | 0.998 | 0.982 | 0.800 | 0.269 |
| | random | 0.246 | 0.129 | 0.100 | 0.121 | 0.708 | 0.363 | 0.207 | 0.324 |
| ViT-7B | magnitude | 0.936 | 0.824 | 0.570 | 0.253 | 0.998 | 0.984 | 0.892 | 0.458 |
| | Wanda-IN | 0.964 | 0.874 | 0.638 | 0.363 | 0.999 | 0.991 | 0.918 | 0.661 |
| | random | 0.444 | 0.186 | 0.112 | 0.090 | 0.765 | 0.472 | 0.378 | 0.356 |
| Qwen3-0.6B | magnitude | 0.729 | 0.309 | 0.107 | 0.095 | 0.971 | 0.758 | 0.267 | 0.177 |
| | Wanda-C4 | 0.859 | 0.524 | 0.148 | 0.140 | 0.993 | 0.853 | 0.278 | 0.363 |
| ViT-S | magnitude | 0.726 | 0.381 | 0.145 | 0.100 | 0.962 | 0.752 | 0.364 | 0.343 |
| | Wanda-IN | 0.819 | 0.499 | 0.149 | 0.045 | 0.988 | 0.851 | 0.386 | 0.125 |

**Figures.** Every pruned model of every size, coloured by size; each pruned Qwen3 vs. dense ViT-7B and each pruned
DINOv3 vs. dense Qwen3-14B (fixed layers, eval set 0). Each figure type comes in two files: unstructured pruning
(`..._{llm,vit}_<metric>.png`) and MLP channel pruning (`..._{llm,vit}_channel_<metric>.png`); panels magnitude /
out-of-sample Wanda (C4 or IN) / random. Wanda-WIT (paired) is not drawn (it is covered in its own section below) but
stays in the tables and CSVs. CKA versions alongside (`_cka`).
- **Sparsity figures** (first four): alignment vs. block-weight sparsity, every config (collapsed ones included).
  One line per pruned size, connecting its configs in order of sparsity, starting from the dense model at sparsity 0.
  The collapse sparsity s½ in Tables C1–C2 is not drawn: it is the midpoint of a sigmoid fitted per size from the
  dense alignment (sparsity 0) to the collapse floor (mean random-pruning score at ≥ 75% block sparsity).
  Where s½ falls outside the sampled sparsities, the tables give it as a bound ("<x"). Source:
  `results/phase2_collapse_{mutual_knn,cka}.csv`.
- **Capability figures** (next four): alignment vs. capability (1 − WikiText-2 bpb for Qwen3, ImageNet k-NN for
  DINOv3). Reference on every panel: the dense family (black, the phase-1 scaling result) and a linear fit of dense
  alignment on 1 − bpb (Huh et al.'s Fig. 3 relation) or on accuracy, extended as a dashed line.
  **Only configs at sparsity (channel fraction c for channel pruning) 1, 5, 10, 15, 20, 25 and 50% are shown**, so
  the comparison is at fixed pruning levels rather than a capability cut. The 1–20% points exist so far for Qwen3
  magnitude and Wanda-C4 (low-sparsity sweep; DINOv3 and channel runs pending). Axes span all shown points;
  collapsed configs (random, channel magnitude) stretch the Qwen3 axis to bpb ≈ 7.
  Per-config distance to the line (all configs, `shown` column): `results/phase2_capability_line_{mutual_knn,cka}.csv`.
- **Size figures** (last four): **Pareto frontiers** of alignment vs. effective size (parameters, log x), where
  effective size = non-zero parameters used for features (all parameters except `lm_head`, minus pruned weights;
  `results/param_counts.csv`). Panels: magnitude and out-of-sample Wanda (random left out). Black (solid): the dense
  family's frontier (labelled; ViT-H+ drops out because ViT-L, smaller, aligns better). Dotted (grey
  ): the frontier **expanded** by adding that method's pruned configs (all sizes, including the 1–20% runs)
  to the dense models, drawn as the upper envelope of the two smoothed curves (PCHIP in log size); the shaded area is
  the gain from pruning. Solid markers: pruned configs on the expanded frontier; faded: pruned configs below it.
  Only configs below 50% sparsity (5–25%; channel fraction for channel pruning) are included. Qwen3 axis and configs cut at
  500M effective parameters; DINOv3 configs below half the smallest dense model omitted.
  Frontier membership: `on_pareto` (pruned only) and `on_pareto_expanded` (with dense) in
  `results/phase2_frontier_{mutual_knn,cka}.csv`.

**Figure S. Pruned Qwen3 (top, blue) and pruned DINOv3 (bottom, orange), unstructured pruning.**

![Sparsity, unstructured, both families](../../figures/phase2_sparsity_combined_mutual_knn.png)

![Qwen3 sparsity, unstructured](../../figures/phase2_sparsity_llm_mutual_knn.png)
![Qwen3 sparsity, channel](../../figures/phase2_sparsity_llm_channel_mutual_knn.png)
![DINOv3 sparsity, unstructured](../../figures/phase2_sparsity_vit_mutual_knn.png)
![DINOv3 sparsity, channel](../../figures/phase2_sparsity_vit_channel_mutual_knn.png)

**Table C1. Collapse sparsity s½ (block-weight sparsity), Qwen3 vs. dense ViT-7B, mutual k-NN.** "<x": collapsed before
the first pruned point x.

| method | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| magnitude | 0.41 | 0.50 | 0.53 | 0.58 | 0.65 |
| Wanda-C4 | 0.55 | 0.58 | 0.62 | 0.68 | 0.73 |
| Wanda-WIT (paired) | 0.58 | 0.61 | 0.68 | 0.72 | 0.76 |
| random | <0.25 | <0.25 | <0.25 | <0.25 | <0.25 |
| channel magnitude | <0.15 | <0.19 | 0.25 | 0.25 | 0.42 |
| channel Wanda-C4 | 0.18 | 0.34 | 0.34 | 0.42 | 0.49 |
| channel Wanda-WIT (paired) | 0.35 | 0.43 | 0.57 | 0.60 | 0.69 |
| channel random | 0.18 | 0.19 | 0.24 | 0.28 | 0.32 |

**Table C2. Collapse sparsity s½, DINOv3 vs. dense Qwen3-14B, mutual k-NN.**

| method | S | S+ | B | L | H+ | 7B |
|---|---|---|---|---|---|---|
| magnitude | 0.53 | 0.60 | 0.42 | 0.65 | 0.73 | 0.82 |
| Wanda-IN | 0.64 | 0.65 | 0.66 | 0.68 | 0.80 | 0.83 |
| Wanda-WIT (paired) | 0.62 | 0.66 | 0.66 | 0.68 | 0.81 | 0.84 |
| random | <0.25 | <0.25 | <0.25 | <0.25 | <0.25 | <0.25 |
| channel magnitude | 0.21 | <0.19 | 0.17 | 0.23 | 0.37 | 0.34 |
| channel Wanda-IN | 0.29 | 0.35 | 0.21 | 0.25 | 0.49 | 0.47 |
| channel Wanda-WIT (paired) | 0.29 | 0.42 | 0.22 | 0.26 | 0.55 | 0.49 |
| channel random | <0.17 | 0.25 | 0.23 | 0.25 | 0.43 | 0.49 |

![Qwen3 capability, unstructured](../../figures/phase2_capability_llm_mutual_knn.png)
![Qwen3 capability, channel](../../figures/phase2_capability_llm_channel_mutual_knn.png)
![DINOv3 capability, unstructured](../../figures/phase2_capability_vit_mutual_knn.png)
![DINOv3 capability, channel](../../figures/phase2_capability_vit_channel_mutual_knn.png)
![Qwen3 Pareto, unstructured](../../figures/phase2_frontier_llm_mutual_knn.png)
![Qwen3 Pareto, channel](../../figures/phase2_frontier_llm_channel_mutual_knn.png)
![DINOv3 Pareto, unstructured](../../figures/phase2_frontier_vit_mutual_knn.png)
![DINOv3 Pareto, channel](../../figures/phase2_frontier_vit_channel_mutual_knn.png)

Also: `figures/phase2_retention_sparsity_{llm,vit}_*.png` (alignment retention = pruned / dense vs. block-weight
sparsity).

**Findings**

1. **Alignment is preserved to 50% sparsity by magnitude and out-of-sample Wanda.**
   |Δ| ≤ 0.008 for Qwen3-14B (magnitude and Wanda-C4) and ≤ 0.001 for ViT-7B (magnitude and Wanda-IN).
2. **For LLMs, magnitude pruning decouples alignment from language modelling.**
   - Qwen3-14B at 50% magnitude sparsity has perplexity 303, vs. 7.59 for Wanda-C4 at 50%, yet the same alignment:
     magnitude − Wanda-C4 = +0.001 ± 0.003.
   - It also exceeds the dense Qwen3-0.6B (ppl 12.7) by +0.033 ± 0.004.
   - At 25%, magnitude multiplies perplexity by 7.5× (6.38 → 47.6) with Δ = −0.001.
   - The worst dense model has bpb 0.845 and alignment 0.123. Pruned models with worse bpb but higher alignment:
     magnitude at 50% for 4B, 8B and 14B, and magnitude at 25% for 14B. The only Wanda-C4 point is 1.7B at 50%, and only by +0.003.
   - The effect holds at k = 5 and k = 20: Qwen3-14B magnitude 50% keeps 0.98 and 0.97 of dense alignment (fixed).
3. **At 75%, out-of-sample Wanda beats magnitude in alignment.** Qwen3-14B: Wanda-C4 − magnitude = +0.044 ± 0.001
   (fixed). ViT-7B: Wanda-IN − magnitude = +0.007 ± 0.003 at 75% and +0.009 ± 0.002 at 90%; the gap is smaller
   because magnitude-pruned ViT-7B is still accurate at 75% (73.1% vs. 76.8% ImageNet).
4. **Vision models degrade later than language models.**
   - Fraction of dense alignment kept at 75% (fixed): ViT-7B 0.83 (magnitude) and 0.85 (Wanda-IN); Qwen3-14B 0.22
     (magnitude) and 0.49 (Wanda-C4).
   - Random 25%: ViT-7B keeps 0.57 of its alignment and 59.4% ImageNet; Qwen3-14B collapses (ppl 5.7e3, Δ = −0.128).
5. **Robustness to pruning grows with ViT size** (Table 4).
   - Magnitude at 50%: ViT-B drops to 19.6% ImageNet accuracy; ViT-L keeps 78.2% and ViT-H+ 82.3%.
   - Magnitude at 75%: accuracy rises from 3.4% (S) to 29.6% (H+).
   - Wanda-IN beats magnitude in ImageNet accuracy at every size, at 50% and 75% (ViT-B at 50%: 71.4% vs. 19.6%;
     ViT-H+ at 75%: 56.1% vs. 29.6%), and its alignment is equal or higher in every one of those cells.
   - For pruned ViTs, alignment falls with ImageNet accuracy. No vision analogue of finding 2 is seen.
6. **Collapsed models sit on a floor, and the max score overstates it.**
   - Collapsed Qwen3-14B configs score max 0.037–0.059 by falling back to hidden states 0–6, but fixed 0.023–0.036.
   - Chance is k/N ≈ 0.010.
   - The embeddings-only baseline (100% pruned: every hidden state is the mean token embedding up to RMSNorm) scores
     0.039 fixed / 0.040 max (Δ = −0.123 ± 0.002). Every collapsed config is at or below it (fixed), so the floor is token
     identity alone; collapsed pruned layers add nothing. It is flat across sizes (0.040–0.045 max, all 5 Qwen3).
   - Under CKA the embeddings-only floor is high: 0.259 fixed / 0.403 max for Qwen3-14B (dense 0.513). CKA differences
     below ≈ 0.26–0.40 therefore say little about anything beyond lexical overlap.
7. **Within-model alignment (Table 5) falls well before cross-modal alignment does.** At 50% (mutual k-NN):
   - Qwen3-14B: Wanda-C4 0.80, magnitude 0.76, random 0.13. ViT-7B: magnitude 0.82, random 0.19.
   - CKA is ≥ 0.97 for magnitude and Wanda-C4: CKA is dominated by high-variance directions, which pruning preserves,
     while local neighbourhoods (mutual k-NN) change.
   - Smaller models drift more (Qwen3-0.6B magnitude 50%: 0.31; ViT-S: 0.38).
   - So magnitude-pruned Qwen3-14B changes its own neighbourhoods more than Wanda-C4 (0.76 vs. 0.80) while keeping
     the same cross-modal alignment.
8. **CKA agrees with mutual k-NN on these claims (Tables 1–2).**
   - Magnitude keeps CKA at the dense level to 50% (Qwen3-14B: 0.517 vs. dense 0.513); Wanda-C4 reaches 0.491.
   - Caveat: CKA is not monotone for collapsed models (random Qwen3-14B: 0.185 at 50%, 0.092 at 75%, 0.189 at 90%,
     fixed), so CKA differences between collapsed configs are not meaningful.
9. **Noise.**
   - Δ: sd over eval sets ≤ 0.006 for every unstructured config and ≤ 0.007 for every channel config.
   - Random-seed spread (max − min over 3 seeds): ≤ 0.004 for LLMs, ≤ 0.011 for ViTs.
   - max and fixed differ only for collapsed models.
10. **At 1–50% sparsity, pruned LLMs sit on or above the dense scaling line; pruned ViTs sit on it** (capability
    figures; 1, 5, 10, 15, 20, 25 and 50% configs; 1–20% so far only for Qwen3 magnitude and Wanda-C4).
    - Within the dense capability range (bpb 0.617–0.845), 44/55 pruned Qwen3 configs lie above the dense fit (median
      +0.002; largest: Qwen3-8B channel Wanda-WIT 25% +0.030, Qwen3-14B channel Wanda-WIT 25% +0.018, Qwen3-8B / 4B
      magnitude 25% +0.014 / +0.013). Wanda-C4 tracks the line (16/24 above, median +0.001). The 1–20% configs
      alone: 26/34 above, median +0.002, i.e. light pruning moves a model along the dense line, slightly above it.
    - Magnitude is above the line in 17/19 configs (median +0.003) and the 25–50% ones lie far to its left: Qwen3-14B
      keeps 0.159 at bpb 1.29 (25%) and 1.90 (50%), i.e. dense-level alignment at 2–3× the dense bpb (finding 2).
      Channel Wanda-WIT is above in every config (e.g. Qwen3-14B at c = 0.5: 0.157 at bpb 0.97, vs. dense Qwen3-0.6B
      0.123 at bpb 0.845).
    - DINOv3: within the dense range (68.7–82.6% ImageNet), 16/31 configs lie above the fit, median +0.001.
      Magnitude, Wanda-IN and Wanda-WIT sit on the line (median +0.001 to +0.003). Below the dense range the line is an
      extrapolation (it reaches 0.02 at ≈ 37% accuracy) and the low-accuracy channel configs sit above it.
      No vision counterpart of finding 2.
    - Collapsed 25–50% configs (random; channel magnitude for Qwen3) sit above the extended line only because alignment
      bottoms out at the collapse floor (≈ 0.02–0.04; finding 6) while the line goes negative.
    - CKA: within the dense range, Qwen3 44/55 above the line (median +0.006); DINOv3 17/31 (+0.002).
11. **The pruned Pareto frontier matches the dense one for unstructured pruning but never beats it; for channel
    pruning it lies below** (size figures). Gap = best pruned alignment at or below each dense model's size − that
    dense model's alignment (mutual k-NN):

    | method | Qwen3 (0.6B → 14B) | DINOv3 (S → 7B) |
    |---|---|---|
    | magnitude | +0.000 to +0.003 | −0.004 to +0.010 |
    | out-of-sample Wanda (C4 / IN) | +0.000 to +0.001 | −0.003 to +0.009 |
    | Wanda-WIT (paired) | −0.002 to −0.001 | −0.003 to +0.010 |
    | random | −0.13 to −0.09 | −0.10 to −0.07 |
    | channel magnitude | −0.076 to −0.011 | −0.055 to −0.002 |
    | channel out-of-sample Wanda | −0.036 to −0.005 | −0.040 to −0.007 |
    | channel Wanda-WIT (paired) | −0.024 to +0.000 | −0.031 to +0.006 |
    | channel random | −0.054 to −0.026 | −0.053 to −0.004 |

    - Unstructured magnitude / Wanda: the pruned frontier sits on the dense one (Qwen3 within +0.003, i.e. inside
      eval-set noise, sd ≈ 0.005). Pruning buys the same alignment per parameter as choosing a smaller dense model,
      not more. The DINOv3 positives (up to +0.010) are all at ViT-H+, which is off the dense frontier itself (ViT-L,
      smaller, aligns better), so a pruned ViT-7B beats ViT-H+ but not ViT-L.
    - Channel pruning's frontier is below the dense one at almost every size; its best points are lightly pruned
      large models (c = 0.25), and below ~25% of full size it falls 0.02–0.08 behind.
    - CKA: the same picture, except Qwen3 magnitude, whose frontier is above the dense one at 4B–14B (+0.005 /
      +0.021 / +0.005); unstructured Wanda and DINOv3 stay within ±0.005.
    - Per config, against the dense line interpolated log-linearly at the same effective size
      (`results/phase2_frontier_mutual_knn.csv`, `excess`):
    - Qwen3-14B, unstructured, at 76% and 53% of full size (25% / 50% sparsity): magnitude −0.002 / −0.001,
      Wanda-C4 +0.000 / −0.006, Wanda-WIT −0.001 / −0.004. Within eval-set noise (sd ≈ 0.005): the pruned 14B aligns
      like a dense model of its size (8B is at 54%), not better.
    - At 29% of full size (75% sparsity; dense 4B is also at 29%), the pruned 14B falls far below dense 4B (0.154):
      Wanda-WIT 0.099 (−0.056), Wanda-C4 0.079 (−0.075), magnitude 0.036 (−0.118). Below half size, a smaller dense
      model is better aligned than a heavily pruned large one.
    - Channel pruning is below the dense line at every size; closest is channel Wanda-WIT (−0.000 / −0.003 at 81% /
      62% of full size); channel Wanda-C4 at 62%: −0.019.
    - ViT-7B: at 75% / 50% of full size, magnitude, Wanda-IN and Wanda-WIT are +0.002 to +0.007 above the line. This
      is partly an artefact: the line between ViT-H+ (13%) and ViT-7B dips because ViT-H+ aligns below ViT-L. At 25%,
      −0.004 (Wanda-WIT) to −0.015 (magnitude); at 10% (90% sparsity), −0.08 to −0.09.
    - Over all pruned sizes (non-collapsed configs inside the dense size range), the same holds: Qwen3 11/35 above the
      line, all by ≤ 0.0047; DINOv3 17/55, max +0.0065.
    - **CKA differs:** Qwen3 21/35 above the CKA frontier (14 by > 0.005, max +0.023: Qwen3-8B magnitude 25%);
      DINOv3 33/55 (24 by > 0.005, max +0.019: ViT-L magnitude 50%). Under CKA, pruning at moderate sparsity keeps
      more alignment than shrinking the dense model does. These excesses are single-eval-set values (only Qwen3-14B and
      ViT-7B were pruned on sets 1–2).

12. **When alignment collapses (Tables C1–C2, sparsity figures).**
    - Unstructured, at every size: Wanda-WIT ≈ out-of-sample Wanda > magnitude ≫ random. Qwen3-14B: s½ = 0.76 /
      0.73 / 0.65 / < 0.25; ViT-7B: 0.84 / 0.83 / 0.82 / < 0.25. Magnitude and Wanda are close for ViT-7B but 0.08 apart
      for Qwen3-14B.
    - Bigger models collapse later. For Qwen3, s½ never decreases with size, for any method (e.g. Wanda-C4 0.55 → 0.73,
      magnitude 0.41 → 0.65). DINOv3 follows this for Wanda-IN / Wanda-WIT (0.64 → 0.84), but ViT-B is fragile under
      magnitude (0.41) and ViT-B / L under channel pruning (0.17–0.26).
    - Channel pruning collapses at 55–70% of the unstructured block sparsity (Qwen3-14B channel Wanda-C4 0.49
      vs. Wanda-C4 0.73; ViT-7B channel Wanda-IN 0.47 vs. Wanda-IN 0.83).
    - Random unstructured pruning collapses Qwen3 before 25% (s½ unresolved), while random *channel* pruning lasts
      longer (s½ 0.18–0.32): removing whole MLP channels at random hurts less than removing random weights everywhere.
    - The Qwen3 low-sparsity points (1–20%, magnitude / Wanda-C4) stay within ≈ 0.01 of dense (Qwen3-1.7B magnitude: 0.145 → 0.136 at 25%) and leave Table C1
      unchanged; the DINOv3 and channel low-sparsity runs are still pending.

## Wanda with paired in-distribution calibration (WIT)

Wanda-WIT calibrates both modalities on the same distribution as the alignment eval: 128 WIT pairs disjoint from the
eval pairs (captions → Qwen3, images → DINOv3). It is compared below with the out-of-sample calibrations used above.

**Table 6. Qwen3-14B vs. dense ViT-7B: Wanda-WIT vs. Wanda-C4** (fixed mutual k-NN / fixed CKA / WikiText ppl).

| sparsity | Wanda-WIT | Wanda-C4 | WIT − C4, mkNN fixed (paired, n = 3) |
|---|---|---|---|
| 25% | 0.160 / 0.512 / 6.50 | 0.161 / 0.513 / 6.47 | −0.001 ± 0.001 |
| 50% | 0.156 / 0.494 / 8.07 | 0.154 / 0.491 / 7.59 | +0.002 ± 0.001 |
| 75% | 0.099 / 0.364 / 133 | 0.079 / 0.333 / 65.3 | +0.019 ± 0.001 |
| 90% | 0.028 / 0.076 / 1998 | 0.028 / 0.085 / 1882 | +0.001 ± 0.001 |

**Table 7. ViT-7B vs. dense Qwen3-14B: Wanda-WIT vs. Wanda-IN** (fixed mutual k-NN / fixed CKA / ImageNet k-NN).

| sparsity | Wanda-WIT | Wanda-IN | WIT − IN, mkNN fixed (paired, n = 3) |
|---|---|---|---|
| 25% | 0.161 / 0.513 / 82.5% | 0.160 / 0.513 / 82.5% | +0.000 ± 0.001 |
| 50% | 0.161 / 0.510 / 82.9% | 0.157 / 0.511 / 82.7% | +0.002 ± 0.002 |
| 75% | 0.144 / 0.424 / 72.5% | 0.137 / 0.465 / 76.8% | +0.006 ± 0.001 |
| 90% | 0.060 / 0.230 / 13.9% | 0.061 / 0.231 / 14.1% | −0.001 ± 0.001 |

**Table 8. Wanda-WIT across sizes.** Qwen3 at 50%: fixed mutual k-NN vs. dense ViT-7B / ppl.
DINOv3: ImageNet k-NN / max mutual k-NN vs. dense Qwen3-14B.

| Qwen3 | 50% | | DINOv3 | 50% | 75% |
|---|---|---|---|---|---|
| 0.6B | 0.106 / 26.0 | | S | 53.2% / 0.101 | 5.2% / 0.044 |
| 1.7B | 0.127 / 15.5 | | S+ | 60.2% / 0.110 | 9.1% / 0.056 |
| 4B | 0.147 / 11.2 | | B | 70.2% / 0.131 | 11.6% / 0.062 |
| 8B | 0.152 / 9.48 | | L | 78.9% / 0.143 | 16.8% / 0.066 |
| 14B | 0.156 / 8.07 | | H+ | 82.5% / 0.150 | 50.6% / 0.110 |
| | | | 7B | 82.9% / 0.162 | 72.5% / 0.146 |

Within-model alignment for Wanda-WIT (mutual k-NN at 25/50/75/90%): Qwen3-14B 0.942 / 0.829 / 0.467 / 0.145;
ViT-7B 0.966 / 0.879 / 0.640 / 0.364.

**Findings**

1. **For language models, in-distribution calibration buys alignment and costs perplexity, but only at 75%.**
   - At 75%, Qwen3-14B Wanda-WIT aligns better than Wanda-C4 (+0.019 ± 0.001; CKA 0.364 vs. 0.333) while its perplexity
     is 2× worse (133 vs. 65).
   - At 25% and 50% the two calibrations agree within 0.002.
2. **Wanda-WIT beats magnitude in ImageNet accuracy at every DINOv3 size from S to H+, at 50% and 75%** (Table 8 vs.
   Table 4). Example: ViT-B at 50%: 70.2% vs. 19.6%. ViT-7B is the exception: tied at 50% (82.9%) and slightly below
   magnitude at 75% (72.5% vs. 73.1%).
3. **Vision shows a smaller version of finding 1.**
   - ViT-7B at 75%: Wanda-WIT − Wanda-IN = +0.006 ± 0.001 in mutual k-NN, while ImageNet accuracy is 4.3 pt lower
     (72.5% vs. 76.8%). CKA goes the other way (0.424 vs. 0.465).
   - Wanda-WIT ViT-7B at 75% also aligns better than magnitude (0.144 vs. 0.133 fixed) at slightly lower accuracy.
     This is the only vision case where alignment and accuracy move in opposite directions; the gap is 0.011.
   - Across sizes (Table 8 vs. Table 4), WIT gives higher max mutual k-NN at 50% for S+, B, L, H+, 7B (by 0.002–0.010).
     ImageNet calibration gives higher accuracy in 10 of 12 cells, mostly by ≤ 1.2 pt. Largest: ViT-H+ at 75% (56.1% vs.
     50.6%) and ViT-7B at 75% (76.8% vs. 72.5%). Exceptions: ViT-L at 75% (16.1% vs. 16.8%) and ViT-7B at 50%
     (82.7% vs. 82.9%).

## MLP channel pruning (structured)

Removes a fraction c ∈ {0.25, 0.5, 0.75, 0.9} of each MLP's hidden channels (gate/up rows and down columns), scored
by magnitude, by Wanda-style ‖X_j‖·Σ|W_down[:, j]| (calibrated as above: C4 / ImageNet / paired WIT), or at random
(3 seeds). Attention is untouched. Block-weight sparsity = c × MLP share (Qwen3-14B 0.81, ViT-7B 0.60), so
c = 0.5 is 0.405 / 0.30 block-weight sparsity. `ch-zero` removes every MLP (c = 1). Details: `methods/pruning.md`.

**Table 9. Qwen3-14B vs. dense ViT-7B.** Each cell: fixed mutual k-NN / WikiText ppl. Unstructured Wanda-C4 at 50%
(block 0.50): 0.154 / 7.59. Dense: 0.161 / 6.38.

| c (block) | ch-magnitude | ch-Wanda-C4 | ch-random | ch-Wanda-WIT (paired) |
|---|---|---|---|---|
| 0.25 (0.20) | 0.150 / 112 | 0.156 / 8.12 | 0.135 / 12.4 | 0.160 / 9.38 |
| 0.50 (0.41) | 0.104 / 898 | 0.142 / 14.4 | 0.062 / 124 | 0.157 / 18.2 |
| 0.75 (0.61) | 0.028 / 5.7e4 | 0.040 / 796 | 0.030 / 1.0e6 | 0.130 / 87.3 |
| 0.90 (0.73) | 0.024 / 2.5e5 | 0.025 / 3888 | 0.029 / 2.2e6 | 0.075 / 1504 |
| 1 (0.81): ch-zero, all MLPs removed | 0.030 / 9.0e7 (any score) | | | |

**Table 10. ViT-7B vs. dense Qwen3-14B.** Each cell: fixed mutual k-NN / ImageNet k-NN. Dense: 0.161 / 82.5%.

| c (block) | ch-magnitude | ch-Wanda-IN | ch-random | ch-Wanda-WIT (paired) |
|---|---|---|---|---|
| 0.25 (0.15) | 0.159 / 81.5% | 0.154 / 82.4% | 0.156 / 82.7% | 0.158 / 82.4% |
| 0.50 (0.30) | 0.110 / 72.5% | 0.134 / 80.4% | 0.148 / 82.2% | 0.134 / 74.2% |
| 0.75 (0.45) | 0.056 / 21.5% | 0.104 / 67.8% | 0.111 / 65.3% | 0.109 / 45.6% |
| 0.90 (0.54) | 0.038 / 7.3% | 0.072 / 23.3% | 0.080 / 26.5% | 0.081 / 20.8% |
| 1 (0.60): ch-zero, all MLPs removed | 0.043 / 6.5% (any score) | | | |

ch-random: mean of 3 seeds (ImageNet seed range at c = 0.75: 63.1–69.1%).

**Table 9b. Δ fixed mutual k-NN for channel pruning** (sets 0–2, n = 3; random seed 0). Qwen3-14B | ViT-7B.

| c | ch-magnitude | ch-Wanda-C4 / -IN | ch-random | ch-Wanda-WIT |
|---|---|---|---|---|
| 0.25 | −0.014 ± 0.003 \| −0.004 ± 0.002 | −0.004 ± 0.001 \| −0.005 ± 0.002 | −0.030 ± 0.005 \| −0.003 ± 0.001 | −0.002 ± 0.002 \| −0.002 ± 0.001 |
| 0.50 | −0.060 ± 0.005 \| −0.050 ± 0.001 | −0.023 ± 0.004 \| −0.025 ± 0.004 | −0.085 ± 0.007 \| −0.011 ± 0.003 | −0.005 ± 0.004 \| −0.028 ± 0.003 |
| 0.75 | −0.138 ± 0.005 \| −0.109 ± 0.004 | −0.123 ± 0.003 \| −0.058 ± 0.002 | −0.135 ± 0.005 \| −0.057 ± 0.004 | −0.031 ± 0.002 \| −0.052 ± 0.003 |
| 0.90 | −0.141 ± 0.003 \| −0.125 ± 0.002 | −0.139 ± 0.002 \| −0.089 ± 0.005 | −0.136 ± 0.005 \| −0.088 ± 0.004 | −0.090 ± 0.006 \| −0.081 ± 0.004 |
| 1 (ch-zero) | −0.135 ± 0.004 \| −0.119 ± 0.002 | | | |

**Findings**

1. **Per unit of block-weight sparsity, channel pruning costs more alignment than unstructured pruning.**
   Qwen3-14B ch-Wanda-C4 at block 0.41 scores 0.142 (ppl 14.4); unstructured Wanda-C4 at block 0.50 scores 0.154 (ppl 7.59).
   ViT-7B ch-Wanda-IN at block 0.45 scores 0.104 (67.8%); unstructured Wanda-IN at 0.50 scores 0.157 (82.7%).
2. **Removing every MLP puts both models at the collapse floor:** Qwen3-14B 0.030, below embeddings-only (0.039; random unstructured
   0.023–0.033); ViT-7B 0.043 at 6.5% ImageNet. Attention plus embeddings alone carry almost no cross-modal alignment.
3. **Calibration distribution matters much more for channel pruning than for unstructured pruning, for LLMs.**
   Qwen3-14B at c = 0.75: ch-Wanda-WIT 0.130 (ppl 87) vs. ch-Wanda-C4 0.040 (ppl 796). Here WIT calibration is better on
   *both* alignment and perplexity, unlike the unstructured case (Table 6). At c = 0.5 the unstructured pattern
   returns: WIT aligns better (0.157 vs. 0.142) at higher ppl (18.2 vs. 14.4).
4. **Magnitude decoupling (finding 2 above) is weaker under channel pruning.** ch-magnitude Qwen3-14B at c = 0.25 has
   ppl 112 and 0.150 alignment, below ch-Wanda-C4 (0.156 at ppl 8.12); at c = 0.5 it falls to 0.104.
5. **For ViT-7B, random channel selection is as good as any score.** ch-random matches or beats ch-Wanda-IN in alignment
   at every c (0.148 vs. 0.134 at c = 0.5) and in accuracy at every c except 0.75 (65.3% vs. 67.8%). ch-magnitude is clearly worst
   (0.110 / 72.5% at c = 0.5), and its CKA collapses earliest (0.213 at c = 0.5 vs. 0.499 for ch-Wanda-IN).
   For ViTs, alignment still tracks ImageNet accuracy across methods.
6. **Small models collapse almost immediately.** Qwen3-0.6B at c = 0.25: ch-magnitude 0.068 (ppl 8.6e4),
   ch-Wanda-C4 0.087 (ppl 26); ViT-S at c = 0.25: 35–44% ImageNet for the scored methods.

## Robustness on COCO-5k

Same comparisons on the COCO Karpathy 5k test split (5,000 pairs; Balestriero & LeCun 2026), for all dense models,
pruned Qwen3-14B (magnitude, Wanda-WIT, Wanda-C4, random, embeddings-only) and pruned ViT-7B (magnitude, Wanda-WIT,
Wanda-IN, random). Layers are fixed to the dense best layers chosen on WIT. One eval set, so no ±. Chance is
k/N = 0.002. Dense Qwen3-14B × ViT-7B on COCO: mutual k-NN 0.104 (fixed = max), CKA 0.431 fixed / 0.483 max.

**Table 11. COCO-5k, fixed mutual k-NN** (Δ vs. dense 0.104 in parentheses). Random: mean of 3 seeds.

| pruned | sparsity | magnitude | Wanda-C4 / -IN | random | Wanda-WIT (paired) |
|---|---|---|---|---|---|
| Qwen3-14B | 25% | 0.104 (+0.001) | 0.104 (+0.000) | 0.038 (−0.066) | 0.103 (−0.001) |
| | 50% | 0.104 (+0.001) | 0.106 (+0.002) | 0.023 (−0.081) | 0.106 (+0.002) |
| | 75% | 0.044 (−0.060) | 0.082 (−0.021) | 0.017 (−0.087) | 0.086 (−0.018) |
| | 90% | 0.018 (−0.086) | 0.033 (−0.071) | 0.030 (−0.074) | 0.034 (−0.070) |
| | 100% (embeddings only) | 0.070 (−0.034) | | | |
| ViT-7B | 25% | 0.104 (+0.001) | 0.104 (+0.000) | 0.069 (−0.034) | 0.104 (+0.001) |
| | 50% | 0.105 (+0.001) | 0.106 (+0.002) | 0.016 (−0.088) | 0.106 (+0.002) |
| | 75% | 0.095 (−0.009) | 0.106 (+0.002) | 0.007 (−0.097) | 0.100 (−0.003) |
| | 90% | 0.018 (−0.085) | 0.026 (−0.077) | 0.005 (−0.099) | 0.026 (−0.078) |

**Findings**

1. **The main findings replicate on COCO.**
   - Alignment is preserved to 50% by magnitude and every Wanda variant, in both directions (|Δ| ≤ 0.002).
   - Finding 2 holds: Qwen3-14B magnitude − Wanda-C4 at 50% = −0.002 (WIT: +0.001 ± 0.003), at ppl 303 vs. 7.59.
   - Finding 3 holds: at 75%, Wanda-C4 − magnitude = +0.038 for Qwen3-14B (WIT: +0.044) and Wanda-IN − magnitude
     = +0.011 for ViT-7B (WIT: +0.007).
   - Finding 4 holds: ViT-7B keeps alignment longer (Wanda-IN at 75%: Δ = +0.002; Qwen3-14B Wanda-C4: −0.021).
2. **Wanda-WIT's advantage is specific to WIT.** At 75% on COCO: Qwen3-14B WIT − C4 = +0.003 (WIT: +0.019 ± 0.001);
   ViT-7B WIT − IN = −0.005 (WIT: +0.006 ± 0.001). Paired in-distribution calibration helps only on its own distribution.
3. **The token-embedding floor is much higher on COCO.** Embeddings-only Qwen3-14B scores 0.070 fixed / 0.085 max,
   0.68 of dense (0.24 on WIT). Short, literal COCO captions are largely matched by which words they contain.
   Collapsed pruned Qwen3-14B (random, 75–90%) falls *below* this floor (0.017–0.044): its broken layers destroy even the
   lexical signal.
4. **CKA is erratic on COCO.** Pruning raises fixed CKA for ViT-7B at 75% (magnitude 0.496, Wanda-IN 0.509 vs. dense
   0.431), and the dense family is not monotone in LLM size (Phase 1). CKA conclusions above rest on WIT only.

## Artifacts

- `results/phase2_cross_{llm,vit}.csv` (columns `score`, `score_fixed`; Wanda-WIT is `method = wanda`)
- `results/phase2_drift.csv`
- `results/phase2_cross_{llm,vit}_k{5,20}.csv`
- `results/evalsets/set{1,2}_cross_{llm,vit}.csv`
- `results/evalsets/setcoco5k_cross_{llm,vit}.csv`, `results/zero/setcoco5k_llm.csv`
- `results/imagenet/<model>/<method>.csv`
- `figures/phase2_{curve,sparsity}_{mutual_knn,cka}.png`
- `figures/phase2_{sparsity,capability,retention_sparsity,frontier}_{llm,vit}[_channel]_{mutual_knn,cka}.png` (`plot_phase2_sizes.py`; frontier = Pareto figures)
- `results/phase2_capability_line_{mutual_knn,cka}.csv`, `results/phase2_collapse_{mutual_knn,cka}.csv`
- `results/phase2_frontier_{mutual_knn,cka}.csv`, `results/param_counts.csv` (`param_counts.py`)
- `results/zero/set{0,1,2}_{llm,vit}.csv` (embeddings-only baseline)
