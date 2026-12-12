# PRH replication: the Platonic Representation Hypothesis with dense models

Replication of Huh et al. (2024), Fig. 3: cross-modal alignment vs. language-model performance, with modern models.

## Setup

- **Models.** Language: Qwen3-{0.6B, 1.7B, 4B, 8B, 14B}-Base. Vision: DINOv3 ViT-{S, S+, B, L, H+, 7B}/16 (LVD-1689M).
- **Data.** 1,024 WIT image–caption pairs (`minhuh/prh`, `wit_1024`; eval set 0).
- **Features.**
  - LLM: mean over tokens at every hidden state, including the embeddings.
  - ViT: CLS token after every block.
  - Values clamped at the 0.95 quantile, then L2-normalized.
- **Alignment.** Mutual k-NN (k = 10) and linear CKA. The score is the max over all (LLM layer, ViT layer) pairs.
- **Competence.**
  - LLM: WikiText-2 test perplexity and bits-per-byte (bpb), with 2048-token non-overlapping windows.
  - ViT: ImageNet k-NN top-1 (CLS after the final norm, cosine, k = 20, T = 0.07). The bank is 52,296 train images (the first 12 train shards); the queries are 10,000 val images (10 per class).
- **Uncertainty.**
  - ± is the standard deviation over 3 disjoint 1,024-pair WIT eval sets (n = 3).
  - Robustness checks: k ∈ {5, 20}.
  - Huh et al. report neither.

## Results

Mutual k-NN (k = 10), eval set 0. The last two columns describe each LLM; the last row describes each ViT.

| | ViT-S | ViT-S+ | ViT-B | ViT-L | ViT-H+ | ViT-7B | WikiText ppl | bpb |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.089 | 0.088 | 0.105 | 0.113 | 0.106 | 0.123 | 12.67 | 0.845 |
| Qwen3-1.7B | 0.100 | 0.099 | 0.122 | 0.133 | 0.123 | 0.145 | 9.40 | 0.746 |
| Qwen3-4B | 0.110 | 0.110 | 0.133 | 0.144 | 0.134 | 0.154 | 7.90 | 0.688 |
| Qwen3-8B | 0.112 | 0.113 | 0.137 | 0.150 | 0.137 | 0.160 | 7.00 | 0.648 |
| Qwen3-14B | 0.114 | 0.117 | 0.139 | 0.152 | 0.142 | **0.161** | 6.38 | 0.617 |
| ImageNet k-NN top-1 | 68.7% | 71.3% | 77.0% | 81.7% | 82.6% | 82.5% | | |

Linear CKA, eval set 0 (max over layer pairs):

| | ViT-S | ViT-S+ | ViT-B | ViT-L | ViT-H+ | ViT-7B |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.310 | 0.297 | 0.348 | 0.356 | 0.347 | 0.377 |
| Qwen3-1.7B | 0.323 | 0.326 | 0.372 | 0.386 | 0.385 | 0.433 |
| Qwen3-4B | 0.343 | 0.343 | 0.393 | 0.409 | 0.406 | 0.453 |
| Qwen3-8B | 0.364 | 0.369 | 0.403 | 0.432 | 0.437 | 0.495 |
| Qwen3-14B | 0.373 | 0.379 | 0.415 | 0.441 | 0.454 | **0.513** |

Unlike mutual k-NN, CKA ranks ViT-H+ above ViT-L for the larger LLMs (8B and 14B), and its LLM-size trend is
steeper (0.6B → 14B with ViT-7B: +36% in CKA vs. +31% in mutual k-NN).

**Figure. Alignment to the largest DINOv3 (ViT-7B) vs. LM performance (1 − WikiText-2 bpb).** Points are eval set 0
(the table values); error bars are the sd over the 3 WIT eval sets. Dotted grey: the same models on COCO-5k, for
reference. Source: `plot_prh_vit7b.py`.

![alignment to ViT-7B vs. 1 - bpb](../../figures/prh_vs_vit7b.png)

**Findings**

1. **Alignment rises with LM performance for every ViT.** Ordered by LLM size, the scores rise strictly for all 6 ViTs under both metrics. The Spearman correlation with −bpb is 1.00 for every ViT; the Pearson correlation is 0.986–0.995 for mutual k-NN and 0.966–0.996 for CKA.
2. **Magnitudes match Huh et al.** Qwen3-14B × ViT-7B scores 0.161, against their ≈0.16. Averaged over the 3 eval sets it is 0.164 ± 0.003, and Qwen3-0.6B × ViT-7B is 0.122 ± 0.004.
3. **The 8B vs. 14B order is not resolved.** Their difference is ≤ 0.005 on set 0 and reverses on set 2 for ViT-B and ViT-L (by 0.0004 and 0.0014). The sd across sets is median 0.005 and max 0.008 over the 30 dense pairs. The trend from 0.6B to 8B holds on every set. CKA rises strictly with LLM size on all 3 sets.
4. **Vision side: alignment mostly increases with ViT scale and accuracy, with one exception.** Under mutual k-NN, ViT-H+ aligns less than ViT-L (0.142 vs. 0.152 with Qwen3-14B; CKA reverses this for 8B and 14B) despite higher ImageNet accuracy (82.6% vs. 81.7%).
   - Spearman correlation over the 6 ViTs between ImageNet accuracy and alignment to Qwen3-14B: 0.83.
   - Between accuracy and mean alignment to the other 5 ViTs (the Fig. 2 analogue): 0.66.
5. **Best layers are late in both models:**
   - Qwen3: hidden state 24/28, 24/28, 31/36, 31/36, 32–35/40 (86–88% depth).
   - DINOv3: block 12/12 (S, S+), 11/12 (B), 22/24 (L), 32/32 (H+), 37/40 (7B).
   - The best LLM layer is nearly independent of the ViT, and vice versa.
6. **Choosing the max over layer pairs barely inflates the score.** On sets 1–2, scoring at the layers chosen on set 0 changes mutual k-NN by 0.0009 on average (max 0.006), and CKA by 0.0006 (max 0.007).
7. **The trend holds at other k.** For Qwen3-14B × ViT-7B, mutual k-NN is 0.138 / 0.161 / 0.183 at k = 5 / 10 / 20. Ordered by LLM size, scores rise strictly for 6/6 ViTs at k = 10 and for 5/6 at k = 5 and k = 20.
8. **Within-family alignment is 3–5× higher than cross-modal alignment** (next section): mutual k-NN 0.44–0.78
   within a family vs. ≤ 0.161 across modalities.

## Within-family alignment

Each dense model vs. every other size of the same family. Eval set 0, max over layer pairs, symmetric.
Source: `results/prh_{llm,vit}.csv`.

Mutual k-NN (k = 10):

| Qwen3 | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| 0.6B | — | 0.709 | 0.724 | 0.555 | 0.540 |
| 1.7B | 0.709 | — | 0.723 | 0.622 | 0.602 |
| 4B | 0.724 | 0.723 | — | 0.726 | 0.661 |
| 8B | 0.555 | 0.622 | 0.726 | — | 0.775 |
| 14B | 0.540 | 0.602 | 0.661 | 0.775 | — |

| DINOv3 | S | S+ | B | L | H+ | 7B |
|---|---|---|---|---|---|---|
| S | — | 0.546 | 0.494 | 0.439 | 0.441 | 0.511 |
| S+ | 0.546 | — | 0.534 | 0.476 | 0.441 | 0.487 |
| B | 0.494 | 0.534 | — | 0.573 | 0.531 | 0.567 |
| L | 0.439 | 0.476 | 0.573 | — | 0.597 | 0.620 |
| H+ | 0.441 | 0.441 | 0.531 | 0.597 | — | 0.637 |
| 7B | 0.511 | 0.487 | 0.567 | 0.620 | 0.637 | — |

Linear CKA:

| Qwen3 | 0.6B | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|
| 0.6B | — | 0.964 | 0.986 | 0.917 | 0.913 |
| 1.7B | 0.964 | — | 0.971 | 0.935 | 0.948 |
| 4B | 0.986 | 0.971 | — | 0.968 | 0.959 |
| 8B | 0.917 | 0.935 | 0.968 | — | 0.980 |
| 14B | 0.913 | 0.948 | 0.959 | 0.980 | — |

| DINOv3 | S | S+ | B | L | H+ | 7B |
|---|---|---|---|---|---|---|
| S | — | 0.881 | 0.849 | 0.848 | 0.839 | 0.862 |
| S+ | 0.881 | — | 0.888 | 0.879 | 0.850 | 0.877 |
| B | 0.849 | 0.888 | — | 0.919 | 0.884 | 0.905 |
| L | 0.848 | 0.879 | 0.919 | — | 0.916 | 0.904 |
| H+ | 0.839 | 0.850 | 0.884 | 0.916 | — | 0.941 |
| 7B | 0.862 | 0.877 | 0.905 | 0.904 | 0.941 | — |

**Findings**

1. **Alignment falls with the size gap.** In mutual k-NN, 9 of 11 models are most aligned with an adjacent size, and the
   most distant pairs are least aligned: Qwen3-0.6B × 14B 0.540; DINOv3 S × L 0.439. Exceptions: Qwen3-0.6B (closest
   to 4B) and DINOv3 ViT-L (closest to 7B).
2. **Large models agree more with each other than small ones do.** The best pair in each family is the largest:
   Qwen3-8B × 14B 0.775, DINOv3 H+ × 7B 0.637. Small models of similar size agree less (Qwen3-0.6B × 1.7B 0.709;
   DINOv3 S × S+ 0.546). This is the within-family form of convergence.
3. **Mean alignment to the rest of the family:**
   - Qwen3 is not monotone in size: 0.63 (0.6B), 0.66, 0.71 (4B), 0.67, 0.64 (14B). The mid-size 4B is closest to
     everyone.
   - DINOv3 is 0.49 (S) to 0.56 (7B).
4. **CKA is near ceiling within a family** (Qwen3 0.91–0.99, DINOv3 0.84–0.94), so it separates pairs much less than
   mutual k-NN does, and the size-gap pattern is weaker (Qwen3-0.6B is closest to 4B: 0.986).

## Robustness on COCO-5k

Second eval set: the COCO Karpathy 5k test split (5,000 images, first caption each), as used by Balestriero & LeCun
(2026, arXiv 2610.39302). Same features and metrics as WIT. Fixed-layer scores use the layers chosen on WIT, so they
are held out. Chance is k/N = 0.002 (N = 5,000).

Mutual k-NN on COCO-5k, max over layer pairs (fixed, at the WIT-chosen layers, in parentheses where it differs by > 0.003):

| | ViT-S | ViT-S+ | ViT-B | ViT-L | ViT-H+ | ViT-7B |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.080 | 0.082 | 0.090 (0.066) | 0.090 (0.070) | 0.085 | 0.090 |
| Qwen3-1.7B | 0.085 | 0.086 | 0.096 (0.070) | 0.096 (0.076) | 0.092 | 0.096 |
| Qwen3-4B | 0.087 | 0.090 | 0.099 (0.073) | 0.100 (0.079) | 0.094 | 0.099 |
| Qwen3-8B | 0.089 | 0.093 | 0.103 (0.074) | 0.105 (0.081) | 0.101 | 0.104 |
| Qwen3-14B | 0.090 (0.082) | 0.092 | 0.104 (0.070) | 0.104 (0.076) | 0.100 | **0.104** |

**Findings (COCO-5k)**

1. **The LLM-size trend replicates up to 8B, with a smaller effect.** Alignment rises strictly from 0.6B to 8B for
   all 6 ViTs (max); 8B → 14B is flat (within ±0.001; strict for ViT-S and ViT-B only), as on WIT. The 0.6B → 14B gain
   with ViT-7B is +16% (0.090 → 0.104), vs. +31% on WIT.
2. **Rank agreement with WIT is high for mutual k-NN, lower for CKA.** Spearman over the 30 dense pairs: 0.92 (mutual
   k-NN), 0.68 (CKA).
3. **The vision side saturates at ViT-B.** With Qwen3-14B: ViT-B, L and 7B all score 0.104; ViT-H+ again sits below
   ViT-L (0.100).
4. **WIT-chosen layers transfer for most ViTs but not ViT-B and ViT-L**, where fixed falls to 0.066–0.081 (max − fixed
   up to 0.034). Mean max − fixed over the 30 pairs is 0.009, vs. 0.001 between WIT eval sets. So the fixed score is
   reliable within WIT, but for ViT-B and ViT-L the best layer depends on the dataset.
5. **CKA is not monotone in LLM size on COCO.** E.g. with ViT-S: 0.433 (0.6B) vs. 0.401 (1.7B) vs. 0.410 (14B).
6. **Token identity explains most of the COCO alignment.** Embeddings-only Qwen3-14B (every linear layer zeroed)
   scores 0.085 max / 0.070 fixed with ViT-7B, 0.68–0.82 of dense, vs. 0.24 on WIT. COCO captions are short and literal,
   so which words they contain already predicts the image neighbourhood. This compresses the LLM-size effect (finding 1).

## Differences from Huh et al.

- **Model families.** One family per modality, not many, so the trend rests on 5 LLM sizes.
- **LM performance metric.** WikiText-2 bpb instead of OpenWebText bpb.
- **Vision competence.** ImageNet k-NN on a reduced bank instead of VTAB, and no binning by competence (their Fig. 2).

## Artifacts

- `results/prh_{cross,llm,vit}.csv`: dense alignment on eval set 0 (cross-modal, within Qwen3, within DINOv3)
- `results/pruning_{set1,set2,coco5k}_dense.csv`: dense cross-modal pairs on eval sets 1, 2 and COCO-5k
- `results/pruning_coco5k_zero_llm.csv`: embeddings-only Qwen3 on COCO-5k
- `results/pruning_cross_llm_k{5,20}.csv`: Qwen3-14B × ViT-7B at k = 5 and 20 (finding 7). The k = 5 / 20 scores
  for the other pairs (the "6/6 and 5/6 ViTs" count) were not kept.
- `results/imagenet/*/none.csv`: dense ImageNet k-NN accuracy
- `figures/prh_{mutual_knn,cka}.{png,pdf}` (`plot_prh.py`), `figures/prh_vs_vit7b.{png,pdf}` (`plot_prh_vit7b.py`)
