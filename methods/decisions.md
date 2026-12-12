# Decisions log

Choices made during implementation that the user did not specify explicitly.
Ranked by how much each one could change the results or conclusions (most consequential first).
Each entry: the decision, the alternatives considered, and why.

## Ranked decisions (this session onward)

1. **The PRH replication reproduces Huh et al. Fig. 3 (cross-modal alignment vs. LM performance, across scale). Fig. 2 is
   deferred.** Fig. 2 (vision-vision alignment vs. VTAB competence) needs a vision task metric, and ImageNet
   isn't available yet. Vision-vision and LLM-LLM alignment are still computed (`results/prh_{vit,llm}.csv`),
   so only the accuracy axis is missing.
2. **Pruning-effects comparisons: one side pruned, the other dense, plus drift.** Three CSVs:
   (a) each pruned Qwen3 vs. every dense DINOv3, (b) each pruned DINOv3 vs. every dense Qwen3, both taking the
   max over layer pairs, and (c) "drift": each pruned model vs. its own dense version with matched layers.
   Pruning *both* sides is skipped for now. That would measure whether two degraded models still agree,
   which is a different question from whether pruning moves one model away from the shared representation.
3. **Pruning-effects cross-modal scores are reported two ways (you asked for both; the details below are mine).**
   `score` = max over layer pairs, as in Huh et al. `score_fixed` = the score at the layer pair that was best for
   the *dense* versions of the same two models, taken from `results/prh_cross.csv` separately per metric
   (so CKA uses CKA's dense best layers). The fixed score is read from the same layer-score matrix as the max, so
   `score_fixed <= score` always, and they are equal for dense pairs (checked). Drift is unchanged, since it already
   uses matched layers. Why this was needed: collapsed LLMs' max score drops to about 0.04 by moving to layers 1–6,
   which are close to the never-pruned token embeddings. At fixed layers, the same configs score about 0.02–0.035.
   That is still above chance (k/N ≈ 0.01), plausibly because the residual stream carries the embedding through
   to deep layers. Results that hold under both scores are the ones to state.
4. **100% pruning baseline (`zero`, your request; the implementation details below are mine).** One extra method
   that zeroes every pruned matrix. At s = 1 all methods coincide, so only one config is run per model, for all 11 models on
   eval sets 0–2. For Qwen3 this isolates the token-embedding (bag-of-words) contribution to alignment. For DINOv3 our
   CLS pooling makes the features constant across images, so its vision-side alignment is reported as degenerate.
   A vision embeddings-only analogue (e.g. mean of patch embeddings) was considered and dropped (2026-11-30): the study
   compares each pruned model with the dense model of the other modality, so the LLM-side baseline is the one needed.
5. **MLP channel pruning (your design: sweep c over the sparsity list, record block-weight sparsity, add c = 1;
   C4/ImageNet Wanda variants). Details below are mine.** Channels are removed uniformly (same c in every block),
   with no global allocation, bias compensation (FLAP) or fine-tuning. Scores mirror the unstructured methods:
   random (3 seeds), magnitude (L2 norm of the channel's weights), and Wanda-sp (‖X_j‖ · column-sum of |W_down|).
   Channels are zeroed, not deleted, which is mathematically identical. Matching budgets to unstructured pruning is
   done afterwards via block-weight sparsity (= c · f_MLP), so c = 0.9 sits at about 0.54–0.73 block sparsity. A level
   matched to unstructured 75/90% does not exist for any model.
6. **One model family per modality: Qwen3 0.6B–14B Base (5 LLMs) × DINOv3 S, S+, B, L, H+, 7B (6 ViTs).**
   Huh et al.'s trend came from many LLM families (BLOOM, OpenLLaMA, LLaMA, ...). With 5 LLM points from one
   family, a "linear relationship" claim is weak. Qwen3-32B-Base doesn't exist, so 14B is the top dense Base model.
   I added ViT-S+ and ViT-7B so the vision side covers the widest range. Alternative: add other modern
   families (Llama 3, Gemma 3, OLMo 2) to get closer to the original's spread.
7. **Variance: 3 seeds (0, 1, 2) for random pruning only; no bootstrap error bars yet.** Magnitude and Wanda
   are deterministic given the calibration set, so extra seeds would give identical models. The eval-set noise
   (1,024 pairs) is not yet quantified. Small differences between methods (about 0.01 in mutual k-NN) should not
   be read as real until that's added. Plain bootstrap resampling is a poor fit for mutual k-NN, because
   duplicated samples become each other's nearest neighbors. **Plan (2026-11-30):** Huh et al. report no
   eval-set uncertainty: the only error bars (Fig. 2) are standard errors across models, with no bootstrap or subsets.
   We go further in two ways. (a) Robustness to k, as in their App. A: mutual k-NN re-scored at k=5 and k=20
   (`slurm/k_sensitivity.sbatch`). (b) Eval-set error bars: 2 extra disjoint 1,024-pair sets (`calib.eval_set`)
   drawn from `wit_4096` minus `wit_1024`, minus the 128 Wanda calibration captions, minus duplicate captions,
   shuffled with seed 0. Only ~2.9k pairs remain, so 3 sets in total. Re-extracted for all 11 dense models plus
   pruned Qwen3-14B and ViT-7B (the headline configs), not all 251. Pruning calibration is unchanged, so
   the pruned models are identical across sets. Claims should use the spread of *paired differences* (e.g. pruned
   − dense on the same set). On sets 1–2, fixed-layer scores use the layers chosen on set 0, so they are held out;
   max − fixed there estimates the max's selection bias.
8. **ImageNet k-NN protocol (vision accuracy):** final CLS token after the last norm, cosine k-NN, k=20,
   temperature-weighted votes (T=0.07), top-1. This follows DINO. The reference set is the first 12 of 294 train
   shards (~52k images, about 50 per class) instead of all 1.28M, and queries are 10 per class from val (10k).
   Absolute accuracies will be below published full-train-set k-NN numbers. The comparison across sparsity
   levels is what matters. Pruning is re-applied inside `eval_imagenet.py` (deterministic), not loaded from disk.
9. **The LM-performance x-axis is bits-per-byte on WikiText-2 test, not on 4M tokens of OpenWebText as in
   Huh et al.** Bits-per-byte is logged next to the perplexity you asked for, so our points use the same
   *kind* of axis as Fig. 3. The text distribution differs, so absolute values won't match theirs.
10. **The pruning experiments prune all 11 PRH-replication models**, not a subset. Each model is cheap (minutes per config), and this
   allows "pruned large model vs. dense smaller model" comparisons at matched nonzero-parameter counts.
11. **Pruning-effects headline figures use the strongest partner on the other side:** pruned Qwen3 vs. dense ViT-7B, and
   pruned DINOv3 vs. dense Qwen3-14B. The x-axis is WikiText-2 bits-per-byte (log scale) so pruned points sit on the same
   axis as the dense Fig.-3-style curve. Other partners are in the CSVs. Random pruning is averaged over its 3 seeds,
   with the min–max range shaded.
12. **`wanda-c4` added as a separate method; WIT-calibrated `wanda` is kept** (removed 2026-12-10, see 21). C4 calibration follows the Wanda
   reference: 128 random 2048-token windows from `en/c4-train.00000-of-01024`, seed 0, LLMs only. Keeping both
   lets us see whether the calibration data, not the method, drives Wanda's results.
   **Vision analogue `wanda-in` (added 2026-11-30, your request; details mine):** 128 ImageNet-1k train images sampled
   with seed 0 from the last train shard (`train-00293`), chosen so they are disjoint from the ImageNet k-NN bank
   (shards 0–11) and queries (val). Run for all 6 DINOv3 models on eval set 0, and for ViT-7B also on sets 1–2.
13. **NaN feature values are set to 0 before scoring; inf values get clamped by the 0.95-quantile clamp.**
   Heavily pruned bf16 models can emit NaN, which would otherwise poison the quantile and every score. The
   fraction of non-finite values is saved per feature file (`nonfinite_frac`), so affected configs can be
   flagged or dropped. Perplexity is capped at exp(700) to avoid overflow.
14. **WikiText-2 protocol: the Wanda/SparseGPT one.** Join the test split with "\n\n", use non-overlapping
   2048-token windows, drop the remainder. Bits-per-byte = total NLL in bits / UTF-8 bytes of the
   predicted tokens (decoded per window).
15. **Alignment for PRH replication: both mutual k-NN (k=10) and linear CKA, max over layer pairs.** This matches the
   paper's mutual k-NN setup; CKA is the robustness check from the proposal.
16. **Pipeline.** PRH replication uses one sbatch job per model, and alignment waits `afterok`: any failure blocks it,
   rather than producing a partial table. The pruning experiments use one job per model that runs all its configs sequentially,
   resubmittable because existing files are skipped. Alignment there waits `afterany` and globs whatever files
   exist, so one failed config doesn't block the other ~200.
17. **Alignment metrics vectorized over layer pairs** (`metrics.layer_score_matrix`). Verified identical to the
   per-pair implementation: unit test, and a re-score of all 60 PRH-replication pairs (max diff 2e-7, same layers).
   Unbiased CKA still uses the per-pair loop.
18. **Default `HF_HOME` in the sbatch scripts changed to `~/orcd/pool/hf`**, which matches `~/.bashrc` and the
   existing cache (it was `hf_cache`, which would have re-downloaded everything).
19. **Environment: Python 3.11, latest torch (2.15) / transformers (5.24), unpinned.** Pin with `pip freeze` once
   results are final.
20. **Work is committed on branch `rachel-alignment`, not `main`**, so it can be merged via PR.
21. **Wanda calibrated on WIT (`wanda`, `ch-wanda`) removed (2026-12-10, your request).** Wanda is calibrated out of
   sample only: C4 for Qwen3 (`wanda-c4`, `ch-wanda-c4`), ImageNet train images for DINOv3 (`wanda-in`,
   `ch-wanda-in`). The method names are gone from `prune.py` / `calib.py`, the job scripts and the report; old rows in
   the result CSVs and old feature files are ignored by the plotting scripts. Eval sets 1–2 still exclude the 128 WIT
   items that were used for calibration, so they are unchanged.

## Already in the scaffold (before 2026-11-27), not specified in the proposal

Recorded so they show up in the write-up. Ranked the same way. Any of these can be revisited.

1. **Pruning is one-shot, with no fine-tuning or weight reconstruction.** At 75–90% sparsity one-shot pruning
   usually collapses the model, so alignment at those levels may mostly measure "the model is broken".
   The proposal only lists fine-tuning as an extension.
2. **Cross-modal comparisons prune only one side** (pruned LLM vs. *dense* DINOv3, and the reverse).
   The alternative is pruning both sides to the same sparsity; that answers a different question.
3. **Alignment takes the max over all (LLM layer, ViT layer) pairs**, as in Huh et al. The best layer can
   move after pruning, so the max can hide damage. `layer_x`/`layer_y` are logged so this can be checked.
   **Addressed 2026-11-30:** the pruning experiments also report a fixed-layer score (entry 3 above).
4. **Sparsity is set per layer (uniform), not globally.** Pruned: every `nn.Linear` except `lm_head`.
   Embeddings, norms and the ViT patch conv stay dense, so total-parameter sparsity is lower than the nominal level.
5. **Wanda uses activation norms from one pass through the dense model**, not layer by layer through the
   partially pruned model as the reference does. This is likely fine at 50% sparsity but may differ at 75–90%.
6. **Wanda calibration data is WIT captions/images** (superseded: decision 12, then 21) (128 from `wit_4096`, disjoint from the eval set),
   not C4 as in Sun et al. It is in-distribution for the eval set, which may make Wanda look better.
   **Flagged 2026-11-27:** for LLMs this is about 128 short captions (on the order of a few thousand tokens), vs.
   Sun et al.'s 128 × 2048 = 262k C4 tokens, so the activation norms are much noisier than in the paper. In the
   smoke test, Wanda at 50% roughly doubled Qwen3-0.6B's WikiText perplexity (12.7 → 24.7). Worth checking
   against C4 calibration before trusting Wanda vs. magnitude comparisons.
7. **The only task-performance signal was LM loss on the WIT captions** (LLMs only). Superseded: WikiText-2
   perplexity and bits-per-byte were added this session. Vision still has no accuracy metric.
8. **Feature pooling follows Huh et al.:** LLM = mean over tokens at every hidden state (including embeddings);
   ViT = CLS token after each block, with no final layernorm.
9. **Eval set: `wit_1024`, mutual k-NN with k=10, outliers clamped at the 0.95 quantile.** Matches Huh et al.
10. **Base (not instruction-tuned) Qwen3 checkpoints; DINOv3 LVD-1689M pretrain checkpoints.**
