# Results (sketch)

Status: outline with the claims we can make from our current results, the evidence for each, and the
figure for each. Numbers come from `results/summary.csv`, `results/retrain/` and EXPERIMENTS.md.
*Italics* mark items that are still to do or to decide.

Conventions used throughout:
- Sparsity is the fraction of block weights removed, the shared x-axis. Channel methods prune a
  fraction *c* of MLP channels, which removes ≈ (2/3)·*c* of block weights.
- Dense reference values: next-token 1.000, valid traversals 0.990, compression 0.458, distinction
  precision / recall 0.994 / 0.991, valid sampled routes 62.2%, adversarial detours (p = 0.75) 0.63.
- Uncertainty:
  - Compression has a standard error of about 0.016–0.018 (1,000 trials).
  - Detours have about 0.05 (100 trials).
  - Random and channel-random are averaged over 3 mask seeds, with min–max bands.
  - Deterministic methods have one mask, so their error bars are trial standard errors only.
- Collapsed models (valid traversals < 0.1) have vacuous compression and distinction precision. They
  are drawn hollow and are not interpreted.

---

## 1. Pruning damages the world model before it damages predictive accuracy

**Main claim.** As sparsity increases, the world-model metrics (compression, distinction, sampled-route
validity, detour robustness) fall at lower sparsity than the predictive metrics (next-token validity,
valid greedy traversals). A pruned model can look intact on next-token accuracy while its internal map
has already degraded. Retraining shows the same gap from the other direction: models with identical
validation loss can have different world models.

### 1a. The world-model metrics drop first

Evidence: onset sparsity, the first grid point where a metric falls below 90% of its dense value.

| Method | Next-token | Valid traversals | Compression | Distinction recall | Valid sampled routes |
|---|---|---|---|---|---|
| random | 50% | 50% | **15%** | 25% | **20%** |
| ch-random | 75% | 50% | **10%** | 50% | **20%** |
| ch-wanda | 75% | 50% | **20%** | 50% | 50% |
| ch-magnitude | 75% | 75% | **25%** | 50% | 50% |
| wanda | 90% | 75% | **50%** | 75% | 50% |
| magnitude | 90% | 75% | 75% | 75% | 75% |

Channel methods are listed by nominal channel sparsity.

- Compression is always the first or tied-first metric to drop. Next-token is always the last, tied with
  valid traversals for random and ch-magnitude.
- The clearest case is random pruning at 15–20%:
  - next-token validity 0.9998–0.999, valid traversals 0.97–0.98;
  - meanwhile compression falls 0.47 → 0.33 → 0.17, and valid sampled routes 63% → 57% → 41%.
- Magnitude pruning is the exception: all metrics hold to 50%, then collapse together at 75%.
- *To do:* replace the 90%-of-dense rule with a noise-aware one: the first sparsity where the metric
  is below dense by more than 2 combined standard errors. Report onset with that rule, which avoids
  over-reading the detours (±0.05).

**Figure 1 (main), metrics normalized to dense vs. fraction of block weights removed.**
- One panel per method, or two panels (random and wanda) if space is short.
- In each panel, next-token and traversals are drawn as one line style and the world-model metrics
  as another, so the gap is visible at a glance.
- SE bands, and seed min–max for random methods.
- *To make:* `scripts/plot_story.py` already normalizes to dense, but only for Wanda. Extend it to
  random and ch-random, which show the gap at low sparsity.
- Supporting: `results/figures/core_metrics.png` (raw metrics, all methods).

### 1b. Rate of change

- The world-model metrics change fastest exactly where next-token accuracy is flat.
  - Random, 10% → 20%: compression changes by −0.27 and sampled validity by −0.20.
  - Over the same step, next-token changes by −0.001.
- *Optional figure:* finite-difference slopes (change per 5% of sparsity) for each metric, or simply
  state the slopes in the text next to Figure 1. Text is probably enough.

### 1c. Why: pruning adds small probabilities on illegal moves, which top-1 accuracy ignores

The next-token test checks only the single most likely token. The world-model metrics use a
probability threshold (ε = 0.01), and sampled routes draw from the full distribution. Our illegal-move
measure shows the probability leaks that top-1 accuracy hides:

| Random pruning | Next-token (top-1) | Positions with an illegal move > 0.01 | Routes with one | Valid sampled routes |
|---|---|---|---|---|
| dense | 1.000 | 0.03% | 1.2% | 62% |
| 10% | 1.000 | 0.08% | 2.5% | 62% |
| 15% | 1.000 | 0.25% | 5.7% | 57% |
| 20% | 0.999 | 1.5% | 23% | 41% |
| 25% | 0.994 | 7.8% | 53% | 18% |

- At 20% the model still ranks a legal move first almost everywhere. But in 23% of routes it gives
  some illegal move more than 1% probability. Free sampling then takes those false roads (41% valid),
  and the compression and distinction tests see equivalent states predicting different move sets.
- This explains *why* the metrics separate: they measure different parts of the output distribution.
- *Ablation from existing data (no new runs):* the next-token test with the world-model threshold,
  i.e. the fraction of positions where every move above ε is legal (= 1 − illegal positions). If it
  drops as early as compression, the "lag" is entirely about top-1 vs. threshold.

### 1d. The maps show the same thing

**Figure 2, reconstructed Manhattan maps** (paper's reconstruction, 1,000 sampled routes each).
- Panels: dense, wanda 25 / 50 / 75 / 90%, random 50%, ch-magnitude 50%.
- What to point out: as sparsity rises, the maps gain false streets (edges that do not exist in
  Manhattan), long before next-token accuracy changes.
- *To decide:* which 3–4 panels go in the main text. The rest go to the appendix.
- Caveat to state: the maps are illustrations; the quantitative claims rest on the metrics.
- *Status:* random 50% is being regenerated with the standardized mask (jobs 32681276 / 32681278).
  The other maps are valid as they are.

### 1e. Retraining: same loss, different world model

**Figure 3, `results/figures/retraining.png`.**
- After 1M routes of retraining with the mask fixed, all five models reach the same validation loss
  (0.420–0.421) and next-token validity 1.000.
- 75% sparsity recovers to about dense level: Wanda compression 0.476 and channel 0.391, against
  0.439 for the retrained dense model.
- 90% does not recover:
  - compression 0.22 (Wanda) and 0.27 (channel);
  - valid sampled routes 52–55% vs. 61%;
  - adversarial detours 0.42–0.48 vs. 0.64.
- Distinction recovers fully by 0.5M routes. The lasting damage is in compression (merging
  equivalent states) and in robustness.
- This is the cleanest form of the main claim: validation loss and next-token accuracy are
  identical, but the world-model metrics differ.
- *Pending:* retraining seeds 1 and 2 for dense and Wanda 75% (job 32643036). Report the paired
  difference over 3 seeds. If Wanda 75% retrained ≈ dense, say "recovers fully"; do not claim "exceeds"
  unless the 3-seed difference is clearly positive.

### 1f. Ablations to explain *why* (ordered by value per cost)

| # | Ablation | Question it answers | Cost | Status |
|---|---|---|---|---|
| A1 | Next-token test at threshold ε instead of top-1 | Is the lag only top-1 vs. threshold? | none (existing data) | *to do* |
| A2 | Validation loss (NLL) of every one-shot model | Does full-distribution loss track the world-model metrics, unlike top-1? | ~1 forward pass per model, ≈ 1 GPU-hour total | *to do* |
| A3 | MLP-only magnitude pruning | Is the damage about *where* weights go, or *how*? (also §2) | done | in hand |
| A4 | ε sensitivity of compression (0.001, 0.01, 0.05) on 3–4 models | Is the onset an artefact of the threshold choice? | ~4 GPU-hours | optional |
| A5 | Attention-only magnitude pruning | Completes A3: attention vs. MLP | 4 runs, ~5 GPU-hours | optional (skipped earlier) |

A1 and A2 together would turn §1c from an explanation into a test.

---

## 2. How the pruning methods compare (secondary)

**Claims, all from the one-shot grid:**

1. **Choosing weights by score matters more than anything else.**
   - Random pruning is the first to damage the world model (compression onset 15%).
   - Magnitude holds every metric to 50% (compression 0.450 at 50%).
   - Random channels likewise fall well before score-based channels.
2. **Magnitude ≈ Wanda up to 50%; Wanda is better at 75%.**
   - At 75%, Wanda keeps more navigation: traversals 0.52 vs. 0.21 and distinction recall 0.68 vs.
     0.53, at the same next-token validity (0.95).
   - Neither has a usable world model at 75% (compression ≤ 0.01).
   - Wanda's compression starts slipping earlier, at 50% (0.399 vs. 0.450).
3. **Channel pruning costs more world model per weight removed.** At 50% of block weights removed:

   | Method at 50% of block weights | Valid traversals | Compression | Distinction recall |
   |---|---|---|---|
   | magnitude, all layers (50%) | 0.99 | 0.450 | 0.99 |
   | magnitude, MLP only (75% of MLP) | 0.82 | 0.059 | 0.81 |
   | ch-magnitude (75% of channels) | 0.15 | 0.005 | 0.27 |

   - The MLP-only ablation (A3) splits the gap into two parts:
     - concentrating removal in the MLP accounts for most of the compression loss (0.450 → 0.059);
     - removing whole channels rather than single weights costs the rest, and most of the traversal
       loss (0.82 → 0.15).
4. **The activation term helps unstructured pruning at high sparsity but hurts channel pruning.**
   - ch-wanda is below ch-magnitude from 20% of channels on (compression 0.363 vs. 0.396 at 25%).
   - *Hypothesis only, untested:* the activation norm favors removing rarely firing channels, which may
     include channels that encode rare intersections. Do not state as a finding.

**Figure 4:** `results/figures/core_metrics.png` or `by_method.png`, plus the table above as a small
inset or as text.

---

## 3. Negative result: targeted pruning does not remove false roads (short, or appendix)

- **Cheap-pool targeting.** Neurons or heads ranked by a false-road score, restricted to units that are
  cheap for next-token loss, at 2–10%. Every run was indistinguishable from dense and from the
  cost-only baseline. The false-road score is uncorrelated with cost (r = 0.02), so the cheap pool
  holds no harmful units.
- **Unrestricted targeting.** The top false-road-score units at 0.5–5%:
  - The selected units are high-leverage: removing 0.5% changes behavior more than removing 5% of
    random units.
  - But the effect has the wrong sign: illegal moves rise and valid sampled routes fall (62% → 46% at
    0.5% of neurons).
  - The rule we fixed in advance for continuing to retraining failed at every fraction.
- **Takeaway:** false-road behavior is not carried by a separable set of units in this model; the
  units involved are the ones navigation depends on. One paragraph, with details in the appendix.

---

## Caveats to state in the paper

- One pretrained model and one task (random-walk Manhattan).
- One mask for deterministic methods; one retraining seed except dense and Wanda 75% (3 seeds, pending).
- Wanda uses dense-model calibration (shared spec), not the reference implementation's block-by-block
  calibration. The difference is likely largest at 75–90%.
- Collapsed models make compression and distinction precision meaningless; we read them with
  distinction recall and traversals.
- Detours are noisy (100 trials). Use them as supporting evidence only.

## Decisions for us

1. The main-figure format for §1: one panel per method, or random + Wanda only.
2. Whether to run A1 (free) and A2 (≈ 1 GPU-hour) before writing §1c. Recommended: yes.
3. Which maps go in the main text.
4. Whether §3 goes in the main text or the appendix.
