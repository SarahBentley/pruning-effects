# Results (draft v1)

## 4.1 World-model quality responds to pruning differently from predictive accuracy

Figure 1 tracks one predictive metric and two world-model metrics as Wanda pruning removes more of the
model's weights. Each is shown relative to the unpruned model. Up to 25% sparsity nothing changes. At
50%, next-token accuracy is unchanged: the most likely next move is legal at essentially every step
(1.000). Compression precision has already fallen 13% (0.458 → 0.399), and the fraction of freely
sampled routes that are valid has fallen from 62% to 55%. At 75% the gap is large. Next-token accuracy
is still 0.95 of its dense value, but compression has collapsed (0.008) and distinction precision has
dropped to 0.58 of dense. Judged by its predictions, the 75% model is nearly intact. Judged by its
world model, it has lost most of the structure that made two routes to the same intersection behave
alike.

> **Figure 1.** `results/figures/story_metrics.png`. Next-token accuracy (top predicted move is legal),
> compression precision and distinction precision vs. Wanda sparsity, normalized to the unpruned model.
> Bands: ±1 SE. *(To fix: at 90% the model no longer navigates, so its compression value is not
> meaningful. Mark it hollow, as in the other figures.)*

The same ordering holds for every pruning method we tested. Compression is always among the first
metrics to fall, and next-token accuracy is always the last (Figure 4). The gap is widest for random
pruning. At 20% sparsity its next-token accuracy is 0.999 and 97% of greedy traversals are valid, yet
compression has fallen to 0.17 and only 41% of sampled routes are valid.

**Why the metrics come apart.** Next-token accuracy only asks whether the single most likely move is
legal. The world-model metrics ask which continuations the model assigns non-negligible probability
(above ε = 0.01), and sampled routes draw from the full distribution. Pruning first adds small
probabilities to illegal moves without changing the top choice. Under random pruning at 20%, a legal
move is still ranked first almost everywhere. But 23% of held-out routes contain a step where some
illegal move gets more than 1% probability, against 1.2% for the unpruned model. Those small
probabilities are invisible to top-1 accuracy, and they are exactly what sampling and the world-model
metrics pick up.

**The maps.** Figure 2 reconstructs Manhattan from each model's sampled routes, following Vafa et al.
(2024). Black edges are real streets; red edges are streets that do not exist but that the model's
routes require.
- **0% (unpruned).** The model's map already contains false streets (2,832 false edges against
  8,783 real ones used). This is the paper's observation that a model with near-perfect next-token
  accuracy can still have an incoherent map.
- **25%.** Indistinguishable from the unpruned map (2,773 false edges).
- **50%.** Slightly more false streets (3,098, +9%); real streets are covered as before.
- **75%.** False streets increase by half (4,230). Nearly all real streets are still used (90% vs. 94%
  unpruned). The model still knows the streets but believes in many more that do not exist. In the
  lower-Manhattan close-up, false edges cover the real grid.
- **90%.** The map breaks down in a different way. A third of the real streets are no longer used
  (36% missing vs. 6% unpruned), and parts of the city are no longer reached. The remaining routes
  pile up in a few areas.

> **Figure 2.** `results/figures/maps_far_wanda.png` (whole map: 0, 50, 75, 90%) above
> `results/figures/maps_zoom_wanda.png` (lower-Manhattan close-up: 0, 25, 50, 75, 90%). Reconstruction
> from 1,000 sampled routes per model. *(Optional third row: random 50% and ch-magnitude 50%, the random
> map being regenerated.)*

**Equal loss, different world models.** Retraining shows the same separation from the other
direction (Figure 3). We fine-tuned Wanda- and channel-pruned models at 75% and 90% sparsity for 1M
routes, keeping the pruned weights at zero, and gave the unpruned model the same training. All five
models end with the same validation loss (0.420–0.421) and perfect next-token accuracy. Distinction
recovers fully in every model. But the 90% models keep markedly worse world models:
- compression of 0.22–0.27 against 0.44;
- 52–55% valid sampled routes against 61%;
- 0.42–0.48 success under adversarial detours against 0.64.

At 75% the models recover to roughly the level of the unpruned one. Neither the loss nor next-token
accuracy tells these cases apart.

> **Figure 3.** `results/figures/retraining.png`. *(Pending: two more retraining seeds for dense and
> Wanda 75%, to confirm that Wanda 75% matches the unpruned model.)*

**Takeaway.** Representation quality is not a delayed or rescaled copy of predictive accuracy. It
responds to pruning at different sparsities, by different amounts, and it can differ between models
with identical loss. Measuring predictive accuracy alone would declare models sound whose world model
has degraded. Evaluating a pruned model should include the world model when that model will be used
for planning or navigation.

## 4.2 At high sparsity the world model collapses further than predictive accuracy

That accuracy degrades at high sparsity is expected. For large language models, one-shot unstructured
pruning typically preserves perplexity up to about 50% and degrades quickly beyond it (Frantar &
Alistarh, 2023; Sun et al., 2024). Our next-token results follow the same pattern: Wanda and magnitude
keep next-token accuracy at 1.000 through 50%, then fall to 0.95 at 75% and 0.57–0.59 at 90%.

The world model collapses further. At 75%, compression precision is at or below 0.09 for every method
that can still navigate (dense 0.458); random pruning has collapsed completely by then. At 90%, no model completes more than 8% of greedy traversals, and distinction recall
falls to 0.26 or less (dense 0.991). So at 90% the models still predict a legal next move more than half the time, but
the world-model metrics show almost nothing left. Prediction keeps degrading gradually; the world
model has a much sharper breaking point.

## 4.3 Comparing pruning methods

> **Figure 4.** `results/figures/core_metrics.png`. All metrics vs. the fraction of block weights
> removed, for all six methods. Random methods: mean over 3 seeds, band = min–max. Hollow markers =
> collapsed models.

The ranking of methods on the world-model metrics broadly matches their ranking on predictive
accuracy, and matches what is usually found for language models.
- **Selecting weights by score matters most.**
  - Random pruning damages the world model from 15% sparsity.
  - Magnitude pruning keeps every metric at its dense value up to 50%.
  - The same holds for channels: random channel removal degrades compression from the first sparsity
    level we tested.
- **Unstructured beats structured at the same number of removed weights.** This is consistent with
  the usual finding that structured pruning costs more accuracy and relies on retraining (Ma et al.,
  2023). With 50% of block weights removed:
  - magnitude pruning keeps compression at 0.450 and navigation intact;
  - channel pruning (75% of MLP channels) has compression 0.005 and 15% valid traversals.

  An MLP-only magnitude ablation separates the two causes:
  - Concentrating removal in the MLP accounts for most of the compression loss (0.059).
  - Removing whole channels rather than single weights accounts for most of the loss of navigation
    (82% → 15% valid traversals).
- **Wanda vs. magnitude.** For large language models, Wanda clearly beats magnitude pruning at 50%
  (Sun et al., 2024). Here the two are indistinguishable on next-token accuracy at every sparsity.
  - On the world model they differ only at 50% and beyond. Wanda's compression starts dropping at 50%
    (0.399 vs. 0.450).
  - At 75% Wanda keeps more of the ability to navigate: 52% vs. 21% valid traversals, and distinction
    recall 0.68 vs. 0.53.
  - The activation term thus changes *which* parts of the world model survive, not how many correct
    predictions remain.
- **What the world-model metrics add.** They separate the methods at lower sparsity and by larger
  margins than next-token accuracy does. Next-token accuracy first falls below 90% of dense at 50%
  sparsity for random pruning and at 75–90% for every other method. Compression first falls below it
  at 10–25% for the random and channel methods, at 50% for Wanda and at 75% for magnitude.

---

### Notes for us (not part of the text)
- Uncertainty: compression ±0.016–0.018 SE (1,000 trials); detours ±0.05 (100 trials). One mask for
  deterministic methods.
- A1 (next-token at threshold ε, from existing data) would back the "why" paragraph with one more
  plot or number. Cheap.
- The targeted-pruning negative result is not in this draft. It could go in a short §4.4 or the
  appendix.
- Literature claims (Frantar & Alistarh; Sun et al.; Ma et al.) are stated from memory of those
  papers. Check the exact numbers and wording before submitting.
