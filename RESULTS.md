# Results (draft v4)

## 4 Pruning damages the world model before it damages predictions

Standard measures of a pruned model, such as next-token accuracy and loss, can make pruning look
harmless while the model's internal map of the city is badly damaged.

**The world model degrades earlier and further than accuracy.** Under Wanda pruning, next-token
accuracy at 75% sparsity is still 95% of the unpruned model's, while compression precision has fallen
to 2% of it (Figure 1). The gap widens at high sparsity. Some loss of accuracy there is expected
(one-shot pruning of language models typically degrades quickly beyond about 50%; Frantar & Alistarh,
2023; Sun et al., 2024), but the world model collapses much further. At 90%, the model still predicts a legal next
move 57–59% of the time, but completes at most 8% of navigation tasks.

![Figure 1](results/figures/story_metrics.png)

*Figure 1. Next-token accuracy vs. world-model metrics under Wanda pruning, relative to the unpruned model.*

**The damage is visible in the model's map of Manhattan.** Reconstructing the street network from the
model's routes shows what it has lost (Figure 2). At 75% sparsity, the map has 49% more false streets
than the unpruned model's, while it still uses nearly all real streets. At 90%, a third of the real
streets disappear from the map altogether.

![Figure 2](results/figures/maps_far_wanda.png)

![Figure 2](results/figures/maps_zoom_wanda.png)

*Figure 2. Reconstructed maps of Manhattan at 0–90% Wanda sparsity. Top: full view; bottom: lower-Manhattan close-up. Red = false streets.*

**The pruned model is not just a generally weaker model.** After retraining with the pruning mask
fixed, every pruned model matches the unpruned model's validation loss (0.420) and next-token accuracy
(1.000). Their world models still differ: at 90% sparsity, compression is only half of the unpruned
model's (0.22–0.27 vs. 0.44; Figure 3).

![Figure 3](results/figures/retraining.png)

*Figure 3. World-model metrics before and after retraining with the pruning mask fixed.*

**The pattern holds across pruning methods.** For all six methods, the world-model metrics fall before
next-token accuracy (Figure 4). The methods rank as they usually do for language models: score-based
selection beats random, and unstructured pruning beats structured. The world-model metrics separate
the methods sooner, and sometimes where accuracy does not. Wanda and magnitude pruning have nearly
identical accuracy, but at 75% Wanda keeps 52% of navigation tasks valid, against 21% for magnitude.

![Figure 4](results/figures/core_metrics.png)

*Figure 4. All metrics vs. fraction of block weights removed, for all six pruning methods.*

**A possible explanation.** Next-token accuracy only checks the most likely move, while pruning may add
small probabilities to illegal moves without changing that top choice. Under random pruning at 20%, the
top move is still legal at 99.9% of steps, yet 23% of routes contain a step where a non-existent street
gets more than 1% probability (1.2% unpruned). The world-model metrics, which use a 1% threshold, and
sampled routes are sensitive to such probabilities, so they may degrade first. We have not tested
whether these probabilities cause the drop in compression.

Predictive accuracy and loss therefore cannot certify that a pruned model's world model is intact.
When pruned models are used to plan or navigate, the world model should be evaluated directly.

---

## Appendix (candidates)

**A.1 Where each metric first drops below 90% of the unpruned model** (sparsity, seed 0).

| Method | Next-token accuracy | Compression |
|---|---|---|
| Magnitude | 90% | 75% |
| Wanda | 90% | 50% |
| Channel magnitude | 75% | 25% |
| Channel Wanda | 75% | 20% |
| Random | 50% | 15% |
| Channel random | 75% | 10% |

**A.2 Cost of channel pruning.** With half of all block weights removed, channel magnitude pruning
leaves compression at 0.005, against 0.450 for magnitude pruning. An MLP-only ablation (magnitude
pruning restricted to the MLP layers at the same weight budget) gives compression 0.059. This
attributes most of the loss to concentrating the pruning in the MLP layers. It attributes most of the
remaining loss of navigation (valid traversals 0.824 vs. 0.149) to removing whole channels rather
than single weights.

---

*Notes for us:*
- *Pending: compression-failure decomposition (job 32687287) may replace or support the explanation
  paragraph. Early dense-model trials fail mostly on false roads too, so pruning may amplify an
  existing weakness rather than create a new one. Also pending: random 50% map; two extra retraining
  seeds for the 75% claim.*
- *Fig. 1: draw the 90% compression point hollow (the model no longer navigates there).*
- *Check the cited claims against the papers before submitting.*
