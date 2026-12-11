# Results (draft v3)

## 4 World-model quality is a different measure from predictive accuracy

Pruning degrades the model's world model well before it degrades its predictions. At 75% Wanda
sparsity, next-token accuracy is still 95% of the unpruned model's, while compression precision has
fallen to 2% of it (Figure 1). This ordering holds for every pruning method (Figure 2). Compression is
always among the first metrics to fall and next-token accuracy is always the last. Next-token accuracy
first drops below 90% of the unpruned model at 50–90% sparsity, depending on the method; compression
does so at 10–75%.

At high sparsity the gap widens. Losing accuracy at high sparsity is expected: one-shot pruning of
language models typically holds up to about 50% and degrades quickly beyond (Frantar & Alistarh, 2023;
Sun et al., 2024), and our models follow the same pattern. But the world model collapses much further.
At 90% sparsity the models still predict a legal next move 57–59% of the time, while none completes
more than 8% of navigation tasks.

The reconstructed maps show what the model has lost (Figure 3). At 75% sparsity the model's map has
49% more false streets than the unpruned model's, while it still uses nearly all real streets. At 90%,
a third of the real streets disappear from the map altogether.

The separation remains when loss is held equal. After retraining with the pruning mask fixed, every
pruned model matches the unpruned model's validation loss (0.420) and next-token accuracy (1.000).
Yet at 90% sparsity their compression is still only half of the unpruned model's (0.22–0.27 vs. 0.44;
Figure 4).

Measuring the world model also changes how pruning methods compare. The methods rank as they usually
do for language models: score-based selection beats random, and unstructured pruning beats structured
(Figure 2). But some differences appear only in the world model. Wanda and magnitude pruning have
nearly identical next-token accuracy at every sparsity, yet at 75% Wanda keeps 52% of navigation tasks
valid, against 21% for magnitude. Likewise, channel pruning is far more costly than its accuracy
suggests. With half of all block weights removed it leaves compression at 0.005, against 0.450 for
magnitude pruning. An MLP-only ablation attributes most of this to concentrating the pruning in the
MLP layers. It attributes most of the remaining loss of navigation to removing whole channels rather
than single weights.

One possible explanation for the gap is that next-token accuracy only checks the most likely move,
while pruning adds small probabilities to illegal moves without changing that top choice. Under random
pruning at 20%, the top move is still legal at 99.9% of steps, yet 23% of routes contain a step where a
non-existent street gets more than 1% probability (1.2% unpruned). The world-model metrics, which use a
1% threshold, and sampled routes are sensitive to such probabilities, so they may degrade first. We
have not tested whether these probabilities cause the drop in compression.

Predictive accuracy and loss therefore cannot certify that a pruned model's world model is intact, nor
do they reliably tell pruning methods apart. When pruned models are used to plan or navigate, the world
model should be evaluated directly.

> **Figure 1.** Next-token accuracy vs. world-model metrics under Wanda pruning, relative to the
> unpruned model (`story_metrics.png`).
> **Figure 2.** All metrics vs. fraction of block weights removed, for all six pruning methods
> (`core_metrics.png`).
> **Figure 3.** Reconstructed maps of Manhattan at 0–90% Wanda sparsity, full view and lower-Manhattan
> close-up; red = false streets (`maps_far_wanda.png`, `maps_zoom_wanda.png`).
> **Figure 4.** World-model metrics before and after retraining with the pruning mask fixed
> (`retraining.png`).

---

*Notes for us:*
- *Pending: compression-failure decomposition (job 32687287) — may replace or support the
  explanation paragraph; random 50% map; two extra retraining seeds for the 75% claim.*
- *Fig. 1: draw the 90% compression point hollow (the model no longer navigates there).*
- *Check the cited claims against the papers before submitting.*
