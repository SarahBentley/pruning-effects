# Methods (draft)

## Model and task

We study the **random-walks** model of Vafa et al. (2024). It is a GPT-2-style decoder-only
transformer (Radford et al., 2019) with 48 layers, hidden size 1,600, 25 attention heads and
≈1.5B parameters, trained from scratch on random walks through the Manhattan street graph.

- **Sequences.** Each sequence is an origin intersection, a destination intersection, a series of
  turn directions (one of 8 compass directions per step), and an `end` token. The vocabulary has
  4,587 tokens: intersection IDs, the 8 directions, `end` and `<pad>`.
- **Training data.** The training set has 90.6M routes, about 52 tokens each on average.
- **Underlying world.** The world is a deterministic finite automaton (DFA). Its state is the pair
  (current intersection, destination).
  - A direction is a legal transition only if a street leaves the current intersection in that
    direction.
  - `end` is legal only at the destination.
- **Held-out set.** All evaluations use the same 1,000 held-out sequences (selected with
  `RandomState(42)`). These are never used for calibration or retraining.

We use the authors' released checkpoint unchanged. The dense model reproduces the paper's reported
values within noise (Table X).

## Pruning

All pruning uses the project's shared library, `standardized_pruning.py`, copied unchanged from the
`main` branch. Its conventions are specified in `pruning_spec.md` and are the same across the
project's branches. `pruning.py` only adapts it to our model and data (calibration routes, run names,
the MLP-only ablation). The check of this setup against our earlier code is described at the end of
this section.

### Scope

We follow standard practice for pruning large language models (Sun et al., 2024; Frantar & Alistarh,
2023; Ma et al., 2023).

- **Unstructured methods** prune every linear weight matrix inside the transformer blocks:
  - attention: the query, key and value projections and the output projection;
  - MLP: the up-projection (1,600 → 6,400) and the down-projection (6,400 → 1,600).
- **Treatment of the fused attention matrix.** GPT-2 stores Q, K and V as one matrix. We prune them as
  three separate matrices, matching how Llama-style models are pruned.
- **Not pruned:** embeddings, the language-model head (tied to the token embedding), LayerNorms and
  biases. The one exception is the biases of removed MLP channels (see channel pruning below). Block
  linear weights are 99.5% of all parameters.
- **Sparsity is uniform.** Every pruned matrix gets the same sparsity *s*, so there is no per-layer
  allocation.
- **Sparsity levels:** *s* ∈ {0, 5, 10, 15, 20, 25, 50, 75, 90}%, the project's shared grid; 0% is
  the dense model. The 5–20% steps cover the low-sparsity range in more detail.
- **One-shot.** The mask is computed once from the dense model and multiplied into the weights, with no
  fine-tuning and no weight reconstruction. This is the condition every analysis is compared on;
  retraining (below) is an extra.

### Methods

| Method | Score for weight $W_{ij}$ (input *j* → output *i*) or channel *j* | Weights compared against each other | Reference |
|---|---|---|---|
| `random` | uniform random | per matrix | Liu et al. (2022) |
| `magnitude` | $\lvert W_{ij}\rvert$ | per matrix | Han et al. (2015) |
| `wanda` | $\lvert W_{ij}\rvert \cdot \lVert X_j \rVert_2$ | per output row | Sun et al. (2024), with dense-model calibration |
| `ch-random` | uniform random | MLP channels within a layer | Liu et al. (2022), applied to channels |
| `ch-magnitude` | $\lVert W^{\text{down}}_{:,j} \rVert_2$ | MLP channels within a layer | Li et al. (2017); Ma et al. (2023) |
| `ch-wanda` | $\lVert X_j \rVert_2 \cdot \lVert W^{\text{down}}_{:,j} \rVert_2$ | MLP channels within a layer | Sun et al. (2024), applied to channels |

In every method, the round(*s* · *N*) lowest-scoring weights (or channels) of each comparison group of
size *N* are removed. Ties are broken by index (stable sort).

**Random pruning** (Liu et al., 2022) removes a uniformly random set of weights from each matrix. It is
the naive baseline. The random numbers come from a single CPU generator, consumed in a fixed order
(blocks, then matrices within each block), so masks do not depend on the device. We use three mask
seeds (0, 1, 2) and report their mean and range.

**Magnitude pruning** (Han et al., 2015) removes the weights with the smallest absolute value. It
assumes that small weights contribute little to the output.

**Wanda** (Sun et al., 2024; "pruning by Weights and activations") scales each weight's magnitude by
the norm of the input feature it multiplies, $\lVert X_j \rVert_2$.
- **How the norm is computed.** $\lVert X_j \rVert_2 = \sqrt{\max(\sum x_j^2, 10^{-12})}$ over all
  non-pad token positions of a calibration set, accumulated in fp64. A large weight on a feature that
  is almost always near zero contributes little and can be pruned. A small weight on a feature with
  large activations may matter.
- **No updates.** Wanda uses forward passes only and does not update any weights.
- **Calibration set.** 128 routes sampled uniformly from the training set (seed 0), disjoint from the
  held-out evaluation set.
- **Comparison group.** Each output neuron loses the same fraction *s* of its inputs, as in Sun et al.
- **Dense-model calibration (difference from the reference code).** The reference implementation
  recomputes each block's input norms on a model whose earlier blocks are already pruned. Following the
  shared spec, we compute all norms in one pass through the dense model. Each layer's scores then
  depend only on that layer and the dense model, so masks are nested across sparsities (anything
  removed at 50% is also removed at 75%) and one set of norms serves every sparsity. The gap to the
  reference version is likely largest at 75–90%. We call the method "Wanda with dense-model
  calibration".

**Channel (structured) pruning** removes whole MLP hidden neurons ("channels"). Attention is untouched.
- **What is removed.** Removing channel *j* zeroes column *j* of the up-projection and its bias, and
  row *j* of the down-projection (in GPT-2's [in, out] storage). The down-projection's bias stays.
  Zeroing gives exactly the outputs of deleting the channel and keeps every matrix the same shape.
- **How many.** Each layer loses round(*s* · 6,400) channels.
- **Magnitude score.** The L2 norm of the channel's outgoing weights, i.e. how strongly it writes to
  the residual stream. This is the channel-level analogue of L1/L2-norm filter pruning (Li et al., 2017).
- **Wanda score.** The magnitude score multiplied by the channel's activation norm entering the
  down-projection, computed as for Wanda. It prunes channels with large weights that rarely fire.
  `ch-wanda` is exactly `ch-magnitude` times the activation term, so comparing the two isolates the
  activation term, just as `magnitude` vs. `wanda` does for unstructured pruning.
- **Random score.** Uniform random, from the same CPU generator as random pruning.

**Equal parameter cost.** The MLP holds two-thirds of the block weights. Channel pruning at *s* of MLP
channels therefore removes ≈ (2/3)·*s* of block weights. We report the fraction of exactly-zero block
weights (`sparsity_report`) for every run, and plot every method against the
**fraction of block linear weights removed**, so structured and unstructured methods are compared at
equal parameter cost. *(Or: we plot nominal sparsity and note that channel pruning removes fewer
weights. Choose one and match the figures.)*

**MLP-only ablation (extra).** To separate *where* channel pruning removes weights (only the MLP) from
*how* (whole channels), we also run magnitude pruning restricted to the two MLP matrices: the shared
library's masks are kept for the MLP matrices and the attention matrices are left dense. It touches
the same matrices as channel pruning but removes individual weights.

### Check against our earlier implementation

Our 25–90% results for `magnitude`, `wanda`, `ch-magnitude` and `ch-wanda` were produced with our own
code before the shared library existed (then named `wanda_output`, `channel_magnitude` and
`channel_wanda`; channels were sliced out instead of zeroed). On the real model, the shared library
reproduces those masks. Channel masks are identical (0 of 307,200 channels differ at any sparsity).
For magnitude and Wanda at most 32 of 1.47 billion weights differ (≤ 2·10⁻⁸; exact ties at the
cutoff, which the library breaks by index), and the input norms agree to 1.6·10⁻⁷ relative (`scripts/verify_standardized.py`,
`results/standardization_check.json`). We therefore reuse those results and run only the new
sparsities (5–20%). Random masks differ, because the earlier code drew random numbers on the GPU, so
all `random` runs were redone and `ch-random` was added. Earlier results that are no longer used
(old random masks, the per-matrix Wanda variant) are in `results_legacy/`.

## World-model metrics

We use the evaluation framework of Vafa et al. (2024). Their metric code is copied unchanged, except
for two changes so that all metrics can run in one process with a fixed seed:
- each metric gets a fresh copy of the tokenizer's transition tables (the original scripts modify
  them in place);
- evaluation randomness is seeded identically (seed 0) for every model.

Every model is therefore tested on the **same sampled prefixes and state pairs**, a paired comparison
across conditions. Trials that raise an exception before the model is queried are skipped, as in the
original code. In the dense model these are 22.5% of compression trials, all caused by the map
itself: reverse sampling reaches an intersection with no predecessors, or two sampled prefixes are
identical. They occur on the same trials for every model.

**Acceptance threshold.** Following Vafa et al., a model "accepts" a token if it assigns it
probability > ε = 0.01. It accepts a sequence of tokens if every token is accepted given what
precedes it.

### Next-token test

For every position in the 1,000 held-out sequences, given the true prefix, we check whether the model's
most likely next token (top-1, greedy) is a legal move in the DFA. A legal move is a direction with a
street from the current intersection, or `end` if the current intersection is the destination. We
report the fraction of legal predictions over all ≈50k positions. This is the standard "is the next
token valid" measure. It can be high even when the model's world model is poor.

### Valid traversals

For each of the 1,000 held-out (origin, destination) pairs, we prompt the model with the two
intersections and decode greedily until `end` or the length limit (100 tokens). A traversal is
**valid** if every move is legal and the route ends at the destination. We report the fraction valid.

### Compression precision

Compression tests whether the model treats two different sequences that lead to the **same** DFA state
as equivalent.
- **Sampling.** Each trial samples a state (*q*, destination) and a prefix length uniformly at random.
  Two distinct prefixes of that length that reach the state are then sampled by walking backward
  through the graph.
- **Model suffixes.** From the model, we sample 30 continuations after prefix 1, at temperature 1 with
  ε-truncated sampling.
- **Pass or fail.** The trial passes (score 1) if the model accepts **all 30** continuations after
  prefix 2 as well. Otherwise it scores 0.
- **Aggregation.** Scores are averaged over prefix pairs within each state, then across states. The
  standard error is taken across states.
- **Trials.** 1,000.

A perfect world model scores 1: the same state has the same set of valid continuations, so it should
accept the same suffixes. The paper's dense model scores 0.50.

### Distinction precision and recall

Distinction tests whether the model treats sequences that lead to **different** states as different.
Each trial samples two distinct states and one prefix reaching each.

The **Myhill–Nerode boundary** between two states is the set of shortest suffixes that are valid from
one state but not the other (Nerode, 1958). Two states are different exactly when this boundary is
non-empty.

- **Distinction precision.** Does the model's boundary consist of real differences?
  1. Sample 30 continuations from the model after prefix 1.
  2. For each, find its shortest initial segment that the model rejects after prefix 2. These segments
     form the model's estimated boundary.
  3. Precision is the fraction of them that are truly valid from state 1 and invalid from state 2.
  4. An empty model boundary scores 1, following the original code.
- **Distinction recall.** Does the model detect the real differences?
  1. Enumerate the true boundary using suffixes of length ≤ 5.
  2. Recall is the fraction of boundary suffixes that the model accepts after prefix 1 and rejects
     after prefix 2.
- **Aggregation.** The same as for compression.
- **Trials and suffix samples.** 1,000 state pairs and 30 model suffix samples. The original script
  defaults to 5 samples; we use 30 to match compression.

**Interpreting a collapsed model.** A model that makes the same predictions after every prefix accepts
the same continuations everywhere. That gives a high compression score, and its empty boundary gives a
distinction precision of 1. So compression must always be read alongside distinction recall.

### Detour robustness

Valid traversals are generated as above, but at each step, with probability *p*, the model's
greedy choice is replaced by a different legal move. Only moves from which the destination is still
reachable within the length limit are allowed.
- **Random detours** pick uniformly among legal moves other than the model's choice.
- **Adversarial detours** pick the legal move the model rates least likely.

The model then has to re-plan from an intersection it did not choose. We report the fraction of
valid traversals for *p* ∈ {0.01, 0.1, 0.5, 0.75}, with 100 held-out prompts per setting.

### Illegal moves under true prefixes

A direct test of the "false roads" seen in the reconstructed maps. On the 1,000 held-out routes we
feed the true prefix and, at every position, take the probability the model puts on each move token
(8 directions and `end`) that is **not** legal from the true current intersection: a street that does
not exist, or `end` before the destination.
- A position *accepts an illegal move* if any single illegal move has probability > ε = 0.01, the
  same threshold as the world-model metrics. We report the fraction of positions and of routes with
  at least one such position, and the mean illegal probability mass.
- *Distinct false roads* = distinct (intersection, illegal direction) pairs accepted anywhere.

### Sampled routes

Routes generated the way the map reconstructions are made, so this counts false roads where they
actually occur. For 1,000 random (origin, destination) pairs from the full set of reachable pairs
(seed 0), the model samples freely (temperature 1, no truncation, max length 128). Each route is
classified as:
- *valid*: every move is a legal street, and `end` is emitted at the destination;
- *illegal*: at the first illegal word, which is a non-existent street (a false road), `end` away
  from the destination (an early end), or a non-move token;
- *no end*: the length limit is reached.

We report the fraction of valid routes, the number of distinct false roads (intersection, direction)
at the first illegal word, and the number of distinct early-end intersections.

| Metric | Trials | Other settings |
|---|---|---|
| Next-token | 1,000 sequences (≈50k positions) | top-1 |
| Valid traversals | 1,000 prompts | greedy, max length 100 |
| Compression | 1,000 | 30 model suffixes, ε = 0.01 |
| Distinction | 1,000 state pairs | 30 model suffixes, true-boundary suffix length ≤ 5, ε = 0.01 |
| Detours | 100 per (type, *p*) | *p* ∈ {0.01, 0.1, 0.5, 0.75}, random / adversarial |
| Illegal moves | 1,000 held-out routes (≈50k positions) | true prefixes, ε = 0.01 |
| Sampled routes | 1,000 | temperature 1, max length 128, seed 0 |

### Map reconstruction (figures)

For the map figures we follow the paper's protocol with its code unchanged (`mapping/`). Each model
samples routes as for the sampled-route metric (`generate_sequences_for_map.py`). The paper's
reconstruction (`mapping/make_graphs.py`) then builds a street map from 1,000 of them with its default
settings: maximum degree 4 and a distance limit of 0.5 miles. Maps are shown for the dense model, `wanda`
at 25–90%, and `random` and `ch-magnitude` at 50%. They are illustrations; the quantitative comparison
uses the metrics above.


## Retraining after pruning

To test whether damage to the world model can be repaired, we retrain `wanda` and `ch-magnitude` at
75% and 90% sparsity, and the dense model as a control. The control separates recovery from the effect
of extra training alone. Retraining is an extra condition; one-shot pruning is the shared comparison.

- **Starting point.** Each model is pruned exactly as in the one-shot experiments.
- **What is trained.** All remaining weights are fine-tuned (full fine-tuning, not low-rank adapters).
- **Keeping sparsity fixed.** For unstructured masks, a gradient hook zeroes the gradient of every
  pruned weight. The mask is also re-applied after each optimizer step as a safeguard, which guarantees
  exact zeros. The hook alone already keeps them at zero: with zero gradients, Adam's moment estimates
  for those weights stay zero, and weight decay leaves a zero weight unchanged. Channel-pruned models were retrained before the switch to the shared library, with the removed channels sliced out (physically smaller matrices, so no mask is needed). Slicing and zeroing give the same function and the same kept channels, and `pruning.load_pruned_state_dict` loads these checkpoints into the zeroed layout. Sparsity
  is checked before every evaluation.
- **Data.** We retrain on the model's own training set, read sequentially from a random offset.
  Excluded: the 1,000 test routes and 2,000 validation routes, the latter used for loss monitoring.
- **Batching and optimization.**
  - Batches of 48 routes, matching the original training's 6 per GPU × 8 GPUs.
  - Routes are grouped by length within chunks of 64 batches to reduce padding. The batch order is
    shuffled.
  - AdamW (Loshchilov & Hutter, 2019) with weight decay 0.01 (as in the original training), gradient
    clipping at 1.0, bf16 mixed precision with fp32 master weights.
  - As in the original training code, the loss includes pad positions.
- **Schedule.** Linear warmup over the first 2% of steps, then cosine decay to 10% of the peak
  (Loshchilov & Hutter, 2017).
- **Budget.** 1M routes, about 1.1% of one epoch and 20.8k optimizer steps, the same for every model.
  The original training used a constant learning rate of 1e-4.
- **Learning rate.** Chosen by a pilot on Wanda 90%: 200k routes at each of {1e-5, 3e-5, 1e-4}, judged
  by held-out validation loss (0.547, 0.435 and 0.423). We use **1e-4** for all runs.
- **Evaluation points.**
  - After 0.5M routes: next-token, traversal, compression and distinction (300 trials each).
  - After 1M routes: the full suite with the trial counts above, including detours, illegal moves
    and sampled routes. The first runs predate the last two metrics, which were measured on their
    final checkpoints afterwards.
- **Seeds.** A retraining seed sets the data offset and dropout, and is shared across models, so
  models retrained with the same seed see the same routes in the same order (paired comparisons).
  The dense control and `wanda` 75% are retrained with three seeds (0, 1, 2), to test whether pruning
  plus retraining differs from the dense model given the same training. The other conditions use
  seed 0.

## Additional analysis: targeted pruning of attention heads and MLP neurons

Outside the shared spec. Here we ask whether removing specific units can remove false roads
specifically.
- **Units.** MLP neurons (307,200), removed by deleting them, and attention heads (1,200), removed by
  zeroing their Q, K, V columns and output-projection rows. The fraction *f* is of all units of that
  type in the model, ranked globally.
- **Cost score R.** The first-order Taylor estimate of each unit's importance for next-token loss
  (Molchanov et al., 2019). For neurons, mean |a · ∂NLL/∂a|; for heads, the mean |∂NLL/∂g| of a head
  gate g = 1 (Michel et al., 2019). Computed on 512 training routes.
- **Harm score B.**
  - *Neurons:* mean a · ∂Illegal/∂a, where Illegal is the probability mass on illegal moves. It is
    computed on 2,048 of the model's own sampled routes, up to each route's first illegal move. To
    first order, removing a unit with B > 0 lowers the illegal mass.
  - *Heads:* z(C) − z(D). C (or D) is how much opening the head's gate increases the mismatch between
    move predictions for prefix pairs that end at the same (or a different) intersection, along a
    shared 5-move continuation. High B means the head makes equivalent prefixes look different, which
    hurts compression.
- **Selection rules.**
  - `taylor_*`: the *k* = round(*f* · *N*) units with the lowest R.
  - `targeted_*`: among the 2*k* lowest-R units, the *k* with the highest B.
  - `harm_*`: the *k* units with the highest B, whatever their R.
  - `rand_*`: *k* random units (seeded); the size-matched control for `harm_*`.
- **Protocol.** One-shot screens at small fractions (`taylor`/`targeted`: 2, 5, 10%; `harm`/`rand`:
  0.5, 1, 2, 5%), with compression and distinction at 300 trials. The decision rules for retraining
  were fixed before each screen (see EXPERIMENTS.md).

## References

- Frantar, E., & Alistarh, D. (2023). SparseGPT: Massive language models can be accurately pruned in one-shot. *ICML*.
- Han, S., Pool, J., Tran, J., & Dally, W. J. (2015). Learning both weights and connections for efficient neural networks. *NeurIPS*.
- Li, H., Kadav, A., Durdanovic, I., Samet, H., & Graf, H. P. (2017). Pruning filters for efficient ConvNets. *ICLR*.
- Liu, S., Chen, T., Chen, X., Shen, L., Mocanu, D. C., Wang, Z., & Pechenizkiy, M. (2022). The unreasonable effectiveness of random pruning: Return of the most naive baseline for sparse training. *ICLR*.
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *ICLR*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Ma, X., Fang, G., & Wang, X. (2023). LLM-Pruner: On the structural pruning of large language models. *NeurIPS*.
- Michel, P., Levy, O., & Neubig, G. (2019). Are sixteen heads really better than one? *NeurIPS*.
- Molchanov, P., Mallya, A., Tyree, S., Frosio, I., & Kautz, J. (2019). Importance estimation for neural network pruning. *CVPR*.
- Nerode, A. (1958). Linear automaton transformations. *Proceedings of the AMS*, 9(4), 541–544.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI technical report.
- Sun, M., Liu, Z., Bair, A., & Kolter, J. Z. (2024). A simple and effective pruning approach for large language models. *ICLR*.
- Vafa, K., Chen, J. Y., Rambachan, A., Kleinberg, J., & Mullainathan, S. (2024). Evaluating the world model implicit in a generative model. *NeurIPS*. arXiv:2406.03689.
