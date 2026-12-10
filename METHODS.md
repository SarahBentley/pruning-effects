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

### Scope

We follow standard practice for pruning large language models (Sun et al., 2024; Frantar & Alistarh,
2023; Ma et al., 2023).

- **Unstructured methods** prune every linear layer inside the transformer blocks:
  - attention: the query, key and value projections and the output projection;
  - MLP: the up-projection (1,600 → 6,400) and the down-projection (6,400 → 1,600).
- **Treatment of the fused attention matrix.** GPT-2 stores Q, K and V as one matrix. We prune them as
  three separate matrices, matching how Llama-style models are pruned.
- **Not pruned:** embeddings, the language-model head (tied to the token embedding), LayerNorms and
  biases. Block linear weights are 99.5% of all parameters.
- **Sparsity is uniform.** Every pruned matrix gets the same sparsity *s*, so there is no per-layer
  allocation.
- **Sparsity levels:** *s* ∈ {25, 50, 75, 90}%.
- **No retraining in the one-shot experiments.** Weights are zeroed with no fine-tuning (see
  Retraining below).

### Methods

| Method | Score for weight $W_{ij}$ (input *j* → output *i*) or neuron *j* | Weights compared against each other | Reference |
|---|---|---|---|
| Random | uniform random | per matrix | Liu et al. (2022) |
| Magnitude | $\lvert W_{ij}\rvert$ | per matrix | Han et al. (2015) |
| Wanda (per matrix) | $\lvert W_{ij}\rvert \cdot \lVert X_j \rVert_2$ | per matrix | Sun et al. (2024), course-notebook variant |
| Wanda (per output) | $\lvert W_{ij}\rvert \cdot \lVert X_j \rVert_2$ | per output neuron | Sun et al. (2024), as in the paper |
| Channel (magnitude) | $\lVert W^{\text{down}}_{j,:} \rVert_2$ | MLP neurons within a layer | Li et al. (2017); Ma et al. (2023) |
| Channel (Wanda) | $\lVert X_j \rVert_2 \cdot \lVert W^{\text{down}}_{j,:} \rVert_2$ | MLP neurons within a layer | Sun et al. (2024), applied to neurons |

**Random pruning** (Liu et al., 2022) removes a uniformly random set of weights from each matrix. It is
the naive baseline. We use three mask seeds (0, 1, 2) and report their mean and range.

**Magnitude pruning** (Han et al., 2015) removes the weights with the smallest absolute value. It
assumes that small weights contribute little to the output.

**Wanda** (Sun et al., 2024; "pruning by Weights and activations") scales each weight's magnitude by
the norm of the input feature it multiplies, $\lVert X_j \rVert_2$.
- **How the norm is computed.** The norm is taken over all non-pad token positions of a small
  calibration set. A large weight on a feature that is almost always near zero contributes little and
  can be pruned. A small weight on a feature with large activations may matter.
- **No updates.** Wanda uses one forward pass and does not update any weights.
- **Calibration set.** 128 routes sampled uniformly from the training set (seed 0). These are disjoint
  from the held-out evaluation set. Input norms are recorded with forward hooks on every pruned
  layer of the dense model, in a single pass.
- **Two variants, differing in which weights compete:**
  - *Per output* (Wanda's default): each output neuron loses the same fraction *s* of its inputs.
  - *Per matrix* (the variant in our course notebook): one cut over the whole matrix.

  Sun et al. report that the per-output comparison is important for LLMs, so we test both.

In both unstructured granularities we prune exactly round(*s* · *N*) weights with the lowest scores,
where *N* is the size of the group compared.

**Channel (structured) pruning** removes whole MLP hidden neurons.
- **What is removed.** Removing neuron *j* deletes column *j* of the up-projection, its bias, and row
  *j* of the down-projection. The model becomes physically smaller.
- **How many.** Each layer keeps round((1 − *s*) · 6,400) neurons. Attention heads are not removed.
- **Magnitude score.** The L2 norm of the neuron's outgoing weights, i.e. how strongly it writes to
  the residual stream. This is the neuron-level analogue of L1/L2-norm filter pruning (Li et al., 2017).
- **Wanda score.** The magnitude score multiplied by the neuron's activation norm on the calibration
  set, as in Wanda. It prunes neurons with large weights that rarely fire.

**Equal parameter cost.** The MLP holds two-thirds of the block weights. Channel pruning at *s* of MLP
neurons therefore removes ≈ (2/3)·*s* of block weights. We plot every method against the
**fraction of block linear weights removed**, so structured and unstructured methods are compared at
equal parameter cost. *(Or: we plot nominal sparsity and note that channel pruning removes fewer
weights. Choose one and match the figures.)*

**MLP-only ablation.** To separate *where* channel pruning removes weights (only the MLP) from *how* (whole
neurons), we also run magnitude pruning restricted to the two MLP matrices. It touches the same
matrices as channel pruning but removes individual weights.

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

| Metric | Trials | Other settings |
|---|---|---|
| Next-token | 1,000 sequences (≈50k positions) | top-1 |
| Valid traversals | 1,000 prompts | greedy, max length 100 |
| Compression | 1,000 | 30 model suffixes, ε = 0.01 |
| Distinction | 1,000 state pairs | 30 model suffixes, true-boundary suffix length ≤ 5, ε = 0.01 |
| Detours | 100 per (type, *p*) | *p* ∈ {0.01, 0.1, 0.5, 0.75}, random / adversarial |

## Retraining after pruning

To test whether damage to the world model can be repaired, we retrain three models: Wanda (per
output) at 90%, channel (magnitude) at 90%, and the dense model as a control. The control separates
recovery from the effect of extra training alone.

- **Starting point.** Each model is pruned exactly as in the one-shot experiments.
- **What is trained.** All remaining weights are fine-tuned (full fine-tuning, not low-rank adapters).
- **Keeping sparsity fixed.** For unstructured masks, a gradient hook zeroes the gradient of every
  pruned weight. The mask is also re-applied after each optimizer step as a safeguard, which guarantees
  exact zeros. The hook alone already keeps them at zero: with zero gradients, Adam's moment estimates
  for those weights stay zero, and weight decay leaves a zero weight unchanged. Channel-pruned models are physically smaller and need no mask. Sparsity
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
  by held-out validation loss (0.547, 0.435 and 0.423). We use **1e-4** for all three runs.
- **Evaluation points.**
  - After 0.5M routes: next-token, traversal, compression and distinction (300 trials each).
  - After 1M routes: the full suite with the trial counts above, including detours.
  - One retraining seed per condition.

## References

- Frantar, E., & Alistarh, D. (2023). SparseGPT: Massive language models can be accurately pruned in one-shot. *ICML*.
- Han, S., Pool, J., Tran, J., & Dally, W. J. (2015). Learning both weights and connections for efficient neural networks. *NeurIPS*.
- Li, H., Kadav, A., Durdanovic, I., Samet, H., & Graf, H. P. (2017). Pruning filters for efficient ConvNets. *ICLR*.
- Liu, S., Chen, T., Chen, X., Shen, L., Mocanu, D. C., Wang, Z., & Pechenizkiy, M. (2022). The unreasonable effectiveness of random pruning: Return of the most naive baseline for sparse training. *ICLR*.
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *ICLR*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Ma, X., Fang, G., & Wang, X. (2023). LLM-Pruner: On the structural pruning of large language models. *NeurIPS*.
- Nerode, A. (1958). Linear automaton transformations. *Proceedings of the AMS*, 9(4), 541–544.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI technical report.
- Sun, M., Liu, Z., Bair, A., & Kolter, J. Z. (2024). A simple and effective pruning approach for large language models. *ICLR*.
- Vafa, K., Chen, J. Y., Rambachan, A., Kleinberg, J., & Mullainathan, S. (2024). Evaluating the world model implicit in a generative model. *NeurIPS*. arXiv:2406.03689.
