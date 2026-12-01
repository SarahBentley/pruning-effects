# Effects of Pruning on Model Representations

## Introduction

Our project starts with a curiosity.

On the one hand, we've seen throughout this course that pruning larger models can retain the majority of task performance (measured in terms of prediction accuracy) while significantly reducing parameter count. In fact, sparsity in model weights is widely hypothesized to help with generalization (LeCun et al., 1989; Geman et al., 1992).

However, it is not clear how pruning affects other metrics for model performance, such as the quality of its representation. The rich literature spurred by the Platonic Representation Hypothesis (Huh et al., 2024) has, in contrast, suggested that scaling *up* a model's parameters or training data helps it converge to a "universal" representation. Furthermore, it has also been found that task-specific predictive accuracy can be misleading: high predictive accuracy can mask brittle representations, which can lead to poor predictive accuracy on related tasks (Vafa et al., 2024; Vafa et al., 2025).

Our project attempts to begin resolving these curiosities by studying the effects of pruning on model representations. In particular, our research question asks whether we can get the best of both worlds: **Can pruning preserve, or even improve, the representational quality of large models while maintaining their predictive accuracy?**

To answer this question, we evaluate the effects of pruning methods, including ones we've studied in the course, on metrics for model representation, as established in the world models (Vafa et al., 2024; Vafa et al., 2025) and Platonic Representation Hypothesis (Huh et al., 2024) literature.

## Proposed Methodology

We will evaluate the effects of four different pruning methods on three metrics for model representation quality. Then, we will run ablation studies to better understand our results.

### Pruning Methods

For each model, we will explore the following pruning approaches covered in class: random pruning (Liu et al., 2022), fine-grained pruning (Han et al., 2015), WANDA pruning (Sun et al., 2024), and channel pruning (He et al., 2017). If time permits, we will also explore extensions such as pruning with fine-tuning (Han et al., 2015; Frankle & Carlin, 2018) and representation-aware pruning methods (Pons et al., 2024). For each pruning method, we will evaluate the following sparsity levels: 0%, 25%, 50%, 75%, and 90%.

### Model Representation Metrics

We will use the following metrics for model representation quality, established in prior literature.

#### World Model Quality Metrics: Compression and Distinction

One way to assess a model's representation is to ask whether it has recovered the correct **world model**: a representation of the true, underlying process generating its training data. If so, one can conclude that its performance will generalize across any data coming from the same underlying world.

Vafa et al. (2024) establish two metrics for measuring whether a generative model has captured the true world model. They do so by considering instances where the underlying world can be formalized as a deterministic finite automaton (DFA). In this setting, a generative model has learned the correct world model if and only if it respects properties of the underlying DFA.

The first metric is *sequence compression*, which measures how often two partial sequences that lead to the same state in the underlying world model are allowed the same continuations by the generative model. The second metric is *sequence distinction*, which measures how often two partial sequences that lead to different states in the underlying world model are allowed distinct continuations by the generative model.

These metrics are distinct from predictive accuracy. The authors demonstrate, both theoretically and empirically, that a model can simultaneously predict a valid next token 99% of the time and have poor compression and distinction. The world model metrics provide a new dimension, distinct from next-token accuracy and perplexity, upon which we can evaluate the effects of pruning.

In accordance with Vafa et al. (2024), we will train a 1.5B parameter transformer in a toy setting: recovering the map of Manhattan -- the world model -- by training on turn-by-turn sequences of taxi rides through the city. We will measure compression and distinction before and after applying each pruning method to evaluate how pruning affects world model quality.

#### World Model Quality Metrics: Inductive Bias Probes

Another way to measure world model quality is through an inductive bias probe, as established by Vafa et al. (2025). The insight behind this metric is that a model's implicit world model is revealed by how it extrapolates from small amounts of data: if a model has learned a world model, it should have an inductive bias toward functions of that world model's state. For example, if a model pretrained on orbital trajectories has recovered Newtonian mechanics, fine-tuning it on a few examples should let it predict force vectors throughout new trajectories.

Unlike compression and distinction metrics, which assess a model's representation via its next-token prediction behavior, the inductive bias probe may reveal that a model that has perfect (i.e., 100%) next-token accuracy is able to do so without relying on the parsimonious state space that generates the task dataset.

The inductive bias probe tests whether a model has learned a world model by giving it many small synthetic datasets whose outputs are arbitrary functions of the world model's state, then checking whether its predictions on new inputs follow the state structure. When outputs are discrete, the probe includes two metrics. R-IB (respecting state) is the rate at which inputs in the same state receive matching predictions across datasets. D-IB (distinguishing state) is the rate at which inputs in different states receive different predictions. A model that predicts the same output for everything scores high on R-IB but low on D-IB.

We will evaluate the effects of pruning on world model quality using inductive bias probes on five classes of models (RNN, LSTM, Transformer, Mamba, and Mamba-2) trained on lattice (Liu et al., 2023) and Othello (Li et al., 2024) tasks.

#### Platonic Representation Metrics

Complementary to measuring world model quality, we will also assess whether pruning preserves the *universality* of the learned representations. This is motivated by the Platonic Representation Hypothesis (Huh et al., 2024), which proposes that models trained on different modalities (e.g. text vs image) converge towards a shared representation. This phenomena might suggest that the models are learning some "true" universal structure that exists in the world.

In our setting, we ask whether pruning preserves this representational similarity or destroys it. We will measure representational similarity using the mutual nearest-neighbors metric from Huh et al. (2024). For robustness, we will also compute Centered Kernel Alignment (CKA). We will evaluate these metrics on the same Wikipedia image-caption pairs as in the original paper.

For our experiments, we will use the Qwen3 and DINOv3 model families. We choose these models since they are modern analogues of the ones used in the original paper. If time permits, we will also explore the JEPA models from Balestriero et al. (2026).

As an additional extension, we can also evaluate representational similarity via a functional test: can we swap one model's learned representation for another's and maintain accuracy? Using the model stitching approach from Bansal et al. (2021), we can swap representations from pruned and unpruned models and evaluate resulting stitched model on a downstream classification task. As a hypothesis, we may expect that pruning destroys geometric representational similarity (nearest neighbors metric), but may preserve some functional interchangeability. We will investigate this extension if time permits.

## Plan of Execution

We organize the project into three complementary branches of investigation: (1) compression and distinction, (2) inductive bias probe, (3) representational similarity.

The first two evaluate the effect of pruning on how the model recovers underlying world structure. The third measures how pruning affects whether this learned representation is shared across different models spanning different modalities. Together, we hope to investigate how pruning affects model representations. Does it destroy meaningful or shared structure? Or is this preserved?

For each branch, we will use the same set of pruning methods (detailed above) and evaluate the respective representational metric before and after pruning.

**Roles:** Sarah will implement and measure the compression and distinction world model metrics. Peter will implement and measure the inductive bias probe world model metric. Rachel will implement and measure the representational similarity metric. All three will participate in the write-up.

## References

- Balestriero et al. (2026). Proving and Improving the Platonic Representation Hypothesis.
- Bansal et al. (2021). Revisiting Model Stitching to Compare Neural Representations.
- Frankle & Carlin (2018). The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks.
- Geman et al. (1992). Neural Networks and the Bias/Variance Dilemma.
- Han et al. (2015). Learning Both Weights and Connections for Efficient Neural Networks.
- He et al. (2017). Channel Pruning for Accelerating Very Deep Neural Networks.
- Huh et al. (2024). The Platonic Representation Hypothesis.
- LeCun et al. (1989). Optimal Brain Damage.
- Li et al. (2024). Emergent World Representations.
- Liu et al. (2022). The Unreasonable Effectiveness of Random Pruning.
- Liu et al. (2023). Transformers Learn Shortcuts to Automata.
- Pons et al. (2024). Effective Layer Pruning.
- Sun et al. (2024). A Simple and Effective Pruning Approach for Large Language Models (Wanda).
- Vafa et al. (2024). Evaluating the World Model Implicit in a Generative Model.
- Vafa et al. (2025). Has the AI Model Learned a World Model?
