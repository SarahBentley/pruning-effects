# The Effects of Pruning on Model Representations

Sarah Bentley, Rachel Li, Peter G. Chang · MIT 6.5940 (TinyML and Efficient Deep Learning) final project

## Abstract

Pruning can remove most of a model's weights while retaining most of its predictive accuracy.
However, whether a model has learned a good representation of the process that generated the data
is often a separate question from how accurate its predictions are. We apply random, magnitude,
Wanda, and channel pruning, with and without retraining, and measure representation quality in
three ways: the compression and distinction of a transformer model trained on turn-by-turn taxi
routes through Manhattan ([Vafa et al., 2024](https://arxiv.org/abs/2406.03689)); inductive bias
probes of transformers trained on a lattice task and Othello games
([Vafa et al., 2025](https://arxiv.org/abs/2507.06952)); and the representational alignment between
Qwen3 language models and DINOv3 vision models ([Huh et al., 2024](https://arxiv.org/abs/2405.07987)).
In every case, we find that predictive accuracy is a poor predictor of representation quality of
the pruned model. Instead, moderate pruning can preserve representational quality, or even improve
it, while higher levels of sparsity reliably lead to representational collapse. Retraining the
pruned model on the training task for a small number of steps reliably restores the predictive
accuracy for all sparsity levels; it also restores the representation quality, but less
consistently across the metrics and tasks. Representation quality is therefore an important axis on
which pruned models should be evaluated.

## Repository

| Path | Contents |
|---|---|
| [`standardized_pruning.py`](standardized_pruning.py), [`pruning_spec.md`](pruning_spec.md) | The pruning library all three experiments share: random, magnitude, Wanda and channel pruning, with the same conventions for every model |
| [`tests/`](tests/) | Tests of the pruning library (`pytest tests/`) |
| [`experiments/compression_distinction/`](experiments/compression_distinction/) | Compression and distinction (Manhattan taxi routes) |
| [`experiments/inductive_bias_probe/`](experiments/inductive_bias_probe/) | Inductive bias probes (lattice and Othello) |
| [`experiments/representational_alignment/`](experiments/representational_alignment/) | Representational alignment (Qwen3 and DINOv3) |

Each experiment folder is self-contained: it has its own environment, its saved results, and one
script that either rebuilds its figures from those results or reruns the experiments. Run each from
inside its folder; the folder READMEs have the details.

## Reproducing everything

```bash
./run_all.sh                            # rebuild every figure from the saved results (CPU, ~5 min)
./run_all.sh experiments [sbatch args]  # rerun all three experiments on Slurm, then rebuild the figures
```

Both modes call each experiment folder's own script, so first set up each folder's environment as
described below. `experiments` also checks each folder's one-time setup (data, storage paths,
access) and stops with a list of anything missing. It runs the three experiments in parallel, takes
several days, and waits for its Slurm jobs, so start it inside `tmux` or `screen`. Logs go to
`logs/`.

## Experiments

### Compression and distinction

Prunes the 1.5B-parameter transformer of Vafa et al. (2024) and measures next-token accuracy,
compression, distinction, valid traversals and detours, with and without retraining. Also
reconstructs the street map each model implies.

```bash
cd experiments/compression_distinction
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt gdown
./run_all.sh figures      # rebuild the figures from the saved results (CPU, ~1 min)
```

To rerun the experiments, download the data and checkpoint (~33 GB; commands in the
[folder README](experiments/compression_distinction/README.md)), then run `./run_all.sh` on Slurm or
`./run_all.sh --local` on one GPU. The full run takes about 130 GPU-hours.

### Inductive bias probes

Pretrains 85M-parameter GPT models on a lattice task and Othello games, prunes them, and measures
them with the inductive bias probe of Vafa et al. (2025), with and without retraining.

```bash
cd experiments/inductive_bias_probe
./reproduce.sh            # redraw the figures from the saved results (CPU, ~1 min); sets up the uv environment
```

To rerun the experiments, copy `env.sh.example` to `env.sh`, set `PRUNEIB_ROOT` (~90 GB of
storage), and run `./reproduce.sh --full --slurm`, or `./reproduce.sh --full` on the local GPU. This
takes about 210 GPU-hours.

### Representational alignment

Prunes Qwen3 language models and DINOv3 vision models and measures how well their representations
align (mutual nearest neighbors and CKA), as in Huh et al. (2024).

```bash
cd experiments/representational_alignment
conda create -n pruning-rep python=3.11 -y && conda activate pruning-rep
pip install -r requirements.txt
bash reproduce.sh         # rebuild the figures from the saved results (CPU, ~2 min)
```

To rerun the experiments (Slurm, several GPU-days), log in to Hugging Face with access to DINOv3
and ImageNet, and download COCO-5k (see the
[folder README](experiments/representational_alignment/README.md)). Then run
`bash reproduce.sh experiments [sbatch args]`.
