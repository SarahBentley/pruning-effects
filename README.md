# Pruning and the Platonic Representation Hypothesis

Does pruning a model preserve its cross-modal representational alignment, the convergence between language and
vision models described by the Platonic Representation Hypothesis (PRH; Huh et al., 2024)?

This branch (`rachel-alignment`) holds the representational-alignment part of the 6.5940 project
*Effects of Pruning on Model Representations*. It has two parts:

1. **PRH replication.** Replicates Huh et al. (2024), Fig. 3, with modern dense models: Qwen3 (5 sizes, 0.6B–14B)
   and DINOv3 (6 sizes, ViT-S to ViT-7B). Alignment is mutual k-NN (k = 10) and linear CKA on the WIT image–caption
   pairs of the original paper. → [`results/reports/prh_replication.md`](results/reports/prh_replication.md)
2. **Pruning effects on the PRH.** Prunes every model (magnitude, Wanda, random; unstructured and MLP-channel; 5–90%
   sparsity), and measures the alignment of each pruned model with the dense model of the other modality next to its
   task performance (WikiText-2 perplexity, HellaSwag, ImageNet k-NN). A follow-up asks whether continued
   pretraining lets a pruned model recover its alignment. →
   [`results/reports/pruning_effects.md`](results/reports/pruning_effects.md)

## Main results

- **The PRH replicates.** Alignment with DINOv3 ViT-7B rises with language-model quality: mutual k-NN 0.123 for
  Qwen3-0.6B to 0.161 for Qwen3-14B. It also rises with vision-model size (except ViT-H+, which aligns below ViT-L), and the trend holds on COCO-5k.
- **Alignment survives moderate pruning.** Up to 50% unstructured sparsity, magnitude and Wanda change alignment by
  at most 0.009 (Qwen3-14B) and 0.002 (ViT-7B). Vision models hold out longer than language models.
- **Alignment can come apart from task performance.** Magnitude pruning of Qwen3-14B to 50% raises perplexity from
  6.4 to 303 but leaves alignment unchanged. That model is still better aligned than the dense Qwen3-0.6B.
- **Pruning does not beat scaling down.** The Pareto frontier of alignment vs. parameter count with pruned models
  matches the dense frontier within noise; it does not move past it. Pruned below half its size, a large model is
  worse aligned than a dense model of the same size.
- **Recovery is partial.** Qwen3-1.7B pruned to Qwen3-0.6B's size and retrained on 1B tokens gets back to the
  original 0.6B's alignment (0.126 vs. 0.123) but stays well below the 1.7B it came from (0.145).

<p align="center">
  <img src="figures/prh_vs_vit7b.png" width="720"><br>
  <em>PRH replication: alignment of each dense Qwen3 with DINOv3 ViT-7B vs. language-model quality.</em>
</p>
<p align="center">
  <img src="figures/pruning_sparsity_combined_mutual_knn.png" width="720"><br>
  <em>Pruning effects: alignment vs. sparsity for pruned Qwen3 (top) and pruned DINOv3 (bottom).</em>
</p>

## Quick start: reproduce the figures

All results are committed as CSVs (`results/`), so the figures can be rebuilt on any machine without a GPU:

```bash
conda create -n pruning-rep python=3.11 -y && conda activate pruning-rep
pip install -r requirements.txt
bash reproduce.sh            # rebuilds every figure in figures/ (png + pdf), ~3 min on a CPU
bash reproduce.sh test       # unit tests: alignment metrics and the pruning library (~5 min)
```

## Rerun every experiment

```bash
hf auth login                # DINOv3 is gated: request access on its Hugging Face page first
bash reproduce.sh experiments [extra sbatch args, e.g. -p <partition>]
```

This one command runs the whole pipeline on a Slurm cluster and then rebuilds the figures. It submits the jobs,
waits for them, and goes on to the next step:

| step | what runs | script |
|---|---|---|
| 1 | PRH replication: dense features + WikiText-2 for 11 models, all pairwise alignments, dense ImageNet k-NN, dense features on eval sets 1, 2 and COCO-5k | `slurm/prh.sh` |
| 2 | pruning sweep: 82 configs × 11 models (features, perplexity, ImageNet k-NN, alignment), eval sets 1/2 and COCO-5k for the headline models, HellaSwag for every Qwen3 config | `slurm/manage.py` |
| 3 | extra alignment rows (embeddings-only baseline, k = 5/20) and bootstrap error bars | `slurm/pruning_extras.sbatch`, `slurm/bootstrap.sbatch` |
| 4 | recovery: tokenize FineWeb-Edu, 8 retraining runs to 100M tokens, 3 continued to 1B | `slurm/recover.sh` |
| 5 | figures | `reproduce.sh figures` |

Notes:
- **Compute.** Several GPU-days in total, most of it step 2. The largest models (Qwen3-14B, ViT-7B) need an 80 GB
  GPU.
- **Long-running.** The command waits on the queue, so start it inside `tmux`/`screen` on a login node.
- **Resumable.** Finished work is skipped, so rerunning the command after an interruption picks up where it stopped.
- **Cluster-specific settings.** The job scripts were written for MIT Engaging. The partition names in the
  `#SBATCH -p` lines, and `HF_HOME` (default `~/orcd/pool/hf`), may need changing for another cluster.
- **Single steps.** Each step can also be run on its own with the script in the table. For example,
  `python slurm/manage.py --dry` reports what the pruning sweep still has to do.

## Repository layout

| path | contents |
|---|---|
| `metrics.py` | mutual k-NN, CKA, outlier clamping, max over layer pairs. Matches [platonic-rep](https://github.com/minyoungg/platonic-rep) exactly |
| `models.py` | model registry; layerwise features (LLM: mean over tokens; ViT: CLS token per block) |
| `standardized_pruning.py`, `pruning_spec.md` | the team's shared pruning library and its spec, verbatim from `main` |
| `prune.py`, `calib.py` | method names and calibration data (Wanda on C4 for Qwen3, ImageNet for DINOv3); eval sets |
| `extract.py` | prune a model and cache its features → `features/<model>/<method>_s<sparsity>_seed<seed>.pt` |
| `align.py` | alignment between feature files (max over layer pairs, and at fixed layers) |
| `evals.py`, `eval_lm.py`, `eval_imagenet.py` | WikiText-2 perplexity, HellaSwag (lm-eval), ImageNet k-NN accuracy |
| `bootstrap.py` | paired item-bootstrap standard errors |
| `param_counts.py` | parameter counts used for effective model size |
| `recover.py`, `prepare_fineweb.py` | continued pretraining of a pruned model with a fixed mask; FineWeb-Edu tokenization |
| `plot_*.py` | figures: `plot_prh*.py` (PRH replication), the rest pruning effects |
| `reproduce.sh` | the one command for figures, tests and the full pipeline |
| `slurm/` | job scripts and launchers |
| `results/` | all results as CSV (`prh_*`, `pruning_*`, `imagenet/`, `hellaswag/`, `recover/`, `bootstrap/`) and the two reports in `results/reports/` |
| `figures/` | every figure, png and pdf |
| `methods/` | `pruning.md` (pruning details), `decisions.md` (implementation choices and why) |
| `tests/` | unit tests |

Large intermediate files are not committed: cached features (`features*/`), tokenized data (`data/`), model
checkpoints and logs. `reproduce.sh experiments` recreates them.

## References

- Huh, Cheung, Wang, Isola. *The Platonic Representation Hypothesis.* ICML 2024.
- Sun, Liu, Bair, Kolter. *A Simple and Effective Pruning Approach for Large Language Models* (Wanda). ICLR 2024.
- Qwen Team. *Qwen3 Technical Report.* 2025. Siméoni et al. *DINOv3.* 2025.
