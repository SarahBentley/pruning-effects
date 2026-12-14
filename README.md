# Pruning and representational alignment

Code and results for the representational-alignment part of the 6.5940 project *Effects of Pruning on Model
Representations* (branch `rachel-alignment`).

- **PRH replication.** Cross-modal alignment of dense Qwen3 (0.6B–14B) and DINOv3 (ViT-S to ViT-7B) models, following
  Huh et al. (2024). Report: [`results/reports/prh_replication.md`](results/reports/prh_replication.md)
- **Pruning effects.** Alignment of pruned models (magnitude, Wanda, random; unstructured and MLP channel) with the
  dense model of the other modality, next to task performance, and recovery by continued pretraining. Report:
  [`results/reports/pruning_effects.md`](results/reports/pruning_effects.md)

## Setup

```bash
conda create -n pruning-rep python=3.11 -y && conda activate pruning-rep
pip install -r requirements.txt
```

`requirements.txt` lists the exact versions used, in comments.

## Rebuild the figures (CPU only)

All results are committed in `results/`, so the figures can be rebuilt without a GPU or any model downloads:

```bash
bash reproduce.sh         # every figure in figures/ (png + pdf), ~3 min
bash reproduce.sh test    # unit tests, ~5 min
```

Set `PYTHON=/path/to/python` if `python` is not the environment above.

| figures | script |
|---|---|
| `prh_*` | `plot_prh.py`, `plot_prh_vit7b.py` |
| `pruning_sparsity_combined*`, `pruning_frontier_*` | `plot_pruning_sizes.py` |
| `pruning_dualaxis_*` | `plot_dualaxis.py` |
| `pruning_hs_alignment_*` | `plot_hs_alignment.py` |
| `pruning_acc_alignment_*` | `plot_acc_alignment.py` |
| `pruning_coco5k_*` | `plot_coco.py` |
| `recover_*` | `plot_recover.py` |

Alignment figures are made for both metrics (`_mutual_knn`, `_cka`).

## Rerun the experiments (Slurm, GPU)

Before running:

1. **Hugging Face access.** Run `hf auth login`. DINOv3 models and `ILSVRC/imagenet-1k` are gated, so request access
   on their Hugging Face pages first.
2. **COCO-5k.** Download
   [`nlphuji/mscoco_2014_5k_test_image_text_retrieval`](https://huggingface.co/datasets/nlphuji/mscoco_2014_5k_test_image_text_retrieval)
   and set `COCO5K_DIR` in `calib.py` to its location.
3. **Cluster settings.** The job scripts were written for MIT Engaging. Change the `#SBATCH -p` partition lines and
   `HF_HOME` (default `~/orcd/pool/hf`) if needed.

Then:

```bash
bash reproduce.sh experiments [sbatch args, e.g. -p <partition>]
```

This submits each step, waits for it to finish, and then rebuilds the figures. It runs for days, so start it in
`tmux` or `screen`. Finished work is skipped, so the command can be rerun after an interruption. Each step can also
be run on its own:

| step | what it does | script |
|---|---|---|
| 0 | parameter counts | `param_counts.py` |
| 1 | dense features, WikiText-2 and ImageNet k-NN for all 11 models; all pairwise alignments | `slurm/prh.sh` |
| 2 | pruning sweep: features, perplexity, ImageNet k-NN, HellaSwag and alignment for every config | `slurm/manage.py` (`--dry` shows what is left) |
| 3 | embeddings-only baseline, k = 5/20, bootstrap standard errors | `slurm/pruning_extras.sbatch`, `slurm/bootstrap.sbatch` |
| 4 | recovery: tokenize FineWeb-Edu, continued pretraining runs | `slurm/recover.sh` |
| 5 | figures | `reproduce.sh figures` |

Most of the compute is step 2. Qwen3-14B and ViT-7B need an 80 GB GPU.

Features (`features*/`), tokenized data (`data/`), checkpoints and logs are not committed. The experiment steps
recreate them.

## Code

| file | purpose |
|---|---|
| `models.py` | model list; per-layer features (LLM: mean over tokens; ViT: CLS token) |
| `metrics.py` | mutual k-NN and linear CKA, as in [platonic-rep](https://github.com/minyoungg/platonic-rep) |
| `standardized_pruning.py`, `pruning_spec.md` | the team's shared pruning library and spec (same as `main`) |
| `prune.py`, `calib.py` | method names, Wanda calibration data (C4 / ImageNet), eval sets |
| `extract.py` | prune a model and save its features |
| `align.py` | alignment between saved features (best layer pair, and fixed dense layers) |
| `evals.py`, `eval_lm.py`, `eval_imagenet.py` | WikiText-2 perplexity, HellaSwag, ImageNet k-NN accuracy |
| `bootstrap.py` | paired bootstrap standard errors |
| `param_counts.py` | parameter counts for effective model size |
| `prepare_fineweb.py`, `recover.py` | FineWeb-Edu tokenization; continued pretraining with a fixed pruning mask |
| `plot_*.py` | figures |
| `methods/` | pruning details (`pruning.md`) and a log of implementation choices (`decisions.md`) |

## References

- Huh, Cheung, Wang, Isola. *The Platonic Representation Hypothesis.* ICML 2024.
- Sun, Liu, Bair, Kolter. *A Simple and Effective Pruning Approach for Large Language Models.* ICLR 2024.
- Qwen Team. *Qwen3 Technical Report.* 2025.
- Siméoni et al. *DINOv3.* 2025.
