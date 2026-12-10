# pruning-representation

Does pruning preserve the cross-modal representational alignment described by the
Platonic Representation Hypothesis (Huh et al., 2024)? We prune Qwen3 (language) and
DINOv3 (vision) models and measure mutual-kNN and CKA alignment on the WIT
image–caption pairs used in the original paper (`minhuh/prh`, `wit_1024`).

Part of the 6.5940 final project (representational-similarity branch).

## Layout

| file | what it does |
|---|---|
| `metrics.py` | mutual k-NN, CKA, outlier clamping, max over layer pairs. Re-implements the conventions of [platonic-rep](https://github.com/minyoungg/platonic-rep); verified to match its scores exactly |
| `standardized_pruning.py` | the shared pruning library, verbatim from `main` (unstructured and MLP-channel methods) |
| `prune.py` | wraps `standardized_pruning.prune` for this branch: method names, calibration data, achieved-sparsity report |
| `models.py` | model registry, loading, layerwise pooled features (LLM: mean over tokens; ViT: CLS per block) |
| `extract.py` | prune a model and cache features → `features/<model>/<method>_s<sparsity>_seed<seed>.pt` |
| `evals.py` | WikiText-2 perplexity + bits-per-byte (LLMs), run inside `extract.py` |
| `align.py` | score feature files against each other → appends to `results/alignment.csv` (`--overwrite` to replace) |
| `calib.py` | Wanda calibration batches: C4 (`wanda-c4`, as in Sun et al.) or ImageNet train images (`wanda-in`); eval sets |
| `eval_imagenet.py` | ImageNet k-NN top-1 for (pruned) vision models → `results/imagenet/<model>/<method>.csv` |
| `plot_phase2_sizes.py` | phase-2 figures (sparsity, capability, Pareto) and derived CSVs (collapse, capability line, frontier) |
| `plot_phase1.py` | phase-1 figure: alignment vs. LM score (Huh et al. Fig. 3) + LLM×ViT grid |
| `slurm/` | job scripts + launchers; `manage.py` is the phase-2 job manager (idempotent, resubmits failures) |
| `methods/decisions.md` | ranked log of implementation choices not fixed by the proposal |

## Setup (Engaging)

```bash
module load miniforge
conda create -n pruning-rep python=3.11 -y && conda activate pruning-rep
pip install -r requirements.txt
hf auth login            # DINOv3 is gated: request access on its HF page first
python tests/test_metrics.py
```

## Working on Engaging

Code lives on GitHub; clone it on the cluster and work there (e.g. Claude Code inside `tmux`
on a login node). Submit heavy work with `sbatch`/`salloc`, not on the login node.
Commit `results/alignment.csv` on the cluster and `git pull` locally to look at results;
`features/` and `logs/` stay on the cluster.

## Phase 1: replicate Huh et al. with dense models

```bash
bash slurm/phase1.sh     # 11 extraction jobs, then 3 alignment jobs (cross-modal, LLM-LLM, ViT-ViT)
python plot_phase1.py --metric mutual_knn && python plot_phase1.py --metric cka
```

## Phase 2: pruned models

```bash
python slurm/manage.py --dry  # status of every extraction / ImageNet / alignment unit
python slurm/manage.py        # submit whatever is missing (run repeatedly until it prints ALL DONE)
sbatch slurm/phase2_extras.sbatch   # embeddings-only baseline, dense pairs on sets 1/2/coco5k, k = 5/20 check
python plot_phase2_sizes.py && python plot_phase2_sizes.py --metric cka
```

Configs per model (82): magnitude, Wanda (calibrated on C4 for Qwen3 / ImageNet for DINOv3), random (3 seeds), and the
MLP-channel versions of each, at sparsity 5, 10, 15, 20, 25, 50, 75, 90%, plus `zero` and `ch-zero`. Eval set 0 for
all 11 models; sets 1/2 (error bars) and COCO-5k (robustness) for Qwen3-14B and DINOv3 ViT-7B. Write-up:
`results/reports/phase2.md`. Pre-standardization results: `results_legacy/`.

Outputs: `results/phase2_cross_llm.csv` (pruned Qwen3 vs. dense DINOv3), `phase2_cross_vit.csv`
(pruned DINOv3 vs. dense Qwen3), and `phase2_drift.csv` (pruned vs. its own dense model, matched layers).
The cross CSVs carry two scores: `score` = max over layer pairs (Huh et al.), and `score_fixed` = at the
layer pair that was best for the two dense models (`layer_{x,y}_fixed`, looked up in `results/phase1_cross.csv`
via `align.py --fixed-from`). A collapsed model's max score falls back to shallow, near-embedding layers;
the fixed score doesn't. Figures show both as two rows.

## Run

```bash
# 1. features (one GPU job per model × method × sparsity)
bash slurm/sweep.sh qwen3-0.6b dinov3-vitb16

# 2. cross-modal alignment: pruned LLMs vs. dense DINOv3 (max over layer pairs)
python align.py --x features/qwen3-0.6b/*.pt --y features/dinov3-vitb16/none_s0.00_seed0.pt

# 3. drift: pruned vs. its own dense model (matched layers)
python align.py --x features/qwen3-0.6b/*.pt --y features/qwen3-0.6b/none_s0.00_seed0.pt --pairing diag
```

Each feature file also stores `achieved_sparsity` and, for LLMs, `lm_loss` on the
captions, so collapse at high sparsity is visible next to the alignment scores.

## Notes / TODO

- Wanda calibration: 128 captions/images from `wit_4096` that are not in the eval set,
  with norms collected in one pass through the dense model (not layer-by-layer).
- Vision capability: ImageNet k-NN top-1 (`eval_imagenet.py`).
- HellaSwag (transfer task for pruned LLMs): not yet implemented.
