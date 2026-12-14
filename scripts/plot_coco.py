"""COCO-5k robustness figure: alignment vs. sparsity for the headline pair, on COCO (solid) and WIT (faint dashed).

    python scripts/plot_coco.py [--metric mutual_knn|cka]

Columns: pruned Qwen3-14B vs. dense DINOv3 ViT-7B; pruned ViT-7B vs. dense Qwen3-14B.
Rows: unstructured pruning (x = sparsity); MLP channel pruning (x = channel fraction c).
Colour = pruning method (Wanda calibrated on C4 for Qwen3, ImageNet for DINOv3); random: mean over 3 seeds.
Alignment at the fixed layers chosen on WIT. Solid: COCO Karpathy 5k test split (5,000 pairs); faint dashed: WIT eval
set 0 (1,024 pairs). Grey dotted line: COCO embeddings-only floor (every block weight zeroed).

Output: figures/pruning_coco5k_<metric>.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

p = argparse.ArgumentParser()
p.add_argument("--metric", default="mutual_knn", choices=["mutual_knn", "cka"])
p.add_argument("--out", default="figures")
args = p.parse_args()
MET = args.metric
MNAME = {"mutual_knn": "mutual k-NN", "cka": "CKA"}[MET]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"magnitude": "#0077BB", "wanda": "#EE7733", "random": "#CC3311"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

LLM, VIT = "qwen3-14b", "dinov3-vit7b16"
# (pruned model, dense partner, file stem, Wanda calibration, panel title)
PAIRS = [(LLM, VIT, "llm", "c4", "Pruned Qwen3-14B vs Dense DINOv3-7B"),
         (VIT, LLM, "vit", "in", "Pruned DINOv3-7B vs Dense Qwen3-14B")]


def curves(stem, model, partner, coco):
    pre = "results/pruning_coco5k" if coco else "results/pruning"
    d = pd.read_csv(f"{pre}_cross_{stem}.csv")
    d = d[(d.metric == MET) & (d.model_x == model) & (d.model_y == partner) & (d.sparsity_x < 1)]
    return d.groupby(["method_x", "sparsity_x"]).score_fixed.mean()


def dense_score(model, partner, coco):
    if coco:
        d = pd.read_csv("results/pruning_coco5k_dense.csv")
        d = d[d.metric == MET]
        q, v = (model, partner) if model == LLM else (partner, model)
        return d[(d.model_x == q) & (d.model_y == v)].score_fixed.iloc[0]
    d = pd.read_csv("results/prh_cross.csv")
    d = d[d.metric == MET]
    q, v = (model, partner) if model == LLM else (partner, model)
    return d[(d.model_x == q) & (d.model_y == v)].score.iloc[0]


def floor(stem, model, partner):
    d = pd.read_csv(f"results/pruning_coco5k_zero_{stem}.csv")
    return d[(d.metric == MET) & (d.model_x == model) & (d.model_y == partner)].score_fixed.mean()


fig, axes = plt.subplots(2, 2, figsize=(7, 5.4), sharey=True, layout="constrained")
for c, (model, partner, stem, cal, title) in enumerate(PAIRS):
    coco, wit = curves(stem, model, partner, True), curves(stem, model, partner, False)
    d_coco, d_wit = dense_score(model, partner, True), dense_score(model, partner, False)
    fl = floor(stem, model, partner)
    for r, pre in enumerate(("", "ch-")):
        ax = axes[r, c]
        for meth, col in COL.items():
            k = pre + (f"wanda-{cal}" if meth == "wanda" else meth)
            for src, d0, style in ((wit, d_wit, dict(lw=1.1, ls="--", alpha=0.35, ms=0)),
                                   (coco, d_coco, dict(lw=1.6, ms=3.5, marker="o"))):
                if k not in src.index.get_level_values(0):
                    continue
                e = src.loc[k].sort_index()
                ax.plot(np.r_[0, e.index.values], np.r_[d0, e.values], color=col, **style)
        ax.axhline(fl, color=MUTED, lw=1, ls=":")
        ax.grid(color=GRID, lw=0.8)
        ax.set_xlim(-0.03, 0.93)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9])
        if r == 0:
            ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_xlabel("channel fraction c (MLP channel pruning)" if pre else "sparsity (unstructured pruning)")
        if c == 0:
            ax.set_ylabel(f"alignment ({MNAME})")
h = [Line2D([], [], color=col, lw=1.6, marker="o", ms=4, label=lab)
     for lab, col in (("magnitude", COL["magnitude"]), ("Wanda (C4 / ImageNet)", COL["wanda"]),
                      ("random", COL["random"]))]
h += [Line2D([], [], color=INK, lw=1.6, label="COCO-5k"),
      Line2D([], [], color=INK, lw=1.1, ls="--", alpha=0.35, label="WIT (main eval set)"),
      Line2D([], [], color=MUTED, lw=1, ls=":", label="COCO embeddings-only floor")]
fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False, fontsize=8.5)
fig.suptitle("Alignment vs Sparsity on COCO-5k", fontsize=11)
os.makedirs(args.out, exist_ok=True)
name = f"{args.out}/pruning_coco5k_{MET}"
for ext in ("png", "pdf"):
    fig.savefig(f"{name}.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)
print("saved", name + ".png")
