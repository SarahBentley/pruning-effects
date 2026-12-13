"""Alignment vs. HellaSwag accuracy for pruned Qwen3, one panel per model size, coloured by pruning method.

    python plot_hs_alignment.py [--metric mutual_knn|cka]

x: HellaSwag zero-shot accuracy (acc_norm, full validation set; higher = better); dotted line = chance (0.25).
y: alignment with dense DINOv3 ViT-7B at the fixed layers, eval set 0.
Each method's line runs from the dense model (star) through 5% -> 90% sparsity. Random: mean over 3 seeds.
Split by model size: Qwen3-8B and 14B (main text) and Qwen3-0.6B, 1.7B, 4B (appendix); unstructured and MLP channel.

Output: figures/pruning_hs_alignment_{large,small}[_channel]_<metric>.{png,pdf}
"""
import argparse
import glob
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
MODELS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b"]
NICE = dict(zip(MODELS, ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]))
BASE = {"magnitude": ("magnitude", "#0077BB"), "wanda-c4": ("Wanda-C4", "#EE7733"), "random": ("random", "#CC3311")}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

d = pd.read_csv("results/pruning_cross_llm.csv")
d = d[(d.metric == MET) & (d.model_y == "dinov3-vit7b16") & ~d.method_x.isin(["wanda", "ch-wanda"])].copy()  # Wanda-WIT: removed
hs = pd.concat([pd.read_csv(f) for f in glob.glob("results/hellaswag/*/*.csv")])
hs = hs.assign(acc=1 - hs.acc_norm)[["model", "method", "sparsity", "seed", "acc"]]  # error rate: 1 - accuracy
d = d.merge(hs, left_on=["model_x", "method_x", "sparsity_x", "seed_x"], right_on=["model", "method", "sparsity", "seed"])
g = d.groupby(["model_x", "method_x", "sparsity_x"]).agg(align=("score_fixed", "mean"), acc=("acc", "mean"))
dense_acc = hs[hs.method == "none"].set_index("model").acc
p1 = pd.read_csv("results/prh_cross.csv")
dense = p1[(p1.metric == MET) & (p1.model_y == "dinov3-vit7b16")].set_index("model_x")

GROUPS = {"large": ["qwen3-8b", "qwen3-14b"], "small": ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b"]}


def figure(ch, tag):
    pre = "ch-" if ch else ""
    models = GROUPS[tag]
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models) + 0.6, 3.2), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, m in zip(axes.flat, models):
        x0, y0 = 1 - dense_acc[m], dense.score[m]
        for meth, (lab, col) in BASE.items():
            k = pre + meth
            if (m, k) not in g.index.droplevel(2):
                continue
            e = g.loc[(m, k)].sort_index()
            x, y = np.r_[x0, 1 - e.acc.values], np.r_[y0, e["align"].values]
            ax.plot(x, y, color=col, lw=1.4, alpha=0.9, zorder=2)
            ax.scatter(x[1:], y[1:], s=22, zorder=3, color=col)
        ax.scatter([x0], [y0], marker="*", s=150, color=INK, zorder=5)
        ax.axvline(0.25, color=MUTED, lw=1, ls=":", zorder=1)
        ax.set_xlim(0.2, 0.85)
        ax.set_xticks([0.25, 0.4, 0.6, 0.8])
        ax.set_title(NICE[m], fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.set_xlabel("HellaSwag accuracy (zero-shot)")
    axes[0, 0].set_ylabel(f"alignment ({MNAME})")
    h = [Line2D([], [], color=c, lw=1.4, marker="o", ms=5, label=("channel " + l) if ch else l) for l, c in BASE.values()]
    h += [Line2D([], [], ls="none", marker="*", ms=11, color=INK, label="dense"),
          Line2D([], [], color=MUTED, lw=1, ls=":", label="chance (0.25)")]
    fig.legend(handles=h, loc="outside lower center", ncol=3 if len(models) == 2 else 5, frameon=False, fontsize=8.5)
    fig.suptitle("Pruned Language Model Alignment vs HellaSwag Accuracy" + (" (MLP Channel Pruning)" if ch else "")
                 + "\nalignment with dense vision model (DINOv3-7B)", fontsize=11)
    os.makedirs(args.out, exist_ok=True)
    name = f"{args.out}/pruning_hs_alignment_{tag}{'_channel' if ch else ''}_{MET}.png"
    for ext in ("png", "pdf"):
        fig.savefig(name[:-3] + ext, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


for ch in (False, True):
    for tag in GROUPS:
        figure(ch, tag)
