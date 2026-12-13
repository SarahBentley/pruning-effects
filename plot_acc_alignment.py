"""Alignment vs. ImageNet accuracy for pruned DINOv3, one panel per model size, coloured by pruning method.

    python plot_acc_alignment.py [--metric mutual_knn|cka]

x: ImageNet k-NN top-1 accuracy (higher = better).
y: alignment with dense Qwen3-14B at the fixed layers, eval set 0.
Each method's line runs from the dense model (star) through 5% -> 90% sparsity. Random: mean over 3 seeds.
Unstructured methods (solid) and MLP channel pruning methods (dashed, own colours) on the same panels.

Output: figures/pruning_acc_alignment_<metric>.{png,pdf}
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
MODELS = ["dinov3-vits16", "dinov3-vits16plus", "dinov3-vitb16", "dinov3-vitl16", "dinov3-vith16plus", "dinov3-vit7b16"]
NICE = dict(zip(MODELS, ["ViT-S", "ViT-S+", "ViT-B", "ViT-L", "ViT-H+", "ViT-7B"]))
# key: (label, colour, line style); channel pruning: dashed, in its own colours
BASE = {"magnitude": ("magnitude", "#0077BB", "-"), "wanda-in": ("Wanda-IN", "#EE7733", "-"),
        "random": ("random", "#CC3311", "-"),
        "ch-magnitude": ("channel magnitude", "#33BBEE", "--"), "ch-wanda-in": ("channel Wanda-IN", "#EE3377", "--"),
        "ch-random": ("channel random", "#009988", "--")}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

acc = pd.concat([pd.read_csv(f) for f in glob.glob("results/imagenet/*/*.csv")])
acc = acc.groupby(["model", "method", "sparsity", "seed"], as_index=False).imagenet_knn_top1.last()
a = (1 - acc.groupby(["model", "method", "sparsity"]).imagenet_knn_top1.mean()).rename("acc")  # error rate
a.index = a.index.set_names(["model_x", "method_x", "sparsity_x"])
d = pd.read_csv("results/pruning_cross_vit.csv")
d = d[(d.metric == MET) & (d.model_y == "qwen3-14b")]
g = d.groupby(["model_x", "method_x", "sparsity_x"]).agg(align=("score_fixed", "mean")).join(a)
p1 = pd.read_csv("results/prh_cross.csv")
dense = p1[(p1.metric == MET) & (p1.model_x == "qwen3-14b")].set_index("model_y").score
dense_acc = 1 - acc[acc.method == "none"].set_index("model").imagenet_knn_top1


def figure():
    fig, axes = plt.subplots(2, 3, figsize=(7, 5.6), sharex=True, sharey=True, layout="constrained")
    for ax, m in zip(axes.flat, MODELS):
        x0, y0 = 1 - dense_acc[m], dense[m]
        for k, (lab, col, ls) in BASE.items():
            if (m, k) not in g.index.droplevel(2):
                continue
            e = g.loc[(m, k)].sort_index()
            x, y = np.r_[x0, 1 - e.acc.values], np.r_[y0, e["align"].values]
            ax.plot(x, y, color=col, lw=1.4, ls=ls, alpha=0.9, zorder=2)
            ax.scatter(x[1:], y[1:], s=22, zorder=3, color=col)
        ax.scatter([x0], [y0], marker="*", s=150, color=INK, zorder=5)
        ax.set_xlim(-0.03, 0.9)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_title(NICE[m], fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.8)
    h = [Line2D([], [], color=c, lw=1.4, ls=ls, marker="o", ms=5, label=l) for l, c, ls in BASE.values()]
    h += [Line2D([], [], ls="none", marker="*", ms=11, color=INK, label="dense")]
    for ax in axes[-1]:
        ax.set_xlabel("ImageNet k-NN top-1 accuracy")
    fig.supylabel(f"alignment ({MNAME})", fontsize=9.5)
    blank = Line2D([], [], ls="none", label=" ")
    fig.legend(handles=h + [blank, blank], loc="outside lower center", ncol=3, frameon=False, fontsize=8.5)  # columns: unstructured, channel, dense
    fig.suptitle("Representational Alignment vs Model Performance",
                 fontsize=11)
    name = f"{args.out}/pruning_acc_alignment_{MET}.png"
    for ext in ("png", "pdf"):
        fig.savefig(name[:-3] + ext, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


figure()
