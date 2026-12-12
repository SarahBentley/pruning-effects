"""Alignment vs. ImageNet accuracy for pruned DINOv3, one panel per model size, coloured by pruning method.
The vision counterpart of plot_ppl_alignment.py (same layout: 2 x 3 grid, 7 in wide).

    python plot_acc_alignment.py [--metric mutual_knn|cka]

x: ImageNet error, 1 - k-NN top-1 accuracy (higher = worse).
y: alignment with dense Qwen3-14B at the fixed layers, eval set 0.
Each method's configs are joined in order of sparsity (5 -> 90%), starting from the dense model (black star).
Random: mean over 3 seeds of alignment and of accuracy.
Two figures: unstructured pruning, and MLP channel pruning (order = channel fraction c).

Output: figures/pruning_acc_alignment[_channel]_<metric>.{png,pdf}
Also a "by sparsity" version: x = ImageNet k-NN top-1 accuracy (higher = better), points coloured by sparsity (light =
5%, dark = 90%; method = marker shape): figures/pruning_acc_alignment_bysparsity[_channel]_<metric>.{png,pdf}
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from plot_shade import method_handles, shade, sparsity_handles, style

p = argparse.ArgumentParser()
p.add_argument("--metric", default="mutual_knn", choices=["mutual_knn", "cka"])
p.add_argument("--out", default="figures")
args = p.parse_args()
MET = args.metric
MNAME = {"mutual_knn": "mutual k-NN", "cka": "CKA"}[MET]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
MODELS = ["dinov3-vits16", "dinov3-vits16plus", "dinov3-vitb16", "dinov3-vitl16", "dinov3-vith16plus", "dinov3-vit7b16"]
NICE = dict(zip(MODELS, ["ViT-S", "ViT-S+", "ViT-B", "ViT-L", "ViT-H+", "ViT-7B"]))
BASE = {"magnitude": ("magnitude", "#0077BB"), "wanda-in": ("Wanda-IN", "#EE7733"), "random": ("random", "#CC3311")}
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


def figure(ch):
    pre = "ch-" if ch else ""
    fig, axes = plt.subplots(2, 3, figsize=(7, 5.6), sharex=True, sharey=True, layout="constrained")
    for ax, m in zip(axes.flat, MODELS):
        x0, y0 = dense_acc[m], dense[m]
        for meth, (lab, col) in BASE.items():
            k = pre + meth
            if (m, k) not in g.index.droplevel(2):
                continue
            e = g.loc[(m, k)].sort_index()
            x, y = np.r_[x0, e.acc.values], np.r_[y0, e["align"].values]
            ax.plot(x, y, color=col, lw=1.4, alpha=0.9, zorder=2)
            ax.scatter(x[1:], y[1:], s=22, zorder=3, color=col)
        ax.scatter([x0], [y0], marker="*", s=150, color=INK, zorder=5)
        ax.set_xlim(0.1, 1.03)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(NICE[m], fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.8)
    lab = {k: (("channel " + v[0]) if ch else v[0], v[1]) for k, v in BASE.items()}
    h = [Line2D([], [], color=c, lw=1.4, marker="o", ms=5, label=l) for l, c in lab.values()]
    h += [Line2D([], [], ls="none", marker="*", ms=11, color=INK, label="dense")]
    fig.supxlabel("ImageNet error (1 − k-NN top-1 accuracy)", fontsize=9.5)
    fig.supylabel(f"alignment ({MNAME})", fontsize=9.5)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Pruned Vision Model Alignment vs ImageNet Error" + (" (MLP Channel Pruning)" if ch else "") + "\nalignment with dense language model (Qwen3-14B)",
                 fontsize=11)
    os.makedirs(args.out, exist_ok=True)
    name = f"{args.out}/pruning_acc_alignment{'_channel' if ch else ''}_{MET}.png"
    for ext in ("png", "pdf"):
        fig.savefig(name[:-3] + ext, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def figure_bysparsity(ch):
    pre = "ch-" if ch else ""
    fig, axes = plt.subplots(2, 3, figsize=(7, 5.6), sharex=True, sharey=True, layout="constrained")
    for ax, m in zip(axes.flat, MODELS):
        x0, y0 = 1 - dense_acc[m], dense[m]
        for meth, (lab, col) in BASE.items():
            k = pre + meth
            if (m, k) not in g.index.droplevel(2):
                continue
            e = g.loc[(m, k)].sort_index()
            x, y = np.r_[x0, 1 - e.acc.values], np.r_[y0, e["align"].values]
            mk, ls = style(k)
            ax.plot(x, y, color="#8a8a8a", lw=0.9, ls=ls, zorder=2)
            ax.scatter(x[1:], y[1:], s=30, marker=mk, zorder=3, c=[shade(sp) for sp in e.index],
                       edgecolors="white", linewidths=0.5)
        ax.scatter([x0], [y0], marker="*", s=150, color=INK, zorder=5)
        ax.set_xlim(-0.03, 0.9)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_title(NICE[m], fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.8)
    h = method_handles({k: ("channel " + v[0]) if ch else v[0] for k, v in BASE.items()})
    h += [Line2D([], [], ls="none", marker="*", ms=11, color=INK, label="dense")]
    fig.supxlabel("ImageNet k-NN top-1 accuracy", fontsize=9.5)
    fig.supylabel(f"alignment ({MNAME})", fontsize=9.5)
    l1 = fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=4, frameon=False, fontsize=8.5)
    fig.add_artist(l1)
    fig.legend(handles=sparsity_handles(ch), loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=8, frameon=False,
               fontsize=8, title="channel fraction c" if ch else "sparsity",
               title_fontsize=8, handletextpad=0.1, columnspacing=0.9)
    fig.suptitle("Pruned Vision Model Alignment vs ImageNet Accuracy" + (" (MLP Channel Pruning)" if ch else "")
                 + "\nalignment with dense language model (Qwen3-14B)", fontsize=11)
    name = f"{args.out}/pruning_acc_alignment_bysparsity{'_channel' if ch else ''}_{MET}.png"
    for ext in ("png", "pdf"):
        fig.savefig(name[:-3] + ext, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


for ch in (False, True):
    figure(ch)
    figure_bysparsity(ch)
