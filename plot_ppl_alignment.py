"""Alignment vs. language-modelling loss for pruned Qwen3, one panel per model size, coloured by pruning method.

    python plot_ppl_alignment.py [--metric mutual_knn|cka]

x: WikiText-2 perplexity, log scale. Top axis: the same quantity as cross-entropy, ln(perplexity) = the model's
average negative log-probability of the true next token, in nats per token (lower is better).
y: alignment with dense DINOv3 ViT-7B at the fixed layers, eval set 0.
Each method's configs are joined in order of sparsity (5 -> 90%), starting from the dense model (black star).
Random: mean over 3 seeds of alignment and of cross-entropy (i.e. geometric-mean perplexity).
Two figures: unstructured pruning, and MLP channel pruning (x-axis order = channel fraction c).

Output: figures/phase2_ppl_alignment[_channel]_<metric>.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter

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

d = pd.read_csv("results/phase2_cross_llm.csv")
d = d[(d.metric == MET) & (d.model_y == "dinov3-vit7b16") & ~d.method_x.isin(["wanda", "ch-wanda"])].copy()  # Wanda-WIT: removed
d["ce"] = np.log(d.wikitext_ppl_x)
g = d.groupby(["model_x", "method_x", "sparsity_x"]).agg(align=("score_fixed", "mean"), ce=("ce", "mean"))
p1 = pd.read_csv("results/phase1_cross.csv")
dense = p1[(p1.metric == MET) & (p1.model_y == "dinov3-vit7b16")].set_index("model_x")

def figure(ch):
    pre, kind = ("ch-", "MLP channel pruning") if ch else ("", "unstructured pruning")
    # 2 x 3 grid sized for a page (7 in wide, printed at 100%); the sixth cell holds the legend
    fig, grid = plt.subplots(2, 3, figsize=(7, 5.2), sharey=True, layout="constrained")
    axes, leg_ax = grid.flat[:len(MODELS)], grid.flat[len(MODELS)]
    for i, (ax, m) in enumerate(zip(axes, MODELS)):
        x0, y0 = dense.wikitext_ppl_x[m], dense.score[m]
        for meth, (lab, col) in BASE.items():
            k = pre + meth
            if (m, k) not in g.index.droplevel(2):
                continue
            e = g.loc[(m, k)].sort_index()
            x, y = np.r_[x0, np.exp(e.ce.values)], np.r_[y0, e["align"].values]
            ax.plot(x, y, color=col, lw=1.4, alpha=0.9, zorder=2)
            ax.scatter(x[1:], y[1:], s=22, zorder=3, color=col)
        ax.scatter([x0], [y0], marker="*", s=150, color=INK, zorder=5)
        ax.set_xscale("log")
        ax.set_xlim(XLIM)
        ax.set_xticks([1e1, 1e3, 1e5, 1e7, 1e9])
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set_title(NICE[m], fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.8)
        if i >= 2:  # panels with nothing below them
            ax.set_xlabel("WikiText-2 perplexity (log)")
        top = ax.secondary_xaxis("top", functions=(np.log, np.exp))  # cross-entropy = ln(ppl), nats per token
        if i < 3:
            top.set_xlabel("cross-entropy (nats/token)", fontsize=7.5, color=MUTED)
        top.xaxis.set_major_locator(FixedLocator([2, 5, 10, 15, 20]))
        top.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        top.xaxis.set_minor_locator(FixedLocator([]))
        top.tick_params(colors=MUTED, labelsize=7)
        if i % 3 == 0:
            ax.set_ylabel(f"alignment with ViT-7B ({MNAME})")
    lab = {k: (("channel " + v[0]) if ch else v[0], v[1]) for k, v in BASE.items()}
    h = [Line2D([], [], color=c, lw=1.4, marker="o", ms=5, label=l) for l, c in lab.values()]
    h += [Line2D([], [], ls="none", marker="*", ms=11, color=INK, label="dense")]
    leg_ax.axis("off")
    leg_ax.legend(handles=h, loc="center", frameon=False, fontsize=8.5, title="pruning method", title_fontsize=9)
    fig.suptitle("Pruned Language Model Alignment vs Perplexity" + (" (MLP Channel Pruning)" if ch else ""),
                 fontsize=11)
    os.makedirs(args.out, exist_ok=True)
    name = f"{args.out}/phase2_ppl_alignment{'_channel' if ch else ''}_{MET}.png"
    for ext in ("png", "pdf"):
        fig.savefig(name[:-3] + ext, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


XLIM = (np.exp(g.ce.min()) / 2, np.exp(g.ce.max()) * 3)  # same x-range in both figures
for ch in (False, True):
    figure(ch)
