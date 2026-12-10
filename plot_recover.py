"""Recovery experiment figure (recover.py): alignment and WikiText-2 perplexity vs. continued-training tokens.

    python plot_recover.py [--metric mutual_knn|cka]

Solid line: Qwen3-1.7B pruned with Wanda-C4 to Qwen3-0.6B's parameter count (79.8%, fixed mask), then trained on
FineWeb-Edu. Horizontal lines: the original dense Qwen3-0.6B and Qwen3-1.7B (before any training). Faint dashed lines:
the same two dense models trained on the same data (controls, 0-10M tokens). Alignment: with dense DINOv3 ViT-7B at
the fixed layers (the dense pair's best layers), WIT eval set 0. x-axis: symlog (linear below 1M tokens).

Output: figures/recover_<metric>.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--metric", default="mutual_knn", choices=["mutual_knn", "cka"])
args = p.parse_args()
MNAME = {"mutual_knn": "mutual k-NN", "cka": "CKA"}[args.metric]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C06, C17, CPR = "#0077BB", "#EE7733", "#CC3311"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def load(run):
    d = pd.read_csv(f"results/recover/{run}.csv")
    return d.drop_duplicates("tokens_seen", keep="last").sort_values("tokens_seen")


pr, d06, d17 = load("qwen3-1.7b_wanda-c4_s0.798"), load("qwen3-0.6b"), load("qwen3-1.7b")
col = f"{args.metric}_fixed"
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for ax, y, ylab, log in ((axes[0], col, f"alignment with dense ViT-7B ({MNAME})", False),
                         (axes[1], "wikitext_ppl", "WikiText-2 perplexity (log)", True)):
    xmax = pr.tokens_seen.max() * 1.15
    for d, c, name in ((d06, C06, "dense Qwen3-0.6B"), (d17, C17, "dense Qwen3-1.7B")):
        v = d[y].iloc[0]
        ax.axhline(v, color=c, lw=1.6, zorder=1)
        va = "center" if not log else ("bottom" if c == C06 else "top")  # the two dense ppl lines are close
        ax.text(xmax, v, f"{name}\n(original) {v:.3f}" if not log else f"{name} (original) {v:.1f}", color=c,
                fontsize=7.5, va=va, ha="left")
        ax.plot(d.tokens_seen, d[y], color=c, lw=1.1, ls="--", marker="o", ms=3.5, mfc="white", alpha=0.6, zorder=2,
                label=f"{name}, same training")
    ax.plot(pr.tokens_seen, pr[y], color=CPR, lw=2, marker="o", ms=5, zorder=3,
            label="Qwen3-1.7B pruned to 0.6B's size (Wanda-C4, 79.8%), then trained")
    ax.set_xscale("symlog", linthresh=1e6, linscale=0.6)
    ax.set_xticks([0, 1e6, 5e6, 1e7, 2e7, 5e7, 1e8])
    ax.set_xticklabels(["0", "1M", "5M", "10M", "20M", "50M", "100M"])
    ax.set_xlim(-2e5, xmax)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("continued-training tokens (FineWeb-Edu)")
    ax.set_ylabel(ylab)
    ax.grid(color=GRID, lw=0.8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
fig.suptitle("Recovering alignment after pruning: Qwen3-1.7B pruned to Qwen3-0.6B's parameter count", fontsize=10)
os.makedirs("figures", exist_ok=True)
out = f"figures/recover_{args.metric}.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
