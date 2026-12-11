"""Recovery experiment figure (recover.py): alignment and WikiText-2 perplexity vs. continued-training tokens.

    python plot_recover.py [--metric mutual_knn|cka]

One row per learning rate (1e-4, 1e-5); left: alignment with dense DINOv3 ViT-7B at the fixed layers (the dense pair's
best layers), WIT eval set 0; right: WikiText-2 perplexity (log).
  - horizontal lines: the original dense Qwen3-0.6B and Qwen3-1.7B (before any training);
  - faint dashed: the same two dense models trained on the same FineWeb-Edu tokens (controls);
  - red: Qwen3-1.7B pruned with Wanda-C4 to Qwen3-0.6B's *total* parameter count (79.8%, fixed mask), then trained;
  - purple: pruned to 0.6B's *prunable* (attention + MLP) weight count (68.75%), then trained.
x-axis: symlog (linear below 1M tokens). Runs that are still being extended are drawn up to their last evaluation.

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
C06, C17, CTOT, CPRU = "#0077BB", "#EE7733", "#CC3311", "#7B3294"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def load(run):
    f = f"results/recover/{run}.csv"
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    return d.drop_duplicates("tokens_seen", keep="last").sort_values("tokens_seen")


LRS = [(1e-4, ""), (1e-5, "_lr1e-05")]
runs = {sfx: {k: load(r + sfx) for k, r in (("d06", "qwen3-0.6b"), ("d17", "qwen3-1.7b"),
                                                  ("tot", "qwen3-1.7b_wanda-c4_s0.798"),
                                                  ("pru", "qwen3-1.7b_wanda-c4_s0.688"))} for _, sfx in LRS}
xmax = max(d.tokens_seen.max() for r in runs.values() for d in r.values() if d is not None) * 1.15
col = f"{args.metric}_fixed"
fig, axes = plt.subplots(len(LRS), 2, figsize=(11, 3.6 * len(LRS)), layout="constrained", sharex=True)
for row, (lr, sfx) in enumerate(LRS):
    R = runs[sfx]
    for c, (y, ylab, log) in enumerate(((col, f"alignment ({MNAME})", False),
                                        ("wikitext_ppl", "WikiText-2 perplexity (log)", True))):
        ax = axes[row, c]
        for k, colr, name in (("d06", C06, "dense Qwen3-0.6B"), ("d17", C17, "dense Qwen3-1.7B")):
            d = R[k]
            if d is None:
                continue
            v = d[y].iloc[0]
            ax.axhline(v, color=colr, lw=1.6, zorder=1)
            va = "center" if not log else ("bottom" if k == "d06" else "top")  # the dense ppl lines are close
            ax.text(xmax, v, f"{name}\n(original) {v:.3f}" if not log else f"{name} (original) {v:.1f}",
                    color=colr, fontsize=7.5, va=va, ha="left")
            ax.plot(d.tokens_seen, d[y], color=colr, lw=1.1, ls="--", marker="o", ms=3.5, mfc="white", alpha=0.6,
                    zorder=2, label=f"{name}, same training")
        for k, colr, name in (("tot", CTOT, "1.7B pruned to 0.6B's total params (79.8%), then trained"),
                              ("pru", CPRU, "1.7B pruned to 0.6B's prunable weights (68.75%), then trained")):
            d = R[k]
            if d is not None:
                ax.plot(d.tokens_seen, d[y], color=colr, lw=2, marker="o", ms=4.5, zorder=3, label=name)
        ax.set_xscale("symlog", linthresh=1e6, linscale=0.6)
        tk = [(0, "0"), (1e6, "1M"), (1e7, "10M"), (1e8, "100M"), (1e9, "1B")] if xmax > 2e8 else \
             [(0, "0"), (1e6, "1M"), (5e6, "5M"), (1e7, "10M"), (2e7, "20M"), (5e7, "50M"), (1e8, "100M")]
        ax.set_xticks([t for t, _ in tk])
        ax.set_xticklabels([n for _, n in tk])
        ax.set_xlim(-2e5, xmax)
        if log:
            ax.set_yscale("log")
        ax.set_ylabel(ylab)
        ax.set_title(f"learning rate {lr:g}", fontsize=9.5, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.8)
        if row == len(LRS) - 1:
            ax.set_xlabel("continued-training tokens (FineWeb-Edu)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
fig.suptitle("Recovering alignment after pruning: Qwen3-1.7B pruned to Qwen3-0.6B's size, then trained\nalignment with dense vision model (DINOv3-7B)", fontsize=10)
os.makedirs("figures", exist_ok=True)
out = f"figures/recover_{args.metric}.png"
for ext in ("png", "pdf"):
    fig.savefig(out[:-3] + ext, dpi=200, bbox_inches="tight")
print("saved", out)
