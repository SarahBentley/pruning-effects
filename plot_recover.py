"""Recovery experiment figure (recover.py): alignment and WikiText-2 perplexity vs. continued-training tokens.

    python plot_recover.py [--metric mutual_knn|cka]

Learning rate 1e-4 (the better setting for the pruned models). Two figures, one per way of matching Qwen3-0.6B's
size: *prunable* (attention + MLP weights; 68.75% sparsity; main text) and *total* parameters (79.8%; appendix).
Left: alignment with dense DINOv3 ViT-7B at the fixed layers (the dense pair's best layers), WIT eval set 0;
middle: WikiText-2 perplexity (log); right: HellaSwag zero-shot accuracy (acc_norm, full validation set).
  - horizontal lines: the original dense Qwen3-0.6B and Qwen3-1.7B (before any training);
  - faint dashed: the same two dense models trained on the same FineWeb-Edu tokens (controls);
  - thick line: Qwen3-1.7B pruned with Wanda-C4 (fixed mask), then trained.
x-axis: symlog (linear below 1M tokens).

Output: figures/recover_{prunable,total}_<metric>.{png,pdf}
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


R = {k: load(r) for k, r in (("d06", "qwen3-0.6b"), ("d17", "qwen3-1.7b"),
                                ("tot", "qwen3-1.7b_wanda-c4_s0.798"), ("pru", "qwen3-1.7b_wanda-c4_s0.688"))}
xmax = max(d.tokens_seen.max() for d in R.values() if d is not None) * 1.15
col = f"{args.metric}_fixed"
PRUNED = {"pru": (CPRU, "prunable", "1.7B pruned to 0.6B's attention + MLP weights (68.75%), then trained",
                  "matched on attention + MLP weights"),
          "tot": (CTOT, "total", "1.7B pruned to 0.6B's total parameters (79.8%), then trained",
                  "matched on total parameters")}
for key, (pcol, tag, pname, sub) in PRUNED.items():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained", sharex=True)
    for ax, (y, ylab, log) in zip(axes, ((col, f"alignment ({MNAME})", False),
                                         ("wikitext_ppl", "WikiText-2 perplexity (log)", True),
                                         ("hellaswag_acc_norm", "HellaSwag accuracy (zero-shot)", None))):
        for k, colr, name in (("d06", C06, "dense Qwen3-0.6B"), ("d17", C17, "dense Qwen3-1.7B")):
            d = R[k]
            v = d[y].iloc[0]
            ax.axhline(v, color=colr, lw=1.6, zorder=1)
            va = "center" if log is not True else ("bottom" if k == "d06" else "top")  # the dense ppl lines are close
            txt = (f"{name}\n(original) {v:.3f}" if log is False else f"{name} (original) {v:.1f}" if log
                   else f"{name}\n(original) {v:.1%}")
            ax.text(xmax, v, txt,
                    color=colr, fontsize=7.5, va=va, ha="left")
            ax.plot(d.tokens_seen, d[y], color=colr, lw=1.1, ls="--", marker="o", ms=3.5, mfc="white", alpha=0.6,
                    zorder=2, label=f"{name}, same training")
        d = R[key]
        ax.plot(d.tokens_seen, d[y], color=pcol, lw=2, marker="o", ms=4.5, zorder=3, label=pname)
        ax.set_xscale("symlog", linthresh=1e6, linscale=0.6)
        tk = [(0, "0"), (1e6, "1M"), (1e7, "10M"), (1e8, "100M"), (1e9, "1B")]
        ax.set_xticks([t for t, _ in tk])
        ax.set_xticklabels([n for _, n in tk])
        ax.set_xlim(-2e5, xmax)
        if log:
            ax.set_yscale("log")
        ax.set_ylabel(ylab)
        ax.grid(color=GRID, lw=0.8)
        ax.set_xlabel("continued-training tokens (FineWeb-Edu)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Recovering alignment after pruning: Qwen3-1.7B pruned to Qwen3-0.6B's size ({sub}), then trained"
                 "\nalignment with dense vision model (DINOv3-7B); learning rate 1e-4", fontsize=10)
    os.makedirs("figures", exist_ok=True)
    out = f"figures/recover_{tag}_{args.metric}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out + ".png")
