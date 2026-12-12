"""Recovery experiment figure (recover.py): alignment and WikiText-2 perplexity vs. continued-training tokens.

    python plot_recover.py [--metric mutual_knn|cka]

Learning rate 1e-4 (the better setting for the pruned models). Two figures, one per way of matching Qwen3-0.6B's
size: *prunable* (attention + MLP weights; 68.75% sparsity; main text) and *total* parameters (79.8%; appendix).
Left: alignment with dense DINOv3 ViT-7B at the fixed layers (the dense pair's best layers), WIT eval set 0;
right: WikiText-2 perplexity (log).
  - horizontal lines: the original dense Qwen3-0.6B and Qwen3-1.7B (before any training);
  - faint dashed: the same two dense models trained on the same FineWeb-Edu tokens (controls);
  - thick line: Qwen3-1.7B pruned with Wanda-C4 (fixed mask), then trained.
x-axis: symlog (linear below 1M tokens).

Output: figures/recover_{prunable,total}_<metric>.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--metric", default="mutual_knn", choices=["mutual_knn", "cka"])
args = p.parse_args()
MNAME = {"mutual_knn": "mutual k-NN", "cka": "CKA"}[args.metric]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C06, C17, CTOT, CPRU = "#0077BB", "#EE7733", "#CC3311", "#7B3294"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def load(run):
    f = f"results/recover/{run}.csv"
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    return d.drop_duplicates("tokens_seen", keep="last").sort_values("tokens_seen")


R = {k: load(r) for k, r in (("d06", "qwen3-0.6b"), ("d17", "qwen3-1.7b"),
                                ("tot", "qwen3-1.7b_wanda-c4_s0.798"), ("pru", "qwen3-1.7b_wanda-c4_s0.688"))}
# dense-line labels: (x as axes fraction, line the label sits on (or a y value), above it?). Alignment: each above its own line
# (0.6B shifted right, into the gap between the two dashed controls). Perplexity: no room between the curves, so both
# labels sit side by side under the lower (1.7B) line, coloured like their lines.
LABEL_POS = {("d17", False): (0.5, "d17", True), ("d06", False): (0.64, "d06", True),
             ("d06", True): (0.27, "d17", False), ("d17", True): (0.73, "d17", False)}
if args.metric == "cka":  # under CKA the pruned curve crosses above the 0.6B line early: label it further right
    LABEL_POS[("d06", False)] = (0.6, 0.364, False)  # just under the dashed 0.6B control (y given directly)
# per-figure exceptions: (pruned run, metric, dense model, log panel) -> position
LABEL_POS_RUN = {("tot", "cka", "d06", False): (0.4, "d06", True)}  # total-matched stays below the line until ~100M
xmax = max(d.tokens_seen.max() for d in R.values() if d is not None) * 1.15
col = f"{args.metric}_fixed"
PRUNED = {"pru": (CPRU, "prunable", "1.7B pruned to 0.6B's attention + MLP weights (68.75%), then trained",
                  "matched on attention + MLP weights"),
          "tot": (CTOT, "total", "1.7B pruned to 0.6B's total parameters (79.8%), then trained",
                  "matched on total parameters")}
for key, (pcol, tag, pname, sub) in PRUNED.items():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharex=True)
    for ax, (y, ylab, log) in zip(axes, ((col, f"alignment ({MNAME})", False),
                                         ("wikitext_ppl", "WikiText-2 perplexity (log)", True))):
        for k, colr, name in (("d06", C06, "dense Qwen3-0.6B"), ("d17", C17, "dense Qwen3-1.7B")):
            d = R[k]
            v = d[y].iloc[0]
            ax.axhline(v, color=colr, lw=1.6, zorder=1)
            # label in a gap between the curves: (x as axes fraction, line it sits on, above?)
            fx, ref, above = LABEL_POS_RUN.get((key, args.metric, k, log), LABEL_POS[(k, log)])
            yref = ref if isinstance(ref, float) else R[ref][y].iloc[0]
            txt = f"original {name.removeprefix('dense ')}: " + (f"{v:.3f}" if not log else f"{v:.1f}")
            ax.annotate(txt, (fx, yref), xycoords=ax.get_yaxis_transform(), xytext=(0, 3 if above else -3),
                        textcoords="offset points", color=colr, fontsize=10.5, ha="center",
                        va="bottom" if above else "top", zorder=6)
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
            # room for the labels under the dense 1.7B line: put that line ~9% of the panel height above the bottom
            lo_line, top = R["d17"][y].iloc[0], ax.get_ylim()[1]
            a = 0.09
            ax.set_ylim(bottom=np.exp((np.log(lo_line) - a * np.log(top)) / (1 - a)))
        else:
            ax.set_ylim(top=ax.get_ylim()[1] + 0.006)  # room for the label above the dense 1.7B line
        ax.set_ylabel(ylab)
        ax.grid(color=GRID, lw=0.8)
        ax.set_xlabel("continued-training tokens (FineWeb-Edu)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, fontsize=10.5)
    fig.suptitle("Recovering Alignment After Pruning", fontsize=14)
    os.makedirs("figures", exist_ok=True)
    out = f"figures/recover_{tag}_{args.metric}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out + ".png")
