"""Poster figure: pruned transformers without and with retraining; random / magnitude / Wanda with
90% of block weights removed.

Top row: next-token accuracy of each model. Bottom row: the paper's summary of the two probe metrics,
R-IB / (1 - D-IB) (Section 4, the ratio behind Table 6), computed per seed and then averaged; log axis,
since it grows without bound as D-IB approaches 1 (lattice, retrained: D-IB 0.93-0.98).
Bars: light = no retraining, filled = retrained. The probe is the main one (ib.json: pruned weights
stay zero). Lines: the dense model given the same retraining (solid) and a small dense model with the
same number of nonzero weights trained from scratch (dashed). Mean +- SE over 3 seeds.

Caveat (fig5_dense_frozen.png): on the lattice, the dense model probed with only the same weights
trainable scores as high as the retrained pruned models, so their high score here comes from the
restricted probe, not from the pruned model.

    .venv/bin/python scripts/poster_pruning_ib.py [--results results/results.csv] [--out results]
"""

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

from poster_common import (ACCURACY, COLORS, GRID, INK, INK2, LABELS, SUMMARY_LABEL, TASKS, column_title, mean_se,
                           save, summary, transformer_results)

SPARSITY = 0.9
METHODS = ["random", "magnitude", "wanda"]  # at x = 0, 1, 2
SUMMARY_TICKS = [1, 2, 5, 10, 20, 50]
WIDTH, GAP = 0.3, 0.02
# (kind, bar style, offset from the group centre)
ARMS = [("oneshot", "light", -WIDTH / 2 - GAP / 2), ("retrained", "filled", WIDTH / 2 + GAP / 2)]


def bar(ax, x, m, se, color, style):
    face = {"light": matplotlib.colors.to_rgba(color, 0.35), "filled": color}[style]
    ax.bar(x, m, WIDTH, yerr=se, color=face, edgecolor=color, linewidth=1.4,
           error_kw={"elinewidth": 1.0, "capsize": 3, "ecolor": INK2}, zorder=3)


def references(ax, ctrl_value, small_value):
    lo, hi = -0.5, len(METHODS) - 0.5
    ax.hlines(ctrl_value, lo, hi, color=INK, linewidth=1.6, zorder=4)
    ax.hlines(small_value, lo, hi, color=INK2, linewidth=1.6, linestyle=(0, (4, 2)), zorder=4)
    ax.set_xlim(lo, hi)


def main():
    df, out = transformer_results(__doc__.splitlines()[0])
    fig, axes = plt.subplots(2, len(TASKS), figsize=(9.5, 6.2), sharey="row",
                             gridspec_kw={"height_ratios": [0.6, 1]}, layout="constrained")
    for j, (task, task_label) in enumerate(TASKS):
        d = df[df.task == task]
        ctrl = d[(d.kind == "retrained") & (d.method == "none")]
        small = d[(d.kind == "small") & (d.sparsity == SPARSITY)]

        def cond(arm, method):
            return d[(d.kind == arm) & (d.method == method) & (d.sparsity == SPARSITY)]

        # Rows: (row, value per seed, axis setup)
        acc_col = ACCURACY[task][0]
        for i, value in enumerate([lambda r: r[acc_col], summary]):
            ax = axes[i, j]
            ax.grid(True, axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            if i == 1:
                ax.set_yscale("log")
            for x, method in enumerate(METHODS):
                for arm, style, off in ARMS:
                    bar(ax, x + off, *mean_se(value(cond(arm, method))), COLORS[method], style)
            references(ax, mean_se(value(ctrl))[0], mean_se(value(small))[0])

        ax = axes[0, j]  # next-token accuracy (the probe does not change it)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xticks(range(len(METHODS)), [])
        column_title(ax, task, task_label)
        if j == 0:
            ax.set_ylabel("Next-token\naccuracy", fontsize=12)

        ax = axes[1, j]  # R-IB / (1 - D-IB)
        ax.set_ylim(1, SUMMARY_TICKS[-1])
        ax.yaxis.set_major_locator(FixedLocator(SUMMARY_TICKS))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([str(t) for t in SUMMARY_TICKS])
        ax.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS], fontsize=11)
        ax.set_xlabel("90% of weights removed", fontsize=11, color=INK2)
        if j == 0:
            ax.set_ylabel(SUMMARY_LABEL, fontsize=12)

    # Two columns, filled column by column: bars on the first legend row, lines on the second.
    keys = [
        Patch(facecolor=matplotlib.colors.to_rgba(INK2, 0.35), edgecolor=INK2, label="No retraining"),
        Line2D([], [], color=INK, linewidth=1.6, label="Dense model"),
        Patch(facecolor=INK2, edgecolor=INK2, label="Retrained"),
        Line2D([], [], color=INK2, linewidth=1.6, linestyle=(0, (4, 2)), label="Small dense model"),
    ]
    fig.legend(handles=keys, loc="outside lower center", ncol=2, fontsize=11, handlelength=2.6)
    fig.suptitle("Pruning and the inductive bias probe (mean ± SE, 3 seeds)", fontsize=13, color=INK)
    save(fig, out, "poster_pruning_ib")


if __name__ == "__main__":
    main()
