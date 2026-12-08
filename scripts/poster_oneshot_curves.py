"""Poster figures: pruning without retraining, as a function of the share of weights removed.

Two figures. poster_oneshot_curves: next-token accuracy, then the paper's summary of the probe metrics,
R-IB / (1 - D-IB), per seed and then averaged (log axis, as in poster_pruning_ib.py).
poster_oneshot_curves_rib_dib: next-token accuracy, R-IB and D-IB. x = 0 is the dense model, shared by
every method. Lattice has 25/50/75/90%; Othello 50/75/90%. Lines = mean, shaded band = +- SE over
3 seeds; grid lines at every sparsity measured. Methods also differ in marker shape.

The probe is the main one (pruned weights stay zero). On the lattice, a dense model probed with only
the kept weights trainable scores as high as the pruned models after retraining (fig5_dense_frozen.png);
the same control for these one-shot models has not been run.

    .venv/bin/python scripts/poster_oneshot_curves.py [--results results/results.csv] [--out results]
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

from poster_common import (ACCURACY, COLORS, GRID, INK, INK2, LABELS, SUMMARY_LABEL, TASKS, column_title, mean_se,
                           save, summary, transformer_results)

MARKERS = {"random": "o", "magnitude": "s", "wanda": "^"}
X_TICKS = [0, 25, 50, 75, 90]
SUMMARY_TICKS = [1, 2, 5, 10, 20]
BAND_ALPHA = 0.2


def unit_axis(ax, ticks):
    ax.set_ylim(0, 1.04)
    ax.set_yticks(ticks)


def log_axis(ax):
    ax.set_yscale("log")
    ax.set_ylim(1, SUMMARY_TICKS[-1])
    ax.yaxis.set_major_locator(FixedLocator(SUMMARY_TICKS))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([str(t) for t in SUMMARY_TICKS])


# Row kinds: (y label, value per seed given the task, axis setup, relative height)
ROW_KINDS = {
    "accuracy": ("Next-token\naccuracy", lambda task: lambda r: r[ACCURACY[task][0]],
                 lambda ax: unit_axis(ax, [0, 0.5, 1.0]), 0.6),
    "summary": (SUMMARY_LABEL, lambda task: summary, log_axis, 1.0),
    "rib": ("R-IB", lambda task: lambda r: r["ib_same_state_ib"],
            lambda ax: unit_axis(ax, [0, 0.25, 0.5, 0.75, 1.0]), 0.8),
    "dib": ("D-IB", lambda task: lambda r: r["ib_diff_state_loss"],
            lambda ax: unit_axis(ax, [0, 0.25, 0.5, 0.75, 1.0]), 0.8),
}
# Output name -> rows.
FIGURES = {
    "poster_oneshot_curves": ["accuracy", "summary"],
    "poster_oneshot_curves_rib_dib": ["accuracy", "rib", "dib"],
}


def draw(df, out, name, rows):
    heights = [ROW_KINDS[k][3] for k in rows]
    fig, axes = plt.subplots(len(rows), len(TASKS), figsize=(9.5, 1.6 + 2.9 * sum(heights)), sharey="row",
                             sharex=True, gridspec_kw={"height_ratios": heights}, layout="constrained")
    for j, (task, task_label) in enumerate(TASKS):
        d = df[df.task == task]
        dense = d[d.kind == "dense"]
        for i, kind in enumerate(rows):
            ylabel, value_for, setup, _ = ROW_KINDS[kind]
            value = value_for(task)
            ax = axes[i, j]
            ax.grid(True, axis="both", color=GRID, linewidth=0.7)
            ax.set_axisbelow(True)
            ax.axhline(mean_se(value(dense))[0], color=INK2, linewidth=1.0, linestyle=(0, (1, 2)), zorder=1)
            for method, marker in MARKERS.items():
                o = d[(d.kind == "oneshot") & (d.method == method)]
                xs, ms, ses = [0], *[[v] for v in mean_se(value(dense))]
                for sp, g in o.groupby("sparsity"):
                    m, se = mean_se(value(g))
                    xs.append(round(100 * sp)), ms.append(m), ses.append(se)
                ms, ses = np.array(ms), np.array(ses)
                # Band = mean +- SE. Othello magnitude and Wanda accuracy coincide; the square shows
                # around the triangle drawn after it.
                ax.fill_between(xs, ms - ses, ms + ses, color=COLORS[method], alpha=BAND_ALPHA, linewidth=0,
                                zorder=2)
                ax.plot(xs, ms, color=COLORS[method], linewidth=1.8, marker=marker, markersize=7,
                        markeredgecolor="white", markeredgewidth=1.0, zorder=3)
            setup(ax)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=12)
        column_title(axes[0, j], task, task_label)
        ax = axes[-1, j]
        ax.set_xticks(X_TICKS, [f"{t}%" for t in X_TICKS])
        ax.set_xlim(-4, 94)
        ax.set_xlabel("Sparsity", fontsize=11, color=INK2)

    # Each method key overlays its band and its line.
    keys = [(Patch(facecolor=COLORS[m], alpha=BAND_ALPHA, linewidth=0),
             Line2D([], [], color=COLORS[m], linewidth=1.8, marker=mk, markersize=7, markeredgecolor="white"))
            for m, mk in MARKERS.items()]
    keys.append(Line2D([], [], color=INK2, linewidth=1.0, linestyle=(0, (1, 2))))
    labels = [LABELS[m] for m in MARKERS] + ["Dense model"]
    fig.legend(keys, labels, loc="outside lower center", ncol=4, fontsize=11, handlelength=2.6)
    fig.suptitle("Pruning without retraining (mean ± SE, 3 seeds)", fontsize=13, color=INK)
    save(fig, out, name)


def main():
    df, out = transformer_results(__doc__.splitlines()[0])
    for name, rows in FIGURES.items():
        draw(df, out, name, rows)


if __name__ == "__main__":
    main()
