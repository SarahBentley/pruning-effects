"""The paper's inductive-bias-probe figures (Section 3.2), drawn from results.csv alone.

    ib_oneshot      Figure 5. One-shot pruning: next-token accuracy, R-IB and D-IB (columns) against
                    the share of block weights removed, lattice and Othello (rows), six methods
    ib_retrained    Figure 6. The same after retraining with the mask fixed. Lines start at the unpruned
                    model given the same retraining (also the grey dashed line); grey hexagons: smaller
                    dense models trained from scratch with as many block weights

Colours, markers and line styles follow Section 3.1's figures: solid lines remove individual weights,
dashed lines whole MLP neurons. Means over 3 seeds, bands +-1 SE. All panels of a figure share one y
scale, from its lowest value up to 1.0. Each figure is written as PDF, PNG (300 dpi) and the CSV of
the plotted values.

    .venv/bin/python scripts/figures.py --results results/results.csv --out results
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

# method -> (label, colour, marker, channel?), as in Section 3.1
METHODS = {
    "random": ("Random", "#257de0", "o", False),
    "magnitude": ("Magnitude", "#f47230", "s", False),
    "wanda": ("Wanda", "#f2a600", "v", False),
    "ch-random": ("Channel (Random)", "#00b894", "^", True),
    "ch-magnitude": ("Channel (Magnitude)", "#ee7fac", "D", True),
    "ch-wanda": ("Channel (Wanda)", "#008a17", "P", True),
}
DASH = (0, (3.0, 1.3))
GRID, SPINE, TICK, INK = "#cccccc", "#cccccc", "#444444", "#1f1f1f"
REF = "#7a7a7a"  # references: unpruned control, small dense models
TASKS = [("lattice", "Lattice"), ("othello", "Othello")]
METRICS = [("acc", "Next-Token Accuracy"), ("ib_same_state_ib", "R-IB"), ("ib_diff_state_loss", "D-IB")]
WIDTH_IN = 5.5


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d.copy()
    d["acc"] = d.ntp_legal_set_acc.where(d.task == "lattice", d.ntp_top1_legal)
    return d


def cells(d: pd.DataFrame) -> pd.DataFrame:
    """Mean, SE and n over seeds for every (task, kind, method, sparsity); x = share of block weights."""
    cols = [m for m, _ in METRICS]
    g = d.groupby(["task", "kind", "method", "sparsity"], dropna=False)
    out = g[cols].mean().add_suffix("_mean").join(g[cols].sem().add_suffix("_se")).join(g.size().rename("n"))
    out["x"] = g["prunable_sparsity"].mean()
    out = out.reset_index()
    small = out.kind == "small"
    out.loc[small, "x"] = out.loc[small, "sparsity"]  # sized to match the pruned models' block weights
    out.loc[out.method.isna(), "method"] = "none"
    return out


def style_axes(ax, row, col, title, ylabel):
    ax.set_xlim(-0.03, 0.93)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9])
    ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "0.90"])
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(length=0, labelsize=6.5, colors=TICK, pad=2)
    if row == 0:
        ax.set_title(title, fontsize=7.5, fontweight="bold", color=INK, pad=4)
    if row == len(TASKS) - 1:
        ax.set_xlabel("Sparsity", fontsize=7, color=INK, labelpad=2)
    if col == 0:
        ax.set_ylabel(ylabel, fontsize=7.5, fontweight="bold", color=INK, labelpad=4)


def draw_method(ax, pts, metric, colour, marker, channel):
    x, y, se = pts.x.to_numpy(), pts[f"{metric}_mean"].to_numpy(), pts[f"{metric}_se"].fillna(0).to_numpy()
    ax.fill_between(x, y - se, y + se, color=colour, alpha=0.18, linewidth=0)
    ax.plot(x, y, color=colour, linewidth=1.0, linestyle=DASH if channel else "-", zorder=3)
    ax.plot(x, y, linestyle="none", marker=marker, markersize=3.4, markerfacecolor=colour,
            markeredgecolor="white", markeredgewidth=0.4, zorder=4)


def fit_y(axes, plotted: pd.DataFrame) -> None:
    """One y range for every panel of the figure: from the lowest mean - SE of any metric (on a 0.05 grid)
    up to 1.0, so nothing is cut and the three metrics share one scale."""
    lows = [(plotted[f"{m}_mean"] - plotted[f"{m}_se"].fillna(0)).min() for m, _ in METRICS]
    lo = max(0.0, np.floor(min(lows) / 0.05) * 0.05)
    pad = 0.02 * (1.0 - lo)
    step = 0.2 if 1.0 - lo > 0.6 else 0.1
    ax = axes[0, 0]  # shared across the figure
    ax.set_ylim(lo - pad, 1.0 + pad)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
    print(f"  y axis {lo:.2f}-1.00, ticks every {step}")


def figure(c: pd.DataFrame, kind: str, out: Path, name: str) -> None:
    height = 3.45 if kind == "retrained" else 3.3
    # One y scale for all panels, ending at 1.0 and starting at the figure's lowest value (fit_y).
    fig, axes = plt.subplots(len(TASKS), len(METRICS), figsize=(WIDTH_IN, height), sharex=True, sharey=True)
    plotted = []
    for r, (task, task_label) in enumerate(TASKS):
        base_kind, base_method = ("dense", "none") if kind == "oneshot" else ("retrained", "none")
        base = c[(c.task == task) & (c.kind == base_kind) & (c.method == base_method)]
        assert len(base) == 1, (task, kind)
        base = base.assign(x=0.0)
        for k, (metric, title) in enumerate(METRICS):
            ax = axes[r, k]
            style_axes(ax, r, k, title, task_label)
            if kind == "retrained":
                ax.axhline(base[f"{metric}_mean"].iloc[0], color=REF, linewidth=0.8, linestyle=(0, (4, 2)), zorder=2)
                small = c[(c.task == task) & (c.kind == "small")].sort_values("x")
                ax.errorbar(small.x, small[f"{metric}_mean"], yerr=small[f"{metric}_se"].fillna(0), fmt="h",
                            markersize=4.2, markerfacecolor="white", markeredgecolor=REF, markeredgewidth=0.8,
                            ecolor=REF, elinewidth=0.6, capsize=0, zorder=5)
                if k == 0:
                    plotted.append(small.assign(series="small dense"))
            for m, (label, colour, marker, channel) in METHODS.items():
                pts = c[(c.task == task) & (c.kind == kind) & (c.method == m)]
                if pts.empty:
                    continue
                pts = pd.concat([base, pts]).sort_values("x")
                draw_method(ax, pts, metric, colour, marker, channel)
                if k == 0:
                    plotted.append(pts.assign(series=m))
    fit_y(axes, pd.concat(plotted))
    handles = [Line2D([], [], color=col, linestyle=DASH if ch else "-", linewidth=1.0, marker=mk, markersize=3.6,
                      markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.4)
               for _, (lab, col, mk, ch) in METHODS.items()]
    labels = [lab for lab, *_ in METHODS.values()]
    if kind == "retrained":
        handles += [Line2D([], [], color=REF, linewidth=0.8, linestyle=(0, (4, 2))),
                    Line2D([], [], linestyle="none", marker="h", markersize=4.4, markerfacecolor="white",
                           markeredgecolor=REF, markeredgewidth=0.8)]
        labels += ["Unpruned, same retraining", "Smaller dense model"]
    # Legend in 3 columns, filled column-major: individual weights on the first row, channels on the
    # second, the references (retrained figure) on the third.
    order = [0, 3, 6, 1, 4, 7, 2, 5] if kind == "retrained" else [0, 3, 1, 4, 2, 5]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=3,
               frameon=False, fontsize=6.8, handlelength=2.6, columnspacing=1.6, handletextpad=0.5,
               labelspacing=0.35, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.25 if kind == "retrained" else 0.2,
                        wspace=0.12, hspace=0.2)
    for ext in ("pdf", "png"):
        # no creation date, so a redraw gives identical files
        fig.savefig(out / f"{name}.{ext}", dpi=300, facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    cols = ["series", "task", "kind", "method", "sparsity", "x", "n"] + [f"{m}_{s}" for m, _ in METRICS for s in ("mean", "se")]
    pd.concat(plotted)[cols].to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    print(f"wrote {out}/{name}.{{pdf,png,csv}}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results/results.csv"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    c = cells(load(args.results))
    figure(c, "oneshot", args.out, "ib_oneshot")
    figure(c, "retrained", args.out, "ib_retrained")


if __name__ == "__main__":
    main()
