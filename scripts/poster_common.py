"""Shared pieces of the poster figures (poster_pruning_ib.py, poster_oneshot_curves.py).

Colours and type follow the world-model branch's plots (SarahBentley/pruning-effects, branch
sarah-world-models, scripts/plot_results.py), where our `wanda` is "Wanda (per output)".
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pruneib import paths  # noqa: E402
from pruneib.analysis import load_results  # noqa: E402

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COLORS = {"random": "#257de0", "magnitude": "#f47230", "wanda": "#f2a600"}
LABELS = {"random": "Random", "magnitude": "Magnitude", "wanda": "Wanda"}
TASKS = [("lattice", "Lattice"), ("othello", "Othello")]
# Next-token accuracy per task: (results.csv column, label drawn under the column title)
ACCURACY = {"lattice": ("ntp_legal_set_acc", "legal-set accuracy"),
            "othello": ("ntp_top1_legal", "top move legal")}
SUMMARY_LABEL = "R-IB / (1 − D-IB)\n(log scale)"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def mean_se(x):
    x = x.dropna()
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def summary(r):
    """The paper's summary of the two probe metrics (Section 4), per seed: R-IB / (1 - D-IB)."""
    return r["ib_same_state_ib"] / (1 - r["ib_diff_state_loss"])


def column_title(ax, task, task_label):
    ax.set_title(f"{task_label}, transformer", fontsize=13, color=INK, pad=20)
    ax.text(0.5, 1.03, f"accuracy = {ACCURACY[task][1]}", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=10, color=INK2)


def transformer_results(description: str):
    """Parse --results / --out and return (transformer rows of results.csv, output folder)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--results", type=Path, help="results.csv to draw from (default: the run folders)")
    parser.add_argument("--out", type=Path, help="output folder (default: $PRUNEIB_ROOT/figures)")
    args = parser.parse_args()
    df = load_results(args.results)
    out = args.out or paths.root() / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return df[df.arch == "gpt"], out


def save(fig, out: Path, name: str):
    for ext in ("png", "pdf"):
        # No creation date in the PDF, so redrawing from the same numbers gives the same file.
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
        print(f"wrote {out / name}.{ext}")
    plt.close(fig)
