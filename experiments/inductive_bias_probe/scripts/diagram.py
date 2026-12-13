"""Figure 1 of the paper: what R-IB and D-IB measure.

Three toy prediction grids. Each row is one probe fit (every state gets a random 0/1 label, the model
is fine-tuned on 100 labelled sequences, then predicts at held-out sequences); each column is a held-out
input, grouped by its true state. The R-IB / D-IB under each grid are computed from that grid with the
code used for the real results (pruneib.metrics.ib_from_predictions), so they are exact:

- ideal: predictions are a function of the state. R-IB 1, D-IB 1 (one row gives all three states the same
  label, as random labels do a quarter of the time; that is why D-IB is scaled by 2).
- low R-IB: predictions vary within a state, like coin flips. R-IB 0, D-IB 1.
- low D-IB: one prediction for every input. R-IB 1, D-IB 0.

Drawn at the NeurIPS text width (5.5 in), so font sizes are final when included at \\linewidth.

    .venv/bin/python scripts/diagram.py --out results   # -> ib_probe_diagram.{pdf,png}
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from pruneib.metrics import ib_from_predictions  # noqa: E402

INK, INK2, RULE = "#1f1f1f", "#6b6b6b", "#9e9e9e"
ONE, ZERO = "#4f4f4f", "#e6e6e6"  # cell shades: prediction 1 / prediction 0
STATES = ["A", "B", "C"]
PER_STATE = 3
STATE_OF = np.repeat(np.arange(len(STATES)), PER_STATE)


def by_state(rows):
    """Rows of per-state labels -> rows of per-input predictions."""
    return np.array([np.repeat(r, PER_STATE) for r in rows])


PANELS = [
    ("Ideal", by_state([[1, 0, 1], [0, 0, 1], [1, 1, 1], [0, 1, 0]])),
    ("Low R-IB",
     np.array([[1, 0, 0, 0, 0, 0, 0, 1, 0], [0, 1, 0, 1, 1, 0, 1, 1, 0],
               [0, 0, 1, 0, 1, 0, 1, 1, 1], [1, 0, 0, 1, 1, 1, 1, 0, 1]])),
    ("Low D-IB", by_state([[1] * 3, [0] * 3, [1] * 3, [0] * 3])),
]

CELL, PAD = 1.0, 0.16          # cell pitch and the surface gap between cells
GROUP_GAP = 0.5                # gap between state groups
LABEL_W = 1.25                 # room for the row labels left of each grid
PANEL_GAP = 1.9
KEY_W = 6.6                    # room for the shade key right of the last grid
N_ROWS = 4
WIDTH_IN = 5.5


def grid_width():
    return len(STATE_OF) * CELL + (len(STATES) - 1) * GROUP_GAP


def col_x(x0, j):
    return x0 + j * CELL + (j // PER_STATE) * GROUP_GAP


def draw_panel(ax, x0, title, preds):
    top = N_ROWS * CELL
    for i, row in enumerate(preds):
        y = top - (i + 1) * CELL
        ax.text(x0 - 0.3, y + CELL / 2, rf"$\hat f_{i + 1}$", ha="right", va="center", fontsize=6.5, color=INK)
        for j, v in enumerate(row):
            ax.add_patch(Rectangle((col_x(x0, j) + PAD / 2, y + PAD / 2), CELL - PAD, CELL - PAD,
                                   facecolor=ONE if v else ZERO, edgecolor="none"))
    ax.text(x0 - 0.3, -0.45, r"$\vdots$", ha="right", va="center", fontsize=7, color=INK2)
    for g, name in enumerate(STATES):  # state brackets
        a, b = col_x(x0, g * PER_STATE) + PAD / 2, col_x(x0, g * PER_STATE + PER_STATE - 1) + CELL - PAD / 2
        yb = top + 0.25
        ax.plot([a, a, b, b], [yb, yb + 0.22, yb + 0.22, yb], color=RULE, linewidth=0.6)
        ax.text((a + b) / 2, yb + 0.35, f"state {name}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    cx = x0 + grid_width() / 2
    ax.text(cx, top + 1.75, title, ha="center", va="bottom", fontsize=8.5, color=INK, fontweight="bold")
    # This grid's own R-IB / D-IB, computed exactly as for the real models.
    ib = ib_from_predictions(preds.T, STATE_OF, STATE_OF)
    r, d = ib["same_state_ib"], ib["diff_state_loss"]
    assert min(abs(r - round(r)), abs(d - round(d))) < 1e-9, (title, r, d)  # the grids are built to be exact
    ax.text(cx - 0.3, -1.05, f"R-IB = {r:.0f}", ha="right", va="center", fontsize=8, color=INK,
            fontweight="bold" if r < 0.5 else "normal")
    ax.text(cx + 0.3, -1.05, f"D-IB = {d:.0f}", ha="left", va="center", fontsize=8, color=INK,
            fontweight="bold" if d < 0.5 else "normal")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    w = grid_width()
    starts = [LABEL_W + k * (w + LABEL_W + PANEL_GAP) for k in range(len(PANELS))]
    right = starts[-1] + w + KEY_W
    y0, y1 = -1.6, N_ROWS * CELL + 2.85
    fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * (y1 - y0) / right))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, right)
    ax.set_ylim(y0, y1)
    ax.axis("off")

    for x0, (title, preds) in zip(starts, PANELS):
        draw_panel(ax, x0, title, preds)
    # Thin rule between the ideal grid and the two failure modes.
    xr = starts[0] + w + PANEL_GAP / 2 + 0.15
    ax.plot([xr, xr], [-1.4, N_ROWS * CELL + 2.6], color=RULE, linewidth=0.6)
    # Shade key, right of the last grid.
    kx = starts[-1] + w + 0.9
    for k, (face, lab) in enumerate(((ONE, "predicts 1"), (ZERO, "predicts 0"))):
        y = N_ROWS * CELL / 2 + 0.25 - k * 1.3
        ax.add_patch(Rectangle((kx, y), CELL - PAD, CELL - PAD, facecolor=face, edgecolor="none"))
        ax.text(kx + CELL + 0.2, y + (CELL - PAD) / 2, lab, ha="left", va="center", fontsize=7, color=INK)

    for ext in ("pdf", "png"):
        # no creation date, so a redraw gives identical files
        fig.savefig(args.out / f"ib_probe_diagram.{ext}", dpi=300, facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"wrote {args.out}/ib_probe_diagram.{{pdf,png}} ({WIDTH_IN} x {WIDTH_IN * (y1 - y0) / right:.2f} in)")


if __name__ == "__main__":
    main()
