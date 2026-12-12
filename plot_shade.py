"""Shared helper for the *_bysparsity figures: colour = sparsity level (one sequential scale for every method, light =
low sparsity, dark = high), method = marker shape and line style."""
import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D

LEVELS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 0.9)  # sparsity (or channel fraction c) grid
CMAP = mpl.colormaps["viridis_r"]
STYLE = {"magnitude": ("o", "-"), "wanda": ("s", "--"), "random": ("^", ":")}  # marker, line style


def shade(s):
    """Colour for sparsity s, evenly spaced over the grid's levels (by rank, so 5-25% are as distinct as 50-90%)."""
    t = np.searchsorted(LEVELS, round(s, 2)) / (len(LEVELS) - 1)
    return CMAP(0.08 + 0.92 * t)


def style(meth):
    """(marker, line style) for a method name such as magnitude, wanda-c4, ch-random."""
    base = meth.removeprefix("ch-").split("-")[0]
    return STYLE[base]


def method_handles(labels, ink="#1f1f1f"):
    """labels: {method key: display label}. Marker + line style in neutral grey."""
    return [Line2D([], [], color="#8a8a8a", ls=style(k)[1], lw=1.0, marker=style(k)[0], ms=5.5, mfc="white",
                   mec=ink, label=l) for k, l in labels.items()]


def sparsity_handles(ch):
    """Legend entries: one marker per sparsity level, in its colour."""
    return [Line2D([], [], ls="none", marker="o", ms=6.5, mfc=shade(s), mec="none",
                   label=(f"{s:g}" if ch else f"{s:.0%}")) for s in LEVELS]
