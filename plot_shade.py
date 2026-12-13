"""Shared helper for the HellaSwag / ImageNet accuracy figures: each method keeps its own colour, and its points are
shaded within that colour by sparsity (light tint = low sparsity, dark shade = high); method also = marker shape."""
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

LEVELS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 0.9)  # sparsity (or channel fraction c) grid
MARKER = {"magnitude": "o", "wanda": "s", "random": "^"}
GREY = "#6b6b6b"


def shade(col, s):
    """Colour for sparsity s in the method colour col, evenly spaced over the grid's levels (by rank, so 5-25% are as
    distinct as 50-90%): from a light tint (15% colour) through the pure colour (middle) to a dark shade (55% black)."""
    t = np.searchsorted(LEVELS, round(s, 2)) / (len(LEVELS) - 1)
    c = np.array(to_rgb(col))
    if t <= 0.5:
        w = 0.15 + 1.7 * t  # 0.15 -> 1.0 of the colour, rest white
        return tuple(c * w + (1 - w))
    return tuple(c * (1 - 1.1 * (t - 0.5)))  # 1.0 -> 0.45 brightness


def marker(meth):
    """Marker for a method name such as magnitude, wanda-c4, ch-random."""
    return MARKER[meth.removeprefix("ch-").split("-")[0]]


def method_handles(labels):
    """labels: {method key: (display label, colour)}. Line + marker in the method's colour."""
    return [Line2D([], [], color=c, lw=1.2, marker=marker(k), ms=6, mfc=c, mec="white", label=l)
            for k, (l, c) in labels.items()]


def sparsity_handles(ch):
    """Legend entries: one grey marker per sparsity level, shaded the way every method's points are."""
    return [Line2D([], [], ls="none", marker="o", ms=6.5, mfc=shade(GREY, s), mec="none",
                   label=(f"{s:g}" if ch else f"{s:.0%}")) for s in LEVELS]
