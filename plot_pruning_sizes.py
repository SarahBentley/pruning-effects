"""Pruning-effects figures by model size. Grid: row 1 = unstructured methods, row 2 = MLP channel methods (same order);
points coloured by (pruned) model size; seed-mean for random / ch-random.

    python plot_pruning_sizes.py [--metric mutual_knn|cka] [--llm qwen3-14b] [--vit dinov3-vit7b16]

Pruned ViTs are compared to dense --llm, pruned LLMs to dense --vit (eval set 0, fixed layers).
- alignment retention  = score_fixed(pruned, dense partner) / score(dense, dense partner)
- capability retention = ImageNet k-NN top-1, pruned / dense (DINOv3); WikiText-2 bpb, dense / pruned (Qwen3)
- effective size       = non-zero parameters used for features: all parameters except lm_head, minus pruned weights
                         (results/param_counts.csv from param_counts.py; achieved sparsity is over prunable weights)

Outputs (figures/<name>_<metric>.{png,pdf}):
  pruning_sparsity_combined[_channel]    alignment vs. block-weight sparsity: pruned Qwen3 (top row) and pruned DINOv3
                                        (bottom row), one panel per method; unstructured / MLP channel pruning
  results/pruning_collapse_<metric>.csv  per (method, size): collapse sparsity s1/2 (sigmoid midpoint), width, floor
  (capability: alignment vs. 1 - bpb / ImageNet accuracy and the dense linear fit are computed for the CSV below,
   but no longer drawn)
  results/pruning_capability_line_<metric>.csv  per pruned config: fitted dense line at its capability and the excess
  pruning_frontier_{vit,llm}[_all]       Pareto frontier of alignment vs. effective size (log), unstructured magnitude and
                                        Wanda; dense family (black) as reference. _all: every pruned config is drawn
                                        (all sparsities and sizes, collapsed ones included), frontier over all of them
  results/pruning_frontier_<metric>.csv  per pruned config: frontier alignment at its effective size (log-linear
                                        interpolation of the dense family; NaN outside its size range) and the excess
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path

from models import MODELS

p = argparse.ArgumentParser()
p.add_argument("--metric", default="mutual_knn", choices=["mutual_knn", "cka"])
p.add_argument("--llm", default="qwen3-14b", help="dense LLM partner for pruned ViTs")
p.add_argument("--vit", default="dinov3-vit7b16", help="dense ViT partner for pruned LLMs")
p.add_argument("--out", default="figures")
args = p.parse_args()

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
ACCENT = "#c8590f"  # Pareto expanded frontier on Qwen3 figures (contrasts with the blue Qwen3 ramp)
ACCENT_VIT = "#1b64be"  # ... and on DINOv3 figures (contrasts with the orange DINOv3 ramp)
RAMP6 = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]  # Qwen3 sizes, ordinal, light = small
CAT6 = ["#0077BB", "#EE7733", "#009988", "#CC3311", "#33BBEE", "#EE3377"]  # Pareto figures: distinct size colours
RAMP6_VIT = ["#fdc38d", "#fca65c", "#f8862f", "#e8690f", "#c4520a", "#9a3f08"]  # DINOv3 sizes (orange)
# one figure per row (unstructured | MLP channel); columns: magnitude | Wanda (C4 / ImageNet calibration) | random.
REMOVED = ("wanda", "ch-wanda")  # Wanda calibrated on WIT: a removed method; old rows in the CSVs are ignored
GRID_LLM = [["magnitude", "wanda-c4", "random"], ["ch-magnitude", "ch-wanda-c4", "ch-random"]]
GRID_VIT = [["magnitude", "wanda-in", "random"], ["ch-magnitude", "ch-wanda-in", "ch-random"]]
ROWS = ("", "_channel")  # figure-name suffix per grid row
LABEL = {"magnitude": "magnitude", "random": "random", "wanda-c4": "Wanda-C4",
         "wanda-in": "Wanda-IN"}
NICE = {"qwen3-0.6b": "0.6B", "qwen3-1.7b": "1.7B", "qwen3-4b": "4B", "qwen3-8b": "8B", "qwen3-14b": "14B",
        "dinov3-vits16": "S", "dinov3-vits16plus": "S+", "dinov3-vitb16": "B", "dinov3-vitl16": "L",
        "dinov3-vith16plus": "H+", "dinov3-vit7b16": "7B"}
MNAME = {"mutual_knn": "mutual k-NN", "cka": "CKA"}[args.metric]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
HIDE_SPARSITIES = (0.01,)  # drawn nowhere (still used in the collapse fits and CSVs)
LOW_SPARSITIES = (0.01, 0.05, 0.1, 0.15, 0.2)  # low-sparsity sweep: not drawn on the sparsity figures
CAP_SPARSITIES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.5)  # capability figures: show only these sparsities (c for channel pruning)
CAP_FRAC = 0.75  # capability figures: show pruned configs with capability >= CAP_FRAC x smallest dense model
DOT = dict(s=32, edgecolors="white", linewidths=0.7, zorder=3)

p1 = pd.read_csv("results/prh_cross.csv")
p1 = p1[p1.metric == args.metric]
acc = pd.concat([pd.read_csv(f) for f in glob.glob("results/imagenet/*/*.csv")])
acc = acc.groupby(["model", "method", "sparsity", "seed"], as_index=False).imagenet_knn_top1.last()
params = pd.read_csv("results/param_counts.csv").set_index("model")


def label(meth):
    return ("channel " if meth.startswith("ch-") else "") + LABEL[meth.removeprefix("ch-")]


def save(fig, name):
    os.makedirs(args.out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"{name}_{args.metric}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {args.out}/{name}_{args.metric}.png/.pdf")


def finish(fig, axes, colors, models, family, title, extra=(), legend_title=None, two_rows=False, right=False):
    h = [Line2D([], [], ls="none", marker="o", ms=6, mfc=colors[m], mec="white", label=NICE[m]) for m in models]
    if right:  # one column to the right of the panels
        fig.legend(handles=h + list(extra), frameon=False, fontsize=8, ncol=1, loc="center left",
                   bbox_to_anchor=(1.0, 0.5), title=legend_title or f"pruned {family} size", title_fontsize=8)
    elif two_rows:  # sizes on the first row, extras on the second (legend fills column-major)
        n = max(len(h), len(extra))
        blank = lambda: Line2D([], [], ls="none", label=" ")  # noqa: E731
        r1 = h + [blank() for _ in range(n - len(h))]
        r2 = list(extra) + [blank() for _ in range(n - len(extra))]
        fig.legend(handles=[x for pair in zip(r1, r2) for x in pair], frameon=False, fontsize=7.5, ncol=n,
                   loc="upper center", bbox_to_anchor=(0.5, 0.0), title=legend_title or f"pruned {family} size",
                   title_fontsize=8, handlelength=1.8, columnspacing=1.0, handletextpad=0.5)
    else:
        fig.legend(handles=h + list(extra), frameon=False, fontsize=8, ncol=len(h) + len(extra), loc="upper center",
                   bbox_to_anchor=(0.5, 0.0), title=legend_title or f"pruned {family} size", title_fontsize=8)
    fig.suptitle(title.replace("  (", "\n(", 1), fontsize=10, color=INK)
    for ax in axes.flat:
        ax.grid(color=GRID, lw=0.8)
        if not ax.has_data():
            ax.set_visible(False)
    fig.tight_layout(h_pad=1.5)


def prep(df, dense, cap_col, cap_ret):
    """Per (model, method, c): seed-mean of block sparsity, score, retentions, effective size."""
    df = df.copy()
    df["align_ret"] = df.score_fixed / df.model.map(dense.score)
    df["cap_ret"] = cap_ret(df[cap_col], df.model.map(dense[cap_col]))
    df["eff"] = df.model.map(params.total_params) - df.sparsity * df.model.map(params.prunable_weights)
    df["cap"] = df[cap_col]
    return df.groupby(["model", "method", "sparsity_c"], as_index=False)[
        ["sparsity", "score_fixed", "align_ret", "cap_ret", "cap", "eff"]].mean()


def panels(d, grid, models, draw, sharex=True, w=3.0, h=2.9, palette=None):
    ramp = palette or (RAMP6_VIT if models[0].startswith("dinov3") else RAMP6)
    colors = dict(zip(models, ramp[:len(models)] if palette else ramp[-len(models):]))
    nr, nc = len(grid), max(map(len, grid))
    fig, axes = plt.subplots(nr, nc, figsize=(nc * w, nr * h), sharey=True, sharex=sharex, squeeze=False)
    for r, row in enumerate(grid):
        for c, meth in enumerate(row):
            ax = axes[r, c]
            e = d[(d.method == meth) & ~d.sparsity_c.round(2).isin(HIDE_SPARSITIES)]
            if len(e):
                draw(ax, e, colors)
                ax.set_title(label(meth), fontsize=9, color=INK)
    return fig, axes, colors


def sigmoid(x, top, floor, x50, w):
    return floor + (top - floor) / (1 + np.exp((x - x50) / w))


def fit_collapse(x, y, top, floor):
    """Least-squares fit of the collapse midpoint x50 and width w (top = dense alignment, floor = collapse floor fixed).
    Grid search (no scipy). Returns (x50, w)."""
    X50, W = np.meshgrid(np.linspace(0, 1.2, 481), np.geomspace(0.005, 0.3, 80), indexing="ij")
    pred = sigmoid(x[None, None, :], top, floor, X50[..., None], W[..., None])
    sse = ((pred - y[None, None, :]) ** 2).sum(-1)
    i = np.unravel_index(sse.argmin(), sse.shape)
    return X50[i], W[i]


def collapse_fits(d, dense):
    """Collapse fits (no figure; the sparsity figures are sparsity_combined). Per pruned model size: a sigmoid from its
    dense alignment (sparsity 0) down to its collapse floor (mean random-pruning score at 75-90% block sparsity);
    the midpoint s1/2 = collapse sparsity. Returns a table of s1/2 per (method, model) for every method in d
    (zero / ch-zero excluded)."""
    rnd = d[(d.method == "random") & (d.sparsity >= 0.74)]
    floor = rnd.groupby("model").score_fixed.mean()
    rows = []
    for (meth, m), f in d[~d.method.isin(["zero", "ch-zero"])].groupby(["method", "model"]):
        f = f.sort_values("sparsity")
        x = np.r_[0.0, f.sparsity.values]
        y = np.r_[dense.loc[m, "score"], f.score_fixed.values]
        x50, w = fit_collapse(x, y, dense.loc[m, "score"], floor[m])
        rows.append(dict(method=meth, model=m, x50=x50, w=w, floor=floor[m], top=dense.loc[m, "score"], n=len(f),
                         min_sparsity=f.sparsity.min(), max_sparsity=f.sparsity.max()))
    return pd.DataFrame(rows)


def capability_fig(d, dense, grid, models, family, cap_col, title, name, llm):
    """Alignment (fixed) vs. raw capability. Reference: the dense family (black) and a linear fit of dense alignment
    on 1 - bpb (Qwen3; Huh et al. Fig. 3) or on ImageNet accuracy (DINOv3), extrapolated (dashed)."""
    # x = 1 - bpb (Qwen3) or accuracy (DINOv3), linear. Only the CAP_SPARSITIES configs are shown (no capability cut);
    # the axes span all shown points.
    lin = (lambda x: 1 - x) if llm else (lambda x: x)
    dd = dense.loc[models].sort_values(cap_col)
    dx = lin(dd[cap_col].values)
    fit = np.polyfit(dx, dd.score.values, 1)
    shown = d[d.sparsity_c.round(2).isin(CAP_SPARSITIES) & d.cap.notna()]
    span = max(lin(shown.cap).max(), dx.max()) - min(lin(shown.cap).min(), dx.min())
    XMIN = min(lin(shown.cap).min(), dx.min()) - 0.03 * span
    xmax = max(lin(shown.cap).max(), dx.max()) + 0.03 * span
    xs = np.linspace(XMIN, xmax, 200)
    ys = pd.concat([shown.score_fixed, dd.score])
    pad = 0.08 * (ys.max() - ys.min())
    ylim = (ys.min() - pad, ys.max() + pad)

    def draw(ax, e, colors):
        ax.plot(xs, np.polyval(fit, xs), color=MUTED, lw=1.0, ls="--", zorder=1)
        ax.plot(dx, dd.score, color=INK, lw=1.5, zorder=2)
        ax.scatter(dx, dd.score, s=40, color=[colors[m] for m in dd.index], edgecolors=INK, linewidths=1.1, zorder=4)
        for m in models:
            f = e[(e.model == m) & e.index.isin(shown.index)]
            ax.scatter(lin(f.cap), f.score_fixed, color=colors[m], **DOT)
    fig, axes, colors = panels(d, grid, models, draw, h=2.8)
    for ax in axes.flat:
        ax.set_ylim(*ylim)
        ax.set_xlim(XMIN, xmax)
        if not llm:
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    for ax in axes[-1]:
        ax.set_xlabel("1 − bits-per-byte (WikiText-2)" if llm else "ImageNet k-NN top-1")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"alignment ({MNAME})")
    fitlab = "linear fit to dense (vs. 1 − bpb)" if llm else "linear fit to dense (vs. accuracy)"
    extra = [Line2D([], [], color=INK, lw=1.5, marker="o", ms=6, mfc="white", mec=INK, label="dense family"),
             Line2D([], [], color=MUTED, lw=1.0, ls="--", label=fitlab)]
    drawn = d.method.isin(sum(grid, []))
    title = (f"{title}  (shown: sparsity / channel fraction " + ", ".join(f"{x:.0%}" for x in CAP_SPARSITIES)
             + f"; {shown.method.isin(sum(grid, [])).sum()}/{drawn.sum()} pruned configs)")
    finish(fig, axes, colors, models, family, title, extra)
    plt.close(fig)  # capability figures are hard to read: not saved (the capability-line CSV is still written)
    line = np.polyval(fit, lin(d.cap.values))
    inr = (d.cap >= dd[cap_col].min()) & (d.cap <= dd[cap_col].max())
    return d.assign(line=line, excess=d.score_fixed - line, in_dense_range=inr, shown=d.index.isin(shown.index))


def cap_cut(d, dense, models, cap_col, llm):
    """Non-collapsed mask: capability >= CAP_FRAC x the weakest dense model (capability = 1/bpb or accuracy).
    Returns (mask over d, title suffix)."""
    dc = dense.loc[models, cap_col]
    if llm:
        floor, weakest = dc.max() / CAP_FRAC, dc.idxmax()
        mask, txt = d.cap <= floor, f"bpb ≤ {floor:.2f}"
    else:
        floor, weakest = dc.min() * CAP_FRAC, dc.idxmin()
        mask, txt = d.cap >= floor, f"ImageNet ≥ {floor:.1%}"
    return mask, (f"  (shown: capability ≥ {CAP_FRAC:g} × dense {NICE[weakest]}, i.e. {txt}; "
                  f"{int(mask.sum())}/{len(d)} pruned configs)")


def pareto(eff, score):
    """Boolean mask of the Pareto-optimal points (smaller effective size, higher alignment): a point is kept iff no
    point at most as large aligns better."""
    o = np.lexsort((-np.asarray(score), np.asarray(eff)))  # by size, ties: best score first
    keep, best = np.zeros(len(o), bool), -np.inf
    for i in o:
        if score[i] > best:
            keep[i], best = True, score[i]
    return keep


PARETO_MIN_FRAC = 0.5  # Pareto figures (DINOv3): drop pruned configs smaller than this x the smallest dense model
PARETO_MAX_SPARSITY = 0.5  # Pareto figures: only configs below 50% sparsity (channel fraction for ch-*)
PARETO_MIN_EFF_LLM = 5e8  # Pareto figures (Qwen3): x-axis and pruned configs cut at 500M effective parameters


def smooth(ax, x, y, **kw):
    """Smooth monotone curve through (x, y) points, interpolated with PCHIP in log x (no overshoot)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return
    lx = np.log(x)
    xs = np.linspace(lx.min(), lx.max(), 300)
    ax.plot(np.exp(xs), PchipInterpolator(lx, y)(xs), **kw)


def compress_low(axes, ys, dense_min, k=4.0):
    """Piecewise-linear y-axis: values below t (just under the smallest dense model's alignment) are drawn k times
    compressed, so collapsed configs stay visible without flattening the frontier. Axis-break marks (//) on the y
    axis at t. Returns (t, k)."""
    step = 0.01 if dense_min < 0.3 else 0.05
    t = np.floor(dense_min * 0.85 / step) * step
    fwd = lambda y: np.where(y >= t, y, t - (t - y) / k)  # noqa: E731
    inv = lambda y: np.where(y >= t, y, t - (t - y) * k)  # noqa: E731
    lo, hi = ys.min(), ys.max()
    up = [v for v in plt.MaxNLocator(5).tick_values(t, hi) if v >= t - 1e-9]
    down = [v for v in plt.MaxNLocator(2).tick_values(lo, t) if v < t - 0.4 * (t - lo)]  # clear of t's label
    ticks = sorted({round(v, 3) for v in np.r_[down, up] if lo - 1e-9 <= v <= hi + 0.01})
    pad = (hi - t) * 0.06
    for ax in axes.flat:
        ax.set_yscale("function", functions=(fwd, inv))
        ax.set_ylim(lo - pad * k * 0.5, hi + pad)
        ax.yaxis.set_major_locator(plt.FixedLocator(ticks))
        ax.yaxis.set_minor_locator(plt.NullLocator())
        tr = ax.get_yaxis_transform()  # x in axes coords, y in data coords
        ax.plot([0], [t], transform=tr, marker="s", ms=7, mfc="white", mec="none", clip_on=False, zorder=6)
        ax.plot([0], [t], transform=tr, marker=BREAK, ms=9, mfc="none", mec=MUTED, mew=1.0, clip_on=False, zorder=7)
    return t, k


# axis-break mark: two short parallel slashes
BREAK = Path([(-1, -1.0), (1, -0.1), (-1, 0.1), (1, 1.0)], [Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO])


ACC, ACC_DARK = "#E6A817", "#9A6B00"  # gold: not one of the size colours, so the gain stands out


def frontier_flags(d, dense, models, cap_col, llm):
    """Per config: on_pareto (pruned only, per method) and on_pareto_expanded (with dense), using the standard cuts
    (sparsity < PARETO_MAX_SPARSITY, size >= the Pareto size cut), plus the dense excess (log-linear interpolation of
    the dense family; NaN outside the dense size range)."""
    big, tot = models[-1], params.total_params
    min_eff = PARETO_MIN_EFF_LLM if llm else PARETO_MIN_FRAC * tot.reindex(models).min()
    ok = ((d.eff.values >= min_eff) & (d.sparsity_c.values < PARETO_MAX_SPARSITY - 1e-9)
          & ~d.sparsity_c.round(2).isin(HIDE_SPARSITIES).values)
    on, onc = np.zeros(len(d), bool), np.zeros(len(d), bool)
    dfull = dense.loc[models].assign(eff=tot.reindex(models).values)
    for meth, g in d[ok].groupby("method"):
        idx = np.flatnonzero((d.method.values == meth) & ok)
        on[idx[pareto(g.eff.values, g.score_fixed.values)]] = True
        both = pareto(np.r_[g.eff.values, dfull.eff.values], np.r_[g.score_fixed.values, dfull.score.values])
        onc[idx[both[:len(g)]]] = True
    shown, _ = cap_cut(d, dense, models, cap_col, llm)
    dl = dfull.sort_values("eff")
    x, y = np.log(dl.eff.values), dl.score.values
    lx = np.log(d.eff.values)
    fr = np.where((lx >= x.min()) & (lx <= x.max()), np.interp(lx, x, y), np.nan)
    return d.assign(on_pareto=on, on_pareto_expanded=onc, rel_size=d.eff / tot[big], frontier=fr,
                    excess=d.score_fixed - fr, shown=shown)


def frontier_row(axes, d, dense, row, models, llm, colors, show_all):
    """One row of Pareto panels (one per method): alignment vs. effective size (log x). Black: the dense family's
    frontier; dashed gold: the frontier expanded with that method's pruned configs (upper envelope of the smoothed
    dense and expanded curves, PCHIP in log size); gold area: the gain from pruning. Standard version: pruned configs
    below PARETO_MAX_SPARSITY and above the size cut. show_all: every sparsity (collapsed configs included; Qwen3
    still cut at 500M), the collapsed range compressed below an axis break, and no line left of the smallest dense
    model."""
    big, tot = models[-1], params.total_params
    min_eff = PARETO_MIN_EFF_LLM if llm else PARETO_MIN_FRAC * tot.reindex(models).min()
    dd = dense.loc[models].assign(eff=tot.reindex(models).values).sort_values("eff")
    dd = dd[pareto(dd.eff.values, dd.score.values)]
    dall = dense.loc[models].assign(eff=tot.reindex(models).values)[["eff", "score"]]
    ldd = np.log(dd.eff.values)
    dense_at = PchipInterpolator(ldd, dd.score.values)
    lo_on = np.inf
    for ax, meth in zip(axes, row):
        e = d[(d.method == meth) & ~d.sparsity_c.round(2).isin(HIDE_SPARSITIES)]
        smooth(ax, dd.eff, dd.score, color=INK, lw=1.5, zorder=2)
        ax.scatter(dd.eff, dd.score, s=40, color=[colors[m] for m in dd.index], edgecolors=INK,
                   linewidths=1.1, zorder=4)
        for m in dd.index:  # dense model size labels
            ax.annotate(NICE[m], (dd.eff[m], dd.score[m]), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7, color=MUTED, zorder=5)
        keep = (((e.eff >= min_eff) if llm else np.ones(len(e), bool)) if show_all
                else (e.eff >= min_eff) & (e.sparsity_c < PARETO_MAX_SPARSITY - 1e-9))
        pr = e[keep][["eff", "score_fixed", "model"]].rename(columns={"score_fixed": "score"})
        allp = pd.concat([dall.assign(model=dall.index, dense=True), pr.assign(dense=False)], ignore_index=True)
        x = allp[pareto(allp.eff.values, allp.score.values)].sort_values("eff")
        if x.eff.max() < tot[big]:  # run the expanded frontier on to the biggest dense model
            x = pd.concat([x, allp[allp.dense & (allp.model == big)]]).sort_values("eff")
        lg = np.linspace(np.log(x.eff.min()), np.log(x.eff.max()), 400)
        ye = PchipInterpolator(np.log(x.eff.values), x.score.values)(lg) if len(x) > 1 else np.full_like(lg, x.score.iloc[0])
        inside = (lg >= ldd.min()) & (lg <= ldd.max())
        yd = np.where(inside, dense_at(np.clip(lg, ldd.min(), ldd.max())), -np.inf)
        env = np.maximum(ye, yd)
        ax.fill_between(np.exp(lg[inside]), yd[inside], env[inside], color=ACC, alpha=0.45, lw=0, zorder=1)
        ln = lg >= ldd.min() - 1e-9 if show_all else np.ones_like(lg, bool)
        ax.plot(np.exp(lg[ln]), env[ln], color=ACC_DARK, lw=2.0, ls=(0, (4, 2)), zorder=3)
        q = x[~x.dense]  # pruned configs on the expanded frontier, above the dense curve
        lq = np.log(q.eff.values)
        qin = (lq >= ldd.min()) & (lq <= ldd.max())
        q = q[~qin | (q.score.values >= dense_at(np.clip(lq, ldd.min(), ldd.max())) - 1e-9)]
        ax.scatter(q.eff, q.score, color=[colors[m] for m in q.model], **DOT)
        on_f = set(zip(q.eff.round(0), q.score.round(6)))
        rest = pr[[(round(u), round(v, 6)) not in on_f for u, v in zip(pr.eff, pr.score)]]
        ax.scatter(rest.eff, rest.score, s=32, color=[colors[m] for m in rest.model], alpha=0.3, edgecolors="none",
                   zorder=2.5)
        ax.set_title(label(meth), fontsize=9, color=INK)
        ax.grid(color=GRID, lw=0.8)
        lo_on = min(lo_on, q.eff.min() if len(q) else np.inf)
    drawn = d[d.method.isin(row) & ~d.sparsity_c.round(2).isin(HIDE_SPARSITIES)
              & ((d.eff >= min_eff) if llm else True)]
    if llm:
        lo = min_eff
    else:
        lo = (drawn.eff.min() if show_all else min(dd.eff.min(), lo_on)) / 1.3
    hi = tot[big] * 1.4
    span = np.log10(hi / lo)  # fewer ticks the more decades the axis spans
    mults = (1, 2, 5) if span < 2.2 else ((1, 3) if span < 3.2 else (1,))
    ticks = [m * 10.0 ** k for k in range(6, 12) for m in mults if lo <= m * 10.0 ** k <= hi]
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(plt.FixedLocator(ticks))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.xaxis.set_major_formatter(plt.FuncFormatter(
            lambda v, _: f"{v / 1e9:g}B" if v >= 1e9 else f"{v / 1e6:g}M"))
        ax.set_xlabel("effective size (parameters, log)")
    if show_all:  # compress the collapsed range so the frontier keeps most of the height
        compress_low(np.asarray(axes), drawn.score_fixed, dd.score.min())
    if not show_all:
        ys = np.r_[dd.score.values, drawn[(drawn.eff >= lo)
                                          & (drawn.sparsity_c < PARETO_MAX_SPARSITY - 1e-9)].score_fixed.values]
        pad = (ys.max() - ys.min()) * 0.06
        for ax in axes:
            ax.set_ylim(ys.min() - pad, ys.max() + 2 * pad)


def frontier_pair(parts, name, title, show_all=False):
    """One Pareto figure per pruning method: pruned Qwen3 (left) and pruned DINOv3 (right) side by side, each panel
    with its own title and size legend; one legend for the line styles at the bottom.
    parts: (d, dense, method, models, family, panel title, llm)."""
    fig = plt.figure(figsize=(8.0, 4.4 if show_all else 4.0), layout="constrained")
    subs = fig.subfigures(1, len(parts), wspace=0.03)
    for sf, (d, dense, meth, models, family, ptitle, llm) in zip(subs, parts):
        ax = sf.subplots(1, 1)
        colors = dict(zip(models, CAT6[:len(models)]))
        frontier_row([ax], d, dense, [meth], models, llm, colors, show_all)
        ax.set_title(ptitle, fontsize=9, color=INK)
        ax.set_ylabel(f"alignment ({MNAME})")
        h = [Line2D([], [], ls="none", marker="o", ms=6, mfc=colors[m], mec="white", label=NICE[m]) for m in models]
        fam = Line2D([], [], ls="none", label=family)  # family name in front of its size entries
        leg = sf.legend(handles=[fam] + h, fontsize=7.5, frameon=False, ncol=len(h) + 1, loc="outside lower center",
                        handlelength=0.8, handletextpad=0.3, columnspacing=0.8)
        leg.get_texts()[0].set_fontweight("bold")
    style = [Line2D([], [], color=INK, lw=1.5, label="dense frontier"),
             Line2D([], [], color=ACC_DARK, lw=2.0, ls=(0, (4, 2)), label="expanded frontier (dense + pruned)"),
             Patch(color=ACC, alpha=0.45, lw=0, label="gain from pruning"),
             Line2D([], [], ls="none", marker="o", ms=6, mfc=MUTED, mec="none", alpha=0.3, label="pruned, off frontier")]
    fig.legend(handles=style, fontsize=7.5, frameon=False, ncol=4, loc="outside lower center", handlelength=2.0,
               columnspacing=1.0)
    fig.suptitle(title, fontsize=10.5, color=INK)
    save(fig, name)


def common(df):
    df = df[(df.metric == args.metric) & ~df.method_x.isin(REMOVED)]
    return df.rename(columns={"model_x": "model", "method_x": "method", "sparsity_x": "sparsity_c",
                              "achieved_sparsity_x": "sparsity", "seed_x": "seed"})


out = []
# --- pruned DINOv3 vs. dense Qwen3 ---------------------------------------------------
vits = [m for m in MODELS if m.startswith("dinov3-")]
V = common(pd.read_csv("results/pruning_cross_vit.csv"))
V = V[V.model_y == args.llm].merge(acc.rename(columns={"sparsity": "sparsity_c"}),
                                   on=["model", "method", "sparsity_c", "seed"], how="left")
dv = p1[p1.model_x == args.llm].set_index("model_y")[["score"]].loc[vits]
dv["imagenet_knn_top1"] = acc[acc.method == "none"].set_index("model").imagenet_knn_top1.reindex(vits)
Vd = prep(V, dv, "imagenet_knn_top1", lambda x, x0: x / x0)
sp_out, cap_out = [], []


SPARSITY_TITLE = {"llm": f"Pruned Language vs Dense Vision Model (DINOv3-{NICE[args.vit]}) Alignment",
                  "vit": f"Pruned Vision vs Dense Language Model (Qwen3-{NICE[args.llm]}) Alignment"}


def sparsity_combined(parts, name, xmax=1.0):
    """Unstructured sparsity figures stacked: one row per family (pruned Qwen3 on top, pruned DINOv3 below), lines
    connecting each size's configs from its dense alignment at sparsity 0. parts: (d, row, models, family, title, fits)."""
    # one sub-figure per family row, with its own title and legend, so the panels can use the full width
    fig = plt.figure(figsize=(10.0, 7.0), layout="constrained")
    subs = fig.subfigures(len(parts), 1, hspace=0.04)
    axes = np.array([sf.subplots(1, max(len(p[1]) for p in parts)) for sf in subs])
    for ax in axes.flat[1:]:  # one y-scale across both rows; tick labels only on the left column
        ax.sharey(axes.flat[0])
    for ax in axes[:, 1:].flat:
        ax.tick_params(labelleft=False)
    for r, (d, row, models, family, title, fits) in enumerate(parts):
        ramp = RAMP6_VIT if models[0].startswith("dinov3") else RAMP6
        colors = dict(zip(models, ramp[-len(models):]))
        fits = fits.set_index(["method", "model"])
        for c, meth in enumerate(row):
            ax = axes[r, c]
            e = d[(d.method == meth) & ~d.sparsity_c.round(2).isin(HIDE_SPARSITIES)]
            for m in models:
                f = e[(e.model == m) & ~e.sparsity_c.round(2).isin(LOW_SPARSITIES)].sort_values("sparsity")
                if f.empty:
                    continue
                x, y = np.r_[0.0, f.sparsity.values], np.r_[fits.loc[(meth, m), "top"], f.score_fixed.values]
                ax.plot(x, y, color=colors[m], lw=1.3, zorder=2)
                ax.scatter(x, y, color=colors[m], **DOT)
            ax.set_title(label(meth), fontsize=9, color=INK)
            ax.grid(color=GRID, lw=0.8)
            ax.set_xlim(-0.02, xmax)
        subs[r].suptitle(title, fontsize=10.5, color=INK)
        axes[r, 0].set_ylabel(f"alignment ({MNAME})")
        h = [Line2D([], [], color=colors[m], lw=1.3, marker="o", ms=6, mec="white", label=NICE[m]) for m in models]
        fam = Line2D([], [], ls="none", label=family)  # family name in front of its size entries
        leg = subs[r].legend(handles=[fam] + h, fontsize=8, frameon=False, ncol=len(h) + 1, loc="outside lower center",
                             handlelength=1.6, columnspacing=1.2)
        leg.get_texts()[0].set_fontweight("bold")
    for ax in axes[-1]:
        ax.set_xlabel("Sparsity")

    save(fig, name)


def family_figs(d, dense, grid, models, family, t, tag, cap_col, llm, partner):
    """One figure per grid row (unstructured, then MLP channel) for each figure type. The returned tables cover all
    methods in d, so they are kept once per family."""
    sp = collapse_fits(d, dense)
    for row, suf in zip(grid, ROWS):
        tt = t + (" — MLP channel pruning" if suf else " — unstructured pruning")
        cap = capability_fig(d, dense, [row], models, family, cap_col, tt, f"pruning_capability_{tag}{suf}", llm)
    # Pareto flags: per method over all of d (the figures, made below, show unstructured magnitude and Wanda only)
    fr = frontier_flags(d, dense, models, cap_col, llm)
    sp_out.append(sp)
    cap_out.append(cap)
    out.append(fr.assign(partner=partner))


t = f"Pruned DINOv3 vs. dense Qwen3-{NICE[args.llm]}"
family_figs(Vd, dv, GRID_VIT, vits, "DINOv3", t, "vit", "imagenet_knn_top1", False, args.llm)

# --- pruned Qwen3 vs. dense DINOv3 ---------------------------------------------------
llms = [m for m in MODELS if m.startswith("qwen3-")]
L = common(pd.read_csv("results/pruning_cross_llm.csv"))
L = L[L.model_y == args.vit].rename(columns={"wikitext_bpb_x": "bpb"})
dl = p1[p1.model_y == args.vit].set_index("model_x")[["score", "wikitext_bpb_x"]].loc[llms].rename(
    columns={"wikitext_bpb_x": "bpb"})
Ld = prep(L, dl, "bpb", lambda x, x0: x0 / x)
t = f"Pruned Qwen3 vs. dense DINOv3 ViT-{NICE[args.vit]}"
family_figs(Ld, dl, GRID_LLM, llms, "Qwen3", t, "llm", "bpb", True, args.vit)

for r, suf in enumerate(ROWS):  # unstructured, then MLP channel: pruned Qwen3 on top, pruned DINOv3 below
    ct = "\n(MLP Channel Pruning)" if suf else ""
    sparsity_combined([(Ld, GRID_LLM[r], llms, "Qwen3", SPARSITY_TITLE["llm"] + ct, sp_out[1]),
                       (Vd, GRID_VIT[r], vits, "DINOv3", SPARSITY_TITLE["vit"] + ct, sp_out[0])],
                      f"pruning_sparsity_combined{suf}", xmax=0.8 if suf else 1.0)  # channel: max ~0.73

# Pareto figures: one per method (magnitude: main text; Wanda: appendix), language and vision side by side
for meth, lm, vm, mt in (("magnitude", "magnitude", "magnitude", "Magnitude Pruning"),
                         ("wanda", "wanda-c4", "wanda-in", "Wanda Pruning")):
    for show_all, suf in ((False, ""), (True, "_all")):
        frontier_pair([(Ld, dl, lm, llms, "Qwen3", f"Pruned Language vs Dense Vision (DINOv3-{NICE[args.vit]})", True),
                       (Vd, dv, vm, vits, "DINOv3", f"Pruned Vision vs Dense Language (Qwen3-{NICE[args.llm]})", False)],
                      f"pruning_frontier_{meth}{suf}",
                      f"Pareto Frontier of Alignment: Dense vs Pruned ({mt})", show_all=show_all)

f = pd.concat(out)
f.to_csv(f"results/pruning_frontier_{args.metric}.csv", index=False)
ok = f.dropna(subset=["excess"])
print(f"frontier ({args.metric}): {len(ok)} configs in dense size range; above frontier: {(ok.excess > 0).sum()}")
ok = ok[ok.shown]
for fam, g in ok.groupby(ok.model.str.split("-").str[0]):
    print(f"frontier ({args.metric}, shown only) {fam}: n={len(g)} above={(g.excess > 0).sum()} "
          f">0.005={(g.excess > 0.005).sum()} max={g.excess.max():+.4f} median={g.excess.median():+.4f}")
print(ok.sort_values("excess", ascending=False).head(12)[["model", "method", "sparsity_c", "eff", "score_fixed",
                                                         "frontier", "excess"]].to_string(index=False))

c = pd.concat(cap_out).dropna(subset=["cap"])
c.to_csv(f"results/pruning_capability_line_{args.metric}.csv", index=False)
c["fam"] = c.model.str.split("-").str[0]
for (fam, r), g in c[c.shown].groupby(["fam", "in_dense_range"]):
    print(f"capability line ({args.metric}, shown only) {fam} in_dense_range={r}: n={len(g)} above={(g.excess > 0).sum()} "
          f"median excess={g.excess.median():+.4f}")
print(c[c.shown].groupby(["fam", "method"]).apply(lambda g: f"{(g.excess > 0).sum()}/{len(g)} med {g.excess.median():+.3f}",
                                         include_groups=False).to_string())

sp = pd.concat(sp_out)
sp.to_csv(f"results/pruning_collapse_{args.metric}.csv", index=False)
sp["x50_str"] = [f"<{r.min_sparsity:.2f}" if r.x50 < r.min_sparsity else (f">{r.max_sparsity:.2f}" if r.x50 > r.max_sparsity
                 else f"{r.x50:.2f}") for r in sp.itertuples()]
print(f"collapse sparsity s1/2 ({args.metric}):")
print(sp.pivot(index="method", columns="model", values="x50_str").to_string())

big = f[f.model.isin(["qwen3-14b", "dinov3-vit7b16"])].dropna(subset=["excess"])
for meth, g in f[f.on_pareto].groupby(["partner", "method"]):
    print(f"pareto ({args.metric}) {meth}: " + "  ".join(f"{r.model}@{r.sparsity_c:g}:{r.rel_size:.3f}->{r.score_fixed:.3f}"
                                                         for r in g.sort_values("eff").itertuples()))
for (m, meth), g in big.groupby(["model", "method"]):
    print(f"biggest vs dense frontier ({args.metric}) {m} {meth}: " + "  ".join(
        f"{r.sparsity:.2f}->{r.rel_size:.2f}:{r.excess:+.4f}" for r in g.sort_values("sparsity").itertuples()))
