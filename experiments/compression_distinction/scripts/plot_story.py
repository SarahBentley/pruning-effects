"""Wanda pruning: next-token accuracy, compression and distinction precision vs. sparsity, each as a
proportion of the unpruned model's value.

Sparsity = fraction of transformer-block weights pruned (for channel pruning, removing 25/50/75/90% of
MLP neurons removes 17/33/50/60% of block weights). Shaded bands: +/-1 standard error; for random
pruning, min-max over 3 seeds.

Reads results/summary.csv, writes results/figures/story_metrics.{png,pdf}.
  python scripts/plot_story.py
"""
import csv
import math
import os
from collections import defaultdict

import sys

import matplotlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import LW, METRIC_STYLE, MS, plt, save  # noqa: E402


def fnum(x):
  try:
    v = float(x)
    return None if math.isnan(v) else v
  except (TypeError, ValueError):
    return None


rows = list(csv.DictReader(open('results/summary.csv')))
dense = next(r for r in rows if r['run'] == 'dense')
STD = {'next_token': 'next_token_std', 'valid_traversal': 'valid_traversal_std',
       'compression_precision': 'compression_std', 'distinction_precision': 'distinction_precision_std',
       'distinction_recall': 'distinction_recall_std'}


def se(r, key):
  return fnum(r.get(STD[key])) or 0.0


def curve(method, key):
  """[(x, mean, lo, hi)] with the dense model at x=0. Band = +/-1 SE; random pruning: min..max over seeds."""
  by_s = defaultdict(list)
  for r in rows:
    if r['method'] == method:
      by_s[float(r['nominal_sparsity'])].append(r)
  d, dse = fnum(dense[key]), se(dense, key)
  pts = [(0.0, d, d - dse, d + dse)]
  for s in sorted(by_s):
    rs = by_s[s]
    vals = [fnum(r[key]) for r in rs]
    x = sum(fnum(r['block_weights_removed']) for r in rs) / len(rs)
    m = sum(vals) / len(vals)
    lo, hi = (min(vals), max(vals)) if len(rs) > 1 else (m - se(rs[0], key), m + se(rs[0], key))
    pts.append((x, m, lo, hi))
  return pts


def draw(ax, pts, color, marker, ls, label):
  xs, ms, lo, hi = zip(*pts)
  ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0)
  ax.plot(xs, ms, color=color, ls=ls, lw=LW, marker=marker, ms=MS, label=label,
          markeredgecolor='white', markeredgewidth=1.2, zorder=3)


def style_axes(ax, ylabel):
  ax.set_xlim(-0.02, 0.93)
  ax.set_ylim(-0.03, 1.05)
  ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9])
  ax.set_xlabel('Sparsity')
  ax.set_ylabel(ylabel)


# ---------- Effect of Wanda pruning on each world-model metric ----------
METRICS = [(k, *METRIC_STYLE[k]) for k in ('next_token', 'compression_precision', 'distinction_precision')]
fig, ax = plt.subplots(figsize=(9.5, 5.4))
for key, label, color, marker, ls in METRICS:
  base = fnum(dense[key])                     # each metric as a proportion of the unpruned model's value
  pts = [(x, m / base, lo / base, hi / base) for x, m, lo, hi in curve('wanda', key)]
  draw(ax, pts, color, marker, ls, label)
style_axes(ax, "Proportion of\nUnpruned Model's Score")
ax.set_ylim(-0.03, 1.06)
ax.set_title('Effect of Wanda Pruning on World Model Metrics', fontweight='bold', pad=14)
# Grouped key: a bold header (no marker) above each group of metrics
h, l = ax.get_legend_handles_labels()
blank = matplotlib.lines.Line2D([], [], ls='none')
handles = [blank, h[0], blank, h[1], h[2]]
labels = ['Prediction', l[0], 'World Model', l[1], l[2]]
leg = ax.legend(handles, labels, loc='lower left', frameon=True, facecolor='white',
                edgecolor='#cccccc', framealpha=0.95, handletextpad=0.6, borderpad=0.6)
for col in leg._legend_handle_box.get_children():          # rows are HPacker(marker area, text)
  for row in col.get_children():
    area, text = row.get_children()
    if text.get_children()[0].get_text() in ('Prediction', 'World Model'):
      text.get_children()[0].set_fontweight('bold')
      area.width, row.sep = 0, 0                            # header sits flush left, no marker slot
fig.tight_layout()
save(fig, 'story_metrics')
