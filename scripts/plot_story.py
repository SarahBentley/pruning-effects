"""Poster figures (seaborn "talk" context).

  story_metrics: Wanda (per output), every world-model metric vs. sparsity.
  story_methods: compression precision and distinction recall vs. sparsity, one line per method.

Sparsity = fraction of transformer-block weights pruned (for channel pruning, removing 25/50/75/90% of
MLP neurons removes 17/33/50/60% of block weights). Shaded bands: +/-1 standard error; for random
pruning, min-max over 3 seeds.

Reads results/summary.csv, writes results/figures/story_*.{png,pdf}.
  python scripts/plot_story.py
"""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

OUT = 'results/figures'
sns.set_theme(context='talk', style='whitegrid')
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
LW, MS = 3.2, 10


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


def save(fig, name):
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
  print('wrote', os.path.join(OUT, name + '.{png,pdf}'))


# ---------- Effect of Wanda pruning on each world-model metric ----------
METRICS = [  # key, label, color, marker, linestyle
    ('next_token', 'Next-Token Accuracy\n(top move legal)', '#257de0', 'o', '--'),
    ('compression_precision', 'Compression Precision', '#f47230', 's', '-'),
    ('distinction_precision', 'Distinction Precision', '#d49a00', 'D', '-'),
]
fig, ax = plt.subplots(figsize=(9.5, 5.4))
for key, label, color, marker, ls in METRICS:
  base = fnum(dense[key])                     # each metric as a proportion of the unpruned model's value
  pts = [(x, m / base, lo / base, hi / base) for x, m, lo, hi in curve('wanda_output', key)]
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

# ---------- Which pruning method preserves the world model ----------
METHODS = [  # id, label, color, marker, linestyle
    ('random', 'Random', '#257de0', 'o', '-'),
    ('magnitude', 'Magnitude', '#f47230', 's', '-'),
    ('wanda_matrix', 'Wanda (per matrix)', '#00b894', '^', '-'),
    ('wanda_output', 'Wanda (per output)', '#f2a600', 'v', '-'),
    ('channel_magnitude', 'Channel (magnitude)', '#ee7fac', 'D', '--'),
    ('channel_wanda', 'Channel (Wanda)', '#008a17', 'P', '--'),
]
fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), sharex=True)
for ax, (key, ylabel) in zip(axes, [('compression_precision', 'Compression Precision'),
                                    ('distinction_recall', 'Distinction Recall')]):
  for mid, label, color, marker, ls in METHODS:
    draw(ax, curve(mid, key), color, marker, ls, label)
  style_axes(ax, ylabel)
fig.suptitle('How Does Pruning Method Affect the World Model?', fontweight='bold', y=0.99)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 0.925))
fig.subplots_adjust(top=0.75, bottom=0.13, left=0.07, right=0.985, wspace=0.22)
save(fig, 'story_methods')
