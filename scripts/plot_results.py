"""Plot each metric vs. fraction of block linear weights removed, one line per pruning method.

Reads results/summary.csv (from scripts/aggregate.py), writes results/figures/*.{png,pdf}.
  python scripts/plot_results.py
"""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'results/figures'
os.makedirs(OUT, exist_ok=True)

# Validated reference categorical palette (dataviz skill), fixed order. Identity is also carried by
# marker shape and line style (structured = dashed), so color is never the only cue.
METHODS = [  # id, label, color, marker, linestyle
    ('random', 'Random', '#257de0', 'o', '-'),
    ('magnitude', 'Magnitude', '#f47230', 's', '-'),
    ('wanda_matrix', 'Wanda (per matrix)', '#00b894', '^', '-'),
    ('wanda_output', 'Wanda (per output)', '#f2a600', 'v', '-'),
    ('channel_magnitude', 'Channel (magnitude)', '#ee7fac', 'D', '--'),
    ('channel_wanda', 'Channel (Wanda)', '#008a17', 'P', '--'),
]
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
COLLAPSE = 0.1  # valid traversals below this -> model can't navigate; its world-model scores are vacuous
COLLAPSE_NOTE = ('Hollow markers: collapsed models (valid traversals < 0.1). Their compression / '
                 'distinction-precision scores are vacuous; read them alongside distinction recall.')

plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.frameon': False,
})


def fnum(x):
  try:
    v = float(x)
    return None if math.isnan(v) else v
  except (TypeError, ValueError):
    return None


rows = list(csv.DictReader(open('results/summary.csv')))
dense = next((r for r in rows if r['run'] == 'dense'), None)
untrained = next((r for r in rows if r['run'] == 'untrained'), None)


def series(method, key, std_key):
  """[(x, mean, lo, hi, collapsed)] sorted by x; dense prepended at x=0. Random: mean over seeds,
  band = min..max. collapsed = mean valid-traversal rate < COLLAPSE (model can no longer navigate)."""
  by_s = defaultdict(list)
  for r in rows:
    if r['method'] == method and fnum(r.get(key)) is not None:
      by_s[float(r['nominal_sparsity'])].append(r)
  pts = []
  if dense and fnum(dense.get(key)) is not None:
    v, sd = fnum(dense[key]), fnum(dense.get(std_key)) or 0
    pts.append((0.0, v, v - sd, v + sd, False))
  for s in sorted(by_s):
    rs = by_s[s]
    x = sum(float(r['block_weights_removed']) for r in rs) / len(rs)
    vals = [fnum(r[key]) for r in rs]
    m = sum(vals) / len(vals)
    if len(rs) > 1:
      lo, hi = min(vals), max(vals)
    else:
      sd = fnum(rs[0].get(std_key)) or 0
      lo, hi = m - sd, m + sd
    trav = [fnum(r.get('valid_traversal')) for r in rs]
    collapsed = all(t is not None for t in trav) and sum(trav) / len(trav) < COLLAPSE
    pts.append((x, m, lo, hi, collapsed))
  return pts


def panel(ax, key, std_key, title):
  for mid, label, color, marker, ls in METHODS:
    pts = series(mid, key, std_key)
    if len(pts) < 2:
      continue
    xs, ms, lo, hi, col = zip(*pts)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
    ax.plot(xs, ms, color=color, ls=ls, lw=2, marker=marker, ms=5, label=label,
            markeredgecolor='white', markeredgewidth=0.8, zorder=3)
    cx = [x for x, c in zip(xs, col) if c]
    cy = [m for m, c in zip(ms, col) if c]
    ax.plot(cx, cy, ls='none', marker=marker, ms=6.5, markerfacecolor='white',
            markeredgecolor=color, markeredgewidth=1.6, zorder=4)
  if untrained and fnum(untrained.get(key)) is not None:
    u = fnum(untrained[key])
    ax.axhline(u, color=INK2, lw=1, ls=':')
    ax.text(0.01, u, 'untrained', color=INK2, fontsize=7, ha='left', va='bottom',
            transform=ax.get_yaxis_transform())
  ax.set_title(title, color=INK, fontsize=9.5, loc='left')
  ax.set_xlim(-0.02, 0.92)
  ax.set_ylim(-0.03, 1.05)


def finish(fig, axes, name, xlabel='Fraction of block weights removed', note=COLLAPSE_NOTE, order_labels=None):
  for ax in axes[-1] if hasattr(axes[0], '__len__') else axes:
    ax.set_xlabel(xlabel, color=INK2)
  flat = [a for row in axes for a in row] if hasattr(axes[0], '__len__') else list(axes)
  seen = {}
  for a in flat:
    for h, l in zip(*a.get_legend_handles_labels()):
      seen.setdefault(l, h)
  order = [l for l in (order_labels or [m[1] for m in METHODS]) if l in seen]
  handles, labels = [seen[l] for l in order], order
  fig.legend(handles, labels, loc='upper center', ncol=6, fontsize=8, bbox_to_anchor=(0.5, 1.0))
  fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 0.93))
  if note:
    fig.text(0.01, 0.005, note, color=INK2, fontsize=7.5, ha='left', va='bottom')
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=200, bbox_inches='tight')
  print('wrote', os.path.join(OUT, name + '.{png,pdf}'))


# Figure 1: predictive accuracy vs. world-model metrics
core = [('next_token', 'next_token_std', 'Next-token test (valid)'),
        ('valid_traversal', 'valid_traversal_std', 'Valid traversals'),
        ('compression_precision', 'compression_std', 'Compression precision'),
        ('distinction_precision', 'distinction_precision_std', 'Distinction precision'),
        ('distinction_recall', 'distinction_recall_std', 'Distinction recall')]
fig, axes = plt.subplots(1, 5, figsize=(15, 3.3), sharex=True)
for ax, (k, sk, t) in zip(axes, core):
  panel(ax, k, sk, t)
finish(fig, list(axes), 'core_metrics')

# Figure 2: detour robustness (rows = detour type, cols = detour probability)
probs = ['0.01', '0.1', '0.5', '0.75']
types = [('random_valid', 'Random detours'), ('least_likely', 'Adversarial detours')]
fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey=True)
for i, (t, tl) in enumerate(types):
  for j, p in enumerate(probs):
    panel(axes[i][j], f'detour_{t}_p{p}', f'detour_{t}_p{p}_std', f'{tl}, p = {p}')
finish(fig, [list(a) for a in axes], 'detours')

# Figure 3: one panel per method -- does next-token accuracy hide world-model damage?
METRICS = [  # key, std key, label, color, marker, linestyle
    ('next_token', 'next_token_std', 'Next-token test', '#257de0', 'o', '--'),
    ('valid_traversal', 'valid_traversal_std', 'Valid traversals', '#f47230', 's', '-'),
    ('compression_precision', 'compression_std', 'Compression precision', '#00b894', '^', '-'),
    ('distinction_precision', 'distinction_precision_std', 'Distinction precision', '#ee7fac', 'v', '-'),
    ('distinction_recall', 'distinction_recall_std', 'Distinction recall', '#6a4ce2', 'D', '-'),
]
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True)
for ax, (mid, mlabel, *_rest) in zip([a for row in axes for a in row], METHODS):
  for key, sk, label, color, marker, ls in METRICS:
    pts = series(mid, key, sk)
    xs, ms, lo, hi, col = zip(*pts)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
    ax.plot(xs, ms, color=color, ls=ls, lw=2, marker=marker, ms=5, label=label,
            markeredgecolor='white', markeredgewidth=0.8, zorder=3)
    ax.plot([x for x, c in zip(xs, col) if c], [m for m, c in zip(ms, col) if c], ls='none',
            marker=marker, ms=6.5, markerfacecolor='white', markeredgecolor=color,
            markeredgewidth=1.6, zorder=4)
  ax.set_title(mlabel, color=INK, fontsize=9.5, loc='left')
  ax.set_xlim(-0.02, 0.92)
  ax.set_ylim(-0.03, 1.05)
finish(fig, [list(a) for a in axes], 'by_method', order_labels=[m[2] for m in METRICS],
       note='x = 0 is the dense model. Random pruning: mean over 3 seeds, band = min-max across seeds. '
            + COLLAPSE_NOTE)
