"""Each metric vs. sparsity (fraction of transformer-block weights removed), one line per pruning
method. Shared style: scripts/figstyle.py. Bands: +/-1 SE; random pruning: min-max over 3 seeds.

Reads results/summary.csv (from scripts/aggregate.py), writes results/figures/
  core_metrics  all metrics, all methods
  detours       detour robustness, all methods
  by_method     one panel per method, all metrics
  python scripts/plot_results.py
"""
import csv
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import METHODS, METRIC_STYLE, line, plt, save, style_sparsity_axes  # noqa: E402

LW, MS = 2.6, 8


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


def series(method, key, std_key):
  """(xs, means, lo, hi); unpruned model at x=0. Several seeds: mean, band = min..max."""
  by_s = defaultdict(list)
  for r in rows:
    if r['method'] == method and fnum(r.get(key)) is not None:
      by_s[float(r['nominal_sparsity'])].append(r)
  v, sd = fnum(dense[key]), fnum(dense.get(std_key)) or 0
  pts = [(0.0, v, v - sd, v + sd)]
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
    pts.append((x, m, lo, hi))
  return list(zip(*pts))


def method_panel(ax, key, std_key, title, xlabel=True):
  for mid, label, color, marker, ls in METHODS:
    xs, ms, lo, hi = series(mid, key, std_key)
    line(ax, xs, ms, color, marker, ls, label, lw=LW, ms=MS, band=(lo, hi))
  ax.set_title(title, fontweight='bold')
  style_sparsity_axes(ax, xlabel)


def legend_in(ax, handles, labels):
  ax.axis('off')
  ax.legend(handles, labels, loc='center', handlelength=2.6, borderaxespad=0)


# ---------- all metrics, all methods ----------
keys = ['next_token', 'valid_traversal', 'compression_precision', 'distinction_precision',
        'distinction_recall']
fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
for i, (ax, k) in enumerate(zip(axes.flat, keys)):
  method_panel(ax, k, STD[k], METRIC_STYLE[k][0], xlabel=i >= 2)
legend_in(axes.flat[-1], *axes.flat[0].get_legend_handles_labels())
fig.tight_layout(h_pad=1.8, w_pad=1.5)
save(fig, 'core_metrics')

# ---------- detour robustness ----------
probs = ['0.01', '0.1', '0.5', '0.75']
types = [('random_valid', 'Random Detours'), ('least_likely', 'Adversarial Detours')]
fig, axes = plt.subplots(2, 4, figsize=(22, 10.5), sharey=True)
for i, (t, tl) in enumerate(types):
  for j, p in enumerate(probs):
    method_panel(axes[i][j], f'detour_{t}_p{p}', f'detour_{t}_p{p}_std', f'{tl}, p = {p}', xlabel=i == 1)
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(h_pad=1.8)
save(fig, 'detours')

# ---------- one panel per method, all metrics ----------
fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), sharey=True)
for i, (ax, (mid, mlabel, *_)) in enumerate(zip(axes.flat, METHODS)):
  for k in keys:
    label, color, marker, ls = METRIC_STYLE[k]
    xs, ms, lo, hi = series(mid, k, STD[k])
    line(ax, xs, ms, color, marker, ls, label, lw=LW, ms=MS, band=(lo, hi))
  ax.set_title(mlabel, fontweight='bold')
  style_sparsity_axes(ax, xlabel=i >= 3)
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(h_pad=1.8)
save(fig, 'by_method')
