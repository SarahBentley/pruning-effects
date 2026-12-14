"""Metrics before and after retraining with the pruning mask fixed.

Five models: the unpruned control, Wanda and channel magnitude at 75% and 90% sparsity.
x = routes of retraining (0 = right after one-shot pruning, 0.5M, 1M). Detours were only measured at
0 and 1M. Error bars: +/-1 standard error.

Reads results/summary.csv (x = 0) and results/retrain/<run>/at{500k,1000k}/*.json,
writes results/figures/retraining.{png,pdf}.
  python scripts/plot_retrain.py
"""
import csv
import json
import os
import sys

from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import METHOD_STYLE, UNPRUNED, plt, save  # noqa: E402

TAIL = '__ft1000k_lr0.0001_rs0'
# one-shot run, label, color, marker, linestyle
MODELS = [
    ('dense', 'Unpruned', UNPRUNED, 'o', '-'),
    ('wanda_s75_seed0', 'Wanda 75%', METHOD_STYLE['wanda'][1], 'o', '-'),
    ('ch-magnitude_s75_seed0', 'Channel (Magnitude) 75%', METHOD_STYLE['ch-magnitude'][1], 'o', '-'),
    ('wanda_s90_seed0', 'Wanda 90%', METHOD_STYLE['wanda'][1], 's', '--'),
    ('ch-magnitude_s90_seed0', 'Channel (Magnitude) 90%', METHOD_STYLE['ch-magnitude'][1], 's', '--'),
]
# panel key: (title, metric file, value key, std key, summary.csv value column, summary.csv std column)
PANELS = {
    'next_token': ('Next-Token Accuracy', 'next_token', 'next_token_valid', 'std', 'next_token', 'next_token_std'),
    'traversal': ('Valid Traversal Rate', 'traversal', 'valid_traversal', 'std', 'valid_traversal', 'valid_traversal_std'),
    'compression': ('Compression Precision', 'compression', 'compression_precision', 'std',
                    'compression_precision', 'compression_std'),
    'precision': ('Distinction Precision', 'distinction', 'distinction_precision', 'precision_std',
                  'distinction_precision', 'distinction_precision_std'),
    'recall': ('Distinction Recall', 'distinction', 'distinction_recall', 'recall_std',
               'distinction_recall', 'distinction_recall_std'),
    'detour': ('Adversarial Detours (p = 0.75)', 'detour_least_likely_p0.75', 'valid_traversal', 'std',
               'detour_least_likely_p0.75', 'detour_least_likely_p0.75_std'),
}
summary = {r['run']: r for r in csv.DictReader(open('results/summary.csv'))}


def points(run, panel):
  """[(x, value, se)] for x = 0 (one-shot), 0.5 and 1 (M routes), where measured."""
  _, fname, key, std_key, col, std_col = PANELS[panel]
  r = summary[run]
  pts = [(0.0, float(r[col]), float(r[std_col]))]
  for x, at in ((0.5, 'at500k'), (1.0, 'at1000k')):
    p = f'results/retrain/{run}{TAIL}/{at}/{fname}.json'
    if os.path.exists(p):
      d = json.load(open(p))
      pts.append((x, d[key], d[std_key]))
  return pts


LW, MS = 2.6, 9
fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
for i, (ax, panel) in enumerate(zip(axes.flat, PANELS)):
  for k, (run, label, color, marker, ls) in enumerate(MODELS):
    dx = (k - 2) * 0.02                         # small dodge so coinciding points stay visible
    xs, vs, ses = zip(*[(x + dx, v, se) for x, v, se in points(run, panel)])
    ax.errorbar(xs, vs, yerr=ses, color=color, ls=ls, lw=LW, marker=marker, ms=MS,
                markeredgecolor='white', markeredgewidth=1.2, elinewidth=1.5, capsize=0,
                zorder=2 if run == 'dense' else 3)
  ax.set_title(PANELS[panel][0], fontweight='bold')
  ax.set_xticks([0, 0.5, 1.0], ['0', '0.5M', '1M'])
  ax.set_xlim(-0.08, 1.08)
  ax.set_ylim(-0.03, 1.05)
  if i >= 3:
    ax.set_xlabel('Retraining Routes')
handles = [Line2D([], [], color=c, ls=ls, lw=LW, marker=mk, ms=MS, markeredgecolor='white',
                  markeredgewidth=1.2, label=label) for _, label, c, mk, ls in MODELS]
fig.legend(handles=handles, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.05), handlelength=2.4)
fig.tight_layout(h_pad=1.8, w_pad=1.5)
save(fig, 'retraining')
