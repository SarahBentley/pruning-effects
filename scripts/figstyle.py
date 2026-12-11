"""Shared figure style for all result plots: seaborn "talk", whitegrid, the poster palette.

  from figstyle import plt, METHODS, METRIC_STYLE, LW, MS, save, style_sparsity_axes
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

OUT = 'results/figures'
os.makedirs(OUT, exist_ok=True)
sns.set_theme(context='talk', style='whitegrid')
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
LW, MS = 3.2, 10
UNPRUNED = '#555555'

# Pruning methods: id, label, color, marker, linestyle (structured = dashed)
METHODS = [
    ('random', 'Random', '#257de0', 'o', '-'),
    ('magnitude', 'Magnitude', '#f47230', 's', '-'),
    ('wanda', 'Wanda', '#f2a600', 'v', '-'),
    ('ch-random', 'Channel (Random)', '#00b894', '^', '--'),
    ('ch-magnitude', 'Channel (Magnitude)', '#ee7fac', 'D', '--'),
    ('ch-wanda', 'Channel (Wanda)', '#008a17', 'P', '--'),
]
METHOD_STYLE = {m[0]: m[1:] for m in METHODS}

# Metrics: key -> label, color, marker, linestyle (prediction = dashed)
METRIC_STYLE = {
    'next_token': ('Next-Token Accuracy', '#257de0', 'o', '--'),
    'valid_traversal': ('Valid Traversals', '#00b894', '^', '-'),
    'compression_precision': ('Compression Precision', '#f47230', 's', '-'),
    'distinction_precision': ('Distinction Precision', '#d49a00', 'D', '-'),
    'distinction_recall': ('Distinction Recall', '#ee7fac', 'v', '-'),
}


def line(ax, xs, ys, color, marker, ls, label=None, lw=LW, ms=MS, band=None, zorder=3):
  if band is not None:
    ax.fill_between(xs, band[0], band[1], color=color, alpha=0.18, linewidth=0)
  ax.plot(xs, ys, color=color, ls=ls, lw=lw, marker=marker, ms=ms, label=label,
          markeredgecolor='white', markeredgewidth=1.2, zorder=zorder)


def style_sparsity_axes(ax, xlabel=True):
  ax.set_xlim(-0.02, 0.93)
  ax.set_ylim(-0.03, 1.05)
  ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9])
  if xlabel:
    ax.set_xlabel('Sparsity')


def save(fig, name):
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
  print('wrote', os.path.join(OUT, name + '.{png,pdf}'))
