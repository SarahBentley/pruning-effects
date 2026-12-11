"""World-model metrics before and after retraining with the pruning mask fixed.

Five models: dense (control), wanda and ch-magnitude at 75% and 90%. x = routes of retraining
(0 = one-shot, 0.5M, 1M). Sources:
  * one-shot: results/summary.csv
  * 0.5M / 1M: results/retrain/<run>/at{500k,1000k}/*.json
  * valid sampled routes after 1M: results/targeted/step0_illegal_moves.json (computed after training)
Writes results/figures/retraining.{png,pdf}.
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
# one-shot run, retrain run, step0 key (old names), label, color, marker, linestyle
MODELS = [
    ('dense', 'dense' + TAIL, 'dense' + TAIL, 'Unpruned', UNPRUNED, 'o', '-'),
    ('wanda_s75_seed0', 'wanda_s75_seed0' + TAIL, 'wanda_output_s75_seed0' + TAIL, 'Wanda 75%', METHOD_STYLE['wanda'][1], 'o', '-'),
    ('ch-magnitude_s75_seed0', 'ch-magnitude_s75_seed0' + TAIL, 'channel_magnitude_s75_seed0' + TAIL,
     'Channel (Magnitude) 75%', METHOD_STYLE['ch-magnitude'][1], 'o', '-'),
    ('wanda_s90_seed0', 'wanda_s90_seed0' + TAIL, 'wanda_output_s90_seed0' + TAIL, 'Wanda 90%', METHOD_STYLE['wanda'][1], 's', '--'),
    ('ch-magnitude_s90_seed0', 'ch-magnitude_s90_seed0' + TAIL, 'channel_magnitude_s90_seed0' + TAIL,
     'Channel (Magnitude) 90%', METHOD_STYLE['ch-magnitude'][1], 's', '--'),
]
summary = {r['run']: r for r in csv.DictReader(open('results/summary.csv'))}
step0 = json.load(open('results/targeted/step0_illegal_moves.json'))


def rj(run, at, name):
  p = f'results/retrain/{run}/{at}/{name}.json'
  return json.load(open(p)) if os.path.exists(p) else None


def num(x):
  try:
    return float(x)
  except (TypeError, ValueError):
    return None


def points(model, metric):
  """[(x, value, se, None)] for x in 0 (one-shot), 0.5, 1 (M routes)."""
  one, ret, s0 = model[:3]
  r = summary[one]
  pts = []
  if metric == 'compression':
    pts.append((0, num(r['compression_precision']), num(r['compression_std']), None))
    for x, at in ((0.5, 'at500k'), (1.0, 'at1000k')):
      d = rj(ret, at, 'compression')
      pts.append((x, d['compression_precision'], d['std'], None))
  elif metric == 'next_token':
    pts.append((0, num(r['next_token']), num(r['next_token_std']), None))
    for x, at in ((0.5, 'at500k'), (1.0, 'at1000k')):
      d = rj(ret, at, 'next_token')
      pts.append((x, d['next_token_valid'], d['std'], None))
  elif metric == 'precision':
    pts.append((0, num(r['distinction_precision']), num(r['distinction_precision_std']), None))
    for x, at in ((0.5, 'at500k'), (1.0, 'at1000k')):
      d = rj(ret, at, 'distinction')
      pts.append((x, d['distinction_precision'], d['precision_std'], None))
  elif metric == 'recall':
    pts.append((0, num(r['distinction_recall']), num(r['distinction_recall_std']), None))
    for x, at in ((0.5, 'at500k'), (1.0, 'at1000k')):
      d = rj(ret, at, 'distinction')
      pts.append((x, d['distinction_recall'], d['recall_std'], None))
  elif metric == 'sampled':
    pts.append((0, num(r['sampled_valid']), None, None))
    pts.append((1.0, step0[s0]['sampled']['frac_valid'], None, None))
  elif metric == 'detour':
    pts.append((0, num(r['detour_least_likely_p0.75']), num(r['detour_least_likely_p0.75_std']), None))
    d = rj(ret, 'at1000k', 'detour_least_likely_p0.75')
    pts.append((1.0, d['valid_traversal'], d['std'], None))
  return pts


PANELS = [('next_token', 'Next-Token Accuracy'), ('compression', 'Compression Precision'),
          ('precision', 'Distinction Precision'), ('recall', 'Distinction Recall'),
          ('sampled', 'Valid Sampled Routes'), ('detour', 'Adversarial Detours')]
LW, MS = 2.6, 9
fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
for i, (ax, (metric, title)) in enumerate(zip(axes.flat, PANELS)):
  for k, m in enumerate(MODELS):
    label, color, marker, ls = m[3:]
    dx = (k - 2) * 0.02                         # small dodge so coinciding points stay visible
    pts = [(x + dx, v, se) for x, v, se, _ in points(m, metric)]
    xs, vs, ses = zip(*pts)
    z = 2 if m[0] == 'dense' else 3
    ax.errorbar(xs, vs, yerr=[s or 0 for s in ses], color=color, ls=ls, lw=LW, marker=marker, ms=MS,
                markeredgecolor='white', markeredgewidth=1.2, elinewidth=1.5, capsize=0, zorder=z)
  ax.set_title(title, fontweight='bold')
  ax.set_xticks([0, 0.5, 1.0], ['0', '0.5M', '1M'])
  ax.set_xlim(-0.08, 1.08)
  ax.set_ylim(-0.03, 1.05)
  if i >= 3:
    ax.set_xlabel('Retraining Routes')
handles = [Line2D([], [], color=m[4], ls=m[6], lw=LW, marker=m[5], ms=MS, markeredgecolor='white',
                  markeredgewidth=1.2, label=m[3]) for m in MODELS]
fig.legend(handles=handles, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.05), handlelength=2.4)
fig.tight_layout(h_pad=1.8, w_pad=1.5)
save(fig, 'retraining')
