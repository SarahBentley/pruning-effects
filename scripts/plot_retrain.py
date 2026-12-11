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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = 'results/figures'
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
COLLAPSE = 0.1
TAIL = '__ft1000k_lr0.0001_rs0'
# one-shot run, retrain run, step0 key (old names), label, color, marker, linestyle
MODELS = [
    ('dense', 'dense' + TAIL, 'dense' + TAIL, 'Dense (control)', INK2, 'o', '-'),
    ('wanda_s75_seed0', 'wanda_s75_seed0' + TAIL, 'wanda_output_s75_seed0' + TAIL, 'Wanda 75%', '#f2a600', 'o', '-'),
    ('ch-magnitude_s75_seed0', 'ch-magnitude_s75_seed0' + TAIL, 'channel_magnitude_s75_seed0' + TAIL,
     'Channel (magnitude) 75%', '#ee7fac', 'o', '-'),
    ('wanda_s90_seed0', 'wanda_s90_seed0' + TAIL, 'wanda_output_s90_seed0' + TAIL, 'Wanda 90%', '#f2a600', 's', '--'),
    ('ch-magnitude_s90_seed0', 'ch-magnitude_s90_seed0' + TAIL, 'channel_magnitude_s90_seed0' + TAIL,
     'Channel (magnitude) 90%', '#ee7fac', 's', '--'),
]
plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.frameon': False,
})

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
  """[(x, value, se, collapsed)] for x in 0 (one-shot), 0.5, 1 (M routes)."""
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
  # collapsed = valid traversals < 0.1 at that point
  trav = {0: num(r['valid_traversal'])}
  for x, at in ((0.5, 'at500k'), (1.0, 'at1000k')):
    d = rj(ret, at, 'traversal')
    trav[x] = d['valid_traversal'] if d else None
  return [(x, v, se, (trav.get(x) is not None and trav[x] < COLLAPSE)) for x, v, se, _ in pts]


PANELS = [('next_token', 'Next-token test (valid)'), ('compression', 'Compression precision'),
          ('precision', 'Distinction precision'), ('recall', 'Distinction recall'),
          ('sampled', 'Valid sampled routes'), ('detour', 'Adversarial detours, p = 0.75')]
fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
for i, (ax, (metric, title)) in enumerate(zip(axes.flat, PANELS)):
  for k, m in enumerate(MODELS):
    label, color, marker, ls = m[3:]
    dx = (k - 2) * 0.025                        # dodge so coinciding points stay visible
    pts = [(x + dx, v, se, c) for x, v, se, c in points(m, metric)]
    xs, vs, ses, col = zip(*pts)
    z = 2 if m[0] == 'dense' else 3
    for (x0, v0, *_), (x1, v1, *_) in zip(pts, pts[1:]):
      gap = x1 - x0 > 0.75                      # no 0.5M measurement: dotted connector
      ax.plot([x0, x1], [v0, v1], color=color, ls=':' if gap else ls, lw=1.3 if gap else 2, zorder=z)
    for x, v, se, c in pts:
      if se:
        ax.errorbar(x, v, yerr=se, color=color, lw=1, capsize=0, zorder=z)
      ax.plot(x, v, ls='none', marker=marker, ms=6.5 if c else 5.5, zorder=z + 1,
              markerfacecolor='white' if c else color, markeredgecolor=color if c else 'white',
              markeredgewidth=1.6 if c else 0.8)
  ax.set_title(title, color=INK, fontsize=9.5, loc='left')
  ax.set_xticks([0, 0.5, 1.0], ['0\n(one-shot)', '0.5M', '1M'])
  ax.set_xlim(-0.08, 1.08)
  ax.set_ylim(-0.03, 1.05)
  if i >= 3:
    ax.set_xlabel('Routes of retraining', color=INK2)

handles = [Line2D([], [], color=m[4], ls=m[6], lw=2, marker=m[5], ms=5.5, markeredgecolor='white',
                  markeredgewidth=0.8, label=m[3]) for m in MODELS]
fig.legend(handles=handles, loc='upper center', ncol=5, fontsize=7.5, handlelength=2.2, columnspacing=1.2, bbox_to_anchor=(0.5, 0.965))
fig.suptitle('World-model metrics before and after retraining with the pruning mask fixed',
             x=0.01, y=1.01, ha='left', fontsize=10.5, color=INK)
fig.tight_layout(rect=(0, 0.05, 1, 0.9), h_pad=1.5)
fig.subplots_adjust(top=0.87)
fig.text(0.01, 0.005,
         'All five models end at the same validation loss (0.420-0.421). Hollow markers: collapsed models '
         '(valid traversals < 0.1),\nwhose world-model scores are vacuous. One retraining seed per model; bars = ±1 SE. '
         'Sampled routes and detours were measured one-shot and after 1M routes\nonly; dotted lines skip the unmeasured 0.5M point. '
         'Compression and distinction at 0.5M use 300 trials (1000 otherwise).\n'
         'Points are offset slightly left/right so models with equal values stay visible.',
         color=INK2, fontsize=7.5, ha='left', va='bottom')
for ext in ('png', 'pdf'):
  fig.savefig(os.path.join(OUT, f'retraining.{ext}'), dpi=200, bbox_inches='tight')
print('wrote', os.path.join(OUT, 'retraining.{png,pdf}'))
