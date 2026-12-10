"""Small state-structure diagrams for the poster header question
"Do the model's predictions respect the state structure of the underlying world?"

Writes results/figures/state_icon_{A,B,C,D}.{png,pdf} and a comparison sheet state_icons_options.png.
  python scripts/poster_state_icons.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Ellipse

OUT = 'results/figures'
sns.set_theme(context='talk', style='white')
INK, INK2 = '#1f1f1f', '#8a8a8a'
BLUE, RED = '#257de0', '#a3122a'
R = 0.2   # state radius


def node(ax, xy, label='', color=INK, fill='white', lw=3, r=R, fs=15):
  ax.add_patch(Circle(xy, r, fc=fill, ec=color, lw=lw, zorder=3))
  if label:
    ax.text(*xy, label, ha='center', va='center', color=color, fontweight='bold', fontsize=fs,
            zorder=4)


def edge(ax, p, q, label='', color=INK2, rad=0.0, lw=2.4, fs=13, r=R):
  p, q = np.array(p, float), np.array(q, float)
  d = (q - p) / np.linalg.norm(q - p)
  a, b = p + d * r, q - d * r
  ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=15, lw=lw, color=color,
                               connectionstyle=f'arc3,rad={rad}', zorder=2))
  if label:
    m = (a + b) / 2
    n = np.array([d[1], -d[0]])                       # right-hand normal
    off = n * (rad * np.linalg.norm(b - a) / 2 + 0.12 * np.sign(rad or 1))
    ax.text(*(m + off), label, ha='center', va='center', color=color, fontsize=fs,
            fontweight='bold', zorder=4)


def loop(ax, xy, label='', color=INK2, up=True):
  x, y = xy
  s = 1 if up else -1
  ax.add_patch(FancyArrowPatch((x - 0.1, y + s * 0.17), (x + 0.1, y + s * 0.17), arrowstyle='-|>',
                               mutation_scale=13, lw=2.2, color=color,
                               connectionstyle=f'arc3,rad={-1.9 * s}', zorder=2))
  if label:
    ax.text(x, y + s * 0.5, label, ha='center', va='center', color=color, fontsize=13,
            fontweight='bold')


def finish(ax, xlim, ylim):
  ax.set_xlim(*xlim)
  ax.set_ylim(*ylim)
  ax.set_aspect('equal')
  ax.axis('off')


# A. A tiny world automaton: states + transitions.
def icon_A(ax):
  q0, q1, q2 = (0, 0), (1.1, 0.55), (1.1, -0.55)
  ax.add_patch(FancyArrowPatch((-0.55, 0), (-R, 0), arrowstyle='-|>', mutation_scale=15, lw=2.4,
                               color=INK))
  node(ax, q0, '', INK)
  node(ax, q1, '', BLUE)
  node(ax, q2, '', RED)
  edge(ax, q0, q1, 'a', rad=-0.15)
  edge(ax, q0, q2, 'b', rad=0.15)
  edge(ax, q1, q2, 'b', rad=-0.3)
  edge(ax, q2, q1, 'a', rad=-0.3)
  loop(ax, q1, 'a', up=True)
  loop(ax, q2, 'b', up=False)
  finish(ax, (-0.6, 1.5), (-1.1, 1.1))


# B. Different paths converge on one state, another path ends elsewhere.
def icon_B(ax):
  s, u, l, q, o = (0, 0), (0.85, 0.5), (0.85, -0.5), (1.7, 0), (1.7, -0.95)
  node(ax, s, '', INK)
  node(ax, u, '', INK2, lw=2)
  node(ax, l, '', INK2, lw=2)
  node(ax, q, '', BLUE, fill='#dbe9fa')
  node(ax, o, '', RED, fill='#f3d9dd')
  edge(ax, s, u, 'a', color=BLUE)
  edge(ax, u, q, 'b', color=BLUE)
  edge(ax, s, l, 'b', color=BLUE, rad=0)
  edge(ax, l, q, 'a', color=BLUE)
  edge(ax, l, o, 'b', color=RED)
  finish(ax, (-0.3, 2.0), (-1.25, 0.85))


# C. World states partition histories: sequences grouped by the state they reach.
def icon_C(ax):
  rng = np.random.default_rng(1)
  groups = [((0, 0.35), BLUE, '#e3eefb'), ((1.15, 0.35), RED, '#f6e2e5'), ((0.58, -0.6), INK, '#eeeeee')]
  for (cx, cy), col, fill in groups:
    ax.add_patch(Ellipse((cx, cy), 0.95, 0.72, fc=fill, ec=col, lw=2.5, zorder=1))
    pts = np.array([(-0.24, 0.1), (0, 0.16), (0.23, 0.06), (-0.12, -0.13), (0.13, -0.15)]) + [cx, cy]
    for x, y in pts:
      ax.add_patch(FancyBboxPatch((x - 0.06, y - 0.06), 0.12, 0.12,
                                  boxstyle='round,pad=0,rounding_size=0.03', fc=col, ec='none',
                                  zorder=3))
  finish(ax, (-0.55, 1.7), (-1.05, 0.8))


# D. World automaton vs model, with "same structure?" between them.
def icon_D(ax):
  r = 0.14
  q0, q1, q2 = (0, 0.36), (0, -0.36), (0.6, 0)
  node(ax, q0, '', BLUE, r=r)
  node(ax, q1, '', RED, r=r)
  node(ax, q2, '', INK, r=r)
  edge(ax, q0, q1, rad=-0.35, r=r)
  edge(ax, q1, q0, rad=-0.35, r=r)
  edge(ax, q0, q2, r=r)
  edge(ax, q2, q1, r=r)
  ax.text(0.3, -0.56, 'world', ha='center', va='top', color=INK2, fontsize=14)
  ax.text(1.02, 0.0, '≟', ha='center', va='center', color=INK, fontsize=30)
  layers = [3, 4, 3]                                  # model: tiny network
  xs = [1.4, 1.7, 2.0]
  pos = [[(x, (i - (n - 1) / 2) * 0.24) for i in range(n)] for x, n in zip(xs, layers)]
  for L in range(2):
    for a in pos[L]:
      for b in pos[L + 1]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color='#cfcfcf', lw=1.1, zorder=1)
  for layer in pos:
    for p in layer:
      ax.add_patch(Circle(p, 0.055, fc=INK, ec='none', zorder=2))
  ax.text(1.7, -0.56, 'model', ha='center', va='top', color=INK2, fontsize=14)
  finish(ax, (-0.2, 2.1), (-0.8, 0.52))


ICONS = {'A': (icon_A, (3.2, 3.0)), 'B': (icon_B, (3.2, 2.9)), 'C': (icon_C, (3.2, 2.6)),
         'D': (icon_D, (3.0, 1.9))}
for key, (fn, size) in ICONS.items():
  fig, ax = plt.subplots(figsize=size)
  fn(ax)
  fig.tight_layout(pad=0.1)
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, f'state_icon_{key}.{ext}'), dpi=300, bbox_inches='tight')
  plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(17, 3.6), gridspec_kw={'width_ratios': [1, 1, 1, 1.35]})
names = {'A': 'A: world automaton', 'B': 'B: paths converge', 'C': 'C: states group histories',
         'D': 'D: world vs. model'}
for ax, (key, (fn, _)) in zip(axes, ICONS.items()):
  fn(ax)
  ax.set_title(names[key], fontsize=15, color=INK2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'state_icons_options.png'), dpi=200, bbox_inches='tight')
print('wrote', OUT + '/state_icon_{A,B,C,D}.{png,pdf}, state_icons_options.png')
