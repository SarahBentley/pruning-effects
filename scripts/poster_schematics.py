"""Explanatory poster graphics (seaborn "talk" style), written to results/figures/poster_*.{png,pdf}.

  poster_pruning_methods:  which weights each pruning method removes (50% sparsity on a toy matrix)
  poster_compression_distinction:  what the compression and distinction metrics test, on a street grid
  poster_motivation:  classic pruning curve (accuracy flat, then a cliff) + "?" for the representation
  poster_states:  compression and distinction as world states (no map)

  python scripts/poster_schematics.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import FancyArrowPatch

OUT = 'results/figures'
os.makedirs(OUT, exist_ok=True)
sns.set_theme(context='talk', style='white')
INK, INK2, PRUNED = '#1f1f1f', '#6b6b6b', '#ececec'
BLUE, ORANGE, AQUA, VIOLET = '#257de0', '#f47230', '#00b894', '#6a4ce2'
DARKRED = '#a3122a'


def save(fig, name):
  for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
  print('wrote', os.path.join(OUT, name + '.{png,pdf}'))


# ------------------------------------------------------------------------------------------------
# 1. Which weights each method removes. Rows = output neurons, columns = inputs. 50% sparsity.
# ------------------------------------------------------------------------------------------------
rng = np.random.default_rng(3)
n = 8
W = rng.normal(size=(n, n))
x_norm = np.array([0.3, 1.6, 0.5, 1.2, 0.4, 1.9, 0.7, 1.0])   # input activation sizes (Wanda)
s = 0.5


def lowest(scores, k):
  m = np.ones(scores.size, bool)
  m[np.argsort(scores, axis=None)[:k]] = False
  return m.reshape(scores.shape)


masks = {}
masks['Random'] = lowest(rng.random((n, n)), int(s * n * n))
masks['Magnitude'] = lowest(np.abs(W), int(s * n * n))
wanda = np.abs(W) * x_norm[None, :]
masks['Wanda'] = np.ones((n, n), bool)
for i in range(n):                                   # per output neuron: each row keeps half its inputs
  masks['Wanda'][i, np.argsort(wanda[i])[:int(s * n)]] = False
neuron_score = np.linalg.norm(W, axis=1)
masks['Channel'] = np.ones((n, n), bool)
masks['Channel'][np.argsort(neuron_score)[:int(s * n)], :] = False

subtitles = {'Random': 'random weights', 'Magnitude': 'smallest |W|',
             'Wanda': 'smallest |W| × activation', 'Channel': 'whole neurons'}
cmap = sns.light_palette(BLUE, as_cmap=True)
mag = np.abs(W) / np.abs(W).max()

fig, axes = plt.subplots(1, 4, figsize=(16, 5.2))
for ax, (name, mask) in zip(axes, masks.items()):
  img = np.where(mask, 0.25 + 0.75 * mag, np.nan)
  ax.imshow(np.full((n, n), 1.0), cmap=matplotlib.colors.ListedColormap([PRUNED]), vmin=0, vmax=1)
  ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
  ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
  ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
  ax.grid(which='minor', color='white', linewidth=2.5)
  ax.tick_params(which='both', length=0, labelbottom=False, labelleft=False)
  for sp in ax.spines.values():
    sp.set_visible(False)
  ax.set_title(name, fontweight='bold', pad=(34 if name == 'Wanda' else 12))
  ax.set_xlabel(subtitles[name], color=INK2)
  if name == 'Wanda':   # activation size per input, shown as bars above the grid
    for j, v in enumerate(x_norm):
      h = 0.55 * v / x_norm.max()
      ax.add_patch(matplotlib.patches.Rectangle((j - 0.35, -0.75 - h), 0.7, h, color=ORANGE,
                                                clip_on=False))
    ax.text(n - 0.4, -1.0, 'activation', color=ORANGE, fontsize=12, ha='left', va='center',
            clip_on=False)
fig.tight_layout(w_pad=2.5)
save(fig, 'poster_pruning_methods')


# ------------------------------------------------------------------------------------------------
# 2. Compression and distinction on a toy street grid
# ------------------------------------------------------------------------------------------------
G = 5   # 5x5 intersections


def street_grid(ax):
  for i in range(G):
    ax.plot([0, G - 1], [i, i], color='#d0d0d0', lw=6, solid_capstyle='round', zorder=1)
    ax.plot([i, i], [0, G - 1], color='#d0d0d0', lw=6, solid_capstyle='round', zorder=1)
  ax.set_xlim(-0.8, G - 0.2)
  ax.set_ylim(-0.8, G - 0.2)
  ax.set_aspect('equal')
  ax.axis('off')


def route(ax, pts, color, offset=(0, 0)):
  xs = [p[0] + offset[0] for p in pts]
  ys = [p[1] + offset[1] for p in pts]
  ax.plot(xs, ys, color=color, lw=4.5, alpha=0.45, solid_capstyle='round', zorder=3)
  ax.plot(xs[0], ys[0], 'o', color=color, ms=13, markeredgecolor='white', markeredgewidth=2, zorder=4)


def allowed_turns(ax, node, color):
  x, y = node
  for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
    if 0 <= x + dx < G and 0 <= y + dy < G:
      ax.add_patch(FancyArrowPatch((x, y), (x + 0.62 * dx, y + 0.62 * dy), arrowstyle='-|>',
                                   mutation_scale=22, lw=3.2, color=color, zorder=5))
  ax.plot(x, y, '*', color=INK, ms=24, markeredgecolor='white', markeredgewidth=1.5, zorder=6)


fig, axes = plt.subplots(1, 2, figsize=(13, 7.2))
# Compression: two different routes, same final intersection -> same allowed next turns
ax = axes[0]
street_grid(ax)
end = (2, 2)
route(ax, [(0, 4), (0, 2), (2, 2)], BLUE, offset=(-0.08, 0.08))
route(ax, [(4, 0), (4, 1), (2, 1), (2, 2)], ORANGE, offset=(0.08, -0.08))
allowed_turns(ax, end, AQUA)
ax.set_title('Compression', fontweight='bold')
ax.text((G - 1) / 2, -0.75, 'Same intersection →\nsame allowed next turns', ha='center',
        va='top', color=INK)

# Distinction: routes ending at different intersections -> different allowed next turns
ax = axes[1]
street_grid(ax)
route(ax, [(0, 4), (0, 2), (2, 2)], BLUE, offset=(-0.08, 0.08))
route(ax, [(4, 0), (4, 4)], ORANGE)
allowed_turns(ax, (2, 2), BLUE)
allowed_turns(ax, (4, 4), ORANGE)
ax.set_title('Distinction', fontweight='bold')
ax.text((G - 1) / 2, -0.75, 'Different intersections →\ndifferent allowed next turns',
        ha='center', va='top', color=INK)
fig.tight_layout(w_pad=3)
save(fig, 'poster_compression_distinction')


# ------------------------------------------------------------------------------------------------
# 3. Motivation: the classic one-shot pruning curve (accuracy flat, then a cliff; the shape reported
#    by e.g. Han et al. 2015, Blalock et al. 2020), plus the open question for the representation.
#    Conceptual -- not our data.
# ------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4.2))
x = np.linspace(0, 0.95, 300)


def cliff(x, x0, width=0.045, top=0.9, bottom=0.05):
  return bottom + (top - bottom) / (1 + np.exp((x - x0) / width))


ax.plot(x, cliff(x, 0.72), color=BLUE, lw=4.5)
ax.text(0.02, 0.94, 'Predictive accuracy', color=BLUE, fontweight='bold', ha='left', va='bottom')
for x0 in (0.38, 0.55, 0.72):     # possible fates of the representation: earlier, or same cliff?
  ax.plot(x, cliff(x, x0, top=0.78) - 0.0, color=DARKRED, lw=3.5, ls=(0, (4, 2.5)), alpha=0.55)
ax.text(0.02, 0.66, 'Representation\nquality', color=DARKRED, fontweight='bold', ha='left', va='top', zorder=5,
        bbox=dict(fc='white', ec='none', pad=1))
ax.text(0.55, 0.5, '?', color=DARKRED, fontsize=60, fontweight='bold', ha='center', va='center',
        bbox=dict(boxstyle='circle,pad=0.12', fc='white', ec='none'))
ax.set_xlim(0, 0.95)
ax.set_ylim(0, 1.05)
ax.set_xticks([0, 0.25, 0.5, 0.75])
ax.set_xticklabels(['0%', '25%', '50%', '75%'])
ax.set_yticks([])
ax.set_xlabel('Weights pruned')
sns.despine(ax=ax, left=False)
fig.tight_layout()
save(fig, 'poster_motivation')


# ------------------------------------------------------------------------------------------------
# 4. Compression and distinction for a generic world model (DFA): a token sequence puts the world
#    in a state, and the state decides which next tokens are valid.
# ------------------------------------------------------------------------------------------------
GREEN = '#008a17'
CW, CG = 0.42, 0.08             # chip width, gap


def chips(ax, tokens, x, y, fc, tc):
  for i, t in enumerate(tokens):
    ax.add_patch(matplotlib.patches.FancyBboxPatch(
        (x + i * (CW + CG), y - CW / 2), CW, CW, boxstyle='round,pad=0,rounding_size=0.07',
        fc=fc, ec='none', zorder=3))
    ax.text(x + i * (CW + CG) + CW / 2, y, t, ha='center', va='center', color=tc,
            fontweight='bold', zorder=4)
  return x + len(tokens) * (CW + CG) - CG


def state(ax, xy, label, color):
  ax.add_patch(matplotlib.patches.Circle(xy, 0.32, fc='white', ec=color, lw=3.5, zorder=3))
  ax.text(*xy, label, ha='center', va='center', color=color, fontweight='bold', zorder=4)


def arrow(ax, a, b, color=INK2):
  ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=18, lw=2.5, color=color,
                               shrinkA=2, shrinkB=2, zorder=2))


SX, NX = 2.25, 3.05             # state centre x, next-token chips x


def example(ax, seqs, states, nexts):
  """seqs: [(tokens, y, state_idx, color)], states: [((x, y), label, color)], nexts: per state."""
  for tokens, y, si, color in seqs:
    end = chips(ax, tokens, 0, y, color, 'white')
    sx, sy = states[si][0]
    arrow(ax, (end + 0.04, y), (sx - 0.36, sy + 0.5 * (y - sy)), color)
  for (xy, label, color), nxt in zip(states, nexts):
    state(ax, xy, label, color)
    arrow(ax, (xy[0] + 0.36, xy[1]), (NX - 0.06, xy[1]))
    chips(ax, nxt, NX, xy[1], CHIP_BG, INK)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
CHIP_BG = '#ececec'
for ax, title, caption in [(axes[0], 'Compression', 'same world model state ⇒ same valid next tokens'),
                           (axes[1], 'Distinction',
                            'different world model states ⇒ different valid next tokens')]:
  ax.text(0, 1.95, title, fontweight='bold', ha='left', va='bottom')
  ax.text(0, 1.8, caption, ha='left', va='top', color=INK, fontsize=13)
  ax.set_xlim(-0.05, 4.05)
  ax.set_ylim(-0.4, 2.35)
  ax.set_aspect('equal')
  ax.axis('off')
example(axes[0], [(['a', 'b', 'b'], 1.0, 0, BLUE), (['b', 'a', 'b'], 0.25, 0, DARKRED)],
        [((SX, 0.625), 'q', INK)], [['a', 'c']])
example(axes[1], [(['a', 'b', 'b'], 1.0, 0, BLUE), (['b', 'a', 'a'], 0.0, 1, DARKRED)],
        [((SX, 1.0), 'q₁', BLUE), ((SX, 0.0), 'q₂', DARKRED)], [['a', 'c'], ['b']])
fig.tight_layout(w_pad=0.5)
save(fig, 'poster_states')
