"""Reconstructed Manhattan maps in the style of Vafa et al. (2024), Fig. 3 (mapping/make_maps.py):
a far view where every edge is drawn in faint black, and a zoomed view where real streets are black
and false streets added by the reconstruction are curved red edges (lightsalmon -> firebrick, light end
at the source). Edges leave a node in their stated direction (quadratic Bezier, as in make_maps.py).

  python scripts/plot_maps_paper.py dense wanda_output_s50 random_s50
Writes results/figures/maps_paper_<names>.{png,pdf}.
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

sns.set_theme(context='talk', style='white')
TITLES = {'dense': 'No pruning', 'wanda_output_s50': 'Wanda, 50%', 'wanda_output_s75': 'Wanda, 75%',
          'random_s50': 'Random, 50%', 'channel_magnitude_s50': 'Channel, 50%'}
names = sys.argv[1:] or ['dense', 'wanda_output_s50', 'random_s50']
ASPECT = 1 / np.cos(np.radians(40.75))                     # lon/lat scale in Manhattan
FAR = dict(lat=(40.702, 40.800), lon=(-74.022, -73.933))   # make_maps.py "far" view
CLOSE = dict(lat=(40.7095, 40.7245), lon=(-74.016, -73.984))   # around make_maps.py "close" view
NEW_CMAP = LinearSegmentedColormap.from_list('new', ['lightsalmon', 'firebrick'])


def curve(lat1, lon1, lat2, lon2, direction, n=30):
  dlat = 0.002 if 'N' in direction else -0.002 if 'S' in direction else 0
  dlon = 0.002 if 'E' in direction else -0.002 if 'W' in direction else 0
  t = np.linspace(0, 1, n)
  lat = (1 - t) ** 2 * lat1 + 2 * (1 - t) * t * (lat1 + dlat) + t ** 2 * lat2
  lon = (1 - t) ** 2 * lon1 + 2 * (1 - t) * t * (lon1 + dlon) + t ** 2 * lon2
  return np.stack([lon, lat], 1)


def draw(ax, G, view, far):
  ll = {n: G.nodes[n]['lat_long'] for n in G.nodes}
  true_segs, new_segs, new_t = [], [], []
  for u, v, d in G.edges(data=True):
    (la1, lo1), (la2, lo2) = ll[u], ll[v]
    if d['edge_type'] == 'true':
      true_segs.append([(lo1, la1), (lo2, la2)])
    elif d['edge_type'] == 'new':
      c = curve(la1, lo1, la2, lo2, d['direction'])
      new_segs.extend(np.stack([c[:-1], c[1:]], 1))
      new_t.extend(np.linspace(0, 1, len(c) - 1))
  ax.add_collection(LineCollection(true_segs, colors='black', linewidths=0.5 if far else 1.0,
                                   alpha=0.3))
  if far:
    ax.add_collection(LineCollection(new_segs, colors='black', linewidths=0.4, alpha=0.3))
  else:
    lc = LineCollection(new_segs, cmap=NEW_CMAP, linewidths=1.5, alpha=0.7)
    lc.set_array(np.array(new_t))
    ax.add_collection(lc)
  ax.set_xlim(*view['lon'])
  ax.set_ylim(*view['lat'])
  ax.set_aspect(ASPECT)
  ax.set_xticks([])
  ax.set_yticks([])


fig, axes = plt.subplots(2, len(names), figsize=(5.2 * len(names), 11.5),
                         gridspec_kw={'height_ratios': [1.55, 1]})
for j, name in enumerate(names):
  with open(f'mapping/graphs/{name}_seq1000_deg4_dist0.5_randerr-1.pkl', 'rb') as f:
    G = pickle.load(f)
  draw(axes[0, j], G, FAR, far=True)
  axes[0, j].add_patch(Rectangle((CLOSE['lon'][0], CLOSE['lat'][0]), np.diff(CLOSE['lon'])[0],
                                 np.diff(CLOSE['lat'])[0], fill=False, ec='firebrick', lw=2.5))
  axes[0, j].set_title(TITLES.get(name, name), fontweight='bold')
  draw(axes[1, j], G, CLOSE, far=False)
  for sp in axes[1, j].spines.values():
    sp.set_edgecolor('firebrick')
    sp.set_linewidth(2.5)
  for sp in axes[0, j].spines.values():
    sp.set_visible(False)
fig.tight_layout(h_pad=1.0, w_pad=1.5)
out = 'results/figures/maps_paper_' + '_'.join(names)
for ext in ('png', 'pdf'):
  fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight')
print('wrote', out + '.{png,pdf}')
