"""Zoomed reconstructed maps of lower Manhattan, one per Wanda sparsity level (matching story_metrics),
in the style of Vafa et al. (2024) / mapping/make_maps.py "close" view: grey background (folium
without tiles), real streets in faint black, false streets added by the reconstruction as curved
edges shaded lightsalmon -> firebrick (light at the source end), leaving the node in their stated
direction. As in the paper, every edge is drawn and clipped to the view.

  python scripts/plot_maps_zoom.py
Writes results/figures/maps_zoom_wanda.{png,pdf}.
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

sns.set_theme(context='talk', style='white')
RUNS = [('dense', '0%'), ('wanda_output_s25', '25%'), ('wanda_output_s50', '50%'),
        ('wanda_output_s75', '75%'), ('wanda_output_s90', '90%')]
RUNS = [r for r in RUNS if os.path.exists(f'mapping/graphs/{r[0]}_seq1000_deg4_dist0.5_randerr-1.pkl')]
LON, LAT = (-74.0115, -73.9895), (40.7115, 40.7225)        # lower Manhattan, ~make_maps.py close view
ASPECT = 1 / np.cos(np.radians(40.717))
BG = '#dddddd'                                            # Leaflet's background without tiles
NEW_CMAP = LinearSegmentedColormap.from_list('new', ['lightsalmon', 'firebrick'])


def inside(lat, lon):
  return LAT[0] <= lat <= LAT[1] and LON[0] <= lon <= LON[1]


def curve(lat1, lon1, lat2, lon2, direction, n=40):
  dlat = 0.002 if 'N' in direction else -0.002 if 'S' in direction else 0
  dlon = 0.002 if 'E' in direction else -0.002 if 'W' in direction else 0
  t = np.linspace(0, 1, n)
  lat = (1 - t) ** 2 * lat1 + 2 * (1 - t) * t * (lat1 + dlat) + t ** 2 * lat2
  lon = (1 - t) ** 2 * lon1 + 2 * (1 - t) * t * (lon1 + dlon) + t ** 2 * lon2
  return np.stack([lon, lat], 1)


def render(ax, name):
  with open(f'mapping/graphs/{name}_seq1000_deg4_dist0.5_randerr-1.pkl', 'rb') as f:
    G = pickle.load(f)
  ll = {n: G.nodes[n]['lat_long'] for n in G.nodes}
  true_segs, new_segs, new_t, n_new = [], [], [], 0
  for u, v, d in G.edges(data=True):
    (la1, lo1), (la2, lo2) = ll[u], ll[v]
    if d['edge_type'] == 'true':
      true_segs.append([(lo1, la1), (lo2, la2)])
    elif d['edge_type'] == 'new':
      c = curve(la1, lo1, la2, lo2, d['direction'])
      n_new += any(inside(la, lo) for lo, la in c)
      new_segs.extend(np.stack([c[:-1], c[1:]], 1))
      new_t.extend(np.linspace(0, 1, len(c) - 1))
  ax.set_facecolor(BG)
  ax.add_collection(LineCollection(true_segs, colors='black', linewidths=1.2, alpha=0.5))
  lc = LineCollection(new_segs, cmap=NEW_CMAP, linewidths=1.3, alpha=0.7)
  lc.set_array(np.array(new_t))
  ax.add_collection(lc)
  ax.set_xlim(*LON)
  ax.set_ylim(*LAT)
  ax.set_aspect(ASPECT)
  ax.set_xticks([])
  ax.set_yticks([])
  for sp in ax.spines.values():
    sp.set_edgecolor('firebrick')                       # matches the box on map_dense_full
    sp.set_linewidth(3)
  return n_new


def single(name):
  """Draw one run on a fresh untitled figure; saved as results/figures/maps_zoom/<name>.jpg."""
  f1, a1 = plt.subplots(figsize=(4.2, 3.0))
  return f1, a1


fig, axes = plt.subplots(1, len(RUNS), figsize=(4.2 * len(RUNS), 3.6))
for ax, (name, label) in zip(np.atleast_1d(axes), RUNS):
  n_new = render(ax, name)
  ax.set_title(label, fontweight='bold')
  print(f'{name}: {n_new} false streets visible in view')
fig.tight_layout(w_pad=0.8)
for ext in ('png', 'pdf'):
  fig.savefig(f'results/figures/maps_zoom_wanda.{ext}', dpi=300, bbox_inches='tight')
print('wrote results/figures/maps_zoom_wanda.{png,pdf}')

os.makedirs('results/figures/maps_zoom', exist_ok=True)
for name, label in RUNS:                    # one untitled JPEG per sparsity level
  f1, a1 = single(name)
  n = render(a1, name)
  out = f'results/figures/maps_zoom/wanda_{label.rstrip("%")}.jpg'
  f1.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.02, pil_kwargs={'quality': 95})
  plt.close(f1)
  print(f'wrote {out} ({n} false streets in view)')
