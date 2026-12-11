"""Wide view of the reconstructed maps (Vafa et al. 2024 / mapping/make_maps.py "far" view: every
edge on Leaflet's grey background; real streets black, false streets lightsalmon -> firebrick as in
maps_zoom_wanda), with the area shown in maps_zoom_wanda outlined in blue.

  python scripts/plot_maps_far.py
Writes results/figures/maps_far_wanda.{png,pdf}.
"""
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

sns.set_theme(context='talk', style='white')
RUNS = [('dense', '0%'), ('wanda_s50', '50%'), ('wanda_s75', '75%'),
        ('wanda_s90', '90%')]
FAR_LAT, FAR_LON = (40.702, 40.800), (-74.022, -73.933)         # make_maps.py far view
ZOOM_LON, ZOOM_LAT = (-74.0115, -73.9895), (40.7115, 40.7225)   # as in plot_maps_zoom.py
ASPECT = 1 / np.cos(np.radians(40.75))
BG = '#dddddd'
NEW_CMAP = LinearSegmentedColormap.from_list('new', ['lightsalmon', 'firebrick'])  # as in plot_maps_zoom


def curve(lat1, lon1, lat2, lon2, direction, n=30):
  dlat = 0.002 if 'N' in direction else -0.002 if 'S' in direction else 0
  dlon = 0.002 if 'E' in direction else -0.002 if 'W' in direction else 0
  t = np.linspace(0, 1, n)
  lat = (1 - t) ** 2 * lat1 + 2 * (1 - t) * t * (lat1 + dlat) + t ** 2 * lat2
  lon = (1 - t) ** 2 * lon1 + 2 * (1 - t) * t * (lon1 + dlon) + t ** 2 * lon2
  return np.stack([lon, lat], 1)


fig, axes = plt.subplots(1, len(RUNS), figsize=(4.0 * len(RUNS), 6.4))
for ax, (name, label) in zip(axes, RUNS):
  with open(f'mapping/graphs/{name}_seq1000_deg4_dist0.5_randerr-1.pkl', 'rb') as f:
    G = pickle.load(f)
  ll = {n: G.nodes[n]['lat_long'] for n in G.nodes}
  true_segs, new_curves = [], []
  for u, v, d in G.edges(data=True):
    (la1, lo1), (la2, lo2) = ll[u], ll[v]
    if d['edge_type'] == 'true':
      true_segs.append([(lo1, la1), (lo2, la2)])
    elif d['edge_type'] == 'new':
      new_curves.append(curve(la1, lo1, la2, lo2, d['direction']))
  ax.set_facecolor(BG)
  ax.add_collection(LineCollection(true_segs, colors='black', linewidths=0.5, alpha=0.5))
  segs = [np.stack([c[:-1], c[1:]], 1) for c in new_curves]
  if segs:                                   # false streets: lightsalmon -> firebrick, as in the zoom view
    lc = LineCollection(np.concatenate(segs), cmap=NEW_CMAP, linewidths=0.5, alpha=0.6)
    lc.set_array(np.concatenate([np.linspace(0, 1, len(c) - 1) for c in new_curves]))
    ax.add_collection(lc)
  ax.add_patch(Rectangle((ZOOM_LON[0], ZOOM_LAT[0]), np.diff(ZOOM_LON)[0], np.diff(ZOOM_LAT)[0],
                         fill=False, ec='#257de0', lw=2.5, zorder=5))
  ax.set_xlim(*FAR_LON)
  ax.set_ylim(*FAR_LAT)
  ax.set_aspect(ASPECT)
  ax.set_xticks([])
  ax.set_yticks([])
  for sp in ax.spines.values():
    sp.set_visible(False)
  ax.set_title(label, fontweight='bold')
fig.tight_layout(w_pad=0.8)
for ext in ('png', 'pdf'):
  fig.savefig(f'results/figures/maps_far_wanda.{ext}', dpi=300, bbox_inches='tight')
print('wrote results/figures/maps_far_wanda.{png,pdf}')
