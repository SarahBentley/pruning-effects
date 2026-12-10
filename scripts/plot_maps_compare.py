"""Side-by-side full reconstructed maps (unpruned vs. pruned), each with its zoomed view overlaid as
an inset in the empty area to the right of the island. Same style as plot_map_dense_full.py.

  python scripts/plot_maps_compare.py [run_a run_b]     (default: dense wanda_output_s90)
Writes results/figures/maps_compare_<a>_<b>.{png,pdf}.
"""
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import ConnectionPatch, Rectangle

sns.set_theme(context='talk', style='white')
RUNS = sys.argv[1:3] if len(sys.argv) > 2 else ['dense', 'wanda_output_s90']
TITLES = {'dense': 'Unpruned', 'wanda_output_s25': 'Wanda, 25%', 'wanda_output_s50': 'Wanda, 50%',
          'wanda_output_s75': 'Wanda, 75%', 'wanda_output_s90': 'Wanda, 90%'}
FAR_LAT, FAR_LON = (40.702, 40.800), (-74.022, -73.933)         # make_maps.py far view
ZOOM_LON, ZOOM_LAT = (-74.0115, -73.9895), (40.7115, 40.7225)   # as in plot_maps_zoom.py
BG, FRAME = '#dddddd', 'firebrick'
NEW_CMAP = LinearSegmentedColormap.from_list('new', ['lightsalmon', 'firebrick'])
INSET = [0.53, 0.02, 0.45, 0.0]   # axes fraction: x, y, width (height set from the zoom's aspect)


def curve(lat1, lon1, lat2, lon2, direction, n=40):
  dlat = 0.002 if 'N' in direction else -0.002 if 'S' in direction else 0
  dlon = 0.002 if 'E' in direction else -0.002 if 'W' in direction else 0
  t = np.linspace(0, 1, n)
  lat = (1 - t) ** 2 * lat1 + 2 * (1 - t) * t * (lat1 + dlat) + t ** 2 * lat2
  lon = (1 - t) ** 2 * lon1 + 2 * (1 - t) * t * (lon1 + dlon) + t ** 2 * lon2
  return np.stack([lon, lat], 1)


def load(name):
  with open(f'mapping/graphs/{name}_seq1000_deg4_dist0.5_randerr-1.pkl', 'rb') as f:
    G = pickle.load(f)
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
  return true_segs, new_segs, new_t


def draw(ax, data, lon, lat, far):
  true_segs, new_segs, new_t = data
  ax.set_facecolor(BG)
  ax.add_collection(LineCollection(true_segs, colors='black', linewidths=0.45 if far else 1.0,
                                   alpha=0.3 if far else 0.5))
  if far:
    ax.add_collection(LineCollection(new_segs, colors='firebrick', linewidths=0.8, alpha=0.75))
  else:
    lc = LineCollection(new_segs, cmap=NEW_CMAP, linewidths=1.1, alpha=0.7)
    lc.set_array(np.array(new_t))
    ax.add_collection(lc)
  ax.set_xlim(*lon)
  ax.set_ylim(*lat)
  ax.set_aspect(1 / np.cos(np.radians(np.mean(lat))))
  ax.set_xticks([])
  ax.set_yticks([])


far_h = np.diff(FAR_LAT)[0] / (np.diff(FAR_LON)[0] * np.cos(np.radians(40.75)))
zoom_h = np.diff(ZOOM_LAT)[0] / (np.diff(ZOOM_LON)[0] * np.cos(np.radians(40.717)))
fig, axes = plt.subplots(1, 2, figsize=(12, 6 * far_h + 0.5))
for ax, name in zip(axes, RUNS):
  data = load(name)
  draw(ax, data, FAR_LON, FAR_LAT, far=True)
  for sp in ax.spines.values():
    sp.set_visible(False)
  ax.add_patch(Rectangle((ZOOM_LON[0], ZOOM_LAT[0]), np.diff(ZOOM_LON)[0], np.diff(ZOOM_LAT)[0],
                         fill=False, ec=FRAME, lw=3, zorder=5))
  x, y, w, _ = INSET
  ins = ax.inset_axes([x, y, w, w * zoom_h / far_h])     # keeps the zoom's true aspect
  draw(ins, data, ZOOM_LON, ZOOM_LAT, far=False)
  for sp in ins.spines.values():
    sp.set_edgecolor(FRAME)
    sp.set_linewidth(3)
  for yy in ZOOM_LAT:   # connectors: box's right corners -> inset's left corners
    ax.add_artist(ConnectionPatch((ZOOM_LON[1], yy), (ZOOM_LON[0], yy), 'data', 'data', axesA=ax,
                                  axesB=ins, color=FRAME, lw=2, ls=(0, (5, 3)), zorder=10))
  ax.set_title(TITLES.get(name, name), fontweight='bold')
fig.tight_layout(w_pad=1.5)
out = f'results/figures/maps_compare_{RUNS[0]}_{RUNS[1]}'
for ext in ('png', 'pdf'):
  fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight')
print('wrote', out + '.{png,pdf}')
