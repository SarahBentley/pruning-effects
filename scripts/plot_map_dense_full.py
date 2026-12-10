"""Full reconstructed map for the unpruned model (paper style: grey background, real streets faint
black, false streets red, curved edges leaving each node in their stated direction), with the
zoomed area of maps_zoom_wanda outlined, and that zoomed view underneath.

  python scripts/plot_map_dense_full.py [run]      (default: dense; e.g. wanda_output_s90)
Writes results/figures/map_<run>_full.{png,pdf}.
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
FAR_LAT, FAR_LON = (40.702, 40.800), (-74.022, -73.933)         # make_maps.py far view
ZOOM_LON, ZOOM_LAT = (-74.0115, -73.9895), (40.7115, 40.7225)   # as in plot_maps_zoom.py
BG, FRAME = '#dddddd', 'firebrick'
NEW_CMAP = LinearSegmentedColormap.from_list('new', ['lightsalmon', 'firebrick'])


def curve(lat1, lon1, lat2, lon2, direction, n=40):
  dlat = 0.002 if 'N' in direction else -0.002 if 'S' in direction else 0
  dlon = 0.002 if 'E' in direction else -0.002 if 'W' in direction else 0
  t = np.linspace(0, 1, n)
  lat = (1 - t) ** 2 * lat1 + 2 * (1 - t) * t * (lat1 + dlat) + t ** 2 * lat2
  lon = (1 - t) ** 2 * lon1 + 2 * (1 - t) * t * (lon1 + dlon) + t ** 2 * lon2
  return np.stack([lon, lat], 1)


NAME = sys.argv[1] if len(sys.argv) > 1 else 'dense'   # e.g. wanda_output_s90
with open(f'mapping/graphs/{NAME}_seq1000_deg4_dist0.5_randerr-1.pkl', 'rb') as f:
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


def draw(ax, lon, lat, far):
  ax.set_facecolor(BG)
  ax.add_collection(LineCollection(true_segs, colors='black', linewidths=0.45 if far else 1.2,
                                   alpha=0.3 if far else 0.5))
  if far:   # thin lines: solid firebrick so they read as red at this scale
    ax.add_collection(LineCollection(new_segs, colors='firebrick', linewidths=0.8, alpha=0.75))
  else:
    lc = LineCollection(new_segs, cmap=NEW_CMAP, linewidths=1.3, alpha=0.7)
    lc.set_array(np.array(new_t))
    ax.add_collection(lc)
  ax.set_xlim(*lon)
  ax.set_ylim(*lat)
  ax.set_aspect(1 / np.cos(np.radians(np.mean(lat))))
  ax.set_xticks([])
  ax.set_yticks([])


far_h = np.diff(FAR_LAT)[0] / (np.diff(FAR_LON)[0] * np.cos(np.radians(40.75)))     # height / width
zoom_h = np.diff(ZOOM_LAT)[0] / (np.diff(ZOOM_LON)[0] * np.cos(np.radians(40.717)))
FW, ZW, GAP = 6.0, 4.6, 0.5                     # inches: full-map width, zoom width, gap between them
W, H = FW + GAP + ZW, FW * far_h
fig = plt.figure(figsize=(W, H))
ax_far = fig.add_axes([0, 0, FW / W, 1])
ax_zoom = fig.add_axes([(FW + GAP) / W, 1 - ZW * zoom_h / H, ZW / W, ZW * zoom_h / H])  # top right
draw(ax_far, FAR_LON, FAR_LAT, far=True)
ax_far.add_patch(Rectangle((ZOOM_LON[0], ZOOM_LAT[0]), np.diff(ZOOM_LON)[0], np.diff(ZOOM_LAT)[0],
                           fill=False, ec=FRAME, lw=3, zorder=5))
for sp in ax_far.spines.values():
  sp.set_visible(False)
draw(ax_zoom, ZOOM_LON, ZOOM_LAT, far=False)
for sp in ax_zoom.spines.values():
  sp.set_edgecolor(FRAME)
  sp.set_linewidth(3)
for y in ZOOM_LAT:   # zoom connectors: box's right corners -> zoomed panel's left corners
  fig.add_artist(ConnectionPatch((ZOOM_LON[1], y), (ZOOM_LON[0], y), 'data', 'data', axesA=ax_far,
                                 axesB=ax_zoom, color=FRAME, lw=2, ls=(0, (5, 3)), zorder=10))
for ext in ('png', 'pdf'):
  fig.savefig(f'results/figures/map_{NAME}_full.{ext}', dpi=300, bbox_inches='tight')
print(f'wrote results/figures/map_{NAME}_full.{{png,pdf}}')
