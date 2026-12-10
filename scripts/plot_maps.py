"""Static before/after Manhattan maps (the paper's reconstruction, Vafa et al. 2024, Fig. 1 style).

Each model's freely generated routes are laid onto Manhattan by mapping/reconstruction.py:
moves that match a real street mark it as used (black); moves that don't add a false street (red).

  python scripts/plot_maps.py dense wanda_output_s50 random_s50
Reads mapping/graphs/<name>_seq1000_deg4_dist0.5_randerr-1.pkl, writes results/figures/maps_<...>.
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.collections import LineCollection

sns.set_theme(context='talk', style='white')
TITLES = {'dense': 'No pruning', 'wanda_output_s50': 'Wanda, 50%', 'wanda_output_s75': 'Wanda, 75%',
          'random_s50': 'Random, 50%', 'channel_magnitude_s50': 'Channel, 50%'}
names = sys.argv[1:] or ['dense', 'wanda_output_s50', 'random_s50']

fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 8.2))
for ax, name in zip(axes, names):
  with open(f'mapping/graphs/{name}_seq1000_deg4_dist0.5_randerr-1.pkl', 'rb') as f:
    G = pickle.load(f)
  ll = {n: G.nodes[n]['lat_long'] for n in G.nodes}
  segs = {'true': [], 'new': []}
  for u, v, d in G.edges(data=True):
    if d['edge_type'] in segs:
      segs[d['edge_type']].append([ll[u][::-1], ll[v][::-1]])          # (lon, lat)
  ax.add_collection(LineCollection(segs['true'], colors='#1f1f1f', linewidths=0.6, alpha=0.6))
  ax.add_collection(LineCollection(segs['new'], colors='#c0182c', linewidths=0.7, alpha=0.55))
  ax.set_xlim(-74.025, -73.905)
  ax.set_ylim(40.698, 40.88)
  ax.set_aspect(1 / 0.7577)                     # cos(40.8 deg): lon/lat scale in Manhattan
  ax.axis('off')
  ax.set_title(TITLES.get(name, name), fontweight='bold')
  print(f'{name}: {len(segs["true"])} real streets used, {len(segs["new"])} false streets added')
fig.tight_layout()
out = 'results/figures/maps_' + '_'.join(names)
for ext in ('png', 'pdf'):
  fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight')
print('wrote', out + '.{png,pdf}')
