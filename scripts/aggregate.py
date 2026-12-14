"""Collect the one-shot runs (results/<run>/*.json) into results/summary.csv, one row per run.

  python scripts/aggregate.py
"""
import csv
import glob
import json
import os

rows = []
for run_dir in sorted(glob.glob('results/*/')):
  if not os.path.exists(os.path.join(run_dir, 'prune_report.json')):
    continue                                    # figures/, retrain/

  def load(name):
    p = os.path.join(run_dir, f'{name}.json')
    return json.load(open(p)) if os.path.exists(p) else {}

  rep = load('prune_report')
  row = {'run': os.path.basename(run_dir.rstrip('/')), 'method': rep.get('method'),
         'nominal_sparsity': rep.get('nominal_sparsity'), 'seed': rep.get('seed'),
         'block_weights_removed': rep.get('block_weights_removed'),
         'attn_weights_removed': rep.get('attn_weights_removed'),
         'mlp_weights_removed': rep.get('mlp_weights_removed')}
  nt, tr, co, di, il = (load(n) for n in ('next_token', 'traversal', 'compression', 'distinction', 'illegal_moves'))
  row.update({'next_token': nt.get('next_token_valid'), 'next_token_std': nt.get('std'),
              'valid_traversal': tr.get('valid_traversal'), 'valid_traversal_std': tr.get('std'),
              'compression_precision': co.get('compression_precision'), 'compression_std': co.get('std'),
              'compression_n': co.get('num_completed'),
              'distinction_precision': di.get('distinction_precision'), 'distinction_precision_std': di.get('precision_std'),
              'distinction_recall': di.get('distinction_recall'), 'distinction_recall_std': di.get('recall_std'),
              'distinction_n': di.get('num_completed'),
              'illegal_positions': il.get('frac_positions_illegal_move_accepted'),
              'routes_with_illegal': il.get('frac_routes_with_illegal_accepted')})
  for p in sorted(glob.glob(os.path.join(run_dir, 'detour_*.json'))):
    d = json.load(open(p))
    key = f"detour_{d['detour_type']}_p{d['detour_prob']}"
    row[key], row[key + '_std'] = d['valid_traversal'], d['std']
  rows.append(row)

fields = []
for r in rows:
  fields += [k for k in r if k not in fields]
with open('results/summary.csv', 'w', newline='') as f:
  w = csv.DictWriter(f, fieldnames=fields)
  w.writeheader()
  w.writerows(rows)
print(f'wrote results/summary.csv ({len(rows)} runs)')
