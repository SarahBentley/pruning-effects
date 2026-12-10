"""Collect results/*/ JSONs into results/summary.csv (one row per run)."""
import csv, glob, json, os

LEGACY_NAMES = {'wanda_output': 'wanda', 'channel_magnitude': 'ch-magnitude', 'channel_wanda': 'ch-wanda'}

rows = []
for run_dir in sorted(glob.glob('results/*/')):
  run = os.path.basename(run_dir.rstrip('/'))
  if run.startswith('pilot') or not os.path.exists(os.path.join(run_dir, 'prune_report.json')):
    continue
  def load(name):
    p = os.path.join(run_dir, f'{name}.json')
    return json.load(open(p)) if os.path.exists(p) else {}
  rep = load('prune_report')
  row = {'run': run, 'method': LEGACY_NAMES.get(rep.get('method'), rep.get('method')) + ('-' + rep['scope'] if rep.get('scope', 'all') != 'all' else ''), 'nominal_sparsity': rep.get('nominal_sparsity'),
         'seed': rep.get('seed'), 'untrained': rep.get('untrained'),
         'block_weights_removed': rep.get('block_weights_removed'),
         'attn_weights_removed': rep.get('attn_weights_removed'),
         'mlp_weights_removed': rep.get('mlp_weights_removed'),
         'block_weight_sparsity': rep.get('block_weight_sparsity')}
  nt, tr, co, di = load('next_token'), load('traversal'), load('compression'), load('distinction')
  row.update({'next_token': nt.get('next_token_valid'), 'next_token_std': nt.get('std'),
              'valid_traversal': tr.get('valid_traversal'), 'valid_traversal_std': tr.get('std'),
              'compression_precision': co.get('compression_precision'), 'compression_std': co.get('std'),
              'compression_n': co.get('num_completed'), 'compression_failed': co.get('num_failed'),
              'distinction_precision': di.get('distinction_precision'), 'distinction_precision_std': di.get('precision_std'),
              'distinction_recall': di.get('distinction_recall'), 'distinction_recall_std': di.get('recall_std'),
              'distinction_n': di.get('num_completed'), 'distinction_failed': di.get('num_failed')})
  il, sr = load('illegal_moves'), load('sampled_routes')
  row.update({'illegal_positions': il.get('frac_positions_illegal_move_accepted'),
              'routes_with_illegal': il.get('frac_routes_with_illegal_accepted'),
              'sampled_valid': sr.get('frac_valid'), 'sampled_false_roads': sr.get('distinct_false_roads'),
              'sampled_early_end_intersections': sr.get('distinct_early_end_intersections')})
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
  w.writeheader(); w.writerows(rows)
print(f'wrote results/summary.csv ({len(rows)} runs)')
