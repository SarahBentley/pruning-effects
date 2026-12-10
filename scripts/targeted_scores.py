"""Step 1 of targeted pruning: compute neuron and head scores on the dense model.

Calibration data never overlaps the evaluation: 512 training routes (seed 1; Wanda used seed 0),
2048 of the model's own sampled routes (seed 777; the sampled-route metric uses seed 0), and
512 same-state / 512 different-state prefix pairs (seeds 12345 / 12346; metrics use seed 0).
Writes results/targeted/scores.pt and results/targeted/scores_summary.json.
  --summary-only: recompute the summary from the saved scores (CPU, seconds).
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import metrics
import pruning
import targeted
import utils
from model import SimpleTokenizer  # noqa: F401

SUMMARY_ONLY = '--summary-only' in sys.argv
N = int(os.environ.get('N_CALIB', 512))
if not SUMMARY_ONLY:
  os.makedirs('results/targeted', exist_ok=True)
  t0 = time.time()
  model = utils.load_model('random-walks')
  tok = model.tokenizer
  routes = pruning.load_calibration_sequences('random-walks', tok, N, seed=1)
  world = metrics.WorldData('random-walks')
  same = targeted.sample_state_pairs(tok, world, N, same=True, seed=12345)
  diff = targeted.sample_state_pairs(tok, world, N, same=False, seed=12346)
  sampled = targeted.sample_routes(model, tok, world, int(os.environ.get('N_FORGET', 2048)), seed=777)
  kinds = [targeted.classify_route(r, tok.valid_turns, tok.node_and_direction_to_neighbor)[0] for r in sampled]
  forget = targeted.forget_routes_from_samples(sampled, tok)
  print(f'data ready {time.time() - t0:.0f}s; forget set: {len(forget)} sampled routes,',
        {k: kinds.count(k) for k in set(kinds)}, flush=True)

  torch.cuda.empty_cache()
  print(f'GPU memory before scoring: {torch.cuda.memory_allocated() / 2**30:.1f} GB allocated', flush=True)
  t = time.time()
  ns = targeted.neuron_scores(model, routes, forget)
  print(f'neuron scores {time.time() - t:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
  t = time.time()
  hs = targeted.head_scores(model, routes, same, diff)
  print(f'head scores {time.time() - t:.0f}s', flush=True)
  torch.save({'neuron': ns, 'head': hs, 'n_calib': N}, pruning.TARGETED_SCORES)


def overlap(a, b, frac):
  k = int(round(frac * a.numel()))
  A = set(torch.argsort(a.flatten())[:k].tolist())
  B = set(torch.argsort(b.flatten())[:k].tolist())
  return len(A & B) / max(k, 1)


sc = torch.load(pruning.TARGETED_SCORES)
prev = json.load(open('results/targeted/scores_summary.json')) if os.path.exists('results/targeted/scores_summary.json') else {}
summ = {key: prev[key] for key in ('n_calib', 'forget_routes', 'forget_kinds', 'seconds') if key in prev}
if not SUMMARY_ONLY:
  summ.update({'n_calib': N, 'forget_routes': len(forget), 'forget_kinds': {k: kinds.count(k) for k in set(kinds)},
               'seconds': time.time() - t0})
summ['selection'] = 'cheap pool: baseline = k least important; targeted = most harmful k of the 2k least important'
for unit, (m0, m1) in {'neuron': ('taylor_neuron', 'targeted_neuron'), 'head': ('taylor_head', 'targeted_head')}.items():
  R = sc[unit]['R']
  B = sc[unit]['B'] if unit == 'neuron' else sc[unit]['C'] / sc[unit]['C'].abs().mean() - sc[unit]['D'] / sc[unit]['D'].abs().mean()
  zR, zB = (R / R.abs().mean()).flatten(), (B / B.abs().mean()).flatten()
  d = {'corr_R_B': float(torch.corrcoef(torch.stack([R.flatten(), B.flatten()]))[0, 1]),
       'frac_B_positive': float((B > 0).float().mean())}
  for f in [0.02, 0.05, 0.1]:
    b, shape = pruning.targeted_removal(m0, f)
    t, _ = pruning.targeted_removal(m1, f)
    d[f'{f:g}'] = {
        'k': len(b), 'overlap': len(set(b.tolist()) & set(t.tolist())) / max(len(b), 1),
        'median_zR_removed': {'baseline': float(zR[b].median()), 'targeted': float(zR[t].median())},
        'mean_zB_removed': {'baseline': float(zB[b].mean()), 'targeted': float(zB[t].mean())},
        'removed_per_layer': {'baseline': torch.bincount(b // shape[1], minlength=shape[0]).tolist(),
                              'targeted': torch.bincount(t // shape[1], minlength=shape[0]).tolist()}}
  summ[unit] = d
json.dump(summ, open('results/targeted/scores_summary.json', 'w'), indent=1)
print(json.dumps({u: {f: {k: v for k, v in d.items() if k != 'removed_per_layer'} if isinstance(d, dict) else d
                      for f, d in summ[u].items()} for u in ('neuron', 'head')}, indent=1))
