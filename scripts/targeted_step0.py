"""Step 0 of targeted pruning: how often do models accept illegal moves (p > eps) given the true prefix?

  python scripts/targeted_step0.py [retrain run names ...]
Always evaluates the dense model; each retrained run is rebuilt (same pruning, so channel-pruned
shapes match) and loaded from its final_bf16.pt. Writes results/targeted/step0_illegal_moves.json.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import metrics
import pruning
import targeted
import utils
from model import SimpleTokenizer  # noqa: F401

CKPT_DIR = os.path.expanduser('~/orcd/scratch/tinyml-retrain')
OUT = 'results/targeted/step0_illegal_moves.json'


def load(run):
  model = utils.load_model('random-walks')
  if run != 'dense':
    a = json.load(open(f'results/retrain/{run}/args.json'))
    pruning.prune_model(model, a['method'], a['sparsity'], seed=a['seed'])
    sd = torch.load(os.path.join(CKPT_DIR, run, 'final_bf16.pt'), map_location=model.device)
    pruning.load_pruned_state_dict(model, sd)   # handles pre-library sliced channel checkpoints
  model.eval()
  return model


os.makedirs(os.path.dirname(OUT), exist_ok=True)
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
world = metrics.WorldData('random-walks')
for run in ['dense'] + sys.argv[1:]:
  if run in res and 'sampled' in res[run]:
    continue
  model = load(run)
  r = res.setdefault(run, {})
  if '0.01' not in r:
    data = utils.load_heldout_data('random-walks', model.tokenizer)
    r.update({str(eps): targeted.illegal_move_stats(model, model.tokenizer, data, eps=eps) for eps in [0.01, 0.001]})
  # false roads where they occur: the model's own sampled routes, generated as for the maps
  r['sampled'] = targeted.sampled_route_stats(model, model.tokenizer, world, n=1000, seed=0)
  print(run, json.dumps(r['sampled'], indent=1), flush=True)
  json.dump(res, open(OUT, 'w'), indent=1)
  del model
  torch.cuda.empty_cache()
