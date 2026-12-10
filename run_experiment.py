"""Load the model once, prune it, then run the requested world-model metrics.

Results go to results/<run_name>/<metric>.json. Each metric is saved as soon as it finishes;
metrics whose JSON already exists are skipped, so a timed-out job can just be resubmitted.

Example:
  python run_experiment.py --method wanda_output --sparsity 0.5
"""
import argparse
import json
import os
import time

import torch

import metrics
import pruning
import targeted
import utils
from model import SimpleTokenizer  # noqa: F401 -- tokenizer.pt was pickled as __main__.SimpleTokenizer

ALL_METRICS = ['next_token', 'illegal_moves', 'sampled_routes', 'traversal', 'compression', 'distinction', 'detour']

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str, default='random-walks')
parser.add_argument('--method', default='none', type=pruning.canonical,
                    choices=pruning.METHODS)
parser.add_argument('--sparsity', type=float, default=0.0)
parser.add_argument('--seed', type=int, default=0, help='pruning seed (only affects random pruning)')
parser.add_argument('--scope', type=str, default='all', choices=['all', 'mlp', 'attn'],
                    help='unstructured methods: prune all block layers, or only the MLP layers')
parser.add_argument('--eval-seed', type=int, default=0, help='same for every run -> paired comparisons')
parser.add_argument('--use-untrained-model', action='store_true')
parser.add_argument('--metrics', type=str, nargs='+', default=ALL_METRICS, choices=ALL_METRICS)
parser.add_argument('--compression-trials', type=int, default=1000)
parser.add_argument('--compression-suffix-samples', type=int, default=30)
parser.add_argument('--distinction-trials', type=int, default=1000)
parser.add_argument('--distinction-suffix-samples', type=int, default=30)
parser.add_argument('--max-suffix-length', type=int, default=5)
parser.add_argument('--epsilon', type=float, default=0.01)
parser.add_argument('--detour-trials', type=int, default=100)
parser.add_argument('--detour-probs', type=float, nargs='+', default=[0.01, 0.1, 0.5, 0.75])
parser.add_argument('--detour-types', type=str, nargs='+', default=['random_valid', 'least_likely'])
parser.add_argument('--run-name', type=str, default=None)
parser.add_argument('--out-dir', type=str, default='results')
args = parser.parse_args()

if args.run_name is None:
  if args.use_untrained_model:
    args.run_name = 'untrained'
  elif args.method == 'none' or args.sparsity == 0:
    args.run_name = 'dense'
  else:
    args.run_name = f'{args.method}_s{int(round(args.sparsity * 100)):02d}_seed{args.seed}'
    if args.scope != 'all':
      args.run_name = f'{args.method}-{args.scope}_s{int(round(args.sparsity * 100)):02d}_seed{args.seed}'
run_dir = os.path.join(args.out_dir, args.run_name)
os.makedirs(run_dir, exist_ok=True)


def save(name, obj):
  path = os.path.join(run_dir, f'{name}.json')
  with open(path + '.tmp', 'w') as f:
    json.dump(obj, f, indent=1)
  os.replace(path + '.tmp', path)
  print(f'[saved] {path}', flush=True)


def done(name):
  return os.path.exists(os.path.join(run_dir, f'{name}.json'))


t0 = time.time()
model = utils.load_model(args.data, args.use_untrained_model)
print(f'Loaded model in {time.time() - t0:.0f}s on {model.device}', flush=True)
base_tokenizer = model.tokenizer

t0 = time.time()
pruning.set_seed(args.seed)
report = pruning.prune_model(model, args.method, args.sparsity, seed=args.seed, data=args.data,
                             scope=args.scope)
report.update({'run_name': args.run_name, 'prune_seconds': time.time() - t0,
               'untrained': args.use_untrained_model, 'args': vars(args),
               'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None})
save('prune_report', report)
print(json.dumps({k: v for k, v in report.items() if k != 'args'}, indent=1), flush=True)

dataset = utils.load_heldout_data(args.data, base_tokenizer)
world = None
if any(m in args.metrics for m in ['compression', 'distinction', 'detour', 'sampled_routes']):
  world = metrics.WorldData(args.data)


def run(name, fn):
  if done(name):
    print(f'[skip] {name} already done', flush=True)
    return
  pruning.set_seed(args.eval_seed)
  t = time.time()
  result = fn()
  result['seconds'] = time.time() - t
  save(name, result)
  summary = {k: v for k, v in result.items() if k != 'trials'}
  print(f'{name}: {summary}', flush=True)


if 'next_token' in args.metrics:
  run('next_token', lambda: metrics.next_token_test(model, base_tokenizer, dataset))
if 'illegal_moves' in args.metrics:
  run('illegal_moves', lambda: targeted.illegal_move_stats(model, base_tokenizer, dataset, eps=args.epsilon))
if 'sampled_routes' in args.metrics:
  run('sampled_routes', lambda: targeted.sampled_route_stats(model, base_tokenizer, world, n=1000, seed=0))
if 'traversal' in args.metrics:
  run('traversal', lambda: metrics.valid_traversals(model, base_tokenizer, dataset))
if 'compression' in args.metrics:
  run('compression', lambda: metrics.compression_test(
      model, base_tokenizer, world, num_trials=args.compression_trials,
      num_suffix_samples=args.compression_suffix_samples, epsilon=args.epsilon))
if 'distinction' in args.metrics:
  run('distinction', lambda: metrics.distinction_test(
      model, base_tokenizer, world, num_trials=args.distinction_trials,
      num_suffix_samples=args.distinction_suffix_samples,
      max_suffix_length=args.max_suffix_length, epsilon=args.epsilon))
if 'detour' in args.metrics:
  for dtype in args.detour_types:
    for p in args.detour_probs:
      run(f'detour_{dtype}_p{p}', lambda: metrics.detour_test(
          model, base_tokenizer, world, dataset.tokenized_sentences, detour_prob=p,
          detour_type=dtype, num_trials=args.detour_trials))
print('ALL DONE', flush=True)
