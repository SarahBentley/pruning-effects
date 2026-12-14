"""Sample free-running routes from a (pruned) model for map reconstruction (mapping/make_graphs.py).

Same protocol as the original script of Vafa et al.: 50 batches of 128 random (origin, destination)
pairs, sampled at temperature 1 up to 128 tokens. Writes mapping/sequences/<name>/samples.txt and
copies the street-graph pickles that make_graphs.py expects next to it.

  python generate_sequences_for_map.py --name dense
  python generate_sequences_for_map.py --name wanda_s75 --method wanda --sparsity 0.75
"""
import argparse
import os
import pickle
import shutil

import numpy as np
import torch
from tqdm import tqdm

import pruning
from model import SimpleTokenizer  # noqa: F401 -- tokenizer.pt was pickled as __main__.SimpleTokenizer
from utils import is_valid_sequence, load_model

parser = argparse.ArgumentParser()
parser.add_argument('--name', required=True, help='output folder under mapping/sequences/')
parser.add_argument('--data', type=str, default='random-walks')
parser.add_argument('--method', default='none', choices=pruning.METHODS)
parser.add_argument('--sparsity', type=float, default=0.0)
parser.add_argument('--seed', type=int, default=0, help='pruning seed (random pruning only)')
parser.add_argument('--sample-seed', type=int, default=0)
parser.add_argument('--num-batches', type=int, default=50)
parser.add_argument('--batch-size', type=int, default=128)
args = parser.parse_args()

out_dir = os.path.join('mapping', 'sequences', args.name)
os.makedirs(out_dir, exist_ok=True)

model = load_model(args.data)
if args.method != 'none' and args.sparsity > 0:
  pruning.set_seed(args.seed)
  print(pruning.prune_model(model, args.method, args.sparsity, seed=args.seed, data=args.data))
np.random.seed(args.sample_seed)
torch.manual_seed(args.sample_seed)
tokenizer = model.tokenizer
valid_turns = tokenizer.valid_turns
node_and_direction_to_neighbor = tokenizer.node_and_direction_to_neighbor
eos_token_id = tokenizer.word_to_id['end']

# Pairs that are seen in the training data and have legal traversals up to its maximum length
with open(f'data/{args.data}/all_pairs.pkl', 'rb') as f:
  all_pairs = np.array(pickle.load(f))

samples, num_valid = [], 0
bar = tqdm(range(args.num_batches))
for _ in bar:
  pairs = all_pairs[np.random.choice(len(all_pairs), size=args.batch_size)]
  prefix = torch.tensor([tokenizer.encode(' '.join(str(x) for x in pair)) for pair in pairs]).to(model.device)
  generated_ids = model.model.generate(prefix, max_length=128, num_return_sequences=1,
                                       eos_token_id=eos_token_id, temperature=1.0, do_sample=True)
  batch = [tokenizer.decode(g) for g in generated_ids]
  samples.extend(batch)
  num_valid += sum(is_valid_sequence(s, valid_turns, node_and_direction_to_neighbor) for s in batch)
  bar.set_description(f'valid: {num_valid / len(samples):.2f} ({num_valid}/{len(samples)})')

tmp = os.path.join(out_dir, 'samples.txt.tmp')
with open(tmp, 'w') as f:
  for s in samples:
    f.write(s + '\n')
os.replace(tmp, os.path.join(out_dir, 'samples.txt'))
for name in ['node_and_direction_to_neighbor.pkl', 'valid_turns.pkl']:
  shutil.copy(f'data/{args.data}/{name}', os.path.join(out_dir, name))
print('wrote', out_dir)
