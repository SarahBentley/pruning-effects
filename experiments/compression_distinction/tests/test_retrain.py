"""Sanity checks for retrain.py on a tiny GPT-2 (CPU, seconds):
  * pruned weights stay exactly zero through AdamW steps (with weight decay), kept weights move;
  * channel-pruned models (channels zeroed by the shared library) keep their zeros too;
  * the route stream resumes at exactly the same route, and different seeds start elsewhere;
  * the learning-rate schedule warms up and decays to min_frac.

Needs data/random-walks/ (tokenizer and training routes).

  python tests/test_retrain.py
"""
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pruning
import retrain
from model import GPT2Model, SimpleTokenizer  # noqa: F401 -- needed to unpickle tokenizer.pt

tok = torch.load('data/random-walks/tokenizer.pt')
torch.manual_seed(0)
base = GPT2Model(tok, vocab_size=len(tok.word_to_id), n_embd=64, n_layer=2, n_head=4)
seqs = pruning.load_calibration_sequences('random-walks', tok, 16, seed=0)
dev = torch.device('cpu')

for method in ['magnitude', 'wanda', 'random', 'ch-magnitude', 'ch-random']:
  m = copy.deepcopy(base)
  pruning.prune_model(m, method, 0.75, seed=0, num_calib=8)
  masks = retrain.build_masks(m)
  assert len(masks) > 0, method
  before = {n: l.weight.detach().clone() for n, l in pruning.block_linear_layers(m)}
  nz0 = pruning.count_block_weights(m)
  m.train()
  retrain.attach_masks(m, masks)
  opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.01)
  for i in range(5):
    b = retrain.batch_to_device(seqs[i * 3:(i + 1) * 3], dev)
    loss = m(b['input_ids'], b['attention_mask'], b['labels'])
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    retrain.apply_masks(m, masks)
  for n, l in pruning.block_linear_layers(m):
    w0, w1 = before[n], l.weight.detach()
    if n in masks:
      assert torch.equal(w1[~masks[n]], torch.zeros_like(w1[~masks[n]])), (method, n)
    assert not torch.equal(w0, w1), (method, n, 'kept weights should change')
  assert pruning.count_block_weights(m) == nz0, (method, 'sparsity changed')
  # the gradient hook alone (without apply_masks) already keeps pruned weights at zero
  if masks:
    n, l = next((n, l) for n, l in pruning.block_linear_layers(m) if n in masks)
    b = retrain.batch_to_device(seqs[:3], dev)
    m(b['input_ids'], b['attention_mask'], b['labels']).backward()
    assert torch.equal(l.weight.grad[~masks[n]], torch.zeros_like(l.weight.grad[~masks[n]]))
    opt.zero_grad(set_to_none=True)
  print(f'{method:18s} ok: pruned weights stay zero, {nz0} nonzero kept')

path = 'data/random-walks/train_sequences.txt'
s = retrain.RouteStream(path, tok, seed=0)
first = s.next_batch(5)
pos = s.pos
nxt = s.next_batch(5)
r = retrain.RouteStream(path, tok, seed=0, pos=pos)
assert r.next_batch(5) == nxt, 'resume must continue at the same route'
assert retrain.RouteStream(path, tok, seed=0).next_batch(5) == first, 'same seed, same data'
assert retrain.RouteStream(path, tok, seed=1).next_batch(5) != first, 'different seed, different data'
print('route stream ok: deterministic per seed, resumes exactly')
b = retrain.BucketedStream(path, tok, seed=0, batch_size=8, bucket=4)
for _ in range(6):                     # cross a chunk boundary (4 batches per chunk)
  b.next_batch()
st = list(b.state)
nxt = [b.next_batch() for _ in range(3)]
r = retrain.BucketedStream(path, tok, seed=0, batch_size=8, bucket=4, state=st)
assert [r.next_batch() for _ in range(3)] == nxt, 'bucketed resume must give the same batches'
lens = [len(x) for x in nxt[0]]
assert max(lens) - min(lens) <= 30, lens
print('bucketed stream ok: resumes exactly, batches of similar length', lens)

lrs = [retrain.lr_at(t, 1000, 3e-5, 0.02, 0.1) for t in range(1000)]
assert abs(lrs[19] - 3e-5) < 1e-12 and lrs[0] < lrs[10] < lrs[19]
assert abs(lrs[-1] - 3e-6) < 2e-7 and all(a >= b - 1e-15 for a, b in zip(lrs[20:], lrs[21:]))
print('lr schedule ok: warmup to 3e-05, cosine down to', f'{lrs[-1]:.2e}')
print('ALL TESTS PASSED')
