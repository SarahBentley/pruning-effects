"""CPU checks for targeted pruning on a tiny GPT-2 (run as a CPU Slurm job: loads the ~550 MB world
pickles).
  * illegal-move legality matches the next-token metric's rule on real routes;
  * neuron / head scores run and have the right shapes; pair sampling gives same / different states;
  * pruning a head by zeroing its weights equals gating it off with head_mask (exact equivalence);
  * neuron pruning removes exactly the requested number, ranked across layers;
  * retraining masks keep pruned heads at zero.
"""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import metrics
import pruning
import retrain
import targeted
from model import GPT2Model, SimpleTokenizer  # noqa: F401

tok = torch.load('data/random-walks/tokenizer.pt')
torch.manual_seed(0)
base = GPT2Model(tok, vocab_size=len(tok.word_to_id), n_embd=64, n_layer=2, n_head=4)
base.eval()
routes = pruning.load_calibration_sequences('random-walks', tok, 8, seed=1)

# legality: every true next move in a real route must be legal
words, ids = targeted.move_vocab(tok)
assert len(words) == 9 and words[-1] == 'end', words
seqs = [tok.decode(np.array(r)).split(' ') for r in routes]
for seq, lg in zip(seqs, targeted.legal_move_mask(seqs, tok, words)):
  for t in range(2, len(seq)):
    assert lg[t - 2, words.index(seq[t])], (seq[:4], t, seq[t])
print('legality ok: every true move is legal, e.g.', int(lg.sum(1).mean()), 'legal moves per step')

# route classification on real routes, and on a constructed illegal move
vt, nbr = tok.valid_turns, tok.node_and_direction_to_neighbor
assert all(targeted.classify_route(s, vt, nbr) == ('valid', None) for s in seqs)
bad = list(seqs[0][:4])
state = int(bad[0])
for w in bad[2:]:
  state = nbr[(state, w)]
illegal_dir = next(d for d in ['E', 'N', 'NE', 'NW', 'S', 'SE', 'SW', 'W'] if d not in vt[state])
assert targeted.classify_route(bad + [illegal_dir], vt, nbr) == ('illegal', len(bad)), 'illegal move not caught'
assert targeted.classify_route(seqs[0][:-1], vt, nbr) == ('no_end', None)
print('route classification ok')

world = metrics.WorldData('random-walks')
sampled = targeted.sample_routes(base, tok, world, 6, seed=777, batch_size=3)
st = targeted.sampled_route_stats(base, tok, world, n=6, seed=0)
assert abs(st['frac_valid'] + st['frac_illegal'] + st['frac_no_end'] - 1) < 1e-9, st
forget = targeted.forget_routes_from_samples(sampled, tok)
print('sampled routes ok (untrained tiny model):', {k: v for k, v in st.items() if k.startswith('frac')})

# scores
ns = targeted.neuron_scores(base, routes, forget, batch_size=4)
assert ns['R'].shape == (2, 256) and ns['B'].shape == (2, 256) and (ns['R'] >= 0).all()
same = targeted.sample_state_pairs(tok, world, 6, same=True)
diff = targeted.sample_state_pairs(tok, world, 6, same=False)
assert all(len(p[0]) == len(p[1]) and p[0][-5:] == p[1][-5:] for p in same)
assert all(p[0] != p[1] for p in same + diff)
hs = targeted.head_scores(base, routes, same, diff, batch_size=3)
assert hs['R'].shape == hs['C'].shape == hs['D'].shape == (2, 4)
print('scores ok: neuron R/B', tuple(ns['R'].shape), 'head R/C/D', tuple(hs['R'].shape))

tmp = tempfile.mkdtemp()
pruning.TARGETED_SCORES = os.path.join(tmp, 'scores.pt')
torch.save({'neuron': ns, 'head': hs}, pruning.TARGETED_SCORES)

# head pruning == head_mask gating
for method in pruning.HEAD_METHODS:
  m = copy.deepcopy(base)
  rep = pruning.prune_model(m, method, 0.25)          # 2 of 8 heads
  assert rep['heads_removed'] == 2, rep
  gone, _ = pruning.targeted_removal(method, 0.25)
  gate = torch.ones(2, 4)
  gate.view(-1)[gone] = 0
  x = torch.tensor([routes[0]])
  with torch.no_grad():
    a = m.model(x).logits
    b = base.model(x, head_mask=gate).logits
  assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()
  # masks keep them at zero through a training step
  masks = retrain.build_masks(m)
  m.train()
  retrain.attach_masks(m, masks)
  opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
  bt = retrain.batch_to_device(routes[:4], torch.device('cpu'))
  m(bt['input_ids'], bt['attention_mask'], bt['labels']).backward()
  opt.step()
  retrain.apply_masks(m, masks)
  m.eval()                                      # no dropout for the comparison
  with torch.no_grad():
    a2 = m.model(x).logits
    gate2 = torch.ones(2, 4)
    gate2.view(-1)[gone] = 0
    b2 = m.model(x, head_mask=gate2).logits
  assert torch.allclose(a2, b2, atol=1e-5), 'pruned heads came back after a step'
  print(f'{method:16s} ok: zeroing == gating off, removed per layer {rep["heads_removed_per_layer"]}, stays off after a step')

for method in pruning.NEURON_METHODS:
  m = copy.deepcopy(base)
  rep = pruning.prune_model(m, method, 0.1)
  widths = [b.mlp.c_fc.weight.shape[1] for b in pruning.get_blocks(m)]
  assert rep['neurons_removed'] == round(0.1 * 512) and sum(widths) == 512 - rep['neurons_removed'], (rep, widths)
  bt = retrain.batch_to_device(routes[:2], torch.device('cpu'))
  m(bt['input_ids'], bt['attention_mask'], bt['labels'])
  print(f'{method:16s} ok: removed {rep["neurons_removed"]} neurons, widths {widths}')

# cheap pool: targeted removes only units among the 2k least important, and differs from baseline
sc = torch.load(pruning.TARGETED_SCORES)
for m0, m1, key in [('taylor_neuron', 'targeted_neuron', 'neuron'), ('taylor_head', 'targeted_head', 'head')]:
  b, _ = pruning.targeted_removal(m0, 0.1)
  t, _ = pruning.targeted_removal(m1, 0.1)
  pool = set(torch.argsort(sc[key]['R'].flatten())[:2 * len(b)].tolist())
  assert len(b) == len(t) and set(t.tolist()) <= pool, (m1, 'targeted must stay inside the cheap pool')
print('cheap pool ok: targeted removals stay within the 2k least important units')
# harm_*: exactly the k largest B; rand_*: seed-dependent, reproducible, k distinct units
for key, harm, rnd in [('neuron', 'harm_neuron', 'rand_neuron'), ('head', 'harm_head', 'rand_head')]:
  if key == 'neuron':
    B = sc['neuron']['B'].flatten()
  else:
    C, D = sc['head']['C'], sc['head']['D']
    B = (C / C.abs().mean() - D / D.abs().mean()).flatten()
  h, _ = pruning.targeted_removal(harm, 0.25)
  k = len(h)
  assert set(h.tolist()) == set(torch.topk(B, k).indices.tolist()), harm
  r0, _ = pruning.targeted_removal(rnd, 0.25, seed=0)
  r0b, _ = pruning.targeted_removal(rnd, 0.25, seed=0)
  r1, _ = pruning.targeted_removal(rnd, 0.25, seed=1)
  assert torch.equal(r0, r0b) and not torch.equal(r0, r1) and len(set(r0.tolist())) == k, rnd
print('harm / rand ok: harm = top-B units, rand reproducible per seed')
print('ALL TESTS PASSED')
