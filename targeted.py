"""Targeted pruning toward a better world model (EXPERIMENTS.md, "Targeted pruning").

Step 0  illegal_move_stats: how often the model accepts (p > eps) an illegal move, given the true
        prefix. An illegal move is a direction with no street from the current intersection, or
        `end` anywhere but the destination. Unlike the map reconstruction, this is not capped.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

from model import collate_fn


def move_vocab(tokenizer):
  """Token ids of the 8 directions and `end` (the only tokens that are ever legal moves)."""
  directions = sorted({d for turns in tokenizer.valid_turns.values() for d in turns})
  words = directions + ['end']
  return words, torch.tensor([tokenizer.word_to_id[w] for w in words])


def legal_move_mask(seqs_str, tokenizer, words):
  """For each sequence (list of words) and each prediction position t (predicting word t, t >= 2),
  a bool vector over `words`: is that move legal from the current state? Returns a list (per
  sequence) of [len - 2, len(words)] arrays, aligned with logits[t - 1]."""
  vt, nbr = tokenizer.valid_turns, tokenizer.node_and_direction_to_neighbor
  w_index = {w: k for k, w in enumerate(words)}
  out = []
  for seq in seqs_str:
    start, dest = int(seq[0]), int(seq[1])
    state = start
    m = np.zeros((len(seq) - 2, len(words)), dtype=bool)
    for t in range(2, len(seq)):
      for d in vt[state]:
        m[t - 2, w_index[d]] = True
      if state == dest:
        m[t - 2, w_index['end']] = True
      if t < len(seq) - 1 and seq[t] != 'end':     # the last word may be an illegal move
        state = nbr[(state, seq[t])]
    out.append(m)
  return out


def classify_route(seq, vt, nbr):
  """seq = [origin, dest, moves...]. Returns (kind, t): 'valid' (ends with `end` at the destination),
  'illegal' (word t is not a legal move: a missing street, a node id, or `end` away from the
  destination), or 'no_end' (ran out of length). t = index of the first illegal word, else None."""
  dest = int(seq[1])
  state = int(seq[0])
  for t in range(2, len(seq)):
    w = seq[t]
    if w == 'end':
      return ('valid', None) if state == dest else ('illegal', t)
    if w not in vt.get(state, []):
      return 'illegal', t
    state = nbr[(state, w)]
  return 'no_end', None


@torch.no_grad()
def sample_routes(model, tokenizer, world, n, seed, batch_size=128):
  """Free-running samples exactly as generate_sequences_for_map.py makes them: random (origin,
  destination) pairs from all_pairs, temperature 1, no cutoff, max length 128. Returns word lists."""
  rs = np.random.RandomState(seed)
  torch.manual_seed(seed)
  pairs = np.array(world.all_pairs)
  out = []
  eos = tokenizer.word_to_id['end']
  while len(out) < n:
    pp = pairs[rs.choice(len(pairs), size=min(batch_size, n - len(out)))]
    prefix = torch.tensor([tokenizer.encode(' '.join(str(x) for x in p)) for p in pp]).to(model.device)
    gen = model.model.generate(prefix, max_length=128, num_return_sequences=1, eos_token_id=eos,
                               pad_token_id=tokenizer.pad_token_id, temperature=1.0, do_sample=True)
    for g in gen:
      words = tokenizer.decode(g).split(' ')
      out.append(words[:words.index('end') + 1] if 'end' in words else words)
  return out


def sampled_route_stats(model, tokenizer, world, n=1000, seed=0):
  """False roads where they actually occur: in the model's own sampled routes (as for the maps)."""
  vt, nbr = tokenizer.valid_turns, tokenizer.node_and_direction_to_neighbor
  routes = sample_routes(model, tokenizer, world, n, seed)
  kinds = {'valid': 0, 'illegal': 0, 'no_end': 0}
  false_roads, early_end_at, illegal_words = set(), set(), {'direction': 0, 'end': 0, 'other': 0}
  directions = {d for turns in vt.values() for d in turns}
  for seq in routes:
    kind, t = classify_route(seq, vt, nbr)
    kinds[kind] += 1
    if kind == 'illegal':
      state = int(seq[0])
      for w in seq[2:t]:
        state = nbr[(state, w)]
      kind_w = 'direction' if seq[t] in directions else 'end' if seq[t] == 'end' else 'other'
      illegal_words[kind_w] += 1
      if kind_w == 'direction':
        false_roads.add((state, seq[t]))       # a street that does not exist
      elif kind_w == 'end':
        early_end_at.add(state)
  return {'routes': n, 'seed': seed, **{f'frac_{k}': v / n for k, v in kinds.items()},
          'first_illegal_word_type': illegal_words,
          'distinct_false_roads': len(false_roads),                 # (intersection, direction) pairs
          'distinct_early_end_intersections': len(early_end_at)}


@torch.no_grad()
def illegal_move_stats(model, tokenizer, dataset, eps=0.01, batch_size=64):
  words, ids = move_vocab(tokenizer)
  ids = ids.to(model.device)
  n_pos = n_acc_illegal = n_acc_nonmove = 0
  routes_with_illegal = 0
  mass, false_edges = [], {}
  for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn):
    x = batch['input_ids'].to(model.device)
    probs = model.model(x, attention_mask=batch['attention_mask'].to(model.device)).logits.float().softmax(-1)
    seqs = [tokenizer.decode(r).split(' ') for r in batch['input_ids']]
    seqs = [s[:s.index('end') + 1] if 'end' in s else s for s in seqs]
    for i, (seq, legal) in enumerate(zip(seqs, legal_move_mask(seqs, tokenizer, words))):
      p = probs[i, 1:len(seq) - 1]                            # predicts words 2 .. len-1
      p_moves = p[:, ids].cpu().numpy()
      illegal = np.where(legal, 0.0, p_moves)
      mass.append(illegal.sum(1))
      acc = illegal > eps
      n_pos += len(legal)
      n_acc_illegal += int(acc.any(1).sum())
      n_acc_nonmove += int(((p > eps).sum(1).cpu().numpy() - (p_moves > eps).sum(1) > 0).sum())
      routes_with_illegal += int(acc.any())
      # distinct false roads: (intersection, illegal direction) accepted somewhere
      state = int(seq[0])
      for t in range(2, len(seq)):
        for k in np.nonzero(acc[t - 2])[0]:
          key = (state, words[k])
          false_edges[key] = max(false_edges.get(key, 0.0), float(illegal[t - 2, k]))
        if seq[t] != 'end':
          state = tokenizer.node_and_direction_to_neighbor[(state, seq[t])]
  mass = np.concatenate(mass)
  return {
      'eps': eps, 'positions': n_pos, 'routes': len(dataset),
      'frac_positions_illegal_move_accepted': n_acc_illegal / n_pos,
      'frac_positions_nonmove_token_accepted': n_acc_nonmove / n_pos,
      'frac_routes_with_illegal_accepted': routes_with_illegal / len(dataset),
      'illegal_mass_mean': float(mass.mean()),
      'illegal_mass_quantiles': {q: float(np.quantile(mass, q)) for q in [0.5, 0.9, 0.99, 0.999]},
      'distinct_false_roads': len(false_edges),
      'distinct_intersections_with_false_road': len({k[0] for k in false_edges}),
      'false_road_illegal_direction_counts': {w: sum(1 for k in false_edges if k[1] == w) for w in words},
  }


# ----------------------------------------------------------------------------------------------
# Step 1: scores
#
# Both options compute, per unit (MLP neuron or attention head):
#   R = importance for ordinary next-token prediction (Taylor; Molchanov et al. 2017, Michel et al. 2019)
#   B = first-order estimate of how much removing the unit *reduces* the bad behaviour
# Selection (pruning.targeted_removal, "cheap pool"): baseline removes the k lowest-R units;
# targeted removes the k highest-B units among the 2k lowest-R units.
# A unit is "removed" by zeroing it, so the first-order change in a loss L is  -a * dL/da  for a
# neuron with activation a, and -dL/dgate for a head gate at 1.
# ----------------------------------------------------------------------------------------------

import random

import utils
import metrics as wm_metrics

LOG_FLOOR = float(np.log(1e-4))
_MEMDEBUG = bool(__import__('os').environ.get('MEMDEBUG'))


def _batches(seqs, bs):
  for i in range(0, len(seqs), bs):
    yield seqs[i:i + bs]


def _pad(seqs, device):
  b = collate_fn([{'input_ids': s, 'attention_mask': [1] * len(s), 'labels': s} for s in seqs])
  return b['input_ids'].to(device), b['attention_mask'].to(device)


def _nll_and_illegal(logits, x, mask, seqs_str, tokenizer, words, ids):
  """Mean next-token NLL over real tokens, and mean illegal move mass over prediction positions."""
  logp = logits.float().log_softmax(-1)
  tgt = x[:, 1:]
  m = mask[:, 1:].float()
  nll = -(logp[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * m).sum() / m.sum()
  legal = legal_move_mask(seqs_str, tokenizer, words)
  p_moves = logp[:, :, ids].exp()
  ill, n = 0.0, 0
  for i, lg in enumerate(legal):
    L = torch.as_tensor(lg, device=logits.device)
    pm = p_moves[i, 1:1 + len(lg)]
    ill = ill + (pm * (~L)).sum()
    n += len(lg)
  return nll, ill / n


class _ActivationGradsOnly:
  """Scores need gradients w.r.t. activations / head gates only. Freeze the weights (so autograd
  stores nothing for weight gradients) and start the graph at the embedding output instead."""
  def __init__(self, model):
    self.model = model

  def __enter__(self):
    self.flags = [p.requires_grad for p in self.model.parameters()]
    for p in self.model.parameters():
      p.requires_grad_(False)
    self.h = self.model.model.transformer.wte.register_forward_hook(lambda m, i, o: o.requires_grad_())
    if torch.cuda.is_available():
      torch.cuda.empty_cache()
    return self

  def __exit__(self, *exc):
    self.h.remove()
    for p, f in zip(self.model.parameters(), self.flags):
      p.requires_grad_(f)


def neuron_scores(model, retain_routes, forget_routes, batch_size=8):
  """Option 1. R_j = mean |a_j dNLL/da_j| over tokens of ordinary training routes (retain);
  B_j = mean a_j dIllegal/da_j (signed) over the model's own sampled routes (forget), where Illegal
  is the probability mass on illegal moves at each position, up to the route's first illegal move.
  Removing neuron j changes Illegal by ~ -B_j, so large B_j = removal reduces false roads.
  Routes are token-id lists. Returns {'R': [L, I], 'B': [L, I]} on CPU."""
  tok = model.tokenizer
  words, ids = move_vocab(tok)
  ids = ids.to(model.device)
  blocks = utils_blocks(model)
  acts = {}
  hooks = [b.mlp.c_proj.register_forward_pre_hook(lambda mod, inp, i=i: acts.__setitem__(i, inp[0]))
           for i, b in enumerate(blocks)]
  L, I = len(blocks), blocks[0].mlp.c_fc.weight.shape[1]
  R = torch.zeros(L, I, device=model.device)
  B = torch.zeros(L, I, device=model.device)
  n_ret = n_fgt = 0
  model.eval()

  def forward(chunk):
    x, mask = _pad(chunk, model.device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=model.device.type == 'cuda'):
      logits = model.model(x, attention_mask=mask).logits
    return logits, x, mask, [acts[i] for i in range(L)]

  guard = _ActivationGradsOnly(model).__enter__()
  try:
    for chunk in _batches(retain_routes, batch_size):
      logits, x, mask, a = forward(chunk)
      seqs_str = [tok.decode(np.array(s)).split(' ') for s in chunk]
      nll, _ = _nll_and_illegal(logits, x, mask, seqs_str, tok, words, ids)
      g = torch.autograd.grad(nll, a)
      w = mask.unsqueeze(-1).float()
      for i in range(L):
        R[i] += (a[i].detach().float() * w * g[i].float()).abs().sum((0, 1))
      n_ret += int(mask.sum())
      if _MEMDEBUG:
        print('retain batch', n_ret, 'alloc %.1f GB peak %.1f GB' % (torch.cuda.memory_allocated() / 2**30,
              torch.cuda.max_memory_allocated() / 2**30), flush=True)
    for chunk in _batches(forget_routes, batch_size):
      logits, x, mask, a = forward(chunk)
      seqs_str = [tok.decode(np.array(s)).split(' ') for s in chunk]
      _, ill = _nll_and_illegal(logits, x, mask, seqs_str, tok, words, ids)
      g = torch.autograd.grad(ill, a)
      w = mask.unsqueeze(-1).float()
      for i in range(L):
        B[i] += (a[i].detach().float() * w * g[i].float()).sum((0, 1))
      n_fgt += len(chunk)
  finally:
    for h in hooks:
      h.remove()
    guard.__exit__()
  return {'R': (R / n_ret).cpu(), 'B': (B / max(n_fgt, 1)).cpu()}


def forget_routes_from_samples(routes, tokenizer):
  """Token ids of sampled routes, cut just after the first illegal word (whose position is where
  the false road was taken); valid and unfinished routes are kept whole."""
  vt, nbr = tokenizer.valid_turns, tokenizer.node_and_direction_to_neighbor
  out = []
  for seq in routes:
    kind, t = classify_route(seq, vt, nbr)
    words = seq[:t + 1] if kind == 'illegal' else seq
    if len(words) > 2:
      out.append(tokenizer.encode(' '.join(words)))
  return out


def utils_blocks(model):
  return list(model.model.transformer.h)


def _move_mismatch(logp_a, logp_b, ids):
  """Mean squared difference of floored log-probs of the 9 move tokens: sensitive to whether a
  move sits above or below the acceptance threshold, unlike KL/JS (dominated by the top token)."""
  a = logp_a[..., ids].clamp_min(LOG_FLOOR)
  b = logp_b[..., ids].clamp_min(LOG_FLOOR)
  return ((a - b) ** 2).mean()


def sample_state_pairs(tokenizer, world, n, same, cont_len=5, seed=12345):
  """Prefix pairs (as word lists) reaching the same state (same=True; plus a shared random legal
  continuation of cont_len moves) or two different states. Uses its own seed, never the
  evaluation seed (0), so the sampled pairs differ from those the metrics test."""
  import copy
  tk = copy.deepcopy(tokenizer)
  vt, nbr, vpt, npn = wm_metrics._mn_setup(tk, world)
  random.seed(seed)
  rs = np.random.RandomState(seed)
  pairs = []
  while len(pairs) < n:
    try:
      s1 = world.all_pairs[rs.randint(len(world.all_pairs))]
      s2 = s1 if same else world.all_pairs[rs.randint(len(world.all_pairs))]
      sp = world.shortest_paths[s1]
      k = int(rs.randint(1, max(2, 100 - sp - wm_metrics.NUM_SPECIAL_TOKENS - cont_len)))
      p1 = utils.sample_length_k_prefix_from_state(s1[0], s1[1], k, vpt, npn)
      p2 = utils.sample_length_k_prefix_from_state(s2[0], s2[1], k, vpt, npn)
    except (IndexError, KeyError):
      continue
    if p1 == p2 or (not same and s1 == s2):
      continue
    cont = []
    if same:
      node = s1[0]
      for _ in range(cont_len):
        turns = [t for t in vt[node] if t != 'end']
        if not turns:
          break
        d = turns[rs.randint(len(turns))]
        cont.append(d)
        node = nbr[(node, d)]
      if len(cont) < cont_len:
        continue
    pairs.append((p1 + cont, p2 + cont, len(cont)))
  return pairs


def head_scores(model, calib_routes, same_pairs, diff_pairs, batch_size=8):
  """Option 2. Gates g (n_layer x n_head, all 1) multiply each head's attention.
  R_h = mean over batches |dNLL/dg_h|  (Michel et al. 2019)
  C_h = mean dC/dg_h, D_h = mean dD/dg_h  (signed), where C / D are the move-token mismatch between
  two prefixes reaching the same / different states. Removing h changes C by ~ -C_h, so heads with
  large C_h reduce same-state mismatch when removed; large D_h means removal would also blur
  different states (the collapse direction). B = C_h / mean|C| - D_h / mean|D|."""
  tok = model.tokenizer
  words, ids = move_vocab(tok)
  ids = ids.to(model.device)
  cfg = model.model.config
  gate = torch.ones(cfg.n_layer, cfg.n_head, device=model.device, requires_grad=True)
  model.eval()

  def fwd(seqs):
    x, mask = _pad(seqs, model.device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=model.device.type == 'cuda'):
      return model.model(x, attention_mask=mask, head_mask=gate).logits.float().log_softmax(-1), x, mask

  guard = _ActivationGradsOnly(model).__enter__()
  R = torch.zeros_like(gate); nb = 0
  for chunk in _batches(calib_routes, batch_size):
    logp, x, mask = fwd(chunk)
    m = mask[:, 1:].float()
    nll = -(logp[:, :-1].gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1) * m).sum() / m.sum()
    R += torch.autograd.grad(nll, gate)[0].abs()
    nb += 1
  R /= nb

  def pair_grad(pairs, last_k):
    G = torch.zeros_like(gate); nb = 0
    for chunk in _batches(pairs, batch_size):
      a = [tok.encode(' '.join(p[0])) for p in chunk]
      b = [tok.encode(' '.join(p[1])) for p in chunk]
      la, _, _ = fwd(a)
      lb, _, _ = fwd(b)
      loss = 0.0
      for i, p in enumerate(chunk):
        k = p[2] + 1 if last_k else 1        # positions: after the prefix (+ each shared move)
        ea, eb = len(a[i]) - 1, len(b[i]) - 1
        loss = loss + _move_mismatch(la[i, ea - k + 1:ea + 1], lb[i, eb - k + 1:eb + 1], ids)
      G += torch.autograd.grad(loss / len(chunk), gate)[0]
      nb += 1
    return G / nb

  C = pair_grad(same_pairs, last_k=True)
  D = pair_grad(diff_pairs, last_k=False)
  guard.__exit__()
  return {'R': R.detach().cpu(), 'C': C.detach().cpu(), 'D': D.detach().cpu()}
