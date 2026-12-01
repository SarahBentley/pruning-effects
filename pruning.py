"""One-shot pruning methods for the GPT-2 navigation models.

Adapted from lab2_pruning (1).ipynb (written for Gemma's gate/up/down_proj) to GPT-2, whose linear
layers are transformers' Conv1D: y = x @ W + b with W stored as [in_features, out_features].

Scope (see EXPERIMENTS.md):
  * unstructured methods prune every linear layer in the transformer blocks
    (attn.c_attn split into Q/K/V, attn.c_proj, mlp.c_fc, mlp.c_proj); embeddings, LM head,
    LayerNorms and biases are untouched.
  * channel methods remove MLP hidden neurons (c_fc columns + bias, c_proj rows).
"""
import os
import random

import numpy as np
import torch
import torch.nn as nn

UNSTRUCTURED_METHODS = ['random', 'magnitude', 'wanda_matrix', 'wanda_output']
CHANNEL_METHODS = ['channel_magnitude', 'channel_wanda']
METHODS = ['none'] + UNSTRUCTURED_METHODS + CHANNEL_METHODS


def get_blocks(model):
  """`model` is the Lightning GPT2Model wrapper from model.py."""
  return model.model.transformer.h


def block_linear_layers(model):
  """Yield (name, Conv1D) for every linear layer inside the transformer blocks."""
  for i, block in enumerate(get_blocks(model)):
    yield f'h.{i}.attn.c_attn', block.attn.c_attn
    yield f'h.{i}.attn.c_proj', block.attn.c_proj
    yield f'h.{i}.mlp.c_fc', block.mlp.c_fc
    yield f'h.{i}.mlp.c_proj', block.mlp.c_proj


def _weight_groups(name, weight):
  """Split a weight into the matrices that are pruned independently.

  c_attn fuses Q, K, V along the output dim; treat them as three matrices (as for Llama q/k/v_proj).
  Returns views into `weight`.
  """
  if name.endswith('attn.c_attn'):
    return list(weight.data.chunk(3, dim=1))
  return [weight.data]


# ----------------------------------------------------------------------------------------------
# Calibration data and activation statistics (for Wanda variants)
# ----------------------------------------------------------------------------------------------

def load_calibration_sequences(data, tokenizer, num_sequences=128, seed=0):
  """Sample `num_sequences` lines uniformly from train_sequences.txt (14.5 GB) via random seeks,
  without reading the whole file. Returns a list of token-id lists."""
  path = f'data/{data}/train_sequences.txt'
  size = os.path.getsize(path)
  rs = np.random.RandomState(seed)
  sequences = []
  with open(path, 'rb') as f:
    while len(sequences) < num_sequences:
      f.seek(int(rs.randint(0, size)))
      f.readline()  # discard the partial line we landed in
      line = f.readline().decode().strip()
      if line:
        sequences.append(tokenizer.encode(line))
  return sequences


@torch.no_grad()
def collect_input_norms(model, calib_sequences, batch_size=16):
  """Return {layer_name: sum over non-pad tokens of x_j^2}, shape [in_features], for every block
  linear layer. (Wanda's ||X_j||_2 is the sqrt of this.)"""
  from model import collate_fn
  model.eval()
  sq_norms = {}
  state = {'mask': None}
  hooks = []

  def make_hook(name):
    def hook(module, args, output):
      x = args[0].detach().float()                       # [B, T, in]
      m = state['mask'].to(x.dtype).unsqueeze(-1)         # [B, T, 1]
      s = (x.pow(2) * m).sum(dim=(0, 1))
      sq_norms[name] = sq_norms.get(name, 0) + s
    return hook

  for name, layer in block_linear_layers(model):
    hooks.append(layer.register_forward_hook(make_hook(name)))
  try:
    for i in range(0, len(calib_sequences), batch_size):
      batch = collate_fn([{'input_ids': s, 'attention_mask': [1] * len(s), 'labels': s}
                          for s in calib_sequences[i:i + batch_size]])
      input_ids = batch['input_ids'].to(model.device)
      mask = batch['attention_mask'].to(model.device)
      state['mask'] = mask
      model.model(input_ids, attention_mask=mask)
  finally:
    for h in hooks:
      h.remove()
  return sq_norms


# ----------------------------------------------------------------------------------------------
# Unstructured pruning
# ----------------------------------------------------------------------------------------------

def _prune_lowest(weight_view, scores, sparsity, per_output):
  """Zero the lowest-scoring weights of `weight_view` ([in, out]) in place.

  per_output=False: one cut over the whole matrix, exactly round(s * numel) weights.
  per_output=True : each output neuron (column) loses exactly round(s * in_features) inputs.
  """
  if sparsity <= 0:
    return
  # weight_view may be a non-contiguous chunk of c_attn, so build a contiguous mask and multiply.
  mask = torch.ones(scores.shape, dtype=weight_view.dtype, device=weight_view.device)
  if per_output:
    k = int(round(sparsity * scores.shape[0]))
    if k == 0:
      return
    idx = torch.topk(scores, k, dim=0, largest=False).indices    # [k, out]
    mask.scatter_(0, idx, 0.0)
  else:
    k = int(round(sparsity * scores.numel()))
    if k == 0:
      return
    idx = torch.topk(scores.flatten(), k, largest=False).indices
    mask.view(-1)[idx] = 0.0
  weight_view.mul_(mask)


@torch.no_grad()
def prune_unstructured(model, method, sparsity, seed=0, sq_norms=None):
  gen = None
  if method == 'random':
    gen = torch.Generator(device=model.device).manual_seed(seed)
  for name, layer in block_linear_layers(model):
    W = layer.weight
    if method in ('wanda_matrix', 'wanda_output'):
      x_norm = torch.sqrt(sq_norms[name].clamp_min(1e-12)).to(W.device)    # [in]
    for view in _weight_groups(name, W):
      if method == 'random':
        scores = torch.rand(view.shape, generator=gen, device=view.device)
      elif method == 'magnitude':
        scores = view.abs().float()
      else:  # wanda: |W_ij| * ||X_i||, input dim is dim 0 for Conv1D
        scores = view.abs().float() * x_norm.unsqueeze(1)
      _prune_lowest(view, scores, sparsity, per_output=(method == 'wanda_output'))


# ----------------------------------------------------------------------------------------------
# Channel (structured) pruning of MLP hidden neurons
# ----------------------------------------------------------------------------------------------

@torch.no_grad()
def channel_scores(model, method, sq_norms=None):
  """One score per MLP hidden neuron per layer: {layer_idx: [intermediate]}."""
  scores = {}
  for i, block in enumerate(get_blocks(model)):
    out_w = block.mlp.c_proj.weight.detach().float()          # [intermediate, d_model]
    s = torch.linalg.vector_norm(out_w, dim=1)                 # ||outgoing weights of neuron j||
    if method == 'channel_wanda':
      x_norm = torch.sqrt(sq_norms[f'h.{i}.mlp.c_proj'].clamp_min(1e-12)).to(s.device)
      s = s * x_norm
    scores[i] = s
  return scores


@torch.no_grad()
def prune_channels(model, scores, sparsity):
  for i, block in enumerate(get_blocks(model)):
    mlp = block.mlp
    n = mlp.c_fc.weight.shape[1]
    n_keep = int(round(n * (1.0 - sparsity)))
    if n_keep >= n:
      continue
    keep = torch.topk(scores[i], n_keep).indices.sort().values
    mlp.c_fc.weight = nn.Parameter(mlp.c_fc.weight.data[:, keep].contiguous())
    mlp.c_fc.bias = nn.Parameter(mlp.c_fc.bias.data[keep].contiguous())
    mlp.c_fc.nf = n_keep
    mlp.c_proj.weight = nn.Parameter(mlp.c_proj.weight.data[keep, :].contiguous())


# ----------------------------------------------------------------------------------------------
# Accounting and entry point
# ----------------------------------------------------------------------------------------------

def count_block_weights(model):
  """{group: (num_nonzero, num_elements)} for attn / mlp block linear weights."""
  counts = {'attn': [0, 0], 'mlp': [0, 0]}
  for name, layer in block_linear_layers(model):
    group = 'attn' if '.attn.' in name else 'mlp'
    counts[group][0] += int(layer.weight.count_nonzero())
    counts[group][1] += layer.weight.numel()
  return counts


def prune_model(model, method, sparsity, seed=0, data='random-walks', num_calib=128):
  """Prune `model` in place. Returns a report with achieved sparsities."""
  assert method in METHODS, method
  before = count_block_weights(model)
  if method != 'none' and sparsity > 0:
    sq_norms = None
    if method in ('wanda_matrix', 'wanda_output', 'channel_wanda'):
      calib = load_calibration_sequences(data, model.tokenizer, num_calib, seed=0)
      sq_norms = collect_input_norms(model, calib)
    if method in UNSTRUCTURED_METHODS:
      prune_unstructured(model, method, sparsity, seed=seed, sq_norms=sq_norms)
    else:
      prune_channels(model, channel_scores(model, method, sq_norms), sparsity)
  after = count_block_weights(model)

  def frac_removed(groups):
    orig = sum(before[g][1] for g in groups)
    kept = sum(after[g][0] for g in groups)
    return 1.0 - kept / orig

  return {
      'method': method, 'nominal_sparsity': sparsity, 'seed': seed,
      'block_weights_removed': frac_removed(['attn', 'mlp']),
      'attn_weights_removed': frac_removed(['attn']),
      'mlp_weights_removed': frac_removed(['mlp']),
      'block_weights_original': before['attn'][1] + before['mlp'][1],
      'block_weights_remaining': after['attn'][0] + after['mlp'][0],
  }


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
