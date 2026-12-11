"""Pruning for the GPT-2 navigation models.

The shared methods come from the project's library, `standardized_pruning.py` (copied unchanged
from the `main` branch; conventions in `pruning_spec.md`). This file only adapts it to our model
and data:
  * the library gets the HF model (`model.model` of the Lightning wrapper);
  * Wanda calibration = 128 training routes (random seeks into train_sequences.txt, seed 0),
    padding excluded, norms from one pass through the dense model;
  * `scope` restricts unstructured pruning to the MLP or attention matrices (ablations), by keeping
    the library's masks only inside the scope.

Shared methods (`pruning_spec.md`): random, magnitude, wanda (per output row, dense-model
calibration), ch-random, ch-magnitude, ch-wanda (MLP channels, zeroed not sliced).
Old run names are accepted as aliases (LEGACY_NAMES).

Extras, not part of the shared spec: the targeted-pruning methods (taylor_/targeted_ neurons and
heads; see EXPERIMENTS.md "Targeted pruning").
"""
import os
import random

import numpy as np
import torch
import torch.nn as nn

import standardized_pruning as sp

UNSTRUCTURED_METHODS = list(sp.UNSTRUCTURED_METHODS)       # random, magnitude, wanda
CHANNEL_METHODS = list(sp.CHANNEL_METHODS)                 # ch-random, ch-magnitude, ch-wanda
SHARED_METHODS = UNSTRUCTURED_METHODS + CHANNEL_METHODS
SPARSITIES = list(sp.SPARSITIES)
# Names used before the switch to the shared library (same masks; see scripts/verify_standardized.py)
LEGACY_NAMES = {'wanda_output': 'wanda', 'channel_magnitude': 'ch-magnitude', 'channel_wanda': 'ch-wanda'}
# Targeted pruning (targeted.py, EXPERIMENTS.md "Targeted pruning"): sparsity = fraction of units
# (MLP neurons or attention heads) removed, ranked across the whole model. taylor_* = least important
# units (the matched baseline); targeted_* = the most harmful half of the 2x least important units.
# harm_* (2026-12-11): the k units with the largest B, no cost restriction (retraining repairs next-token);
# rand_*: k random units (CPU generator, `seed`), the size-matched control for harm_*.
NEURON_METHODS = ['taylor_neuron', 'targeted_neuron', 'harm_neuron', 'rand_neuron']
HEAD_METHODS = ['taylor_head', 'targeted_head', 'harm_head', 'rand_head']
TARGETED_METHODS = NEURON_METHODS + HEAD_METHODS
MASKED_METHODS = SHARED_METHODS + HEAD_METHODS     # zeroed weights; retraining keeps them with masks
METHODS = ['none'] + SHARED_METHODS + TARGETED_METHODS
TARGETED_SCORES = 'results/targeted/scores.pt'


def canonical(method):
  return LEGACY_NAMES.get(method, method)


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


def calibration_batches(model, calib_sequences, batch_size=16):
  """Padded {input_ids, attention_mask} batches on the model's device, for sp.input_norms."""
  from model import collate_fn
  out = []
  for i in range(0, len(calib_sequences), batch_size):
    b = collate_fn([{'input_ids': s, 'attention_mask': [1] * len(s), 'labels': s}
                    for s in calib_sequences[i:i + batch_size]])
    out.append({'input_ids': b['input_ids'].to(model.device),
                'attention_mask': b['attention_mask'].to(model.device)})
  return out


def dense_input_norms(model, data='random-walks', num_calib=128):
  """Library input norms (||X_j||_2 per block linear input) from the dense model."""
  seqs = load_calibration_sequences(data, model.tokenizer, num_calib, seed=0)
  return sp.input_norms(model.model, calibration_batches(model, seqs))


# ----------------------------------------------------------------------------------------------
# Targeted pruning (extras)
# ----------------------------------------------------------------------------------------------

@torch.no_grad()
def prune_neurons_global(model, order, shape):
  """Remove the MLP neurons with flat indices `order` over `shape` = [n_layer, intermediate]
  (at least one neuron is kept per layer). Physically shrinks the MLPs."""
  L, I = shape
  n_rm = len(order)
  remove = torch.zeros(L * I, dtype=torch.bool)
  remove[order] = True
  remove = remove.view(L, I)
  for i, block in enumerate(get_blocks(model)):
    keep = torch.nonzero(~remove[i]).flatten()
    if len(keep) == 0:
      keep = torch.zeros(1, dtype=torch.long)
    if len(keep) == I:
      continue
    keep = keep.to(block.mlp.c_fc.weight.device)
    mlp = block.mlp
    mlp.c_fc.weight = nn.Parameter(mlp.c_fc.weight.data[:, keep].contiguous())
    mlp.c_fc.bias = nn.Parameter(mlp.c_fc.bias.data[keep].contiguous())
    mlp.c_fc.nf = len(keep)
    mlp.c_proj.weight = nn.Parameter(mlp.c_proj.weight.data[keep, :].contiguous())
  return {'neurons_removed': int(n_rm), 'neurons_total': L * I,
          'neurons_removed_per_layer': remove.sum(1).tolist()}


@torch.no_grad()
def prune_heads(model, order, shape):
  """Zero the attention heads with flat indices `order` over `shape` = [n_layer, n_head]: each
  head's Q, K, V columns (and biases) of c_attn and its rows of c_proj."""
  L, H = shape
  n_rm = len(order)
  for idx in order.tolist():
    li, h = divmod(idx, H)
    attn = get_blocks(model)[li].attn
    d = attn.c_proj.weight.shape[0]
    hd = d // H
    for off in (0, d, 2 * d):                    # Q, K, V blocks of the fused c_attn
      attn.c_attn.weight[:, off + h * hd: off + (h + 1) * hd] = 0
      attn.c_attn.bias[off + h * hd: off + (h + 1) * hd] = 0
    attn.c_proj.weight[h * hd:(h + 1) * hd, :] = 0
  removed = torch.zeros(L * H, dtype=torch.bool)
  removed[order] = True
  return {'heads_removed': int(n_rm), 'heads_total': L * H,
          'heads_removed_per_layer': removed.view(L, H).sum(1).tolist()}


def targeted_removal(method, frac, path=None, seed=0):
  """Flat indices (over [n_layer, n_units]) of the units to remove, and the [n_layer, n_units] shape.

  Baseline (taylor_*): the k = round(frac * total) units with the lowest importance R.
  Targeted (targeted_*), "cheap pool": take the 2k units with the lowest R, then remove the k of
  them with the largest benefit B (removal most reduces the bad behavior). Targeted pruning thus
  only ever removes units the baseline also considers cheap; it differs only in which cheap units go.
  Harm (harm_*): the k units with the largest B, whatever their R.
  Random (rand_*): k units drawn uniformly at random (CPU generator seeded with `seed`).
  (A first design, S = z(R) - z(B), was dropped before any evaluation: the heavy-tailed B term
  dominated and it removed units more important than average. See EXPERIMENTS.md, step 1.)
  """
  sc = torch.load(path or TARGETED_SCORES)
  if method in NEURON_METHODS:
    R, B = sc['neuron']['R'], sc['neuron']['B']
  else:
    C, D = sc['head']['C'], sc['head']['D']
    R, B = sc['head']['R'], C / C.abs().mean() - D / D.abs().mean()
  k = int(round(frac * R.numel()))
  order = torch.argsort(R.flatten())
  if method.startswith('taylor'):
    return order[:k], R.shape
  if method.startswith('harm'):
    return torch.argsort(B.flatten(), descending=True, stable=True)[:k], R.shape
  if method.startswith('rand'):
    return torch.randperm(R.numel(), generator=torch.Generator().manual_seed(seed))[:k], R.shape
  pool = order[:min(2 * k, R.numel())]
  return pool[torch.argsort(B.flatten()[pool], descending=True)[:k]], R.shape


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


def prune_model(model, method, sparsity, seed=0, data='random-walks', num_calib=128, scope='all',
                norms=None):
  """Prune `model` (Lightning wrapper) in place. Returns a report with achieved sparsities.

  Shared methods go through standardized_pruning.compute_masks / apply_masks. `norms` (from
  dense_input_norms) can be passed to reuse them across sparsities; otherwise they are computed here.

  scope='all': prune every block matrix (the shared condition).
  scope='mlp' / 'attn': unstructured methods only; masks outside the scope are reset to keep-all
  (MLP-only / attention-only ablations). Channel methods act on MLP neurons, so scope does not apply.
  """
  method = canonical(method)
  assert method in METHODS, method
  assert scope in ('all', 'mlp', 'attn'), scope
  assert scope == 'all' or method in UNSTRUCTURED_METHODS, 'scope=mlp/attn is only for unstructured methods'
  before = count_block_weights(model)
  extra = {}
  if method != 'none' and sparsity > 0:
    if method in SHARED_METHODS:
      if method in sp.NEEDS_NORMS and norms is None:
        norms = dense_input_norms(model, data, num_calib)
      masks = sp.compute_masks(model.model, method, sparsity, norms=norms, seed=seed)
      if scope != 'all':
        keep = '.mlp.' if scope == 'mlp' else '.attn.'
        masks = {k: (v if keep in k else torch.ones_like(v)) for k, v in masks.items()}
      sp.apply_masks(model.model, masks)
      rep = sp.sparsity_report(model.model)
      extra = {k: rep[k] for k in ('block_weight_sparsity', 'mlp_weight_sparsity', 'non_mlp_weight_sparsity')}
      extra['pruning_library'] = 'standardized_pruning.py'
    elif method in NEURON_METHODS:
      extra = prune_neurons_global(model, *targeted_removal(method, sparsity, seed=seed))
    else:
      extra = prune_heads(model, *targeted_removal(method, sparsity, seed=seed))
  after = count_block_weights(model)

  def frac_removed(groups):
    orig = sum(before[g][1] for g in groups)
    kept = sum(after[g][0] for g in groups)
    return 1.0 - kept / orig

  return {
      'method': method, 'nominal_sparsity': sparsity, 'seed': seed, 'scope': scope,
      'block_weights_removed': frac_removed(['attn', 'mlp']),
      'attn_weights_removed': frac_removed(['attn']),
      'mlp_weights_removed': frac_removed(['mlp']),
      **extra,
      'block_weights_original': before['attn'][1] + before['mlp'][1],
      'block_weights_remaining': after['attn'][0] + after['mlp'][0],
  }


@torch.no_grad()
def load_pruned_state_dict(model, sd):
  """Load a fine-tuned state dict into a model pruned with prune_model (same method and sparsity).

  Checkpoints written before the switch to the shared library sliced removed MLP channels out
  (c_fc [in, kept], c_fc.bias [kept], c_proj [kept, out]); now they are zeroed in full-size
  matrices. Sliced tensors are scattered back into the kept channels, which are the nonzero
  columns of the pruned model's c_fc.
  """
  own = model.state_dict()
  fixed = {}
  for k, v in sd.items():
    v = v.to(own[k].dtype)
    if v.shape != own[k].shape:
      layer = k.rsplit('.mlp.', 1)[0] + '.mlp.'
      kept = torch.nonzero(own[layer + 'c_fc.weight'].abs().sum(0)).flatten().to(v.device)
      assert len(kept) == (v.shape[1] if k.endswith('c_fc.weight') else v.shape[0]), k
      full = torch.zeros(own[k].shape, dtype=v.dtype, device=v.device)
      if k.endswith('c_fc.weight'):
        full[:, kept] = v
      else:                                    # c_fc.bias [kept] or c_proj.weight [kept, out]
        full[kept] = v
      v = full
    fixed[k] = v
  model.load_state_dict(fixed)


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
