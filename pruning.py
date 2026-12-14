"""One-shot pruning of the GPT-2 navigation model.

The pruning itself comes from `standardized_pruning.py`, the pruning library shared across our
project (conventions in `pruning_spec.md`). This file adapts it to the model and data here:
  * the library gets the Hugging Face model (`model.model` of the Lightning wrapper in model.py);
  * Wanda calibration uses 128 training routes (random seeks into train_sequences.txt, seed 0),
    with padding excluded; input norms come from one pass through the dense model.

Methods: random, magnitude, wanda (unstructured; every block weight matrix at the same sparsity)
and ch-random, ch-magnitude, ch-wanda (whole MLP channels, zeroed).
"""
import os
import random

import numpy as np
import torch

import standardized_pruning as sp

UNSTRUCTURED_METHODS = list(sp.UNSTRUCTURED_METHODS)       # random, magnitude, wanda
CHANNEL_METHODS = list(sp.CHANNEL_METHODS)                 # ch-random, ch-magnitude, ch-wanda
SHARED_METHODS = UNSTRUCTURED_METHODS + CHANNEL_METHODS
METHODS = ['none'] + SHARED_METHODS
SPARSITIES = list(sp.SPARSITIES)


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
# Calibration data (Wanda methods)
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


def prune_model(model, method, sparsity, seed=0, data='random-walks', num_calib=128, norms=None):
  """Prune `model` (Lightning wrapper) in place. Returns a report with the achieved sparsities.

  `norms` (from dense_input_norms) can be passed to reuse them across sparsities; otherwise they
  are computed here for the Wanda methods. `seed` only affects the random methods.
  """
  assert method in METHODS, method
  before = count_block_weights(model)
  extra = {}
  if method != 'none' and sparsity > 0:
    if method in sp.NEEDS_NORMS and norms is None:
      norms = dense_input_norms(model, data, num_calib)
    masks = sp.compute_masks(model.model, method, sparsity, norms=norms, seed=seed)
    sp.apply_masks(model.model, masks)
    rep = sp.sparsity_report(model.model)
    extra = {k: rep[k] for k in ('block_weight_sparsity', 'mlp_weight_sparsity', 'non_mlp_weight_sparsity')}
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
      **extra,
      'block_weights_original': before['attn'][1] + before['mlp'][1],
      'block_weights_remaining': after['attn'][0] + after['mlp'][0],
  }


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
