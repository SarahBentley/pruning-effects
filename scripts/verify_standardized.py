"""Compare our original pruning code (pruning.py before the switch, kept here as `legacy`) with the
shared library (standardized_pruning.py) on the real random-walks model.

For magnitude, wanda (per output row), ch-magnitude and ch-wanda at 25/50/75/90%, counts how many
prune/keep decisions differ. Writes results/standardization_check.json.

  python scripts/verify_standardized.py
"""
import copy
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import standardized_pruning as sp
import utils
from model import SimpleTokenizer, collate_fn  # noqa: F401 -- SimpleTokenizer unpickles tokenizer.pt
import legacy_pruning as legacy  # scripts/ is on sys.path (script dir)

OUT = 'results/standardization_check.json'
SPARSITIES = [0.25, 0.5, 0.75, 0.9]
PAIRS = [('magnitude', 'magnitude'), ('wanda_output', 'wanda'),
         ('channel_magnitude', 'ch-magnitude'), ('channel_wanda', 'ch-wanda')]

model = utils.load_model('random-walks')
model.eval()
hf = model.model
calib_seqs = legacy.load_calibration_sequences('random-walks', model.tokenizer, 128, seed=0)
calib = []
for i in range(0, len(calib_seqs), 16):
  b = collate_fn([{'input_ids': s, 'attention_mask': [1] * len(s), 'labels': s} for s in calib_seqs[i:i + 16]])
  calib.append({'input_ids': b['input_ids'].to(model.device), 'attention_mask': b['attention_mask'].to(model.device)})
lib_norms = sp.input_norms(hf, calib)
leg_sq = legacy.collect_input_norms(model, calib_seqs)

# Norm agreement (ours: fp32 sums; library: fp64 sums)
rel = max(float(((leg_sq[k.replace('transformer.', '')].sqrt() - v).abs() / v.clamp_min(1e-6)).max())
          for k, v in lib_norms.items())
res = {'max_rel_norm_diff': rel, 'checks': []}
print('max relative norm difference', rel, flush=True)

weight_names = [n for n, _ in hf.named_parameters() if n.startswith('transformer.h.') and n.endswith('.weight')
                and ('attn.c_' in n or 'mlp.c_' in n)]
for ours, lib in PAIRS:
  for s in SPARSITIES:
    lm = sp.compute_masks(hf, lib, s, norms=lib_norms, seed=0)
    if ours.startswith('channel'):
      sc = legacy.channel_scores(model, ours, leg_sq)
      n_diff, n_tot = 0, 0
      for i, block in enumerate(legacy.get_blocks(model)):
        d_ff = block.mlp.c_fc.weight.shape[1]
        keep = torch.zeros(d_ff, dtype=torch.bool)
        keep[torch.topk(sc[i], int(round(d_ff * (1 - s)))).indices.cpu()] = True
        lib_keep = lm[f'transformer.h.{i}.mlp.c_fc.weight'].any(0).cpu()     # Conv1D [in, out]: column per channel
        n_diff += int((keep != lib_keep).sum())
        n_tot += d_ff
      unit = 'channels'
    else:
      m2 = copy.deepcopy(model)
      legacy.prune_unstructured(m2, ours, s, seed=0, sq_norms=leg_sq)
      p2 = dict(m2.model.named_parameters())
      p0 = dict(hf.named_parameters())
      n_diff, n_tot = 0, 0
      for n in weight_names:
        ours_keep = (p2[n] != 0) | (p0[n] == 0)
        lib_keep = lm[n] | (p0[n] == 0)
        n_diff += int((ours_keep != lib_keep).sum())
        n_tot += p0[n].numel()
      del m2, p2
      torch.cuda.empty_cache()
      unit = 'weights'
    r = {'ours': ours, 'library': lib, 'sparsity': s, 'unit': unit, 'n_differ': n_diff, 'n_total': n_tot,
         'frac_differ': n_diff / n_tot}
    print(r, flush=True)
    res['checks'].append(r)
    json.dump(res, open(OUT, 'w'), indent=1)
print('DONE')
