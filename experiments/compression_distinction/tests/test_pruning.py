"""Sanity checks for pruning.py (wrapper over standardized_pruning.py) on a tiny GPT-2 (CPU, seconds).

  * none / sparsity 0 leave the model unchanged;
  * unstructured: every Q, K, V, c_proj, c_fc matrix hits round(s * n) zeros; wanda per output row;
  * channel: round(s * d_ff) channels zeroed per block (c_fc column + bias, c_proj row);
  * random: seed-dependent, device-independent generator.
Needs data/random-walks/ (tokenizer and training routes for calibration).

  python tests/test_pruning.py
"""
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pruning
import standardized_pruning as sp
from model import GPT2Model, SimpleTokenizer  # noqa: F401 -- SimpleTokenizer is needed to unpickle tokenizer.pt

tok = torch.load('data/random-walks/tokenizer.pt')
torch.manual_seed(0)
base = GPT2Model(tok, vocab_size=len(tok.word_to_id), n_embd=64, n_layer=2, n_head=4).eval()
seqs = pruning.load_calibration_sequences('random-walks', tok, 8, seed=0)
x = torch.tensor([seqs[0][:20]])
ref = base.model(x).logits
D_FF = 256

for method in ['none'] + pruning.SHARED_METHODS:
  for s in [0.0, 0.05, 0.25, 0.5, 0.9]:
    m = copy.deepcopy(base)
    r = pruning.prune_model(m, method, s, seed=0, num_calib=8)
    out = m.model(x).logits
    assert out.shape == ref.shape
    if s == 0 or method == 'none':
      assert torch.equal(out, ref), (method, s)
      continue
    st = sp.model_structure(m.model)
    if method in pruning.UNSTRUCTURED_METHODS:
      assert len(st.matrices) == 2 * 6          # q, k, v, attn.c_proj, c_fc, mlp.c_proj per block
      for mat in st.matrices:
        W = mat.W()
        assert int((W == 0).sum()) == round(s * W.numel()) or method == 'wanda', (method, s, mat.name)
        if method == 'wanda':
          assert ((W == 0).sum(1) == round(s * W.shape[1])).all(), (mat.name, s)
    else:
      for b in pruning.get_blocks(m):
        fc, proj = b.mlp.c_fc, b.mlp.c_proj
        assert fc.weight.shape[1] == D_FF                      # zeroed, not sliced
        dead = (fc.weight == 0).all(0)
        assert int(dead.sum()) == round(s * D_FF), (method, s)
        assert (fc.bias[dead] == 0).all() and (proj.weight[dead] == 0).all()
        assert (proj.weight[~dead] != 0).any(1).all()
    print(f"{method:14s} s={s:.2f} block={r['block_weights_removed']:.3f} "
          f"attn={r['attn_weights_removed']:.3f} mlp={r['mlp_weights_removed']:.3f}")

# random: same seed -> same mask, other seed -> other mask; masks independent of device (CPU generator)
for meth in ['random', 'ch-random']:
  a, b, c = (copy.deepcopy(base) for _ in range(3))
  for mm, sd in ((a, 0), (b, 0), (c, 1)):
    pruning.prune_model(mm, meth, 0.5, seed=sd)
  wa, wb, wc = (mm.model.transformer.h[0].mlp.c_fc.weight for mm in (a, b, c))
  assert torch.equal(wa, wb) and not torch.equal(wa, wc), meth
print('random / ch-random seeds ok')

assert pruning.SPARSITIES == [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 0.90]
print('ALL TESTS PASSED')
