"""Sanity checks for pruning.py on a tiny GPT-2 (CPU, seconds)."""
import copy, sys, torch
sys.path.insert(0, '.')
import pruning
from model import GPT2Model, SimpleTokenizer  # SimpleTokenizer must be in __main__ to unpickle tokenizer.pt

tok = torch.load('data/random-walks/tokenizer.pt')
torch.manual_seed(0)
base = GPT2Model(tok, vocab_size=len(tok.word_to_id), n_embd=64, n_layer=2, n_head=4).eval()
seqs = pruning.load_calibration_sequences('random-walks', tok, 8, seed=0)
x = torch.tensor([seqs[0][:20]])
ref = base.model(x).logits

for method in pruning.METHODS:
  for s in [0.0, 0.25, 0.5, 0.9]:
    m = copy.deepcopy(base)
    r = pruning.prune_model(m, method, s, seed=0, num_calib=8)
    out = m.model(x).logits
    assert out.shape == ref.shape
    if s == 0 or method == 'none':
      assert torch.equal(out, ref), (method, s)
      continue
    if method in pruning.UNSTRUCTURED_METHODS:
      # every independently-pruned matrix hits the target exactly (up to rounding)
      for name, layer in pruning.block_linear_layers(m):
        for v in pruning._weight_groups(name, layer.weight):
          frac = 1 - v.count_nonzero().item() / v.numel()
          assert abs(frac - s) <= 1.0 / v.shape[0], (method, s, name, frac)
          if method == 'wanda_output':
            per_col = (v == 0).sum(0)
            assert (per_col == round(s * v.shape[0])).all(), (name, per_col.unique())
    else:
      for b in pruning.get_blocks(m):
        assert b.mlp.c_fc.weight.shape[1] == round(256 * (1 - s)) == b.mlp.c_proj.weight.shape[0]
    print(f"{method:18s} s={s:.2f} block_removed={r['block_weights_removed']:.3f} "
          f"attn={r['attn_weights_removed']:.3f} mlp={r['mlp_weights_removed']:.3f}")

# random pruning: different seeds -> different masks, same seed -> same mask
a, b, c = (copy.deepcopy(base) for _ in range(3))
pruning.prune_model(a, 'random', 0.5, seed=0); pruning.prune_model(b, 'random', 0.5, seed=0); pruning.prune_model(c, 'random', 0.5, seed=1)
wa, wb, wc = (mm.model.transformer.h[0].mlp.c_fc.weight for mm in (a, b, c))
assert torch.equal(wa, wb) and not torch.equal(wa, wc)
# wanda variants differ from magnitude and from each other
w = {}
for meth in ['magnitude', 'wanda_matrix', 'wanda_output']:
  mm = copy.deepcopy(base); pruning.prune_model(mm, meth, 0.5, num_calib=8)
  w[meth] = (mm.model.transformer.h[1].mlp.c_proj.weight != 0)
assert not torch.equal(w['magnitude'], w['wanda_matrix']) and not torch.equal(w['wanda_matrix'], w['wanda_output'])
print('ALL TESTS PASSED')

# scope='mlp': only MLP weights pruned, attention untouched, MLP at target sparsity
for meth in ['magnitude', 'wanda_output']:
  for s in [0.25, 0.5, 0.9]:
    mm = copy.deepcopy(base)
    r = pruning.prune_model(mm, meth, s, num_calib=8, scope='mlp')
    assert r['attn_weights_removed'] == 0.0, r
    assert abs(r['mlp_weights_removed'] - s) <= 0.02, r
    assert abs(r['block_weights_removed'] - s * 2 / 3) <= 0.02, r
print('MLP-SCOPE TESTS PASSED')
