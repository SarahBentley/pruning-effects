"""Tests for standardized_pruning.py on tiny models (CPU, a few seconds).

    pytest test_standardized_pruning.py
"""
import copy
import os
import sys

import pytest
import torch
import torch.nn as nn

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]  # works next to the library or in tests/
import standardized_pruning as sp  # noqa: E402

transformers = pytest.importorskip("transformers")

SPARSITIES = sp.SPARSITIES
VOCAB = 50


# ------------------------------------------------------------------------- tiny models

class _NanoAttn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.c_attn, self.c_proj, self.h = nn.Linear(d, 3 * d), nn.Linear(d, d), h

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, self.h, d // self.h).transpose(1, 2) for t in self.c_attn(x).split(d, 2))
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).reshape(B, T, d))


class _NanoMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c_fc, self.c_proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        return self.c_proj(nn.functional.gelu(self.c_fc(x)))


class _NanoBlock(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.attn, self.ln2, self.mlp = nn.LayerNorm(d), _NanoAttn(d, h), nn.LayerNorm(d), _NanoMLP(d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class NanoGPT(nn.Module):
    """nanoGPT-style model as in the peter-ib-probe branch: nn.Linear with fused c_attn."""

    def __init__(self, d=32, h=4, n_layer=2):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, d)
        self.blocks = nn.ModuleList(_NanoBlock(d, h) for _ in range(n_layer))
        self.ln_f, self.output_head = nn.LayerNorm(d), nn.Linear(d, VOCAB, bias=False)

    def forward(self, x):
        x = self.embedding(x)
        for b in self.blocks:
            x = b(x)
        return self.output_head(self.ln_f(x))


def make(arch):
    torch.manual_seed(0)
    if arch == "gpt2":  # HF Conv1D, fused c_attn
        cfg = transformers.GPT2Config(vocab_size=VOCAB, n_embd=32, n_layer=2, n_head=4, n_positions=64)
        return transformers.GPT2LMHeadModel(cfg).eval()
    if arch == "qwen3":  # separate q/k/v with GQA, gated MLP
        cfg = transformers.Qwen3Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                       max_position_embeddings=64)
        return transformers.Qwen3ForCausalLM(cfg).eval()
    if arch in ("dinov3", "dinov3-gated"):
        cfg = transformers.DINOv3ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                           intermediate_size=64, image_size=32, patch_size=16,
                                           num_register_tokens=2, use_gated_mlp=arch.endswith("gated"))
        return transformers.DINOv3ViTModel(cfg).eval()
    if arch == "nanogpt":
        return NanoGPT().eval()
    raise ValueError(arch)


def calib(arch, n=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    if arch.startswith("dinov3"):
        return [{"pixel_values": torch.randn(2, 3, 32, 32, generator=g)} for _ in range(n)]
    ids = [torch.randint(0, VOCAB, (2, 12), generator=g) for _ in range(n)]
    if arch == "nanogpt":
        return ids
    return [{"input_ids": x} for x in ids]


def out(model, arch):
    b = calib(arch, 1, seed=99)[0]
    with torch.no_grad():
        r = sp._call(model, b)
    return r if torch.is_tensor(r) else (r.logits if hasattr(r, "logits") else r.last_hidden_state)


ARCHES = ["gpt2", "qwen3", "dinov3", "dinov3-gated", "nanogpt"]
N_MATRICES = {"gpt2": 2 * 6, "qwen3": 2 * 7, "dinov3": 2 * 6, "dinov3-gated": 2 * 7, "nanogpt": 2 * 6}


# ------------------------------------------------------------------------- structure

@pytest.mark.parametrize("arch", ARCHES)
def test_structure(arch):
    st = sp.model_structure(make(arch))
    assert len(st.matrices) == N_MATRICES[arch]          # Q, K, V always separate
    assert len(st.mlps) == 2
    names = " ".join(m.name for m in st.matrices)
    assert "lm_head" not in names and "output_head" not in names and "embed" not in names


def test_recurrent_refused():
    m = nn.Sequential(nn.Embedding(5, 4), nn.LSTM(4, 4))
    with pytest.raises(NotImplementedError):
        sp.model_structure(m)


# ------------------------------------------------------------------------- unstructured

@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("method", ["random", "magnitude", "wanda"])
def test_unstructured_exact_sparsity(arch, method):
    base = make(arch)
    norms = sp.input_norms(base, calib(arch))
    for s in SPARSITIES:
        m = copy.deepcopy(base)
        masks = sp.prune(m, method, s, norms=norms)
        for mat in sp.model_structure(m).matrices:
            W, keep = mat.W(), mat.view(masks[mat.param_name])
            if method == "wanda":
                assert ((~keep).sum(1) == sp.n_to_prune(W.shape[1], s)).all(), mat.name
            else:
                assert int((~keep).sum()) == sp.n_to_prune(W.numel(), s), mat.name
            assert (W[~keep] == 0).all()
        assert abs(sp.sparsity_report(m)["block_weight_sparsity"] - s) < 0.02


@pytest.mark.parametrize("arch", ARCHES)
def test_none_and_zero_sparsity_leave_model_unchanged(arch):
    base = make(arch)
    ref = out(base, arch)
    for method, s in [("none", 0.5), ("magnitude", 0.0), ("ch-magnitude", 0.0)]:
        m = copy.deepcopy(base)
        sp.prune(m, method, s)
        assert torch.equal(out(m, arch), ref)


@pytest.mark.parametrize("arch", ["gpt2", "qwen3"])
def test_full_sparsity_zeroes_every_block_matrix(arch):
    m = make(arch)
    sp.prune(m, "magnitude", 1.0)
    assert sp.sparsity_report(m)["block_weight_sparsity"] == 1.0


def test_random_seeds():
    base = make("qwen3")
    a, b, c = (sp.compute_masks(base, "random", 0.5, seed=s) for s in (0, 0, 1))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


@pytest.mark.parametrize("method", ["magnitude", "wanda", "ch-magnitude", "ch-wanda"])
def test_masks_nested_across_sparsities(method):
    """Scores depend only on the dense model, so higher sparsity removes a superset."""
    base = make("qwen3")
    norms = sp.input_norms(base, calib("qwen3"))
    prev = None
    for s in SPARSITIES:
        cur = sp.compute_masks(base, method, s, norms=norms)
        if prev is not None:
            assert all((cur[k] <= prev[k]).all() for k in cur)
        prev = cur


def test_wanda_differs_from_magnitude():
    base = make("gpt2")
    norms = sp.input_norms(base, calib("gpt2"))
    w = sp.compute_masks(base, "wanda", 0.5, norms=norms)
    m = sp.compute_masks(base, "magnitude", 0.5)
    assert any(not torch.equal(w[k], m[k]) for k in w)


# ------------------------------------------------------------------------- calibration

def test_norms_refuse_pruned_model():
    m = make("qwen3")
    sp.prune(m, "magnitude", 0.5)
    with pytest.raises(ValueError):
        sp.input_norms(m, calib("qwen3"))


def test_padding_excluded_from_norms():
    """Right-padding a causal LM's batch must not change the norms."""
    m = make("gpt2")
    g = torch.Generator().manual_seed(0)
    a, b = torch.randint(0, VOCAB, (1, 10), generator=g), torch.randint(0, VOCAB, (1, 6), generator=g)
    unpadded = sp.input_norms(m, [{"input_ids": a}, {"input_ids": b}])
    ids = torch.cat([a, torch.cat([b, torch.zeros(1, 4, dtype=torch.long)], 1)])
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0
    padded = sp.input_norms(m, [{"input_ids": ids, "attention_mask": mask}])
    for k in unpadded:
        torch.testing.assert_close(padded[k], unpadded[k], rtol=1e-4, atol=1e-5)


def test_norms_from_calib_equal_precomputed():
    base = make("qwen3")
    c = calib("qwen3")
    a = sp.compute_masks(base, "wanda", 0.5, calib=c)
    b = sp.compute_masks(base, "wanda", 0.5, norms=sp.input_norms(base, c))
    assert all(torch.equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------- channels

@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("method", ["ch-random", "ch-magnitude", "ch-wanda"])
def test_channels(arch, method):
    base = make(arch)
    norms = sp.input_norms(base, calib(arch))
    st = sp.model_structure(base)
    for s in SPARSITIES:
        m = copy.deepcopy(base)
        sp.prune(m, method, s, norms=norms)
        mst = sp.model_structure(m)
        for mlp in mst.mlps:
            W_out = sp._oi_view(mlp.out[1])(mlp.out[1].weight)
            dead = (W_out == 0).all(0)
            assert int(dead.sum()) == sp.n_to_prune(W_out.shape[1], s)
            for _, lin in mlp.ins:
                W_in = sp._oi_view(lin)(lin.weight)
                assert torch.equal((W_in == 0).all(1), dead)          # same channels in and out
                if lin.bias is not None:
                    assert (lin.bias[dead] == 0).all()
        for a, b in zip(st.matrices, mst.matrices):                     # attention untouched
            if not a.is_mlp:
                assert torch.equal(a.W(), b.W())


def test_ch_wanda_is_ch_magnitude_times_norm():
    base = make("qwen3")
    ones = {k: torch.ones_like(v) for k, v in sp.input_norms(base, calib("qwen3")).items()}
    a = sp.compute_masks(base, "ch-wanda", 0.5, norms=ones)
    b = sp.compute_masks(base, "ch-magnitude", 0.5)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_zeroed_channels_equal_deleted_channels():
    """Zeroing a channel's weights gives the same outputs as slicing it out of the model."""
    base = make("gpt2")
    ref_model = copy.deepcopy(base)
    sp.prune(base, "ch-magnitude", 0.5)
    for blk, rblk in zip(base.transformer.h, ref_model.transformer.h):
        keep = ~(blk.mlp.c_proj.weight == 0).all(1)                    # Conv1D c_proj is [d_ff, d]
        fc, pr = rblk.mlp.c_fc, rblk.mlp.c_proj
        fc.weight = nn.Parameter(fc.weight.data[:, keep].clone())
        fc.bias = nn.Parameter(fc.bias.data[keep].clone())
        fc.nf = int(keep.sum())
        pr.weight = nn.Parameter(pr.weight.data[keep, :].clone())
    torch.testing.assert_close(out(base, "gpt2"), out(ref_model, "gpt2"))


def test_channel_report_counts_only_mlp():
    m = make("qwen3")
    sp.prune(m, "ch-magnitude", 0.5)
    r = sp.sparsity_report(m)
    assert r["non_mlp_weight_sparsity"] == 0.0
    assert r["mlp_weight_sparsity"] == pytest.approx(0.5)
    assert r["block_weight_sparsity"] == pytest.approx(0.5 * r["mlp_weights"] / r["block_weights"])


def test_masks_reapply_after_training_step():
    m = make("nanogpt")
    masks = sp.prune(m, "wanda", 0.5, calib=calib("nanogpt"))
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    x = calib("nanogpt", 1)[0]
    m(x).sum().backward()
    opt.step()
    assert sp.sparsity_report(m)["block_weight_sparsity"] < 0.5
    sp.apply_masks(m, masks)
    assert sp.sparsity_report(m)["block_weight_sparsity"] == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("arch", ["gpt2", "qwen3", "dinov3-gated"])
@pytest.mark.parametrize("method", ["random", "magnitude", "wanda", "ch-random", "ch-magnitude", "ch-wanda"])
def test_streaming_prune_matches_masks(arch, method):
    """prune(..., return_masks=False) zeroes exactly what compute_masks says."""
    base = make(arch)
    norms = sp.input_norms(base, calib(arch))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    assert sp.prune(a, method, 0.5, norms=norms, seed=3, return_masks=False) is None
    sp.apply_masks(b, sp.compute_masks(base, method, 0.5, norms=norms, seed=3))
    for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb), n
