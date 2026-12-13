"""Masks: the shared library's methods on the GPT, and that training keeps a pruned model pruned."""

import copy

import pytest
import torch

from pruneib.models import prunable_parameters
from pruneib.pruning import METHODS, apply_masks_, compute_masks, count_mask_violations, sparsity_report
from pruneib.training import TrainCfg, train_ntp

from conftest import random_inputs, tiny_model


def n_to_prune(n: int, s: float) -> int:
    return int(round(s * n))


def test_prunable_set():
    assert set(prunable_parameters(tiny_model())) == {
        f"blocks.{i}.{m}.weight" for i in range(2) for m in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")}


@pytest.mark.parametrize("method", METHODS)
def test_zero_sparsity_is_identity(method):
    model = tiny_model()
    x = random_inputs()
    before = model(x)
    masks = compute_masks(method, model, 0.0, seed=0, calib_x=x)
    assert all(m.all() for m in masks.values())
    apply_masks_(model, masks)
    assert torch.equal(model(x), before)


@pytest.mark.parametrize("method", ["random", "magnitude"])
@pytest.mark.parametrize("s", [0.25, 0.5, 0.9])
def test_exact_layer_sparsity(method, s):
    """round(s * n) per matrix, with the fused c_attn split into Q, K and V thirds (shared spec)."""
    model = tiny_model()
    masks = compute_masks(method, model, s, seed=0)
    for name, p in prunable_parameters(model).items():
        groups = 3 if name.endswith("c_attn.weight") else 1
        assert int((~masks[name]).sum()) == groups * n_to_prune(p.numel() // groups, s)


def test_magnitude_drops_smallest():
    model = tiny_model()
    masks = compute_masks("magnitude", model, 0.5)
    for name, p in prunable_parameters(model).items():
        w, m = p.detach().abs(), masks[name]
        for wq, mq in zip(w.chunk(3), m.chunk(3)) if name.endswith("c_attn.weight") else [(w, m)]:
            assert wq[~mq].max() <= wq[mq].min()


def test_gpt_masks_come_from_the_shared_library():
    """Every spec method on the GPT equals standardized_pruning's mask with the condition's seed,
    for the masks the run computes (CPU copy of the model, one pass of dense-model norms)."""
    from pruneib import standardized_pruning as sp

    model, x = tiny_model(), random_inputs(16)
    norms = {k.removeprefix("model."): v for k, v in
             sp.input_norms(_Wrap(model), [{"input_ids": x, "attention_mask": torch.ones(x.shape[:2])}]).items()}
    for method in sp.UNSTRUCTURED_METHODS + sp.CHANNEL_METHODS:
        ours = compute_masks(method, model, 0.5, seed=2, calib_x=x)
        ref = sp.compute_masks(model, method, 0.5, norms=norms, seed=2)
        assert ours.keys() == ref.keys() and all(torch.equal(ours[k], ref[k]) for k in ref), method


class _Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.model = m

    def forward(self, input_ids, attention_mask=None):
        return self.model(input_ids)


def test_padded_positions_do_not_count_for_wanda():
    """With pad_id, positions holding the pad token are left out of the input norms: padding the
    calibration sequences with extra pad positions does not change the Wanda mask."""
    model = tiny_model(block_size=30)
    x = random_inputs(16, 19)
    pad = 2
    x = torch.where(x == pad, torch.ones_like(x), x)  # no pad token inside the real sequences
    padded = torch.cat([x, torch.full((16, 11, 1), pad)], 1)
    a = compute_masks("wanda", model, 0.5, calib_x=x, pad_id=pad)
    b = compute_masks("wanda", model, 0.5, calib_x=padded, pad_id=pad)
    c = compute_masks("wanda", model, 0.5, calib_x=padded)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not all(torch.equal(a[k], c[k]) for k in a)


CHANNEL = ["ch-magnitude", "ch-wanda"]


@pytest.mark.parametrize("method", CHANNEL)
@pytest.mark.parametrize("s", [0.0, 0.25, 0.5, 0.75, 0.9])
def test_channel_removes_mlp_neurons_only(method, s):
    model = tiny_model()
    x = random_inputs(16)
    state = copy.deepcopy(model.state_dict())
    masks = compute_masks(method, model, s, calib_x=x)
    for k, v in model.state_dict().items():
        assert torch.equal(v, state[k])
    n = 4 * model.config.n_embd
    for i in range(2):
        dead = ~masks[f"blocks.{i}.mlp.c_fc.weight"].any(1)
        assert int(dead.sum()) == n_to_prune(n, s)
        assert torch.equal(masks[f"blocks.{i}.mlp.c_fc.weight"], ~dead[:, None].expand(-1, model.config.n_embd))
        assert torch.equal(masks[f"blocks.{i}.mlp.c_proj.weight"], ~dead[None, :].expand(model.config.n_embd, -1))
        if f"blocks.{i}.mlp.c_fc.bias" in masks:
            assert torch.equal(masks[f"blocks.{i}.mlp.c_fc.bias"], ~dead)
        assert masks[f"blocks.{i}.attn.c_attn.weight"].all() and masks[f"blocks.{i}.attn.c_proj.weight"].all()
    # Attention is 1/3 of the block weights, so s of the MLP neurons is 2/3 s of the block weights.
    rep = sparsity_report(model, masks)
    assert rep["prunable_sparsity"] == pytest.approx(2 / 3 * n_to_prune(n, s) / n)


def _channel_reference(model, method, s, x):
    """The world-model branch's scores (pruning-effects@1c47b44, channel_scores), recomputed
    independently: outgoing-weight norm, times the norm of the GELU output for ch-wanda."""
    acts = {}
    hooks = [b.mlp.gelu.register_forward_hook(lambda m, a, out, i=i: acts.__setitem__(i, out.detach()))
             for i, b in enumerate(model.blocks)]
    with torch.no_grad():
        model.eval()(x)
    for h in hooks:
        h.remove()
    dead = {}
    for i, b in enumerate(model.blocks):
        score = torch.linalg.vector_norm(b.mlp.c_proj.weight.detach().double(), dim=0)
        if method == "ch-wanda":
            sq = acts[i].reshape(-1, acts[i].shape[-1]).double().pow(2).sum(0)
            score = score * sq.clamp_min(1e-12).sqrt()
        n = score.numel()
        keep = torch.topk(score, int(round(n * (1 - s)))).indices
        d = torch.ones(n, dtype=torch.bool)
        d[keep] = False
        dead[i] = d
    return dead


@pytest.mark.parametrize("method", CHANNEL)
@pytest.mark.parametrize("s", [0.25, 0.5, 0.75])
def test_channel_matches_world_model_branch(method, s):
    model = tiny_model()
    x = random_inputs(16)
    masks = compute_masks(method, model, s, calib_x=x)
    expected = _channel_reference(copy.deepcopy(model), method, s, x)
    for i in range(2):
        assert torch.equal(~masks[f"blocks.{i}.mlp.c_fc.weight"].any(1), expected[i])
    other = "ch-wanda" if method == "ch-magnitude" else "ch-magnitude"
    assert not torch.equal(masks["blocks.0.mlp.c_fc.weight"], compute_masks(other, model, s, calib_x=x)["blocks.0.mlp.c_fc.weight"])


@pytest.mark.parametrize("method", CHANNEL)
def test_channel_removed_neurons_are_dead(method):
    """A removed neuron contributes nothing, and training cannot bring it back."""
    model = tiny_model()
    obs = random_inputs(64, 19, seed=1).to(torch.uint8)
    masks = compute_masks(method, model, 0.75, calib_x=obs[:16].long())
    apply_masks_(model, masks)
    x = random_inputs()
    before = model(x)
    dead = int(torch.nonzero(~masks["blocks.0.mlp.c_fc.weight"].any(1))[0])
    with torch.no_grad():
        model.blocks[0].mlp.c_fc.weight[dead] = torch.randn(model.config.n_embd)
    assert torch.allclose(model(x), before, atol=1e-6)
    apply_masks_(model, masks)
    cfg = TrainCfg(iters=15, batch_size=16, lr=1e-2, eval_every=5)
    train_ntp(model, obs, obs[:16], cfg, seed=0, masks=masks, keep_best=False, log=lambda *_: None)
    assert count_mask_violations(model, masks) == 0


@pytest.mark.parametrize("method", METHODS)
def test_mask_survives_training(method):
    model = tiny_model()
    obs = random_inputs(64, 20, seed=1).to(torch.uint8)
    masks = compute_masks(method, model, 0.75, seed=0, calib_x=obs[:16, :-1].long())
    apply_masks_(model, masks)
    cfg = TrainCfg(iters=15, batch_size=16, lr=1e-2, eval_every=5)
    train_ntp(model, obs, obs[:16], cfg, seed=0, masks=masks, keep_best=False, log=lambda *_: None)
    assert count_mask_violations(model, masks) == 0
    if method.startswith("ch-"):
        return  # a removed neuron gets exactly zero gradient, so it cannot regrow
    # Without the mask enforcement the same training regrows weights.
    model2 = tiny_model()
    apply_masks_(model2, masks)
    train_ntp(model2, obs, obs[:16], cfg, seed=0, masks=None, keep_best=False, log=lambda *_: None)
    assert count_mask_violations(model2, masks) > 0
