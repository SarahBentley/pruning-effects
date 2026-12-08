import copy

import pytest
import torch

from pruneib.models import prunable_parameters
from pruneib.pruning import (
    apply_masks_,
    compute_masks,
    count_mask_violations,
    n_to_prune,
    recurrent_layer_outputs,
    recurrent_units_to_prune,
    sparsity_report,
)
from pruneib.training import TrainCfg, train_ntp

from conftest import random_inputs, tiny_model

ARCHES = ["gpt", "lstm"]
METHODS = ["random", "magnitude", "wanda", "structured"]


@pytest.mark.parametrize("arch", ARCHES)
def test_prunable_set(arch):
    names = set(prunable_parameters(tiny_model(arch)))
    if arch == "gpt":
        assert names == {f"blocks.{i}.{m}.weight" for i in range(2)
                         for m in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")}
    else:
        assert names == {f"core.weight_{a}_l{k}" for a in ("ih", "hh") for k in range(2)}


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("method", METHODS)
def test_zero_sparsity_is_identity(arch, method):
    model = tiny_model(arch)
    x = random_inputs()
    before = model(x)
    masks = compute_masks(method, model, 0.0, seed=0, calib_x=x)
    assert all(m.all() for m in masks.values())
    apply_masks_(model, masks)
    assert torch.equal(model(x), before)


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("method", ["random", "magnitude"])
@pytest.mark.parametrize("s", [0.25, 0.5, 0.9])
def test_exact_layer_sparsity(arch, method, s):
    model = tiny_model(arch)
    masks = compute_masks(method, model, s, seed=0)
    for name, p in prunable_parameters(model).items():
        assert int((~masks[name]).sum()) == n_to_prune(p.numel(), s)


@pytest.mark.parametrize("arch", ARCHES)
def test_magnitude_drops_smallest(arch):
    model = tiny_model(arch)
    masks = compute_masks("magnitude", model, 0.5)
    for name, p in prunable_parameters(model).items():
        w = p.detach().abs()
        assert w[~masks[name]].max() <= w[masks[name]].min()


@pytest.mark.parametrize("arch", ARCHES)
def test_wanda_per_row_and_leaves_model_alone(arch):
    model = tiny_model(arch)
    state = copy.deepcopy(model.state_dict())
    masks = compute_masks("wanda", model, 0.5, calib_x=random_inputs(16))
    for k, v in model.state_dict().items():
        assert torch.equal(v, state[k])
    for name, p in prunable_parameters(model).items():
        per_row = (~masks[name]).sum(1)
        assert torch.all(per_row == n_to_prune(p.shape[1], 0.5))


def test_wanda_first_layer_scores():
    """blocks.0.attn.c_attn: score = |W| * ||ln_1 input||, lowest half of each row pruned."""
    model = tiny_model("gpt")
    x = random_inputs(16)
    masks = compute_masks("wanda", model, 0.5, calib_x=x)
    b, t, _ = x.shape
    with torch.no_grad():
        inp = model.blocks[0].ln_1(model.embedding(x.view(b, t)) + model.pos_emb(torch.arange(t)))
        norm = inp.reshape(-1, inp.shape[-1]).double().pow(2).sum(0).sqrt()
        w = model.blocks[0].attn.c_attn.weight
        score = w.abs() * norm[None, :].to(w.dtype)
    expected = torch.ones_like(w, dtype=torch.bool)
    expected.scatter_(1, torch.argsort(score, dim=1, stable=True)[:, : n_to_prune(w.shape[1], 0.5)], False)
    assert torch.equal(masks["blocks.0.attn.c_attn.weight"], expected)
    assert not torch.equal(expected, compute_masks("magnitude", model, 0.5)["blocks.0.attn.c_attn.weight"])


def test_recurrent_layer_outputs_match_lstm():
    model = tiny_model("lstm")
    x = random_inputs()
    outs = recurrent_layer_outputs(model, x)
    full, _ = model.core(model.embedding(x.view(x.shape[0], x.shape[1])))
    assert torch.allclose(outs[-1], full, atol=1e-6)


@pytest.mark.parametrize("s", [0.25, 0.5, 0.75, 0.9])
def test_structured_lstm_units_are_dead(s):
    model = tiny_model("lstm")
    masks = compute_masks("structured", model, s)
    n_drop = recurrent_units_to_prune(model.core, s)
    apply_masks_(model, masks)
    outs = recurrent_layer_outputs(model, random_inputs())
    for k, out in enumerate(outs):
        dead = ~masks[f"core.weight_ih_l{k}"][: model.core.hidden_size].any(1)
        assert int(dead.sum()) == n_drop
        assert torch.all(out[..., dead] == 0)
        assert torch.any(out[..., ~dead] != 0)
    # The unit count is the one whose real masks come closest to the target sparsity.
    achieved = [sparsity_report(model, compute_masks_units(model, k))["prunable_sparsity"]
                for k in range(model.core.hidden_size + 1)]
    best = min(range(len(achieved)), key=lambda k: (abs(achieved[k] - s), k))
    assert n_drop == best
    assert sparsity_report(model, masks)["prunable_sparsity"] == pytest.approx(achieved[best])


def compute_masks_units(model, k):
    """Structured LSTM masks with exactly k units removed per layer (test helper)."""
    from unittest import mock

    with mock.patch("pruneib.pruning.recurrent_units_to_prune", return_value=k):
        return compute_masks("structured", model, 0.5)


def test_structured_lstm_768_targets():
    import torch.nn as nn

    core = nn.LSTM(768, 768, 2, batch_first=True)
    for s in (0.25, 0.5, 0.75, 0.9):
        k = recurrent_units_to_prune(core, s)
        assert 0 < k < 768


def test_structured_gpt_units():
    model = tiny_model("gpt")
    s = 0.5
    masks = compute_masks("structured", model, s)
    d, H = model.config.n_embd, model.config.n_head
    for i in range(2):
        fc_rows_dead = ~masks[f"blocks.{i}.mlp.c_fc.weight"].any(1)
        assert int(fc_rows_dead.sum()) == n_to_prune(4 * d, s)
        assert not masks[f"blocks.{i}.mlp.c_proj.weight"][:, fc_rows_dead].any()
        assert not masks[f"blocks.{i}.mlp.c_fc.bias"][fc_rows_dead].any()
        proj_cols_dead = ~masks[f"blocks.{i}.attn.c_proj.weight"].any(0)
        assert int(proj_cols_dead.sum()) == n_to_prune(H, s) * (d // H)
    # A removed head contributes nothing: giving its q and k rows random values afterwards
    # leaves the output unchanged.
    x = random_inputs()
    pruned = copy.deepcopy(model)
    apply_masks_(pruned, masks)
    before = pruned(x)
    hd = d // H
    dead_head = int(torch.nonzero(~masks["blocks.0.attn.c_proj.weight"].any(0))[0]) // hd
    with torch.no_grad():
        for part in (0, 1):  # q, k
            rows = slice(part * d + dead_head * hd, part * d + (dead_head + 1) * hd)
            pruned.blocks[0].attn.c_attn.weight[rows] = torch.randn(hd, d)
    assert torch.allclose(pruned(x), before, atol=1e-6)
    report = sparsity_report(pruned, masks)
    assert 0.4 < report["prunable_sparsity"] < 0.6


CHANNEL = ["channel_magnitude", "channel_wanda"]


@pytest.mark.parametrize("method", CHANNEL)
@pytest.mark.parametrize("s", [0.0, 0.25, 0.5, 0.75, 0.9])
def test_channel_removes_mlp_neurons_only(method, s):
    model = tiny_model("gpt")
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
    independently: outgoing-weight norm, times the norm of the GELU output for channel_wanda."""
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
        if method == "channel_wanda":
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
    model = tiny_model("gpt")
    x = random_inputs(16)
    masks = compute_masks(method, model, s, calib_x=x)
    expected = _channel_reference(copy.deepcopy(model), method, s, x)
    for i in range(2):
        assert torch.equal(~masks[f"blocks.{i}.mlp.c_fc.weight"].any(1), expected[i])
    other = "channel_wanda" if method == "channel_magnitude" else "channel_magnitude"
    assert not torch.equal(masks["blocks.0.mlp.c_fc.weight"], compute_masks(other, model, s, calib_x=x)["blocks.0.mlp.c_fc.weight"])


@pytest.mark.parametrize("method", CHANNEL)
def test_channel_is_gpt_only(method):
    with pytest.raises(NotImplementedError):
        compute_masks(method, tiny_model("lstm"), 0.5, calib_x=random_inputs())


@pytest.mark.parametrize("method", CHANNEL)
def test_channel_removed_neurons_are_dead(method):
    """A removed neuron contributes nothing, and training cannot bring it back."""
    model = tiny_model("gpt")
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


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("method", METHODS)
def test_mask_survives_training(arch, method):
    model = tiny_model(arch)
    obs = random_inputs(64, 20, seed=1).to(torch.uint8)
    masks = compute_masks(method, model, 0.75, seed=0, calib_x=obs[:16, :-1].long())
    apply_masks_(model, masks)
    cfg = TrainCfg(iters=15, batch_size=16, lr=1e-2, eval_every=5)
    train_ntp(model, obs, obs[:16], cfg, seed=0, masks=masks, keep_best=False, log=lambda *_: None)
    assert count_mask_violations(model, masks) == 0
    if arch == "gpt" and method == "structured":
        return  # a removed GPT neuron or head gets exactly zero gradient, so it cannot regrow
    # Without the mask enforcement the same training regrows weights.
    model2 = tiny_model(arch)
    apply_masks_(model2, masks)
    train_ntp(model2, obs, obs[:16], cfg, seed=0, masks=None, keep_best=False, log=lambda *_: None)
    assert count_mask_violations(model2, masks) > 0
