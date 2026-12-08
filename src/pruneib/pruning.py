"""Pruning masks: random, magnitude, Wanda, structured (whole units), and channel pruning of
MLP neurons as defined in the world-model branch (channel_magnitude, channel_wanda).

A mask set maps parameter names to bool tensors of the same shape (True = keep). Masks
cover the prunable weight matrices (models.prunable_parameters); structured masks also
cover the biases of removed units. All unstructured methods use the same sparsity in every
layer.

Training code keeps a pruned model pruned by zeroing masked gradients before clipping and
re-applying the mask after every optimizer step (see training.train_step).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .models import prunable_parameters

Masks = dict[str, torch.Tensor]
CHANNEL_METHODS = ("channel_magnitude", "channel_wanda")
METHODS = ("random", "magnitude", "wanda", "structured") + CHANNEL_METHODS


def n_to_prune(n: int, sparsity: float) -> int:
    return int(round(sparsity * n))


# --------------------------------------------------------------------------- mask utilities


def full_masks(model: nn.Module) -> Masks:
    return {n: torch.ones_like(p, dtype=torch.bool) for n, p in prunable_parameters(model).items()}


def masks_to(masks: Masks, device) -> Masks:
    return {n: m.to(device) for n, m in masks.items()}


@torch.no_grad()
def apply_masks_(model: nn.Module, masks: Masks) -> None:
    params = dict(model.named_parameters())
    for name, mask in masks.items():
        p = params[name]
        p.mul_(mask.to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def mask_gradients_(model: nn.Module, masks: Masks) -> None:
    params = dict(model.named_parameters())
    for name, mask in masks.items():
        g = params[name].grad
        if g is not None:
            g.mul_(mask.to(device=g.device, dtype=g.dtype))


@torch.no_grad()
def restore_frozen_(model: nn.Module, frozen) -> None:
    """frozen: {name: (trainable mask, values)}; entries outside the mask are set back to values."""
    params = dict(model.named_parameters())
    for name, (mask, values) in frozen.items():
        p = params[name]
        p.copy_(torch.where(mask.to(p.device), p, values.to(device=p.device, dtype=p.dtype)))


@torch.no_grad()
def count_frozen_changes(model: nn.Module, frozen) -> int:
    """Entries outside the trainable mask that differ from their frozen values (0 after a correct fit)."""
    params = dict(model.named_parameters())
    return sum(int(((params[n] != v.to(params[n].device)) & ~m.to(params[n].device)).sum())
               for n, (m, v) in frozen.items())


@torch.no_grad()
def count_mask_violations(model: nn.Module, masks: Masks) -> int:
    """Number of masked-out entries that are nonzero (0 for a model that is still pruned)."""
    params = dict(model.named_parameters())
    total = 0
    for name, mask in masks.items():
        p = params[name]
        total += int((p[~mask.to(p.device)] != 0).sum())
    return total


def sparsity_report(model: nn.Module, masks: Masks) -> dict:
    prunable = prunable_parameters(model)
    per_layer = {}
    pruned = 0
    total = 0
    for name, p in prunable.items():
        k = int((~masks[name]).sum()) if name in masks else 0
        per_layer[name] = k / p.numel()
        pruned += k
        total += p.numel()
    masked_all = sum(int((~m).sum()) for m in masks.values())
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "prunable_sparsity": pruned / total,
        "prunable_weights": total,
        "pruned_weights": pruned,
        "masked_entries_incl_biases": masked_all,
        "total_params": n_params,
        "fraction_of_all_params_removed": masked_all / n_params,
        "per_layer": per_layer,
    }


def _prune_lowest(scores: torch.Tensor, k: int) -> torch.Tensor:
    mask = torch.ones(scores.numel(), dtype=torch.bool, device=scores.device)
    if k > 0:
        mask[torch.argsort(scores.flatten(), stable=True)[:k]] = False
    return mask.view_as(scores)


def _prune_lowest_per_row(scores: torch.Tensor, k: int) -> torch.Tensor:
    mask = torch.ones_like(scores, dtype=torch.bool)
    if k > 0:
        idx = torch.argsort(scores, dim=1, stable=True)[:, :k]
        mask.scatter_(1, idx, False)
    return mask


# --------------------------------------------------------------------------- unstructured


def random_masks(model: nn.Module, sparsity: float, seed: int) -> Masks:
    gen = torch.Generator().manual_seed(seed)
    masks = {}
    for name, p in prunable_parameters(model).items():
        keep = torch.ones(p.numel(), dtype=torch.bool)
        keep[torch.randperm(p.numel(), generator=gen)[: n_to_prune(p.numel(), sparsity)]] = False
        masks[name] = keep.view(p.shape).to(p.device)
    return masks


@torch.no_grad()
def magnitude_masks(model: nn.Module, sparsity: float) -> Masks:
    return {
        name: _prune_lowest(p.detach().abs(), n_to_prune(p.numel(), sparsity))
        for name, p in prunable_parameters(model).items()
    }


@torch.no_grad()
def _linear_input_norms(model, linears: dict[str, nn.Linear], calib_x, batch_size):
    sums = {
        n: torch.zeros(m.in_features, dtype=torch.float64, device=m.weight.device)
        for n, m in linears.items()
    }

    def hook(name):
        def f(_module, args, _out):
            x = args[0].detach()
            sums[name] += x.reshape(-1, x.shape[-1]).double().pow(2).sum(0)

        return f

    handles = [m.register_forward_hook(hook(n)) for n, m in linears.items()]
    try:
        for xb in calib_x.split(batch_size):
            model(xb)
    finally:
        for h in handles:
            h.remove()
    return {n: v.sqrt() for n, v in sums.items()}


def _single_recurrent_layer(core: nn.Module, k: int) -> nn.Module:
    """A one-layer copy of layer ``k`` of a multi-layer nn.LSTM / nn.RNN."""
    in_size = core.input_size if k == 0 else core.hidden_size
    kwargs = dict(batch_first=True, bias=core.bias)
    if isinstance(core, nn.RNN):
        kwargs["nonlinearity"] = core.nonlinearity
    ref = getattr(core, f"weight_ih_l{k}")
    layer = type(core)(in_size, core.hidden_size, 1, **kwargs).to(device=ref.device, dtype=ref.dtype)
    with torch.no_grad():
        for suffix in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            if hasattr(core, f"{suffix}_l{k}"):
                getattr(layer, f"{suffix}_l0").copy_(getattr(core, f"{suffix}_l{k}"))
    return layer


@torch.no_grad()
def recurrent_layer_outputs(model, x) -> list[torch.Tensor]:
    """Per-layer outputs of a recurrent model, computed one layer at a time."""
    h = model.embedding(x.view(x.shape[0], x.shape[1]))
    outs = []
    for k in range(model.core.num_layers):
        h, _ = _single_recurrent_layer(model.core, k)(h)
        outs.append(h)
    return outs


@torch.no_grad()
def wanda_masks(model: nn.Module, sparsity: float, calib_x: torch.Tensor, batch_size: int = 32) -> Masks:
    """Wanda (Sun et al. 2024): score |W_ij| * ||X_j||_2, prune the lowest in each output row.

    As in the Wanda reference code, layers are pruned in order and each block's input
    norms are measured on a model whose earlier blocks are already pruned. The model passed
    in is not modified.
    """
    work = copy.deepcopy(model).eval()
    if model.config.model_type in ("lstm", "rnn"):
        return _wanda_recurrent(work, sparsity, calib_x, batch_size)

    masks = full_masks(work)
    for i, block in enumerate(work.blocks):
        linears = {
            f"blocks.{i}.{name}": mod for name, mod in block.named_modules() if isinstance(mod, nn.Linear)
        }
        norms = _linear_input_norms(work, linears, calib_x, batch_size)
        block_masks = {}
        for mname, mod in linears.items():
            scores = mod.weight.abs() * norms[mname][None, :].to(mod.weight.dtype)
            block_masks[f"{mname}.weight"] = _prune_lowest_per_row(scores, n_to_prune(mod.in_features, sparsity))
        masks.update(block_masks)
        apply_masks_(work, block_masks)
    return masks


def _wanda_recurrent(work, sparsity, calib_x, batch_size) -> Masks:
    core = work.core
    masks = full_masks(work)
    for k in range(core.num_layers):
        layers = [_single_recurrent_layer(core, j) for j in range(k + 1)]
        in_sq = None
        hid_sq = torch.zeros(core.hidden_size, dtype=torch.float64, device=calib_x.device)
        for xb in calib_x.split(batch_size):
            h = work.embedding(xb.view(xb.shape[0], xb.shape[1]))
            for layer in layers[:-1]:
                h, _ = layer(h)
            out, _ = layers[-1](h)
            sq = h.reshape(-1, h.shape[-1]).double().pow(2).sum(0)
            in_sq = sq if in_sq is None else in_sq + sq
            # weight_hh multiplies h_{t-1}; h_{-1} = 0 adds nothing to the norm.
            hid_sq += out[:, :-1].reshape(-1, out.shape[-1]).double().pow(2).sum(0)
        layer_masks = {}
        for name, norm in ((f"core.weight_ih_l{k}", in_sq.sqrt()), (f"core.weight_hh_l{k}", hid_sq.sqrt())):
            w = getattr(core, name.removeprefix("core."))
            scores = w.abs() * norm[None, :].to(w.dtype)
            layer_masks[name] = _prune_lowest_per_row(scores, n_to_prune(w.shape[1], sparsity))
        masks.update(layer_masks)
        apply_masks_(work, layer_masks)
    return masks


# --------------------------------------------------------------------------- structured


@torch.no_grad()
def structured_masks(model: nn.Module, sparsity: float) -> Masks:
    """Remove whole units ranked by the L2 norm of all weights attached to them.

    GPT: MLP hidden neurons and attention heads, the same fraction in every block (this
    removes the same fraction of weights).
    LSTM / RNN: hidden units, the same number in every layer, chosen so the share of
    weights removed is closest to ``sparsity`` (see recurrent_units_to_prune). A removed
    unit's input rows and biases are zeroed, which fixes its hidden state at exactly 0, and
    its outgoing columns are zeroed too.

    This is norm-ranked channel pruning as in the course lab (closer to Li et al. 2017
    than to He et al. 2017's LASSO channel selection with reconstruction).
    """
    arch = model.config.model_type
    if arch == "gpt":
        return _structured_gpt(model, sparsity)
    if arch in ("lstm", "rnn"):
        return _structured_recurrent(model, sparsity)
    raise NotImplementedError(f"structured pruning is not defined for {arch}")


def _structured_gpt(model, sparsity) -> Masks:
    masks = full_masks(model)
    n_head = model.config.n_head
    d = model.config.n_embd
    hd = d // n_head
    for i, block in enumerate(model.blocks):
        # MLP neurons: row j of c_fc (and its bias), column j of c_proj.
        fc, proj = block.mlp.c_fc, block.mlp.c_proj
        score = (fc.weight.pow(2).sum(1) + proj.weight.pow(2).sum(0)).sqrt()
        drop = torch.argsort(score, stable=True)[: n_to_prune(fc.out_features, sparsity)]
        masks[f"blocks.{i}.mlp.c_fc.weight"][drop, :] = False
        masks[f"blocks.{i}.mlp.c_proj.weight"][:, drop] = False
        if fc.bias is not None:
            m = torch.ones_like(fc.bias, dtype=torch.bool)
            m[drop] = False
            masks[f"blocks.{i}.mlp.c_fc.bias"] = m

        # Heads: q, k, v rows of c_attn (and biases), the head's columns of c_proj.
        attn = block.attn
        dev = attn.c_attn.weight.device
        head_rows = [
            torch.cat([torch.arange(part * d + h * hd, part * d + (h + 1) * hd, device=dev) for part in range(3)])
            for h in range(n_head)
        ]
        scores = torch.stack(
            [
                attn.c_attn.weight[rows].pow(2).sum() + attn.c_proj.weight[:, h * hd : (h + 1) * hd].pow(2).sum()
                for h, rows in enumerate(head_rows)
            ]
        ).sqrt()
        drop_heads = torch.argsort(scores, stable=True)[: n_to_prune(n_head, sparsity)].tolist()
        bias_mask = torch.ones(3 * d, dtype=torch.bool, device=dev)
        for h in drop_heads:
            rows = head_rows[h]
            masks[f"blocks.{i}.attn.c_attn.weight"][rows, :] = False
            masks[f"blocks.{i}.attn.c_proj.weight"][:, h * hd : (h + 1) * hd] = False
            bias_mask[rows] = False
        if attn.c_attn.bias is not None:
            masks[f"blocks.{i}.attn.c_attn.bias"] = bias_mask
    return masks


def recurrent_units_to_prune(core: nn.Module, sparsity: float) -> int:
    """Units to remove per layer so the share of prunable weights removed is closest to ``sparsity``.

    Removing a unit removes its gate rows in weight_ih and weight_hh, its column in weight_hh
    and its column in the next layer's weight_ih, so removing a fraction u of units removes
    more than u of the weights (about 69% of weights at u = 0.5 for a 2-layer LSTM).
    """
    h, num_layers = core.hidden_size, core.num_layers
    gates = 4 if isinstance(core, nn.LSTM) else 1
    total = sum(gates * h * (core.input_size if l == 0 else h) + gates * h * h for l in range(num_layers))

    def removed(k):
        r = 0
        for l in range(num_layers):
            in_size = core.input_size if l == 0 else h
            r += gates * k * in_size + (k * gates * h - gates * k * k if l > 0 else 0)  # weight_ih
            r += gates * k * h + k * gates * h - gates * k * k  # weight_hh: rows + columns - overlap
        return r

    return min(range(h + 1), key=lambda k: (abs(removed(k) / total - sparsity), k))


def _structured_recurrent(model, sparsity) -> Masks:
    core = model.core
    masks = full_masks(model)
    h = core.hidden_size
    gates = 4 if isinstance(core, nn.LSTM) else 1
    num_layers = core.num_layers
    n_drop = recurrent_units_to_prune(core, sparsity)
    for k in range(num_layers):
        w_ih = getattr(core, f"weight_ih_l{k}")
        w_hh = getattr(core, f"weight_hh_l{k}")
        rows = torch.arange(gates, device=w_ih.device)[:, None] * h + torch.arange(h, device=w_ih.device)[None, :]
        score = w_ih[rows].pow(2).sum((0, 2)) + w_hh[rows].pow(2).sum((0, 2)) + w_hh.pow(2).sum(0)
        if k + 1 < num_layers:
            score = score + getattr(core, f"weight_ih_l{k + 1}").pow(2).sum(0)
        drop = torch.argsort(score.sqrt(), stable=True)[:n_drop]
        drop_rows = rows[:, drop].flatten()
        masks[f"core.weight_ih_l{k}"][drop_rows, :] = False
        masks[f"core.weight_hh_l{k}"][drop_rows, :] = False
        masks[f"core.weight_hh_l{k}"][:, drop] = False
        if k + 1 < num_layers:
            masks[f"core.weight_ih_l{k + 1}"][:, drop] = False
        if core.bias:
            for b in ("bias_ih", "bias_hh"):
                m = torch.ones(gates * h, dtype=torch.bool, device=w_ih.device)
                m[drop_rows] = False
                masks[f"core.{b}_l{k}"] = m
    return masks


# --------------------------------------------------------------------------- channel (MLP neurons)


@torch.no_grad()
def channel_masks(model: nn.Module, sparsity: float, method: str, calib_x=None, batch_size: int = 32) -> Masks:
    """Channel pruning of GPT MLP hidden neurons, defined as in the world-model branch of the
    project (github.com/SarahBentley/pruning-effects, branch sarah-world-models @1c47b44,
    pruning.py: channel_scores / prune_channels), so the two branches prune the same way.

    In every block, the ``round(sparsity * 4d)`` lowest-scoring MLP neurons are removed (row of
    c_fc and its bias, column of c_proj). Attention is untouched, so nominal sparsity s removes
    2/3 s of the block weights; ``sparsity_report`` gives the achieved fraction.

    channel_magnitude: score = L2 norm of the neuron's outgoing weights (c_proj column).
    channel_wanda:     that times ||X_j||_2, the norm of the neuron's activation (the input of
                       c_proj) over all calibration tokens, measured on the dense model in one
                       pass as in that branch (our ``wanda`` instead prunes block by block).
    """
    if model.config.model_type != "gpt":
        raise NotImplementedError(f"{method} is defined for GPT MLP neurons only")
    norms = None
    if method == "channel_wanda":
        if calib_x is None:
            raise ValueError("channel_wanda needs calibration inputs")
        work = copy.deepcopy(model).eval()
        linears = {f"blocks.{i}.mlp.c_proj": block.mlp.c_proj for i, block in enumerate(work.blocks)}
        norms = _linear_input_norms(work, linears, calib_x, batch_size)
        del work
    masks = full_masks(model)
    for i, block in enumerate(model.blocks):
        fc, proj = block.mlp.c_fc, block.mlp.c_proj
        score = proj.weight.detach().double().pow(2).sum(0).sqrt()
        if norms is not None:
            # The world-model branch takes sqrt(clamp_min(sum x^2, 1e-12)).
            score = score * norms[f"blocks.{i}.mlp.c_proj"].clamp_min(1e-6)
        drop = torch.argsort(score, stable=True)[: n_to_prune(fc.out_features, sparsity)]
        masks[f"blocks.{i}.mlp.c_fc.weight"][drop, :] = False
        masks[f"blocks.{i}.mlp.c_proj.weight"][:, drop] = False
        if fc.bias is not None:
            m = torch.ones_like(fc.bias, dtype=torch.bool)
            m[drop] = False
            masks[f"blocks.{i}.mlp.c_fc.bias"] = m
    return masks


# --------------------------------------------------------------------------- dispatcher


def compute_masks(method: str, model: nn.Module, sparsity: float, *, seed: int = 0, calib_x=None) -> Masks:
    if method == "none" or sparsity == 0:
        return full_masks(model)
    if method == "random":
        return random_masks(model, sparsity, seed)
    if method == "magnitude":
        return magnitude_masks(model, sparsity)
    if method == "wanda":
        if calib_x is None:
            raise ValueError("wanda needs calibration inputs")
        return wanda_masks(model, sparsity, calib_x)
    if method == "structured":
        return structured_masks(model, sparsity)
    if method in CHANNEL_METHODS:
        return channel_masks(model, sparsity, method, calib_x=calib_x)
    raise ValueError(f"unknown pruning method {method!r}")
