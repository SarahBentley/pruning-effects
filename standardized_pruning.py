"""Shared one-shot pruning library for the pruning-effects project.

Implements the conventions in pruning_spec.md. Works on any transformer whose blocks sit in
an nn.ModuleList and whose linear layers are nn.Linear or Hugging Face Conv1D, including:
Qwen3, DINOv3 (plain and gated MLP), Hugging Face GPT-2 and nanoGPT-style models.

    import standardized_pruning as sp

    norms = sp.input_norms(model, calib)              # once, on the DENSE model
    masks = sp.prune(model, "wanda", 0.5, norms=norms)  # prunes in place, returns the masks
    report = sp.sparsity_report(model)

Methods
    unstructured (every prunable matrix loses round(s * n) weights):
        random       U(0,1) scores, whole matrix
        magnitude    |W|, whole matrix
        wanda        |W| * ||X||, per output row (Sun et al. 2024)
    structured, MLP hidden channels (every MLP loses round(c * d_ff) channels):
        ch-random    U(0,1)
        ch-magnitude L2 norm of the channel's outgoing weights
        ch-wanda     ||X_j|| * L2 norm of the channel's outgoing weights
Sparsity 1.0 gives the "all block weights zero" (unstructured) and "attention-only blocks"
(channel) baselines.

All weights are handled in [out, in] layout: HF Conv1D weights ([in, out]) are transposed
views, and fused QKV matrices (c_attn, qkv, W_pack) are split into Q, K, V views. Masks are
returned in each parameter's own layout, keyed by parameter name.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import torch
import torch.nn as nn

# Shared evaluation grid (pruning_spec.md). 0.0 is the dense model.
SPARSITIES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 0.90)

UNSTRUCTURED_METHODS = ("random", "magnitude", "wanda")
CHANNEL_METHODS = ("ch-random", "ch-magnitude", "ch-wanda")
METHODS = ("none",) + UNSTRUCTURED_METHODS + CHANNEL_METHODS
NEEDS_NORMS = {"wanda", "ch-wanda"}

# Fused projections split into equal Q, K, V thirds along the output dimension.
FUSED_QKV = {"c_attn", "qkv", "W_pack"}
# Fused layouts this library does not know how to split; refuse rather than prune them wrong.
UNSUPPORTED_FUSED = {"query_key_value", "qkv_proj", "gate_up_proj"}
# (input projections, output projection) attribute names of an MLP.
MLP_PATTERNS = ((("gate_proj", "up_proj"), "down_proj"), (("c_fc",), "c_proj"), (("fc1",), "fc2"))

NORM_EPS = 1e-12  # norms are sqrt(clamp_min(sum x^2, NORM_EPS))

Masks = dict[str, torch.Tensor]


# ------------------------------------------------------------------------------------------
# Architecture discovery
# ------------------------------------------------------------------------------------------

def _is_linear(m: nn.Module) -> bool:
    # transformers' Conv1D (GPT-2): y = x @ W + b, W stored [in, out]. Matched by name so this
    # module does not import transformers.
    return isinstance(m, nn.Linear) or (type(m).__name__ == "Conv1D" and hasattr(m, "nf"))


def _oi_view(m: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    """Function mapping a tensor shaped like m.weight to its [out, in] view."""
    if isinstance(m, nn.Linear):
        return lambda t: t
    return lambda t: t.t()


@dataclass
class Matrix:
    """One independently pruned [out, in] weight matrix."""
    name: str            # e.g. "model.layers.0.self_attn.q_proj" or "transformer.h.0.attn.c_attn[k]"
    module_name: str     # module whose input norms apply (shared by fused Q/K/V)
    param_name: str
    param: nn.Parameter
    view: Callable[[torch.Tensor], torch.Tensor]  # tensor shaped like param -> [out, in] view
    is_mlp: bool

    def W(self) -> torch.Tensor:
        return self.view(self.param.data)


@dataclass
class MLPChannels:
    """One MLP's hidden channels: rows of each input projection, columns of the output one."""
    name: str
    ins: list[tuple[str, nn.Module]]   # (module_name, module)
    out: tuple[str, nn.Module]


@dataclass
class Structure:
    blocks_name: str
    matrices: list[Matrix] = field(default_factory=list)
    mlps: list[MLPChannels] = field(default_factory=list)
    linear_modules: dict[str, nn.Module] = field(default_factory=dict)


def find_blocks(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """The transformer block list: the nn.ModuleList holding the most parameters."""
    if any(isinstance(m, nn.RNNBase) for m in model.modules()):
        raise NotImplementedError("recurrent models (LSTM/RNN/GRU) are outside this library's scope")
    best, best_n = None, 0
    for name, m in model.named_modules():
        if isinstance(m, nn.ModuleList):
            n = sum(p.numel() for p in m.parameters())
            if n > best_n:
                best, best_n = (name, m), n
    if best is None:
        raise ValueError("no nn.ModuleList of blocks found")
    return best


def model_structure(model: nn.Module) -> Structure:
    blocks_name, blocks = find_blocks(model)
    pnames = {id(p): n for n, p in model.named_parameters(remove_duplicate=False)}
    s = Structure(blocks_name)
    for i, block in enumerate(blocks):
        prefix = f"{blocks_name}.{i}" if blocks_name else str(i)

        mlp_modules = set()
        for mname, m in block.named_modules():
            for ins, out in MLP_PATTERNS:
                if hasattr(m, out) and any(hasattr(m, a) for a in ins) and _is_linear(getattr(m, out)):
                    ins_present = [a for a in ins if hasattr(m, a)]
                    full = f"{prefix}.{mname}" if mname else prefix
                    s.mlps.append(MLPChannels(
                        full,
                        [(f"{full}.{a}", getattr(m, a)) for a in ins_present],
                        (f"{full}.{out}", getattr(m, out)),
                    ))
                    mlp_modules |= {id(getattr(m, a)) for a in ins_present} | {id(getattr(m, out))}
                    break

        for mname, m in block.named_modules():
            if not _is_linear(m):
                continue
            full = f"{prefix}.{mname}"
            leaf = mname.split(".")[-1]
            if leaf in UNSUPPORTED_FUSED:
                raise NotImplementedError(f"{full}: fused layout {leaf!r} is not supported")
            s.linear_modules[full] = m
            base, pname = _oi_view(m), pnames[id(m.weight)]
            is_mlp = id(m) in mlp_modules
            if leaf in FUSED_QKV:
                out_dim = base(m.weight).shape[0]
                assert out_dim % 3 == 0, f"{full}: fused QKV with {out_dim} outputs"
                for j, part in enumerate("qkv"):
                    s.matrices.append(Matrix(f"{full}[{part}]", full, pname, m.weight,
                                             (lambda t, b=base, j=j: b(t).chunk(3, dim=0)[j]), is_mlp))
            else:
                s.matrices.append(Matrix(full, full, pname, m.weight, base, is_mlp))
    if not s.matrices:
        raise ValueError(f"no linear layers found in {blocks_name}")
    return s


# ------------------------------------------------------------------------------------------
# Calibration: input-activation norms, one pass through the dense model
# ------------------------------------------------------------------------------------------

def _call(model: nn.Module, batch):
    if isinstance(batch, dict):
        return model(**batch)
    if isinstance(batch, (tuple, list)):
        return model(*batch)
    return model(batch)


@torch.no_grad()
def input_norms(model: nn.Module, calib: Iterable, *, check_dense: bool = True) -> dict[str, torch.Tensor]:
    """{module_name: ||X_j||_2 over all calibration tokens}, for every linear module in the blocks.

    `calib` is an iterable of batches; each batch is a kwargs dict (model(**b)), a tuple
    (model(*b)) or a tensor (model(b)). If a dict batch has an "attention_mask" of shape [B, T]
    matching a layer input's [B, T, in], padded positions are excluded.

    Call this on the DENSE model. Scores built from these norms then depend only on the dense
    model, so one call serves every sparsity.
    """
    if check_dense:
        z = sparsity_report(model)["block_weight_sparsity"]
        if z > 0.01:
            raise ValueError(f"{z:.1%} of block weights are already zero; compute norms on the dense model "
                             "(or pass check_dense=False)")
    st = model_structure(model)
    was_training = model.training
    model.eval()
    sq: dict[str, torch.Tensor] = {}
    state = {"mask": None}

    def hook(name):
        def fn(_m, args, _out):
            x = args[0].detach()
            mask = state["mask"]
            if mask is not None and x.dim() == 3 and tuple(x.shape[:2]) == tuple(mask.shape):
                x = x * mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
            s = x.reshape(-1, x.shape[-1]).float().pow(2).sum(0).double()
            sq[name] = s if name not in sq else sq[name] + s
        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in st.linear_modules.items()]
    try:
        n_batches = 0
        for b in calib:
            state["mask"] = b.get("attention_mask") if isinstance(b, dict) else None
            _call(model, b)
            n_batches += 1
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    if n_batches == 0:
        raise ValueError("calibration data is empty")
    return {n: v.clamp_min(NORM_EPS).sqrt().float() for n, v in sq.items()}


# ------------------------------------------------------------------------------------------
# Masks
# ------------------------------------------------------------------------------------------

def n_to_prune(n: int, sparsity: float) -> int:
    return int(round(sparsity * n))


def _keep_lowest_out(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Bool keep-mask with the k lowest scores of the whole matrix set to False (stable ties)."""
    keep = torch.ones(scores.numel(), dtype=torch.bool, device=scores.device)
    if k > 0:
        keep[torch.argsort(scores.flatten(), stable=True)[:k]] = False
    return keep.view(scores.shape)


def _keep_lowest_out_per_row(scores: torch.Tensor, k: int) -> torch.Tensor:
    keep = torch.ones(scores.shape, dtype=torch.bool, device=scores.device)
    if k > 0:
        keep.scatter_(1, torch.argsort(scores, dim=1, stable=True)[:, :k], False)
    return keep


def full_masks(model: nn.Module) -> Masks:
    st = model_structure(model)
    return {m.param_name: torch.ones_like(m.param, dtype=torch.bool) for m in st.matrices}


@torch.no_grad()
def compute_masks(model: nn.Module, method: str, sparsity: float, *, calib=None,
                  norms: dict[str, torch.Tensor] | None = None, seed: int = 0) -> Masks:
    """Keep-masks (True = keep) for `method` at `sparsity`. Does not modify the model.

    Returned masks cover every prunable weight matrix (by parameter name, in the parameter's
    own layout); channel methods also cover the biases of the MLP input projections.
    """
    return _run(model, method, sparsity, calib=calib, norms=norms, seed=seed, store=True, apply=False)


@torch.no_grad()
def apply_masks(model: nn.Module, masks: Masks) -> None:
    """Zero every masked-out entry in place (use after each optimizer step to stay pruned)."""
    params = dict(model.named_parameters(remove_duplicate=False))
    for name, keep in masks.items():
        p = params[name]
        p.mul_(keep.to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def prune(model: nn.Module, method: str, sparsity: float, *, calib=None,
          norms: dict[str, torch.Tensor] | None = None, seed: int = 0,
          return_masks: bool = True) -> Masks | None:
    """Prune `model` in place. Same masks as compute_masks.

    return_masks=False applies each matrix's mask as soon as it is computed and keeps none of
    them, so no full-size mask set is held in memory (use this for large models when the masks
    are not needed afterwards, e.g. no retraining).
    """
    return _run(model, method, sparsity, calib=calib, norms=norms, seed=seed,
                store=return_masks, apply=True)


def _run(model, method, sparsity, *, calib, norms, seed, store, apply):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError(f"sparsity must be in [0, 1], got {sparsity}")
    st = model_structure(model)
    masks = {m.param_name: torch.ones_like(m.param, dtype=torch.bool) for m in st.matrices} if store else None
    if method == "none" or sparsity == 0:
        return masks
    if method in NEEDS_NORMS and norms is None:
        if calib is None:
            raise ValueError(f"{method} needs `norms` or `calib`")
        norms = input_norms(model, calib)
    # One CPU generator, consumed in a fixed order: masks do not depend on the device.
    gen = torch.Generator().manual_seed(seed)

    if method in UNSTRUCTURED_METHODS:
        for mat in st.matrices:
            W = mat.W()
            if method == "random":
                scores = torch.rand(W.shape, generator=gen).to(W.device)
            elif method == "magnitude":
                scores = W.abs().float()
            else:
                scores = W.abs().float() * norms[mat.module_name].to(W.device)[None, :]
            if method == "wanda":
                keep = _keep_lowest_out_per_row(scores, n_to_prune(W.shape[1], sparsity))
            else:
                keep = _keep_lowest_out(scores, n_to_prune(W.numel(), sparsity))
            del scores
            if store:
                mat.view(masks[mat.param_name]).copy_(keep)
            if apply:
                W.mul_(keep.to(W.dtype))
        return masks

    # Channel methods.
    if not st.mlps:
        raise ValueError("no MLP found in the blocks; channel methods need one")
    pnames = {id(p): n for n, p in model.named_parameters(remove_duplicate=False)}
    for mlp in st.mlps:
        out_name, out = mlp.out
        W_out = _oi_view(out)(out.weight.data)          # [d_model, d_ff]
        n_ch = W_out.shape[1]
        if method == "ch-random":
            score = torch.rand(n_ch, generator=gen).to(W_out.device)
        else:
            score = W_out.float().pow(2).sum(0).sqrt()
            if method == "ch-wanda":
                score = score * norms[out_name].to(W_out.device)
        drop = torch.argsort(score, stable=True)[: n_to_prune(n_ch, sparsity)]
        if store:
            _oi_view(out)(masks[pnames[id(out.weight)]])[:, drop] = False
        if apply:
            W_out[:, drop] = 0
        for _, lin in mlp.ins:
            if store:
                _oi_view(lin)(masks[pnames[id(lin.weight)]])[drop, :] = False
                if lin.bias is not None:
                    masks.setdefault(pnames[id(lin.bias)], torch.ones_like(lin.bias, dtype=torch.bool))[drop] = False
            if apply:
                _oi_view(lin)(lin.weight.data)[drop, :] = 0
                if lin.bias is not None:
                    lin.bias.data[drop] = 0
    return masks


# ------------------------------------------------------------------------------------------
# Reporting
# ------------------------------------------------------------------------------------------

@torch.no_grad()
def sparsity_report(model: nn.Module) -> dict:
    """Fraction of exactly-zero weights over the prunable matrices (block weights).

    For channel methods at fraction c, block_weight_sparsity = c * (MLP share of block weights).
    """
    st = model_structure(model)
    tot = {"all": [0, 0], "mlp": [0, 0], "non_mlp": [0, 0]}
    per_matrix = {}
    for mat in st.matrices:
        W = mat.W()
        z, n = int((W == 0).sum()), W.numel()
        per_matrix[mat.name] = z / n
        for k in ("all", "mlp" if mat.is_mlp else "non_mlp"):
            tot[k][0] += z
            tot[k][1] += n
    frac = lambda k: tot[k][0] / tot[k][1] if tot[k][1] else 0.0
    return {
        "block_weight_sparsity": frac("all"),
        "mlp_weight_sparsity": frac("mlp"),
        "non_mlp_weight_sparsity": frac("non_mlp"),
        "block_weights": tot["all"][1],
        "mlp_weights": tot["mlp"][1],
        "per_matrix": per_matrix,
    }
