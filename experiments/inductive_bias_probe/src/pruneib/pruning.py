"""Pruning masks, from the project's shared library (standardized_pruning.py at the repo root;
conventions in pruning_spec.md), and the utilities that keep a model pruned.

A mask set maps parameter names to bool tensors of the same shape (True = keep). Masks cover
the block weight matrices (models.prunable_parameters); channel masks also cover the c_fc bias
of each removed neuron. Training keeps a model pruned by zeroing masked gradients before
clipping and re-applying the mask after every optimizer step (training.train_step).
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import torch
import torch.nn as nn

from . import standardized_pruning as sp
from .models import prunable_parameters

Masks = dict[str, torch.Tensor]
CHANNEL_METHODS = sp.CHANNEL_METHODS  # ("ch-random", "ch-magnitude", "ch-wanda"): MLP neurons
METHODS = sp.UNSTRUCTURED_METHODS + sp.CHANNEL_METHODS


def shared_library_version() -> str:
    """First 12 hex digits of the SHA-256 of standardized_pruning.py, recorded with each mask."""
    return hashlib.sha256(Path(sp.__file__).resolve().read_bytes()).hexdigest()[:12]


class _CalibInput(nn.Module):
    """Lets the shared library pass an attention mask, so padded positions are left out of the
    input norms (pruning_spec.md); the model itself takes only the token ids."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask=None):
        return self.model(input_ids)


@torch.no_grad()
def compute_masks(method: str, model: nn.Module, sparsity: float, *, seed: int = 0, calib_x=None,
                  pad_id: int | None = None, batch_size: int = 32) -> Masks:
    """Masks from the shared library, computed on a CPU copy of the dense model so they do not
    depend on the device. ``seed`` is the condition's seed (random methods). Input norms (wanda,
    ch-wanda) come from one pass of ``calib_x`` through the dense model, leaving out positions
    whose token is ``pad_id``. Returns CPU masks."""
    if method not in METHODS:
        raise ValueError(f"unknown pruning method {method!r}")
    work = copy.deepcopy(model).cpu().eval()
    norms = None
    if method in sp.NEEDS_NORMS:
        if calib_x is None:
            raise ValueError(f"{method} needs calibration inputs")
        x = calib_x.cpu().long()
        keep = torch.ones(x.shape[:2], dtype=torch.long) if pad_id is None else (x[..., 0] != pad_id).long()
        batches = [{"input_ids": xb, "attention_mask": kb}
                   for xb, kb in zip(x.split(batch_size), keep.split(batch_size))]
        norms = {k.removeprefix("model."): v for k, v in sp.input_norms(_CalibInput(work), batches).items()}
    return sp.compute_masks(work, method, sparsity, norms=norms, seed=seed)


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
def count_mask_violations(model: nn.Module, masks: Masks) -> int:
    """Number of masked-out entries that are nonzero (0 for a model that is still pruned)."""
    params = dict(model.named_parameters())
    return sum(int((params[n][~m.to(params[n].device)] != 0).sum()) for n, m in masks.items())


def sparsity_report(model: nn.Module, masks: Masks) -> dict:
    """``prunable_sparsity`` is the share of block weights removed: the figures' x axis (for the
    channel methods, 2/3 of the share of neurons removed)."""
    prunable = prunable_parameters(model)
    per_layer, pruned, total = {}, 0, 0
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
