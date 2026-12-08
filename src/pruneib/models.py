"""Model construction, checkpoints, and which weights count as prunable.

Defaults follow upstream (train_utils.init_gpt_config / init_ssm_config and the lattice
override in experiments/gridworld/train_model.py): GPT 768 x 12 layers x 12 heads; LSTM and
RNN 768 wide with 2 layers; Mamba 24 layers.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import torch
import torch.nn as nn

from .upstream import Model, ModelConfig

ARCHES = ("gpt", "lstm", "rnn", "mamba", "mamba2")

GPT_DEFAULTS = dict(n_embd=768, n_layer=12, n_head=12, bias=True, dropout=0.0)
SSM_DEFAULTS = dict(
    n_embd=768,
    bias=True,
    dt_rank="auto",
    d_state=16,
    expand_factor=2,
    d_conv=4,
    dt_min=0.001,
    dt_max=0.1,
    dt_init="random",
    dt_scale=1.0,
    dt_init_floor=1e-4,
    rms_norm_eps=1e-5,
    conv_bias=True,
    inner_layernorms=True,
    pscan=True,
    use_cuda=True,
)
DEFAULT_N_LAYER = {"gpt": 12, "lstm": 2, "rnn": 2, "mamba": 24, "mamba2": 24}


def make_config(
    arch: str,
    *,
    input_vocab_size: int,
    output_vocab_size: int,
    block_size: int,
    n_embd: int | None = None,
    n_layer: int | None = None,
    n_head: int | None = None,
    mask_id: int = -1,
) -> ModelConfig:
    common = dict(
        model_type=arch,
        input_dim=1,
        output_dim=1,
        block_size=block_size,
        mask_id=mask_id,
        input_vocab_size=input_vocab_size,
        output_vocab_size=output_vocab_size,
    )
    if arch == "gpt":
        args = dict(GPT_DEFAULTS)
        if n_head is not None:
            args["n_head"] = n_head
    elif arch in ("lstm", "rnn", "mamba", "mamba2"):
        args = dict(SSM_DEFAULTS)
        args["n_layer"] = DEFAULT_N_LAYER[arch]
    else:
        raise ValueError(f"unknown arch {arch!r}")
    if n_embd is not None:
        args["n_embd"] = n_embd
    if n_layer is not None:
        args["n_layer"] = n_layer
    return ModelConfig(**common, **args)


def matched_width(arch: str, base_width: int, sparsity: float, n_head: int = 12) -> int:
    """Width of a dense model whose prunable weight count matches a pruned model's nonzeros.

    Prunable weights scale with width squared for both GPT (12 d^2 per block) and LSTM
    (8 h^2 per layer), so the width shrinks by sqrt(1 - sparsity). GPT widths are rounded
    to a multiple of the head count.
    """
    width = base_width * math.sqrt(1.0 - sparsity)
    if arch == "gpt":
        return max(n_head, int(round(width / n_head)) * n_head)
    return max(1, int(round(width)))


def build_model(config: ModelConfig, device: str | torch.device = "cpu") -> Model:
    return Model(config).to(device)


def save_checkpoint(path: Path, model: Model, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {"model_config": dataclasses.asdict(model.config), "state_dict": model.state_dict(), **extra},
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[Model, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Model(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt


def load_upstream_checkpoint(path: Path, device: str | torch.device = "cpu") -> Model:
    """Load a ckpt.pt written by upstream train_model.py (e.g. the paper's own checkpoints)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    fields = {f.name for f in dataclasses.fields(ModelConfig)}
    config = ModelConfig(**{k: v for k, v in ckpt["model_args"].items() if k in fields})
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model = Model(config)
    model.load_state_dict(state)
    return model.to(device)


def prunable_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    """Weight matrices inside the blocks (GPT, Mamba) or the recurrent core (LSTM, RNN).

    Embeddings, positional embeddings, the output head, norms, biases and convolutions are
    left dense.
    """
    out: dict[str, nn.Parameter] = {}
    for mname, module in model.named_modules():
        inside = mname.startswith("blocks.") or mname == "core"
        if not inside:
            continue
        if isinstance(module, nn.Linear):
            out[f"{mname}.weight"] = module.weight
        elif isinstance(module, (nn.LSTM, nn.RNN, nn.GRU)):
            for pname, p in module.named_parameters():
                if pname.startswith("weight_"):
                    out[f"{mname}.{pname}"] = p
    return out


def count_parameters(model: nn.Module) -> dict[str, int]:
    prunable = prunable_parameters(model)
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "prunable": sum(p.numel() for p in prunable.values()),
    }
