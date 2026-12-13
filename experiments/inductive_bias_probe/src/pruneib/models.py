"""Model construction, checkpoints, and which weights count as prunable.

The transformer is upstream's GPT with its lattice defaults (train_utils.init_gpt_config and
experiments/gridworld/train_model.py): 768 wide, 12 layers, 12 heads, no dropout.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import torch
import torch.nn as nn

from .upstream import Model, ModelConfig

GPT_DEFAULTS = dict(n_embd=768, n_layer=12, n_head=12, bias=True, dropout=0.0)


def make_config(arch: str = "gpt", *, input_vocab_size: int, output_vocab_size: int, block_size: int,
                n_embd: int | None = None, n_layer: int | None = None, n_head: int | None = None,
                mask_id: int = -1) -> ModelConfig:
    if arch != "gpt":
        raise ValueError(f"only the transformer ('gpt') is supported, not {arch!r}")
    args = dict(GPT_DEFAULTS)
    for key, value in (("n_embd", n_embd), ("n_layer", n_layer), ("n_head", n_head)):
        if value is not None:
            args[key] = value
    return ModelConfig(model_type="gpt", input_dim=1, output_dim=1, block_size=block_size, mask_id=mask_id,
                       input_vocab_size=input_vocab_size, output_vocab_size=output_vocab_size, **args)


def matched_width(base_width: int, sparsity: float, n_head: int = 12) -> int:
    """Width of a dense model with as many block weights as a pruned model keeps.

    Block weights scale with width squared (12 d^2 per block), so the width shrinks by
    sqrt(1 - sparsity), rounded to a multiple of the head count: 660, 540, 384, 240 for
    25, 50, 75, 90%.
    """
    width = base_width * math.sqrt(1.0 - sparsity)
    return max(n_head, int(round(width / n_head)) * n_head)


def build_model(config: ModelConfig, device: str | torch.device = "cpu") -> Model:
    return Model(config).to(device)


def save_checkpoint(path: Path, model: Model, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model_config": dataclasses.asdict(model.config), "state_dict": model.state_dict(), **extra}, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[Model, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Model(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt


def prunable_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    """The weight matrices inside the transformer blocks. Embeddings, the output head, norms
    and biases stay dense."""
    return {f"{name}.weight": module.weight for name, module in model.named_modules()
            if name.startswith("blocks.") and isinstance(module, nn.Linear)}


def count_parameters(model: nn.Module) -> dict[str, int]:
    return {"total": sum(p.numel() for p in model.parameters()),
            "prunable": sum(p.numel() for p in prunable_parameters(model).values())}
