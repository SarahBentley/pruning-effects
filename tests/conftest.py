import pytest
import torch

from pruneib.lattice import VOCAB_SIZE
from pruneib.models import build_model, make_config

TINY = {
    "gpt": dict(n_embd=24, n_layer=2, n_head=4),
    "lstm": dict(n_embd=16, n_layer=2),
}


@pytest.fixture(autouse=True)
def tmp_root(tmp_path, monkeypatch):
    """Every test writes under its own temporary PRUNEIB_ROOT."""
    monkeypatch.setenv("PRUNEIB_ROOT", str(tmp_path / "root"))
    return tmp_path / "root"


def tiny_model(arch: str, block_size: int = 19, seed: int = 0, output_vocab_size: int = VOCAB_SIZE):
    torch.manual_seed(seed)
    cfg = make_config(arch, input_vocab_size=VOCAB_SIZE, output_vocab_size=output_vocab_size,
                      block_size=block_size, **TINY[arch])
    return build_model(cfg, "cpu")


def random_inputs(n: int = 8, t: int = 19, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB_SIZE, (n, t, 1), generator=g)
