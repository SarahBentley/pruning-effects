"""Where data, checkpoints and results live.

Everything large goes under one root, set with the environment variable PRUNEIB_ROOT
(see env.sh.example). Without it, a gitignored ``outputs/`` folder next to this README is used.
"""

from __future__ import annotations

import os
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]


def root() -> Path:
    value = os.environ.get("PRUNEIB_ROOT")
    return Path(value) if value else EXPERIMENT_DIR / "outputs"


def data_dir() -> Path:
    """$PRUNEIB_DATA if set (to share one copy of the data between roots), else <root>/data."""
    value = os.environ.get("PRUNEIB_DATA")
    return Path(value) if value else root() / "data"


def runs_dir() -> Path:
    return root() / "runs"


def logs_dir() -> Path:
    return root() / "logs"


def lattice_dir(num_states: int) -> Path:
    return data_dir() / "lattice" / f"{num_states}-states"
