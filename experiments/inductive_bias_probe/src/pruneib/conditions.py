"""The study's conditions, their ids and output folders.

Ids look like
    lattice-S5/gpt/seed0/dense                    pretrained dense model
    lattice-S5/gpt/seed0/small/s75                dense model trained from scratch with as many
                                                  block weights as 75% sparsity keeps
    lattice-S5/gpt/seed0/oneshot/wanda/s75        pruned, evaluated as is
    lattice-S5/gpt/seed0/retrained/wanda/s75      pruned, then retrained with the mask fixed
    lattice-S5/gpt/seed0/retrained/none/s00       dense model given the same retraining
    othello/gpt/seed0/...                         the same on Othello
For the channel methods, the sparsity in the id is the share of MLP neurons removed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

from . import paths
from .pruning import METHODS

TASKS = ("lattice", "othello")
KINDS = ("dense", "small", "oneshot", "retrained")
SEEDS = (0, 1, 2)
NUM_STATES = 5  # lattice positions
ONESHOT_SPARSITIES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 0.9)
# Retrained models and the smaller dense models matched to them.
RETRAINED_SPARSITIES = {"lattice": (0.25, 0.5, 0.75, 0.9), "othello": (0.5, 0.75, 0.9)}


def _pct(s: float) -> str:
    return f"s{int(round(s * 100)):02d}"


@dataclass(frozen=True)
class Condition:
    num_states: int  # lattice positions; 0 for Othello
    arch: str  # always "gpt"; kept so the ids match the run folders
    seed: int
    kind: str
    method: str = "none"
    sparsity: float = 0.0
    task: str = "lattice"

    def __post_init__(self):
        if self.task not in TASKS or self.kind not in KINDS or self.arch != "gpt":
            raise ValueError(f"bad condition {self}")
        if self.kind in ("oneshot", "retrained"):
            if self.method not in METHODS + ("none",):
                raise ValueError(f"unknown method {self.method!r}")
            if (self.method == "none") != (self.sparsity == 0):
                raise ValueError("method 'none' goes with sparsity 0 and only with it")
            if self.kind == "oneshot" and self.method == "none":
                raise ValueError("oneshot/none/s00 is the dense model; use .../dense")

    @property
    def id(self) -> str:
        prefix = f"lattice-S{self.num_states}" if self.task == "lattice" else self.task
        base = f"{prefix}/{self.arch}/seed{self.seed}"
        if self.kind == "dense":
            return f"{base}/dense"
        if self.kind == "small":
            return f"{base}/small/{_pct(self.sparsity)}"
        return f"{base}/{self.kind}/{self.method}/{_pct(self.sparsity)}"

    @classmethod
    def parse(cls, cid: str) -> "Condition":
        cid = cid.strip().strip("/")
        m = re.fullmatch(r"(?:lattice-S(\d+)|othello)/(\w+)/seed(\d+)/(dense|small/s\d\d|(?:oneshot|retrained)/[\w-]+/s\d\d)",
                         cid)
        if not m:
            raise ValueError(f"bad condition id {cid!r}")
        task = "lattice" if m.group(1) else "othello"
        parts = m.group(4).split("/")
        kw = dict(num_states=int(m.group(1) or 0), arch=m.group(2), seed=int(m.group(3)), kind=parts[0], task=task)
        if len(parts) == 2:
            kw["sparsity"] = int(parts[1][1:]) / 100
        elif len(parts) == 3:
            kw.update(method=parts[1], sparsity=int(parts[2][1:]) / 100)
        cond = cls(**kw)
        if cond.id != cid:
            raise ValueError(f"condition id {cid!r} does not round-trip")
        return cond

    def dir(self) -> Path:
        return paths.runs_dir() / self.id

    def dense(self) -> "Condition":
        return Condition(self.num_states, self.arch, self.seed, "dense", task=self.task)

    def sibling(self, kind: str) -> "Condition":
        return replace(self, kind=kind)


def task_conditions(task: str) -> list[Condition]:
    """Every condition of one task, 3 seeds each: 234 on the lattice, 213 on Othello."""
    n = NUM_STATES if task == "lattice" else 0
    out = []
    for seed in SEEDS:
        c = lambda kind, method="none", s=0.0: Condition(n, "gpt", seed, kind, method, s, task)  # noqa: E731
        out.append(c("dense"))
        out += [c("small", s=s) for s in RETRAINED_SPARSITIES[task]]
        out += [c("oneshot", m, s) for m in METHODS for s in ONESHOT_SPARSITIES]
        out.append(c("retrained"))
        out += [c("retrained", m, s) for m in METHODS for s in RETRAINED_SPARSITIES[task]]
    return out


def all_conditions() -> list[Condition]:
    return [c for task in TASKS for c in task_conditions(task)]


def run_lists() -> dict[str, list[Condition]]:
    """The study's two lists, run in order: pretraining (dense and small models: 27), then
    pruning (one-shot and retrained: 420), which needs the dense models. Othello first in each:
    its runs are the longest."""
    conds = sorted(all_conditions(), key=lambda c: c.task != "othello")
    pretrain = [c for c in conds if c.kind in ("dense", "small")]
    return {"pretrain": pretrain, "prune": [c for c in conds if c not in pretrain]}
