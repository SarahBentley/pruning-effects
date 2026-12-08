"""Experimental conditions, their ids and output folders.

Ids look like
    lattice-S5/gpt/seed0/dense                    pretrained dense model
    lattice-S5/gpt/seed0/small/s75                dense model trained from scratch, sized to
                                                  match the nonzeros of 75% sparsity
    lattice-S5/gpt/seed0/oneshot/wanda/s75        prune, evaluate as is
    lattice-S5/gpt/seed0/retrained/wanda/s75      prune, retrain next-token with mask fixed
    lattice-S5/gpt/seed0/retrained/none/s00       dense model given the same extra training
    othello/gpt/seed0/retrained/wanda/s75         the same on Othello (task "othello", num_states 0)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

from . import paths
from .pruning import CHANNEL_METHODS, METHODS

SPARSITIES = (0.25, 0.5, 0.75, 0.9)
SEEDS = (0, 1, 2)
# The main grid's methods; the channel methods (GPT only) are added with --methods.
GRID_METHODS = ("random", "magnitude", "wanda", "structured")
# Follow-ups (probe variants, Othello) cover the unstructured methods at the higher sparsities.
FOLLOWUP_METHODS = ("random", "magnitude", "wanda")
FOLLOWUP_SPARSITIES = (0.5, 0.75, 0.9)
KINDS = ("dense", "small", "oneshot", "retrained")
TASKS = ("lattice", "othello")


def _pct(s: float) -> str:
    return f"s{int(round(s * 100)):02d}"


@dataclass(frozen=True)
class Condition:
    num_states: int
    arch: str
    seed: int
    kind: str
    method: str = "none"
    sparsity: float = 0.0
    task: str = "lattice"

    def __post_init__(self):
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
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
        parts = cid.strip().strip("/").split("/")
        m = re.fullmatch(r"lattice-S(\d+)", parts[0])
        if not (m or parts[0] == "othello") or len(parts) < 4 or not parts[2].startswith("seed"):
            raise ValueError(f"bad condition id {cid!r}")
        task = "lattice" if m else parts[0]
        num_states, arch, seed, kind = int(m.group(1)) if m else 0, parts[1], int(parts[2][4:]), parts[3]

        def pct(p):
            if not re.fullmatch(r"s\d\d", p):
                raise ValueError(f"bad sparsity {p!r} in {cid!r}")
            return int(p[1:]) / 100

        if kind == "dense" and len(parts) == 4:
            cond = cls(num_states, arch, seed, kind, task=task)
        elif kind == "small" and len(parts) == 5:
            cond = cls(num_states, arch, seed, kind, sparsity=pct(parts[4]), task=task)
        elif kind in ("oneshot", "retrained") and len(parts) == 6:
            cond = cls(num_states, arch, seed, kind, parts[4], pct(parts[5]), task=task)
        else:
            raise ValueError(f"bad condition id {cid!r}")
        if cond.id != cid.strip().strip("/"):
            raise ValueError(f"condition id {cid!r} does not round-trip")
        return cond

    def dir(self) -> Path:
        return paths.runs_dir() / self.id

    def dense(self) -> "Condition":
        return Condition(self.num_states, self.arch, self.seed, "dense", task=self.task)

    def sibling(self, kind: str) -> "Condition":
        return replace(self, kind=kind)


def grid(num_states: int, arches, seeds, methods=GRID_METHODS, sparsities=SPARSITIES, stage: str = "all",
         task: str = "lattice") -> list[Condition]:
    """Stage 'pretrain': dense and small models. Stage 'prune': everything built on a dense model."""
    pretrain, prune = [], []
    n = num_states if task == "lattice" else 0
    for arch in arches:
        for seed in seeds:
            pretrain.append(Condition(n, arch, seed, "dense", task=task))
            pretrain += [Condition(n, arch, seed, "small", sparsity=s, task=task) for s in sparsities]
            prune.append(Condition(n, arch, seed, "retrained", "none", 0.0, task=task))
            for kind in ("oneshot", "retrained"):
                for method in methods:
                    if method in CHANNEL_METHODS and arch != "gpt":
                        continue  # MLP neurons: GPT only
                    prune += [Condition(n, arch, seed, kind, method, s, task=task) for s in sparsities]
    return {"pretrain": pretrain, "prune": prune, "all": pretrain + prune}[stage]


def _pruned(conds: list[Condition], kind: str | None = None) -> list[Condition]:
    return [c for c in conds if c.method != "none" and kind in (None, c.kind)]


@dataclass(frozen=True)
class RunList:
    """One list of condition ids, submitted as one Slurm array (see README, "Reproducing")."""

    name: str
    conditions: list[Condition]
    run_args: tuple[str, ...] = ()  # extra `pruneib run` options (probe variant)
    after: tuple[str, ...] = ()  # lists whose models this one needs


def run_lists() -> list[RunList]:
    """Every list the study ran, in order, with the names and the order of ids that were used."""
    lat_pre = grid(5, ("gpt", "lstm"), SEEDS, stage="pretrain")
    lat_prune = grid(5, ("gpt", "lstm"), SEEDS, stage="prune")
    followup = grid(5, ("gpt",), SEEDS, FOLLOWUP_METHODS, FOLLOWUP_SPARSITIES, "prune")
    channel = grid(5, ("gpt",), SEEDS, CHANNEL_METHODS, SPARSITIES, "prune")
    oth_pre = grid(0, ("gpt",), SEEDS, FOLLOWUP_METHODS, FOLLOWUP_SPARSITIES, "pretrain", "othello")
    oth_prune = grid(0, ("gpt",), SEEDS, FOLLOWUP_METHODS, FOLLOWUP_SPARSITIES, "prune", "othello")
    oth_channel = grid(0, ("gpt",), SEEDS, CHANNEL_METHODS, FOLLOWUP_SPARSITIES, "prune", "othello")
    return [
        # Lattice, main grid: 228 conditions.
        RunList("dense", [c for c in lat_pre if c.kind == "dense"]),
        RunList("small", [c for c in lat_pre if c.kind == "small"]),
        RunList("oneshot", [c for c in lat_prune if c.kind == "oneshot"], after=("dense",)),
        RunList("retrained", [c for c in lat_prune if c.kind == "retrained"], after=("dense",)),
        # Lattice follow-ups on the retrained pruned transformers.
        RunList("unmasked", _pruned(followup, "retrained"), ("--release-mask",), after=("retrained",)),
        RunList("dense_frozen", _pruned(followup, "retrained"), ("--dense-frozen",), after=("retrained",)),
        RunList("channel_lattice", _pruned(channel), after=("dense",)),
        # Othello, transformer only.
        RunList("othello_pretrain", oth_pre),
        RunList("othello_prune", oth_prune, after=("othello_pretrain",)),
        RunList("othello_unmasked", _pruned(oth_prune, "retrained"), ("--release-mask",), after=("othello_prune",)),
        RunList("channel_othello", _pruned(oth_channel), after=("othello_pretrain",)),
    ]
