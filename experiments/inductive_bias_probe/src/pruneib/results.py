"""results.csv: one row per condition (and seed), read from the run folders.

Columns: the condition (id, task, kind, method, sparsity, seed, ...); ``prunable_sparsity``,
the share of block weights removed (the figures' x axis); next-token metrics ``ntp_*``
(lattice: ``ntp_legal_set_acc``; Othello: ``ntp_top1_legal``); the probe ``ib_*``, with
R-IB = ``ib_same_state_ib`` and D-IB = ``ib_diff_state_loss`` (upstream's names) and their
standard errors across the 100 probe datasets; ``fit_acc_mean``, the probe fits' accuracy on
their own 100 labelled points.
"""

from __future__ import annotations

import dataclasses
import json

import pandas as pd

from .conditions import all_conditions


def collect() -> pd.DataFrame:
    rows = []
    missing = []
    for cond in all_conditions():
        d = cond.dir()
        if not (d / "ib.json").exists():
            missing.append(cond.id)
            continue
        ntp = json.loads((d / "ntp.json").read_text())
        ib = json.loads((d / "ib.json").read_text())
        row = {"id": cond.id, **dataclasses.asdict(cond)}
        row.update({f"ntp_{k}": v for k, v in ntp["ntp"].items()})
        row["prunable_sparsity"] = ntp["sparsity"]["prunable_sparsity"]
        row["params_total"] = ntp["params"]["total"]
        row["n_embd"] = ntp.get("n_embd")
        row.update({f"ib_{k}": v for k, v in ib["all_points"].items() if isinstance(v, (int, float))})
        row["fit_acc_mean"] = ib["fit"]["acc_mean"]
        row["fit_acc_min"] = ib["fit"]["acc_min"]
        rows.append(row)
    if missing:
        print(f"{len(missing)} conditions have no ib.json yet, e.g. {missing[0]}")
    return pd.DataFrame(rows)
