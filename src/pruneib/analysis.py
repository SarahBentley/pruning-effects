"""Collect results, average over seeds, and draw the figures.

Figures (static, light background, for the report):
  fig1_vs_sparsity.png   next-token accuracy, R-IB, D-IB and probe fit against the share of
                         block weights removed; columns = model x arm; small dense models
                         (same nonzeros) as the gray reference
  fig2_ib_vs_kl_<arch>.png  R-IB and D-IB against next-token KL, one panel per method;
                         one-shot hollow, retrained filled; dense and small dense in gray
  fig3_dib_split.png     D-IB for pairs that share legal moves vs pairs that do not
  othello_fig{1,2,3}_*.png  the same for the Othello arm (top-1 legal move as accuracy)
  fig4_mask_released.png R-IB and D-IB of the retrained pruned transformers with the mask kept
                         (main probe) and released during the probe, lattice and Othello
  fig5_dense_frozen.png  lattice, retrained pruned transformers: the main probe, the same probe
                         on the dense model with only the kept entries trainable, and the probe
                         with the mask released
  results.csv, summary.csv  the numbers behind every point (mean, SE across seeds, n), both tasks

The x-axis is the achieved share of block weights removed (ntp.json prunable_sparsity), so
channel pruning (MLP neurons only: 2/3 of its nominal sparsity) sits at 17/33/50/60%.
Colours follow the method in every figure (validated categorical slots 1-6, adjacent
pairs); methods also differ in marker shape, so colour never carries identity alone.

Everything is drawn from one table, results.csv: built from the run folders by collect(), or
read back from a saved copy (load_results), so the figures can be redrawn without the runs.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .conditions import Condition

METHODS = ["random", "magnitude", "wanda", "structured", "channel_magnitude", "channel_wanda"]
COLORS = {"random": "#257de0", "magnitude": "#f47230", "wanda": "#00b894", "structured": "#f2a600",
          "channel_magnitude": "#ee7fac", "channel_wanda": "#008a17"}
MARKERS = {"random": "o", "magnitude": "s", "wanda": "^", "structured": "D", "channel_magnitude": "v",
           "channel_wanda": "P"}
LABELS = {"random": "Random", "magnitude": "Magnitude", "wanda": "Wanda", "structured": "Structured",
          "channel_magnitude": "Channel (magnitude)", "channel_wanda": "Channel (Wanda)"}
REF = "#666666"  # dense / small-dense reference
SMALL_MARKER = "h"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
ARCH_LABEL = {"gpt": "Transformer", "lstm": "LSTM"}

METRICS = {
    "ntp_legal_set_acc": "Legal-set accuracy",
    "ntp_top1_legal": "Top-1 move legal",
    "ntp_kl": "KL to true next move",
    "ib_same_state_ib": "R-IB",
    "ib_diff_state_loss": "D-IB",
    "ib_diff_state_same_pseudo_state_loss": "D-IB, same legal moves",
    "ib_diff_state_diff_pseudo_state_loss": "D-IB, different legal moves",
    "ib_dib_gap": "Gap (different - same)",
    "fit_acc_mean": "Probe fit (train acc.)",
    "prunable_sparsity": "Achieved sparsity",
    "ibu_same_state_ib": "R-IB, mask released",
    "ibu_diff_state_loss": "D-IB, mask released",
    "ibu_fit_acc_mean": "Probe fit, mask released",
    "ibd_same_state_ib": "R-IB, dense model, pruned entries frozen",
    "ibd_diff_state_loss": "D-IB, dense model, pruned entries frozen",
    "ibd_fit_acc_mean": "Probe fit, dense model, pruned entries frozen",
}


# --------------------------------------------------------------------------- collection


def collect(runs: Path | None = None) -> pd.DataFrame:
    """One row per condition folder with an ntp.json."""
    runs = runs or paths.runs_dir()
    rows = []
    for ntp_file in sorted(runs.glob("**/ntp.json")):
        cid = str(ntp_file.parent.relative_to(runs))
        cond = Condition.parse(cid)
        ntp = json.loads(ntp_file.read_text())
        row = {"id": cid, **dataclasses.asdict(cond)}
        row.update({f"ntp_{k}": v for k, v in ntp["ntp"].items()})
        row["prunable_sparsity"] = ntp["sparsity"]["prunable_sparsity"]
        row["fraction_all_params_removed"] = ntp["sparsity"]["fraction_of_all_params_removed"]
        row["params_total"] = ntp["params"]["total"]
        row["n_embd"] = ntp.get("n_embd")
        ib_file = ntp_file.parent / "ib.json"
        if ib_file.exists():
            ib = json.loads(ib_file.read_text())
            for variant, prefix in (("all_points", "ib_"), ("upstream_subsample", "ibup_")):
                for k, v in (ib.get(variant) or {}).items():
                    if isinstance(v, (int, float)):
                        row[prefix + k] = v
            row["fit_acc_mean"] = ib["fit"]["acc_mean"]
            row["fit_acc_min"] = ib["fit"]["acc_min"]
            row["probe_seconds_per_dataset"] = ib["seconds_per_dataset"]
            if "ib_diff_state_diff_pseudo_state_loss" in row and "ib_diff_state_same_pseudo_state_loss" in row:
                row["ib_dib_gap"] = row["ib_diff_state_diff_pseudo_state_loss"] - row["ib_diff_state_same_pseudo_state_loss"]
        unmasked_file = ntp_file.parent / "ib_unmasked.json"
        if unmasked_file.exists():  # follow-up: probe with the mask released ("ibu_" columns)
            ibu = json.loads(unmasked_file.read_text())
            for k, v in ibu["all_points"].items():
                if isinstance(v, (int, float)):
                    row["ibu_" + k] = v
            row["ibu_fit_acc_mean"] = ibu["fit"]["acc_mean"]
            row["ibu_regrown_weights_mean"] = ibu.get("regrown_weights_mean")
        frozen_file = ntp_file.parent / "ib_dense_frozen.json"
        if frozen_file.exists():  # control: unpruned model, probe updates only the kept entries ("ibd_")
            ibd = json.loads(frozen_file.read_text())
            for k, v in ibd["all_points"].items():
                if isinstance(v, (int, float)):
                    row["ibd_" + k] = v
            row["ibd_fit_acc_mean"] = ibd["fit"]["acc_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def load_results(csv: Path | None = None) -> pd.DataFrame:
    """results.csv as a table: read from ``csv`` if given, else collected from the run folders."""
    return pd.read_csv(csv) if csv is not None else collect()


def summarize_over_seeds(df: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in ("task", "num_states", "arch", "kind", "method", "sparsity") if k in df.columns]
    cols = [c for c in METRICS if c in df.columns]
    g = df.groupby(keys)
    out = g[cols].mean().add_suffix("_mean")
    se = g[cols].agg(lambda x: x.std(ddof=1) / np.sqrt(x.count()) if x.count() > 1 else np.nan)
    out = out.join(se.add_suffix("_se"))
    out["n_seeds"] = g.size()
    out["n_with_ib"] = g["ib_same_state_ib"].count() if "ib_same_state_ib" in df else 0
    return out.reset_index()


# --------------------------------------------------------------------------- drawing helpers


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)


def _series(summ, arch, kind, method):
    s = summ[(summ.arch == arch) & (summ.kind == kind) & (summ.method == method)]
    return s.sort_values("sparsity")


def _control(summ, arch, arm):
    """The 0% point of an arm: the dense model (one-shot) or dense given the same retraining."""
    if arm == "oneshot":
        return summ[(summ.arch == arch) & (summ.kind == "dense")]
    return summ[(summ.arch == arch) & (summ.kind == "retrained") & (summ.method == "none")]


def _bw(s):
    """x position: % of block weights removed (achieved), for pruned models and their controls."""
    return 100 * s["prunable_sparsity_mean"]


def _key(color, marker, label, hollow=False, dashed=False, linestyle=None):
    """Legend key drawn as the line itself (errorbar handles hide the dash pattern)."""
    from matplotlib.lines import Line2D

    return Line2D([], [], color=color, linewidth=1.6, linestyle=linestyle or ("--" if dashed else "-"),
                  marker=marker, markersize=6, markerfacecolor="white" if hollow else color,
                  markeredgecolor=color if hollow else "white", markeredgewidth=1.2, label=label)


def _line(ax, x, y, e, color, marker, label=None, hollow=False, dashed=False, linestyle=None):
    ax.errorbar(
        x, y, yerr=e, color=color, linewidth=1.6, linestyle=linestyle or ("--" if dashed else "-"),
        marker=marker, markersize=6, markerfacecolor="white" if hollow else color,
        markeredgecolor=color if hollow else "white", markeredgewidth=1.2,
        elinewidth=1.0, capsize=2, label=label, solid_capstyle="round", zorder=3,
    )


# --------------------------------------------------------------------------- figures


def fig_vs_sparsity(summ, metrics, out: Path, title: str):
    import matplotlib.pyplot as plt

    arches = [a for a in ("gpt", "lstm") if a in set(summ.arch)]
    cols = [(a, arm) for a in arches for arm in ("oneshot", "retrained")]
    fig, axes = plt.subplots(len(metrics), len(cols), figsize=(3.1 * len(cols), 2.3 * len(metrics) + 0.6),
                             sharex=True, sharey="row", squeeze=False, layout="constrained")
    for j, (arch, arm) in enumerate(cols):
        ctrl = _control(summ, arch, arm)
        small = pd.concat([summ[(summ.arch == arch) & (summ.kind == "dense")],
                           _series(summ, arch, "small", "none")])
        for i, m in enumerate(metrics):
            ax = axes[i, j]
            _style(ax)
            if not small.empty and f"{m}_mean" in small:
                _line(ax, 100 * small.sparsity, small[f"{m}_mean"], small[f"{m}_se"], REF, SMALL_MARKER,
                      label="Small dense (same nonzeros)", hollow=True, dashed=True)
            for method in METHODS:
                s = pd.concat([ctrl, _series(summ, arch, arm, method)])
                if len(s) <= len(ctrl) or f"{m}_mean" not in s:
                    continue
                _line(ax, _bw(s), s[f"{m}_mean"], s[f"{m}_se"], COLORS[method], MARKERS[method],
                      label=LABELS[method])
            if i == 0:
                ax.set_title(f"{ARCH_LABEL[arch]}, {'one-shot' if arm == 'oneshot' else 'retrained'}",
                             fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(METRICS[m], fontsize=9, color=INK)
            if i == len(metrics) - 1:
                ax.set_xlabel("Block weights removed (%)", fontsize=9, color=INK)
                ax.set_xticks([0, 25, 50, 75, 90])
    keys = [_key(REF, SMALL_MARKER, "Small dense (same nonzeros)", hollow=True, dashed=True)]
    keys += [_key(COLORS[m], MARKERS[m], LABELS[m]) for m in METHODS
             if not summ[summ.kind.isin(["oneshot", "retrained"]) & (summ.method == m)].empty]
    fig.legend(handles=keys, loc="outside lower center", ncol=len(keys), frameon=False, fontsize=8, handlelength=3.5)
    fig.suptitle(title[0].upper() + title[1:], fontsize=10, color=INK)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_ib_vs_kl(summ, arch, out: Path, title_prefix: str = ""):
    import matplotlib.pyplot as plt

    rows = ["ib_same_state_ib", "ib_diff_state_loss"]
    methods = [m for m in METHODS if not summ[(summ.arch == arch) & (summ.method == m)].empty]
    fig, axes = plt.subplots(len(rows), len(methods), figsize=(3.0 * len(methods), 2.6 * len(rows) + 0.6),
                             sharex=True, sharey="row", squeeze=False, layout="constrained")
    dense = summ[(summ.arch == arch) & (summ.kind == "dense")]
    small = _series(summ, arch, "small", "none")
    for j, method in enumerate(methods):
        for i, m in enumerate(rows):
            ax = axes[i, j]
            _style(ax)
            ax.set_xscale("log")
            if not small.empty:
                ax.errorbar(small.ntp_kl_mean.clip(lower=1e-6), small[f"{m}_mean"], yerr=small[f"{m}_se"],
                            linestyle="--", linewidth=1.0, marker=SMALL_MARKER, markersize=6, color=REF,
                            markerfacecolor="white", markeredgecolor=REF, zorder=2)
                for _, r in small.iterrows():
                    ax.annotate(f"{int(round(100 * r.sparsity))}", (max(r.ntp_kl_mean, 1e-6), r[f"{m}_mean"]),
                                textcoords="offset points", xytext=(-4, 3), ha="right", fontsize=6, color=REF)
            if not dense.empty:
                ax.errorbar(dense.ntp_kl_mean.clip(lower=1e-6), dense[f"{m}_mean"], yerr=dense[f"{m}_se"],
                            linestyle="none", marker="*", markersize=10, color=INK, zorder=4)
            for arm, hollow in (("oneshot", True), ("retrained", False)):
                s = _series(summ, arch, arm, method)
                if s.empty or f"{m}_mean" not in s:
                    continue
                ax.errorbar(s.ntp_kl_mean.clip(lower=1e-6), s[f"{m}_mean"], yerr=s[f"{m}_se"], linestyle="none",
                            marker=MARKERS[method], markersize=6, color=COLORS[method],
                            markerfacecolor="white" if hollow else COLORS[method],
                            markeredgecolor=COLORS[method] if hollow else "white", markeredgewidth=1.2,
                            zorder=3)
                for _, r in s.iterrows():  # selective direct labels: % of block weights removed
                    ax.annotate(f"{int(round(100 * r.prunable_sparsity_mean))}", (max(r.ntp_kl_mean, 1e-6), r[f"{m}_mean"]),
                                textcoords="offset points", xytext=(4, 3), fontsize=6, color=INK2)
            if i == 0:
                ax.set_title(LABELS[method], fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(METRICS[m], fontsize=9, color=INK)
            if i == len(rows) - 1:
                ax.set_xlabel("Next-token KL (log)", fontsize=9, color=INK)
    from matplotlib.lines import Line2D

    # Neutral legend keys: fill = arm; the panel title and colour give the method.
    keys = [
        Line2D([], [], linestyle="none", marker="o", markersize=6, markerfacecolor="white", markeredgecolor=INK2,
               label="One-shot (hollow)"),
        Line2D([], [], linestyle="none", marker="o", markersize=6, markerfacecolor=INK2, markeredgecolor="white",
               label="Retrained (filled)"),
        Line2D([], [], linestyle="--", linewidth=1.0, marker=SMALL_MARKER, markersize=6, color=REF,
               markerfacecolor="white", label="Small dense (same nonzeros)"),
        Line2D([], [], linestyle="none", marker="*", markersize=10, color=INK, label="Dense"),
    ]
    fig.legend(handles=keys, loc="outside lower center", ncol=len(keys), frameon=False, fontsize=8, handlelength=3.5)
    fig.suptitle(f"{title_prefix}{ARCH_LABEL[arch]}: probe metrics against next-token quality "
                 "(labels = % of block weights removed)", fontsize=10, color=INK)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_mask_released(summ_all, out: Path):
    """Retrained pruned transformers: probe with the mask kept (solid) vs released (dashed)."""
    import matplotlib.pyplot as plt

    if "ibu_same_state_ib_mean" not in summ_all:
        return False
    tasks = [t for t in ("lattice", "othello")
             if summ_all[(summ_all.task == t) & summ_all.ibu_same_state_ib_mean.notna()].shape[0]]
    if not tasks:
        return False
    rows = [("same_state_ib", "R-IB"), ("diff_state_loss", "D-IB")]
    fig, axes = plt.subplots(len(rows), len(tasks), figsize=(3.6 * len(tasks), 2.6 * len(rows) + 0.7),
                             sharex=True, squeeze=False, layout="constrained")
    for j, task in enumerate(tasks):
        summ = summ_all[summ_all.task == task]
        ctrl = _control(summ, "gpt", "retrained")
        for i, (m, label) in enumerate(rows):
            ax = axes[i, j]
            _style(ax)
            for method in ("random", "magnitude", "wanda"):
                s = _series(summ, "gpt", "retrained", method)
                s = s[s[f"ibu_{m}_mean"].notna()]
                if s.empty or ctrl.empty:
                    continue
                x = np.r_[0.0, _bw(s)]
                for prefix, dashed in (("ib_", False), ("ibu_", True)):
                    y = np.r_[ctrl[f"ib_{m}_mean"].values, s[f"{prefix}{m}_mean"].values]
                    e = np.r_[ctrl[f"ib_{m}_se"].values, s[f"{prefix}{m}_se"].values]
                    _line(ax, x, y, e, COLORS[method], MARKERS[method], hollow=dashed, dashed=dashed,
                          label=f"{LABELS[method]}, mask {'released' if dashed else 'kept'}")
            if i == 0:
                ax.set_title(f"{task.capitalize()}, transformer, retrained", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(label, fontsize=9, color=INK)
            if i == len(rows) - 1:
                ax.set_xlabel("Block weights removed (%)", fontsize=9, color=INK)
                ax.set_xticks([0, 50, 75, 90])
    keys = [_key(COLORS[m], MARKERS[m], f"{LABELS[m]}, mask {'released' if d else 'kept'}", hollow=d, dashed=d)
            for m in ("random", "magnitude", "wanda") for d in (False, True)]  # one column per method
    fig.legend(handles=keys, loc="outside lower center", ncol=3, frameon=False, fontsize=8, handlelength=3.5)
    fig.suptitle("Probe with the pruning mask kept (solid) or released (dashed); 0% = dense model "
                 "given the same retraining", fontsize=10, color=INK)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


# Probe variants of fig5: (column prefix, label, line style, hollow markers)
FROZEN_VARIANTS = [
    ("ib_", "Pruned model; probe updates the kept weights (main probe)", "-", False),
    ("ibd_", "Dense model; probe updates the same weights, the rest frozen", "--", True),
    ("ibu_", "Pruned model; probe updates every weight", ":", True),
]


def fig_dense_frozen(summ_all, out: Path):
    """Lattice, retrained pruned transformers: does the main probe's gain need the pruned model?"""
    import matplotlib.pyplot as plt

    if "ibd_same_state_ib_mean" not in summ_all:
        return False
    summ = summ_all[summ_all.task == "lattice"]
    methods = [m for m in ("random", "magnitude", "wanda")
               if _series(summ, "gpt", "retrained", m).ibd_same_state_ib_mean.notna().any()]
    ctrl = _control(summ, "gpt", "retrained")
    if not methods or ctrl.empty:
        return False
    rows = [("same_state_ib", "R-IB"), ("diff_state_loss", "D-IB")]
    fig, axes = plt.subplots(len(rows), len(methods), figsize=(3.2 * len(methods), 2.6 * len(rows) + 0.9),
                             sharex=True, sharey="row", squeeze=False, layout="constrained")
    for j, method in enumerate(methods):
        s = _series(summ, "gpt", "retrained", method)
        s = s[s.ibd_same_state_ib_mean.notna()]
        x = np.r_[0.0, _bw(s)]
        for i, (m, label) in enumerate(rows):
            ax = axes[i, j]
            _style(ax)
            for prefix, _, ls, hollow in FROZEN_VARIANTS:
                if s[f"{prefix}{m}_mean"].isna().any():
                    continue
                # 0% = the dense model given the same retraining, which every variant shares.
                y = np.r_[ctrl[f"ib_{m}_mean"].values, s[f"{prefix}{m}_mean"].values]
                e = np.r_[ctrl[f"ib_{m}_se"].values, s[f"{prefix}{m}_se"].values]
                _line(ax, x, y, e, COLORS[method], MARKERS[method], hollow=hollow, linestyle=ls)
            if i == 0:
                ax.set_title(f"{LABELS[method]}, retrained", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(label, fontsize=9, color=INK)
            if i == len(rows) - 1:
                ax.set_xlabel("Block weights removed (%)", fontsize=9, color=INK)
                ax.set_xticks([0, 50, 75, 90])
    keys = [_key(INK2, "o", lab, hollow=hollow, linestyle=ls) for _, lab, ls, hollow in FROZEN_VARIANTS]
    fig.legend(handles=keys, loc="outside lower center", ncol=1, frameon=False, fontsize=8, handlelength=3.5)
    fig.suptitle("Lattice transformer: which weights the probe may update (mean ± SE over 3 seeds; "
                 "0% = dense model given the same retraining)", fontsize=10, color=INK)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def make_figures(out_dir: Path | None = None, results_csv: Path | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    out_dir = out_dir or (paths.root() / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_results(results_csv)
    df.to_csv(out_dir / "results.csv", index=False)
    summ_all = summarize_over_seeds(df)
    summ_all.to_csv(out_dir / "summary.csv", index=False)
    written = [out_dir / "results.csv", out_dir / "summary.csv"]
    for task, prefix, acc in (("lattice", "", "ntp_legal_set_acc"), ("othello", "othello_", "ntp_top1_legal")):
        summ = summ_all[summ_all.task == task]
        if summ.empty:
            continue
        name = "Othello: " if task == "othello" else ""
        metrics = [acc, "ib_same_state_ib", "ib_diff_state_loss"] + (["fit_acc_mean"] if task == "lattice" else [])
        p = out_dir / f"{prefix}fig1_vs_sparsity.png"
        fig_vs_sparsity(summ, metrics, p,
                        f"{name}next-token accuracy and probe metrics against sparsity (mean ± SE over 3 seeds)")
        written.append(p)
        p = out_dir / f"{prefix}fig3_dib_split.png"
        fig_vs_sparsity(summ, ["ib_diff_state_same_pseudo_state_loss", "ib_diff_state_diff_pseudo_state_loss",
                               "ib_dib_gap"], p,
                        f"{name}D-IB split by whether two positions share their legal next moves")
        written.append(p)
        for arch in ("gpt", "lstm"):
            if arch in set(summ.arch):
                p = out_dir / f"{prefix}fig2_ib_vs_kl_{arch}.png"
                fig_ib_vs_kl(summ, arch, p, title_prefix=name)
                written.append(p)
    p = out_dir / "fig4_mask_released.png"
    if fig_mask_released(summ_all, p):
        written.append(p)
    p = out_dir / "fig5_dense_frozen.png"
    if fig_dense_frozen(summ_all, p):
        written.append(p)
    return written
