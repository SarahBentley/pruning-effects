"""Alignment and task performance against sparsity, on two y-axes, one panel per model size: where does each collapse?

    python plot_dualaxis.py [--metric mutual_knn|cka]

Left axis (blue): alignment with the headline dense partner at the fixed layers (pruned Qwen3 vs. dense ViT-7B,
pruned DINOv3 vs. dense Qwen3-14B), eval set 0. Right axis (orange): performance degradation, up = worse, as in the other
performance plots: WikiText-2 perplexity (Qwen3; log scale) or ImageNet error, 1 - k-NN top-1 (DINOv3). Sparsity 0 is the dense model.
x = target sparsity (unstructured) or channel fraction c (MLP channel pruning). Random / channel random: mean over 3
seeds for alignment and accuracy, median for perplexity.

Outputs: figures/pruning_dualaxis_{llm,vit}[_channel]_<metric>.png
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--metric", default="mutual_knn", choices=["mutual_knn", "cka"])
p.add_argument("--out", default="figures")
args = p.parse_args()
MET = args.metric
MNAME = {"mutual_knn": "mutual k-NN", "cka": "CKA"}[MET]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
ALIGN, PERF = "#1b64be", "#e8690f"
NICE = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B",
        "qwen3-14b": "Qwen3-14B", "dinov3-vits16": "ViT-S", "dinov3-vits16plus": "ViT-S+", "dinov3-vitb16": "ViT-B",
        "dinov3-vitl16": "ViT-L", "dinov3-vith16plus": "ViT-H+", "dinov3-vit7b16": "ViT-7B"}
LABEL = {"magnitude": "magnitude", "wanda-c4": "Wanda-C4", "wanda-in": "Wanda-IN", "random": "random",
         "ch-magnitude": "channel magnitude", "ch-wanda-c4": "channel Wanda-C4", "ch-wanda-in": "channel Wanda-IN",
         "ch-random": "channel random"}
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False})

p1 = pd.read_csv("results/prh_cross.csv")
p1 = p1[p1.metric == MET]
acc = pd.concat([pd.read_csv(f) for f in glob.glob("results/imagenet/*/*.csv")])
acc = acc.groupby(["model", "method", "sparsity", "seed"], as_index=False).imagenet_knn_top1.last()


def family(fam):
    if fam == "llm":
        models = [m for m in NICE if m.startswith("qwen3")]
        d = pd.read_csv("results/pruning_cross_llm.csv")
        d = d[(d.metric == MET) & (d.model_y == "dinov3-vit7b16")]
        g = d.groupby(["model_x", "method_x", "sparsity_x"]).agg(align=("score_fixed", "mean"), perf=("wikitext_ppl_x", "median"))
        dense = p1[p1.model_y == "dinov3-vit7b16"].set_index("model_x")
        dense = pd.DataFrame({"align": dense.score, "perf": dense.wikitext_ppl_x})
        return models, g, dense, "WikiText-2 perplexity (log)", "the dense vision model (DINOv3-7B)"
    models = [m for m in NICE if m.startswith("dinov3")]
    d = pd.read_csv("results/pruning_cross_vit.csv")
    d = d[(d.metric == MET) & (d.model_y == "qwen3-14b")]
    a = 1 - acc.groupby(["model", "method", "sparsity"]).imagenet_knn_top1.mean()  # error rate
    a.index = a.index.set_names(["model_x", "method_x", "sparsity_x"])
    g = d.groupby(["model_x", "method_x", "sparsity_x"]).agg(align=("score_fixed", "mean")).join(a.rename("perf"))
    dense = p1[p1.model_x == "qwen3-14b"].set_index("model_y")
    dense = pd.DataFrame({"align": dense.score,
                          "perf": 1 - acc[acc.method == "none"].set_index("model").imagenet_knn_top1})
    return models, g, dense, "ImageNet error (1 − k-NN top-1)", "the dense language model (Qwen3-14B)"


def figure(fam, channel):
    models, g, dense, plabel, partner = family(fam)
    x4 = "c4" if fam == "llm" else "in"
    meths = [f"ch-magnitude", f"ch-wanda-{x4}", "ch-random"] if channel else ["magnitude", f"wanda-{x4}", "random"]
    fig, axes = plt.subplots(len(meths), len(models), figsize=(2.35 * len(models), 2.0 * len(meths)), squeeze=False,
                             sharex=True, layout="constrained")
    # shared y ranges per family, so panels compare at a glance
    sub = g[g.index.get_level_values(1).isin(meths)]
    alo, ahi = min(sub["align"].min(), dense["align"].min()), max(sub["align"].max(), dense["align"].max())
    apad = 0.06 * (ahi - alo)
    if fam == "llm":
        plo, phi = np.log10(dense.perf.loc[models].min()) - 0.2, np.log10(sub.perf.max()) + 0.2
    else:
        plo, phi = 0.1, 1.03
    for r, meth in enumerate(meths):
        for c, m in enumerate(models):
            ax = axes[r, c]
            e = g.loc[(m, meth)].sort_index()
            x = np.r_[0.0, e.index.values]
            ya, yp = np.r_[dense["align"][m], e["align"].values], np.r_[dense.perf[m], e.perf.values]
            ax.plot(x, ya, color=ALIGN, lw=1.5, marker="o", ms=3.2, zorder=3)
            ax.set_ylim(alo - apad, ahi + apad)
            ax.tick_params(axis="y", colors=ALIGN)
            ax.grid(color=GRID, lw=0.7)
            ax2 = ax.twinx()
            ax2.plot(x, np.log10(yp) if fam == "llm" else yp, color=PERF, lw=1.5, ls="--", marker="s", ms=3, zorder=2)
            if fam == "llm":
                ax2.set_ylim(plo, phi)  # up = worse, like the other performance plots
                ticks = [t for t in range(int(np.ceil(plo)), int(np.floor(phi)) + 1)]
                ax2.set_yticks(ticks, [f"$10^{{{t}}}$" for t in ticks])
            else:
                ax2.set_ylim(plo, phi)
            ax2.tick_params(axis="y", colors=PERF)
            ax2.spines["right"].set_color(PERF)
            ax.spines["left"].set_color(ALIGN)
            if c != len(models) - 1:
                ax2.set_yticklabels([])
            if c != 0:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_title(NICE[m], fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(f"{LABEL[meth]}\nalignment ({MNAME})", color=INK)
            if c == len(models) - 1 and r == len(meths) // 2:
                ax2.set_ylabel(plabel, color=PERF)
            ax.set_xlim(-0.03, 0.93)
            ax.set_xticks([0, 0.25, 0.5, 0.75])
    for ax in axes[-1]:
        ax.set_xlabel("channel fraction c" if channel else "sparsity")
    fam_name = "Qwen3" if fam == "llm" else "DINOv3"
    kind = "MLP channel pruning" if channel else "unstructured pruning"
    fig.suptitle(f"Pruned {fam_name}, {kind}: alignment with {partner} (blue, left axis) vs. "
                 f"{'perplexity' if fam == 'llm' else 'ImageNet error'} (orange, right axis; up = worse)", fontsize=10)
    os.makedirs(args.out, exist_ok=True)
    name = f"{args.out}/pruning_dualaxis_{fam}{'_channel' if channel else ''}_{MET}.png"
    for ext in ("png", "pdf"):
        fig.savefig(name[:-3] + ext, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


for fam in ("llm", "vit"):
    for ch in (False, True):
        figure(fam, ch)
