"""PRH-replication figure: alignment of each dense Qwen3 to the largest DINOv3 (ViT-7B) vs. LM performance (1 - bpb).

    python scripts/plot_prh_vit7b.py [--vit dinov3-vit7b16]
    -> figures/prh_vs_vit7b.{png,pdf}   panels: mutual k-NN (k=10) | linear CKA; max over layer pairs
Points: eval set 0 (the values in the PRH-replication tables). Error bars: sd over eval sets 0-2 (n = 3).
x: 1 - WikiText-2 bits-per-byte (PRH-replication protocol).
Also prints the within-family alignment matrices (results/prh_{llm,vit}.csv) as markdown.
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

from models import MODELS

p = argparse.ArgumentParser()
p.add_argument("--vit", default="dinov3-vit7b16")
p.add_argument("--out", default="figures")
args = p.parse_args()

INK, MUTED, GRID, BLUE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#1b64be"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
llms = [m for m in MODELS if m.startswith("qwen3-")]
vits = [m for m in MODELS if m.startswith("dinov3-")]
NICE = {"qwen3-0.6b": "0.6B", "qwen3-1.7b": "1.7B", "qwen3-4b": "4B", "qwen3-8b": "8B", "qwen3-14b": "14B",
        "dinov3-vits16": "S", "dinov3-vits16plus": "S+", "dinov3-vitb16": "B", "dinov3-vitl16": "L",
        "dinov3-vith16plus": "H+", "dinov3-vit7b16": "7B"}

# set 0: results/prh_cross.csv; sets 1/2 and COCO-5k: the dense pairs in results/pruning_<set>_dense.csv
sets = {0: "results/prh_cross.csv", 1: "results/pruning_set1_dense.csv", 2: "results/pruning_set2_dense.csv"}
d = pd.concat([pd.read_csv(f).assign(eval_set=k) for k, f in sets.items()])
d = d[(d.model_y == args.vit) & d.model_x.isin(llms)]
bpb = d[d.eval_set == 0].groupby("model_x").wikitext_bpb_x.first()
coco = pd.read_csv("results/pruning_coco5k_dense.csv")
coco = coco[(coco.model_y == args.vit) & coco.model_x.isin(llms)]

fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
for ax, (metric, name) in zip(axes, [("mutual_knn", "Mutual k-NN (k=10)"), ("cka", "Linear CKA")]):
    e = d[d.metric == metric]
    s0 = e[e.eval_set == 0].set_index("model_x").score.loc[llms]
    sd = e.groupby("model_x").score.std().loc[llms]
    x = 1 - bpb.loc[llms]
    ax.plot(x, s0, color=BLUE, lw=1.5, zorder=2)
    ax.errorbar(x, s0, yerr=sd, fmt="o", ms=6, color=BLUE, mec="white", mew=0.8, ecolor=MUTED, elinewidth=1,
                capsize=3, zorder=3)
    for m in llms:
        ax.annotate(f"Qwen3-{NICE[m]}", (x[m], s0[m]), xytext=(-52, 7) if m == "qwen3-8b" else (5, -11),
                    textcoords="offset points", fontsize=7.5,
                    color=MUTED)
    # COCO-5k reference (same models, same protocol, max over layer pairs), deliberately light
    cc = coco[coco.metric == metric].set_index("model_x").score.loc[llms]
    ax.plot(x, cc, color=MUTED, lw=1.0, ls=":", marker="o", ms=3, mfc="white", mec=MUTED, alpha=0.8, zorder=1)
    ax.annotate("COCO-5k", (x[llms[-1]], cc[llms[-1]]), xytext=(5, 0), textcoords="offset points", fontsize=7,
                color=MUTED, va="center")
    ax.set_xlabel("LM performance: 1 − bits-per-byte (WikiText-2)")
    ax.set_ylabel(f"{name} to DINOv3 ViT-{NICE[args.vit]}")
    ax.grid(color=GRID, lw=0.8)
    ax.set_xlim(x.min() - 0.02, x.max() + 0.04)
fig.suptitle(f"Dense Qwen3 vs. DINOv3 ViT-{NICE[args.vit]} (WIT, max over layer pairs; error bars: sd over 3 eval sets;"
             " dotted: COCO-5k)",
             fontsize=9, color=INK)
fig.tight_layout()
os.makedirs(args.out, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(args.out, f"prh_vs_vit7b.{ext}"), dpi=200, bbox_inches="tight")
print(f"saved {args.out}/prh_vs_vit7b.png/.pdf")

# --- within-family alignment matrices (eval set 0, max over layer pairs) ---
for fam, models, f in [("Qwen3", llms, "results/prh_llm.csv"), ("DINOv3", vits, "results/prh_vit.csv")]:
    w = pd.read_csv(f)
    for metric in ("mutual_knn", "cka"):
        e = w[w.metric == metric]
        M = pd.DataFrame(index=models, columns=models, dtype=float)
        for _, r in e.iterrows():
            M.loc[r.model_x, r.model_y] = M.loc[r.model_y, r.model_x] = r.score
        print(f"\n{fam} {metric}\n| | " + " | ".join(NICE[m] for m in models) + " |")
        print("|---" * (len(models) + 1) + "|")
        for a in models:
            print(f"| {NICE[a]} | " + " | ".join("—" if a == b else f"{M.loc[a, b]:.3f}" for b in models) + " |")
