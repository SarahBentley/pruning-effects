"""Phase-1 figures: dense Qwen3 x DINOv3 alignment (replication of Huh et al. Fig. 3).

    python plot_phase1.py [--metric mutual_knn|cka]   -> figures/phase1_<metric>.{png,pdf}

Left:  cross-modal alignment vs. LM score (1 - bits-per-byte on WikiText-2), one line per ViT.
Right: LLM x ViT alignment grid.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import MODELS

p = argparse.ArgumentParser()
p.add_argument("--csv", default="results/phase1_cross.csv")
p.add_argument("--metric", default="mutual_knn", choices=["mutual_knn", "cka"])
p.add_argument("--out", default="figures")
args = p.parse_args()

df = pd.read_csv(args.csv)
df = df[(df.metric == args.metric) & (df.method_x == "none") & (df.method_y == "none")]
order = list(MODELS)  # registry is ordered small -> large within each family
llms = [m for m in order if m in set(df.model_x)]
vits = [m for m in order if m in set(df.model_y)]

# ordinal single-hue ramp (light -> dark = small -> large ViT); markers are the secondary encoding
BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
label = {"mutual_knn": "Mutual k-NN alignment (k=10)", "cka": "Linear CKA"}[args.metric]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, (ax, axh) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.3, 1]})

# --- left: alignment vs LM score -----------------------------------------------
lm = df.groupby("model_x").wikitext_bpb_x.first()
ends = []
spread = [round(i * (len(BLUES) - 1) / max(len(vits) - 1, 1)) for i in range(len(vits))]
for k, v in enumerate(vits):
    d = df[df.model_y == v].set_index("model_x").loc[llms]
    x = 1 - lm.loc[llms].values
    ax.plot(x, d.score.values, color=BLUES[spread[k]], lw=2, marker=MARKERS[k], ms=7,
            mec="white", mew=1.5, label=v.replace("dinov3-", ""))
    ends.append((d.score.values[-1], x[-1], v.replace("dinov3-", "")))
# direct labels at line ends, nudged apart so close endpoints don't overlap
ends.sort()
gap = 0.045 * (df.score.max() - df.score.min() + 1e-9) / 0.7
ys = [e[0] for e in ends]
for i in range(1, len(ys)):
    ys[i] = max(ys[i], ys[i - 1] + gap)
for (y0, x0, name), y in zip(ends, ys):
    ax.text(x0, y, "  " + name, va="center", ha="left", fontsize=8, color=INK)
for m in llms:  # name the LLM at each x position, once, under the axis
    ax.annotate(m.replace("qwen3-", ""), (1 - lm[m], 0), xycoords=("data", "axes fraction"),
                xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color=MUTED)
ax.set_xlabel("LM score: 1 − bits-per-byte (WikiText-2), Qwen3 Base")
ax.set_ylabel(label)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.legend(title="DINOv3", frameon=False, fontsize=8, title_fontsize=8, loc="upper left")
ax.margins(x=0.12, y=0.15)

# --- right: grid ----------------------------------------------------------------
M = df.pivot_table(index="model_x", columns="model_y", values="score").loc[llms, vits].values
im = axh.imshow(M, cmap="Blues", aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        dark = M[i, j] > M.min() + 0.6 * (M.max() - M.min())
        axh.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=7,
                 color="white" if dark else INK)
axh.set_xticks(range(len(vits)), [v.replace("dinov3-", "") for v in vits], rotation=30, ha="right")
axh.set_yticks(range(len(llms)), llms)
axh.set_xlabel("DINOv3 (small → large)")
for s in axh.spines.values():
    s.set_visible(False)
fig.colorbar(im, ax=axh, fraction=0.046, pad=0.04, label=label)

fig.tight_layout()
os.makedirs(args.out, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(args.out, f"phase1_{args.metric}.{ext}"), dpi=200, bbox_inches="tight")
print(f"saved {args.out}/phase1_{args.metric}.png/.pdf")
