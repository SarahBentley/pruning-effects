"""Paired item-bootstrap of cross-modal alignment at the fixed (dense-best) layers.

    python bootstrap.py --features features --family llm      # pruned + dense Qwen3 vs. dense ViT-7B, eval set 0
    python bootstrap.py --features features_set1 --family vit # pruned + dense DINOv3 vs. dense Qwen3-14B, eval set 1

For every feature file of the family in --features (dense `none` and every pruned config except `zero`), the score
against the dense partner (--partner, default the headline model of the other family) is recomputed on B bootstrap
resamples of the N eval items. The resamples are drawn once per run and shared by every model, so any difference
between two configs (pruned vs. its dense parent, pruned vs. the dense family at the same size, ...) can be
bootstrapped per draw: its SE is the sd over draws of the difference (a paired bootstrap).

Resampling is with replacement. A duplicated item would be its own nearest neighbour, which inflates mutual k-NN,
so in each draw every pair of copies of the same item is masked out of both models' k-NN (like the diagonal).
CKA (biased HSIC, linear kernel) is computed on the resampled Gram matrices as is.

Layers are the fixed ones (`score_fixed` in results/phase2*_cross_*.csv): the dense pair's best layers from
results/phase1_cross.csv. Features are prepared as in align.py (outlier clamp over all layers, then L2 per layer).
With no resampling the scores equal `score_fixed` (checked at the end of the run).

Output: results/bootstrap/<features>_<family>.npz with, per metric, `keys` (model|method|sparsity|seed),
`full` [C] (all items) and `boot` [B, C].
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from metrics import prepare

p = argparse.ArgumentParser()
p.add_argument("--features", default="features")
p.add_argument("--family", required=True, choices=["llm", "vit"])
p.add_argument("--partner", default=None, help="dense partner model (default: qwen3-14b for vit, dinov3-vit7b16 for llm)")
p.add_argument("--metrics", nargs="+", default=["mutual_knn", "cka"])
p.add_argument("--B", type=int, default=1000)
p.add_argument("--topk", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--models", nargs="+", default=None, help="only these models' feature files (default: every model of the family)")
p.add_argument("--include-zero", action="store_true", help="also the embeddings-only `zero` configs")
p.add_argument("--out", default=None)
args = p.parse_args()
prefix = "qwen3-" if args.family == "llm" else "dinov3-"
partner = args.partner or ("dinov3-vit7b16" if args.family == "llm" else "qwen3-14b")
out = args.out or f"results/bootstrap/{os.path.basename(args.features.rstrip('/'))}_{args.family}.npz"
dev = "cuda" if torch.cuda.is_available() else "cpu"

p1 = pd.read_csv("results/phase1_cross.csv")


def fixed_layers(metric, model):
    """(layer of `model`, layer of `partner`) at the dense pair's best layers. phase1_cross: x = Qwen3, y = DINOv3."""
    llm, vit = (model, partner) if args.family == "llm" else (partner, model)
    r = p1[(p1.metric == metric) & (p1.model_x == llm) & (p1.model_y == vit)].iloc[0]
    lx, ly = int(r.layer_x), int(r.layer_y)
    return (lx, ly) if args.family == "llm" else (ly, lx)


def gram(path, layers):
    """{layer: N x N Gram matrix of the prepared, L2-normalized features at that layer} for one feature file."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    feats = prepare(d["feats"].to(dev))
    g = {}
    for l in set(layers):
        z = F.normalize(feats[:, l], dim=-1)
        g[l] = z @ z.T
    meta = (d["model"], d["method"], round(float(d["sparsity"]), 4), int(d["seed"]))
    del feats, d
    return g, meta


files = sorted(f for f in glob.glob(f"{args.features}/{prefix}*/*.pt") if (args.include_zero or not os.path.basename(f).startswith("zero_"))
               and (args.models is None or f.split("/")[-2] in args.models))
t0 = time.time()
# Gram matrices: one per (file, fixed layer), plus the partner's at every layer it is paired at
grams, keys = {m: [] for m in args.metrics}, {m: [] for m in args.metrics}
plays = {m: [] for m in args.metrics}  # partner layer per config
need_partner = set()
for i, f in enumerate(files):
    model = f.split("/")[-2]
    lay = {m: fixed_layers(m, model) for m in args.metrics}
    g, meta = gram(f, [lay[m][0] for m in args.metrics])
    for m in args.metrics:
        grams[m].append(g[lay[m][0]])
        keys[m].append("|".join(map(str, meta)))
        plays[m].append(lay[m][1])
        need_partner.add(lay[m][1])
    if i % 50 == 0:
        print(f"loaded {i + 1}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
pg, _ = gram(f"{args.features}/{partner}/none_s0.00_seed0.pt", sorted(need_partner))
N = pg[next(iter(pg))].shape[0]
print(f"{len(files)} configs, N={N}, partner {partner} layers {sorted(need_partner)} ({time.time() - t0:.0f}s)", flush=True)


def knn_mask(K, same):
    """K: [..., n, n] Gram; same: [n, n] bool, True where two rows are the same item (incl. the diagonal)."""
    K = K.masked_fill(same, -1e8)
    idx = K.topk(args.topk, dim=-1).indices
    return torch.zeros_like(K).scatter_(-1, idx, 1.0)


def centered(K):
    return K - K.mean(-1, keepdim=True) - K.mean(-2, keepdim=True) + K.mean((-2, -1), keepdim=True)


def scores(metric, X, P, idx):
    """X: [C, N, N] config Grams, P: [C, N, N] partner Grams (matching layer), idx: [n] resample -> [C] scores."""
    Xs, Ps = X[:, idx][:, :, idx], P[:, idx][:, :, idx]
    if metric == "mutual_knn":
        same = idx[:, None] == idx[None, :]
        return (knn_mask(Xs, same) * knn_mask(Ps, same)).sum((-2, -1)) / (len(idx) * args.topk)
    Xc, Pc = centered(Xs), centered(Ps)
    return (Xc * Pc).sum((-2, -1)) / (torch.sqrt((Xc * Xc).sum((-2, -1)) * (Pc * Pc).sum((-2, -1))) + 1e-6)


gen = torch.Generator(device="cpu").manual_seed(args.seed)
draws = [torch.randint(0, N, (N,), generator=gen).to(dev) for _ in range(args.B)]
res = {}
for m in args.metrics:
    C = len(keys[m])
    full, boot = torch.zeros(C), torch.zeros(args.B, C)
    chunk = max(1, int(2e9 // (N * N * 4 * 6)))  # configs per batch, bounded GPU memory
    for s in range(0, C, chunk):
        X = torch.stack(grams[m][s:s + chunk])
        P = torch.stack([pg[l] for l in plays[m][s:s + chunk]])
        full[s:s + chunk] = scores(m, X, P, torch.arange(N, device=dev)).cpu()
        for b, idx in enumerate(draws):
            boot[b, s:s + chunk] = scores(m, X, P, idx).cpu()
        del X, P
    res[m] = (np.array(keys[m]), full.numpy(), boot.numpy())
    print(f"{m}: {C} configs x {args.B} draws ({time.time() - t0:.0f}s)", flush=True)

os.makedirs(os.path.dirname(out), exist_ok=True)
np.savez_compressed(out, partner=partner, N=N, B=args.B, seed=args.seed,
                    **{f"{m}_{k}": v for m in res for k, v in zip(("keys", "full", "boot"), res[m])})
print("saved", out)

# check: no-resampling scores = score_fixed from the alignment CSVs (pruned rows) / phase1 (dense rows)
tag = os.path.basename(args.features.rstrip("/")).removeprefix("features")
tag = f"_{tag.lstrip('_')}" if tag else ""
csvs = [f"results/phase2{tag}_cross_{args.family}.csv", f"results/phase2{tag}_heldout_{args.family}.csv"]
ref = pd.concat([pd.read_csv(c) for c in csvs if os.path.exists(c)])
ref = ref[ref.model_y == partner]
for m in args.metrics:
    r = ref[ref.metric == m].assign(key=lambda d: d.model_x + "|" + d.method_x + "|" + d.sparsity_x.round(4).astype(str)
                                    + "|" + d.seed_x.astype(str)).set_index("key").score_fixed
    k, full, _ = res[m]
    s = pd.Series(full, index=k)
    common = s.index.intersection(r.index)
    if len(common):
        print(f"check {m}: {len(common)} configs, max |bootstrap full - score_fixed| = {(s[common] - r[common]).abs().max():.2e}")
