"""Score alignment between cached feature files; appends rows to a CSV.

    python align.py --x features/qwen3-0.6b/*.pt --y features/dinov3-vitb16/none_s0.00_seed0.pt
"""
import argparse
import os

import pandas as pd
import torch

from metrics import VECTORIZED, all_layer_scores, best_layer_score, prepare, score_from_matrix

p = argparse.ArgumentParser()
p.add_argument("--x", nargs="+", required=True)
p.add_argument("--y", nargs="+", required=True)
p.add_argument("--metrics", nargs="+", default=["mutual_knn", "cka"])
p.add_argument("--topk", type=int, default=10)
p.add_argument("--pairing", default="max", choices=["max", "diag"],
               help="max over layer pairs (Huh et al.), or matched layers (pruned vs. own dense)")
p.add_argument("--fixed-from", default=None,
               help="dense-pair CSV (e.g. results/phase1_cross.csv): also score each pair at the layers that were "
                    "best for the dense versions of the two models -> score_fixed, layer_x_fixed, layer_y_fixed")
p.add_argument("--out", default="results/alignment.csv")
p.add_argument("--overwrite", action="store_true", help="replace --out instead of appending")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

dense_layers = {}  # (metric, model_a, model_b) -> (layer_a, layer_b), stored in both orientations
if args.fixed_from:
    ref = pd.read_csv(args.fixed_from)
    ref = ref[(ref.pairing == "max") & (ref.method_x == "none") & (ref.method_y == "none")]
    for r in ref.itertuples():
        dense_layers[(r.metric, r.model_x, r.model_y)] = (int(r.layer_x), int(r.layer_y))
        dense_layers[(r.metric, r.model_y, r.model_x)] = (int(r.layer_y), int(r.layer_x))


def load(path):
    try:
        d = torch.load(path, map_location="cpu")
    except Exception as e:
        raise RuntimeError(f"failed to load {path}") from e
    d["feats"] = prepare(d["feats"].to(device))
    return d


ys = [load(f) for f in args.y]
rows = []
for fx in args.x:
    x = load(fx)
    for y in ys:
        for m in args.metrics:
            kw = {"topk": args.topk} if m == "mutual_knn" else {}
            fixed = (None, None, None)
            if m in VECTORIZED:
                S = all_layer_scores(x["feats"], y["feats"], m, **kw)
                score, (i, j) = score_from_matrix(S, args.pairing)
                if args.fixed_from:
                    fi, fj = dense_layers[(m, x["model"], y["model"])]
                    fixed = (S[fi, fj].item(), fi, fj)
            else:
                assert not args.fixed_from, f"--fixed-from needs a vectorized metric, not {m}"
                score, (i, j) = best_layer_score(x["feats"], y["feats"], m, pairing=args.pairing, **kw)
            row = {"metric": m, "score": score, "pairing": args.pairing, "layer_x": i, "layer_y": j,
                   "topk": args.topk if m == "mutual_knn" else None}
            if args.fixed_from:
                row.update(score_fixed=fixed[0], layer_x_fixed=fixed[1], layer_y_fixed=fixed[2])
            for tag, d in (("x", x), ("y", y)):
                for k in ("model", "method", "sparsity", "seed", "achieved_sparsity", "lm_loss",
                          "wikitext_ppl", "wikitext_bpb", "nonfinite_frac", "eval_set"):
                    row[f"{k}_{tag}"] = d.get(k)
            rows.append(row)
            print(f"{x['model']}/{x['method']}@{x['sparsity']:.2f} vs {y['model']}/{y['method']}@{y['sparsity']:.2f}"
                  f"  {m}={score:.4f}  layers=({i},{j})" + (f"  fixed={fixed[0]:.4f} @({fixed[1]},{fixed[2]})" if fixed[0] is not None else ""))

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
append = os.path.exists(args.out) and not args.overwrite
pd.DataFrame(rows).to_csv(args.out, mode="a" if append else "w", header=not append, index=False)
