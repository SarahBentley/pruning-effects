"""Load a model, prune it, and cache layerwise features on the WIT image-caption pairs.

    python scripts/extract.py --model qwen3-0.6b --method wanda-c4 --sparsity 0.5
    -> features/qwen3-0.6b/wanda_s0.50_seed0.pt
"""
import argparse
import os
import time

import torch
from PIL import Image
from tqdm import trange

import calib
from evals import wikitext2
from models import MODELS, features, load, model_inputs
from prune import METHODS, prune, sparsity_report

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=list(MODELS))
p.add_argument("--method", default="none", choices=METHODS)
p.add_argument("--sparsity", type=float, default=0.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n", type=int, default=1024, help="number of eval pairs")
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--revision", default="wit_1024", help="minhuh/prh eval subset")
p.add_argument("--calib-revision", default="wit_4096", help="WIT split eval sets 1/2 are drawn from")
p.add_argument("--n-calib", type=int, default=128)
p.add_argument("--eval-set", default="0",
               help="0 = wit_1024; 1, 2 = disjoint sets from wit_4096 (calib.eval_set), for eval-set error bars; "
                    "coco5k = COCO Karpathy 5k test (first caption; Balestriero & LeCun 2026)")
p.add_argument("--out", default=None, help="default: features (set 0) or features_set<k>")
p.add_argument("--force", action="store_true")
p.add_argument("--no-ppl", action="store_true", help="skip WikiText-2 eval (language models)")
args = p.parse_args()
args.eval_set = int(args.eval_set) if args.eval_set.isdigit() else args.eval_set
if args.eval_set == "coco5k":
    args.n = 5000
args.out = args.out or {0: "features", "coco5k": "features_coco5k"}.get(args.eval_set, f"features_set{args.eval_set}")
if args.eval_set != 0:
    args.no_ppl = True  # perplexity doesn't depend on the eval set: it's in the set-0 files

if args.method == "none":
    args.sparsity = 0.0
if args.method in ("zero", "ch-zero"):
    args.sparsity = 1.0
path = os.path.join(args.out, args.model, f"{args.method}_s{args.sparsity:.2f}_seed{args.seed}.pt")
if os.path.exists(path) and not args.force:
    print(f"exists, skipping: {path}")
    raise SystemExit

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
model, proc, modality = load(args.model, device, dtype)
key = "text" if modality == "language" else "image"


def get(row):
    return row["text"][0] if key == "text" else row["image"]


ds = calib.eval_set(args.eval_set, n=args.n, revision=args.revision, calib_revision=args.calib_revision,
                    n_calib=args.n_calib)
data = [get(r) for r in ds]

# --- prune ------------------------------------------------------------------
calib_batches = calib.batches(args.method, proc, modality, device, n_eval=1024 if args.eval_set == "coco5k" else args.n,
                              n_calib=args.n_calib,
                              bs=args.batch_size, revision=args.revision, calib_revision=args.calib_revision)
t0 = time.time()
prune(model, args.method, args.sparsity, calib_batches=calib_batches, seed=args.seed)
achieved = sparsity_report(model)
print(f"{args.model} {args.method} target={args.sparsity:.2f} achieved={achieved:.4f} ({time.time() - t0:.1f}s)")

# --- extract ----------------------------------------------------------------
feats, losses = [], []
for i in trange(0, len(data), args.batch_size):
    batch = data[i:i + args.batch_size]
    if modality == "vision":  # coco5k stores image paths; open lazily
        batch = [Image.open(x) if isinstance(x, str) else x for x in batch]
    f, loss = features(model, modality, model_inputs(proc, modality, batch, device))
    feats.append(f)
    if loss is not None:
        losses.append(loss)

# --- task performance ---------------------------------------------------------
perf = {"wikitext_ppl": None, "wikitext_bpb": None}
if modality == "language" and not args.no_ppl:
    t0 = time.time()
    perf = wikitext2(model, proc, device)
    print(f"wikitext-2 ppl={perf['wikitext_ppl']:.3f} bpb={perf['wikitext_bpb']:.4f} ({time.time() - t0:.1f}s)")

feats = torch.cat(feats)  # [N, L, D]
nonfinite = (~torch.isfinite(feats)).float().mean().item()
if nonfinite > 0:
    print(f"WARNING: {nonfinite:.2%} of feature values are NaN/inf")

if modality == "vision" and dtype == torch.bfloat16:
    # ViT features are CLS tokens of a bf16 model, upcast: storing them as bf16 is exact and halves the file.
    # (LLM features are fp32 means over tokens: they carry real extra precision, so they stay fp32.)
    feats = feats.to(torch.bfloat16)

out = {
    **perf,
    "feats": feats,
    "nonfinite_frac": nonfinite,
    "model": args.model, "modality": modality,
    "method": args.method, "sparsity": args.sparsity, "seed": args.seed,
    "achieved_sparsity": achieved,
    "lm_loss": torch.cat(losses).mean().item() if losses else None,
    "revision": args.revision, "n": args.n, "eval_set": args.eval_set,
}
os.makedirs(os.path.dirname(path), exist_ok=True)
tmp = path + ".tmp"  # write then rename: a killed job or full disk never leaves a partial file at `path`
torch.save(out, tmp)
os.replace(tmp, path)
print(f"saved {tuple(out['feats'].shape)} -> {path}" + (f"  lm_loss={out['lm_loss']:.3f}" if losses else ""))
