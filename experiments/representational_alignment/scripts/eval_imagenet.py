"""ImageNet k-NN top-1 accuracy for (pruned) vision models -> appends to results/imagenet/<model>/<method>.csv.

    python scripts/eval_imagenet.py --model dinov3-vitb16 --method wanda-in --sparsity 0.5

Protocol (DINO, Caron et al. 2021): final-layer CLS token (after the last norm), L2-normalized,
cosine k-NN with k=20 and temperature-weighted voting (T=0.07).
  bank:    every image in the first N train shards of ILSVRC/imagenet-1k (~4.4k images per shard)
  queries: a class-stratified subset of the 50k validation images (seed 0)
Pruning is re-applied here (deterministic given method/sparsity/seed), so the model matches
the one whose features extract.py cached.
"""
import argparse
import io
import os
import time

import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import calib
from models import MODELS, load
from prune import METHODS, prune, sparsity_report

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=[m for m, (mod, _) in MODELS.items() if mod == "vision"])
p.add_argument("--method", default="none", choices=METHODS)
p.add_argument("--sparsity", type=float, default=0.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--train-shards", type=int, default=12, help="bank = first N of 294 train shards")
p.add_argument("--val-per-class", type=int, default=10)
p.add_argument("--k", type=int, default=20)
p.add_argument("--temperature", type=float, default=0.07)
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--out", default=None,
               help="default: results/imagenet/<model>/<method>.csv (one file per job: no concurrent appends)")
p.add_argument("--force", action="store_true", help="re-run even if this config already has a row in --out")
args = p.parse_args()
if args.method == "none":
    args.sparsity = 0.0
if args.method in ("zero", "ch-zero"):
    args.sparsity = 1.0
args.out = args.out or f"results/imagenet/{args.model}/{args.method}.csv"
if os.path.exists(args.out) and not args.force:
    done = pd.read_csv(args.out)
    if ((done.model == args.model) & (done.method == args.method) & (done.sparsity.round(4) == round(args.sparsity, 4))
            & (done.seed == args.seed)).any():
        print(f"skip: {args.model} {args.method}@{args.sparsity:.2f} seed{args.seed} already in {args.out}")
        raise SystemExit(0)


def shards(split, n, total):
    return [hf_hub_download("ILSVRC/imagenet-1k", f"data/{split}-{i:05d}-of-{total:05d}.parquet",
                            repo_type="dataset") for i in range(n)]


def read(paths):
    imgs, labels = [], []
    for path in paths:
        t = pq.read_table(path, columns=["image", "label"])
        imgs += [d["bytes"] for d in t.column("image").to_pylist()]
        labels += t.column("label").to_pylist()
    return imgs, torch.tensor(labels)


class Images(Dataset):
    def __init__(self, blobs, proc):
        self.blobs, self.proc = blobs, proc

    def __len__(self):
        return len(self.blobs)

    def __getitem__(self, i):
        im = Image.open(io.BytesIO(self.blobs[i])).convert("RGB")
        return self.proc(images=im, return_tensors="pt")["pixel_values"][0]


@torch.no_grad()
def embed(model, blobs, proc, device):
    dl = DataLoader(Images(blobs, proc), batch_size=args.batch_size, num_workers=args.workers)
    out = []
    for x in dl:
        o = model(pixel_values=x.to(device, model.dtype))
        cls = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
        out.append(F.normalize(cls.float(), dim=-1))
    return torch.cat(out)


@torch.no_grad()
def knn_top1(bank, bank_y, q, q_y, k, T, n_cls=1000, chunk=1024):
    correct = 0
    for i in range(0, len(q), chunk):
        sim, idx = (q[i:i + chunk] @ bank.T).topk(k, dim=1)
        votes = torch.zeros(sim.shape[0], n_cls, device=q.device)
        votes.scatter_add_(1, bank_y[idx], (sim / T).exp())
        correct += (votes.argmax(1) == q_y[i:i + chunk]).sum().item()
    return correct / len(q)


torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

t0 = time.time()
bank_blobs, bank_y = read(shards("train", args.train_shards, 294))
val_blobs, val_y = read(shards("validation", 14, 14))
g = torch.Generator().manual_seed(0)
keep = torch.cat([torch.nonzero(val_y == c).flatten()[torch.randperm(int((val_y == c).sum()), generator=g)[:args.val_per_class]]
                  for c in range(1000)])
val_blobs, val_y = [val_blobs[i] for i in keep.tolist()], val_y[keep]
print(f"bank={len(bank_blobs)} ({bank_y.unique().numel()} classes)  queries={len(val_blobs)}  ({time.time() - t0:.0f}s)")

model, proc, modality = load(args.model, device, dtype)
prune(model, args.method, args.sparsity, seed=args.seed,
      calib_batches=calib.batches(args.method, proc, modality, device))
achieved = sparsity_report(model)

t0 = time.time()
bank = embed(model, bank_blobs, proc, device)
q = embed(model, val_blobs, proc, device)
acc = knn_top1(bank, bank_y.to(device), q, val_y.to(device), args.k, args.temperature)
print(f"{args.model} {args.method}@{args.sparsity:.2f} seed{args.seed} achieved={achieved:.4f} "
      f"imagenet_knn_top1={acc:.4f} ({time.time() - t0:.0f}s)")

row = {"model": args.model, "method": args.method, "sparsity": args.sparsity, "seed": args.seed,
       "achieved_sparsity": achieved, "imagenet_knn_top1": acc, "k": args.k, "temperature": args.temperature,
       "n_bank": len(bank_blobs), "n_query": len(val_blobs)}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
pd.DataFrame([row]).to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
