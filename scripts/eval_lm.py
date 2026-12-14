"""Downstream-task accuracy for (pruned) language models, as in Huh et al. (2024, Fig. 4).
Appends one row per config to results/<task>/<model>/<method>.csv.

    python scripts/eval_lm.py --model qwen3-14b --method wanda-c4 --sparsity 0.5            # HellaSwag
    python scripts/eval_lm.py --model qwen3-14b --tasks gsm8k                               # GSM8K (not in the sweep)

Protocol: EleutherAI lm-evaluation-harness (`lm_eval`). The paper does not state its protocol, and there are no
published HellaSwag numbers for Qwen3-Base, so the dense models are run here too, with the same pipeline.
  hellaswag: zero-shot (lm_eval's default), acc_norm (length-normalized log-likelihood of the 4 endings; chance 25%),
             all 10,042 items of the validation split. --subset N: a fixed random N items instead (seed 0).
  gsm8k:     5-shot (Open LLM Leaderboard v1 setting), greedy (at most 256 new tokens), exact match on the test split
             (1,319 items); `strict-match` ("#### <n>" answer format) and `flexible-extract` (last number in the output).
             Few-shot examples come from the training split, sampled by lm_eval with its default seed (1234).
Pruning is re-applied here (deterministic given method/sparsity/seed, same calibration as eval_imagenet.py),
so the model matches the one whose features extract.py cached.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

import calib
from models import MODELS, load
from prune import METHODS, prune, sparsity_report

FEWSHOT = {"hellaswag": 0, "gsm8k": 5}
N_ITEMS = {"hellaswag": 10042, "gsm8k": 1319}


def hellaswag_subset(n, seed=0):
    """Fixed item indices into the HellaSwag validation split (sorted)."""
    return sorted(np.random.default_rng(seed).choice(N_ITEMS["hellaswag"], n, replace=False).tolist())


p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=[m for m, (mod, _) in MODELS.items() if mod == "language"])
p.add_argument("--method", default="none", choices=METHODS)
p.add_argument("--sparsity", type=float, default=0.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tasks", nargs="+", default=["hellaswag"], choices=list(FEWSHOT))
p.add_argument("--subset", type=int, default=0, help="hellaswag: a fixed random subset of this many items (0 = all)")
p.add_argument("--batch-size", default="auto", help="HellaSwag (log-likelihood) batch size")
p.add_argument("--gen-batch-size", type=int, default=32, help="GSM8K (generation) batch size")
p.add_argument("--limit", type=int, default=None, help="smoke tests only: first N items")
p.add_argument("--force", action="store_true", help="re-run even if this config already has a row")
args = p.parse_args()
if args.method == "none":
    args.sparsity = 0.0
if args.method in ("zero", "ch-zero"):
    args.sparsity = 1.0


def subset_name(task):
    if args.limit:
        return f"first{args.limit}"
    return f"seed0_{args.subset}" if task == "hellaswag" and args.subset else "full"


def out_path(task):
    return f"results/{task}/{args.model}/{args.method}.csv"


def done(task):
    path = out_path(task)
    if args.force or not os.path.exists(path):
        return False
    d = pd.read_csv(path)
    return ((d.model == args.model) & (d.method == args.method) & (d.sparsity.round(4) == round(args.sparsity, 4))
            & (d.seed == args.seed) & (d.subset == subset_name(task))).any()


todo = [t for t in args.tasks if not done(t)]
if not todo:
    print(f"skip: {args.model} {args.method}@{args.sparsity:.2f} seed{args.seed} {args.tasks} already done")
    raise SystemExit(0)

from lm_eval import simple_evaluate  # noqa: E402  (slow import; only when there is work)
from lm_eval.models.huggingface import HFLM  # noqa: E402

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
model, tok, modality = load(args.model, device, dtype)
t0 = time.time()
prune(model, args.method, args.sparsity, seed=args.seed, calib_batches=calib.batches(args.method, tok, modality, device))
achieved = sparsity_report(model)
print(f"{args.model} {args.method} target={args.sparsity:.2f} achieved={achieved:.4f} ({time.time() - t0:.1f}s)")

# GSM8K answers are capped at lm_eval's 256 new tokens (as on the Open LLM Leaderboard). Qwen3's generation_config sets
# max_new_tokens = 2048, which overrides that cap in transformers (collapsed models never emit a stop string and would
# always run to 2048), so clear it. HellaSwag uses an automatic batch size; GSM8K a fixed one, because lm_eval's
# auto-detection for generation probes at the model's full context length and returns 1.
model.generation_config.max_new_tokens = None
lms = {"hellaswag": HFLM(pretrained=model, tokenizer=tok, batch_size=args.batch_size, max_batch_size=64),
       "gsm8k": HFLM(pretrained=model, tokenizer=tok, batch_size=args.gen_batch_size)}
for task in todo:
    t0 = time.time()
    kw = {}
    if args.limit:
        kw["limit"] = args.limit
    elif task == "hellaswag" and args.subset:
        kw["samples"] = {"hellaswag": hellaswag_subset(args.subset)}
    if task == "gsm8k":
        kw["gen_kwargs"] = "max_gen_toks=256"
    res = simple_evaluate(model=lms[task], tasks=[task], num_fewshot=FEWSHOT[task], bootstrap_iters=0, **kw)
    r = res["results"][task]
    n = res["n-samples"][task]["effective"]
    row = {"model": args.model, "method": args.method, "sparsity": args.sparsity, "seed": args.seed,
           "achieved_sparsity": achieved, "task": task, "num_fewshot": FEWSHOT[task], "subset": subset_name(task), "n": n}
    if task == "hellaswag":
        row.update(acc=r["acc,none"], acc_norm=r["acc_norm,none"])
        msg = f"acc_norm={row['acc_norm']:.4f}"
    else:
        row.update(exact_match_strict=r["exact_match,strict-match"], exact_match_flexible=r["exact_match,flexible-extract"])
        msg = f"strict={row['exact_match_strict']:.4f} flexible={row['exact_match_flexible']:.4f}"
    print(f"{args.model} {args.method}@{args.sparsity:.2f} seed{args.seed} {task} n={n} {msg} ({time.time() - t0:.0f}s)")
    path = out_path(task)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
