"""Recovering alignment after pruning: continue pretraining a pruned (or dense) Qwen3 on FineWeb-Edu with the sparsity
mask held fixed, and track alignment / perplexity / HellaSwag as training proceeds.

    python scripts/recover.py --model qwen3-1.7b --method wanda-c4 --match qwen3-0.6b   # pruned 1.7B, 0.6B's parameter count
    python scripts/recover.py --model qwen3-0.6b                                         # dense control, same data
    python scripts/recover.py --model qwen3-1.7b --method wanda-c4 --match qwen3-0.6b --tokens 50e6 --eval-at 20e6,50e6 --resume

Pruning: as in extract.py (prune.py, Wanda-C4 calibration). --match M sets the sparsity so that the pruned model has
M's parameter count (all parameters except lm_head, minus pruned weights; results/param_counts.csv), as in the
report's effective size. The mask (zeros of every pruned nn.Linear after pruning) is fixed: masked gradients are
zeroed before each optimizer step and masked weights re-zeroed after it.

Training: next-token prediction on data/fineweb_edu_qwen3.u32 (prepare_fineweb.py), read in order as contiguous
--seq-len windows, so every run sees the same tokens. fp32 weights and AdamW states, bf16 autocast, gradient
checkpointing. LR: linear warmup over --warmup tokens, then constant (so a run can be extended with --resume).

Evaluation at each --eval-at token count (0 = before training), on a bf16 copy of the model (the precision of the
rest of the pipeline):
  - layerwise features on WIT eval set 0 (as extract.py) -> mutual k-NN (k = 10) and CKA with dense DINOv3 ViT-7B:
    max over layer pairs, and fixed at the dense pair's best layers (results/prh_cross.csv, the base model's row);
  - WikiText-2 perplexity / bpb (evals.wikitext2);
  - HellaSwag zero-shot acc_norm, full validation set (lm_eval, as eval_lm.py).
Rows go to results/recover/<run>.csv, features to features_recover/<run>/tok<N>.pt, the training loss to
results/recover/<run>_loss.csv, and the final weights (fp32) + state to checkpoints/recover/<run>/.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import calib
from evals import wikitext2
from metrics import all_layer_scores, prepare, score_from_matrix
from models import MODELS, features, load, model_inputs
from prune import prune, sparsity_report

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=[m for m, (mod, _) in MODELS.items() if mod == "language"])
p.add_argument("--method", default="none", choices=["none", "wanda-c4", "magnitude"])
p.add_argument("--sparsity", type=float, default=None)
p.add_argument("--match", default=None, help="set the sparsity to match this model's parameter count")
p.add_argument("--tokens", type=float, default=10e6, help="train until this many tokens in total")
p.add_argument("--eval-at", default="0,1e6,5e6,10e6", help="comma-separated token counts")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--warmup", type=float, default=0.5e6, help="tokens of linear LR warmup")
p.add_argument("--seq-len", type=int, default=2048)
p.add_argument("--batch", type=int, default=32, help="sequences per optimizer step")
p.add_argument("--micro", type=int, default=8, help="sequences per forward pass")
p.add_argument("--data", default="data/fineweb_edu_qwen3.u32")
p.add_argument("--partner", default="dinov3-vit7b16")
p.add_argument("--resume", action="store_true", help="continue from checkpoints/recover/<run>/ (fresh optimizer)")
p.add_argument("--skip-hellaswag", action="store_true")
args = p.parse_args()

counts = pd.read_csv("results/param_counts.csv").set_index("model")
if args.method == "none":
    args.sparsity = 0.0
elif args.match:
    total, prunable = counts.loc[args.model, ["total_params", "prunable_weights"]]
    args.sparsity = (total - counts.loc[args.match, "total_params"]) / prunable
assert args.sparsity is not None, "--sparsity or --match"
run = args.model + ("" if args.method == "none" else f"_{args.method}_s{args.sparsity:.3f}")
if args.lr != 1e-4:  # the first runs used 1e-4 and keep their names
    run += f"_lr{args.lr:g}"
os.makedirs("results/recover", exist_ok=True)
ckpt_dir = f"checkpoints/recover/{run}"
device = "cuda"
torch.manual_seed(0)

# --- model -------------------------------------------------------------------------------------------------
model, tok, _ = load(args.model, device, torch.float32)
state = {"tokens_seen": 0, "data_pos": 0}
if args.resume:
    state = json.load(open(f"{ckpt_dir}/state.json"))
    model.load_state_dict(torch.load(f"{ckpt_dir}/model.pt", map_location=device))
    print(f"resumed {run} at {state['tokens_seen'] / 1e6:.1f}M tokens", flush=True)
elif args.method != "none":
    t0 = time.time()
    prune(model, args.method, args.sparsity, seed=0,
          calib_batches=calib.batches(args.method, tok, "language", device))
    print(f"pruned {args.method} s={args.sparsity:.4f} ({time.time() - t0:.0f}s)", flush=True)
achieved = sparsity_report(model)
masks = {}
if args.method != "none":
    masks = {mod.weight: mod.weight != 0 for name, mod in model.named_modules()
             if isinstance(mod, nn.Linear) and name != "lm_head"}
n_pruned = sum((~m).sum().item() for m in masks.values())
eff = counts.loc[args.model, "total_params"] - n_pruned
print(f"{run}: achieved sparsity {achieved:.4f}, effective params {eff / 1e6:.1f}M "
      f"(match {args.match}: {counts.loc[args.match, 'total_params'] / 1e6:.1f}M)" if args.match else
      f"{run}: effective params {eff / 1e6:.1f}M", flush=True)

# --- evaluation --------------------------------------------------------------------------------------------
partner = prepare(torch.load(f"features/{args.partner}/none_s0.00_seed0.pt", weights_only=False)["feats"].to(device))
p1 = pd.read_csv("results/prh_cross.csv")
texts = [r["text"][0] for r in calib.eval_set(0)]


@torch.inference_mode()
def evaluate(tokens_seen):
    t0 = time.time()
    m = copy.deepcopy(model).to(torch.bfloat16).eval()
    m.config.use_cache = True
    feats = torch.cat([features(m, "language", model_inputs(tok, "language", texts[i:i + 16], device))[0]
                       for i in range(0, len(texts), 16)])
    os.makedirs(f"features_recover/{run}", exist_ok=True)
    torch.save({"feats": feats, "model": args.model, "method": args.method, "sparsity": args.sparsity,
                "tokens_seen": tokens_seen}, f"features_recover/{run}/tok{int(tokens_seen)}.pt")
    X = prepare(feats.to(device))
    row = {"run": run, "model": args.model, "method": args.method, "sparsity": args.sparsity,
           "achieved_sparsity": achieved, "effective_params": eff, "tokens_seen": tokens_seen, "lr": args.lr}
    for metric in ("mutual_knn", "cka"):
        S = all_layer_scores(X, partner, metric, **({"topk": 10} if metric == "mutual_knn" else {}))
        best, (i, j) = score_from_matrix(S)
        r = p1[(p1.metric == metric) & (p1.model_x == args.model) & (p1.model_y == args.partner)].iloc[0]
        row.update({f"{metric}_max": best, f"{metric}_max_layers": f"{i},{j}",
                    f"{metric}_fixed": S[int(r.layer_x), int(r.layer_y)].item()})
    row.update(wikitext2(m, tok, device))
    if not args.skip_hellaswag:
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
        res = simple_evaluate(model=HFLM(pretrained=m, tokenizer=tok, batch_size="auto", max_batch_size=64),
                              tasks=["hellaswag"], num_fewshot=0, bootstrap_iters=0)
        row["hellaswag_acc_norm"] = res["results"]["hellaswag"]["acc_norm,none"]
    del m
    torch.cuda.empty_cache()
    out = f"results/recover/{run}.csv"
    pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(f"[eval {tokens_seen / 1e6:.2f}M tokens] mkNN max {row['mutual_knn_max']:.4f} fixed "
          f"{row['mutual_knn_fixed']:.4f} | CKA fixed {row['cka_fixed']:.4f} | ppl {row['wikitext_ppl']:.2f} | "
          f"HellaSwag {row.get('hellaswag_acc_norm', float('nan')):.4f} ({time.time() - t0:.0f}s)", flush=True)


def save():
    """Weights (fp32) + data position, so a run killed later (e.g. by a time limit) can --resume from here."""
    if masks:
        assert all(((w != 0) <= m).all() for w, m in masks.items()), "mask violated"
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), f"{ckpt_dir}/model.pt.tmp")
    os.replace(f"{ckpt_dir}/model.pt.tmp", f"{ckpt_dir}/model.pt")
    with open(f"{ckpt_dir}/state.json.tmp", "w") as fh:
        json.dump(state, fh)
    os.replace(f"{ckpt_dir}/state.json.tmp", f"{ckpt_dir}/state.json")
    print(f"saved {ckpt_dir} at {state['tokens_seen'] / 1e6:.1f}M tokens", flush=True)


# --- training ----------------------------------------------------------------------------------------------
data = np.memmap(args.data, dtype=np.uint32, mode="r")
per_step = args.batch * args.seq_len
max_tokens = (len(data) // per_step) * per_step  # whole steps the data file allows
if args.tokens > max_tokens:
    print(f"--tokens {args.tokens / 1e6:.2f}M is past the data ({len(data) / 1e6:.2f}M tokens): "
          f"stopping at {max_tokens / 1e6:.2f}M", flush=True)
    args.tokens = max_tokens
eval_at = sorted({min(float(x), args.tokens) for x in args.eval_at.split(",")})
pending = [t for t in eval_at if t >= state["tokens_seen"] and not (args.resume and t == state["tokens_seen"])]
assert args.batch % args.micro == 0
model.gradient_checkpointing_enable()
model.config.use_cache = False
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
warm_steps = max(1, round(args.warmup / per_step))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm_steps))
loss_log = f"results/recover/{run}_loss.csv"
t0 = time.time()
while True:
    if pending and state["tokens_seen"] >= pending[0]:
        model.eval()
        evaluate(state["tokens_seen"])
        model.train()
        pending.pop(0)
        if state["tokens_seen"] > 0 and state["tokens_seen"] < args.tokens:
            save()  # checkpoint at every eval point (the final one is saved after the loop)
    if state["tokens_seen"] >= args.tokens:
        break
    model.train()
    tot = 0.0
    for _ in range(args.batch // args.micro):
        n = args.micro * args.seq_len
        assert state["data_pos"] + n <= len(data), "out of tokens: rerun prepare_fineweb.py with more --tokens"
        x = torch.from_numpy(data[state["data_pos"]:state["data_pos"] + n].astype(np.int64)).view(args.micro, -1)
        state["data_pos"] += n
        x = x.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss / (args.batch // args.micro)
        loss.backward()
        tot += loss.item()
    for w, m in masks.items():
        w.grad.mul_(m)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        for w, m in masks.items():
            w.mul_(m)
    state["tokens_seen"] += per_step
    step = state["tokens_seen"] // per_step
    pd.DataFrame([{"tokens_seen": state["tokens_seen"], "loss": tot, "grad_norm": gn, "lr": sched.get_last_lr()[0]}]
                 ).to_csv(loss_log, mode="a", header=not os.path.exists(loss_log), index=False)
    if step % 10 == 0:
        print(f"{state['tokens_seen'] / 1e6:.2f}M tokens  loss {tot:.4f}  |g| {gn:.2f}  "
              f"{state['tokens_seen'] / (time.time() - t0):.0f} tok/s", flush=True)

save()
