"""Prune the model one-shot (exactly as run_experiment.py does), retrain the remaining weights with the
original next-token objective, and re-evaluate the world-model metrics at several points of a fixed
retraining budget. See EXPERIMENTS.md, "Retraining after pruning".

  * Pruned weights stay pruned: after unstructured pruning, a fixed mask zeroes their gradients and is
    re-applied after every optimizer step (channel-pruned models are physically smaller, so no mask).
  * Training data: a contiguous chunk of data/<data>/train_sequences.txt (the file is randomly
    ordered) starting at an offset set by --train-seed. Every method retrained with the same
    --train-seed sees the same routes in the same order (paired comparisons). Read sequentially, so
    it is light on the shared filesystem.
  * Objective as in train.py / model.py: full next-token loss via collate_fn, AdamW (weight decay
    0.01), here with linear warmup + cosine decay, bf16 autocast, fp32 master weights.
  * Evaluation at each --eval-at point (number of routes seen) goes to
    results/retrain/<run>/at<N>k/<metric>.json, same format as run_experiment.py. The last point uses
    the full metric suite and trial counts; earlier points use --intermediate-trials and skip detours.
  * Preemption-safe: a resume checkpoint (weights + optimizer + data position) is written to
    --ckpt-dir every --ckpt-minutes and before each evaluation; rerunning the same command resumes.
    Finished metrics are skipped. At the end the bf16 weights are kept and the resume checkpoint
    is deleted.

Example (Wanda per output, 75%, retraining seed 0, default 4.5M-route budget):
  python retrain.py --method wanda_output --sparsity 0.75 --train-seed 0
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import metrics
import pruning
import targeted
import utils
from model import SimpleTokenizer, collate_fn  # noqa: F401 -- tokenizer.pt was pickled as __main__.SimpleTokenizer


# ----------------------------------------------------------------------------------------------
# Masks: keep pruned weights at exactly zero
# ----------------------------------------------------------------------------------------------

def build_masks(model):
  """{layer_name: bool mask of nonzero weights} for every block linear layer that has zeros."""
  masks = {}
  for name, layer in pruning.block_linear_layers(model):
    m = layer.weight.detach() != 0
    if not bool(m.all()):
      masks[name] = m
  return masks


def attach_masks(model, masks):
  """Zero the gradient of pruned weights (so AdamW moments stay zero). Returns hook handles."""
  handles = []
  for name, layer in pruning.block_linear_layers(model):
    if name in masks:
      m = masks[name]
      handles.append(layer.weight.register_hook(lambda g, m=m: g * m))
  return handles


@torch.no_grad()
def apply_masks(model, masks):
  for name, layer in pruning.block_linear_layers(model):
    if name in masks:
      layer.weight.mul_(masks[name])


# ----------------------------------------------------------------------------------------------
# Training data: sequential stream from a seed-dependent offset
# ----------------------------------------------------------------------------------------------

class RouteStream:
  """Reads routes line by line from `path`, starting at a seed-dependent byte offset and wrapping
  around at the end of the file. `pos` (a byte offset) is all that is needed to resume."""

  def __init__(self, path, tokenizer, seed, pos=None):
    self.path, self.tokenizer = path, tokenizer
    self.f = open(path, 'rb')
    if pos is None:
      size = os.path.getsize(path)
      self.f.seek(int(np.random.RandomState(10_000 + seed).randint(0, size)))
      self.f.readline()                                    # drop the partial line we landed in
    else:
      self.f.seek(pos)

  @property
  def pos(self):
    return self.f.tell()

  def next_batch(self, n):
    out = []
    while len(out) < n:
      line = self.f.readline()
      if not line:                                         # end of file: wrap around
        self.f.seek(0)
        continue
      line = line.decode().strip()
      if line:
        out.append(self.tokenizer.encode(line))
    return out


class BucketedStream:
  """Length bucketing on top of RouteStream: read `bucket` batches' worth of routes, sort them by
  length, cut into batches, shuffle the batch order. Batches then need little padding (routes are
  ~52 tokens on average but up to ~102), which roughly halves the compute per route. Each batch is
  still a random sample of the data, just of similar-length routes. Resume state is (byte offset of
  the chunk start, batches already used from it): the chunk is rebuilt deterministically."""

  def __init__(self, path, tokenizer, seed, batch_size, bucket=64, state=None):
    self.seed, self.bs, self.bucket = seed, batch_size, bucket
    pos, self.idx = (state if isinstance(state, (list, tuple)) else (state, 0))
    self.s = RouteStream(path, tokenizer, seed, pos)
    self._fill()

  def _fill(self):
    self.chunk_pos = self.s.pos
    routes = sorted(self.s.next_batch(self.bs * self.bucket), key=len)
    batches = [routes[i:i + self.bs] for i in range(0, len(routes), self.bs)]
    order = np.random.RandomState((self.seed * 1_000_003 + self.chunk_pos) % 2**32).permutation(len(batches))
    self.batches = [batches[i] for i in order]

  @property
  def state(self):
    return [self.chunk_pos, self.idx]

  def next_batch(self, n=None):
    if self.idx >= len(self.batches):
      self._fill()
      self.idx = 0
    b = self.batches[self.idx]
    self.idx += 1
    return b


def batch_to_device(seqs, device):
  b = collate_fn([{'input_ids': s, 'attention_mask': [1] * len(s), 'labels': s} for s in seqs])
  return {k: v.to(device) for k, v in b.items()}


def fmt_routes(n):
  return f'{n // 1000}k' if n % 1000 == 0 else str(n)


def lr_at(step, total, peak, warmup_frac, min_frac):
  warm = max(1, int(warmup_frac * total))
  if step < warm:
    return peak * (step + 1) / warm
  t = (step - warm) / max(1, total - warm)
  return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def move_opt_state(opt, device):
  for st in opt.state.values():
    for k, v in st.items():
      if torch.is_tensor(v) and k != 'step':
        st[k] = v.to(device, non_blocking=False)


@torch.no_grad()
def val_loss(model, val_seqs, device, batch_size=64):
  model.eval()
  tot, n = 0.0, 0
  for i in range(0, len(val_seqs), batch_size):
    b = batch_to_device(val_seqs[i:i + batch_size], device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
      loss = model(b['input_ids'], b['attention_mask'], b['labels'])
    tot += float(loss) * len(val_seqs[i:i + batch_size])
    n += len(val_seqs[i:i + batch_size])
  model.train()
  return tot / n


def load_val_routes(data, tokenizer, n=2000):
  """Held-out routes for validation loss, disjoint from the 1000 that utils.load_heldout_data uses
  for the next-token / traversal metrics."""
  with open(f'data/{data}/heldout_sequences.txt') as f:
    lines = f.read().split('\n')
  test_idx = set(np.random.RandomState(42).choice(len(lines), 1000, replace=False).tolist())
  rs = np.random.RandomState(123)
  out = []
  for i in rs.permutation(len(lines)):
    if i not in test_idx and lines[i].strip():
      out.append(tokenizer.encode(lines[i].strip()))
      if len(out) == n:
        break
  return out


# ----------------------------------------------------------------------------------------------
# Evaluation (same calls and settings as run_experiment.py)
# ----------------------------------------------------------------------------------------------

def evaluate(model, tokenizer, dataset, world, out_dir, args, full, extra):
  os.makedirs(out_dir, exist_ok=True)
  model.eval()

  def save(name, obj):
    path = os.path.join(out_dir, f'{name}.json')
    with open(path + '.tmp', 'w') as f:
      json.dump(obj, f, indent=1)
    os.replace(path + '.tmp', path)
    print(f'[saved] {path}', flush=True)

  def run(name, fn):
    if os.path.exists(os.path.join(out_dir, f'{name}.json')):
      return
    pruning.set_seed(args.eval_seed)
    t = time.time()
    r = fn()
    r['seconds'] = time.time() - t
    save(name, r)
    print(f'{name}: {({k: v for k, v in r.items() if k != "trials"})}', flush=True)

  save('retrain_report', extra)
  trials = args.final_trials if full else args.intermediate_trials
  if 'next_token' in args.metrics:
    run('next_token', lambda: metrics.next_token_test(model, tokenizer, dataset))
  if 'illegal_moves' in args.metrics:
    run('illegal_moves', lambda: targeted.illegal_move_stats(model, tokenizer, dataset))
  if 'sampled_routes' in args.metrics:
    run('sampled_routes', lambda: targeted.sampled_route_stats(model, tokenizer, world, n=1000, seed=0))
  if 'traversal' in args.metrics:
    run('traversal', lambda: metrics.valid_traversals(model, tokenizer, dataset))
  if 'compression' in args.metrics:
    run('compression', lambda: metrics.compression_test(
        model, tokenizer, world, num_trials=trials, num_suffix_samples=30, epsilon=0.01))
  if 'distinction' in args.metrics:
    run('distinction', lambda: metrics.distinction_test(
        model, tokenizer, world, num_trials=trials, num_suffix_samples=30, max_suffix_length=5,
        epsilon=0.01))
  if full and 'detour' in args.metrics:
    for dtype in ['random_valid', 'least_likely']:
      for p in [0.01, 0.1, 0.5, 0.75]:
        run(f'detour_{dtype}_p{p}', lambda: metrics.detour_test(
            model, tokenizer, world, dataset.tokenized_sentences, detour_prob=p, detour_type=dtype,
            num_trials=100))
  model.train()


def eval_complete(out_dir, args, full):
  need = [m for m in args.metrics if m != 'detour']
  if full and 'detour' in args.metrics:
    need += [f'detour_{t}_p{p}' for t in ['random_valid', 'least_likely'] for p in [0.01, 0.1, 0.5, 0.75]]
  return all(os.path.exists(os.path.join(out_dir, f'{m}.json')) for m in need)


# ----------------------------------------------------------------------------------------------

def main():
  p = argparse.ArgumentParser()
  p.add_argument('--data', default='random-walks')
  p.add_argument('--method', default='none', type=pruning.canonical,
                 choices=pruning.METHODS)
  p.add_argument('--sparsity', type=float, default=0.0)
  p.add_argument('--seed', type=int, default=0, help='pruning seed (random pruning only)')
  p.add_argument('--train-seed', type=int, default=0, help='retraining seed: data offset + dropout')
  p.add_argument('--budget', type=int, default=1_000_000, help='retraining routes (~1.1%% of an epoch)')
  p.add_argument('--eval-at', type=int, nargs='+', default=[500_000, 1_000_000])
  p.add_argument('--batch-size', type=int, default=48, help='routes per step (original: 6 x 8 GPUs)')
  p.add_argument('--micro-batch', type=int, default=12,
                 help='split each batch for memory (0 = no split); result is unchanged')
  p.add_argument('--bucket', type=int, default=64, help='batches per length-sorting chunk (1 = off)')
  p.add_argument('--lr', type=float, default=3e-5)
  p.add_argument('--warmup-frac', type=float, default=0.02)
  p.add_argument('--min-lr-frac', type=float, default=0.1)
  p.add_argument('--weight-decay', type=float, default=0.01, help='torch AdamW default, as in model.py')
  p.add_argument('--grad-clip', type=float, default=1.0)
  p.add_argument('--metrics', nargs='+', default=['next_token', 'illegal_moves', 'sampled_routes', 'traversal', 'compression',
                                                  'distinction', 'detour'])
  p.add_argument('--intermediate-trials', type=int, default=300)
  p.add_argument('--final-trials', type=int, default=1000)
  p.add_argument('--eval-seed', type=int, default=0)
  p.add_argument('--log-every', type=int, default=100)
  p.add_argument('--val-every', type=int, default=2000, help='steps between validation-loss checks')
  p.add_argument('--ckpt-minutes', type=float, default=45)
  p.add_argument('--ckpt-dir', default=os.path.expanduser('~/orcd/scratch/tinyml-retrain'))
  p.add_argument('--out-dir', default='results/retrain')
  p.add_argument('--run-name', default=None)
  args = p.parse_args()

  base = 'dense' if args.method == 'none' or args.sparsity == 0 else \
      f'{args.method}_s{int(round(args.sparsity * 100)):02d}_seed{args.seed}'
  run = args.run_name or f'{base}__ft{fmt_routes(args.budget)}_lr{args.lr:g}_rs{args.train_seed}'
  run_dir = os.path.join(args.out_dir, run)
  ckpt_dir = os.path.join(args.ckpt_dir, run)
  os.makedirs(run_dir, exist_ok=True)
  os.makedirs(ckpt_dir, exist_ok=True)
  resume_path = os.path.join(ckpt_dir, 'resume.pt')
  with open(os.path.join(run_dir, 'args.json'), 'w') as f:
    json.dump(vars(args), f, indent=1)

  total_steps = args.budget // args.batch_size
  eval_steps = {min(total_steps, n // args.batch_size): n for n in args.eval_at}
  final_step = max(eval_steps)

  # ---- model: load, prune (deterministic, so a resume re-creates the same structure and masks)
  model = utils.load_model(args.data)
  device = model.device
  tokenizer = model.tokenizer
  pruning.set_seed(args.seed)
  report = pruning.prune_model(model, args.method, args.sparsity, seed=args.seed, data=args.data)
  masks = build_masks(model) if args.method in pruning.MASKED_METHODS else {}
  counts0 = pruning.count_block_weights(model)
  print(json.dumps(report, indent=1), flush=True)

  model.train()
  attach_masks(model, masks)
  opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr,
                          weight_decay=args.weight_decay, fused=device.type == 'cuda')

  step, data_pos, done_secs = 0, None, 0.0
  if os.path.exists(resume_path):
    ck = torch.load(resume_path, map_location=device)
    model.load_state_dict(ck['model'])
    opt.load_state_dict(ck['opt'])
    step, data_pos, done_secs = ck['step'], ck['data_pos'], ck.get('train_seconds', 0.0)
    torch.set_rng_state(ck['cpu_rng'].cpu())
    if device.type == 'cuda':
      torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
    del ck
    print(f'Resumed at step {step}/{total_steps}', flush=True)
  else:
    torch.manual_seed(args.train_seed)
  stream = BucketedStream(f'data/{args.data}/train_sequences.txt', tokenizer, args.train_seed,
                          args.batch_size, args.bucket, data_pos)

  dataset = utils.load_heldout_data(args.data, tokenizer)
  world = metrics.WorldData(args.data)
  val_seqs = load_val_routes(args.data, tokenizer)
  log_f = open(os.path.join(run_dir, 'train_log.jsonl'), 'a')

  def log(obj):
    log_f.write(json.dumps(obj) + '\n')
    log_f.flush()

  def save_resume():
    t = time.time()
    torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step,
                'data_pos': stream.state, 'train_seconds': done_secs,
                'cpu_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state() if device.type == 'cuda' else None},
               resume_path + '.tmp')
    os.replace(resume_path + '.tmp', resume_path)
    print(f'[ckpt] step {step} ({time.time() - t:.0f}s)', flush=True)

  def maybe_eval():
    if step not in eval_steps:
      return
    full = step == final_step
    out = os.path.join(run_dir, f'at{fmt_routes(eval_steps[step])}')
    if eval_complete(out, args, full):
      return
    save_resume()
    counts = pruning.count_block_weights(model)
    assert all(counts[g][0] <= counts0[g][0] for g in counts), 'pruned weights came back'
    extra = dict(report, run=run, base_run=base, routes_seen=step * args.batch_size, step=step,
                 val_loss=val_loss(model, val_seqs, device), train_seconds=done_secs,
                 block_weights_nonzero=counts['attn'][0] + counts['mlp'][0], full_eval=full,
                 args=vars(args))
    # free GPU memory for evaluation: optimizer state to CPU, drop cached training blocks
    move_opt_state(opt, 'cpu')
    torch.cuda.empty_cache()
    evaluate(model, tokenizer, dataset, world, out, args, full, extra)
    move_opt_state(opt, device)
    torch.cuda.empty_cache()

  if step == 0:
    v = val_loss(model, val_seqs, device)
    log({'step': 0, 'routes': 0, 'val_loss': v})
    print(f'step 0 val_loss {v:.4f}', flush=True)
  maybe_eval()   # in case we were preempted during an evaluation

  last_ckpt, t_log, run_loss = time.time(), time.time(), []
  while step < total_steps:
    lr = lr_at(step, total_steps, args.lr, args.warmup_frac, args.min_lr_frac)
    for g in opt.param_groups:
      g['lr'] = lr
    b = batch_to_device(stream.next_batch(args.batch_size), device)
    t0 = time.time()
    # padded once, then sliced: same per-token weighting as one batch of batch_size
    mb = args.micro_batch or args.batch_size
    loss = 0.0
    for i in range(0, args.batch_size, mb):
      sl = {k: v[i:i + mb] for k, v in b.items()}
      with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        l = model(sl['input_ids'], sl['attention_mask'], sl['labels'])
      (l * len(sl['input_ids']) / args.batch_size).backward()
      loss += float(l) * len(sl['input_ids']) / args.batch_size
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    opt.step()
    opt.zero_grad(set_to_none=True)
    apply_masks(model, masks)
    step += 1
    done_secs += time.time() - t0
    run_loss.append(loss)

    if step % args.log_every == 0:
      dt = time.time() - t_log
      rec = {'step': step, 'routes': step * args.batch_size, 'lr': lr,
             'train_loss': float(np.mean(run_loss)),
             'routes_per_sec': args.log_every * args.batch_size / dt,
             'peak_gb': torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0}
      if step % args.val_every == 0:
        rec['val_loss'] = val_loss(model, val_seqs, device)
      log(rec)
      print(json.dumps(rec), flush=True)
      run_loss, t_log = [], time.time()
    if time.time() - last_ckpt > args.ckpt_minutes * 60:
      save_resume()
      last_ckpt = time.time()
    maybe_eval()

  # ---- done: keep bf16 weights (for maps etc.), drop the large resume checkpoint
  torch.save({k: v.to(torch.bfloat16) if v.is_floating_point() else v
              for k, v in model.state_dict().items()}, os.path.join(ckpt_dir, 'final_bf16.pt'))
  if os.path.exists(resume_path):
    os.remove(resume_path)
  print('ALL DONE', flush=True)


if __name__ == '__main__':
  main()
