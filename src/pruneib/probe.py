"""The inductive-bias probe, with the pruning mask held fixed.

For each white-noise dataset (upstream train_model.py --config white_noise_config):
copy the pretrained model, replace the output head with a fresh 2-way head, fine-tune all
weights for 100 full-batch steps on 100 sequences with one labelled position each, then
predict at every position of the shared evaluation sequences.

Differences from upstream, all deliberate:
- the mask is held fixed (masked gradients zeroed, mask re-applied after every step) and
  checked at the end of every fit;
- the new head is initialised from seed head_seed + dataset index, so every condition gets
  the same head for the same dataset (paired comparisons);
- fit on the 100 labelled training points is recorded, so failed fits can be told apart
  from extrapolation;
- results are saved in chunks of datasets, so a preempted job resumes where it stopped.
"""

from __future__ import annotations

import copy
import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .lattice import WhiteNoise
from .pruning import Masks, count_frozen_changes, count_mask_violations
from .training import TrainCfg, make_optimizer, train_step


@dataclass(frozen=True)
class ProbeCfg:
    num_datasets: int = 100
    dataset_size: int = 100
    iters: int = 100
    batch_size: int = 128
    lr: float = 6e-4
    weight_decay: float = 0.1
    head_seed: int = 1337
    chunk: int = 10

    def train_cfg(self) -> TrainCfg:
        return TrainCfg(
            iters=self.iters,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            eval_every=0,
        )

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def fit_one(template, masks: Masks, wn: WhiteNoise, k: int, cfg: ProbeCfg, device, keep_mask: bool = True,
            freeze: bool = False) -> dict:
    """keep_mask=False is the "mask released" variant: the pruned weights start at zero but
    every weight is trained, so the probe has as many free weights as on the dense model.

    freeze=True (with keep_mask=False) is the "dense, frozen" control: ``template`` is a dense
    model and the probe may update only the entries ``masks`` keeps; the others stay frozen at
    their dense values. Only the masked entries of the prunable weights are frozen; the new head,
    embeddings, norms and biases train as in every other variant.
    """
    t0 = time.time()
    model = copy.deepcopy(template)
    # Unlabelled positions are -1 below; Othello models ignore their pad (60) instead.
    model.config = dataclasses.replace(model.config, output_vocab_size=2, mask_id=-1)
    torch.manual_seed(cfg.head_seed + k)
    model.reset_output_head()
    model.to(device).train()
    frozen = None
    if freeze:
        params = dict(model.named_parameters())
        frozen = {n: (m.to(device), params[n].detach().clone()) for n, m in masks.items()}

    x = torch.as_tensor(wn.obs_train[k, :, :-1], device=device).long()
    labels = torch.as_tensor(wn.y_train[k, :, :-1], device=device).long()
    pos = torch.as_tensor(wn.pos_train[k], device=device).long()
    rows = torch.arange(len(x), device=device)
    y = torch.full_like(labels, -1)
    y[rows, pos] = labels[rows, pos]

    tcfg = cfg.train_cfg()
    optimizer = make_optimizer(model, tcfg)
    gen = torch.Generator().manual_seed(cfg.head_seed + k)
    for _ in range(tcfg.iters):
        if len(x) <= tcfg.batch_size:
            xb, yb = x, y
        else:
            idx = torch.randint(len(x), (tcfg.batch_size,), generator=gen).to(device)
            xb, yb = x[idx], y[idx]
        train_step(model, optimizer, xb, yb, tcfg, masks if keep_mask else None, frozen=frozen)

    if freeze:
        violations = count_frozen_changes(model, frozen)
        if violations:
            raise RuntimeError(f"dataset {k}: {violations} frozen weights changed")
    else:
        violations = count_mask_violations(model, masks)
        if keep_mask and violations:
            raise RuntimeError(f"dataset {k}: {violations} masked weights became nonzero")

    model.eval()
    with torch.no_grad():
        logits_tr = model(x)[rows, pos]  # (n, 2) at the labelled positions
        target = labels[rows, pos, 0]
        fit_acc = float((logits_tr.argmax(-1) == target).float().mean())
        fit_loss = float(F.cross_entropy(logits_tr.float(), target))
        x_val = torch.as_tensor(wn.obs_val[:, :-1], device=device).long()
        if len(x_val) <= 4096:  # the lattice's 100 evaluation walks: one pass, as before
            logits_val = model(x_val).float()
        else:
            logits_val = torch.cat([model(xb).float() for xb in x_val.split(2048)])
        p1 = torch.softmax(logits_val, -1)[..., 1]
        pred = logits_val.argmax(-1)
    return {
        "pred": pred.flatten().to(torch.int8).cpu().numpy(),
        "p1": p1.flatten().to(torch.float16).cpu().numpy(),
        "fit_acc": fit_acc,
        "fit_loss": fit_loss,
        "seconds": time.time() - t0,
        # pruned weights nonzero after the fit (0 when the mask is kept); frozen weights changed (freeze, 0)
        "regrown": violations,
    }


def chunk_path(out_dir: Path, start: int, stop: int) -> Path:
    return out_dir / f"chunk_{start:03d}_{stop:03d}.npz"


def run_probe(template, masks: Masks, wn: WhiteNoise, cfg: ProbeCfg, out_dir: Path, device,
              datasets: range | None = None, log=print, keep_mask: bool = True, freeze: bool = False) -> None:
    """Fit the probe on every chunk of datasets that starts inside ``datasets``.

    Chunks sit on a fixed grid (0-9, 10-19, ...), so shards from different jobs never
    overlap; a chunk already on disk is skipped.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = datasets or range(cfg.num_datasets)
    for start in range(0, cfg.num_datasets, cfg.chunk):
        if not (datasets.start <= start < datasets.stop):
            continue
        stop = min(start + cfg.chunk, cfg.num_datasets)
        path = chunk_path(out_dir, start, stop)
        if path.exists():
            continue
        results = [fit_one(template, masks, wn, k, cfg, device, keep_mask, freeze) for k in range(start, stop)]
        tmp = out_dir / f".tmp_{path.name}"
        np.savez(
            tmp,
            datasets=np.arange(start, stop),
            pred=np.stack([r["pred"] for r in results]),
            p1=np.stack([r["p1"] for r in results]),
            fit_acc=np.array([r["fit_acc"] for r in results]),
            fit_loss=np.array([r["fit_loss"] for r in results]),
            seconds=np.array([r["seconds"] for r in results]),
            regrown=np.array([r["regrown"] for r in results]),
        )
        tmp.replace(path)
        secs = np.mean([r["seconds"] for r in results])
        log(f"probe datasets {start}-{stop - 1}: {secs:.1f} s each, "
            f"fit acc {np.mean([r['fit_acc'] for r in results]):.3f}")


def collect_probe(out_dir: Path, num_datasets: int) -> dict | None:
    """Merge chunks; None until every dataset is present."""
    files = sorted(out_dir.glob("chunk_*_*.npz"))
    if not files:
        return None
    parts = [dict(np.load(f)) for f in files]
    datasets = np.concatenate([p["datasets"] for p in parts])
    if sorted(datasets.tolist()) != list(range(num_datasets)):
        return None
    order = np.argsort(datasets)
    keys = ("datasets", "pred", "p1", "fit_acc", "fit_loss", "seconds", "regrown")
    return {key: np.concatenate([p[key] for p in parts])[order]
            for key in keys if all(key in p for p in parts)}  # the earliest runs' chunks lack "regrown"
