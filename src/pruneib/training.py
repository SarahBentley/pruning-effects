"""Training loops: next-token pretraining and recovery, with masks held fixed.

Optimizer settings follow upstream add_common_args: AdamW (betas 0.9, 0.95), learning rate
6e-4 with no decay, weight decay 0.1 on matrices, gradient clipping at 1.0, batch 128.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

import torch

from .pruning import Masks, apply_masks_, mask_gradients_, restore_frozen_


@dataclass(frozen=True)
class TrainCfg:
    iters: int
    batch_size: int = 128
    lr: float = 6e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_every: int = 500

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


PRETRAIN = TrainCfg(iters=10_000)
# Recovery budget, the same for every method, sparsity and architecture. Pilot (magnitude 75%
# and 90%, seed 0, 4,000 steps): validation loss is back at the dense value by step 500 for the
# GPT and by step 250 for the LSTM, then flat apart from spikes; 1,000 steps gives a 2x margin.
# The best-validation weights within the budget are kept.
RECOVER = TrainCfg(iters=1_000, eval_every=250)

# Othello. Upstream pretrains for 1.6M steps at batch 256; we had about 14 GPU-hours per model.
# Timing on an L40S (GPT 768 x 12, block 59, batch 256): 0.139 s/step (torch.compile: 0.134, not
# worth it), so 350,000 steps take ~13.5 h. Recovery keeps upstream's batch and gets 5,000 steps
# (lattice: 1,000 steps were 2x what was needed).
OTHELLO_PRETRAIN = TrainCfg(iters=350_000, batch_size=256, eval_every=2_500)
OTHELLO_RECOVER = TrainCfg(iters=5_000, batch_size=256, eval_every=500)
OTHELLO_CKPT_EVERY = 10_000


def configure_torch(deterministic: bool = False) -> None:
    """TF32 matmuls, as in every run of the study.

    By default some GPU kernels (attention and embedding backward passes, cuBLAS reductions) are
    not bit-reproducible: rerunning the probe on the same model changes about 5% of its
    predictions, and a rerun of pretraining ends at different weights. ``deterministic`` makes a
    rerun on the same hardware bit-identical, about 20% slower: deterministic kernels everywhere
    and the plain (math) attention kernel. The study's runs used the default.
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # read when cuBLAS starts
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)


def make_optimizer(model, cfg: TrainCfg):
    device_type = next(model.parameters()).device.type
    return model.configure_optimizers(cfg.weight_decay, cfg.lr, cfg.betas, device_type)


def train_step(model, optimizer, x, y, cfg: TrainCfg, masks: Masks | None = None, frozen=None) -> torch.Tensor:
    """One step. Masked weights get no gradient and are re-zeroed after the update.

    ``frozen`` maps a parameter name to (trainable mask, values): entries outside the mask get
    no gradient either, and are put back to ``values`` after the update, so they stay frozen at
    those values (not zero) despite weight decay.
    """
    _, loss = model(x, y)
    loss = loss.mean()
    loss.backward()
    if masks:
        mask_gradients_(model, masks)
    if frozen:
        mask_gradients_(model, {name: mask for name, (mask, _) in frozen.items()})
    if cfg.grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if masks:
        apply_masks_(model, masks)
    if frozen:
        restore_frozen_(model, frozen)
    return loss.detach()


@torch.no_grad()
def ntp_val_loss(model, obs_val: torch.Tensor, batch_size: int = 250) -> float:
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for xb in obs_val.split(batch_size):
        x, y = xb[:, :-1].long(), xb[:, 1:].long()
        _, loss = model(x, y)
        total += float(loss.sum())
        count += loss.numel()
    model.train(was_training)
    return total / count


def train_ntp(
    model,
    obs_train: torch.Tensor,
    obs_val: torch.Tensor,
    cfg: TrainCfg,
    *,
    seed: int,
    masks: Masks | None = None,
    keep_best: bool = True,
    log=print,
    resume_path=None,
    ckpt_every: int = 0,
    stop_after: int | None = None,
):
    """Next-token training on (N, L, 1) uint8 walks already on the model's device.

    Returns (best_state_dict or None, history). Pretraining keeps the weights with the best
    validation loss, as upstream's ckpt.pt does; recovery uses the final weights.

    With ``resume_path`` and ``ckpt_every``, the whole training state (weights, optimizer,
    sampler, best weights, history) is saved every ``ckpt_every`` steps and picked up again by
    a rerun, which then continues exactly as an unbroken run would. ``stop_after`` stops early
    (tests).
    """
    from pathlib import Path

    device = obs_train.device
    gen = torch.Generator().manual_seed(seed)
    optimizer = make_optimizer(model, cfg)
    model.train()
    best_loss, best_state = float("inf"), None
    history = []
    start = 0
    if resume_path is not None and Path(resume_path).exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        gen.set_state(ck["gen"])
        start, best_loss, best_state, history = ck["iter"], ck["best_loss"], ck["best_state"], ck["history"]
        log(f"resumed from {resume_path} at iter {start}")
    for it in range(start, cfg.iters):
        idx = torch.randint(len(obs_train), (cfg.batch_size,), generator=gen).to(device)
        batch = obs_train[idx]
        loss = train_step(model, optimizer, batch[:, :-1].long(), batch[:, 1:].long(), cfg, masks)
        last = it + 1 == cfg.iters
        if (cfg.eval_every and (it + 1) % cfg.eval_every == 0) or last:
            val = ntp_val_loss(model, obs_val)
            history.append({"iter": it + 1, "train_loss": float(loss), "val_loss": val})
            log(f"iter {it + 1}/{cfg.iters} train {float(loss):.5f} val {val:.5f}")
            if keep_best and val < best_loss:
                best_loss = val
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if resume_path is not None and ckpt_every and (it + 1) % ckpt_every == 0 and not last:
            tmp = Path(resume_path).with_name(".tmp_" + Path(resume_path).name)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "gen": gen.get_state(),
                        "iter": it + 1, "best_loss": best_loss, "best_state": best_state, "history": history}, tmp)
            tmp.replace(resume_path)
        if stop_after is not None and it + 1 >= stop_after:
            break
    return best_state, history
