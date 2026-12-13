"""Run one condition end to end. Every step writes a file and is skipped if it exists, so a
stopped job can simply be run again.

Folder of a condition (paths.runs_dir() / condition id):
    settings.json       effective settings; a rerun with different settings is refused
    model.pt            dense / small / retrained weights (one-shot reuses the dense model)
    masks.pt            pruning masks (bool, True = keep); one-shot and retrained share them
    masks.json          how the masks were made: method, seed, library version, calibration
    ntp.json            next-token metrics, sparsity report, parameter counts
    probe/chunk_*.npz   predictions and fit of every probe dataset, 10 datasets per file
    ib.json             R-IB (same_state_ib) and D-IB (diff_state_loss), once all 100 are done
    pretrain_state.pt   Othello pretraining state, saved every 10,000 steps so a stopped job
                        resumes; removed once model.pt is written
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from . import othello
from .conditions import Condition
from .lattice import VOCAB_SIZE, WhiteNoise, load_lattice, load_white_noise
from .metrics import lattice_ib, lattice_ntp_metrics
from .models import build_model, count_parameters, load_checkpoint, make_config, matched_width, save_checkpoint
from .probe import ProbeCfg, collect_probe, run_probe
from .pruning import apply_masks_, compute_masks, full_masks, masks_to, shared_library_version, sparsity_report
from .training import (OTHELLO_CKPT_EVERY, OTHELLO_PRETRAIN, OTHELLO_RECOVER, PRETRAIN, RECOVER, TrainCfg,
                       configure_torch, train_ntp)

# Seeds of the separate random streams. Masks of the random methods use the condition's seed.
INIT_SEED = 1337
CALIB_SEED = 20_000
RECOVER_SEED = 30_000


@dataclass(frozen=True)
class RunOptions:
    pretrain: TrainCfg = PRETRAIN
    recover: TrainCfg = RECOVER
    probe: ProbeCfg = field(default_factory=ProbeCfg)
    n_embd: int | None = None  # None = 768
    n_layer: int | None = None  # None = 12
    wanda_calib: int = 128  # calibration sequences for wanda and ch-wanda

    @classmethod
    def for_task(cls, task: str, **kwargs) -> "RunOptions":
        """Defaults of a task: the lattice's are the class defaults; Othello trains longer."""
        if task == "othello":
            kwargs.setdefault("pretrain", OTHELLO_PRETRAIN)
            kwargs.setdefault("recover", OTHELLO_RECOVER)
        return cls(**kwargs)


def _settings(cond: Condition, opts: RunOptions) -> dict:
    s = {"condition": cond.id, "model": {"n_embd": opts.n_embd, "n_layer": opts.n_layer},
         "probe": opts.probe.to_dict()}
    if cond.kind in ("dense", "small"):
        s["pretrain"] = opts.pretrain.to_dict()
    if cond.kind in ("oneshot", "retrained"):
        s["wanda_calib"] = opts.wanda_calib
    if cond.kind == "retrained":
        s["recover"] = opts.recover.to_dict()
    return json.loads(json.dumps(s))


def _check_settings(cond: Condition, opts: RunOptions) -> None:
    path = cond.dir() / "settings.json"
    new = _settings(cond, opts)
    if not path.exists():
        path.write_text(json.dumps(new, indent=2))
    elif json.loads(path.read_text()) != new:
        raise RuntimeError(f"{cond.id} was started with other settings.\nold: {path.read_text()}\nnew: {new}\n"
                           "Use another PRUNEIB_ROOT, or delete the condition folder.")


@dataclass
class TaskData:
    """What the pipeline needs from a task, on the run's device."""

    obs_train: torch.Tensor  # (N, L, 1) uint8
    obs_val: torch.Tensor
    block_size: int
    vocab_size: int
    mask_id: int  # target ignored by the next-token loss (Othello's pad; -1 = none)
    ntp_metrics: Callable  # model -> dict
    ckpt_every: int  # pretraining checkpoint interval (0 = none)


def load_task(cond: Condition, device) -> TaskData:
    if cond.task == "othello":
        d = othello.load_othello()
        obs_val = torch.as_tensor(d.obs_val, device=device)
        legal = torch.as_tensor(d.legal_val, device=device)
        return TaskData(torch.as_tensor(d.obs_train, device=device), obs_val, d.block_size, othello.VOCAB_SIZE,
                        othello.PAD, lambda m: othello.othello_ntp_metrics(m, obs_val, legal), OTHELLO_CKPT_EVERY)
    lat = load_lattice(cond.num_states)
    obs_val = torch.as_tensor(lat.obs_val, device=device)
    state_val = torch.as_tensor(lat.state_val, device=device)
    return TaskData(torch.as_tensor(lat.obs_train, device=device), obs_val, lat.block_size, VOCAB_SIZE, -1,
                    lambda m: lattice_ntp_metrics(m, obs_val, state_val, cond.num_states), 0)


def load_probe_data(cond: Condition, opts: RunOptions) -> WhiteNoise:
    if cond.task == "othello":
        z = np.load(othello.white_noise_path(opts.probe.num_datasets, opts.probe.dataset_size))
        return WhiteNoise(num_states=0, obs_train=z["obs_train"], y_train=z["y_train"], pos_train=z["pos_train"],
                          obs_val=z["obs_val"], states_val=z["states_val"])
    return load_white_noise(cond.num_states, opts.probe.num_datasets, opts.probe.dataset_size)


def _model_config(cond: Condition, td: TaskData, opts: RunOptions):
    def cfg(n_embd, n_layer):
        return make_config(input_vocab_size=td.vocab_size, output_vocab_size=td.vocab_size,
                           block_size=td.block_size, n_embd=n_embd, n_layer=n_layer, mask_id=td.mask_id)

    base = cfg(opts.n_embd, opts.n_layer)
    if cond.kind != "small":
        return base
    return cfg(matched_width(base.n_embd, cond.sparsity, base.n_head), base.n_layer)


def _get_masks(cond: Condition, model, obs_train, opts: RunOptions):
    """The condition's masks: computed once and shared by its one-shot and retrained versions."""
    for c in (cond, cond.sibling("oneshot")):
        if (c.dir() / "masks.pt").exists():
            return torch.load(c.dir() / "masks.pt", map_location="cpu")
    calib_idx = np.random.RandomState(CALIB_SEED + cond.seed).choice(len(obs_train), opts.wanda_calib, replace=False)
    calib_x = obs_train[torch.as_tensor(calib_idx, device=obs_train.device), :-1].long()
    pad_id = othello.PAD if cond.task == "othello" else None
    masks = compute_masks(cond.method, model, cond.sparsity, seed=cond.seed, calib_x=calib_x, pad_id=pad_id)
    info = {"condition": cond.id, "method": cond.method, "sparsity": cond.sparsity,
            "implementation": f"standardized_pruning {shared_library_version()}", "seed": cond.seed,
            "calibration": {"sequences": opts.wanda_calib, "seed": CALIB_SEED + cond.seed, "pad_excluded": pad_id}}
    torch.save(masks, cond.dir() / "masks.pt")
    (cond.dir() / "masks.json").write_text(json.dumps(info, indent=2))
    return masks


def _materialize(cond: Condition, td: TaskData, opts: RunOptions, device, log):
    """The condition's model and masks: pretrained, pruned, or pruned and retrained."""
    out = cond.dir()
    ckpt = out / "model.pt"
    if cond.kind in ("dense", "small"):
        if not ckpt.exists():
            torch.manual_seed(INIT_SEED + cond.seed)
            model = build_model(_model_config(cond, td, opts), device)
            log(f"pretraining {cond.id}: {count_parameters(model)}")
            state = out / "pretrain_state.pt"
            best, history = train_ntp(model, td.obs_train, td.obs_val, opts.pretrain, seed=cond.seed, log=log,
                                      resume_path=state if td.ckpt_every else None, ckpt_every=td.ckpt_every)
            model.load_state_dict(best)
            save_checkpoint(ckpt, model, history=history, condition=cond.id)
            state.unlink(missing_ok=True)
        model, _ = load_checkpoint(ckpt, device)
        return model, full_masks(model)

    dense_ckpt = cond.dense().dir() / "model.pt"
    if not dense_ckpt.exists():
        raise FileNotFoundError(f"{dense_ckpt} is missing; run {cond.dense().id} first")
    if cond.kind == "retrained" and ckpt.exists():
        model, _ = load_checkpoint(ckpt, device)
        return model, masks_to(torch.load(out / "masks.pt", map_location="cpu"), device)

    model, _ = load_checkpoint(dense_ckpt, device)
    masks = full_masks(model) if cond.method == "none" else _get_masks(cond, model, td.obs_train, opts)
    if not (out / "masks.pt").exists():  # reused from the one-shot sibling, or the unpruned control
        torch.save(masks_to(masks, "cpu"), out / "masks.pt")
        if cond.method != "none":
            (out / "masks.json").write_text((cond.sibling("oneshot").dir() / "masks.json").read_text())
    masks = masks_to(masks, device)
    apply_masks_(model, masks)
    if cond.kind == "retrained":
        log(f"retraining {cond.id}")
        # Keep the best validation weights, as in pretraining: with a constant learning rate the
        # loss occasionally spikes, and the last step may land on one.
        best, history = train_ntp(model, td.obs_train, td.obs_val, opts.recover, seed=RECOVER_SEED + cond.seed,
                                  masks=masks, log=log)
        model.load_state_dict(best)
        save_checkpoint(ckpt, model, history=history, condition=cond.id)
    return model, masks


def finalize_probe(cond: Condition, opts: RunOptions, log=print) -> dict | None:
    """Write ib.json once every probe dataset is done."""
    res = collect_probe(cond.dir() / "probe", opts.probe.num_datasets)
    if res is None:
        log(f"{cond.id}: probe not complete yet")
        return None
    wn = load_probe_data(cond, opts)
    if cond.task == "othello":
        ib = othello.othello_ib(res["pred"], wn.states_val)
    else:
        ib = lattice_ib(res["pred"], wn.states_val[:, :-1, 0].ravel(), cond.num_states)
    fit = res["fit_acc"]
    ib["fit"] = {"acc_mean": float(fit.mean()), "acc_median": float(np.median(fit)), "acc_min": float(fit.min()),
                 "loss_mean": float(res["fit_loss"].mean()), "per_dataset_acc": fit.tolist()}
    ib["seconds_per_dataset"] = float(res["seconds"].mean())
    (cond.dir() / "ib.json").write_text(json.dumps(ib, indent=2))
    a = ib["all_points"]
    log(f"{cond.id}: R-IB {a['same_state_ib']:.3f}±{a['same_state_stderr']:.3f} "
        f"D-IB {a['diff_state_loss']:.3f}±{a['diff_state_stderr']:.3f} fit {ib['fit']['acc_mean']:.3f}")
    return ib


def run_condition(cond: Condition, opts: RunOptions | None = None, *, device: str | None = None, log=print) -> None:
    opts = opts or RunOptions.for_task(cond.task)
    configure_torch()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cond.dir().mkdir(parents=True, exist_ok=True)
    _check_settings(cond, opts)
    if (cond.dir() / "ib.json").exists():
        return

    td = load_task(cond, device)
    model, masks = _materialize(cond, td, opts, device, log)

    ntp_path = cond.dir() / "ntp.json"
    if not ntp_path.exists():
        ntp = td.ntp_metrics(model)
        report = {"condition": cond.id, "ntp": ntp, "sparsity": sparsity_report(model, masks),
                  "params": count_parameters(model), "n_embd": model.config.n_embd}
        ntp_path.write_text(json.dumps(report, indent=2))
        headline = (f"legal-set acc {ntp['legal_set_acc']:.4f}" if "legal_set_acc" in ntp
                    else f"top-1 legal {ntp['top1_legal']:.4f}")
        log(f"{cond.id}: {headline}, sparsity {report['sparsity']['prunable_sparsity']:.3f}")

    run_probe(model, masks, load_probe_data(cond, opts), opts.probe, cond.dir() / "probe", device, log=log)
    finalize_probe(cond, opts, log)
