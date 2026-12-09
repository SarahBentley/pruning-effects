"""Run one condition end to end. Every step writes a file and is skipped if it exists.

Folder of a condition (paths.runs_dir() / condition id):
    settings.json   effective settings; a rerun with different settings is refused
    model.pt        dense / small / retrained weights (one-shot reuses the dense file)
    masks.pt        pruning masks (bool, True = keep)
    ntp.json        next-token metrics, sparsity report, parameter counts
    probe/          chunk_*.npz: predictions and fit of every probe dataset
    ib.json         IB metrics, written once every probe dataset is done
    probe_unmasked/, ib_unmasked.json
                    the same with the mask released during the probe fine-tune (--release-mask)
    probe_dense_frozen/, ib_dense_frozen.json
                    control (--dense-frozen): the unpruned counterpart probed with only the
                    entries this condition keeps trainable
    pretrain_state.pt
                    Othello pretraining state, saved every OTHELLO_CKPT_EVERY steps so a stopped
                    job resumes; removed once model.pt is written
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
from .pruning import apply_masks_, compute_masks, full_masks, masks_to, sparsity_report
from .training import (OTHELLO_CKPT_EVERY, OTHELLO_PRETRAIN, OTHELLO_RECOVER, PRETRAIN, RECOVER, TrainCfg,
                       configure_torch, train_ntp)

# Seed offsets keep the streams for initialisation, masks, calibration and recovery apart.
INIT_SEED = 1337
MASK_SEED = 10_000
CALIB_SEED = 20_000
RECOVER_SEED = 30_000


@dataclass(frozen=True)
class RunOptions:
    pretrain: TrainCfg = PRETRAIN
    recover: TrainCfg = RECOVER
    probe: ProbeCfg = field(default_factory=ProbeCfg)
    n_embd: int | None = None  # None = upstream default (768)
    n_layer: int | None = None  # None = upstream default (GPT 12, LSTM 2)
    wanda_calib: int = 128
    deterministic: bool = False  # bit-reproducible GPU kernels (training.configure_torch)

    @classmethod
    def for_task(cls, task: str, **kwargs) -> "RunOptions":
        """Defaults of a task: the lattice's are the class defaults; Othello trains longer."""
        if task == "othello":
            kwargs.setdefault("pretrain", OTHELLO_PRETRAIN)
            kwargs.setdefault("recover", OTHELLO_RECOVER)
        return cls(**kwargs)


def _settings(cond: Condition, opts: RunOptions) -> dict:
    s = {
        "condition": cond.id,
        "model": {"n_embd": opts.n_embd, "n_layer": opts.n_layer},
        "probe": opts.probe.to_dict(),
    }
    if opts.deterministic:  # only recorded when on, so the study's settings files still match
        s["deterministic"] = True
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
    if path.exists():
        old = json.loads(path.read_text())
        if old != new:
            raise RuntimeError(
                f"{cond.id} was started with other settings.\nold: {old}\nnew: {new}\n"
                "Use another PRUNEIB_ROOT, or delete the condition folder."
            )
    else:
        path.write_text(json.dumps(new, indent=2))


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
        return make_config(cond.arch, input_vocab_size=td.vocab_size, output_vocab_size=td.vocab_size,
                           block_size=td.block_size, n_embd=n_embd, n_layer=n_layer, mask_id=td.mask_id)

    base = cfg(opts.n_embd, opts.n_layer)
    if cond.kind != "small":
        return base
    return cfg(matched_width(cond.arch, base.n_embd, cond.sparsity, base.n_head or 1), base.n_layer)


def _get_masks(cond, model, obs_train, opts, device):
    path = cond.dir() / "masks.pt"
    oneshot_path = cond.sibling("oneshot").dir() / "masks.pt" if cond.method != "none" else None
    for p in (path, oneshot_path):
        if p is not None and p.exists():
            return masks_to(torch.load(p, map_location="cpu"), device)
    calib_idx = np.random.RandomState(CALIB_SEED + cond.seed).choice(len(obs_train), opts.wanda_calib, replace=False)
    calib_x = obs_train[torch.as_tensor(calib_idx, device=obs_train.device), :-1].long()
    masks = compute_masks(cond.method, model, cond.sparsity, seed=MASK_SEED + cond.seed, calib_x=calib_x)
    torch.save(masks_to(masks, "cpu"), path)
    return masks_to(masks, device)


def _materialize(cond, td: TaskData, opts, device, log):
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
    masks = _get_masks(cond, model, td.obs_train, opts, device)
    if not (out / "masks.pt").exists():
        torch.save(masks_to(masks, "cpu"), out / "masks.pt")
    apply_masks_(model, masks)
    if cond.kind == "retrained":
        log(f"recovery training {cond.id}")
        # Best validation weights within the fixed budget, as in pretraining: with a constant
        # learning rate the loss occasionally spikes, and the last step may land on one.
        best, history = train_ntp(model, td.obs_train, td.obs_val, opts.recover, seed=RECOVER_SEED + cond.seed,
                                  masks=masks, keep_best=True, log=log)
        model.load_state_dict(best)
        save_checkpoint(ckpt, model, history=history, condition=cond.id)
    return model, masks


# Probe variant -> (chunk folder, result file). "masked" is the main design; "unmasked" lets
# the probe fine-tune train every weight, pruned ones included; "dense_frozen" probes the dense
# model (given the same retraining) through this condition's mask: the probe may update only the
# kept entries, the others stay at their dense values (control, see _probe_dense_frozen).
PROBE_VARIANTS = {"masked": ("probe", "ib.json"), "unmasked": ("probe_unmasked", "ib_unmasked.json"),
                  "dense_frozen": ("probe_dense_frozen", "ib_dense_frozen.json")}
PROBE_MASK_LABEL = {"masked": "kept", "unmasked": "released", "dense_frozen": "dense model, pruned entries frozen"}


def finalize_probe(cond: Condition, opts: RunOptions, log=print, variant: str = "masked") -> dict | None:
    out = cond.dir()
    folder, result_file = PROBE_VARIANTS[variant]
    res = collect_probe(out / folder, opts.probe.num_datasets)
    if res is None:
        log(f"{cond.id}: probe not complete yet")
        return None
    wn = load_probe_data(cond, opts)
    if cond.task == "othello":
        ib = othello.othello_ib(res["pred"], wn.states_val, wn.obs_val)
    else:
        states = wn.states_val[:, :-1, 0].ravel()
        ib = lattice_ib(res["pred"], states, cond.num_states)
    fit = res["fit_acc"]
    ib["fit"] = {
        "acc_mean": float(fit.mean()),
        "acc_median": float(np.median(fit)),
        "acc_min": float(fit.min()),
        "share_acc_ge_0.95": float((fit >= 0.95).mean()),
        "loss_mean": float(res["fit_loss"].mean()),
        "per_dataset_acc": fit.tolist(),
    }
    ib["seconds_per_dataset"] = float(res["seconds"].mean())
    ib["probe_mask"] = PROBE_MASK_LABEL[variant]
    if variant == "dense_frozen":
        ib["probed_model"] = _dense_frozen_base(cond).id
    if "regrown" in res:
        ib["regrown_weights_mean"] = float(res["regrown"].mean())
    (out / result_file).write_text(json.dumps(ib, indent=2))
    a = ib["all_points"]
    log(f"{cond.id} ({variant} probe): R-IB {a['same_state_ib']:.3f}±{a['same_state_stderr']:.3f} "
        f"D-IB {a['diff_state_loss']:.3f}±{a['diff_state_stderr']:.3f} fit {ib['fit']['acc_mean']:.3f}")
    return ib


def _dense_frozen_base(cond: Condition) -> Condition:
    """The unpruned counterpart of a pruned condition: the dense model given the same retraining
    (retrained arm) or the dense model itself (one-shot arm)."""
    if cond.kind == "retrained":
        return Condition(cond.num_states, cond.arch, cond.seed, "retrained", "none", 0.0, task=cond.task)
    return cond.dense()


def _probe_dense_frozen(cond: Condition, opts: RunOptions, device, log, probe_datasets) -> None:
    """Is the masked probe's gain about sparse fine-tuning alone? Probe the unpruned counterpart
    through this condition's mask: same trainable entries as the pruned model's masked probe,
    but the other entries keep their dense values instead of being zero."""
    if cond.kind not in ("oneshot", "retrained") or cond.method == "none":
        raise ValueError(f"{cond.id}: the dense_frozen probe needs a pruned condition (it supplies the mask)")
    folder, result_file = PROBE_VARIANTS["dense_frozen"]
    if (cond.dir() / result_file).exists():
        return
    base = _dense_frozen_base(cond)
    ckpt = base.dir() / "model.pt"
    mask_file = next((p for p in (cond.dir() / "masks.pt", cond.sibling("oneshot").dir() / "masks.pt") if p.exists()),
                     None)
    if not ckpt.exists() or mask_file is None:
        raise FileNotFoundError(f"{cond.id}: needs {ckpt} and this condition's masks.pt")
    model, _ = load_checkpoint(ckpt, device)
    masks = masks_to(torch.load(mask_file, map_location="cpu"), device)
    log(f"{cond.id}: probing {base.id} with the entries pruned here frozen")
    wn = load_probe_data(cond, opts)
    run_probe(model, masks, wn, opts.probe, cond.dir() / folder, device, probe_datasets, log,
              keep_mask=False, freeze=True)
    finalize_probe(cond, opts, log, "dense_frozen")


def run_condition(cond: Condition, opts: RunOptions | None = None, *, probe_datasets: range | None = None,
                  do_probe: bool = True, device: str | None = None, log=print,
                  probe_variant: str = "masked") -> None:
    opts = opts or RunOptions.for_task(cond.task)
    configure_torch(opts.deterministic)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cond.dir().mkdir(parents=True, exist_ok=True)
    _check_settings(cond, opts)
    if probe_variant == "dense_frozen":
        if do_probe:
            _probe_dense_frozen(cond, opts, device, log, probe_datasets)
        return

    td = load_task(cond, device)
    model, masks = _materialize(cond, td, opts, device, log)

    ntp_path = cond.dir() / "ntp.json"
    if not ntp_path.exists():
        ntp = td.ntp_metrics(model)
        report = {
            "condition": cond.id,
            "ntp": ntp,
            "sparsity": sparsity_report(model, masks),
            "params": count_parameters(model),
            "n_embd": model.config.n_embd,
        }
        ntp_path.write_text(json.dumps(report, indent=2))
        headline = (f"legal-set acc {ntp['legal_set_acc']:.4f}" if "legal_set_acc" in ntp
                    else f"top-1 legal {ntp['top1_legal']:.4f}")
        log(f"{cond.id}: {headline}, KL {ntp['kl']:.5f}, sparsity {report['sparsity']['prunable_sparsity']:.3f}")

    folder, result_file = PROBE_VARIANTS[probe_variant]
    if do_probe and not (cond.dir() / result_file).exists():
        wn = load_probe_data(cond, opts)
        run_probe(model, masks, wn, opts.probe, cond.dir() / folder, device, probe_datasets, log,
                  keep_mask=probe_variant == "masked")
        finalize_probe(cond, opts, log, probe_variant)
