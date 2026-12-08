"""Inductive-bias metrics and next-token metrics.

IB metrics follow upstream experiments/gridworld/compute_inductive_bias.py, with the same
output keys (the paper's Figure 5 plots same_state_ib as R-IB and diff_state_loss as D-IB):

- same_state_ib: mean over same-state pairs of 1 - 2 * [predictions differ]
- diff_state_loss: mean over different-state pairs of 2 * [predictions differ]
- diff_state_same_pseudo_state_loss / diff_state_diff_pseudo_state_loss: the same D-IB
  restricted to pairs whose positions share / do not share a legal-move set

Each is averaged over pairs within a probe dataset, then over datasets; the stderr is
across datasets. Upstream builds an n x n x K pair array; here the pair counts come from
per-group label counts, which gives the same numbers in O(n K) and so can use every point.
"""

from __future__ import annotations

import numpy as np
import torch

from .lattice import legal_mask, pseudo_states


def _c2(n):
    n = np.asarray(n, dtype=np.float64)
    return n * (n - 1) / 2


def _mean_se(values: np.ndarray) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
    return float(values.mean()), float(se)


def ib_from_predictions(preds: np.ndarray, states: np.ndarray, pseudo: np.ndarray) -> dict:
    """preds: (n, K) discrete predictions of K probe fits at n inputs."""
    preds = np.asarray(preds)
    n, num_datasets = preds.shape
    _, st = np.unique(states, return_inverse=True)
    _, ps = np.unique(pseudo, return_inverse=True)
    st, ps = st.ravel(), ps.ravel()
    # Each state must fall in exactly one pseudo-state.
    pairs_seen = np.unique(np.stack([st, ps], 1), axis=0)
    if len(pairs_seen) != len(np.unique(st)):
        raise ValueError("pseudo-states must be a function of states")
    _, labels = np.unique(preds, return_inverse=True)
    labels = labels.reshape(preds.shape)
    num_labels = int(labels.max()) + 1

    total = _c2(n)
    same_state = _c2(np.bincount(st)).sum()
    same_pseudo = _c2(np.bincount(ps)).sum()
    pair_counts = {
        "same_state": same_state,
        "diff_state": total - same_state,
        "diff_state_same_pseudo_state": same_pseudo - same_state,
        "diff_state_diff_pseudo_state": total - same_pseudo,
    }

    out = {name: np.full(num_datasets, np.nan) for name in pair_counts}
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(num_datasets):
            lab = labels[:, k]
            differ_all = total - _c2(np.bincount(lab)).sum()
            differ_state = same_state - _c2(np.bincount(st * num_labels + lab)).sum()
            differ_pseudo = same_pseudo - _c2(np.bincount(ps * num_labels + lab)).sum()
            out["same_state"][k] = 1 - 2 * differ_state / same_state
            out["diff_state"][k] = 2 * (differ_all - differ_state) / pair_counts["diff_state"]
            out["diff_state_same_pseudo_state"][k] = (
                2 * (differ_pseudo - differ_state) / pair_counts["diff_state_same_pseudo_state"]
            )
            out["diff_state_diff_pseudo_state"][k] = (
                2 * (differ_all - differ_pseudo) / pair_counts["diff_state_diff_pseudo_state"]
            )

    result = {}
    for name, key, se_key in (
        ("same_state", "same_state_ib", "same_state_stderr"),
        ("diff_state", "diff_state_loss", "diff_state_stderr"),
        ("diff_state_same_pseudo_state", "diff_state_same_pseudo_state_loss", "diff_state_same_pseudo_state_stderr"),
        ("diff_state_diff_pseudo_state", "diff_state_diff_pseudo_state_loss", "diff_state_diff_pseudo_state_stderr"),
    ):
        result[key], result[se_key] = _mean_se(out[name])
    result["num_points"] = int(n)
    result["num_datasets"] = int(num_datasets)
    result["num_pairs"] = {k: float(v) for k, v in pair_counts.items()}
    result["per_dataset"] = {k: v.tolist() for k, v in out.items()}
    return result


def upstream_subsample(num_points: int, num_datasets: int, num_examples: int = 2000, seed: int = 0) -> np.ndarray:
    """The 2,000 points upstream's compute_discrete_inductive_bias evaluates on."""
    random_state = np.random.RandomState(seed)
    random_state.choice(range(num_datasets), int(1.0 * num_datasets), replace=False)
    return random_state.choice(range(num_points), size=num_examples, replace=False)


def lattice_ib(preds_kn: np.ndarray, states: np.ndarray, num_states: int) -> dict:
    """IB metrics for K probe fits; preds_kn is (K, n_points), states is (n_points,)."""
    preds = np.asarray(preds_kn).T
    states = np.asarray(states).ravel()
    pseudo = pseudo_states(states, num_states)
    out = {"all_points": ib_from_predictions(preds, states, pseudo), "upstream_subsample": None}
    if len(states) >= 2000:  # upstream draws 2,000 points; real runs have 100 x 99 = 9,900
        idx = upstream_subsample(len(states), preds.shape[1])
        out["upstream_subsample"] = ib_from_predictions(preds[idx], states[idx], pseudo[idx])
    return out


@torch.no_grad()
def lattice_ntp_metrics(model, obs_val: torch.Tensor, state_val: torch.Tensor, num_states: int,
                        tau: float = 0.1, batch_size: int = 250) -> dict:
    """Next-token quality against the true next-move distribution (uniform over legal moves).

    - kl: KL(true || model) per position, in nats; 0 for a perfect model
    - legal_set_acc: share of positions where {moves with p > tau} is exactly the legal set
    - illegal_mass: mean probability on illegal moves
    - top1_legal: share of positions whose most likely move is legal ("stay" always is,
      so this one is weak on the lattice)
    - val_loss: mean next-token cross-entropy, as in pretraining
    """
    was_training = model.training
    model.eval()
    legal_table = torch.as_tensor(legal_mask(num_states), device=obs_val.device)
    sums = {"kl": 0.0, "legal_set_acc": 0.0, "illegal_mass": 0.0, "top1_legal": 0.0, "val_loss": 0.0}
    count = 0
    for xb, sb in zip(obs_val.split(batch_size), state_val.split(batch_size)):
        x, y = xb[:, :-1].long(), xb[:, 1:].long()
        logits = model(x)[..., :3].float()
        logp = torch.log_softmax(logits, -1)
        p = logp.exp()
        legal = legal_table[sb[:, :-1, 0].long()]  # (b, t, 3)
        true = legal.float() / legal.sum(-1, keepdim=True)
        kl = (true * (torch.log(true.clamp_min(1e-12)) - logp)).masked_fill(~legal, 0).sum(-1)
        sums["kl"] += float(kl.sum())
        sums["legal_set_acc"] += float(((p > tau) == legal).all(-1).sum())
        sums["illegal_mass"] += float((p * (~legal)).sum(-1).sum())
        sums["top1_legal"] += float(legal.gather(-1, p.argmax(-1, keepdim=True)).sum())
        sums["val_loss"] += float(-logp.gather(-1, y).sum())
        count += kl.numel()
    model.train(was_training)
    out = {k: v / count for k, v in sums.items()}
    out["tau"] = tau
    out["num_positions"] = count
    return out
