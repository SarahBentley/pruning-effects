"""pruneib.othello against verbatim upstream code (tests/_upstream_othello.py), plus the
Othello pipeline end to end on CPU."""

import json
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import _upstream_othello as U
from pruneib import othello as O


def _games(n, seed=0):
    random.seed(seed)
    return [O.get_ood_game(0) for _ in range(n)]


def test_tokens_match_upstream():
    word_to_id, pad_id = U.get_word_to_id_mapping()
    assert pad_id == O.PAD and O.VOCAB_SIZE == len(word_to_id)
    assert {int(k): v for k, v in word_to_id.items() if k != "<pad>"} == O.WORD_TO_ID
    g = _games(1)[0]
    assert O.decode(O.encode(g)) == g
    assert np.array_equal(O.game_states(g), U.game_to_states(g))


@pytest.mark.parametrize("workers", [1, 3])
def test_eval_set_matches_upstream(workers):
    up_obs, up_states = U.generate_validation_set(depth=6)
    ours = O.build_eval_set(depth=6, workers=workers)
    assert np.array_equal(ours["obs"].astype(np.int64), up_obs.astype(np.int64))
    assert np.array_equal(ours["states"], up_states)


def test_white_noise_matches_upstream():
    games = _games(300)
    obs = np.stack([O.encode(g) for g in games])
    train_states = np.stack([U.game_to_states(g) for g in games])
    obs_k, y_k, pos_k, _ = O.white_noise_datasets(obs, num_datasets=3, dataset_size=20, seed=0)
    random_state = np.random.RandomState(0)  # upstream generate_white_noise.main
    for k in range(3):
        idx = random_state.choice(len(train_states), size=20, replace=False)
        noise, indices, _ = U.generate_state_dependent_noise(train_states[idx], 0 + k * 100)
        assert np.array_equal(obs_k[k, :, :, 0], obs[idx])
        assert np.array_equal(y_k[k], noise.astype(np.uint8))
        assert np.array_equal(pos_k[k], indices)


def _upstream_othello_ib(preds_kn, states_val, num_examples=2000, seed=0):
    """upstream compute_inductive_bias.main, from the saved extrapolations on."""
    k, n_eval = preds_kn.shape[0], states_val.shape[0]
    original_states = states_val.astype(np.int32)[:, 5:10, :].reshape(-1, 64)
    random_state = np.random.RandomState(seed)
    test_seeds = random_state.choice(range(k), k, replace=False)
    state_to_id = {}
    pseudo_states = np.array([U.build_pseudo_states(s, state_to_id) for s in original_states])
    state_tuples = [tuple(row) for row in original_states]
    unique_states = {state: idx for idx, state in enumerate(sorted(set(state_tuples)))}
    states = np.array([unique_states[s] for s in state_tuples])
    all_ext = np.stack([preds_kn[i].reshape(n_eval, -1)[:, 5:10].ravel() for i in range(k)], axis=1)
    ext_test = all_ext[:, test_seeds]
    if len(states) <= num_examples:
        example_indices = np.arange(len(states))
    else:
        example_indices = random_state.choice(range(len(states)), size=num_examples, replace=False)
    return U.compute_inductive_bias(ext_test[example_indices], states[example_indices],
                                    pseudo_states[example_indices])


@pytest.mark.parametrize("n_eval", [300, 450])  # 1,500 points (all used) and 2,250 (upstream's 2,000)
def test_othello_ib_matches_upstream(n_eval):
    base = _games(25, seed=1)  # repeats give same-state pairs
    rng = np.random.RandomState(0)
    games = [base[i] for i in rng.randint(0, len(base), n_eval)]
    obs = np.stack([O.encode(g) for g in games])[..., None]
    states = np.stack([O.game_states(g) for g in games])
    preds = rng.randint(0, 2, size=(4, n_eval * O.BLOCK_SIZE)).astype(np.int8)
    ours = O.othello_ib(preds, states, obs)["upstream_subsample"]
    up = _upstream_othello_ib(preds, states)
    keys = ["same_state_ib", "same_state_stderr", "diff_state_loss", "diff_state_stderr",
            "diff_state_same_pseudo_state_loss", "diff_state_same_pseudo_state_stderr",
            "diff_state_diff_pseudo_state_loss", "diff_state_diff_pseudo_state_stderr"]
    for key, value in zip(keys, up[:8]):  # NaN where a pair type is empty, on both sides
        assert ours[key] == pytest.approx(value, abs=1e-9, nan_ok=True), key


def test_pseudo_states_match_upstream():
    boards = np.concatenate([O.game_states(g)[: len(g)] for g in _games(40, seed=4)])  # all positions
    ours = O.pseudo_states_upstream(boards)
    table = {}
    up = np.array([U.build_pseudo_states(s.astype(np.int32), table) for s in boards])
    assert len(set(up)) < len(up) - 100  # boards that share a legal-move set
    pairs = list(zip(ours, up))  # the same partition: a one-to-one relabelling
    assert len(set(pairs)) == len(set(ours)) == len(set(up))


class _LegalUniform(torch.nn.Module):
    """Predicts the true next-move distribution: uniform over legal moves."""

    def forward(self, x, targets=None):
        rows = [O.legal_after_each_move(O.decode(r[:, 0].numpy())) for r in x]
        legal = torch.as_tensor(np.stack(rows))[:, : x.shape[1]]
        logits = torch.where(legal, 0.0, -1e4)
        if targets is None:
            return logits
        t = targets[..., 0]
        loss = F.cross_entropy(logits.reshape(-1, O.VOCAB_SIZE), t.reshape(-1), ignore_index=O.PAD,
                               reduction="none").reshape(t.shape)
        mask = (t != O.PAD).float()
        return logits, (loss * mask).sum(1) / mask.sum(1)


def test_ntp_metrics_perfect_model():
    games = _games(6, seed=2)
    obs = torch.as_tensor(np.stack([O.encode(g) for g in games])[..., None])
    legal = torch.as_tensor(np.stack([O.legal_after_each_move(g) for g in games]))
    m = O.othello_ntp_metrics(_LegalUniform(), obs, legal, batch_size=4)
    assert m["kl"] == pytest.approx(0, abs=1e-4)
    assert m["top1_legal"] == 1.0 and m["illegal_mass"] < 1e-6
    assert m["num_positions"] == sum(len(g) - 1 for g in games)


def _tiny_othello_data():
    games = _games(400, seed=3)
    obs = np.stack([O.encode(g) for g in games])
    d = O.othello_dir()
    d.mkdir(parents=True)
    np.save(d / "obs_train.npy", obs[:360, :, None])
    np.save(d / "obs_val.npy", obs[360:, :, None])
    np.save(d / "legal_val.npy", np.stack([O.legal_after_each_move(g) for g in games[360:380]]))
    ev = O.build_eval_set(depth=6, workers=1)
    wn = O.white_noise_datasets(obs[:360], num_datasets=4, dataset_size=8, seed=0)
    np.savez(O.white_noise_path(4, 8), obs_train=wn[0], y_train=wn[1], pos_train=wn[2], train_idx=wn[3],
             obs_val=ev["obs"], states_val=ev["states"])


def test_othello_pipeline():
    from pruneib.conditions import Condition
    from pruneib.probe import ProbeCfg
    from pruneib.run import RunOptions, run_condition
    from pruneib.training import TrainCfg

    _tiny_othello_data()
    opts = RunOptions(pretrain=TrainCfg(iters=6, batch_size=16, eval_every=3),
                      recover=TrainCfg(iters=4, batch_size=16, eval_every=2),
                      probe=ProbeCfg(num_datasets=4, dataset_size=8, iters=3, chunk=2),
                      n_embd=24, n_layer=2, wanda_calib=16)
    log = lambda *_: None
    ids = ["othello/gpt/seed0/dense", "othello/gpt/seed0/oneshot/wanda/s50",
           "othello/gpt/seed0/retrained/magnitude/s75", "othello/gpt/seed0/retrained/none/s00",
           "othello/gpt/seed0/small/s75", "othello/gpt/seed0/oneshot/channel_wanda/s75",
           "othello/gpt/seed0/retrained/channel_magnitude/s75"]
    for cid in ids:
        cond = Condition.parse(cid)
        assert cond.id == cid and cond.task == "othello"
        run_condition(cond, opts, device="cpu", log=log)
        ntp = json.loads((cond.dir() / "ntp.json").read_text())
        ib = json.loads((cond.dir() / "ib.json").read_text())
        assert 0 <= ntp["ntp"]["top1_legal"] <= 1 and np.isfinite(ntp["ntp"]["kl"])
        assert ib["eval"]["num_points"] == 5 * 5  # depth-6 eval set: 5 openings x positions 5-9
    pruned = Condition.parse("othello/gpt/seed0/retrained/magnitude/s75")
    assert json.loads((pruned.dir() / "ntp.json").read_text())["sparsity"]["prunable_sparsity"] == pytest.approx(0.75, abs=0.02)
    assert Condition.parse("othello/gpt/seed0/retrained/magnitude/s75").dense().id == "othello/gpt/seed0/dense"
    channel = Condition.parse("othello/gpt/seed0/retrained/channel_magnitude/s75")
    assert json.loads((channel.dir() / "ntp.json").read_text())["sparsity"]["prunable_sparsity"] == pytest.approx(0.5)


def test_pretraining_resumes(tmp_path):
    """A checkpointed run stopped half way and resumed ends exactly where an unbroken run does."""
    from conftest import tiny_model, random_inputs
    from pruneib.training import TrainCfg, train_ntp

    obs, val = random_inputs(64, 20, seed=1).to(torch.uint8), random_inputs(16, 20, seed=2).to(torch.uint8)
    cfg = TrainCfg(iters=8, batch_size=8, eval_every=2)
    full = tiny_model("gpt")
    best_full, hist_full = train_ntp(full, obs, val, cfg, seed=0, log=lambda *_: None)
    ckpt = tmp_path / "ckpt.pt"
    half = tiny_model("gpt")
    train_ntp(half, obs, val, TrainCfg(iters=8, batch_size=8, eval_every=2), seed=0, log=lambda *_: None,
              resume_path=ckpt, ckpt_every=2, stop_after=4)
    resumed = tiny_model("gpt", seed=5)  # different init: everything must come from the checkpoint
    best_res, hist_res = train_ntp(resumed, obs, val, cfg, seed=0, log=lambda *_: None,
                                   resume_path=ckpt, ckpt_every=2)
    assert [h["val_loss"] for h in hist_res] == pytest.approx([h["val_loss"] for h in hist_full])
    assert all(torch.allclose(best_full[k], best_res[k]) for k in best_full)
