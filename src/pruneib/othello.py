"""Othello: synthetic games, the probe's evaluation set, white-noise datasets and metrics.

Follows inductive-bias-probes experiments/othello @ 75152cc (generate_data.py,
generate_white_noise.py, compute_inductive_bias.py, compute_legal_next_moves.py), with the board
engine of othello_world (pruneib.upstream.othello_world, verbatim).

Tokens: the 60 squares other than the four centre squares, in square order, are tokens 0-59;
60 pads games that end before move 60 (upstream get_word_to_id_mapping). Sequences are 60
tokens, the model sees 59 (block size 59).

Differences from upstream, all deliberate:
- Training games are generated here with upstream's own generator (othello_world
  ``get_ood_game``: uniformly random legal moves until neither side can move), seeded per chunk
  of 10,000 games so the data can be rebuilt. Upstream downloads Othello World's 20M games, made
  by the same generator without a seed. As upstream, duplicates are removed; the split is a
  random permutation (upstream sorts the games and keeps the first 20M for training).
- The opening search behind the evaluation set runs in parallel over the 56 three-move
  openings; leaves are concatenated in upstream's depth-first order, so the result is the same.
- Pseudo-states: upstream groups positions by ``get_valid_moves()`` of a fresh board whose
  colour to move is always black (``build_pseudo_states``). That is kept for the headline split;
  ``pseudo_to_move`` also records the split by the legal moves of the side actually to move.
- Next-token quality: besides upstream's top-1 legal-move accuracy, KL to the true next-move
  distribution (uniform over legal moves, which is how the synthetic games are made) and the
  probability put on illegal moves, on held-out games.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import paths
from .metrics import ib_from_predictions, upstream_subsample
from .upstream.othello_reversible import ReversibleOthelloBoardState
from .upstream.othello_world import OthelloBoardState, get_ood_game

SQUARES = [i for i in range(64) if i not in (27, 28, 35, 36)]
WORD_TO_ID = {sq: i for i, sq in enumerate(SQUARES)}
PAD = 60
VOCAB_SIZE = 61
SEQ_LEN = 60
BLOCK_SIZE = SEQ_LEN - 1
TOKEN_TO_SQUARE = np.array(SQUARES + [-1])
CHUNK = 10_000  # games per generator seed
EVAL_POSITIONS = slice(5, 10)  # upstream compute_inductive_bias: boards after moves 6-10
EVAL_DEPTH = 10


def othello_dir() -> Path:
    return paths.data_dir() / "othello"


# ---------------------------------------------------------------- games and states

def encode(game) -> np.ndarray:
    out = np.full(SEQ_LEN, PAD, np.uint8)
    out[: len(game)] = [WORD_TO_ID[m] for m in game]
    return out


def decode(tokens) -> list[int]:
    tokens = np.asarray(tokens).ravel()
    return [int(TOKEN_TO_SQUARE[t]) for t in tokens if t != PAD]


def game_states(game) -> np.ndarray:
    """(60, 64) int8 board after each move, rows past the end zero (upstream game_to_states).
    Values: 0 white, 1 empty, 2 black."""
    states = np.array(OthelloBoardState().get_gt(game, "get_state")).astype(np.int8)
    return np.pad(states, ((0, SEQ_LEN - len(states)), (0, 0)), constant_values=0)


def legal_after_each_move(game) -> np.ndarray:
    """(59, 61) bool: tokens legal as move t+2 after the first t+1 moves (t = 0..58), with
    othello_world's rule that a side with no move passes. All False once the game is over."""
    out = np.zeros((BLOCK_SIZE, VOCAB_SIZE), bool)
    board = OthelloBoardState()
    for t in range(min(len(game), BLOCK_SIZE)):
        board.update([game[t]])
        for m in board.get_valid_moves():
            out[t, WORD_TO_ID[m]] = True
    return out


def _games_chunk(args) -> np.ndarray:
    seed, chunk = args
    random.seed(seed * 1_000_003 + chunk)  # get_ood_game draws from the global `random`
    return np.stack([encode(get_ood_game(0)) for _ in range(CHUNK)])


def generate_game_part(part: int, parts: int, num_games: int, seed: int = 0, workers: int | None = None) -> Path:
    """Chunks [part * n/parts, (part+1) * n/parts) of the synthetic games, one node's share."""
    num_chunks = -(-num_games // CHUNK)
    per = -(-num_chunks // parts)
    chunks = range(part * per, min((part + 1) * per, num_chunks))
    out = othello_dir() / "parts" / f"games_seed{seed}_{part:02d}_of_{parts:02d}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    with mp.Pool(workers or mp.cpu_count()) as pool:
        games = np.concatenate(list(pool.imap(_games_chunk, [(seed, c) for c in chunks])))
    np.save(out, games)
    return out


# ---------------------------------------------------------------- evaluation set (opening search)

def _explore(game, depth, max_depth, moves, seqs, boards):
    """upstream generate_white_noise.explore_moves, recording int8 boards."""
    if depth == max_depth:
        seqs.append(list(moves))
        boards.append((game.state + 1).astype(np.int8).ravel())
        return
    for move in game.get_valid_moves():
        try:
            flip_info = game.get_flips_info(move)
        except ValueError:
            continue
        game.apply_move(flip_info)
        moves.append(move)
        _explore(game, depth + 1, max_depth, moves, seqs, boards)
        moves.pop()
        game.undo_move(flip_info)


def _explore_from(args):
    prefix, max_depth = args
    game = ReversibleOthelloBoardState()
    for move in prefix:
        game.apply_move(game.get_flips_info(move))
    seqs, boards = [], []
    _explore(game, len(prefix), max_depth, list(prefix), seqs, boards)
    if not seqs:
        return np.zeros((0, max_depth), np.int8), np.zeros((0, 64), np.int8)
    return np.array(seqs, np.int8), np.stack(boards)


def all_openings(depth: int, prefix_depth: int = 3, workers: int | None = None):
    """Every legal ``depth``-move opening and its board, in upstream's depth-first order."""
    prefixes, _ = [], []
    _explore(ReversibleOthelloBoardState(), 0, min(prefix_depth, depth), [], prefixes, _)
    jobs = [(p, depth) for p in prefixes]
    if workers == 1:
        parts = [_explore_from(j) for j in jobs]
    else:
        with mp.Pool(workers or min(len(jobs), mp.cpu_count())) as pool:
            parts = pool.map(_explore_from, jobs, chunksize=1)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def select_eval_sequences(seqs: np.ndarray, boards: np.ndarray, idx: int = 5) -> tuple[np.ndarray, dict]:
    """upstream generate_validation_set: take the idx-th most common board, then every opening
    that plays the same set of moves as the first opening reaching it."""
    _, first, inverse = np.unique(boards, axis=0, return_index=True, return_inverse=True)
    rank = np.empty(len(first), np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    board_ids = rank[inverse.ravel()]  # ids in order of first appearance, as upstream's dict
    counts = np.bincount(board_ids)
    order = np.argsort(counts)
    chosen = order[-idx]
    first_seq = seqs[np.where(board_ids == chosen)[0][0]]
    match = np.where((np.sort(seqs, axis=1) == np.sort(first_seq)).all(axis=1))[0]
    meta = {
        "num_openings": int(len(seqs)),
        "num_boards": int(len(counts)),
        "top_counts": counts[order[-idx - 2:]][::-1].tolist(),
        "chosen_board_count": int(counts[chosen]),
        "chosen_rank_tied": bool((counts == counts[chosen]).sum() > 1),
        "first_sequence": [int(m) for m in first_seq],
        "num_eval_sequences": int(len(match)),
    }
    return seqs[match], meta


def build_eval_set(depth: int = EVAL_DEPTH, workers: int | None = None) -> dict:
    seqs, boards = all_openings(depth, workers=workers)
    chosen, meta = select_eval_sequences(seqs, boards)
    games = [[int(m) for m in s] for s in chosen]
    return {
        "obs": np.stack([encode(g) for g in games])[..., None],
        "states": np.stack([game_states(g) for g in games]),
        "meta": meta,
    }


# ---------------------------------------------------------------- white noise (probe datasets)

def generate_state_dependent_noise(states, random_seed, state_to_noise=None):
    """upstream generate_white_noise.generate_state_dependent_noise, verbatim."""
    batch_size, seq_length, state_dim = states.shape
    random_state = np.random.RandomState(random_seed)
    if state_to_noise is None:
        state_to_noise = {}
    states_2d = states.reshape(-1, state_dim)
    noise_flat = np.zeros((states_2d.shape[0], 1))
    for i, state in enumerate(states_2d):
        state_tuple = tuple(state)
        if state_tuple not in state_to_noise:
            state_to_noise[state_tuple] = random_state.randint(0, 2)
        noise_flat[i] = state_to_noise[state_tuple]
    noise = noise_flat.reshape(batch_size, seq_length, 1)
    indices = random_state.randint(0, seq_length - 1, size=batch_size)
    return noise.astype(np.float32), indices, state_to_noise


def white_noise_datasets(obs_train: np.ndarray, num_datasets: int = 100, dataset_size: int = 100, seed: int = 0):
    """upstream generate_white_noise.main: per dataset, draw training games, label each board
    with a random bit, label one position per game."""
    random_state = np.random.RandomState(seed)
    obs, ys, pos, idxs = [], [], [], []
    for k in range(num_datasets):
        idx = random_state.choice(len(obs_train), size=dataset_size, replace=False)
        states = np.stack([game_states(decode(obs_train[i])) for i in idx])
        noise, indices, _ = generate_state_dependent_noise(states, seed + k * 100)
        obs.append(obs_train[idx].reshape(dataset_size, SEQ_LEN, 1))
        ys.append(noise.astype(np.uint8))
        pos.append(indices)
        idxs.append(idx)
    return np.stack(obs), np.stack(ys), np.stack(pos), np.stack(idxs)


def white_noise_path(num_datasets: int, dataset_size: int) -> Path:
    return othello_dir() / f"white_noise_K{num_datasets}_n{dataset_size}.npz"


# ---------------------------------------------------------------- assembling the data folder

def finish_data(seed: int = 0, num_train: int = 20_000_000, num_val: int = 10_000, num_legal: int = 2_000,
                num_datasets: int = 100, dataset_size: int = 100, log=print) -> None:
    d = othello_dir()
    parts = sorted((d / "parts").glob(f"games_seed{seed}_*.npy"))
    games = np.concatenate([np.load(p) for p in parts])
    log(f"{len(games)} games from {len(parts)} parts")
    games = np.unique(games, axis=0)
    log(f"{len(games)} after removing duplicates")
    if len(games) < num_train + num_val:
        raise ValueError(f"need {num_train + num_val} games, have {len(games)}")
    games = games[np.random.RandomState(seed).permutation(len(games))]
    train, val = games[:num_train], games[num_train:num_train + num_val]
    np.save(d / "obs_train.npy", train[..., None])
    np.save(d / "obs_val.npy", val[..., None])
    legal = np.stack([legal_after_each_move(decode(g)) for g in val[:num_legal]])
    np.save(d / "legal_val.npy", legal)
    log(f"train {train.shape}, val {val.shape}, legal masks {legal.shape}")
    ev = np.load(d / "eval_set.npz")
    obs, ys, pos, idx = white_noise_datasets(train, num_datasets, dataset_size, seed)
    np.savez(white_noise_path(num_datasets, dataset_size), obs_train=obs, y_train=ys, pos_train=pos,
             train_idx=idx, obs_val=ev["obs"], states_val=ev["states"])
    meta = {"seed": seed, "num_games_generated": int(sum(len(np.load(p, mmap_mode="r")) for p in parts)),
            "num_unique": int(len(games)), "num_train": num_train, "num_val": num_val,
            "num_legal": num_legal, "white_noise": [num_datasets, dataset_size]}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"wrote {d}")


def save_eval_set(depth: int = EVAL_DEPTH, workers: int | None = None) -> dict:
    ev = build_eval_set(depth, workers)
    othello_dir().mkdir(parents=True, exist_ok=True)
    np.savez(othello_dir() / "eval_set.npz", obs=ev["obs"], states=ev["states"])
    (othello_dir() / "eval_set.json").write_text(json.dumps(ev["meta"], indent=2))
    return ev["meta"]


@dataclass
class OthelloData:
    obs_train: np.ndarray  # (N, 60, 1) uint8
    obs_val: np.ndarray  # (N_val, 60, 1) uint8
    legal_val: np.ndarray  # (num_legal, 59, 61) bool, for the first num_legal validation games
    block_size: int = BLOCK_SIZE


def load_othello(mmap: bool = False) -> OthelloData:
    d = othello_dir()
    mode = "r" if mmap else None
    return OthelloData(np.load(d / "obs_train.npy", mmap_mode=mode), np.load(d / "obs_val.npy"),
                       np.load(d / "legal_val.npy"))


# ---------------------------------------------------------------- metrics

def _pseudo_ids(keys) -> np.ndarray:
    table: dict = {}
    return np.array([table.setdefault(k, len(table)) for k in keys])


def pseudo_states_upstream(boards: np.ndarray) -> np.ndarray:
    """upstream build_pseudo_states: valid moves of the board with black to move."""
    keys = []
    for s in boards:
        game = OthelloBoardState()
        game.state = np.copy((s.astype(np.int32) - 1).reshape(8, 8))
        keys.append(frozenset(game.get_valid_moves()))
    return _pseudo_ids(keys)


def pseudo_states_to_move(obs_val: np.ndarray, positions=EVAL_POSITIONS) -> np.ndarray:
    """Valid moves of the side actually to move, after each evaluation position (none past the
    end of a shorter sequence, whose board upstream pads with zeros)."""
    keys = []
    for tokens in obs_val:
        game = decode(tokens)
        board = OthelloBoardState()
        for t in range(positions.stop):
            if t < len(game):
                board.update([game[t]])
            if t >= positions.start:
                keys.append(frozenset(board.get_valid_moves()) if t < len(game) else frozenset())
    return _pseudo_ids(keys)


def othello_ib(preds_kn: np.ndarray, states_val: np.ndarray, obs_val: np.ndarray) -> dict:
    """IB metrics for K probe fits. preds_kn is (K, n_eval * 59) as saved by the probe."""
    k = preds_kn.shape[0]
    n_eval = states_val.shape[0]
    preds = np.asarray(preds_kn).reshape(k, n_eval, BLOCK_SIZE)[:, :, EVAL_POSITIONS].reshape(k, -1).T
    boards = states_val[:, EVAL_POSITIONS, :].reshape(-1, 64)
    _, states = np.unique(boards, axis=0, return_inverse=True)
    states = states.ravel()
    pseudo = pseudo_states_upstream(boards)
    out = {"all_points": ib_from_predictions(preds, states, pseudo)}
    # upstream uses every point when there are at most 2,000, else its random 2,000
    idx = upstream_subsample(len(states), k) if len(states) > 2000 else np.arange(len(states))
    out["upstream_subsample"] = ib_from_predictions(preds[idx], states[idx], pseudo[idx])
    tm = ib_from_predictions(preds, states, pseudo_states_to_move(obs_val))
    out["pseudo_to_move"] = {key: v for key, v in tm.items() if "pseudo" in key}
    out["eval"] = {"num_sequences": int(n_eval), "num_points": int(len(states)),
                   "num_states": int(states.max() + 1), "num_pseudo_states": int(pseudo.max() + 1)}
    return out


@torch.no_grad()
def othello_ntp_metrics(model, obs_val: torch.Tensor, legal_val: torch.Tensor, batch_size: int = 250) -> dict:
    """Next-token quality on held-out games (first len(legal_val) of them).

    - top1_legal: share of positions whose most likely next move is legal (upstream Table 6)
    - kl: KL(true || model), true = uniform over legal moves, nats; 0 for a perfect model
    - illegal_mass: mean probability on illegal moves
    - val_loss: mean next-token cross-entropy over all held-out positions
    Positions whose next token is the pad (game over) are left out.
    """
    from .training import ntp_val_loss

    was_training = model.training
    model.eval()
    sums = {"kl": 0.0, "illegal_mass": 0.0, "top1_legal": 0.0}
    count = 0
    obs = obs_val[: len(legal_val)]
    for xb, lb in zip(obs.split(batch_size), legal_val.split(batch_size)):
        x, y = xb[:, :-1].long(), xb[:, 1:, 0].long()
        logp = torch.log_softmax(model(x).float(), -1)
        valid = y != PAD
        legal = lb.bool()
        n_legal = legal.sum(-1).clamp_min(1)
        kl = -torch.log(n_legal.float()) - (logp.masked_fill(~legal, 0).sum(-1) / n_legal)
        p = logp.exp()
        sums["kl"] += float(kl[valid].sum())
        sums["illegal_mass"] += float((p * (~legal)).sum(-1)[valid].sum())
        sums["top1_legal"] += float(legal.gather(-1, p.argmax(-1, keepdim=True))[..., 0][valid].sum())
        count += int(valid.sum())
    out = {k: v / count for k, v in sums.items()}
    out["val_loss"] = ntp_val_loss(model, obs_val)
    out["num_positions"] = count
    model.train(was_training)
    return out
