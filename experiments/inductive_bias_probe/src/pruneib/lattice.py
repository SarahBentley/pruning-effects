"""Lattice task (upstream calls it "gridworld"): data, probe datasets, legal moves.

Generation is ported from inductive-bias-probes@75152cc
(experiments/gridworld/generate_data.py and generate_white_noise.py). The random calls are
made in the same order as upstream, so with the default arguments and num_states
(2, 3, 4, 5) the arrays equal upstream's. Extra lattice sizes go after those.

Tokens: 0 = left, 1 = stay, 2 = right. Moving off either end is illegal.
``state[:, t]`` is the position after move ``t``; it decides which move ``t + 1`` is legal
and which white-noise label position ``t`` gets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths

MOVE_TO_TOKEN = {-1: 0, 0: 1, 1: 2}
LEFT, STAY, RIGHT = 0, 1, 2
VOCAB_SIZE = 3
DEFAULT_NUM_STATES = (2, 3, 4, 5)


# --------------------------------------------------------------------------- generation


def generate_sequences(
    random_state: np.random.RandomState,
    num_sequences: int,
    num_states: int,
    sequence_length: int,
    allow_all_moves_at_boundary: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Random walks on a line of ``num_states`` positions (upstream logic, unchanged)."""
    current_states = np.zeros((num_sequences,), dtype=np.int32)
    string_sequences = np.zeros((num_sequences, sequence_length), dtype=np.int32)
    state_sequences = np.zeros((num_sequences, sequence_length), dtype=np.int32)
    all_moves = np.array([-1, 0, 1])

    for t in range(sequence_length):
        if allow_all_moves_at_boundary:
            moves = random_state.choice(all_moves, size=num_sequences)
        else:
            at_zero = current_states == 0
            at_end = current_states == num_states - 1
            in_middle = ~(at_zero | at_end)
            moves = np.zeros(num_sequences, dtype=np.int32)
            moves[at_zero] = random_state.choice([0, 1], size=np.sum(at_zero))
            moves[at_end] = random_state.choice([-1, 0], size=np.sum(at_end))
            moves[in_middle] = random_state.choice(all_moves, size=np.sum(in_middle))

        next_states = current_states + moves
        next_states = np.clip(next_states, 0, num_states - 1)
        current_states = next_states
        string_sequences[:, t] = np.vectorize(MOVE_TO_TOKEN.get)(moves)
        state_sequences[:, t] = current_states

    return np.atleast_3d(string_sequences), np.atleast_3d(state_sequences)


def generate_lattice_data(
    num_states_list=DEFAULT_NUM_STATES,
    seed: int = 0,
    sequence_length: int = 100,
    num_train: int = 100_000,
    num_val: int = 1_000,
) -> dict[int, dict[str, np.ndarray]]:
    """Train/val walks for each lattice size, drawn from one RandomState as upstream does."""
    random_state = np.random.RandomState(seed)
    out = {}
    for num_states in num_states_list:
        num_total = num_train + num_val
        obs, states = generate_sequences(random_state, num_total, num_states, sequence_length)
        perm = random_state.permutation(num_total)
        out[num_states] = {
            "obs_train": obs[perm[:num_train]].astype(np.uint8),
            "obs_val": obs[perm[num_train:]].astype(np.uint8),
            "state_train": states[perm[:num_train]].astype(np.uint8),
            "state_val": states[perm[num_train:]].astype(np.uint8),
        }
    return out


def save_lattice_data(data: dict[int, dict[str, np.ndarray]], meta: dict) -> list[Path]:
    written = []
    for num_states, arrays in data.items():
        d = paths.lattice_dir(num_states)
        d.mkdir(parents=True, exist_ok=True)
        for name, arr in arrays.items():
            np.save(d / f"{name}.npy", arr)
        (d / "meta.json").write_text(json.dumps({**meta, "num_states": num_states}, indent=2))
        written.append(d)
    return written


def _state_dependent_noise(num_states, states_train, states_val, random_seed):
    """Labels that are a random function of the state (upstream logic, unchanged)."""
    random_state = np.random.RandomState(random_seed)
    train_dataset_size, seq_length, _ = states_train.shape
    val_dataset_size, _, _ = states_val.shape
    noise_lookup = {state: random_state.choice([0, 1]) for state in range(num_states)}
    noise_train = np.zeros((train_dataset_size, seq_length, 1))
    noise_val = np.zeros((val_dataset_size, seq_length, 1))
    for state, noise_value in noise_lookup.items():
        noise_train[states_train == state] = noise_value
        noise_val[states_val == state] = noise_value
    indices_train = random_state.randint(0, seq_length - 1, size=train_dataset_size)
    indices_val = random_state.randint(0, seq_length - 1, size=val_dataset_size)
    return noise_train, indices_train, noise_val, indices_val


def white_noise_path(num_states: int, num_datasets: int, dataset_size: int) -> Path:
    return paths.lattice_dir(num_states) / f"white_noise_K{num_datasets}_n{dataset_size}.npz"


def generate_white_noise(
    num_states_list=DEFAULT_NUM_STATES,
    seed: int = 0,
    num_datasets: int = 100,
    dataset_size: int = 100,
) -> list[Path]:
    """Probe datasets, one file per lattice size. Reads the saved lattice data."""
    random_state = np.random.RandomState(seed)
    written = []
    for num_states in num_states_list:
        lat = load_lattice(num_states)
        val_idx = random_state.choice(len(lat.state_val), size=dataset_size, replace=False)
        seq_len = lat.obs_train.shape[1]
        obs_train = np.zeros((num_datasets, dataset_size, seq_len, 1), dtype=np.uint8)
        states_train = np.zeros_like(obs_train)
        y_train = np.zeros_like(obs_train)
        y_val = np.zeros((num_datasets, dataset_size, seq_len, 1), dtype=np.uint8)
        pos_train = np.zeros((num_datasets, dataset_size), dtype=np.int64)
        train_idx = np.zeros((num_datasets, dataset_size), dtype=np.int64)
        for k in range(num_datasets):
            idx = random_state.choice(len(lat.state_train), size=dataset_size, replace=False)
            noise_tr, ind_tr, noise_val, _ = _state_dependent_noise(
                num_states, lat.state_train[idx], lat.state_val[val_idx], seed + k * 100
            )
            obs_train[k] = lat.obs_train[idx]
            states_train[k] = lat.state_train[idx]
            y_train[k] = noise_tr.astype(np.uint8)
            y_val[k] = noise_val.astype(np.uint8)
            pos_train[k] = ind_tr
            train_idx[k] = idx
        path = white_noise_path(num_states, num_datasets, dataset_size)
        np.savez(
            path,
            obs_train=obs_train,
            states_train=states_train,
            y_train=y_train,
            pos_train=pos_train,
            train_idx=train_idx,
            obs_val=lat.obs_val[val_idx],
            states_val=lat.state_val[val_idx],
            y_val=y_val,
            val_idx=val_idx,
        )
        written.append(path)
    return written


# --------------------------------------------------------------------------- loading


@dataclass
class LatticeData:
    num_states: int
    obs_train: np.ndarray  # (N, L, 1) uint8
    obs_val: np.ndarray
    state_train: np.ndarray
    state_val: np.ndarray

    @property
    def block_size(self) -> int:
        return self.obs_train.shape[1] - 1


def load_lattice(num_states: int) -> LatticeData:
    d = paths.lattice_dir(num_states)
    if not (d / "obs_train.npy").exists():
        raise FileNotFoundError(f"No lattice data in {d}; run `pruneib gen-data` first.")
    arrays = {n: np.load(d / f"{n}.npy") for n in ("obs_train", "obs_val", "state_train", "state_val")}
    return LatticeData(num_states=num_states, **arrays)


@dataclass
class WhiteNoise:
    """K probe datasets. Training inputs differ per dataset; the evaluation inputs are shared."""

    num_states: int
    obs_train: np.ndarray  # (K, n, L, 1) uint8
    y_train: np.ndarray  # (K, n, L, 1) uint8, label of the state after each move
    pos_train: np.ndarray  # (K, n) the single labelled position of each training sequence
    obs_val: np.ndarray  # (n_val, L, 1) uint8
    states_val: np.ndarray  # (n_val, L, 1) uint8

    @property
    def num_datasets(self) -> int:
        return self.obs_train.shape[0]


def load_white_noise(num_states: int, num_datasets: int = 100, dataset_size: int = 100) -> WhiteNoise:
    path = white_noise_path(num_states, num_datasets, dataset_size)
    if not path.exists():
        raise FileNotFoundError(f"No probe datasets at {path}; run `pruneib gen-data` first.")
    z = np.load(path)
    return WhiteNoise(
        num_states=num_states,
        obs_train=z["obs_train"],
        y_train=z["y_train"],
        pos_train=z["pos_train"],
        obs_val=z["obs_val"],
        states_val=z["states_val"],
    )


# --------------------------------------------------------------------------- legal moves


def legal_mask(num_states: int) -> np.ndarray:
    """(num_states, 3) bool: which next moves are legal from each position."""
    mask = np.ones((num_states, VOCAB_SIZE), dtype=bool)
    mask[0, LEFT] = False
    mask[num_states - 1, RIGHT] = False
    return mask


def pseudo_states(states: np.ndarray, num_states: int) -> np.ndarray:
    """Group positions by their set of legal next moves (the next-token partition).

    Upstream's compute_inductive_bias.py hard-codes the right end as state 4, which is only
    right for 5 states; this version works for any lattice size.
    """
    mask = legal_mask(num_states)
    keys = {}
    ids = np.empty(num_states, dtype=np.int64)
    for s in range(num_states):
        ids[s] = keys.setdefault(tuple(mask[s]), len(keys))
    return ids[np.asarray(states, dtype=np.int64)]
