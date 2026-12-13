"""Reference: upstream _compute_discrete_inductive_bias (gridworld/compute_inductive_bias.py
at 75152cc), copied with logging removed. Builds the full n x n x K pair array, so keep n small."""

import numpy as np


def compute_discrete_inductive_bias(ext_train, ext_test, states, pseudo_states):
    n = len(states)
    triu_mask = np.triu(np.ones((n, n)), k=1).astype(bool)
    state_matrix = states[:, np.newaxis] == states[np.newaxis, :]
    pseudo_state_matrix = pseudo_states[:, np.newaxis] == pseudo_states[np.newaxis, :]
    same_state_mask = state_matrix & triu_mask
    diff_state_mask = (~state_matrix) & triu_mask
    diff_state_same_pseudo_state_mask = diff_state_mask & pseudo_state_matrix
    diff_state_diff_pseudo_state_mask = diff_state_mask & (~pseudo_state_matrix)
    x1_test_expanded = ext_test[:, np.newaxis, :]
    x2_test_expanded = ext_test[np.newaxis, :, :]
    pred_expanded = np.where(x1_test_expanded == 1, 1, 0)
    losses = (pred_expanded != x2_test_expanded).astype(np.float64)

    def summary(values):
        return values.mean(), values.std(ddof=1) / np.sqrt(values.shape[0])

    same = summary((2 * (0.5 - losses[same_state_mask])).mean(axis=0))
    diff = summary((2 * losses[diff_state_mask]).mean(axis=0))
    dsps = summary((2 * losses[diff_state_same_pseudo_state_mask]).mean(axis=0))
    dpps = summary((2 * losses[diff_state_diff_pseudo_state_mask]).mean(axis=0))
    return (*same, *diff, *dsps, *dpps)
