import numpy as np
import pytest

from pruneib.lattice import pseudo_states
from pruneib.metrics import ib_from_predictions

from _upstream_ib import compute_discrete_inductive_bias

KEYS = [
    "same_state_ib", "same_state_stderr",
    "diff_state_loss", "diff_state_stderr",
    "diff_state_same_pseudo_state_loss", "diff_state_same_pseudo_state_stderr",
    "diff_state_diff_pseudo_state_loss", "diff_state_diff_pseudo_state_stderr",
]


@pytest.mark.parametrize("seed", [0, 1])
def test_matches_upstream_pairwise(seed):
    rng = np.random.default_rng(seed)
    n, K = 300, 15
    states = rng.integers(0, 5, n)
    pseudo = pseudo_states(states, 5)
    # Predictions correlated with state, so all four quantities are away from trivial values.
    preds = ((states[:, None] + rng.integers(0, 3, (n, K))) % 2).astype(int)
    ref = compute_discrete_inductive_bias(preds, preds, states, pseudo)
    ours = ib_from_predictions(preds, states, pseudo)
    assert np.allclose([ours[k] for k in KEYS], ref, rtol=1e-10, atol=1e-12)


def test_oracle_and_constant_predictors():
    rng = np.random.default_rng(0)
    states = rng.integers(0, 5, 500)
    pseudo = pseudo_states(states, 5)
    labels = rng.integers(0, 2, (5, 40))  # a random function of the state per dataset
    oracle = ib_from_predictions(labels[states], states, pseudo)
    assert oracle["same_state_ib"] == pytest.approx(1.0)
    const = ib_from_predictions(np.zeros((500, 40), int), states, pseudo)
    assert const["same_state_ib"] == pytest.approx(1.0) and const["diff_state_loss"] == pytest.approx(0.0)


def test_pseudo_must_be_function_of_state():
    with pytest.raises(ValueError):
        ib_from_predictions(np.zeros((4, 2), int), np.array([0, 0, 1, 1]), np.array([0, 1, 2, 2]))
