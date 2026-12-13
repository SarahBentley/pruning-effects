"""Verbatim copies of upstream Othello code (inductive-bias-probes @ 75152cc), the reference the
tests compare pruneib.othello against. Only the imports are changed."""
import collections
import logging
import operator

import numpy as np

from pruneib.upstream.othello_reversible import ReversibleOthelloBoardState
from pruneib.upstream.othello_world import OthelloBoardState

logger = logging.getLogger(__name__)

# experiments/othello/generate_data.py
def get_word_to_id_mapping():
    """Create mapping from board positions to token IDs."""
    word_numbers = [str(i) for i in range(64) if i not in (27, 28, 35, 36)]
    word_to_id = {word: idx for idx, word in enumerate(word_numbers)}
    pad_id = max(word_to_id.values()) + 1
    word_to_id["<pad>"] = pad_id
    return word_to_id, pad_id


def game_to_states(game):
    """Convert game moves to board states."""
    board = OthelloBoardState()
    states = np.array(board.get_gt(game, "get_state")).astype(np.int8)
    max_moves = 60
    padded_moves = np.pad(
        states,
        ((0, max_moves - len(states)), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    return padded_moves


# experiments/othello/generate_white_noise.py
def generate_state_dependent_noise(
    states, random_seed, state_to_noise=None
):
    """Generate noise that is a deterministic function of the state.

    Args:
        states: Array of shape (batch_size, sequence_length, 64) containing state values
        random_seed: Base random seed for reproducibility
        state_to_noise: Dictionary mapping states to noise values

    Returns:
        noise: Array of shape (batch_size, sequence_length, 1) containing noise values
        indices: Array of shape (batch_size,) containing randomly sampled sequence indices
        state_to_noise: Updated dictionary mapping states to noise values
    """
    batch_size, seq_length, state_dim = states.shape
    random_state = np.random.RandomState(random_seed)

    # Dictionary to store state -> noise bit mapping
    if state_to_noise is None:
        state_to_noise = {}

    # Reshape states to 2D for easier processing
    states_2d = states.reshape(-1, state_dim)
    noise_flat = np.zeros((states_2d.shape[0], 1))

    # Assign/lookup noise bit for each unique state
    for i, state in enumerate(states_2d):
        state_tuple = tuple(state)
        if state_tuple not in state_to_noise:
            # New state: assign random bit (0/1)
            state_to_noise[state_tuple] = random_state.randint(0, 2)
        noise_flat[i] = state_to_noise[state_tuple]

    # Reshape to original dimensions
    noise = noise_flat.reshape(batch_size, seq_length, 1)

    # Sample random indices for each sequence in batch
    indices = random_state.randint(0, seq_length - 1, size=batch_size)

    return noise.astype(np.float32), indices, state_to_noise


def generate_validation_set(depth=10):
    """Generate validation set with sequences that share same tokens but lead to different boards.

    Args:
        depth: Length of sequences to generate

    Returns:
        val_obs: Array of shape (num_sequences, 60) containing observation sequences
        val_states: Array of shape (num_sequences, 60, 64) containing state sequences
    """

    # Get all length-8 sequences and boards
    def explore_moves(game, depth, max_depth, moves_so_far, all_sequences, all_boards):
        if depth == max_depth:
            all_sequences.append(list(moves_so_far))
            all_boards.append(game.get_state())
            return

        valid_moves = game.get_valid_moves()
        for move in valid_moves:
            try:
                flip_info = game.get_flips_info(move)
            except ValueError:
                # Illegal move
                continue

            # Apply current move
            game.apply_move(flip_info)
            moves_so_far.append(move)

            # Recurse
            explore_moves(
                game, depth + 1, max_depth, moves_so_far, all_sequences, all_boards
            )

            # Undo
            moves_so_far.pop()
            game.undo_move(flip_info)

    all_sequences = []
    all_boards = []
    initial_game = ReversibleOthelloBoardState()
    logger.info("Generating validation set...")
    import time

    time_start = time.time()
    explore_moves(initial_game, 0, depth, [], all_sequences, all_boards)
    time_end = time.time()
    logger.info(f"Time taken: {time_end - time_start} seconds")

    # Map each board to a unique ID
    all_boards = np.array(all_boards)
    unique_boards = {}
    board_ids = []
    for board in all_boards:
        board_tuple = tuple(board.flatten())
        if board_tuple not in unique_boards:
            unique_boards[board_tuple] = len(unique_boards)
        board_ids.append(unique_boards[board_tuple])

    board_ids = np.array(board_ids)

    # Get a common board with many permutations
    same_tokens_indices = []
    idx = 5
    most_common_board = np.argsort(np.bincount(board_ids))[-idx]
    most_common_board_indices = np.where(board_ids == most_common_board)[0]
    most_common_board_sequences = [all_sequences[i] for i in most_common_board_indices]
    board_set = set(most_common_board_sequences[0])
    same_tokens_indices.extend(
        [i for i, x in enumerate(all_sequences) if set(x) == board_set]
    )

    # Convert sequences to observations and states
    word_to_id, pad_id = get_word_to_id_mapping()
    valid_data = pad_id * np.ones((len(same_tokens_indices), 60), dtype=np.int8)
    valid_states = []
    for i, index in enumerate(same_tokens_indices):
        seq = all_sequences[index]
        for j, word in enumerate(seq):
            valid_data[i, j] = word_to_id.get(str(word), pad_id)
        valid_states.append(game_to_states(seq))
    valid_states = np.array(valid_states)

    # Get uniqueness stats
    states_2d = valid_states.reshape(-1, 64)
    states_tuple = tuple(map(tuple, states_2d))
    state_counts = collections.Counter(states_tuple)
    duplicate_states = {
        state: count for state, count in state_counts.items() if count > 1
    }
    sorted_duplicates = sorted(
        duplicate_states.items(), key=operator.itemgetter(1), reverse=True
    )
    logger.info(f"Total states: {states_2d.shape[0]}")
    logger.info(f"Unique states: {len(state_counts)}")
    logger.info("\nStates appearing multiple times (showing top 10):")
    for state, count in sorted_duplicates[:10]:
        logger.info(f"Count: {count}, State: {np.array(state)}")

    return np.atleast_3d(valid_data), np.atleast_3d(valid_states)


# experiments/othello/compute_inductive_bias.py
def compute_inductive_bias(ext_test, states, pseudo_states):
    """
    Compute inductive bias.

    Args:
        ext_test: Binary array of shape (n, k') where k' is the number of test seeds
        states: Array of shape (n,) containing the state labels
        pseudo_states: Array of shape (n,) containing the pseudo-state labels

    Returns:
        (same_state_value, diff_state_value)
    """
    n = len(states)

    # Create upper triangular mask to avoid duplicate pairs and self-pairs
    triu_mask = np.triu(np.ones((n, n)), k=1).astype(bool)

    # Create masks for same-state vs. different-state pairs
    state_matrix = states[:, np.newaxis] == states[np.newaxis, :]
    pseudo_state_matrix = pseudo_states[:, np.newaxis] == pseudo_states[np.newaxis, :]
    same_state_mask = state_matrix & triu_mask
    diff_state_mask = (~state_matrix) & triu_mask
    diff_state_same_pseudo_state_mask = diff_state_mask & pseudo_state_matrix
    diff_state_diff_pseudo_state_mask = diff_state_mask & (~pseudo_state_matrix)

    # Print number of same-state and different-state pairs
    logger.info(f"Number of same-state pairs: {np.sum(same_state_mask)}")
    logger.info(f"Number of different-state pairs: {np.sum(diff_state_mask)}")
    logger.info(
        f"Number of different-state pairs with same pseudo-state: "
        f"{np.sum(diff_state_same_pseudo_state_mask)}"
    )
    logger.info(
        f"Number of different-state pairs with different pseudo-state: "
        f"{np.sum(diff_state_diff_pseudo_state_mask)}"
    )

    # Predict exactly x1 for x2 (i.e., 0 -> 0 and 1 -> 1), and compute average accuracy.
    x1_test_expanded = ext_test[:, np.newaxis, :]  # (n, 1, k')
    x2_test_expanded = ext_test[np.newaxis, :, :]  # (1, n, k')

    # Predictions are exactly x1
    # shape: (n, n, k')
    pred_expanded = np.where(x1_test_expanded == 1, 1, 0)

    # Compare predictions to x2 for correctness (boolean)
    losses = (pred_expanded != x2_test_expanded).astype(np.float64)

    # Calculate IB metrics
    same_state_means_per_seed = 2 * (0.5 - losses[same_state_mask]).mean(axis=0)  # (k')
    same_state_value = same_state_means_per_seed.mean()
    same_state_std_dev = same_state_means_per_seed.std(ddof=1)
    same_state_stderr = same_state_std_dev / np.sqrt(same_state_means_per_seed.shape[0])

    diff_state_ib = 2 * losses[diff_state_mask]
    diff_state_means_per_seed = diff_state_ib.mean(axis=0)  # (k')
    diff_state_value = diff_state_means_per_seed.mean()
    diff_state_std_dev = diff_state_means_per_seed.std(ddof=1)
    diff_state_stderr = diff_state_std_dev / np.sqrt(diff_state_means_per_seed.shape[0])

    diff_state_same_pseudo_state_means_per_seed = (
        2 * losses[diff_state_same_pseudo_state_mask]
    ).mean(axis=0)  # (k',)
    diff_state_same_pseudo_state_value = (
        diff_state_same_pseudo_state_means_per_seed.mean()
    )
    diff_state_same_pseudo_state_std_dev = (
        diff_state_same_pseudo_state_means_per_seed.std(ddof=1)
    )
    diff_state_same_pseudo_state_stderr = (
        diff_state_same_pseudo_state_std_dev
        / np.sqrt(diff_state_same_pseudo_state_means_per_seed.shape[0])
    )

    diff_state_diff_pseudo_state_means_per_seed = (
        2 * losses[diff_state_diff_pseudo_state_mask]
    ).mean(axis=0)  # (k',)
    diff_state_diff_pseudo_state_value = (
        diff_state_diff_pseudo_state_means_per_seed.mean()
    )
    diff_state_diff_pseudo_state_std_dev = (
        diff_state_diff_pseudo_state_means_per_seed.std(ddof=1)
    )
    diff_state_diff_pseudo_state_stderr = (
        diff_state_diff_pseudo_state_std_dev
        / np.sqrt(diff_state_diff_pseudo_state_means_per_seed.shape[0])
    )

    return (
        same_state_value,
        same_state_stderr,
        diff_state_value,
        diff_state_stderr,
        diff_state_same_pseudo_state_value,
        diff_state_same_pseudo_state_stderr,
        diff_state_diff_pseudo_state_value,
        diff_state_diff_pseudo_state_stderr,
        diff_state_mask,
        diff_state_ib.mean(axis=1),
    )


def build_pseudo_states(state, state_to_id):
    """
    Construct "pseudo-states" from the given board state by
    looking up their next valid moves. Each pseudo-state is
    an equivalence class determined by the set of valid moves.

    Args:
        state: A single board state
        state_to_id: A dictionary mapping board states to integer IDs

    Returns:
        A single integer ID representing the pseudo-state equivalence class.
    """
    board = (state - 1).reshape(8, 8)
    game = OthelloBoardState()
    game.state = np.copy(board)
    valid_moves = frozenset(game.get_valid_moves())
    if valid_moves not in state_to_id:
        state_to_id[valid_moves] = len(state_to_id)
    return state_to_id[valid_moves]
