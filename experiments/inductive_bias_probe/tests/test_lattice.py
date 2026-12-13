import numpy as np

from pruneib.lattice import (
    LEFT,
    RIGHT,
    generate_lattice_data,
    generate_white_noise,
    legal_mask,
    load_white_noise,
    pseudo_states,
    save_lattice_data,
)

TOKEN_TO_MOVE = np.array([-1, 0, 1])


def test_walks_are_legal_and_consistent():
    data = generate_lattice_data((2, 3, 5), seed=0, sequence_length=30, num_train=200, num_val=50)
    for S, d in data.items():
        obs, st = d["obs_train"][..., 0].astype(int), d["state_train"][..., 0].astype(int)
        prev = np.concatenate([np.zeros((len(st), 1), int), st[:, :-1]], axis=1)
        assert st.min() >= 0 and st.max() <= S - 1
        assert np.array_equal(st, prev + TOKEN_TO_MOVE[obs])  # no clipping ever needed
        assert not np.any((prev == 0) & (obs == LEFT))
        assert not np.any((prev == S - 1) & (obs == RIGHT))


def test_generation_is_deterministic():
    a = generate_lattice_data((2, 5), seed=3, sequence_length=10, num_train=20, num_val=5)
    b = generate_lattice_data((2, 5), seed=3, sequence_length=10, num_train=20, num_val=5)
    for S in a:
        for k in a[S]:
            assert np.array_equal(a[S][k], b[S][k])


def test_legal_sets_and_pseudo_states():
    m5 = legal_mask(5)
    assert m5.tolist()[0] == [False, True, True] and m5.tolist()[4] == [True, True, False]
    assert all(m5[s].all() for s in (1, 2, 3))
    ps = pseudo_states(np.arange(5), 5)
    assert ps[1] == ps[2] == ps[3] and len({ps[0], ps[1], ps[4]}) == 3
    ps2 = pseudo_states(np.arange(2), 2)
    assert ps2[0] != ps2[1]
    ps3 = pseudo_states(np.arange(3), 3)  # upstream's hard-coded "state == 4" would merge 1 and 2
    assert len(set(ps3.tolist())) == 3


def test_white_noise_labels_are_functions_of_state():
    data = generate_lattice_data((2, 3, 4, 5), seed=0, sequence_length=20, num_train=300, num_val=40)
    save_lattice_data(data, {})
    generate_white_noise((2, 3, 4, 5), seed=0, num_datasets=6, dataset_size=10)
    wn = load_white_noise(5, 6, 10)
    assert wn.obs_train.shape == (6, 10, 20, 1) and wn.obs_val.shape == (10, 20, 1)
    from pruneib.lattice import white_noise_path

    z = np.load(white_noise_path(5, 6, 10))
    for k in range(6):
        st, y = z["states_train"][k].ravel(), z["y_train"][k].ravel()
        for s in np.unique(st):
            assert len(np.unique(y[st == s])) == 1
        assert np.all((wn.pos_train[k] >= 0) & (wn.pos_train[k] < 19))
