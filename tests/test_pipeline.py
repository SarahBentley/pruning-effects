"""End-to-end on CPU with tiny models: data -> pretrain -> prune -> retrain -> probe -> ib.json."""

import dataclasses
import json

import numpy as np
import pytest

from pruneib.conditions import Condition, grid
from pruneib.lattice import generate_lattice_data, generate_white_noise, save_lattice_data
from pruneib.probe import ProbeCfg, collect_probe
from pruneib.run import RunOptions, run_condition
from pruneib.training import TrainCfg

OPTS = RunOptions(
    pretrain=TrainCfg(iters=20, batch_size=16, eval_every=10),
    recover=TrainCfg(iters=10, batch_size=16, eval_every=5),
    probe=ProbeCfg(num_datasets=4, dataset_size=8, iters=5, chunk=2),
    n_embd=24,
    n_layer=2,
    wanda_calib=16,
)


@pytest.fixture
def data():
    d = generate_lattice_data((2, 3, 4, 5), seed=0, sequence_length=20, num_train=200, num_val=40)
    save_lattice_data(d, {})
    generate_white_noise((2, 3, 4, 5), seed=0, num_datasets=4, dataset_size=8)


def test_condition_ids_round_trip():
    conds = grid(5, ["gpt", "lstm"], [0, 1, 2])
    assert len(conds) == 2 * 3 * (1 + 4 + 1 + 2 * 4 * 4)
    for c in conds:
        assert Condition.parse(c.id) == c
    with pytest.raises(ValueError):
        Condition(5, "gpt", 0, "oneshot", "none", 0.0)


@pytest.mark.parametrize("arch", ["gpt", "lstm"])
def test_pipeline(data, arch, tmp_root):
    log = lambda *_: None
    dense = Condition(5, arch, 0, "dense")
    run_condition(dense, OPTS, device="cpu", log=log)
    for cid in (f"lattice-S5/{arch}/seed0/oneshot/wanda/s75",
                f"lattice-S5/{arch}/seed0/retrained/wanda/s75",
                f"lattice-S5/{arch}/seed0/retrained/none/s00",
                f"lattice-S5/{arch}/seed0/small/s75"):
        run_condition(Condition.parse(cid), OPTS, device="cpu", log=log)
        d = Condition.parse(cid).dir()
        ntp = json.loads((d / "ntp.json").read_text())
        ib = json.loads((d / "ib.json").read_text())
        assert 0 <= ntp["ntp"]["legal_set_acc"] <= 1
        assert np.isfinite(ib["all_points"]["same_state_ib"])
        assert ib["all_points"]["num_points"] == 8 * 19

    one = json.loads((Condition.parse(f"lattice-S5/{arch}/seed0/oneshot/wanda/s75").dir() / "ntp.json").read_text())
    assert one["sparsity"]["prunable_sparsity"] == pytest.approx(0.75, abs=0.02)
    small = json.loads((Condition.parse(f"lattice-S5/{arch}/seed0/small/s75").dir() / "ntp.json").read_text())
    assert small["n_embd"] == 12


def test_resume_and_settings_guard(data):
    log = lambda *_: None
    dense = Condition(5, "gpt", 0, "dense")
    run_condition(dense, OPTS, device="cpu", probe_datasets=range(0, 2), log=log)
    assert collect_probe(dense.dir() / "probe", 4) is None and not (dense.dir() / "ib.json").exists()
    run_condition(dense, OPTS, device="cpu", probe_datasets=range(2, 4), log=log)
    assert (dense.dir() / "ib.json").exists()
    other = dataclasses.replace(OPTS, probe=dataclasses.replace(OPTS.probe, iters=6))
    with pytest.raises(RuntimeError):
        run_condition(dense, other, device="cpu", log=log)


def test_oneshot_and_retrained_share_masks(data):
    import torch

    log = lambda *_: None
    run_condition(Condition(5, "gpt", 0, "dense"), OPTS, device="cpu", do_probe=False, log=log)
    a = Condition.parse("lattice-S5/gpt/seed0/oneshot/random/s50")
    b = Condition.parse("lattice-S5/gpt/seed0/retrained/random/s50")
    run_condition(a, OPTS, device="cpu", do_probe=False, log=log)
    run_condition(b, OPTS, device="cpu", do_probe=False, log=log)
    ma, mb = torch.load(a.dir() / "masks.pt"), torch.load(b.dir() / "masks.pt")
    assert all(torch.equal(ma[k], mb[k]) for k in ma)


def test_released_mask_probe(data):
    log = lambda *_: None
    dense = Condition(5, "gpt", 0, "dense")
    pruned = Condition.parse("lattice-S5/gpt/seed0/retrained/magnitude/s75")
    for c in (dense, pruned):
        run_condition(c, OPTS, device="cpu", log=log)
        before = (c.dir() / "ib.json").read_text()
        run_condition(c, OPTS, device="cpu", log=log, probe_variant="unmasked")
        assert (c.dir() / "ib.json").read_text() == before  # the main result is untouched
        assert json.loads((c.dir() / "ib_unmasked.json").read_text())["probe_mask"] == "released"
    # Releasing a mask that keeps every weight changes nothing.
    a, b = collect_probe(dense.dir() / "probe", 4), collect_probe(dense.dir() / "probe_unmasked", 4)
    assert np.array_equal(a["pred"], b["pred"]) and b["regrown"].sum() == 0
    # On a pruned model the probe now trains the pruned weights as well.
    assert collect_probe(pruned.dir() / "probe_unmasked", 4)["regrown"].min() > 0
    assert collect_probe(pruned.dir() / "probe", 4)["regrown"].sum() == 0


def test_dense_frozen_probe(data):
    """Control: the dense-retrained model probed through a pruned condition's mask."""
    import torch

    from pruneib.lattice import load_white_noise
    from pruneib.models import load_checkpoint
    from pruneib.probe import fit_one
    from pruneib.pruning import full_masks

    log = lambda *_: None
    run_condition(Condition(5, "gpt", 0, "dense"), OPTS, device="cpu", do_probe=False, log=log)
    ctrl = Condition.parse("lattice-S5/gpt/seed0/retrained/none/s00")
    pruned = Condition.parse("lattice-S5/gpt/seed0/retrained/random/s75")
    for c in (ctrl, pruned):
        run_condition(c, OPTS, device="cpu", log=log)
    before = (pruned.dir() / "ib.json").read_text()
    run_condition(pruned, OPTS, device="cpu", log=log, probe_variant="dense_frozen")
    assert (pruned.dir() / "ib.json").read_text() == before
    ib = json.loads((pruned.dir() / "ib_dense_frozen.json").read_text())
    assert ib["probed_model"] == ctrl.id and ib["probe_mask"].startswith("dense model")
    assert collect_probe(pruned.dir() / "probe_dense_frozen", 4)["regrown"].sum() == 0  # nothing frozen moved
    with pytest.raises(ValueError):
        run_condition(ctrl, OPTS, device="cpu", log=log, probe_variant="dense_frozen")

    wn = load_white_noise(5, 4, 8)
    masks = torch.load(pruned.dir() / "masks.pt")
    dense_model, _ = load_checkpoint(ctrl.dir() / "model.pt", "cpu")
    pruned_model, _ = load_checkpoint(pruned.dir() / "model.pt", "cpu")
    # 1. On the pruned model (frozen entries are 0), freezing is exactly the masked probe.
    a = fit_one(pruned_model, masks, wn, 1, OPTS.probe, "cpu", keep_mask=True)
    b = fit_one(pruned_model, masks, wn, 1, OPTS.probe, "cpu", keep_mask=False, freeze=True)
    assert np.array_equal(a["p1"], b["p1"]) and b["regrown"] == 0
    # 2. With a mask that keeps everything, it is exactly the ordinary probe of the dense model.
    full = full_masks(dense_model)
    a = fit_one(dense_model, full, wn, 1, OPTS.probe, "cpu", keep_mask=True)
    b = fit_one(dense_model, full, wn, 1, OPTS.probe, "cpu", keep_mask=False, freeze=True)
    assert np.array_equal(a["p1"], b["p1"])
    # 3. With the real mask, the frozen entries keep their nonzero dense values and the others train.
    c = fit_one(dense_model, masks, wn, 1, OPTS.probe, "cpu", keep_mask=False, freeze=True)
    assert c["regrown"] == 0 and not np.array_equal(a["p1"], c["p1"])


def test_figures_from_tiny_run(data, tmp_root):
    from pruneib.analysis import make_figures

    log = lambda *_: None
    for cid in ("lattice-S5/gpt/seed0/dense", "lattice-S5/gpt/seed0/oneshot/magnitude/s50",
                "lattice-S5/gpt/seed0/retrained/magnitude/s50", "lattice-S5/gpt/seed0/retrained/none/s00",
                "lattice-S5/gpt/seed0/small/s50"):
        run_condition(Condition.parse(cid), OPTS, device="cpu", log=log)
    written = make_figures(tmp_root / "figs")
    assert {p.name for p in written} >= {"summary.csv", "fig1_vs_sparsity.png", "fig3_dib_split.png",
                                         "fig2_ib_vs_kl_gpt.png"}
    assert all(p.stat().st_size > 0 for p in written)
    # The same figures and tables from the saved results.csv, without the run folders.
    again = make_figures(tmp_root / "figs_from_csv", tmp_root / "figs" / "results.csv")
    assert [p.name for p in again] == [p.name for p in written]
    for name in ("results.csv", "summary.csv"):
        assert (tmp_root / "figs" / name).read_text() == (tmp_root / "figs_from_csv" / name).read_text()


def test_run_lists():
    """The lists the study ran (pruneib lists): sizes, no duplicates, and every id parses."""
    from pruneib.conditions import run_lists

    lists = {rl.name: rl for rl in run_lists()}
    sizes = {name: len(rl.conditions) for name, rl in lists.items()}
    assert sizes == {"dense": 6, "small": 24, "oneshot": 96, "retrained": 102, "unmasked": 27, "dense_frozen": 27,
                     "channel_lattice": 48, "othello_pretrain": 12, "othello_prune": 57, "othello_unmasked": 27,
                     "channel_othello": 36}
    for rl in lists.values():
        ids = [c.id for c in rl.conditions]
        assert len(set(ids)) == len(ids)
        assert all(Condition.parse(i).id == i for i in ids)
        assert set(rl.after) <= set(lists)
    # The main lattice grid is the 228 conditions of `pruneib grid`.
    main = [c for n in ("dense", "small", "oneshot", "retrained") for c in lists[n].conditions]
    assert sorted(c.id for c in main) == sorted(c.id for c in grid(5, ["gpt", "lstm"], [0, 1, 2]))
    assert lists["dense_frozen"].run_args == ("--dense-frozen",)


@pytest.fixture
def restore_torch_flags():
    import torch

    yield
    torch.use_deterministic_algorithms(False)
    for enable in (torch.backends.cuda.enable_flash_sdp, torch.backends.cuda.enable_mem_efficient_sdp,
                   torch.backends.cuda.enable_cudnn_sdp):
        enable(True)


def test_deterministic_flag(data, tmp_root, restore_torch_flags):
    """--deterministic runs end to end, is recorded in settings.json only when on, and a run
    started without it is not continued with it."""
    log = lambda *_: None
    opts = dataclasses.replace(OPTS, deterministic=True)
    dense = Condition(5, "gpt", 0, "dense")
    run_condition(dense, opts, device="cpu", log=log)
    assert json.loads((dense.dir() / "settings.json").read_text())["deterministic"] is True
    pruned = Condition(5, "gpt", 0, "retrained", "wanda", 0.5)
    run_condition(pruned, OPTS, device="cpu", log=log)
    assert "deterministic" not in json.loads((pruned.dir() / "settings.json").read_text())
    with pytest.raises(RuntimeError, match="other settings"):
        run_condition(pruned, opts, device="cpu", log=log)
