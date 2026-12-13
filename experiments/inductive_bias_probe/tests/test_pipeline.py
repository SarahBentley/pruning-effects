"""End to end on CPU with tiny models: data -> pretrain -> prune -> retrain -> probe -> ib.json -> results.csv."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from pruneib.conditions import Condition, all_conditions, run_lists
from pruneib.lattice import generate_lattice_data, generate_white_noise, save_lattice_data
from pruneib.probe import ProbeCfg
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
LOG = lambda *_: None  # noqa: E731


@pytest.fixture
def data():
    d = generate_lattice_data((2, 3, 4, 5), seed=0, sequence_length=20, num_train=200, num_val=40)
    save_lattice_data(d, {})
    generate_white_noise((2, 3, 4, 5), seed=0, num_datasets=4, dataset_size=8)


def test_conditions():
    """The paper's 447 conditions: ids round-trip, two lists that cover them once each."""
    conds = all_conditions()
    assert len(conds) == 447 and len({c.id for c in conds}) == 447
    assert all(Condition.parse(c.id) == c for c in conds)
    lists = run_lists()
    assert {k: len(v) for k, v in lists.items()} == {"pretrain": 27, "prune": 420}
    assert sorted(c.id for v in lists.values() for c in v) == sorted(c.id for c in conds)
    with pytest.raises(ValueError):
        Condition(5, "gpt", 0, "oneshot", "none", 0.0)


def test_pipeline(data):
    run_condition(Condition(5, "gpt", 0, "dense"), OPTS, device="cpu", log=LOG)
    for cid in ("lattice-S5/gpt/seed0/oneshot/wanda/s75", "lattice-S5/gpt/seed0/retrained/wanda/s75",
                "lattice-S5/gpt/seed0/retrained/none/s00", "lattice-S5/gpt/seed0/small/s75",
                "lattice-S5/gpt/seed0/oneshot/ch-magnitude/s75"):
        run_condition(Condition.parse(cid), OPTS, device="cpu", log=LOG)
        d = Condition.parse(cid).dir()
        ntp = json.loads((d / "ntp.json").read_text())
        ib = json.loads((d / "ib.json").read_text())
        assert 0 <= ntp["ntp"]["legal_set_acc"] <= 1
        assert np.isfinite(ib["all_points"]["same_state_ib"])
        assert ib["all_points"]["num_points"] == 8 * 19

    def ntp(cid):
        return json.loads((Condition.parse(cid).dir() / "ntp.json").read_text())

    assert ntp("lattice-S5/gpt/seed0/oneshot/wanda/s75")["sparsity"]["prunable_sparsity"] == pytest.approx(0.75, abs=0.02)
    assert ntp("lattice-S5/gpt/seed0/oneshot/ch-magnitude/s75")["sparsity"]["prunable_sparsity"] == pytest.approx(0.5)
    assert ntp("lattice-S5/gpt/seed0/small/s75")["n_embd"] == 12


def test_resume_and_settings_guard(data):
    dense = Condition(5, "gpt", 0, "dense")
    run_condition(dense, OPTS, device="cpu", log=LOG)
    first = (dense.dir() / "ib.json").read_text()
    (dense.dir() / "ib.json").unlink()
    (dense.dir() / "probe" / "chunk_002_004.npz").unlink()  # a job stopped half way through the probe
    run_condition(dense, OPTS, device="cpu", log=LOG)
    assert json.loads((dense.dir() / "ib.json").read_text())["all_points"]["num_datasets"] == 4
    assert json.loads(first)["fit"]["acc_mean"] >= 0
    other = dataclasses.replace(OPTS, probe=dataclasses.replace(OPTS.probe, iters=6))
    with pytest.raises(RuntimeError):
        run_condition(dense, other, device="cpu", log=LOG)


def test_oneshot_and_retrained_share_masks(data):
    run_condition(Condition(5, "gpt", 0, "dense"), OPTS, device="cpu", log=LOG)
    a = Condition.parse("lattice-S5/gpt/seed0/oneshot/random/s50")
    b = Condition.parse("lattice-S5/gpt/seed0/retrained/random/s50")
    run_condition(a, OPTS, device="cpu", log=LOG)
    run_condition(b, OPTS, device="cpu", log=LOG)
    ma, mb = torch.load(a.dir() / "masks.pt"), torch.load(b.dir() / "masks.pt")
    assert all(torch.equal(ma[k], mb[k]) for k in ma)
    assert json.loads((a.dir() / "masks.json").read_text())["implementation"].startswith("standardized_pruning")


def test_results_csv(data, tmp_root):
    from pruneib.results import collect

    for cid in ("lattice-S5/gpt/seed0/dense", "lattice-S5/gpt/seed0/oneshot/magnitude/s50",
                "lattice-S5/gpt/seed0/retrained/none/s00", "lattice-S5/gpt/seed0/small/s50"):
        run_condition(Condition.parse(cid), OPTS, device="cpu", log=LOG)
    df = collect()
    assert len(df) == 4
    assert {"ib_same_state_ib", "ib_diff_state_loss", "ntp_legal_set_acc", "prunable_sparsity"} <= set(df.columns)
