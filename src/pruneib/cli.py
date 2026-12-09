"""Command line: pruneib {gen-data, othello-*, grid, lists, run, finalize, status, summarize, figures}."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys

from . import paths


def _range(text: str | None) -> range | None:
    if not text:
        return None
    a, b = text.split(":")
    return range(int(a), int(b))


def cmd_gen_data(args):
    from .lattice import generate_lattice_data, generate_white_noise, save_lattice_data

    meta = {"seed": args.seed, "sequence_length": args.seq_len, "num_train": args.num_train, "num_val": args.num_val}
    data = generate_lattice_data(args.num_states, args.seed, args.seq_len, args.num_train, args.num_val)
    for d in save_lattice_data(data, meta):
        print(f"wrote {d}")
    for p in generate_white_noise(args.num_states, args.seed, args.num_datasets, args.dataset_size):
        print(f"wrote {p}")


def cmd_othello_games(args):
    from .othello import generate_game_part

    print(f"wrote {generate_game_part(args.part, args.parts, args.num_games, args.seed, args.workers)}", flush=True)


def cmd_othello_eval(args):
    from .othello import save_eval_set

    print(json.dumps(save_eval_set(args.depth, args.workers), indent=2), flush=True)


def cmd_othello_finish(args):
    from .othello import finish_data

    finish_data(args.seed, args.num_train, args.num_val, args.num_legal, args.num_datasets, args.dataset_size, log=_log)


def cmd_grid(args):
    from .conditions import grid

    conds = grid(args.num_states, args.arches, args.seeds, tuple(args.methods), tuple(args.sparsities), args.stage,
                 args.task)
    text = "\n".join(c.id for c in conds) + "\n"
    if args.output:
        with open(args.output, "w") as f:
            f.write(text)
        print(f"wrote {len(conds)} conditions to {args.output}")
    else:
        sys.stdout.write(text)


def cmd_lists(args):
    from pathlib import Path

    from .conditions import run_lists

    out = Path(args.output) if args.output else paths.root() / "lists"
    out.mkdir(parents=True, exist_ok=True)
    for rl in run_lists():
        path = out / f"{rl.name}.txt"
        path.write_text("".join(c.id + "\n" for c in rl.conditions))
        extra = f"  run with: {' '.join(rl.run_args)}" if rl.run_args else ""
        after = f"  after: {', '.join(rl.after)}" if rl.after else ""
        print(f"{path}: {len(rl.conditions)}{extra}{after}")


def _options(args, task: str = "lattice"):
    from .run import RunOptions

    opts = RunOptions.for_task(task, n_embd=args.n_embd, n_layer=args.n_layer)
    if args.pretrain_iters is not None:
        opts = dataclasses.replace(opts, pretrain=dataclasses.replace(opts.pretrain, iters=args.pretrain_iters))
    recover = opts.recover
    if args.recover_iters is not None:
        recover = dataclasses.replace(recover, iters=args.recover_iters)
    if args.recover_lr is not None:
        recover = dataclasses.replace(recover, lr=args.recover_lr)
    probe = opts.probe
    if args.probe_iters is not None:
        probe = dataclasses.replace(probe, iters=args.probe_iters)
    if args.num_datasets is not None:
        probe = dataclasses.replace(probe, num_datasets=args.num_datasets)
    if args.dataset_size is not None:
        probe = dataclasses.replace(probe, dataset_size=args.dataset_size)
    return dataclasses.replace(opts, recover=recover, probe=probe, deterministic=args.deterministic)


def _log(msg: str) -> None:
    from datetime import datetime

    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def _variant(args) -> str:
    if args.release_mask and args.dense_frozen:
        raise SystemExit("--release-mask and --dense-frozen are different probe variants; pick one")
    return "unmasked" if args.release_mask else "dense_frozen" if args.dense_frozen else "masked"


def cmd_run(args):
    import torch

    from .conditions import Condition
    from .run import run_condition

    if args.device and args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but CUDA is not available (driver too old?)")
    variant = _variant(args)
    for cid in args.ids:
        cond = Condition.parse(cid)
        run_condition(cond, _options(args, cond.task), probe_datasets=_range(args.probe_datasets),
                      do_probe=not args.no_probe, device=args.device, log=_log, probe_variant=variant)


def cmd_finalize(args):
    from .conditions import Condition
    from .run import finalize_probe

    for cid in args.ids:
        cond = Condition.parse(cid)
        finalize_probe(cond, _options(args, cond.task), variant=_variant(args))


def cmd_status(args):
    from .conditions import Condition

    ids = [line.strip() for line in open(args.list) if line.strip()]
    counts = {"model/masks": 0, "ntp.json": 0, "ib.json": 0}
    missing = []
    for cid in ids:
        d = Condition.parse(cid).dir()
        counts["model/masks"] += (d / "model.pt").exists() or (d / "masks.pt").exists()
        counts["ntp.json"] += (d / "ntp.json").exists()
        has_ib = (d / "ib.json").exists()
        counts["ib.json"] += has_ib
        if not has_ib:
            chunks = len(list((d / "probe").glob("chunk_*.npz"))) if (d / "probe").exists() else 0
            missing.append(f"{cid}  (probe chunks: {chunks})")
    print(f"{len(ids)} conditions in {args.list}")
    for k, v in counts.items():
        print(f"  {k:12s} {v}/{len(ids)}")
    if args.verbose and missing:
        print("without ib.json:")
        print("\n".join(f"  {m}" for m in missing))


def cmd_summarize(args):
    from .analysis import collect

    df = collect()
    out = args.output or (paths.root() / "results.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} conditions -> {out}")


def cmd_figures(args):
    from pathlib import Path

    from .analysis import make_figures

    for p in make_figures(Path(args.output) if args.output else None, Path(args.results) if args.results else None):
        print(f"wrote {p}")


def _add_run_options(p):
    p.add_argument("--n-embd", type=int, default=None, help="model width (default: upstream 768)")
    p.add_argument("--n-layer", type=int, default=None, help="layers (default: upstream GPT 12, LSTM 2)")
    p.add_argument("--pretrain-iters", type=int, default=None)
    p.add_argument("--recover-iters", type=int, default=None)
    p.add_argument("--recover-lr", type=float, default=None)
    p.add_argument("--probe-iters", type=int, default=None)
    p.add_argument("--num-datasets", type=int, default=None)
    p.add_argument("--dataset-size", type=int, default=None)
    p.add_argument("--release-mask", action="store_true",
                   help="probe variant that trains pruned weights too (probe_unmasked/, ib_unmasked.json)")
    p.add_argument("--deterministic", action="store_true",
                   help="bit-reproducible GPU kernels, ~20%% slower (the study's runs did not use it)")
    p.add_argument("--dense-frozen", action="store_true",
                   help="control: probe the unpruned counterpart, updating only the entries this condition keeps "
                        "(probe_dense_frozen/, ib_dense_frozen.json)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pruneib", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("gen-data", help="lattice walks and probe datasets")
    p.add_argument("--num-states", type=int, nargs="+", default=[2, 3, 4, 5],
                   help="keep 2 3 4 5 first so those match upstream; extra sizes go after")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=100)
    p.add_argument("--num-train", type=int, default=100_000)
    p.add_argument("--num-val", type=int, default=1_000)
    p.add_argument("--num-datasets", type=int, default=100)
    p.add_argument("--dataset-size", type=int, default=100)
    p.set_defaults(func=cmd_gen_data)

    p = sub.add_parser("othello-games", help="Othello: one part of the synthetic training games")
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--parts", type=int, required=True)
    p.add_argument("--num-games", type=int, default=20_200_000, help="before removing duplicates")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(func=cmd_othello_games)

    p = sub.add_parser("othello-eval", help="Othello: the probe's evaluation set (opening search)")
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(func=cmd_othello_eval)

    p = sub.add_parser("othello-finish", help="Othello: train/val split, legal-move masks, probe datasets")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-train", type=int, default=20_000_000)
    p.add_argument("--num-val", type=int, default=10_000)
    p.add_argument("--num-legal", type=int, default=2_000)
    p.add_argument("--num-datasets", type=int, default=100)
    p.add_argument("--dataset-size", type=int, default=100)
    p.set_defaults(func=cmd_othello_finish)

    p = sub.add_parser("grid", help="list condition ids")
    p.add_argument("--num-states", type=int, default=5)
    p.add_argument("--arches", nargs="+", default=["gpt", "lstm"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--methods", nargs="+", default=["random", "magnitude", "wanda", "structured"])
    p.add_argument("--sparsities", type=float, nargs="+", default=[0.25, 0.5, 0.75, 0.9])
    p.add_argument("--stage", choices=["pretrain", "prune", "all"], default="all")
    p.add_argument("--task", choices=["lattice", "othello"], default="lattice")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_grid)

    p = sub.add_parser("lists", help="write every list of condition ids the study ran")
    p.add_argument("-o", "--output", help="folder (default $PRUNEIB_ROOT/lists)")
    p.set_defaults(func=cmd_lists)

    p = sub.add_parser("run", help="run conditions end to end (resumable)")
    p.add_argument("ids", nargs="+")
    p.add_argument("--probe-datasets", help="A:B, run the probe chunks starting in [A, B)")
    p.add_argument("--no-probe", action="store_true")
    p.add_argument("--device", default=None)
    _add_run_options(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("finalize", help="compute ib.json from finished probe chunks")
    p.add_argument("ids", nargs="+")
    _add_run_options(p)
    p.set_defaults(func=cmd_finalize)

    p = sub.add_parser("status", help="progress of a list of conditions")
    p.add_argument("list")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("summarize", help="one CSV row per condition")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("figures", help="results.csv, summary.csv and the figures")
    p.add_argument("-o", "--output", help="folder (default $PRUNEIB_ROOT/figures)")
    p.add_argument("--results", help="draw from this results.csv instead of the run folders")
    p.set_defaults(func=cmd_figures)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
