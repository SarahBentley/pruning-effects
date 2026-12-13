"""Command line: pruneib {gen-data, othello-games, othello-eval, othello-finish, lists, run, status, summarize}."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

from . import paths


def _log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def cmd_gen_data(args):
    from .lattice import generate_lattice_data, generate_white_noise, save_lattice_data

    meta = {"seed": 0, "sequence_length": 100, "num_train": 100_000, "num_val": 1_000}
    # Sizes 2-4 are generated too: they draw from the same random stream first, as upstream's do.
    for d in save_lattice_data(generate_lattice_data(), meta):
        print(f"wrote {d}")
    for p in generate_white_noise():
        print(f"wrote {p}")


def cmd_othello_games(args):
    from .othello import generate_game_part

    print(f"wrote {generate_game_part(args.part, args.parts, 20_200_000, 0, args.workers)}", flush=True)


def cmd_othello_eval(args):
    from .othello import save_eval_set

    print(json.dumps(save_eval_set(workers=args.workers), indent=2), flush=True)


def cmd_othello_finish(args):
    from .othello import finish_data

    finish_data(log=_log)


def _ids(path: str) -> list[str]:
    return [line.strip() for line in open(path) if line.strip()]


def cmd_lists(args):
    from .conditions import run_lists

    out = Path(args.output) if args.output else paths.root() / "lists"
    out.mkdir(parents=True, exist_ok=True)
    for name, conds in run_lists().items():
        if args.todo:
            conds = [c for c in conds if not (c.dir() / "ib.json").exists()]
        path = out / f"{name}{'_todo' if args.todo else ''}.txt"
        path.write_text("".join(c.id + "\n" for c in conds))
        print(f"{path}: {len(conds)}")


def _options(args, task: str):
    from .run import RunOptions

    opts = RunOptions.for_task(task, n_embd=args.n_embd, n_layer=args.n_layer)
    if args.pretrain_iters is not None:
        opts = dataclasses.replace(opts, pretrain=dataclasses.replace(opts.pretrain, iters=args.pretrain_iters))
    if args.recover_iters is not None:
        opts = dataclasses.replace(opts, recover=dataclasses.replace(opts.recover, iters=args.recover_iters))
    if args.probe_iters is not None:
        opts = dataclasses.replace(opts, probe=dataclasses.replace(opts.probe, iters=args.probe_iters))
    return opts


def cmd_run(args):
    import torch

    from .conditions import Condition
    from .run import run_condition

    if args.device and args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but CUDA is not available")
    ids = [i for spec in args.ids for i in (_ids(spec[1:]) if spec.startswith("@") else [spec])]
    failed = []
    for cid in ids:  # a failure is reported and the next condition runs; rerun to retry
        cond = Condition.parse(cid)
        try:
            run_condition(cond, _options(args, cond.task), device=args.device, log=_log)
        except Exception:
            traceback.print_exc()
            _log(f"FAILED {cid}")
            failed.append(cid)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(ids)} conditions failed: {' '.join(failed)}")


def cmd_status(args):
    from .conditions import Condition

    ids = _ids(args.list)
    done = [i for i in ids if (Condition.parse(i).dir() / "ib.json").exists()]
    print(f"{len(done)}/{len(ids)} conditions of {args.list} done")


def cmd_summarize(args):
    from .results import collect

    df = collect()
    out = Path(args.output) if args.output else paths.root() / "results.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} conditions -> {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pruneib", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("gen-data", help="lattice walks and probe datasets (seconds)")
    p.set_defaults(func=cmd_gen_data)

    p = sub.add_parser("othello-games", help="Othello: one part of the 20M synthetic training games")
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--parts", type=int, required=True)
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(func=cmd_othello_games)

    p = sub.add_parser("othello-eval", help="Othello: the probe's evaluation set (opening search)")
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(func=cmd_othello_eval)

    p = sub.add_parser("othello-finish", help="Othello: train/val split, legal-move masks, probe datasets")
    p.set_defaults(func=cmd_othello_finish)

    p = sub.add_parser("lists", help="write the study's lists of condition ids (pretrain.txt, prune.txt)")
    p.add_argument("-o", "--output", help="folder (default $PRUNEIB_ROOT/lists)")
    p.add_argument("--todo", action="store_true", help="only the conditions without ib.json, as <name>_todo.txt")
    p.set_defaults(func=cmd_lists)

    p = sub.add_parser("run", help="run conditions end to end (resumable)")
    p.add_argument("ids", nargs="+", help="condition ids, or @FILE for a list of them")
    p.add_argument("--device", default=None)
    # Smaller settings, for smoke tests only (recorded in settings.json; use a separate PRUNEIB_ROOT).
    for flag in ("--n-embd", "--n-layer", "--pretrain-iters", "--recover-iters", "--probe-iters"):
        p.add_argument(flag, type=int, default=None, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("status", help="how many conditions of a list are done")
    p.add_argument("list")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("summarize", help="results.csv: one row per condition and seed")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_summarize)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
