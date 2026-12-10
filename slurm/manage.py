"""Job manager for the standardized-pruning rerun. Idempotent: run it as often as you like.

    python slurm/manage.py            # report status and fill free slots
    python slurm/manage.py --dry      # report only, submit nothing

Each run: works out which configs are still missing (feature files / ImageNet CSV rows), what is
queued, and submits missing work in priority order, ou_sloan_gpu first, then mit_normal_gpu
(which caps a user at 2 running GPUs). A unit whose jobs ended without finishing it is resubmitted,
at most MAX_TRIES times, then reported as STUCK. Alignment for an eval set is submitted once all of
that set's extraction is done.

Tiers (a tier starts only when the one before it is complete):
  1  main results: eval set 0 extraction (+ WikiText-2 ppl) for all 11 models, ImageNet k-NN for
     the 6 DINOv3 models, then set-0 alignment
  2  error bars: eval sets 1, 2 for the headline models (+ alignment per set)
  3  robustness: coco5k for the headline models (+ alignment)
  4  downstream task (eval_lm.py): HellaSwag (zero-shot, full validation set) for every Qwen3 config, dense included
     (no published Qwen3-Base numbers exist)
Dense (method none) features / ImageNet results are reused, never rerun.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
STATE = "logs/manager_state.json"
SP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 0.90]
LLMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b"]
VITS = ["dinov3-vits16", "dinov3-vits16plus", "dinov3-vitb16", "dinov3-vitl16", "dinov3-vith16plus", "dinov3-vit7b16"]
HEADLINE = ["qwen3-14b", "dinov3-vit7b16"]
# Full-mask memory (main's standardized_pruning keeps one bool per weight on the GPU) + 24 h jobs.
BIG = {"qwen3-14b", "dinov3-vit7b16"}
SLOAN_CAP = 16   # QOS allows 24 submitted; leave headroom for hand-submitted jobs  (4 slots kept free for recover.py training)
NORMAL_CAP = 20  # QOS allows 64 submitted but only 2 GPUs running per user
MAX_TRIES = 3


def groups(model):
    x = "c4" if model.startswith("qwen3") else "in"
    return {  # group -> (methods passed to the sbatch script, configs it produces)
        "unst": (f"magnitude wanda-{x}", [(m, s, 0) for m in ("magnitude", f"wanda-{x}") for s in SP]),
        "chan": (f"ch-magnitude ch-wanda-{x}",
                 [(m, s, 0) for m in ("ch-magnitude", f"ch-wanda-{x}") for s in SP]),
        "rand": ("random", [("random", s, k) for k in (0, 1, 2) for s in SP]),
        "chrand": ("ch-random zero ch-zero",
                   [("ch-random", s, k) for k in (0, 1, 2) for s in SP] + [("zero", 1.0, 0), ("ch-zero", 1.0, 0)]),
    }


QUOTA_MAX_PCT = 92  # stop writing features to a space above this (features* -> scratch; features_coco5k -> pool)


def quota_pct(space):
    """`space` (SCRATCH / POOL / HOME) % used from the cached quota report (refreshes ~every 30 min), or None."""
    try:
        for line in open(os.path.expanduser("~/orcd/.quota")):
            if line.strip().startswith(space):
                return float(line.split("|")[3])
    except (OSError, ValueError, IndexError):
        return None


def space_of(path):
    real = os.path.realpath(path)
    return "POOL" if "/orcd/pool/" in real else "SCRATCH" if "/orcd/scratch/" in real else "HOME"


def feature_ok(path):
    """Exists and isn't an empty/truncated write (e.g. from a full disk)."""
    return os.path.exists(path) and os.path.getsize(path) > 1_000_000


def featdir(es):
    return {"0": "features", "coco5k": "features_coco5k"}.get(es, f"features_set{es}")


def imagenet_done(model):
    have = set()
    for f in os.listdir(f"results/imagenet/{model}") if os.path.isdir(f"results/imagenet/{model}") else []:
        with open(f"results/imagenet/{model}/{f}") as fh:
            for r in csv.DictReader(fh):
                have.add((r["method"], round(float(r["sparsity"]), 2), int(r["seed"])))
    return have


def lm_done(model, task, subset):
    have = set()
    d = f"results/{task}/{model}"
    for f in os.listdir(d) if os.path.isdir(d) else []:
        with open(f"{d}/{f}") as fh:
            for r in csv.DictReader(fh):
                if r["subset"] == subset:
                    have.add((r["method"], round(float(r["sparsity"]), 2), int(r["seed"])))
    return have


LM_TASKS = {m: "hellaswag" for m in LLMS}  # GSM8K (eval_lm.py --tasks gsm8k) is not part of the sweep


def units():
    """All work, in priority order: dicts with name, tier, kind, model, eval set, methods, missing configs."""
    out = []
    for tier, sets, models in ((1, ["0"], LLMS + VITS), (2, ["1", "2"], HEADLINE), (3, ["coco5k"], HEADLINE)):
        for es in sets:
            for m in models:
                for g, (methods, cfgs) in groups(m).items():
                    miss = [c for c in cfgs if not feature_ok(
                        f"{featdir(es)}/{m}/{c[0]}_s{c[1]:.2f}_seed{c[2]}.pt")]
                    out.append(dict(name=f"rr-s{es}-ext-{m}-{g}", tier=tier, kind="ext", model=m, es=es,
                                    methods=methods, group=g, missing=miss))
            if tier == 1:
                for m in VITS:
                    have = imagenet_done(m)
                    for g, (methods, cfgs) in groups(m).items():
                        miss = [c for c in cfgs if (c[0], round(c[1], 2), c[2]) not in have]
                        out.append(dict(name=f"rr-s0-imnet-{m}-{g}", tier=1, kind="imnet", model=m, es=es,
                                        methods=methods, group=g, missing=miss))
            out.append(dict(name=f"rr-s{es}-align", tier=tier, kind="align", model=None, es=es, missing=None))
    for m in LLMS:  # tier 4
        hs, gs = lm_done(m, "hellaswag", "full"), lm_done(m, "gsm8k", "full")
        need = lambda c, gsm: c not in hs or (gsm and c not in gs)  # noqa: E731
        gsm = "gsm8k" in LM_TASKS[m]
        miss = [c for c in [("none", 0.0, 0)] if need(c, gsm)]
        out.append(dict(name=f"rr-lm-{m}-dense", tier=4, kind="lm", model=m, es="0", methods="none",
                        tasks=LM_TASKS[m], group="dense", missing=miss))
        for g, (methods, cfgs) in groups(m).items():
            miss = [c for c in cfgs if need((c[0], round(c[1], 2), c[2]), gsm)]
            out.append(dict(name=f"rr-lm-{m}-{g}", tier=4, kind="lm", model=m, es="0", methods=methods,
                            tasks=LM_TASKS[m], group=g, missing=miss))
    return out


def squeue():
    r = subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%j|%P|%T"],
                       capture_output=True, text=True, check=True)
    return [dict(zip(("id", "name", "part", "state"), l.split("|"))) for l in r.stdout.split("\n") if l]


def sacct_state(jid):
    r = subprocess.run(["sacct", "-j", str(jid), "-X", "-n", "-P", "-o", "State"], capture_output=True, text=True)
    return (r.stdout.split() or ["UNKNOWN"])[0]


def sbatch(args, dry):
    if dry:
        return "DRY"
    r = subprocess.run(["sbatch", "--parsable"] + args, capture_output=True, text=True)
    if r.returncode:
        print("  sbatch failed:", r.stderr.strip())
        return None
    return r.stdout.strip().split(";")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if os.path.exists("logs/PAUSE"):
        print("PAUSED (logs/PAUSE exists): reporting only, submitting nothing")
        a.dry = True
    full = set()  # spaces too full to write features to
    for sp in ("SCRATCH", "POOL", "HOME"):
        used = quota_pct(sp)
        if used is not None and used > QUOTA_MAX_PCT:
            full.add(sp)
            print(f"WARNING: {sp} {used:.1f}% used (> {QUOTA_MAX_PCT}%, per ~/orcd/.quota): "
                  f"no extraction into it is submitted")
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    q = squeue()
    inq = {j["name"] for j in q}
    # a pending job submitted to several partitions ("ou_sloan_gpu,mit_normal_gpu") counts against each one's QOS
    n_sloan = sum("ou_sloan_gpu" in j["part"].split(",") for j in q)
    n_normal = sum("mit_normal_gpu" in j["part"].split(",") for j in q)
    all_units = units()

    def done(u):
        if u["kind"] != "align":
            return not u["missing"]
        s = state.get(u["name"], {})
        return bool(s.get("jobs")) and sacct_state(s["jobs"][-1]) == "COMPLETED"

    def legacy_busy(u):  # jobs from the first rerun submission (std-<model>-<method>...) still cover these configs
        if u["kind"] != "ext" or u["es"] != "0":
            return False
        return any(n.startswith(f"std-{u['model']}-{meth}") for n in inq for meth in u["methods"].split())

    report, stuck, submitted = {}, [], []
    active_tier = None
    for t in (1, 2, 3, 4):
        tu = [u for u in all_units if u["tier"] == t]
        report[t] = (sum(done(u) for u in tu), len(tu))
        if active_tier is None and report[t][0] < report[t][1]:
            active_tier = t

    for u in all_units:
        if u["tier"] != active_tier or done(u) or u["name"] in inq or legacy_busy(u):
            continue
        s = state.setdefault(u["name"], {"jobs": []})
        if u["kind"] == "align":  # only once every extraction unit of this eval set is finished
            if any(not done(v) for v in all_units if v["kind"] == "ext" and v["es"] == u["es"]):
                continue
        if len(s["jobs"]) >= MAX_TRIES:
            stuck.append(u["name"])
            continue
        if u["kind"] == "ext" and space_of(featdir(u["es"])) in full:
            continue
        # route
        if u["model"] in BIG:
            if n_sloan >= SLOAN_CAP:
                continue
            part, extra = "ou_sloan_gpu", ["--gres=gpu:h100:1", "-t", "24:00:00"]
        elif n_sloan < SLOAN_CAP:
            part, extra = "ou_sloan_gpu", ["-t", "24:00:00"]
        elif n_normal < NORMAL_CAP:
            part, extra = "mit_normal_gpu", []
        else:
            continue
        if u["kind"] == "align":
            cmd = ["slurm/phase2_align.sbatch", featdir(u["es"])]
        else:
            script = {"ext": "slurm/prune_model.sbatch", "imnet": "slurm/imagenet_model.sbatch",
                      "lm": "slurm/lm_model.sbatch"}[u["kind"]]
            cmd = [script, u["model"], u["methods"]]
        exp = "ALL" + (f",EXTRA=--eval-set {u['es']}" if u["kind"] == "ext" and u["es"] != "0" else "")
        if u["kind"] == "lm":
            exp += f",TASKS={u['tasks']}"
            extra = [*extra, "--nice=10000"]  # HellaSwag yields to other work of ours (e.g. recover.py training)
        jid = sbatch(["-p", part, *extra, "-J", u["name"], f"--export={exp}", *cmd], a.dry)
        if jid:
            if not a.dry:
                s["jobs"].append(jid)
            submitted.append(f"{u['name']} -> {part} ({jid})")
            n_sloan += part == "ou_sloan_gpu"
            n_normal += part == "mit_normal_gpu"

    if not a.dry:
        json.dump(state, open(STATE, "w"), indent=1)
    names = {1: "main results", 2: "error bars (sets 1,2)", 3: "coco5k", 4: "hellaswag (0-shot)"}
    for t, (d, n) in report.items():
        print(f"tier {t} {names[t]:22s} {d:3d}/{n} units done")
    if active_tier:
        left = sum(len(u["missing"]) for u in all_units if u["tier"] == active_tier and u["missing"])
        print(f"active tier {active_tier}: {left} configs missing")
    run = [j for j in q if j["state"] == "RUNNING"]
    print(f"queue: {len(q)} jobs ({len(run)} running) | sloan {n_sloan}/{SLOAN_CAP}, normal {n_normal}/{NORMAL_CAP}")
    for s in submitted:
        print("submitted", s)
    for s in stuck:
        print(f"STUCK (failed {MAX_TRIES}x, check logs/{s}-*.out):", s)
    if active_tier is None:
        print("ALL DONE")


if __name__ == "__main__":
    sys.exit(main())
