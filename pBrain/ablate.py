"""Validation-only Q960 comparison. Never modify or extend the primary runs."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import score
from budget import estimate
from . import common
from .audit import collect, require
from .bench import diagnostics, stats, times
from .common import recorded_sha
from .common import CONFIG, REPORT, RUNS, atomic, digest, encode, pressure, read, sha
from .confirm import (SEEDS, SELECTION, MANIFEST, identity, receipt, verify_plan,
                      verify_selection, TRAIN_FILES)
from .data import freeze, rows
from .pipeline import jobs, stage

BASE = RUNS / "mqa-ffn-v1"
PLAN = BASE / "plan.json"
CFG = BASE / "experiment.json"
FROZEN = "8fdbb841857173951ee9248aa4ea2b34e4d90fb793dcb00a67f4b48b2cb9d427"
PROFILES = [("screen", 17)] + [("confirm", s) for s in SEEDS]
GATE = "Q960 within 5 pp exact and +10 pp false of Q1152, or no worse than A960 on both"
LABELS = ("A960", "Q1152", "Q960")


def settings():
    cfg = read(CONFIG)
    require(cfg["ffn"]["Q"] == 1152 and cfg["ffn"]["A"] == 960, "wrong controls")
    cfg["ffn"]["Q"] = 960
    return cfg


def root(label, profile, seed):
    require((profile, seed) in PROFILES, "unknown training schedule")
    name = {"A960": "dense", "Q1152": "mqa", "Q960": "q960"}[label]
    return (BASE if label == "Q960" else RUNS) / f"{name}-{profile}-{seed}-mps"


def verify_primary():
    plan = verify_plan()
    require(sha(SELECTION) == FROZEN, "selection receipt changed")
    frozen = verify_selection(plan)
    final = read(REPORT / "final-eval.json")
    require(final["selection"] == FROZEN and
            final["selected"] == frozen["decision"]["overall"]["selected"] == "mqa"
            and final["receipts"] == {
                key: receipt(RUNS / key, "test") for key in frozen["runs"]
            }, "confirmation incomplete")
    require(collect("mps") == read(REPORT / "screen.json")["runs"], "screen changed")
    return dict(experiment=BASE.name, config=settings(), source=recorded_sha(Path(__file__)),
                confirmation=sha(MANIFEST), selection=FROZEN, gate=GATE,
                final_receipt=sha(REPORT / "final-eval.json"),
                trials=[root("Q960", *x).name for x in PROFILES],
                screen=plan["screen"], runtime=plan["runtime"])


def info_for(profile, seed):
    plan = read(PLAN)
    require(plan["source"] == recorded_sha(Path(__file__)) and plan["config"] == read(CFG)
            == settings() and plan["confirmation"] == sha(MANIFEST)
            and plan["selection"] == sha(SELECTION) == FROZEN, "ablation plan changed")
    info = identity(verify_plan(), "mqa", seed)
    info.update(run=root("Q960", profile, seed).name, profile=profile,
                steps=375 if profile == "screen" else 1125, config=plan["config"],
                source=digest(encode([info["source"], plan["source"], sha(CFG)])),
                manifest=sha(PLAN), experiment=BASE.name, variant="Q960")
    return info


def worker(profile, seed, kind, threads, n):
    """The configuration override lives only for this dedicated child process."""
    path = root("Q960", profile, seed)
    info = info_for(profile, seed)
    require(read(path / "identity.json") == info, "worker identity")
    common.CONFIG = CFG
    import torch
    from . import bench, confirm_eval, pipeline
    from .stack import build
    from .train import load

    if kind == "train":
        require(torch.backends.mps.is_available() and
                os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0", "native MPS required")
        if profile == "screen":
            pipeline.train(path, info, 8, True)
        else:
            confirm_eval.train(path, info)
        return

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    tr = read(path / "training.json")
    require(sha(path / "model.pt") == tr["weights"], "wrong weights")
    tick = time.perf_counter_ns()
    model = build("mqa").eval()
    model.load_state_dict(load(path / "model.pt"))
    ready = time.perf_counter_ns()
    params = sum(p.numel() for p in model.parameters())
    require(params == estimate(info["config"], "Q"*12, 1)[0] == 8919296,
            "incorrect Q960 parameter count")
    binding = dict(run=path.name, checkpoint=tr["checkpoint"], manifest=sha(PLAN),
                   split_hash=info["inputs"]["hashes"]["val.jsonl"])
    cpu = time.process_time_ns()
    with torch.inference_mode():
        if kind == "fixed":
            result = bench.fixed(model, n, 10 if profile == "screen" else 30)
        elif kind == "loss":
            result = bench.validation(model)
        elif kind == "requests" and profile == "screen":
            binding["split_hash"] = info["inputs"]["hashes"]["screen.jsonl"]
            result = bench.requests(model, path, False)
        elif kind == "val" and profile == "confirm":
            result = confirm_eval.requests(model, path, info, "val", binding)
        else:
            raise ValueError(kind)
    end = time.perf_counter_ns()
    meta = dict(**binding, model="Q960", profile=profile, seed=seed, kind=kind,
                device="cpu", trained_on="mps", implementation=info["implementation"],
                precision="float32", torch=str(torch.__version__), source=info["source"],
                weights=tr["weights"], threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads(), fixed=info["fixed"],
                data=info["inputs"], parameters=params, weight_bytes=params*4,
                file_bytes=(path/"model.pt").stat().st_size,
                samples=len(result["raw"]) if "raw" in result else result["n"],
                peak_rss=common.rss(), load_ns=ready-tick, wall_ns=end-ready,
                startup_ns=ready-int(os.environ["PBRAIN_START"]),
                cpu_ratio=(time.process_time_ns()-cpu)/(end-ready),
                units="ns, bytes, tokens/s, nats")
    atomic(path / f"{kind}-{threads}-{n}.json", dict(meta=meta, **result))


def stages(profile):
    yield "train", 1, 0, "train", TRAIN_FILES[:6] if profile == "screen" else TRAIN_FILES
    for kind, t, n in jobs(False):
        if kind == "requests" and profile == "confirm":
            kind = "val"
        key = f"{kind}-{t}-{n}"
        files = [key + ".json"]
        if kind == "requests":
            files += ["predictions.jsonl"]
        if kind == "val":
            files += ["val-predictions.jsonl", "val-failures.jsonl", "val.sqlite"]
        yield kind, t, n, key, files


def execute(profile, seed, spec):
    kind, t, n, key, files = spec
    path = root("Q960", profile, seed)
    freeze(path/"identity.json", encode(info_for(profile, seed)))

    def launch():
        env = dict(os.environ)
        if kind != "train":
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                      "VECLIB_MAXIMUM_THREADS"):
                env[k] = str(t)
        env["PBRAIN_START"] = str(time.perf_counter_ns())
        with (path / (key + ".log")).open("a") as log:
            subprocess.run([sys.executable, "-m", "pBrain.ablate", "--worker",
                            profile, str(seed), kind, str(t), str(n)],
                           env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(path.name, end=" ", flush=True)
    stage(path, key, files, launch, True)


def scored(path, profile):
    screen = profile == "screen"
    return read(path / ("requests-1-0.json" if screen else "val-1-0.json"))


def audit(profile, seed):
    path = root("Q960", profile, seed)
    info = info_for(profile, seed)
    require(read(path/"identity.json") == info, "identity mismatch")
    tr = read(path/"training.json")
    require(tr["checkpoint"] == sha(path/"latest.pt") == sha(path/"final.pt")
            and tr["weights"] == sha(path/"model.pt"), "checkpoint mismatch")
    log = score.load(path/"history.jsonl")
    require(len(log) == tr["steps"] == info["steps"]
            and all(math.isfinite(r["loss"]) for r in log), "training history")

    def schedule(hist):
        return digest(encode([[r[k] for k in ("step","order","lr","micro","labels","inputs")]
                              for r in hist]))
    for label in LABELS[:2]:
        other = root(label, profile, seed)
        require(schedule(log) == schedule(score.load(other/"history.jsonl")),
                "unpaired training order or budget")
    screen = profile == "screen"
    stamps = {}
    for kind, t, n, key, files in stages(profile):
        stamp = path / (key+".receipt.json")
        rec = read(stamp)
        require(rec["status"] == "passed" and rec["stage"] == key
                and rec["source"] == info["source"]
                and rec["files"] == {f:sha(path/f) for f in files}, key)
        stamps[key] = sha(stamp)
        if kind == "train":
            continue
        a = read(path / files[0])
        m = a["meta"]
        require(m["manifest"] == sha(PLAN) and m["checkpoint"] == tr["checkpoint"]
                and m["source"] == info["source"] and m["fixed"] == info["fixed"]
                and m["model"] == "Q960" and m["weights"] == tr["weights"]
                and m["kind"] == kind and m["profile"] == profile and m["seed"] == seed
                and m["torch"] == info["torch"] and m["data"] == info["inputs"]
                and m["threads"] == t and m["interop"] == 1 and m["device"] == "cpu"
                and m["precision"] == "float32" and m["parameters"] == 8919296, key)
        if kind == "loss":
            require(a["labels"] == 17121 and a["n"] == 1000 and math.isfinite(a["nats"]), key)
            continue
        require(len(a["warmups"]) == 3, "warmup count")
        if kind == "fixed":
            require(a["length"] == n and len(a["raw"]) == (10 if screen else 30)
                    and a["prompt_live"] == n*6144
                    and a["end_cache"]["live"] == a["end_cache"]["reserved"] == (n+32)*6144,
                    "fixed cache or trial count")
            for r in a["raw"]:
                require(all(r[k] == v and v > 0 for k,v in times(r["stamps_ns"]).items()), key)
            require(all(stats([r[k] for r in a["raw"]]) == v for k,v in a["summary"].items()), key)
        else:
            golds = rows("screen" if screen else "val")
            pred = score.load(path / files[1])
            ids = [r["id"] for r in golds]
            require(ids == [p["id"] for p in pred] == [r["id"] for r in a["raw"]]
                    and diagnostics(golds, pred) == a["metrics"]
                    and stats([r["ns"] for r in a["raw"]]) == a["summary"], key)
            for label in LABELS[:2]:
                control = scored(root(label, profile, seed), profile)
                require(ids == [r["id"] for r in control["raw"]], "validation cohort")
    result = dict(run=path.name, status="passed", identity=sha(path/"identity.json"),
                  stages=stamps, checkpoint=tr["checkpoint"], schedule=schedule(log))
    freeze(path/"status.json", encode(result))
    return result


def promote(values):
    # 200 validation items, including 50 negatives.
    q, a, wide = (values[k] for k in ("Q960", "A960", "Q1152"))
    return ((q["exact"] >= wide["exact"]-10 and q["false"] <= wide["false"]+5)
            or (q["exact"] >= a["exact"] and q["false"] <= a["false"]))


def screen_gate():
    values = {}
    for label in LABELS:
        m = scored(root(label, "screen", 17), "screen")["metrics"]
        require(m["count"] == 200 and m["no_call_count"] == 50, "wrong screen")
        values[label] = dict(exact=round(200*m["rates"]["exact"]), false=m["false_call_count"])
    return dict(values=values, rule=GATE, promote=promote(values))


def suite(dry):
    plan = verify_primary()
    print(plan["trials"], GATE, pressure(), flush=True)
    if dry:
        return
    freeze(PLAN, encode(plan))
    freeze(CFG, encode(plan["config"]))
    if not (BASE/"environment.json").exists():
        atomic(BASE/"environment.json", dict(started=time.time(), memory=pressure(),
               power=(common.query("pmset","-g","batt") or "unknown").splitlines()[0],
               hardware=read(REPORT/"doctor.json")))
    for spec in stages("screen"):
        execute("screen", 17, spec)
    audit("screen", 17)
    gate = screen_gate()
    freeze(BASE/"screen-gate.json", encode(gate))
    print(gate, flush=True)
    if gate["promote"]:
        for seed in SEEDS:
            for spec in stages("confirm"):
                if spec[0] != "fixed":
                    execute("confirm", seed, spec)
        for i, spec in enumerate(list(stages("confirm"))[3:]):
            offset = i % len(SEEDS)
            for seed in SEEDS[offset:] + SEEDS[:offset]:
                execute("confirm", seed, spec)
        for seed in SEEDS:
            audit("confirm", seed)
    require(verify_primary() == plan, "controls changed during experiment")
    print("Verified", BASE, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--resume", action="store_true")
    actions.add_argument("--worker", nargs=5, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        profile, seed, kind, t, n = args.worker
        worker(profile, int(seed), kind, int(t), int(n))
    elif args.dry_run:
        suite(True)
    else:
        BASE.mkdir(parents=True, exist_ok=True)
        with (BASE/"suite.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            suite(False)


if __name__ == "__main__":
    main()
