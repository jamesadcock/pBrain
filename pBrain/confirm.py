"""Frozen serial confirmation and separately gated final evaluation."""

import fcntl
import math
import os
import subprocess
import sys
import time
from importlib.metadata import version
from statistics import mean, median

import score

from .audit import collect, require
from .bench import FIXED, diagnostics, stats, times
from .common import recorded_sha
from .common import (
    CONFIG,
    DATA,
    REGISTRY,
    REPORT,
    ROOT,
    RUNS,
    STARTER,
    atomic,
    digest,
    encode,
    pressure,
    query,
    read,
    sha,
    source,
)
from .data import freeze, rows, verify
from .pipeline import jobs, stage

MANIFEST = REPORT / "confirm-manifest.json"
SELECTION = REPORT / "frozen-selection.json"
SEEDS = (17, 29, 43)
NAMES = tuple(REGISTRY)
POLICY = {
    "exact_window_pp": 2,
    "false_call_window_pp": 1,
    "leader": "maximum mean validation exact, ties in experiment order",
    "choice": "minimum median across all 3000 warm validation request latencies, then mean peak RSS, then experiment order",
    "decoding": "FP32 CPU greedy, no repair, at most 64 tokens including EOS",
}
TRAIN_FILES = [
    "latest.pt",
    "final.pt",
    "model.pt",
    "history.jsonl",
    "training.json",
    "probe.pt",
    *[f"epoch-{k}.json" for k in (1, 2, 3)],
]


def run_id(name, seed):
    return f"{name}-confirm-{seed}-mps"


def trials():
    for i, seed in enumerate(SEEDS):
        for name in NAMES[i:] + NAMES[:i]:
            yield {"model": name, "seed": seed, "run": run_id(name, seed)}


def code():
    return {
        **{n: source(n) for n in NAMES},
        **{
            f: recorded_sha(ROOT / "pBrain" / f)
            for f in ("confirm.py", "confirm_eval.py", "__main__.py", "audit.py")
        },
        "scorer": recorded_sha(STARTER / "score.py"),
        "generator": sha(STARTER / "make_data.py"),
    }


def manifest():
    screen = read(REPORT / "screen.json")
    require(
        screen["status"] == "verified" and screen["runs"] == collect("mps"),
        "screen audit failed",
    )
    cfg = read(CONFIG)
    require(
        cfg["train"]["profiles"]["confirm"]
        == {"epochs": 3, "seeds": list(SEEDS), "val_generate": 1000},
        "configuration",
    )
    test = read(DATA / "manifest.json")["files"]["test.jsonl"]
    inputs = verify()
    require(test["sha256"] == inputs["hashes"]["test.jsonl"], "test manifest")
    forecast = screen["forecast"]
    return {
        "version": 1,
        "profile": "confirm",
        "device": "mps",
        "runtime": version("torch"),
        "precision": "float32",
        "trials": list(trials()),
        "screen": sha(REPORT / "screen.json"),
        "config": cfg,
        "config_hash": sha(CONFIG),
        "code": code(),
        "fixed": sha(FIXED),
        "inputs": inputs,
        "test_manifest": test,
        "selection_policy": POLICY,
        "schedule": {
            "epochs": 3,
            "steps": 1125,
            "warmup": 57,
            "batch": 64,
            "micro": 8,
            "labels": 1234029,
            "peak": 0.0006,
            "floor": 0.00006,
        },
        "validation_ids": digest(encode([r["id"] for r in rows("val")])),
        "projection": dict(
            **forecast,
            additional_test_s=15
            * mean(
                1000 * v["row"]["exact"] / 200 / v["row"]["successes_s"]
                for v in screen["runs"]
            ),
            basis="3x epochs and 3 seeds from measured screen times, 1000 requests, 30 fixed trials, one interleaved sweep",
        ),
    }


def verify_plan():
    plan = read(MANIFEST)
    require(
        plan["code"] == code()
        and plan["runtime"] == version("torch")
        and plan["selection_policy"] == POLICY,
        "frozen code or policy changed",
    )
    require(
        plan["config_hash"] == sha(CONFIG)
        and plan["inputs"] == verify()
        and plan["fixed"] == sha(FIXED),
        "changed inputs",
    )
    require(
        plan["trials"] == list(trials())
        and plan["screen"] == sha(REPORT / "screen.json"),
        "trial mismatch",
    )
    return plan


def identity(plan, name, seed):
    require(name in NAMES and seed in SEEDS, "unknown trial")
    return {
        "model": name,
        "seed": seed,
        "run": run_id(name, seed),
        "source": digest(encode(plan["code"])),
        "manifest": sha(MANIFEST),
        "profile": "confirm",
        "device": "mps",
        "precision": "float32",
        "implementation": "pytorch-" + REGISTRY[name],
        "torch": plan["runtime"],
        "steps": 1125,
        "debug": False,
        "batch": 64,
        "peak": 0.0006,
        "floor": 0.00006,
        "usable": plan["inputs"]["usable"],
        "config": plan["config"],
        "inputs": plan["inputs"],
        "fixed": plan["fixed"],
    }


def stage_files(kind, t=1, n=0):
    if kind == "train":
        return "train", TRAIN_FILES
    key = f"{kind}-{t}-{n}"
    files = [key + ".json"]
    if kind in {"val", "test"}:
        files.extend(
            [f"{kind}-predictions.jsonl", f"{kind}-failures.jsonl", f"{kind}.sqlite"]
        )
    return key, files


def execute(path, kind, t=1, n=0):
    key, files = stage_files(kind, t, n)

    def launch():
        env = dict(os.environ)
        if kind != "train":
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ):
                env[k] = str(t)
        env["PBRAIN_START"] = str(time.perf_counter_ns())
        with (path / (key + ".log")).open("a") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pBrain.confirm_eval",
                    path.name,
                    kind,
                    str(t),
                    str(n),
                ],
                env=env,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    stage(path, key, files, launch, True)


def receipt(path, kind, t=1, n=0):
    key, files = stage_files(kind, t, n)
    p = path / (key + ".receipt.json")
    r = read(p)
    require(
        r["source"] == read(path / "identity.json")["source"]
        and r["stage"] == key
        and r["status"] == "passed"
        and r["files"] == {f: sha(path / f) for f in files},
        f"failed evidence {path.name}/{key}",
    )
    return sha(p)


def choose(values):
    # Integer counts on equal-sized cohorts avoid floating point threshold errors.
    lead = max(values, key=lambda k: values[k]["exact"])
    eligible = [
        k
        for k, v in values.items()
        if v["exact"] * 100 >= values[lead]["exact"] * 100 - 2 * v["n"]
        and v["false"] * 100 <= values[lead]["false"] * 100 + v["negatives"]
    ]
    selected = min(
        eligible, key=lambda k: (values[k]["p50_ns"], values[k]["mean_peak_bytes"])
    )
    return {
        "leader": lead,
        "eligible": eligible,
        "selected": selected,
        "values": values,
    }


def decisions(results):
    def pool(seeds):
        values = {}
        for name in NAMES:
            requests = [results[name, seed] for seed in seeds]
            values[name] = {
                "exact": sum(
                    round(a["metrics"]["rates"]["exact"] * 1000) for a in requests
                ),
                "false": sum(a["metrics"]["false_call_count"] for a in requests),
                "n": 1000 * len(seeds),
                "negatives": 250 * len(seeds),
                "p50_ns": median(r["ns"] for a in requests for r in a["raw"]),
                "mean_peak_bytes": mean(a["meta"]["peak_rss"] for a in requests),
            }
        return choose(values)

    return {
        "overall": pool(SEEDS),
        "per_seed": {str(seed): pool([seed]) for seed in SEEDS},
    }


def verify_trial(plan, trial):
    name, seed = trial["model"], trial["seed"]
    path = RUNS / trial["run"]
    info = identity(plan, name, seed)
    require(info == read(path / "identity.json"), "trial identity")
    stamps = {"train": receipt(path, "train")}
    tr = read(path / "training.json")
    require(
        tr["checkpoint"] == sha(path / "final.pt") == sha(path / "latest.pt")
        and tr["weights"] == sha(path / "model.pt"),
        "wrong checkpoint",
    )
    require(
        (tr["steps"], tr["examples"], tr["labels"], tr["inputs"])
        == (1125, 72000, 1234029, 2155056),
        "training budget",
    )
    history = score.load(path / "history.jsonl")
    require(len(history) == 1125, "incomplete history")
    for epoch in range(3):
        b = read(DATA / f"{seed}-{epoch}-batches.json")
        labels = read(DATA / f"{seed}-{epoch}-labels.json")
        for j, (g, l) in enumerate(zip(b, labels, strict=True)):
            i = epoch * 375 + j + 1
            a = history[i - 1]
            rate = (
                0.0006 * i / 57
                if i <= 57
                else 0.00006 + 0.00054 * (1 + math.cos(math.pi * (i - 57) / 1068)) / 2
            )
            require(
                a["order"] == digest(encode(g))
                and a["step"] == i
                and a["labels"] == l
                and a["micro"] == 8
                and math.isclose(a["lr"], rate, abs_tol=1e-14)
                and math.isfinite(a["loss"]),
                "invalid training trace",
            )
    schedule = digest(
        encode(
            [
                [r[k] for k in ("step", "order", "inputs", "labels", "lr", "micro")]
                for r in history
            ]
        )
    )
    for kind, t, n in [("loss", 1, 0), ("val", 1, 0), *jobs(False)[2:]]:
        key = f"{kind}-{t}-{n}"
        stamps[key] = receipt(path, kind, t, n)
        a = read(path / (key + ".json"))
        m = a["meta"]
        wanted = {
            "profile": "confirm",
            "seed": seed,
            "model": name,
            "device": "cpu",
            "trained_on": "mps",
            "precision": "float32",
            "torch": plan["runtime"],
            "weights": tr["weights"],
            "checkpoint": tr["checkpoint"],
            "threads": t,
            "interop": 1,
            "kind": kind,
            "fixed": plan["fixed"],
            "source": info["source"],
            "data": plan["inputs"],
            "manifest": sha(MANIFEST),
            "samples": 30 if n else 1000,
        }
        require(
            all(m[k] == v for k, v in wanted.items()) and m["peak_rss"] > 0,
            "worker mismatch",
        )
        if kind == "loss":
            require(
                a["labels"] == 17121 and a["n"] == 1000 and math.isfinite(a["nats"]),
                "validation loss",
            )
        elif kind == "val":
            pred = score.load(path / "val-predictions.jsonl")
            require(
                [r["id"] for r in a["raw"]] == [p["id"] for p in pred]
                and digest(encode([p["id"] for p in pred])) == plan["validation_ids"],
                "validation cohort",
            )
            require(
                diagnostics(rows("val"), pred) == a["metrics"]
                and a["summary"] == stats([r["ns"] for r in a["raw"]]),
                "validation mismatch",
            )
            result = a
        else:
            require(
                len(a["raw"]) == 30 and len(a["warmups"]) == 3 and a["length"] == n,
                "fixed work",
            )
            for r in a["raw"]:
                require(
                    all(r[k] == v and v > 0 for k, v in times(r["stamps_ns"]).items()),
                    "trial times",
                )
    status = {
        "run": path.name,
        "status": "passed",
        "identity": sha(path / "identity.json"),
        "stages": stamps,
        "schedule": schedule,
        "checkpoint": tr["checkpoint"],
        "weights": tr["weights"],
    }
    freeze(path / "status.json", encode(status))
    return status, result


def selection(plan):
    records = {}
    results = {}
    for trial in plan["trials"]:
        status, result = verify_trial(plan, trial)
        records[trial["run"]] = status
        results[trial["model"], trial["seed"]] = result
    for seed in SEEDS:
        require(
            len({records[run_id(n, seed)]["schedule"] for n in NAMES}) == 1,
            "unpaired training orders",
        )
    require(
        len({r["checkpoint"] for r in records.values()}) == 15, "duplicate checkpoint"
    )
    return {
        "manifest": sha(MANIFEST),
        "policy": POLICY,
        "decision": decisions(results),
        "runs": records,
        "tokenizer": plan["inputs"]["hashes"]["tokenizer.json"],
        "config": sha(CONFIG),
        "score_rules": recorded_sha(STARTER / "score.py"),
        "test_manifest": plan["test_manifest"],
        "data_manifest": sha(DATA / "manifest.json"),
        "code": plan["code"],
    }


def verify_selection(plan, only=None):
    frozen = read(SELECTION)
    require(
        frozen["manifest"] == sha(MANIFEST)
        and frozen["code"] == code()
        and frozen["policy"] == POLICY,
        "freeze changed",
    )
    if only:
        path = RUNS / only
        require(
            read(path / "status.json") == frozen["runs"][only]
            and sha(path / "final.pt") == frozen["runs"][only]["checkpoint"]
            and sha(path / "model.pt") == frozen["runs"][only]["weights"],
            "changed frozen weights",
        )
    else:
        require(frozen == selection(plan), "selection no longer verifies")
    return frozen


def suite(dry=False, resume=False):
    plan = manifest()
    for trial in plan["trials"]:
        path = RUNS / trial["run"]
        print(
            trial["run"],
            "verify"
            if (path / "status.json").exists()
            else "resume"
            if path.exists()
            else "fresh",
            1125,
            "updates",
            flush=True,
        )
    print(plan["projection"], flush=True)
    if dry:
        return
    if MANIFEST.exists() and not resume:
        raise FileExistsError("use --resume")
    freeze(MANIFEST, encode(plan))
    preflight = REPORT / "confirm-environment.json"
    if not preflight.exists():
        atomic(
            preflight,
            {
                "time": time.time(),
                "memory": pressure(),
                "power": (query("pmset", "-g", "batt") or "unknown").splitlines()[0],
                "hardware": read(REPORT / "doctor.json"),
            },
        )
    for i, trial in enumerate(plan["trials"], 1):
        path = RUNS / trial["run"]
        freeze(
            path / "identity.json",
            encode(identity(plan, trial["model"], trial["seed"])),
        )
        print(f"{i}/15 {path.name}", flush=True)
        for kind in ("train", "loss", "val"):
            execute(path, kind)
    # One interleaved 30-trial sweep, rotating model order across seeds and settings.
    for i, (_, t, n) in enumerate(jobs(False)[2:]):
        for j, seed in enumerate(SEEDS):
            shift = (i + j) % 5
            for name in NAMES[shift:] + NAMES[:shift]:
                path = RUNS / run_id(name, seed)
                print(path.name, end=" ", flush=True)
                execute(path, "fixed", t, n)
    frozen = selection(verify_plan())
    freeze(SELECTION, encode(frozen))
    print("Validation choice frozen", frozen["decision"]["overall"], flush=True)


def final_eval():
    plan = verify_plan()
    frozen = verify_selection(plan)
    stamps = {}
    for trial in plan["trials"]:
        path = RUNS / trial["run"]
        print(path.name, flush=True)
        execute(path, "test")
        stamps[path.name] = receipt(path, "test")
    freeze(
        REPORT / "final-eval.json",
        encode(
            {
                "selection": sha(SELECTION),
                "receipts": stamps,
                "selected": frozen["decision"]["overall"]["selected"],
            }
        ),
    )


def exclusive(action):
    with (RUNS / "confirm.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        action()
