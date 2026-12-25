"""Measure the calendar recovery pass against v4, with v3 as the accuracy reference."""
import os
import subprocess
import sys
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter_ns

from . import event_bench as v3, intent_bench as v4, operation_bench as v5
from .audit import require
from .common import ROOT, RUNS, digest, encode, read, sha, source
from .confirm import SEEDS
from .data import TOKEN, freeze

BASE = RUNS / "mqa-recovery-v5-1"
PLAN = BASE / "plan.json"
BENCH = BASE / "bench"
CHOICE = BASE / "selection.json"
ARMS, ALL_ARMS = v5.ARMS, v5.ALL_ARMS
KNOWN, COHORTS, SIZES = v5.KNOWN, v5.COHORTS, v5.SIZES


def cohort_data(name):
    if name == "challenge":
        decision = read(CHOICE)
        require(decision["selected"] == "v5.1" and decision["manifest"] == sha(PLAN)
                and decision["challenge_sha256"] == read(v5.CHOICE)["challenge_sha256"]
                == sha(v5.BASE / "challenge.jsonl"), "unselected model or different challenge")
    return _load(name)


def _setup(name, arm, seed, gold, warm):
    require(name in COHORTS and arm in ALL_ARMS and seed in SEEDS
            and (name == "challenge" or arm == "candidate"), "unexpected fresh trial")
    key = str(seed)
    plan, prior, original = read(PLAN), read(v5.CHOICE), read(v4.CHOICE)
    control, reference, parent = (plan[k][key] for k in ("controls", "references", "parents"))
    require(control == original["weights"][key] == prior["controls"][key]
            and reference == original["parents"][key] == prior["references"][key]
            and parent == prior["weights"][key] == sha(v5.BASE / f"seed-{seed}/model.pt"),
            "wrong v4 control, v3 reference or v5 parent")
    training = read(BASE / f"seed-{seed}/training.json")
    require(training["manifest"] == sha(PLAN) and training["control"] == parent
            and len({control, reference, parent, training["weights"]}) == 4,
            "wrong training plan, parent or duplicate weights")
    root, expected = {
        "reference": (v3.BASE, reference), "control": (v4.BASE, control),
        "candidate": (BASE, training["weights"]),
    }[arm]
    weights = root / f"seed-{seed}/model.pt"
    require(sha(weights) == expected, "changed weights")
    if name == "challenge":
        choice = read(CHOICE)
        require(choice["selected"] == "v5.1" and choice["weights"][key] == training["weights"],
                "unselected candidate")
    binding = dict(
        cohort=name, arm=arm, seed=seed, manifest=sha(PLAN), weights=expected,
        model=weights.relative_to(RUNS).as_posix(), model_bytes=weights.stat().st_size,
        selection=sha(CHOICE) if name == "challenge" else None,
        prompts=digest(encode(gold)), warmups=digest(encode(warm)), tokenizer=sha(TOKEN),
        architecture=source("mqa"), evaluator=sha(Path(__file__)),
        dependencies={f: sha(ROOT / "pBrain" / f) for f in
                      ("operation_bench.py", "event_bench.py", "accuracy_review.py", "confirm_eval.py")},
        device="cpu", precision="float32", threads=1, interop=1, torch=version("torch"),
    )
    return BENCH / name / f"{arm}-{seed}", weights, binding


def run(name, verify=False):
    summary = BENCH / name / "results.json"
    if not verify and not summary.exists():
        gold, warm = cohort_data(name)
        if name in KNOWN:
            _engine._historical(name, gold, warm, copy=True)
        for i, seed in enumerate(SEEDS):
            order = ALL_ARMS[i:] + ALL_ARMS[:i] if name == "challenge" else ("candidate",)
            for arm in order:
                if (BENCH / name / f"{arm}-{seed}/receipt.json").exists():
                    continue
                env = dict(os.environ, **dict.fromkeys(v3.THREADS, "1"),
                           PBRAIN_START=str(perf_counter_ns()))
                print("Measuring", name, arm, seed, flush=True)
                subprocess.run([sys.executable, "-B", "-m", "pBrain.recovery_bench",
                                "--worker", name, arm, str(seed)], env=env, check=True)
    output = results(name)
    if verify:
        require(summary.read_bytes() == encode(output), "unsealed recovery benchmark")
    else:
        freeze(summary, encode(output))
    print(name, {k: output[k]["mean"] for k in ("exact_pp", "event_pp", "false_pp")}, flush=True)


def _private_runner():
    # Keep the v5 evidence and its module bindings intact. Reuse its historical
    # journal checks, comparison code, isolated CPU worker and locking CLI.
    spec = spec_from_file_location(f"{__package__}._recovery_eval", v5.__file__)
    engine = module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.__doc__ = __doc__
    engine.BASE, engine.BENCH, engine.PLAN, engine.CHOICE = BASE, BENCH, PLAN, CHOICE
    loader = engine.cohort_data
    engine.cohort_data, engine._setup, engine.run = cohort_data, _setup, run
    engine._runner, engine._load_challenge = engine._private_runner()
    return engine, loader


_engine, _load = _private_runner()
results, main = _engine.results, _engine.main


if __name__ == "__main__":
    main()
