"""Serial v5 CPU evaluation with v4 controls and v3 calendar references."""
import argparse
import fcntl
import os
import subprocess
import sys
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter_ns

import score

from . import event_bench as v3, intent_bench as v4, intent_average
from .accuracy_review import dist, grade, paired
from .audit import require
from .common import DATA, ROOT, RUNS, digest, encode, read, sha, source
from .confirm import SEEDS
from .data import TOKEN, freeze

BASE = RUNS / "mqa-operations-v5"
PLAN = BASE / "plan.json"
CHOICE = BASE / "selection.json"
BENCH = BASE / "bench"
ARMS = ("control", "candidate")
ALL_ARMS = (*ARMS, "reference")
KNOWN = {"val": DATA / "val.jsonl", "stress": v3.PREVIOUS / "commands.jsonl",
         "intent": v4.BASE / "challenge.jsonl"}
SIZES = {"val": 1000, "stress": 160, "intent": 216, "challenge": 360}
COHORTS = tuple(SIZES)


def cohort_data(name):
    """Load the same warm-ups and exact request IDs as the original measurement."""
    require(name in COHORTS, "unknown operation cohort")
    plan = read(PLAN)
    original = read(v3.PLAN)["source"]
    require(original["base"] == source("mqa") and original["tokenizer"] == sha(TOKEN)
            and original["torch"] == version("torch"), "changed MQA, tokenizer or runtime")
    if name in KNOWN:
        require(plan["cohorts"][name] == sha(KNOWN[name]), "changed development cohort")
        gold, warm = v4.cohort_data("challenge") if name == "intent" else v3.cohort_data(name)
    else:
        require(read(CHOICE)["manifest"] == sha(PLAN), "selection from another study")
        # The original loader checks the file and all selected candidate digests first.
        gold, warm = _load_challenge("challenge")
    require(len(gold) == SIZES[name], "unexpected cohort size")
    return gold, warm


def _setup(name, arm, seed, gold, warm):
    require(arm in ALL_ARMS and seed in SEEDS and
            (name == "challenge" or arm == "candidate"), "unexpected fresh measurement")
    key = str(seed)
    plan = read(PLAN)
    parent = read(v4.CHOICE)
    control, reference = plan["controls"][key], plan["references"][key]
    require(control == parent["weights"][key] and reference == parent["parents"][key],
            "incorrect v4 control or v3 reference")
    training = read(BASE / f"seed-{seed}" / "training.json")
    require(training["manifest"] == sha(PLAN) and training["control"] == control,
            "wrong training plan or control")
    root, expected = {
        "reference": (v3.BASE, reference), "control": (v4.BASE, control),
        "candidate": (BASE, training["weights"]),
    }[arm]
    weights = root / f"seed-{seed}" / "model.pt"
    require(sha(weights) == expected and len({control, reference, training["weights"]}) == 3,
            "changed or duplicate weights")
    if name == "challenge":
        require(read(CHOICE)["weights"][key] == training["weights"], "unselected candidate")
    binding = dict(
        cohort=name, arm=arm, seed=seed, manifest=sha(PLAN), weights=expected,
        model=weights.relative_to(RUNS).as_posix(), model_bytes=weights.stat().st_size,
        selection=sha(CHOICE) if name == "challenge" else None,
        prompts=digest(encode(gold)), warmups=digest(encode(warm)), tokenizer=sha(TOKEN),
        architecture=source("mqa"), evaluator=sha(Path(__file__)),
        dependencies={f: sha(ROOT / "pBrain" / f)
                      for f in ("event_bench.py", "accuracy_review.py", "confirm_eval.py")},
        device="cpu", precision="float32", threads=1, interop=1, torch=version("torch"),
    )
    return BENCH / name / f"{arm}-{seed}", weights, binding


def _private_runner():
    # Isolate the frozen worker's bindings so the earlier studies remain importable.
    spec = spec_from_file_location(f"{__package__}._operations_eval", v3.__file__)
    worker = module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.BASE, worker.PLAN, worker.CHOICE, worker.BENCH = BASE, PLAN, CHOICE, BENCH
    loader = worker.cohort_data
    worker.cohort_data, worker.setup = cohort_data, _setup
    return worker, loader


_runner, _load_challenge = _private_runner()


def _historical(name, gold, warm, copy=False):
    """Audit the original results. Keep each original receipt and journal byte-identical."""
    old_name = "challenge" if name == "intent" else name
    reference = intent_average if name == "intent" else v3
    plan = read(PLAN)
    saved = {}
    for arm, study, field in (("control", v4, "controls"), ("reference", reference, "references")):
        evidence = study.results(old_name)
        source_dir = study.BENCH / old_name
        require((source_dir / "results.json").read_bytes() == encode(evidence),
                "historical summary changed")
        for seed in SEEDS:
            key = f"candidate-{seed}"
            origin = source_dir / key
            dest = BENCH / name / f"{arm}-{seed}"
            if copy:
                for file in (*v3.FILES, "receipt.json"):
                    freeze(dest / file, (origin / file).read_bytes())
            require(sha(dest / "receipt.json") == evidence["receipts"][key],
                    "historical receipt changed")
            receipt = read(dest / "receipt.json")
            binding = receipt["binding"]
            expected = plan[field][str(seed)]
            require(binding["weights"] == expected and binding["seed"] == seed
                    and binding["prompts"] == digest(encode(gold))
                    and binding["warmups"] == digest(encode(warm))
                    and receipt["files"] == {f: sha(dest / f) for f in v3.FILES},
                    "wrong historical measurement or prompt order")
            # The source metadata still identifies the old candidate. Only the
            # cross-study comparison assigns its new role in this experiment.
            old = next(r for r in evidence["records"] if r["arm"] == "candidate" and r["seed"] == seed)
            summary, hits, metrics = grade(gold, score.load(dest / "predictions.jsonl"))
            require(old["weights"] == expected and all(old[k] == x for k, x in summary.items()),
                    "historical score mismatch")
            relabeled = dict(old, arm=arm, run=dest.name, reused_from=origin.relative_to(RUNS).as_posix())
            saved[arm, seed] = relabeled, hits, metrics
    return saved


def results(name):
    """Reconstruct the three v4/v5 comparisons and independent v3 reference rows."""
    gold, warm = cohort_data(name)
    reused = _historical(name, gold, warm) if name in KNOWN else {}
    records, refs, pairs, receipts = [], [], [], {}
    for seed in SEEDS:
        scores = {}
        for arm in ALL_ARMS:
            path = BENCH / name / f"{arm}-{seed}"
            if (arm, seed) in reused:
                result = reused[arm, seed]
            else:
                _, _, binding = _setup(name, arm, seed, gold, warm)
                result = v3.reconstruct(path, binding, gold)
            scores[arm] = result
            (refs if arm == "reference" else records).append(result[0])
            receipts[path.name] = sha(path / "receipt.json")
        a, b = scores["control"], scores["candidate"]
        pair = paired(seed, a, b)
        pair["event_pp"] = b[0]["event_pct"] - a[0]["event_pct"]
        pairs.append(pair)
    output = dict(cohort=name, manifest=sha(PLAN), n=len(gold), records=records,
                  reference=refs, pairs=pairs, receipts=receipts)
    for key in ("exact_pp", "event_pp", "false_pp"):
        output[key] = dist([p[key] for p in pairs])
    saved = BENCH / name / "results.json"
    if saved.exists():
        require(saved.read_bytes() == encode(output), "changed operation benchmark")
    return output


def run(name, verify=False):
    summary = BENCH / name / "results.json"
    if not verify and not summary.exists():
        gold, warm = cohort_data(name)
        if name in KNOWN:
            _historical(name, gold, warm, copy=True)
        for i, seed in enumerate(SEEDS):
            # Rotate fresh challenge order so each role appears first once.
            order = ALL_ARMS[i:] + ALL_ARMS[:i] if name == "challenge" else ("candidate",)
            for arm in order:
                if (BENCH / name / f"{arm}-{seed}" / "receipt.json").exists():
                    continue
                env = dict(os.environ, **dict.fromkeys(v3.THREADS, "1"),
                           PBRAIN_START=str(perf_counter_ns()))
                print("Measuring", name, arm, seed, flush=True)
                subprocess.run([sys.executable, "-B", "-m", "pBrain.operation_bench",
                                "--worker", name, arm, str(seed)], env=env, check=True)
    output = results(name)
    if verify:
        require(summary.is_file(), "unsealed operation benchmark")
    else:
        freeze(summary, encode(output))
    print(name, {k: output[k]["mean"] for k in ("exact_pp", "event_pp", "false_pp")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--resume", action="store_true")
    cmd.add_argument("--challenge", action="store_true")
    cmd.add_argument("--verify", action="store_true")
    cmd.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        name, arm, seed = args.worker
        _runner.worker(name, arm, int(seed))
        return
    with PLAN.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in COHORTS if args.verify else ("challenge",) if args.challenge else KNOWN:
            run(name, verify=args.verify)


if __name__ == "__main__":
    main()

