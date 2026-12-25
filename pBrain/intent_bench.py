"""Compare v4 with v2, reusing the verified v2 command runs on unchanged cohorts."""
import argparse
import fcntl
import os
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter_ns

from . import event_bench as previous
from .audit import require
from .common import RUNS, encode, read, sha
from .confirm import SEEDS
from .data import freeze

BASE = RUNS / "mqa-intent-v4"
BENCH = BASE / "bench"
PLAN = BASE / "plan.json"
CHOICE = BASE / "selection.json"
ARMS = previous.ARMS
KNOWN = ("val", "stress")


def _runner():
    # Load the frozen evaluator in a private module namespace so v3 and v4
    # reports can safely be imported and verified in the same Python process.
    spec = spec_from_file_location(f"{__package__}._intent_eval", previous.__file__)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.BASE, runner.BENCH, runner.PLAN, runner.CHOICE = BASE, BENCH, PLAN, CHOICE
    setup = runner.setup

    def trial(cohort, arm, seed, gold, warm):
        path, weights, binding = setup(cohort, arm, seed, gold, warm)
        parent = read(PLAN)["parents"][str(seed)]
        require(read(BASE / f"seed-{seed}" / "training.json")["parent"] == parent ==
                sha(previous.BASE / f"seed-{seed}" / "model.pt"), "wrong v3 parent")
        if cohort in KNOWN and arm == "control":
            old, model, original = previous.setup(cohort, arm, seed, gold, warm)
            require(model == weights and original["weights"] == binding["weights"] and
                    sha(path / "receipt.json") == sha(old / "receipt.json") ==
                    read(previous.BENCH / cohort / "results.json")["receipts"][old.name],
                    "reused v2 measurement changed")
            return path, model, original
        binding.update(parent=parent, intent_evaluator=sha(Path(__file__)))
        return path, weights, binding

    runner.setup = trial
    return runner


_engine = _runner()
cohort_data = _engine.cohort_data
results = _engine.results


def reuse_controls(cohort):
    """Keep the original timings, trial identities and journal bindings intact."""
    require(cohort in KNOWN, "cannot reuse challenge measurements")
    gold, warm = cohort_data(cohort)
    for seed in SEEDS:
        old, _, binding = previous.setup(cohort, "control", seed, gold, warm)
        previous.reconstruct(old, binding, gold)
        for name in (*previous.FILES, "receipt.json"):
            freeze(BENCH / cohort / old.name / name, (old / name).read_bytes())


def run(cohort, verify):
    summary = BENCH / cohort / "results.json"
    if not verify:
        if cohort in KNOWN:
            reuse_controls(cohort)
        for index, seed in enumerate(SEEDS):
            order = ARMS if index % 2 == 0 else ARMS[::-1]
            for arm in order:
                if (BENCH / cohort / f"{arm}-{seed}" / "receipt.json").exists():
                    continue
                require(not summary.exists(), "missing completed trial receipt")
                env = dict(os.environ, **dict.fromkeys(previous.THREADS, "1"),
                           PBRAIN_START=str(perf_counter_ns()))
                print("Measuring", cohort, arm, seed, flush=True)
                subprocess.run([sys.executable, "-B", "-m", "pBrain.intent_bench",
                                "--worker", cohort, arm, str(seed)], check=True, env=env)
    output = results(cohort)
    if verify:
        require(summary.read_bytes() == encode(output), "changed cohort result")
    else:
        freeze(summary, encode(output))
    print(cohort, {k: output[k]["mean"] for k in ("exact_pp", "event_pp", "false_pp")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--challenge", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        cohort, arm, seed = args.worker
        require(cohort == "challenge" or arm == "candidate", "use the existing v2 measurement")
        _engine.worker(cohort, arm, int(seed))
        return
    cohorts = previous.COHORTS if args.verify else ("challenge",) if args.challenge else KNOWN
    with PLAN.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in cohorts:
            run(name, args.verify)


if __name__ == "__main__":
    main()

