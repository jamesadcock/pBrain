"""Paired v3b CPU measurements from v2 parents, isolated from the first continuation."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from . import edit_bench as first
from .audit import require
from .common import RUNS, encode, sha
from .confirm import SEEDS
from .data import freeze
from .event_bench import FILES, THREADS

BASE = RUNS / "mqa-instruction-v3b"
PLAN = BASE / "plan.json"
BENCH = BASE / "bench"
CHOICE = BASE / "selection.json"


def _copy():
    spec = spec_from_file_location(f"{__package__}._booking_trials", first.__file__)
    copy = module_from_spec(spec)
    spec.loader.exec_module(copy)
    copy.BASE, copy.PLAN, copy.BENCH, copy.CHOICE = BASE, PLAN, BENCH, CHOICE
    copy.__doc__ = __doc__
    return copy


_trials = _copy()
ARMS, KNOWN, SIZES, COHORTS = _trials.ARMS, _trials.KNOWN, _trials.SIZES, _trials.COHORTS
TOKENS, PARENT_DECISION, PARENT_FRESH = _trials.TOKENS, _trials.PARENT_DECISION, _trials.PARENT_FRESH
prior, native_tokenizer, trial_order = _trials.prior, _trials.native_tokenizer, _trials.trial_order
_plan, _controls, _training, _prior_name = _trials._plan, _trials._controls, _trials._training, _trials._prior_name
_base_setup = _trials.setup


def setup(name, arm, seed, gold, warm):
    path, model, binding = _base_setup(name, arm, seed, gold, warm)
    binding["dependencies"]["edit_bench.py"] = binding["evaluator"]
    binding["evaluator"] = sha(Path(__file__))
    return path, model, binding


def run(name, verify=False):
    summary = BENCH / name / "results.json"
    if not verify and not summary.exists():
        gold, warm = cohort_data(name)
        if name in KNOWN:
            _controls(name, gold, warm, copy=True)
        for index, seed in enumerate(SEEDS):
            for arm in trial_order(name, index):
                if (BENCH / name / f"{arm}-{seed}/receipt.json").exists():
                    continue
                env = dict(os.environ, **dict.fromkeys(THREADS, "1"), PBRAIN_START=str(perf_counter_ns()))
                print("Measuring", name, arm, seed, flush=True)
                subprocess.run([sys.executable, "-B", "-m", "pBrain.booking_bench",
                                "--worker", name, arm, str(seed)], env=env, check=True)
    result = results(name)
    if verify:
        require(summary.is_file(), "missing sealed benchmark")
    else:
        freeze(summary, encode(result))
    print(name, {k:result[k]["mean"] for k in ("exact_pp", "event_pp", "false_pp")}, flush=True)


# Rebuild the inner CPU worker after switching all locations and callbacks.
_trials.setup, _trials.run = setup, run
_runner = _trials._runner = _trials._private_runner()
cohort_data = _trials.cohort_data = _runner.cohort_data
results = _trials.results = _runner.results
main = _trials.main = _runner.main


if __name__ == "__main__":
    main()

