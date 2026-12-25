"""Serial, matched CPU trials for the instruction continuation, its parent and v5."""
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import score
from . import instruction_bench as prior
from .accuracy_review import dist, grade, paired
from .audit import require
from .common import ROOT, RUNS, digest, encode, read, sha, source
from .confirm import SEEDS
from .data import freeze
from .event_bench import FILES, THREADS

BASE = RUNS / "mqa-intent-repair-v2"
BENCH = BASE / "bench"
PLAN = BASE / "plan.json"
CHOICE = BASE / "selection.json"
PREVIOUS_SELECTION = "d62f968a24665543624a0082666af6650d259f535f6d181c1253b422fb85b1dd"
KNOWN = {**prior.KNOWN, "previous": prior.BASE / "challenge.jsonl"}
COHORTS = (*KNOWN, "challenge")
SIZES = dict(prior.SIZES, previous=prior.SIZES["challenge"], challenge=480)
ARMS = ("control", "candidate")
ALL_ARMS = (*ARMS, "reference")
TOKENS = {arm:prior.TOKENS["control" if arm == "reference" else "candidate"] for arm in ALL_ARMS}


def _plan():
    plan = read(PLAN)
    original = prior._plan()
    choice = read(prior.CHOICE)
    require(sha(prior.CHOICE) == PREVIOUS_SELECTION and choice["manifest"] == sha(prior.PLAN)
            and plan["seeds"] == list(SEEDS) and plan["controls"] == choice["weights"]
            and plan["references"] == choice["controls"] == original["controls"],
            "changed instruction control or v5 reference")
    require(all(plan[key] == original[key] for key in ("tokenizer", "control_tokenizer")),
            "wrong native tokenizers")
    return plan


def native_tokenizer(arm):
    require(arm in ALL_ARMS, "unknown tokenizer arm")
    return prior.native_tokenizer("control" if arm == "reference" else "candidate")


def _prior_name(name):
    return "challenge" if name == "previous" else name


def setup(name, arm, seed, gold, warm):
    require(name in COHORTS and arm in ALL_ARMS and seed in SEEDS
            and (name == "challenge" or arm == "candidate"), "unexpected new trial")
    key, plan = str(seed), _plan()
    training = read(BASE / f"seed-{seed}/training.json")
    root, expected = {
        "reference": (prior.v5.BASE, plan["references"][key]),
        "control": (prior.BASE, plan["controls"][key]),
        "candidate": (BASE, training["weights"]),
    }[arm]
    require(training["manifest"] == sha(PLAN) and training["control"] == plan["controls"][key]
            and len({training["weights"], training["control"], plan["references"][key]}) == 3,
            "wrong continuation ancestry")
    model = root / f"seed-{seed}/model.pt"
    require(sha(model) == expected, "wrong model for trial")
    if name == "challenge":
        require(read(CHOICE)["weights"][key] == training["weights"], "changed finalist")
    binding = dict(cohort=name, arm=arm, seed=seed, manifest=sha(PLAN), weights=expected,
                   model=model.relative_to(RUNS).as_posix(), model_bytes=model.stat().st_size,
                   selection=sha(CHOICE) if name == "challenge" else None,
                   prompts=digest(encode(gold)), warmups=digest(encode(warm)), tokenizer=sha(TOKENS[arm]),
                   architecture=source("mqa"), evaluator=sha(Path(__file__)),
                   dependencies={f:sha(ROOT / "pBrain" / f) for f in
                                 ("accuracy_review.py", "confirm_eval.py", "event_bench.py",
                                  "operation_bench.py", "instruction_bench.py")},
                   device="cpu", precision="float32", threads=1, interop=1, torch=version("torch"))
    return BENCH / name / f"{arm}-{seed}", model, binding


def _private_runner():
    # Preserve the exact warm-up, timed worker, challenge gate and SQLite replay
    # contract without changing the globals of either historical experiment.
    spec = spec_from_file_location(f"{__package__}._intent_repair_eval", prior.__file__)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.__doc__ = __doc__
    runner.BASE, runner.PLAN, runner.CHOICE, runner.BENCH = BASE, PLAN, CHOICE, BENCH
    runner.KNOWN, runner.COHORTS, runner.SIZES = KNOWN, COHORTS, SIZES
    runner.v5, runner._prior_name = prior, _prior_name
    runner.ARMS, runner.TOKENS, runner.native_tokenizer = ALL_ARMS, TOKENS, native_tokenizer
    runner._plan, runner.setup, runner.run = _plan, setup, run
    return runner


def _historical(name, gold, warm, copy=False):
    """Replay both original arms, then preserve all six source journals verbatim."""
    require(name in KNOWN, "only known cohorts can reuse journals")
    old = _prior_name(name)
    plan = _plan()
    evidence = prior.results(old)
    origin = prior.BENCH / old
    require((origin / "results.json").read_bytes() == encode(evidence)
            and evidence["manifest"] == sha(prior.PLAN), "changed prior comparison")
    saved = {}
    for arm, original, field in (("control","candidate","controls"), ("reference","control","references")):
        for seed in SEEDS:
            src = origin / f"{original}-{seed}"
            dest = BENCH / name / f"{arm}-{seed}"
            receipt = read(src / "receipt.json")
            binding = receipt["binding"]
            row, = [r for r in evidence["records"] if r["seed"] == seed and r["arm"] == original]
            require(binding["seed"] == seed and binding["weights"] == row["weights"] == plan[field][str(seed)]
                    and binding["tokenizer"] == sha(TOKENS[arm])
                    and binding["prompts"] == digest(encode(gold))
                    and binding["warmups"] == digest(encode(warm))
                    and sha(src / "receipt.json") == evidence["receipts"][src.name],
                    "wrong historical checkpoint, tokenizer or prompts")
            if copy:
                for file in (*FILES, "receipt.json"):
                    freeze(dest / file, (src / file).read_bytes())
            require(sha(dest / "receipt.json") == evidence["receipts"][src.name]
                    and receipt["files"] == {file:sha(dest / file) for file in FILES},
                    "changed historical journal")
            summary, hits, metrics = grade(gold, score.load(dest / "predictions.jsonl"))
            require(all(row[k] == value for k,value in summary.items()), "rescoring failed")
            saved[arm, seed] = (dict(row, arm=arm, run=dest.name,
                                     reused_from=src.relative_to(RUNS).as_posix()), hits, metrics)
    return saved


def results(name):
    gold, warm = cohort_data(name)
    reused = _historical(name, gold, warm) if name in KNOWN else {}
    records, refs, pairs, receipts = [], [], [], {}
    for seed in SEEDS:
        scored = {}
        for arm in ALL_ARMS:
            path = BENCH / name / f"{arm}-{seed}"
            if (arm, seed) in reused:
                trial = reused[arm, seed]
            else:
                _, _, binding = setup(name, arm, seed, gold, warm)
                trial = _runner.reconstruct(path, binding, gold)
            scored[arm] = trial
            (refs if arm == "reference" else records).append(trial[0])
            receipts[path.name] = sha(path / "receipt.json")
        a, b = scored["control"], scored["candidate"]
        pair = paired(seed, a, b)
        pair["event_pp"] = b[0]["event_pct"] - a[0]["event_pct"]
        pairs.append(pair)
    output = dict(cohort=name, manifest=sha(PLAN), n=len(gold), records=records,
                  reference=refs, pairs=pairs, receipts=receipts)
    for key in ("exact_pp", "event_pp", "false_pp"):
        output[key] = dist([p[key] for p in pairs])
    summary = BENCH / name / "results.json"
    if summary.exists():
        require(summary.read_bytes() == encode(output), "changed comparison")
    return output


def trial_order(name, i):
    return ALL_ARMS[i:] + ALL_ARMS[:i] if name == "challenge" else ("candidate",)


def run(name, verify=False):
    summary = BENCH / name / "results.json"
    if not verify and not summary.exists():
        gold, warm = cohort_data(name)
        if name in KNOWN:
            _historical(name, gold, warm, copy=True)
        for i, seed in enumerate(SEEDS):
            for arm in trial_order(name, i):
                if (BENCH / name / f"{arm}-{seed}/receipt.json").exists():
                    continue
                env = dict(os.environ, **dict.fromkeys(THREADS, "1"), PBRAIN_START=str(perf_counter_ns()))
                print("Measuring", name, arm, seed, flush=True)
                subprocess.run([sys.executable, "-B", "-m", "pBrain.intent_repair_bench",
                                "--worker", name, arm, str(seed)], env=env, check=True)
    result = results(name)
    if verify:
        require(summary.is_file(), "missing sealed benchmark")
    else:
        freeze(summary, encode(result))
    print(name, {k:result[k]["mean"] for k in ("exact_pp", "event_pp", "false_pp")}, flush=True)


_runner = _private_runner()
cohort_data = _runner.cohort_data
main = _runner.main


if __name__ == "__main__":
    main()

