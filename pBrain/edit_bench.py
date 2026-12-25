"""Compare three MQA instruction v3 continuations against their exact v2 parents."""
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from . import instruction_bench as engine, intent_repair_bench as prior
from .audit import require
from .common import ROOT, RUNS, digest, encode, read, sha, source
from .confirm import SEEDS
from .data import freeze
from .event_bench import FILES, THREADS
from .event_train import FILES as TRAIN_FILES

BASE = RUNS / "mqa-instruction-v3"
BENCH = BASE / "bench"
PLAN = BASE / "plan.json"
CHOICE = BASE / "selection.json"
PARENT_DECISION = "7e8bce702399596baaccd731bbd1a013a8bd02d37cbc9eb287fb691657476239"
PARENT_FRESH = "95079421d4719fb4a969c8092905121f2aa469fb09cbac5d233cf5c021af11e3"
KNOWN = {**prior.KNOWN, "repair": prior.BASE / "challenge.jsonl"}
COHORTS = (*KNOWN, "challenge")
SIZES = dict(prior.SIZES, repair=prior.SIZES["challenge"], challenge=600)
ARMS = ("control", "candidate")
TOKENS = dict.fromkeys(ARMS, prior.TOKENS["candidate"])


def _plan():
    plan, original = read(PLAN), prior._plan()
    choice = read(prior.CHOICE)
    require(plan["parent_decision"] == sha(prior.CHOICE) == PARENT_DECISION
            and choice["passed"] and choice["selected"] == prior.BASE.name
            and choice["manifest"] == sha(prior.PLAN) and choice["controls"] == original["controls"]
            and plan["seeds"] == list(SEEDS) and plan["controls"] == choice["weights"],
            "changed v2 control")
    require(plan["tokenizer"] == original["tokenizer"] == sha(TOKENS["candidate"]),
            "changed continuation tokenizer")
    return plan


def native_tokenizer(arm):
    require(arm in ARMS, "unknown tokenizer arm")
    return prior.native_tokenizer("candidate")


def _prior_name(name):
    return "challenge" if name == "repair" else name


def _training(root, seed):
    """Bind the actual export to its complete training receipt and initialization."""
    folder = root / f"seed-{seed}"
    receipt = folder / "train.receipt.json"
    stamp = read(receipt)
    tr = read(folder / "training.json")
    identity = read(folder / "identity.json")
    plan = read(root / "plan.json")
    require(stamp["stage"] == "train" and stamp["status"] == "passed"
            and stamp["files"] == {f:sha(folder / f) for f in TRAIN_FILES}
            and stamp["source"] == identity["source"] == plan["source"]
            and identity["seed"] == tr["seed"] == seed
            and identity["manifest"] == tr["manifest"] == sha(root / "plan.json")
            and identity["control"] == tr["control"] == plan["controls"][str(seed)]
            and tr["checkpoint"] == stamp["files"]["latest.pt"]
            and tr["weights"] == stamp["files"]["model.pt"] != tr["control"],
            "wrong training receipt or parent")
    return tr, sha(receipt)


def setup(name, arm, seed, gold, warm):
    require(name in COHORTS and arm in ARMS and seed in SEEDS
            and (arm == "candidate" or name == "challenge"), "unexpected new trial")
    plan, key = _plan(), str(seed)
    old, old_receipt = _training(prior.BASE, seed)
    new, new_receipt = _training(BASE, seed)
    require(old["weights"] == plan["controls"][key] == new["control"]
            and new["weights"] not in plan["controls"].values(), "wrong continuation ancestry")
    root, tr = (prior.BASE, old) if arm == "control" else (BASE, new)
    model = root / f"seed-{seed}/model.pt"
    if name == "challenge":
        require(read(CHOICE)["weights"][key] == new["weights"], "changed finalist")
    binding = dict(cohort=name, arm=arm, seed=seed, manifest=sha(PLAN), weights=tr["weights"],
                   model=model.relative_to(RUNS).as_posix(), model_bytes=model.stat().st_size,
                   selection=sha(CHOICE) if name == "challenge" else None,
                   training_receipt=old_receipt if arm == "control" else new_receipt,
                   parent_receipt=old_receipt, parent_weights=old["weights"],
                   prompts=digest(encode(gold)), warmups=digest(encode(warm)), tokenizer=plan["tokenizer"],
                   architecture=source("mqa"), evaluator=sha(Path(__file__)),
                   dependencies={f:sha(ROOT / "pBrain" / f) for f in
                                 ("accuracy_review.py", "confirm_eval.py", "event_bench.py",
                                  "operation_bench.py", "instruction_bench.py", "intent_repair_bench.py")},
                   device="cpu", precision="float32", threads=1, interop=1, torch=version("torch"))
    return BENCH / name / f"{arm}-{seed}", model, binding


def _controls(name, gold, warm, copy=False):
    """Verify and replay only v2's original candidate trials on known prompts."""
    require(name in KNOWN, "only development controls can be reused")
    old_name = _prior_name(name)
    plan = _plan()
    origin = prior.BENCH / old_name
    source_summary = origin / "results.json"
    expected = PARENT_FRESH if old_name == "challenge" else read(prior.CHOICE)["results"][old_name]
    evidence = read(source_summary)
    require(sha(source_summary) == expected and evidence["manifest"] == sha(prior.PLAN)
            and evidence["cohort"] == old_name, "changed v2 evidence")
    scores = {}
    for seed in SEEDS:
        src, _, binding = prior.setup(old_name, "candidate", seed, gold, warm)
        dest = BENCH / name / f"control-{seed}"
        tr, stamp = _training(prior.BASE, seed)
        require(binding["weights"] == tr["weights"] == plan["controls"][str(seed)]
                and binding["tokenizer"] == plan["tokenizer"]
                and read(src / "receipt.json")["binding"] == binding
                and sha(src / "receipt.json") == evidence["receipts"][src.name],
                "changed v2 prompts, weights or receipt")
        row, hits, metrics = prior._runner.reconstruct(src, binding, gold)
        require(row in evidence["records"], "changed v2 score")
        if copy:
            for file in (*FILES, "receipt.json"):
                freeze(dest / file, (src / file).read_bytes())
        require(sha(dest / "receipt.json") == evidence["receipts"][src.name]
                and read(src / "receipt.json")["files"] == {f:sha(dest / f) for f in FILES},
                "changed v2 journal")
        scores[seed] = (dict(row, arm="control", run=dest.name, training_receipt=stamp,
                             reused_from=src.relative_to(RUNS).as_posix()), hits, metrics)
    return scores


def trial_order(name, index):
    return ARMS[::1 if index % 2 == 0 else -1] if name == "challenge" else ("candidate",)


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
                subprocess.run([sys.executable, "-B", "-m", "pBrain.edit_bench",
                                "--worker", name, arm, str(seed)], env=env, check=True)
    result = results(name)
    if verify:
        require(summary.is_file(), "missing sealed benchmark")
    else:
        freeze(summary, encode(result))
    print(name, {k:result[k]["mean"] for k in ("exact_pp", "event_pp", "false_pp")}, flush=True)


def _private_runner():
    # Use the identical CPU timing, SQLite replay, paired statistics and selection gate.
    spec = spec_from_file_location(f"{__package__}._edit_eval", engine.__file__)
    worker = module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.__doc__ = __doc__
    worker.BASE, worker.BENCH, worker.PLAN, worker.CHOICE = BASE, BENCH, PLAN, CHOICE
    worker.COHORTS, worker.KNOWN, worker.SIZES = COHORTS, KNOWN, SIZES
    worker.ARMS, worker.TOKENS, worker.native_tokenizer = ARMS, TOKENS, native_tokenizer
    worker.v5, worker._prior_name = prior, _prior_name
    worker._plan, worker._controls, worker.setup, worker.run = _plan, _controls, setup, run
    return worker


_runner = _private_runner()
cohort_data = _runner.cohort_data
results = _runner.results
main = _runner.main


if __name__ == "__main__":
    main()

