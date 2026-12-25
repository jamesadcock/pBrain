"""Matched v5 fine-tuning using the v4 exports as immutable starting weights."""
import argparse
from collections import Counter
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
import time

from . import event_train, intent_train, operation_data
from .audit import require
from .common import RUNS, REPORT, read, sha, encode, atomic, pressure
from .confirm import SEEDS
from .data import freeze, tokenizer, record
from .pipeline import stage

BASE = RUNS/"mqa-operations-v5"
PLAN = BASE/"plan.json"
CORPUS = BASE/"training.jsonl"
V4 = intent_train.BASE
V3 = event_train.BASE
V4_DECISION = "c31ca5856d54cbd4e35f3d3dd70302ae146806f154a4499c2a488d6ab7446522"
PEAK, FLOOR = .00020, .000020
STEPS = operation_data.SAMPLES // 64
RULE = ("Compare final checkpoints to v4 only. Require at least as many exact responses on each "
        "known set, no lost validation events or added validation false calls, more correct events "
        "and fewer false calls across the two wording sets, no increase in intent-set false calls, "
        "and all nine book-club probes correct. Report v3 calendar parity separately. "
        "Score the fresh set only after freezing the decision and do not tune on it.")


def parent(seed):
    require(seed in SEEDS, "unexpected seed")
    return V4/f"seed-{seed}"/"model.pt"


def controls():
    require(sha(V4/"selection.json") == V4_DECISION, "changed v4 decision")
    v4 = read(V4/"selection.json")
    require(v4["manifest"] == sha(intent_train.PLAN) and
            v4["weights"] == {str(s):sha(parent(s)) for s in SEEDS} and
            v4["parents"] == {str(s):sha(V3/f"seed-{s}/model.pt") for s in SEEDS}, "wrong ancestors")
    return v4["weights"]


def implementation():
    return dict(training=event_train.implementation(), runner=sha(Path(__file__)),
                operations=sha(Path(operation_data.__file__)), prior=sha(intent_train.PLAN))


def _runner():
    """Reuse the exact local optimizer, recovery, export checks and receipts in isolation."""
    spec = spec_from_file_location(f"{__package__}._v5_training", event_train.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BASE, module.PLAN, module.CORPUS = BASE, PLAN, CORPUS
    module.PEAK, module.FLOOR, module.STEPS = PEAK, FLOOR, STEPS
    module.control, module.controls = parent, controls
    module.implementation, module.RULE = implementation, RULE
    return module


runner = _runner()


def prepare():
    v4 = controls()
    for seed in SEEDS:
        require(intent_train.verify(seed)["weights"] == v4[str(seed)], "control receipt failed")
    samples = operation_data.corpus()
    tok = tokenizer()
    data = {r["id"]: record(tok,r) for r in samples}
    require(len(data)==len(samples)==STEPS*64, "duplicate training ID")
    labels = {}
    for g in samples:
        require(labels.setdefault(g["prompt"].casefold(),g["target"]) == g["target"],
                "conflicting training labels")
    freeze(CORPUS,b"".join(map(encode,samples)))
    schedules = {}
    for s in SEEDS:
        path = BASE/f"schedule-{s}.json"
        freeze(path,encode(event_train.schedule(s,data)))
        schedules[str(s)] = sha(path)
    cohorts = {k:sha(p) for k,p in operation_data.KNOWN.items()}
    plan = dict(experiment=BASE.name, controls=v4, references=read(V4/"selection.json")["parents"],
                decision=V4_DECISION, source=implementation(), model="mqa", seeds=list(SEEDS),
                corpus=sha(CORPUS), cohorts=cohorts, schedules=schedules, steps=STEPS, batch=64,
                micro=8, peak=PEAK, floor=FLOOR, rule=RULE, probes=sha(V3/"preview-checks.json"),
                kinds=dict(Counter(g["kind"] for g in samples)),
                tools=dict(Counter(g["target"]["tool"] for g in samples)),
                inputs=sum(len(x) for x,y in data.values()),
                labels=sum(len(y)-y.count(-100) for x,y in data.values()),
                max_length=max(len(x)+1 for x,y in data.values()),
                optimizer="Fresh AdamW, FP32 MPS, 5% warm-up, cosine decay")
    freeze(PLAN,encode(plan))
    env=BASE/"environment.json"
    if not env.exists():
        atomic(env,dict(start=time.time(),memory=pressure(),hardware=read(REPORT/"doctor.json")))
    print("Plan",sha(PLAN),plan["kinds"],plan["max_length"],flush=True)


def verify(seed):
    meta=runner.verify(seed)
    require(meta["control"]==controls()[str(seed)] and meta["weights"]!=meta["control"]
            and meta["steps"]==STEPS and meta["examples"]==64*STEPS
            and meta["parameters"]==10098944,"wrong training budget or weights")
    return meta


def run(resume):
    if resume:
        prepare()
    for seed in SEEDS:
        path=BASE/f"seed-{seed}"
        if resume:
            def launch():
                with (path/"train.log").open("a") as log:
                    subprocess.run([sys.executable,"-B","-m","pBrain.operation_train","--worker",str(seed)],
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
            freeze(path/"identity.json",encode(runner.identity(seed)))
            print("Fine-tuning v4",seed,flush=True)
            stage(path,"train",runner.FILES,launch,True)
        meta=verify(seed)
        print("Verified",seed,meta["train_s"],meta["weights"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--worker",type=int,choices=SEEDS,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        runner.train(args.worker)
    else:
        BASE.mkdir(exist_ok=True)
        with (BASE/"suite.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.resume)

