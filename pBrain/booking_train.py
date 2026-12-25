"""Continue each Instruction v2 checkpoint on paired edits and bookings."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
import subprocess
import sys
import time

import score
from . import instruction_train as engine, intent_repair_train as prior
from . import booking_data as data, edit_holdout as holdout
from . import edit_train as initial
from .audit import require
from .common import DATA, atomic, encode, pressure, read, sha
from .confirm import SEEDS
from .data import freeze, record
from .edit_bench import KNOWN, PARENT_DECISION, CHOICE as FIRST_CHOICE
from .intent_repair_bench import CHOICE as PARENT_CHOICE
from .pipeline import stage

BASE = initial.BASE.with_name("mqa-instruction-v3b")
PLAN = BASE/"plan.json"
CORPUS = BASE/"training.jsonl"
BATCH, MICRO = 64,16
STEPS = data.SIZE//BATCH
PEAK, FLOOR = 0.000055,0.0000055
RULE = initial.RULE


def parent(seed):
    return prior.BASE/f"seed-{seed}/model.pt"


def implementation():
    return dict(prior=initial.implementation(), trainer=sha(Path(__file__)),
                data=sha(Path(data.__file__)), reservation=sha(Path(holdout.__file__)))


def ancestry():
    old, choice = read(prior.PLAN), read(PARENT_CHOICE)
    first, parent_choice = prior.ancestry()
    require(sha(PARENT_CHOICE)==PARENT_DECISION and choice["manifest"]==sha(prior.PLAN)
            and choice["passed"] and choice["selected"]==prior.BASE.name
            and old["source"]==prior.implementation() and choice["controls"]==parent_choice["weights"]
            and sha(prior.CORPUS)==old["corpus"] and sha(engine.TOKEN)==old["tokenizer"]
            and sha(DATA/"train.jsonl")==first["training_sources"]["commands"]
            and sha(engine.holdout.PROBES)==old["probes"], "changed instruction control or data")
    require(all(sha(parent(s))==choice["weights"][str(s)] for s in SEEDS), "changed parent")
    first = read(FIRST_CHOICE)
    require(not first["passed"] and first["manifest"]==sha(initial.PLAN)
            and read(initial.PLAN)["corpus"]==sha(initial.CORPUS)
            and first["controls"]==choice["weights"] and first["rule"]==RULE,
            "wrong first trial or source")
    return old,choice


def identity(seed):
    plan = read(PLAN)
    old, choice = ancestry()
    require(seed in SEEDS and plan["controls"]==choice["weights"] and plan["parent_decision"]==PARENT_DECISION
            and plan["rule"]==RULE and plan["source"]==implementation() and plan["tokenizer"]==old["tokenizer"]
            and plan["reservation"]==sha(holdout.MANIFEST)==sha(BASE/"challenge-manifest.json")
            and plan["challenge"]==sha(holdout.CHALLENGE)==sha(BASE/"challenge.jsonl")
            and plan["first_decision"]==sha(FIRST_CHOICE) and plan["contrasts"]==sha(initial.CORPUS)
            and plan["corpus"]==sha(CORPUS) and plan["schedules"][str(seed)]==sha(BASE/f"schedule-{seed}.json")
            and plan["cohorts"]=={k:sha(p) for k,p in KNOWN.items()}, "changed plan or inputs")
    return dict(model="mqa",experiment=BASE.name,control=plan["controls"][str(seed)],
                source=plan["source"],seed=seed,batch=BATCH,
                steps=STEPS,micro=MICRO,peak=PEAK,floor=FLOOR,usable=4096,device="mps",
                debug=False,manifest=sha(PLAN))


# The original trainer provides a private copy of its audited checkpoint and parity logic.
runner = engine.isolated()
runner.BASE, runner.PLAN, runner.CORPUS = BASE, PLAN, CORPUS
runner.STEPS, runner.BATCH, runner.MICRO = STEPS, BATCH, MICRO
runner.PEAK, runner.FLOOR = PEAK, FLOOR
runner.identity, runner.control = identity, parent


def prepare():
    if PLAN.exists():
        holdout.reserve(check=True)
        for seed in SEEDS:
            identity(seed)
        return
    old, choice = ancestry()
    require(all(prior.verify(s)["weights"]==choice["weights"][str(s)] for s in SEEDS),
            "unverified instruction control")
    receipt = holdout.reserve(check=True)
    require(not (initial.BASE/"bench/challenge").exists(), "fresh evaluation already used")
    for file in (holdout.CHALLENGE,holdout.MANIFEST):
        freeze(BASE/file.name,file.read_bytes())
    print("Reserved", receipt, flush=True)
    rows = data.corpus(score.load(holdout.CHALLENGE))
    tok = data.tokenizer()
    records = {r["id"]:record(tok,r) for r in rows}
    require(len(records)==len(rows)==STEPS*BATCH and tok.get_vocab_size()==4096, "bad corpus")
    freeze(CORPUS,b"".join(map(encode,rows)))
    schedules = {}
    for seed in SEEDS:
        path = BASE/f"schedule-{seed}.json"
        freeze(path,encode(engine.schedule(seed,records)))
        schedules[str(seed)] = sha(path)
    plan = dict(experiment=BASE.name,model="mqa",seeds=list(SEEDS),source=implementation(),
                parent_decision=PARENT_DECISION,controls=choice["weights"],
                pretraining=old["pretraining"],pretrained_weights=old["pretrained_weights"],probes=old["probes"],
                tokenizer=old["tokenizer"],pairs=data.PAIRS,
                first_decision=sha(FIRST_CHOICE),contrasts=sha(initial.CORPUS),
                replay=old["corpus"],corpus=sha(CORPUS),schedules=schedules,challenge=receipt["sha256"],
                reservation=sha(holdout.MANIFEST),cohorts={k:sha(p) for k,p in KNOWN.items()},
                batch=BATCH,micro=MICRO,steps=STEPS,peak=PEAK,floor=FLOOR,rule=RULE,examples=len(rows),
                kinds=Counter(r["kind"] for r in rows),tools=Counter(r["target"]["tool"] for r in rows),
                inputs=sum(len(x) for x,y in records.values()),
                labels=sum(len(y)-y.count(-100) for x,y in records.values()),
                max_length=max(len(x)+1 for x,y in records.values()),
                optimizer="Fresh AdamW, FP32, 5% linear warmup, cosine decay, response and EOS only")
    freeze(PLAN,encode(plan))
    atomic(BASE/"environment.json",dict(start=time.time(),memory=pressure()))
    print("Plan",sha(PLAN),plan["tools"],plan["labels"],plan["max_length"],flush=True)


def verify(seed):
    tr = runner.verify(seed)
    plan = read(PLAN)
    require(tr["control"]==plan["controls"][str(seed)] and tr["parameters"]==10098944
            and tr["weights"] not in plan["controls"].values()
            and tr["steps"]==STEPS and all(tr[k]==plan[k] for k in ("labels","inputs","examples")),
            "incorrect continuation")
    return tr


def run(resume):
    if resume:
        prepare()
    else:
        holdout.reserve(check=True)
    for seed in SEEDS:
        path = BASE/f"seed-{seed}"
        if resume:
            def launch():
                with (path/"train.log").open("a") as log:
                    subprocess.run([sys.executable,"-B","-m","pBrain.booking_train","--worker",str(seed)],
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
            freeze(path/"identity.json",encode(identity(seed)))
            print("Training",seed,flush=True)
            stage(path,"train",runner.FILES,launch,True)
        tr = verify(seed)
        print("Verified",seed,tr["train_s"],tr["weights"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for key in ("prepare","resume","verify"):
        mode.add_argument("--"+key,action="store_true")
    mode.add_argument("--worker",type=int,choices=SEEDS,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        runner.train(args.worker)
    else:
        BASE.mkdir(exist_ok=True)
        with (BASE/"suite.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.prepare:
                prepare()
            else:
                run(args.resume)

