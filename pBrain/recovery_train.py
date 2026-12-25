"""A short, pre-challenge continuation of v5 for informal creation requests."""
import argparse
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import random
import subprocess
import sys
import time

import score
from make_data import normalise
from . import event_train, operation_train as first, operation_select as prior
from .audit import require
from .common import RUNS, atomic, encode, read, sha
from .confirm import SEEDS
from .data import freeze, rows, record, tokenizer
from .operation_data import KNOWN, calendar, initial
from .pipeline import stage

BASE = RUNS/"mqa-recovery-v5-1"
PLAN = BASE/"plan.json"
CORPUS = BASE/"training.jsonl"
MANIFEST = BASE/"challenge-manifest.json"
CHALLENGE = BASE/"challenge.jsonl"
STEPS, PEAK, FLOOR = 256, .000105, .0000105
PARENT_DECISION = "f1315daa9220c11a99a4589594b0792f6face8b98262df84253bf838ddf182f5"
RULE = ("Keep v4 as the primary control. Apply all v5 development gates to v5.1. "
        "Also require more pooled wording and intent event matches than v5, no loss of events "
        "on either, at most one additional false call per set versus v5 and no more than a "
        "one-point drop in exact match per known set versus v5. Otherwise keep v5. "
        "Measure only the winner on the reserved challenge with v4 and v3. No further tuning.")


def informal(rng, args, i):
    pick = rng.choice
    d, t, name = args["day"], args["time"], args["title"]
    if rng.random() < .5:
        d = d.title()
    date = pick([f"on {d} at {t}", f"{d} at {t}", f"at {t} on {d}", f"{d}, {t}", f"{t} {d}", f"{d} {t}"])
    where = pick(["my diary", "the calendar", "my calendar", "my planner", "the diary", "my schedule"])
    verb = pick(["pop", "write", "put", "stick", "squeeze", "slot", "get", "fit", "pencil"])
    suffix = pick([f"add that to {where}", f"{verb} it in {where}", "save that",
                   "book that please", "add it", f"please {verb} that in", f"mark it in {where}"])
    sep = pick([", ", " — ", ". ", " - ", " "])
    if i%8 == 0:
        other = f"{rng.randrange(24):02}:{pick(['00','15','30','45'])}"
        date = f"{d}, {other}"+pick([" - sorry, ", ", I mean ", ", make that ", " actually "])+t
        phrase = name+sep+date+sep+suffix
    elif i%8 < 4:
        phrase = name+sep+date+sep+suffix
    else:
        phrase = pick([f"{verb} {name} in for {date}", f"can we {verb} a {name} in {date}",
                       f"block out {date} for {name}", f"{verb} a {name} into {where} {date}",
                       f"let's do {name} {date}"+sep+suffix, f"i've got {name} {date}"+sep+suffix,
                       f"i'd like a slot in {where} {date} for {name}", f"save me {date} for {name}",
                       f"{date}, let's do {name}"+sep+suffix, f"can we book in {name} {date}",
                       f"make a space on {where} for {name} {date}", f"i need {name} scheduled {date}"])
        phrase = pick(["", "", "please ", "can you ", "could you ", ""])+phrase
    phrase += pick(["", ".", "!", " please", "?", ""])
    return initial(phrase) if rng.random()<.5 else phrase


def corpus():
    rng = random.Random("pBrain/calendar-recovery-1")
    train = defaultdict(list)
    for g in rows("train"):
        train[g["target"]["tool"]].append(g)
    blocked = {normalise(g["prompt"]) for path in (*KNOWN.values(), prior.CHALLENGE)
               for g in score.load(path)}
    blocked.update(normalise(g["prompt"]) for g in read(first.V3/"preview-checks.json"))
    result = []
    def add(kind, g, prompt, target):
        require(normalise(prompt) not in blocked and score.valid(target)
                and all(str(v) in prompt.casefold() for v in target["args"].values()), "invalid example")
        result.append(dict(id=f"rec-{len(result):05}", kind=kind, source_id=g["id"],
                           prompt=prompt, target=target))
    for g in rng.sample(score.load(first.CORPUS), 4096):
        add("replay",g,g["prompt"],g["target"])
    denied = dict(tool="unsupported",args={})
    for i in range(6144):
        while True:
            g = rng.choice(train["add_event"])
            a = g["target"]["args"]
            phrase = informal(rng,a,i)
            if i%2 == 0:
                _,opposite = calendar(rng,a,("query","modify","cancel")[(i//2)%3])
            if normalise(phrase) not in blocked and (i%2 or normalise(opposite) not in blocked):
                break
        add("informal",g,phrase,g["target"])
        if i%2 == 0:
            add("opposite",g,opposite,denied)
    for i in range(1536):
        while True:
            g = rng.choice(train["add_item"])
            a = g["target"]["args"]
            what = f"{a['quantity']} {a['item']}"
            place = rng.choice(["the grocery list", "my list", "the shopping list", "my shopping",
                                "my next grocery run", "my next shop", "our list", "our weekly shop"])
            yes = rng.choice(["list", "put", "buy", "include", "mark down", "get", "add"])
            no = rng.choice(["remove", "delete", "take", "strike", "drop", "cross", "erase"])
            prefix = rng.choice(["", "please ", "", "can you ", "could you "])
            add_text = f"{prefix}{yes} {what} {rng.choice(['on','for','in','to'])} {place}"
            remove_text = f"{prefix}{no} {what} {rng.choice(['from','off'])} {place}"
            if not blocked.intersection(map(normalise,(add_text,remove_text))):
                break
        add("shopping",g,add_text,g["target"])
        add("remove",g,remove_text,denied)
    require(len(result)==STEPS*64, "training budget changed")
    labels = {}
    for g in result:
        require(labels.setdefault(normalise(g["prompt"]),g["target"])==g["target"], "conflicting targets")
    return result

def parent(seed):
    require(seed in SEEDS, "unknown seed")
    return first.BASE/f"seed-{seed}/model.pt"


def source():
    return dict(runner=sha(Path(__file__)), first=first.implementation(),
                first_plan=sha(first.PLAN), parent_choice=sha(prior.CHOICE))


def identity(seed):
    plan = read(PLAN)
    require(plan["source"]==source() and plan["source"]["parent_choice"]==PARENT_DECISION
            and plan["parents"][str(seed)]==sha(parent(seed))
            and plan["controls"]==first.controls() and plan["rule"]==RULE
            and plan["corpus"]==sha(CORPUS)
            and plan["schedules"][str(seed)]==sha(BASE/f"schedule-{seed}.json"),
            "recovery training plan changed")
    return dict(model="mqa", experiment=BASE.name, control=sha(parent(seed)), source=plan["source"],
                seed=seed,batch=64,steps=STEPS,micro=8,peak=PEAK,floor=FLOOR,
                usable=tokenizer().get_vocab_size(),device="mps",debug=False,manifest=sha(PLAN))


runner = first._runner()
runner.BASE, runner.PLAN, runner.CORPUS = BASE, PLAN, CORPUS
runner.STEPS, runner.PEAK, runner.FLOOR = STEPS, PEAK, FLOOR
runner.identity, runner.control = identity, parent


def prepare():
    decision = prior.decision()
    require(sha(prior.CHOICE)==PARENT_DECISION and read(prior.CHOICE)==decision and decision["passed"],
            "unverified intermediate")
    require(PLAN.exists() or not any((p/"bench/challenge").exists() for p in (first.BASE,BASE)),
            "cannot prepare after scoring the challenge")
    gold = corpus()
    tok = tokenizer()
    data = {g["id"]:record(tok,g) for g in gold}
    freeze(CORPUS,b"".join(map(encode,gold)))
    schedules = {}
    for seed in SEEDS:
        path=BASE/f"schedule-{seed}.json"
        freeze(path,encode(event_train.schedule(seed,data)))
        schedules[str(seed)]=sha(path)
    plan=dict(experiment=BASE.name,model="mqa",seeds=list(SEEDS),parents=decision["weights"],
              controls=decision["controls"],references=decision["references"],rule=RULE,source=source(),
              steps=STEPS,peak=PEAK,floor=FLOOR,batch=64,micro=8,corpus=sha(CORPUS),schedules=schedules,
              cohorts=read(first.PLAN)["cohorts"],probes=read(first.PLAN)["probes"],
              kinds=dict(Counter(g["kind"] for g in gold)),
              max_length=max(len(x)+1 for x,y in data.values()),inputs=sum(len(x) for x,y in data.values()),
              labels=sum(len(y)-y.count(-100) for x,y in data.values()))
    freeze(PLAN,encode(plan))
    freeze(CHALLENGE,prior.CHALLENGE.read_bytes())
    freeze(MANIFEST,encode(reservation()))
    if not (BASE/"environment.json").exists():
        atomic(BASE/"environment.json",dict(start=time.time()))
    print("Plan",sha(PLAN),plan["kinds"],plan["max_length"],flush=True)


def reservation():
    prior_receipt = prior.reserve(check=True)
    held = {normalise(g["prompt"]) for g in score.load(CHALLENGE)}
    require(sha(CHALLENGE)==prior_receipt["sha256"] and sha(CORPUS)==read(PLAN)["corpus"]
            and held.isdisjoint(normalise(g["prompt"]) for g in score.load(CORPUS)),
            "overlap or changed challenge")
    return dict(prior_receipt,manifest=sha(PLAN),original=sha(prior.MANIFEST),recovery_overlap=0)


def verify(seed):
    m = runner.verify(seed)
    require(m["steps"]==STEPS and m["parameters"]==10098944 and m["examples"]==STEPS*64
            and m["weights"]!=m["control"]==sha(parent(seed)), "wrong recovery export")
    return m


def run(resume):
    if resume:
        prepare()
    for seed in SEEDS:
        path=BASE/f"seed-{seed}"
        if resume:
            def launch():
                with (path/"train.log").open("a") as log:
                    subprocess.run([sys.executable,"-B","-m","pBrain.recovery_train","--worker",str(seed)],
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
            freeze(path/"identity.json",encode(identity(seed)))
            print("Continuing seed",seed,flush=True)
            stage(path,"train",runner.FILES,launch,True)
        m=verify(seed)
        print("Verified",seed,m["train_s"],m["weights"],flush=True)


if __name__=="__main__":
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

