"""Paired changes of intent after the separate v3 cancellation preview."""
import argparse
from collections import Counter, defaultdict
import fcntl
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import score
from make_data import normalise
from . import event_train as previous
from .audit import require
from .common import RUNS, atomic, digest, encode, read, sha
from .confirm import SEEDS
from .data import freeze, record, rows, tokenizer
from .pipeline import stage

BASE = RUNS/"mqa-intent-v4"
PLAN = BASE/"plan.json"
CORPUS = BASE/"training.jsonl"
V3 = previous.BASE
STEPS = 320
PEAK = 0.00016
FLOOR = 0.000016
FILES = ("latest.pt", "model.pt", "training.json", "history.jsonl")
RULE = ("Require every seed to beat v2 on validation exact, higher pooled exact on stress, "
        "higher calendar exact on both, zero validation false calls and fewer stress false calls than v2. "
        "Also require all three paired manual calendar previews correct per seed, no more false calls "
        "on stress than v3, and no more than 1.0 point lower pooled exact on either known set than v3. "
        "Use the new 216-request challenge once after selection. Exclude v3 challenge from selection.")


def opposite_pair(rng, target):
    """Keep slots, punctuation, casing and position matched, changing only the requested operation."""
    tool, a = target["tool"], target["args"]
    pick = rng.choice
    no = ["cancel", "remove", "delete", "erase", "drop", "clear", "undo", "cancel", "cancel",
          "check", "look up", "show me", "find", "is there", "do i have"]
    if tool in ("add_event","set_alarm"):
        date = a["day"].title() if rng.random() < .55 else a["day"]
        clock = a["time"]
        when = pick([f"on {date} at {clock}", f"{date} {clock}", f"{date} at {clock}",
                     f"at {clock} on {date}", f"for {date} at {clock}", f"{clock} {date}"])
        no += ["move", "postpone", "reschedule", "shift", "change the time of", "when is",
               "call off", "get rid of", "cancel my", "take out", "is there still"]
        if tool == "add_event":
            title = a["title"]
            yes = pick(["schedule", "add", "book", "arrange", "log", "create", "schedule",
                        "schedule", "reserve", "set up", "put in", "record"])
            noun = pick([title, title, title, title, "my "+title, "the "+title+" event",
                         title+" in my diary", "an event for "+title, title+" on my calendar"])
        else:
            yes = pick(["set", "add", "schedule", "create", "make"])
            noun = pick(["an alarm","my alarm","the alarm","a wake up alarm"])
        body = pick(["{} "+noun+" "+when, "{} "+noun+" "+when, when+", {} "+noun,
                     "{} "+when+" "+noun, "{} "+noun+", "+when])
    elif tool == "add_item":
        yes = pick(["add","list","put","get","buy"])
        body = "{} "+str(a["quantity"])+" "+a["item"]+pick([" on my grocery list"," for groceries",""])
        no += ["take off", "cross out", "order", "do not buy"]
    else:
        yes = pick(["set","start","run","give me"])
        body = pick(["{} a timer for "+str(a["minutes"])+" minutes",
                     "{} a "+str(a["minutes"])+" minute countdown"])
        no += ["pause","stop","restart","disable","interrupt","how much is left on"]
    bad = pick(no + ["don't "+yes, "do not "+yes, "never "+yes, "please don't "+yes])
    start = pick(["", "", "", "", "", "please ", "could you ", "can you ", "kindly ", "now "])
    end = pick(["", "", ".", ".", " please", "?", ", thanks", "!"])
    cap = rng.random() < .55
    def render(command):
        s = start + body.format(command) + end
        return s[0].upper()+s[1:] if cap else s
    return render(yes), render(bad)


def corpus():
    rng = random.Random("pBrain/intent-v4")
    data, groups = [], defaultdict(list)
    # Reject whole pairs that collide with known evaluation or manual probe texts.
    references = rows("val") + score.load(previous.STRESS) + read(V3/"preview-checks.json")
    exclude = {normalise(g["prompt"]) for g in references}
    for g in rows("train"):
        groups[g["target"]["tool"]].append(g)
    require(sha(previous.CORPUS)==read(previous.PLAN)["corpus"], "v3 corpus changed")
    for g in rng.sample(score.load(previous.CORPUS),8192):
        data.append(dict(g, id=f"replay-{g['id']}", kind="replay"))
    for tool,n in (("add_event",4096),("set_alarm",1024),("add_item",512),("set_timer",512)):
        for i in range(n):
            while True:
                g = rng.choice(groups[tool])
                a,b = opposite_pair(rng,g["target"])
                if normalise(a) not in exclude and normalise(b) not in exclude:
                    break
            for kind, text, target in (("create",a,g["target"]),
                                        ("decline",b,dict(tool="unsupported",args={}))):
                data.append(dict(id=f"{tool}-{i}-{kind}", kind=kind, source_id=g["id"],
                                 prompt=text, target=target))
    return data


def sources():
    return dict(code=sha(Path(__file__)), base=previous.implementation())


def prepare():
    require(sha(V3/"selection.json")=="54da2670331a3603300acc73db25d75d746dc686284f7ee3514cbe4b55af65a4",
            "v3 choice changed")
    parents = {str(s):previous.verify(s)["weights"] for s in SEEDS}
    require(read(V3/"selection.json")["weights"]==parents, "wrong parent")
    samples = corpus()
    gold = rows("val")+score.load(previous.STRESS)+read(V3/"preview-checks.json")
    seen = {normalise(g["prompt"]) for g in gold}
    require(not any(normalise(g["prompt"]) in seen for g in samples), "evaluation text collision")
    tok = tokenizer()
    records = {g["id"]:record(tok,g) for g in samples}
    require(len(records)==len(samples)==64*STEPS and all(score.valid(g["target"]) for g in samples),
            "wrong training data")
    freeze(CORPUS,b"".join(map(encode,samples)))
    schedules = {}
    for seed in SEEDS:
        p=BASE/f"schedule-{seed}.json"
        freeze(p,encode(previous.schedule(seed,records)))
        schedules[str(seed)]=sha(p)
    plan = dict(controls=previous.controls(), parents=parents, sources=sources(), corpus=sha(CORPUS),
                schedules=schedules, steps=STEPS, batch=64, micro=8, peak=PEAK, floor=FLOOR, rule=RULE,
                v3=sha(V3/"selection.json"), preview=sha(V3/"preview-checks.json"), seeds=list(SEEDS),
                kinds=dict(Counter(r["kind"] for r in samples)), model="mqa")
    freeze(PLAN,encode(plan))
    print("Training plan",sha(PLAN),plan["kinds"],flush=True)


def identity(seed):
    plan=read(PLAN)
    require(plan["controls"]==previous.controls() and plan["sources"]==sources()
            and plan["parents"][str(seed)]==sha(V3/f"seed-{seed}"/"model.pt")
            and plan["schedules"][str(seed)]==sha(BASE/f"schedule-{seed}.json")
            and plan["corpus"]==sha(CORPUS) and plan["rule"]==RULE, "intent plan changed")
    return dict(device="mps", debug=False, batch=64, model="mqa", seed=seed, source=plan["sources"],
                peak=PEAK, floor=FLOOR, usable=tokenizer().get_vocab_size(), steps=STEPS,
                manifest=sha(PLAN), control=plan["controls"][str(seed)], parent=plan["parents"][str(seed)])


def train(seed):
    import torch
    from .stack import build
    from .train import load, lr, optimizer, rng, run_steps, save, seed_all

    path = BASE/f"seed-{seed}"
    info = identity(seed)
    require(info==read(path/"identity.json") and torch.backends.mps.is_available()
            and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]=="0","invalid worker")
    tok = tokenizer()
    records = {g["id"]:record(tok,g) for g in score.load(CORPUS)}
    schedule = read(BASE/f"schedule-{seed}.json")
    require(schedule == previous.schedule(seed,records), "unexpected training schedule")
    latest = path/"latest.pt"
    if not latest.exists():
        seed_all(seed)
        model=build("mqa")
        model.load_state_dict(load(V3/f"seed-{seed}"/"model.pt"))
        model.to("mps")
        opt=optimizer(model)
        save(latest,dict(identity=info,step=0,next=0,logs=[],model=model.state_dict(),
                         optimizer=opt.state_dict(),rng=rng("mps"),elapsed_s=0.,
                         schedule=dict(total=STEPS,step=0,lr=0.)))
        del model,opt
    model,logs,_=run_steps(path,info,records,schedule["batches"],schedule["labels"],8,resume=True)
    ck=load(latest)
    require(ck["identity"]==info and ck["step"]==len(logs)==STEPS and ck["next"]==64*STEPS
            and ck["logs"]==logs,"invalid export")
    for i,(obs,batch,n) in enumerate(zip(logs,schedule["batches"],schedule["labels"],strict=True),1):
        require(obs["order"]==digest(encode(batch)) and obs["labels"]==n and obs["micro"]==8
                and obs["lr"]==lr(i,STEPS,PEAK,FLOOR) and math.isfinite(obs["norm"])
                and math.isfinite(obs["loss"]), "step audit failed")
    save(path/"model.pt",ck["model"])
    cpu=build("mqa").eval()
    cpu.load_state_dict(load(path/"model.pt"))
    with torch.inference_mode():
        ids=torch.tensor([next(iter(records.values()))[0][:10]])
        z=cpu(ids)[:,-1]
        ref=model.eval()(ids.to("mps"))[:,-1].cpu()
        cached,_=cpu.prefill(ids)
        torch.testing.assert_close(z,ref,atol=2e-4,rtol=1e-3)
        torch.testing.assert_close(z,cached,atol=1e-5,rtol=1e-4)
    atomic(path/"history.jsonl",b"".join(map(encode,logs)))
    atomic(path/"training.json",dict(**info,weights=sha(path/"model.pt"),checkpoint=sha(latest),
           examples=ck["next"],train_s=ck["elapsed_s"],labels=sum(schedule["labels"]),
           inputs=sum(r["inputs"] for r in logs),export_error=(ref-z).abs().max().item(),
           cache_error=(cached-z).abs().max().item()))


def verify(seed):
    path=BASE/f"seed-{seed}"
    info=identity(seed)
    r=read(path/"train.receipt.json")
    meta=read(path/"training.json")
    require(info==read(path/"identity.json") and all(meta[k]==v for k,v in info.items()) and
            r["status"]=="passed" and r["files"]=={f:sha(path/f) for f in FILES} and
            meta["weights"]==sha(path/"model.pt") and meta["checkpoint"]==sha(path/"latest.pt"),
            "failed training verification")
    return meta


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--worker",type=int,choices=SEEDS,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        train(args.worker)
    else:
        BASE.mkdir(exist_ok=True)
        with (BASE/"suite.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.resume:
                prepare()
            for seed in SEEDS:
                path=BASE/f"seed-{seed}"
                if args.resume:
                    def launch():
                        with (path/"train.log").open("a") as log:
                            subprocess.run([sys.executable,"-B","-m","pBrain.intent_train","--worker",str(seed)],
                                           stdout=log,stderr=subprocess.STDOUT,check=True)
                    freeze(path/"identity.json",encode(identity(seed)))
                    stage(path,"train",FILES,launch,True)
                print("Verified",seed,verify(seed)["train_s"],flush=True)

