"""Instruction mixture from frozen training data and novel contrast pairs.

Evaluation requests are used solely for exclusion by normalized input text.
"""
from collections import Counter, defaultdict
from pathlib import Path
import random

import score
from make_data import normalise
from tokenizers import Tokenizer

from .audit import require
from .common import DATA, RUNS, read, sha
from .data import rows
from .instruction_holdout import CHALLENGE, KNOWN, PROBES, REPLAY, TOKEN
from .operation_data import calendar, initial
from .pretrain_data import validate_tokenizer

SIZE = 163840
DENY = dict(tool="unsupported",args={})
CLARIFY = dict(tool="clarify",args={})


def tokenizer():
    tok = Tokenizer.from_file(str(TOKEN))
    validate_tokenizer(tok)
    return tok


def reserved():
    blocked={normalise(r["prompt"]) for path in (*KNOWN.values(),CHALLENGE,PROBES.parent/"challenge.jsonl")
             for r in score.load(path)}
    return blocked | {normalise(g["prompt"]) for g in read(PROBES)}


def inputs():
    source={"commands":sha(DATA/"train.jsonl")}
    require(source["commands"]==read(DATA/"freeze.json")["hashes"]["train.jsonl"],"command training source")
    for key,path in REPLAY.items():
        source[key]=sha(path)
        require(source[key]==read(path.parent/"plan.json")["corpus"], "training replay changed")
    v2 = RUNS/"mqa-accuracy-v2"
    for i in range(3):
        source[f"v2-{i}"]=sha(v2/f"prompts-{i}.json")
        require(source[f"v2-{i}"]==read(v2/"plan.json")["views"][i]["sha256"],"v2 training view")
    return source


def calendar_pair(rng, args, i):
    pick=rng.choice
    d,t,title=args["day"],args["time"],args["title"]
    if rng.random()<.65:
        d=d.title()
    when=pick([f"{d} at {t}",f"on {d} at {t}",f"for {d} at {t}",f"at {t} on {d}",f"{d}, {t}",f"{t} {d}"])
    where=pick(["my calendar","my diary","my schedule","the calendar","my planner"])
    body=pick([f"{title} {when}", f"{title}, {when}", f"{when}, {title}",f"my {title} {when}"])
    if i%3==0:
        return calendar(rng,args,("cancel","modify","query")[(i//3)%3])
    lead=pick(["","","please ","could you ","would you ","can you ","hey, "])
    end=pick([""," please",".","?","!"])
    verb=pick(["book","put","add","fit","pencil","slot","write","schedule","pop"])
    yes=pick([f"{verb} {body} in {where}",f"please save {body}",f"put {body} down for me",
              f"{body}. add that to {where}",f"{body}, can you put that in",f"create an entry for {body}",
              f"block out {when} for {title}",f"let's have {body}, book it",f"i need {body} on {where}",
              f"get {title} into {where} {when}",f"make a note of {body}",f"{title} goes in {where} {when}",
              f"{d}'s {t} {title} should go in {where}", f"can we do {body}, add it to {where}"])
    n=pick([5,10,15,20,30,45,60])
    no=pick([f"does {where} show {body}",f"is {body} still on",f"is {title} on {where} {when}",
             f"did i add {body}",f"is {body} already there", f"am i free for {body}",f"have we got {body}",
             f"have i entered {body} yet", f"was {body} scheduled",f"is {body} confirmed",
             f"take {body} off {where}",f"i don't want {body} any more",f"don't book {body}",
             f"{body} isn't going ahead", f"delete the entry for {body}",f"call off {body}",
             f"change {title} to {t} on {d}",f"shorten {body} by {n} minutes",f"make {body} longer",
             f"can we start {body} {n} minutes later",f"push {body} back {n} minutes",
             f"bring {body} forward",f"finish {body} early",f"{body} should start later",
             f"delay {d}'s {t} {title} by {n} minutes",f"{body} needs to be rescheduled"])
    return tuple(initial(lead+x+end) if rng.random()<.6 else lead+x+end for x in (yes,no))


def contrasts(rng,g):
    pick=rng.choice
    a=g["target"]["args"]
    tool=g["target"]["tool"]
    if tool=="set_timer":
        n=a["minutes"]
        yes=pick([f"alert me after {n} minutes",f"start timing {n} minutes",f"count off {n} minutes",
                  f"give me {n} minutes on a timer",f"let me know when {n} minutes have passed",
                  f"time {n} minutes for me",f"please run a countdown for {n} minutes"])
        no=pick([f"add {n} minutes to the timer",f"extend the timer by {n} minutes",
                 f"snooze my alarm for {n} minutes",f"pause my {n} minute timer",f"restart my {n} minute timer",
                 f"how much is left on the {n} minute countdown", f"stop the timer with {n} minutes left",
                 f"take {n} minutes off the current timer", f"wait another {n} minutes before starting"])
    elif tool=="set_alarm":
        d,t=a["day"],a["time"]
        when=pick([f"{d} at {t}", f"at {t} on {d}", f"{d}, {t}"])
        yes=pick([f"wake me {when}",f"get me up {when}",f"set my wake-up call {when}",
                  f"alarm for {when}",f"i want to wake up {when}",f"make sure i'm awake {when}"])
        no=pick([f"reset my {d} alarm to {t}",f"move my {d} alarm to {t}",f"delete my alarm {when}",
                 f"change the alarm for {d} from {t} to 08:30",f"is there an alarm {when}",
                 f"switch off my alarm {when}",f"reserve a table for two {when}",
                 f"get me a ride {when}",f"what's on my calendar {when}"])
    elif tool=="add_item":
        q,item=a["quantity"],a["item"]
        goods=f"{q} {item}"
        yes=pick([f"note down {goods} for shopping", f"put {goods} on the grocery list",
                  f"add {goods} for my weekly shop", f"i need {goods} on my list", f"get {goods} for me"])
        no=pick([f"cross {goods} off my list",f"delete {goods} from the groceries",f"take {goods} off my list",
                 f"remove {goods} from my grocery list", f"cross out {goods} on the shopping list",
                 f"did i list {goods}",f"place an order for {goods}"])
    else:
        room=a["room"]
        light=tool=="set_light"
        value=str(a["percent"])+"%" if light else str(a["degrees"])+" degrees"
        name=pick(["lights","lighting","brightness"]) if light else pick(["heating","temperature","thermostat"])
        yes=pick([f"set the {room} {name} to {value}",f"make the {name} in the {room} {value}",
                  f"i want {value} for the {room} {name}",f"turn the {room} {name} up to {value}"])
        wrong=pick(["radio","fan","tv","speaker","volume"]) if light else pick(["oven","freezer","fridge","kettle"])
        no=pick([f"is the {room} {name} at {value}",f"what's the {room} {name}",f"set the {room} {wrong} to {value}"])
    lead=pick(["","please ","can you ","would you ","could you ","","just "])
    end=pick([""," please","?","","."])
    return tuple(initial(lead+x+end) if rng.random()<.5 else lead+x+end for x in (yes,no))


def corpus():
    rng=random.Random("pBrain/200m-instruction/v1")
    blocked=reserved()
    source=rows("train")
    by_tool=defaultdict(list)
    for g in source:
        by_tool[g["target"]["tool"]].append(g)
    samples=[]
    labels={}
    def add(row,kind,prompt=None,target=None):
        text=prompt or row["prompt"]
        target=target or row["target"]
        norm=normalise(text)
        if norm in blocked or labels.get(norm,target)!=target:
            return False
        require(score.valid(target) and all(str(v) in text.casefold() for v in target["args"].values()),
                "invalid training row")
        labels[norm]=target
        samples.append(dict(id=f"t{len(samples):06}",source_id=row["id"],kind=kind,prompt=text,target=target))
        return True

    # Mix the original task and training-only alternate views with earlier operation contrasts.
    views=[read(RUNS/f"mqa-accuracy-v2/prompts-{i}.json") for i in range(3)]
    for i,g in enumerate(source):
        add(g,"commands")
        add(g,"varied",views[i%3][g["id"]])
    for name,n in (("mqa-operations-v5",65536),("mqa-recovery-v5-1",16384),("mqa-calendar-v3",12288)):
        group=score.load(REPLAY[name])
        for g in rng.sample(group,n):
            add(g,name)
    def paired(row,kind,yes,no):
        a,b=map(normalise,(yes,no))
        if a==b or a in blocked or b in blocked or a in labels or b in labels:
            return False
        return add(row,kind+"-yes",yes) and add(row,kind+"-no",no,DENY)
    for i in range(5120):
        while True:
            g=rng.choice(by_tool["add_event"])
            if paired(g,"calendar",*calendar_pair(rng,g["target"]["args"],i)):
                break
    for k,n in (("set_timer",1024),("set_alarm",1024),("add_item",768),("set_light",512),("set_heat",512)):
        for i in range(n):
            while True:
                g=rng.choice(by_tool[k])
                if paired(g,k,*contrasts(rng,g)):
                    break
    require(0<SIZE-len(samples)<8192,"unexpected training mix")
    i=0
    while len(samples)<SIZE:
        g=rng.choice(by_tool["add_event"])
        text,_=calendar(rng,g["target"]["args"],"query",omit=i%3)
        if normalise(text) not in labels and add(g,"incomplete",text,CLARIFY):
            i+=1
    return samples

