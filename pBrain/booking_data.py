"""Replay v2, retain matched edit contrasts and widen the range of positive booking requests."""
from collections import defaultdict
import random

import score
from make_data import normalise
from . import edit_data as first
from .audit import require
from .data import rows
from .edit_train import CORPUS as CONTRASTS
from .instruction_data import reserved, tokenizer

REPLAY, NEW = 16384, 4096
PAIRS = {k:n//2 for k,n in first.PAIRS.items()}
SIZE = REPLAY+NEW+2*sum(PAIRS.values())


def booking(rng, args):
    """A new request can specify the operation after the details or ask indirectly."""
    pick = rng.choice
    x,d,t = (args[k] for k in ("title","day","time"))
    if rng.random()<.8:
        d=d.title()
    cal=pick(["my diary","my schedule","the calendar","my calendar","my planner","the agenda"])
    at=pick([f"{d} at {t}",f"on {d} at {t}",f"{d}, {t}",f"{t} on {d}",f"at {t} on {d}"])
    body=pick([f"{x} {at}",f"{x}, {at}",f"{x} on {d}, starting at {t}",
               f"{d}'s {t} {x}",f"{x} {d} at {t}",f"{x} at {t} on {d}"])
    put=pick([f"add it to {cal}",f"can you put it on {cal}",f"schedule that",f"put that down",
              f"put it in {cal}",f"get that in {cal}",f"create a calendar entry",f"pencil that in",
              f"make a note in {cal}",f"add this to {cal}",f"enter that in {cal}",f"book it for me"])
    opener=pick(["i've got ","i have ","there's ","i'm going to ","i'll be at ","my ","",""])
    verb=pick(["schedule","enter","add","set up","book","plan","write down","put in","pencil in"])
    text=pick([
        f"{opener}{body}. {put.capitalize()}", f"{opener}{body}. {put.capitalize()}",
        f"{opener}{body}, {put}", f"{opener}{body} — {put}",f"{opener}{body}. please {put}",
        f"{at}. please put {x} down for that slot",f"{d} at {t} is when i have {x}. {put}",
        f"{x} is on {d} and starts at {t}. {put}",f"my {x} starts at {t} on {d}. {put}",
        f"there's a slot needed for {x} {at}. {put}", f"i'm doing {body}. {put.capitalize()}",
        f"{d}'s schedule needs {x} at {t}. {put.capitalize()}",f"fill the {d} slot at {t} with {x}",
        f"could you fill the {t} slot on {d} with {x}",f"can we get {x} booked {at}",
        f"could we get {x} scheduled {at}",f"can i have {body} booked please",
        f"would you mind booking {body}",f"would you mind scheduling {body} for me",
        f"i'd be grateful if you could {verb} {body}",f"do you mind putting {body} on {cal}",
        f"i'd appreciate it if you could {verb} {body}",f"please go ahead and {verb} {body}",
        f"could we {verb} {body}",f"would you {verb} {body} when you get a moment",
        f"i'd like the {x} slot {at} booked", f"i need you to get {body} booked for me",
        f"put {x} in {cal} for {d}, start time {t}",f"make an entry for {x} on {d} starting at {t}",
        f"add {x} to my events for {d}. it starts at {t}",f"enter {x} under {d} starting at {t}",
        f"add {x} to the list of events on {d} at {t}",f"add {body} to the calendar as a new event",
        f"make a new entry for {body} in {cal}",f"make a note on {cal} that i have {body}",
        f"please make space in {cal} {at} for {x}",f"please save the {t} slot {d} for {x}",
        f"i have {body}. add it to {cal}", f"new appointment on {d} at {t} for {x}",
        f"put {body} in {cal}, thanks",f"{body} needs a calendar entry",
        f"can you see to it that {body} gets booked",f"{verb} {body} if you would",
        f"could you please {verb} {body}",f"i'll need {body} on {cal}"])
    if rng.random()<.8:
        text=text[:1].upper()+text[1:]
    return text+pick(["",".",".",", please"," for me","?"," please",", thanks"])


def corpus(challenge):
    rng=random.Random("pBrain/booking-preservation/v3b")
    deny=reserved() | {normalise(g["prompt"]) for g in challenge}
    deny.update(normalise(g["prompt"]) for g in score.load(first.PRIOR_TEST))
    old=score.load(first.V2)
    groups=defaultdict(list)
    for row in score.load(CONTRASTS):
        if row.get("pair"):
            groups[row["pair"].split("-")[0]].append(row)
    samples=[]
    def add(row,kind):
        samples.append(dict(row,id=f"v3b-{len(samples):05d}",kind=kind))
    for row in rng.sample(old,REPLAY):
        add(row,"replay")
    for key,count in PAIRS.items():
        group=groups[key]
        require(len(group)==4*count,"unexpected paired source")
        for i in rng.sample(range(len(group)//2),count):
            a,b=group[i*2:i*2+2]
            require(a["kind"]=="create" and b["kind"]==key and a["pair"]==b["pair"],"unpaired source")
            add(a,a["kind"])
            add(b,b["kind"])
    events=[row for row in rows("train") if row["target"]["tool"]=="add_event"]
    seen={normalise(r["prompt"]) for r in samples}
    require(len(seen)==len(samples) and seen.isdisjoint(deny),"duplicate or reserved replay")
    excluded=deny|seen|{normalise(x["prompt"]) for f in (first.V1,first.V2,CONTRASTS) for x in score.load(f)}
    for _ in range(NEW*5):
        g=rng.choice(events)
        p=booking(rng,g["target"]["args"])
        key=normalise(p)
        if key in excluded:
            continue
        require(score.valid(g["target"]) and all(str(v) in p.casefold() for v in g["target"]["args"].values()),
                "invalid positive")
        add(dict(source_id=g["id"],prompt=p,target=g["target"]),"indirect")
        excluded.add(key)
        if len(samples)==SIZE:
            return samples
    raise ValueError("incomplete mixture")

