"""Generate contrastive supervision from train-only slot values and replay prior SFT rows."""
from collections import defaultdict
import random

import score
from make_data import normalise
from .audit import require
from .data import rows
from .instruction_data import CLARIFY, DENY, reserved, tokenizer
from .instruction_holdout import CORPUS as REPLAY

SIZE = 65_536
OTHER = {"set_light":1408, "set_heat":896, "add_item":1152, "set_alarm":896, "set_timer":768}


def wrap(rng, phrase):
    lead = rng.choice(["", "", "", "please ", "can you ", "could you ", "hey, ", "would you "])
    if phrase.startswith(("i ", "i'", "my ", "we ", "can ", "is ", "am ", "does ", "has ", "there ", "did ", "have ")):
        lead = rng.choice(["", "", "hey, "])
    text = lead + phrase + rng.choice(["", ".", " please", ", please.", "?", ", thanks", " for me"])
    return text[:1].upper()+text[1:] if rng.random() < .7 else text


def calendar(rng, args, op, omit=None):
    """Use the same creation frame for complete and incomplete event requests."""
    pick = rng.choice
    title, day, time = (args[k] for k in ("title","day","time"))
    if rng.random() < .72:
        day = day.title()
    diary = pick(["my calendar", "the calendar", "my diary", "my planner", "my schedule", "the agenda"])
    frame = pick([
        "book in {x} {wh}", "please get {x} booked {wh}", "i'd like {x} added to "+diary+" {wh}",
        "there should be an entry for {x} {wh} in "+diary, "i want {x} put on "+diary+" {wh}",
        "make {wh} a slot for {x}", "block off {wh} for {x}", "mark {wh} as busy for {x}",
        "set aside {wh} for {x}", "i have {x} {wh}, put that in "+diary,
        "{x} {wh} needs adding to "+diary, "get {x} into "+diary+" {wh}",
        "i need {x} booked {wh}", "{wh} is for {x}, make an entry",
        "new event: {x}, {wh}", "create a new appointment {wh} called {x}",
        "i'd like to get {x} on the books {wh}", "schedule a slot {wh} for {x}",
        "give {x} a spot {wh} in "+diary, "can i get {x} booked in {wh}",
        "put me in for {x} {wh}", "my {x} {wh} needs a calendar slot",
        "add this to "+diary+": {wh}, {x}", "save me a spot for {x} {wh}",
        "make a booking for {x} {wh}", "i'd like to see {x} on "+diary+" {wh}",
        "i forgot to add {x} {wh}, put it in now", "hold {wh} for {x} on "+diary,
        "write {x} into "+diary+" {wh}", "new calendar entry {wh} for {x}",
        "mark down {wh} for {x}", "set a date for {x} {wh}",
        "make sure {x} goes on "+diary+" {wh}", "{x} {wh}, can we get that added",
        "can we pencil me in for {x} {wh}", "i want an entry for {x} {wh}",
        "i'm going to {x} {wh}, schedule it", "enter {x} {wh} when you have a moment",
        "put {x} on {d}'s agenda at {t}", "{d}'s {t} {x} needs an entry",
        "schedule {x} for {d} at {t}", "make sure {x} is in {d}'s diary at {t}"])
    when = pick([f"on {day} at {time}",f"{day} at {time}",f"for {day} at {time}",
                 f"at {time} on {day}",f"{day}, {time}",f"{time} {day}"])
    def render(missing):
        x = title if missing != "title" else pick(["an event","something","a new appointment","a meeting"])
        wh = {"day":f"at {time}", "time":f"on {day}"}.get(missing,when)
        if missing and "{d}" in frame:
            return f"add {x} to {diary} {wh}"
        return frame.format(x=x,wh=wh,d=day,t=time)
    body = pick([f"{title} {when}",f"my {title} {when}",f"the {time} {title} on {day}",
                 f"{day}'s {time} {title}",f"{title}, {day} at {time}"])
    negative = pick({
        "cancel":[f"{v} {body}" for v in ("cancel","scrub","delete","drop","scratch out","erase",
            "strike off","remove","call off","cross out","clear","get rid of","take out","unschedule",
            "cancel my booking for","withdraw me from","don't book","undo the entry for")] + [
            f"take {body} out of {diary}",f"take {body} off {diary}",f"remove {body} from {diary}",
            f"i need {body} taken out of {diary}",f"i want {body} removed", f"leave {body} off {diary}",
            f"i won't be going to {body}, delete it", f"free up {when} by cancelling {title}",
            f"{body} has been called off, remove it",f"{body} is off, clear that entry",
            f"{body} no longer needs to be in {diary}",f"{body} isn't happening after all",
            f"i can't make {body}, please cancel", f"i don't need {body} on {diary} anymore",
            f"{body} should come off {diary}",f"unbook {body}",f"i need you to cancel {body}",
            f"forget about {body} and delete it",f"get {body} off the books",f"please don't add {body}"],
        "query":[f"is {body} on {diary}",f"am i booked in for {body}",f"am i scheduled for {body}",
            f"is {title} scheduled {when}",f"am i down for {body}",f"what's happening with {body}",
            f"have we scheduled {body}",f"is {body} still happening",f"did i book {body}",
            f"has {body} been put in {diary}",f"do i have {body} booked",f"am i free for {body}",
            f"who is coming to {body}",f"what room is {body} in",f"show the details of {body}",
            f"check whether {body} is already in {diary}",f"can you confirm {body} is booked"],
        "modify":[f"set the finish time for {title} on {day} to {time}", f"edit {body}",
            f"mark {body} private",f"change the details of {body}",f"make {body} longer",
            f"i want {body} moved",f"rename {body} to sport",f"switch {body} to another day",
            f"move the start of {title} on {day} to {time}",f"update the title of {body}",
            f"make {body} fifteen minutes earlier",f"move {title} to {day} at {time}",
            f"shift {body} to the following week",f"change the venue for {body}",
            f"reschedule {title} for {day} at {time}",f"delay {body} by half an hour"]}[op])
    return (wrap(rng,render(None)),wrap(rng,negative),wrap(rng,render(omit)) if omit else None)


def action(rng, tool, a, i):
    """Produce a fully specified command, a missing slot and a related unsupported operation."""
    pick = rng.choice
    if tool in ("set_light","set_heat"):
        room = a["room"]
        light = tool == "set_light"
        name = pick(["lights","brightness","lighting","light level"] if light
                    else ["temperature","thermostat","heating","heat"])
        value = (str(a["percent"])+pick(["%"," percent"]) if light else
                 str(a["degrees"])+pick([" degrees"," degrees Celsius","°C"]))
        verb = pick(["make","use","set","put","adjust","turn","bring","get"])
        frame = pick(["{verb} the {room} {name} to {v}", "{verb} {v} for the {name} {where}",
                      "i want the {name} {where} at {v}", "can we have the {where2}{name} at {v}",
                      "{verb} the {name} {where} down to {v}", "set it to {v} {where}",
                      "i need {v} {name} {where}", "make it {v} {where}"])
        def render(r):
            return " ".join(frame.format(verb=verb,room=r,where="in the "+r if r else "",
                                         where2=r+" " if r else "",name=name,v=value).split())
        yes = render(room)
        no = render("") if i%4 else pick([f"adjust the {room} {name}",f"set the {name} in the {room}",
                                           f"can we change the {room} {name}"])
        if i%7==1:
            yes,no = f"use {value} {name} in the {room}",f"use {value} {name}"
        wrong = pick([f"is {room} {name} at {value}",f"check the {name} in the {room}",
                      f"when was the {room} {name} set to {value}"])
    elif tool=="set_alarm":
        d,t=a["day"],a["time"]
        if rng.random()<.6:
            d=d.title()
        verb=pick(["set my alarm","i need a wake-up call","wake me up","get me up","set an alarm",
                   "i want an alarm","have my alarm go off","make sure i'm awake","arrange a wake-up alarm"])
        yes=verb+pick([f" on {d} at {t}",f" at {t} on {d}",f" {d}, {t}"])
        no=verb+pick([f" for {d}",f" on {d} morning",f" at {t}",f" for {t}"])
        wrong=pick([f"turn up my {d} alarm at {t}",f"cancel the alarm for {d} at {t}",
                    f"move my alarm on {d} to {t}",f"make the {d} alarm at {t} louder",
                    f"change the alarm on {d} from {t} to 11:00",f"delete my {d} {t} alarm"])
    elif tool=="add_item":
        q,item=a["quantity"],a["item"]
        name=pick(["grocery list","shopping list","list of things to buy","list","weekly shop"])
        v=pick(["add","put","write","include","i want","i need","list","make a note of"])
        yes=f"{v} {q} {item} on my {name}"
        no=pick([f"{v} {item} on my {name}",f"{v} {q} items on my {name}",
                 f"{v} a quantity of {q} on the {name}",f"{v} some {item} on the {name}"])
        wrong=pick([f"mark {q} {item} as bought",f"remove {q} {item} from my {name}",
                    f"order {q} {item} online",f"cross out the {q} {item} on my {name}"])
    else:
        n=a["minutes"]
        task=pick(["pasta","dinner","break","eggs","tea","pizza","workout","laundry","baking","coffee"])
        v=pick(["start","set","i want","i need","get","put on","give me","run"])
        name=pick(["timer","countdown","kitchen timer"])
        yes=f"{v} a {n} minute {name} for my {task}"
        no=f"{v} a {name} for my {task}"
        wrong=pick([f"stop my {n} minute timer",f"add {n} minutes to my timer",
                    f"resume my {n} minute countdown",f"pause my {n} minute timer"])
    return tuple(wrap(rng,t) for t in (yes,no,wrong))


def corpus(challenge):
    rng = random.Random("pBrain/contrastive-intent/v2")
    blocked = reserved() | {normalise(r["prompt"]) for r in challenge}
    by_tool = defaultdict(list)
    for r in rows("train"):
        by_tool[r["target"]["tool"]].append(r)
    prior = {}
    seen = set()
    samples = []

    def add_group(parts, source_id):
        keys = {normalise(p) for _,p,_ in parts}
        if len(keys)!=len(parts) or not keys.isdisjoint(blocked) or not keys.isdisjoint(seen):
            return False
        if any(prior.get(normalise(p),t)!=t for _,p,t in parts):
            return False
        for kind, prompt, target in parts:
            require(score.valid(target) and all(str(v) in prompt.casefold() for v in target["args"].values()),
                    "invalid train arguments")
            samples.append(dict(id=f"repair-{len(samples):05}",source_id=source_id,kind=kind,
                                prompt=prompt,target=target))
        seen.update(keys)
        return True

    replay = score.load(REPLAY)
    prior.update((normalise(r["prompt"]),r["target"]) for r in replay)
    rng.shuffle(replay)
    for r in replay:
        add_group([("replay",r["prompt"],r["target"])],r["id"])
        if len(samples)==32768:
            break
    require(len(samples)==32768, "insufficient replay")
    for i in range(8192):
        op = ("cancel","query","cancel","modify")[i%4]
        omit = ("day","time","title")[(i//2)%3] if (i%4 in (0,3)) else None
        for _ in range(500):
            g = rng.choice(by_tool["add_event"])
            yes,no,partial = calendar(rng,g["target"]["args"],op,omit)
            parts = [("create",yes,g["target"]),(op,no,DENY)]
            if partial:
                parts.append(("missing_"+omit,partial,CLARIFY))
            if add_group(parts,g["id"]):
                break
        else:
            raise ValueError("cannot construct calendar contrasts")
    offset = 0
    for tool,n in OTHER.items():
        for i in range(n):
            for _ in range(500):
                g = rng.choice(by_tool[tool])
                yes,no,wrong = action(rng,tool,g["target"]["args"],i)
                parts = [(tool,yes,g["target"]),("missing_"+tool,no,CLARIFY)]
                if (offset+i)%5 in (2,4):
                    parts.append(("unsupported_"+tool,wrong,DENY))
                if add_group(parts,g["id"]):
                    break
            else:
                raise ValueError(f"cannot construct {tool} contrasts")
        offset += n
    require(len(seen)==len(samples)==SIZE and seen.isdisjoint(blocked),"incorrect or contaminated mixture")
    return samples

