"""Operation contrasts made only from training slots. No model-side rules or input rewriting."""
from collections import defaultdict
import random
import string

import score
from make_data import normalise
from . import event_data, event_train, intent_train
from .audit import require
from .common import DATA, read, sha
from .data import rows

KNOWN = dict(val=DATA/"val.jsonl", stress=event_train.STRESS,
             intent=intent_train.BASE/"challenge.jsonl")
SAMPLES = 65536
OPERATIONS = ("cancel", "modify", "query")
CREATION = ("add", "schedule", "book", "arrange", "reserve", "save", "register", "put down",
            "make a note of", "record", "note", "calendar", "log", "make time for", "slot in",
            "fit in", "make a booking for", "set up", "enter", "create", "pencil in", "book me for",
            "allow time for", "block time for", "keep a slot for", "put me down for", "plan",
            "set aside time for", "work in", "save a place for", "make room for", "organise")
CANCEL = ("cancel", "delete", "drop", "remove", "clear", "erase", "scrap", "bin", "discard",
          "scratch", "cross out", "wipe", "get rid of", "call off", "forget", "withdraw",
          "take out", "unschedule", "strike out", "undo", "cut", "ditch", "revoke", "cancel")
CHANGE = ("rebook", "reschedule", "amend", "shift", "move", "move up", "move back", "edit",
          "push back", "bring forward", "postpone", "retime", "revise", "adjust", "change",
          "rearrange", "delay", "rename", "update", "change the date of", "move", "modify",
          "change the time of", "extend", "move up the time of", "revise the details of")
QUERY = ("show me", "look up", "check", "confirm", "find", "display", "read back", "tell me about",
         "locate", "verify", "search for", "do i have", "when is", "is there", "what time is",
         "am i due for", "can you see", "is it true i have", "is there already", "did i schedule",
         "what do you know about", "have i got", "am i going to", "do we have", "have we booked")


def initial(text):
    return text[:1].upper()+text[1:]


def calendar(rng, args, kind, omit=None):
    """Build a matched pair, keeping title, time and date in the same order."""
    pick = rng.choice
    date = args["day"]
    if rng.random() < .57:
        date = date.title()
    clock, title = args["time"], args["title"]
    date = pick(["on ", "on ", "this ", "for ", "", "", "next "])+date
    clock = pick(["at ", "at ", "", "", "for ", "starting at ", "from "])+clock
    title = pick(["", "", "", "", "", "my ", "the ", "the event for ", "a session of ",
                  "an appointment for ", "the entry for ", "a slot for "])+title
    parts = [date, clock, title]
    if omit is not None:
        parts[omit] = "" if omit != 2 else pick(["an event", "a new appointment", "something", "a booking"])
    positions = pick([(2,0,1),(2,1,0),(2,0,1),(0,2,1),(0,1,2),(1,2,0),(1,0,2)])
    sep = pick([" "," "," "," ",", "," – "," / "])
    chunks = [parts[i] for i in positions if parts[i]]
    body = sep.join(chunks)
    where = pick(["my calendar","my diary","the schedule","my planner","the agenda","the calendar"])
    yes = pick(CREATION)
    no = pick(dict(cancel=CANCEL, modify=CHANGE, query=QUERY)[kind])
    prefix = pick(["", "", "", "", "please ", "could you ", "can you ", "hey, ", "would you ",
                   "let's ", "i'd like you to ", "will you ", "just ", "i need you to "])
    end = pick(["", "", "", ".", ".", " please", ", please", ", thanks", "?", "!"])
    cap = rng.random() < .58
    def wrap(t):
        s = " ".join((prefix+t+end).split())
        return initial(s) if cap else s
    # Use the same frame for both operations in most pairs. Other pairs vary
    # where the operation is expressed, including after all three details.
    position = rng.randrange(len(chunks))
    frame = pick(["{} "+body, "{} "+body, "{} "+body+" in "+where, "in "+where+", {} "+body,
                  "{} "+body, " ".join(chunks[:position]+["{}"]+chunks[position:]),
                  body+" – {} that", body+", {} it", where+": {} "+body])
    add = frame.format(yes)
    other = frame.format(no)
    if rng.random() < .46:
        add = pick([f"put {body} on {where}", f"add {body} to {where}",
                    f"{body}, please put that in {where}", f"{body} — add it please",
                    f"{body}. make a note in {where}", f"{body}, save it",
                    f"can we do {body} and put it in {where}", f"pop {body} into {where}",
                    f"write {body} into {where}", f"i need {body} in {where}",
                    f"{body} belongs in {where}", f"i'd like {body} added to {where}"])
    if rng.random() < .51:
        if kind == "cancel":
            other = pick([f"take {body} off {where}", f"strike {body} from {where}",
                          f"{body} has been cancelled", f"take {body} out of {where}",
                          f"i want {body} removed",f"clear {body} from {where}",
                          f"{body}, call that off", f"don't {yes} {body}", f"no longer need {body}",
                          f"do not {yes} {body}", f"{body} is off", f"i can't make {body}"])
        elif kind == "modify":
            other = pick([f"{body} needs changing", f"{body}, make it later", f"{body} instead",
                          f"{body}, can we do that earlier", f"{body} needs to be moved",
                          f"can we change {body}", f"{body} has moved", f"make {body} an hour later",
                          f"{body}, push it back", f"change my existing booking to {body}",
                          f"can we switch to {body} instead", f"put {body} back a day"])
        else:
            other = pick([f"is {body} in {where}", f"am i booked in for {body}",
                          f"have i already got {body}", f"{body}, is that right",
                          f"does {where} include {body}", f"is {body} still happening",
                          f"was {body} added to {where}", f"did we agree on {body}",
                          f"is {body} already booked", f"what's in {where} for {body}",
                          f"is it {body}", f"did you put {body} on {where}",
                          f"check whether {body} is there",f"tell me if i have {body}"])
    if omit is not None:
        add = pick([f"make a calendar entry for {body}",f"schedule {body} in {where}",
                    f"add {body} to {where}",f"{body}, create an event",f"book {body}"])
    return wrap(add), wrap(other)


def other_operation(rng, row, role):
    """Balance positive non-calendar commands against omissions and explicit refusals."""
    pick = rng.choice
    tool,a = row["target"]["tool"], row["target"]["args"]
    full, missing, denied = event_data.contrast(rng,tool,a)
    if tool == "add_item":
        q,item = a["quantity"],a["item"]
        goods = f"{q} {item}"
        verb = pick(["add","put","grab","purchase","list","pick up","get me","i need","include",
                     "note down","mark down","write","buy","place","remember to buy","we need"])
        dest = pick(["on my list","to buy","for the kitchen","in my groceries","on the shopping list",
                     "for my weekly shopping","in the cart","for my next grocery run","for shopping"])
        full = pick([f"{verb} {goods} {dest}", f"{verb} {goods} {dest}",
                     f"{dest}, {verb} {goods}",f"{goods} {dest}",f"{verb} {item}, quantity {q}"])
        missing = pick([missing, f"{verb} {q} of them {dest}",f"{verb} {q} {dest}",
                        f"{verb} some {item} {dest}"])
    elif tool == "set_timer":
        n = a["minutes"]
        full = pick([full,full,f"alert me in {n} minutes",f"tell me after {n} minutes",
                     f"ring in {n} minutes",f"remind me in {n} minutes",f"buzz in {n} minutes",
                     f"let me know once {n} minutes pass",f"time {n} minutes please",
                     f"{n} minutes, start counting",f"ping me {n} minutes from now"])
    elif tool == "set_alarm":
        day, when = a["day"],a["time"]
        full = pick([full, full, f"please wake me at {when} this {day}",
                    f"{day}, get me up at {when}", f"i need to be awake by {when} on {day}"])
    elif tool in ("set_light","set_heat"):
        noun = pick(["fan","stereo","speaker","humidifier","television","volume","battery charger"])
        if tool == "set_light":
            value = str(a["percent"])+"%"
            denied = pick([denied,f"change the {a['room']} {noun} to {value}",f"set {noun} at {value}"])
    if role == "missing":
        return event_data.style(rng,missing)
    if role == "denied":
        return event_data.style(rng,denied)
    if rng.random() < .33:
        full = row["prompt"]
    if rng.random() < .55:
        filler = "".join(rng.choices(string.ascii_lowercase,k=rng.randint(3,7)))
        full = pick([f"{filler} {full}", f"{full} {filler}"])
    return event_data.style(rng,full)


def corpus():
    rng = random.Random("pBrain/v5/operation-contrasts")
    grouped = defaultdict(list)
    for g in rows("train"):
        grouped[g["target"]["tool"]].append(g)
    reserved = {normalise(g["prompt"]) for p in KNOWN.values() for g in score.load(p)}
    reserved.update(normalise(g["prompt"]) for g in read(event_train.BASE/"preview-checks.json"))
    data = []
    def add(g,kind,prompt,label):
        require(score.valid(label) and all(str(v) in prompt.lower() for v in label["args"].values()),
                "invalid training target or missing literal argument")
        data.append(dict(id=f"op-{len(data):05}",source_id=g["id"],kind=kind,prompt=prompt,target=label))
    for exp,count in [(event_train,12288),(intent_train,4096)]:
        require(sha(exp.CORPUS)==read(exp.PLAN)["corpus"],"prior training data changed")
        for g in rng.sample(score.load(exp.CORPUS),count):
            require(normalise(g["prompt"]) not in reserved, "prior training collision")
            add(g,"replay",g["prompt"],g["target"])
    for i in range(12288):
        kind = OPERATIONS[i%3]
        while True:
            g = rng.choice(grouped["add_event"])
            yes,no = calendar(rng,g["target"]["args"],kind)
            if not reserved.intersection(map(normalise,(yes,no))):
                break
        add(g,"create",yes,g["target"])
        add(g,kind,no,dict(tool="unsupported",args={}))
    for i in range(4096):
        while True:
            g = rng.choice(grouped["add_event"])
            text,_ = calendar(rng,g["target"]["args"],"query",omit=i%3)
            if normalise(text) not in reserved:
                break
        add(g,"incomplete_event",text,dict(tool="clarify",args={}))
    for tool in ("set_timer","add_item","set_heat","set_light","set_alarm"):
        for i in range(4096):
            role = "missing" if i%8==0 else "denied" if i%8==1 else "action"
            while True:
                g = rng.choice(grouped[tool])
                text = other_operation(rng,g,role)
                if normalise(text) not in reserved:
                    break
            label = g["target"] if role=="action" else dict(tool="clarify" if role=="missing" else "unsupported",args={})
            add(g,role,text,label)
    require(len(data)==SAMPLES, "training budget changed")
    return data

