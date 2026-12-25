"""Paired booking and edit training examples drawn from training-only event slots."""
import random

import score
from make_data import normalise
from .audit import require
from .data import rows
from .instruction_data import CLARIFY, DENY, reserved, tokenizer
from .instruction_holdout import CORPUS as V1
from .intent_repair_train import CORPUS as V2
from .intent_repair_holdout import CHALLENGE as PRIOR_TEST

# Each contrast has one legitimate booking with the same event details.
PAIRS = dict(guest=2304, time=1536, duration=1024, place=1024, title=1024,
             details=1536, repeat=768, query=1024, cancel=1024, missing=1024)
REPLAY = 24576
SIZE = REPLAY + 2*sum(PAIRS.values())


def render(rng, a, kind):
    pick = rng.choice
    x,d,t = (a[k] for k in ("title","day","time"))
    if rng.random()<.75:
        d = d.title()
    when = pick([f"on {d} at {t}",f"{d} at {t}",f"{d}, {t}",f"at {t} on {d}",
                 f"for {d} at {t}",f"{t} {d}",f"this {d} at {t}"])
    event = pick([f"{x} {when}",f"my {x} {when}",f"the {x} {when}",f"{d}'s {t} {x}",
                  f"the {x} slot {when}",f"{x}, {when}",f"{x} at {t} on {d}"])
    cal = pick(["my calendar","my diary","the calendar","my schedule","my planner","the agenda"])
    person = pick("Sam Mo Bea Riley Alex John Priya Casey Anna Tom Jamie Maya Ali Kim Max Jo Kai Taylor".split())
    place = pick(["room A","the main hall","the office","the cafe","the library","the studio","home"])
    length = pick([5,10,15,20,30,45,60])
    other = pick([u for u in ["09:15","11:30","14:00","17:15","18:30","20:00"] if u!=t])
    new = pick(["add","put in","book","schedule","set up","pencil in","write down","log","record","arrange"])
    yes = pick([
        f"{new} {event}", f"please {new} {event} for me",f"i want {event} in {cal}",
        f"add {event} to {cal}", f"please add {event}",f"put {event} on {cal}",
        f"i have {event}. can you put it in {cal}",f"{event} needs putting in {cal}",
        f"{event}. add this as a new entry",f"{event}, can you schedule that",
        f"can we schedule {event}",f"could we book {event}",f"i'd like {event} booked",
        f"i have {event}, please record it",f"i need a new calendar entry for {event}",
        f"book the {x} slot {when}",f"i'd like the {x} slot {when} booked please",
        f"i have {x} {when}. add it to {cal}",f"i've got {event}, get it on {cal}",
        f"i need {event} on the books",f"i need to book {event}",f"make time {when} for {x}",
        f"create a calendar entry for {event}", f"please make an entry for {event}",
        f"put down {event} in {cal}", f"block {when} for {x} in {cal}",
        f"book me in for {event}",f"schedule {event} when you get a moment",
        f"{when}, {x}. put that in {cal}", f"get {event} into {cal}",
        f"make a new booking for {event}", f"mark {event} in {cal}",
        f"enter {event} into {cal}", f"add a slot for {event}",
        f"for {event}, make a new entry",f"for {event}, put it in {cal}",
        f"{event} should go on {cal}",f"i'd like a booking for {event}",
        f"add a new event {when} called {x}",f"new appointment in {cal}: {x} {when}",
        f"please add {x} to {d}'s schedule at {t}", f"please schedule {x} {when}",
        f"i need an entry {when} titled {x}", f"new event {when} named {x}"])
    # Mix the same syntactic positions and verbs across labels. Only the intended
    # operation or its object changes in the most closely matched examples.
    if kind=="guest":
        group = pick(["guest list","list of attendees","invite list","participant list","invitation"])
        edit = pick([f"add {person} to the {group}",f"put {person} on the {group}",
                     f"invite {person}",f"include {person} as a guest",f"remove {person}",
                     f"send {person} an invite",f"add a guest",f"change who is invited",
                     f"take {person} off the {group}",f"update the {group}",f"add another attendee"])
        no = pick([f"{edit} for {event}",f"for {event}, {edit}",f"{event}, {edit}",
                   f"add {person} to {event}",f"invite {person} to {event}",
                   f"add {person} as a participant in {event}",f"send {person} the invitation for {event}",
                   f"i need {person} added to {event}",f"put {person} on the {group} for {event}",
                   f"add {person} to the {group} for {event}",f"can {person} join {event} as a guest"])
        if rng.random()<.25:
            yes,no = f"add {event} to {cal}",f"add {person} to {event}"
    elif kind=="time":
        op = pick(["move","reschedule","shift","postpone","bring forward","delay","rebook"])
        no = pick([f"{op} {event} to {other}",f"{op} {x} to {d} at {t}",
                   f"set the start time of {d}'s {x} to {t}",f"change {x} on {d} to {t}",
                   f"can you change the time of {event}",f"edit the start of {event}",
                   f"i need {event} moved",f"move {x} from {other} to {t} on {d}",
                   f"{event} needs to start {length} minutes later", f"update the time for {event}",
                   f"make {event} start at {other} instead",f"{event} needs rescheduling"])
    elif kind=="duration":
        no = pick([f"set the end time of {d}'s {x} to {t}", f"change the duration of {event}",
                   f"give {event} another {length} minutes",f"make {event} last {length} minutes",
                   f"extend {event} by {length} minutes",f"shorten {event} by {length} minutes",
                   f"add {length} minutes to {event}",f"change the finish time for {event}",
                   f"cut {event} short",f"edit {x} on {d} so it ends at {t}"])
    elif kind=="place":
        no = pick([f"change the location of {event} to {place}",f"add a venue to {event}",
                   f"set the room for {event} to {place}",f"update the address for {event}",
                   f"put {place} in the location field of {event}", f"move {event} to {place}",
                   f"for {event}, update the location", f"make {event} online instead",
                   f"{event} is now at {place}, update it",f"add {place} as the venue for {event}"])
    elif kind=="title":
        label = pick(["catch up","weekly session","review","team sync","meetup","session A"])
        no = pick([f"rename {event} to {label}", f"change the title of {event}",
                   f"i want {event} renamed",f"edit the name on {event}",
                   f"{event} should be called {label}. change it",f"retitle {event} as {label}",
                   f"update the title of {event} to {label}",f"call {event} {label} instead",
                   f"change {event} to read {label}",f"for {event}, update the name"])
    elif kind=="details":
        field = pick(["note","reminder","link","description","comment","video link","meeting link",
                      "second alert","file","document","notification","tag","colour","conference link"])
        op = pick([f"add a {field}",f"include a {field}",f"change the {field}",f"update the {field}",
                   "edit the calendar entry","edit the event","change the details","mark it as private",
                   "set it to busy","update the booking","change the colour","make it public","make it private"])
        no = pick([f"{op} for {event}",f"for {event}, {op}", f"{event}. {op}",
                   f"add a {field} to {event}",f"add a {field} to the entry for {event}",
                   f"change the {field} on {event}",f"edit {event} on {cal}",
                   f"i want to update {event}",f"mark {event} as private",
                   f"send me a reminder {length} minutes before {event}",f"attach a {field} to {event}"])
        if rng.random()<.24:
            yes,no = f"for {event}, create the calendar entry",f"for {event}, edit the calendar entry"
    elif kind=="repeat":
        no = pick([f"make {event} repeat weekly", f"change {event} to repeat every week",
                   f"set {event} to recur monthly",f"repeat {event} every other week",
                   f"stop {event} repeating", f"make {event} recurring",f"change the recurrence of {event}",
                   f"add a weekly repeat to {event}", f"change {event} to a one-off"])
    elif kind=="query":
        no = pick([f"am i down for {event}",f"do i have an entry for {event}",
                   f"could you check if i've got {event}",f"is {event} already on {cal}",
                   f"do i have {event} on {cal}",f"see if i'm booked for {event}",
                   f"have i already added {event}",f"already on {cal}: {event}?",
                   f"was {event} put in {cal}", f"look up {event}",f"who is invited to {event}",
                   f"is {event} on the books",f"check whether i have {event}"])
    elif kind=="cancel":
        no = pick([f"i need {x} called off {when}",f"take {event} out of {cal}",
                   f"i want {event} cancelled",f"please don't add {event}",f"{event} has been cancelled",
                   f"scrub {event} from {cal}",f"undo the booking for {event}",f"remove {event}",
                   f"i can't make {event}. delete it",f"get {event} off {cal}",f"cancel {event}"])
    elif kind=="missing":
        no = pick([f"add {x} on {d} to {cal}", f"book {x} at {t}",f"create an entry {when}",
                   f"schedule {x} for {d}",f"i'd like {x} at {t} booked",f"i need an event {when}"])
    else:
        raise ValueError("unexpected contrast")
    start = pick(["","","","please ","can you ","could you ","would you ","hey, "])
    end = pick(["",""," please",", thanks",".","?"," when you get a chance"])
    def style(text):
        lead = "" if text.startswith(("i ","i'","can ","could ","do ","am ","was ","have ","is ")) else start
        s = lead+text+(end if not text.endswith("?") else "")
        return s[:1].upper()+s[1:] if rng.random()<.75 else s
    return style(yes),style(no)


def corpus(challenge):
    rng = random.Random("pBrain/booking-or-edit/v3")
    excluded = reserved() | {normalise(g["prompt"]) for g in score.load(PRIOR_TEST)}
    excluded.update(normalise(g["prompt"]) for g in challenge)
    sources = [g for g in rows("train") if g["target"]["tool"]=="add_event"]
    prior = score.load(V2)
    history = {normalise(g["prompt"]) for path in (V1,V2) for g in score.load(path)}
    output, seen = [], set()

    def append(kind,prompt,target,source,pair=None):
        require(score.valid(target) and all(str(v) in prompt.casefold() for v in target["args"].values()),
                "invalid label")
        out = dict(id=f"v3-{len(output):05d}",source_id=source,kind=kind,prompt=prompt,target=target)
        if pair is not None:
            out["pair"]=pair
        output.append(out)
        seen.add(normalise(prompt))

    for g in rng.sample(prior,REPLAY):
        append("replay",g["prompt"],g["target"],g["id"])
    for kind,n in PAIRS.items():
        for i in range(n):
            for _ in range(200):
                source = rng.choice(sources)
                a = source["target"]["args"]
                yes,no = render(rng,a,kind)
                keys = {normalise(yes),normalise(no)}
                if (len(keys)!=2 or not keys.isdisjoint(history) or not keys.isdisjoint(excluded)
                        or not keys.isdisjoint(seen)):
                    continue
                require(kind=="missing" or all(str(v) in no.casefold() for v in a.values()),
                        "mismatched event")
                pair = f"{kind}-{i}"
                append("create",yes,source["target"],source["id"],pair)
                append(kind,no,CLARIFY if kind=="missing" else DENY,source["id"],pair)
                break
            else:
                raise ValueError(f"could not populate {kind}")
    require(len(output)==len(seen)==SIZE and seen.isdisjoint(excluded),"overlap or incomplete mixture")
    return output

