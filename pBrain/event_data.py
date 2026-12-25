"""Training-only contrast examples for the frozen commands-v1 MQA tokenizer."""
from collections import defaultdict
import random
import re
import string

import score
from .audit import require
from .common import RUNS, read, sha
from .data import rows

CONTROL = RUNS / "mqa-accuracy-v2"
POSITIVE = dict(add_event=12288, set_alarm=4096, set_light=3072,
                set_heat=3072, set_timer=3072, add_item=3072)
REPLAY = 15360
DAYS = re.compile(r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b")


def style(rng, text):
    """Capitalisation, punctuation, wrappers and irrelevant words vary across labels."""
    pick = rng.choice
    words = text.split()
    if rng.random() < .34:
        noise = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 8)))
        words.insert(pick([0, len(words)]), noise)
    text = " ".join(words)
    if rng.random() < .55:
        text = DAYS.sub(lambda m: m.group().title(), text)
    prefix = pick(["", "", "", "", "please ", "could you ", "hey, ", "can you ",
                   "i'd like you to ", "please just ", "would you ", "okay, ", "for me, "])
    suffix = pick(["", "", "", "", " please", ", thanks", " if possible", " for me", " now"])
    text = prefix + text + suffix + pick(["", "", "", ".", ".", "!", "?"])
    return text[0].upper() + text[1:] if rng.random() < .55 else text


def contrast(rng, tool, args):
    """Return one request, a missing-detail variant and an unsupported operation."""
    pick = rng.choice
    unknown = pick(["cancel", "delete", "remove", "erase", "clear", "drop",
                    "reschedule", "move", "postpone", "find", "check", "show me", "when is"])
    if tool in ("add_event", "set_alarm"):
        day = pick(["", "for ", "this ", "on ", "on "]) + args["day"]
        clock = pick(["", "at ", "at ", "for "]) + args["time"]
        event = tool == "add_event"
        if event:
            verb = pick(["add", "schedule", "create", "log", "enter", "book", "arrange",
                         "put down", "organise", "reserve", "plan", "record", "block out"])
            topic = pick(["", "", "an event", "a new entry", "a calendar event", "a booking",
                          "an appointment", "an entry", "a diary entry", "an event in my calendar"])
            name = args["title"]
            title = pick(["", "", "", "for ", "called ", "named ", "titled ", "about "]) + name
            where = pick(["", "", "", "in my calendar", "on my calendar", "in my diary",
                          "in the planner", "on the agenda", "to my schedule"])
            lead = f"{verb} {topic}"
            slots = [day, clock, title]
            if not (topic or where):
                where = pick(["on my schedule", "in my calendar", "in the diary"])
            bad = f"{unknown} my {name} {pick(['event', 'booking', 'appointment', ''])}"
        else:
            lead = pick(["wake me", "wake me up", "set my alarm", "add an alarm", "ring my alarm",
                         "sound the alarm", "i need an alarm", "set a wake up alarm", "alarm",
                         "make a wake-up call", "ring an alarm", "get me out of bed"])
            where = ""
            slots = [day, clock]
            bad = f"{unknown} my alarm"
        missing = rng.randrange(len(slots))
        chunks = [*slots, lead, where]
        ordering = list(range(len(chunks)))
        rng.shuffle(ordering)
        if rng.random() < .62:
            ordering.remove(len(slots))
            ordering.insert(0, len(slots))
        sep = pick([" ", " ", " ", ", "])
        def join(skip=None):
            return sep.join(chunks[i].strip() for i in ordering if i != skip and chunks[i])
        full, incomplete = join(), join(missing)
        unsupported = pick([f"{bad} {day} {clock}", f"{clock} {day}, {bad}",
                            f"{bad} {clock} {day}", f"{day} {bad} {clock}"])
    elif tool == "add_item":
        verb = pick(["buy", "get", "add", "jot down", "put", "list", "write down", "pick up"])
        dest = pick(["for the shopping", "on the list", "on my grocery list", "for groceries",
                     "to the shopping list", "on my shopping list", "for my basket"])
        name, n = args["item"], args["quantity"]
        full = pick([f"{verb} {n} {name} {dest}", f"{dest}, {verb} {n} {name}",
                     f"{n} {name} {dest} please", f"{verb} {name}, quantity {n} {dest}"])
        incomplete = pick([f"{verb} {name} {dest}", f"{verb} some {name} {dest}",
                           f"{verb} {n} things {dest}"])
        unsupported = pick([f"remove {n} {name} from my list", f"delete {name} from my groceries",
                            f"do i have {n} {name} {dest}", f"take {n} {name} off my list",
                            f"order {n} {name} for delivery", f"how many {name} are on my list"])
    elif tool == "set_timer":
        n = args["minutes"]
        timer = pick(["timer", "countdown", "kitchen timer", "countdown timer"])
        unit = pick(["minute", "minutes", "min", "mins"])
        verb = pick(["set", "start", "give me", "make", "run", "begin"])
        full = pick([f"{verb} a {timer} for {n} {unit}", f"{n} {unit} on the {timer}",
                     f"{verb} a {n}-minute {timer}", f"count off {n} {unit} for me",
                     f"{timer}, {n} {unit}", f"{verb} timing {n} {unit}"])
        incomplete = pick([f"{verb} the {timer} for {n}", f"{verb} counting from {n}",
                           f"count back from {n}", f"{timer} set to {n}", f"{verb} a {timer}"])
        unsupported = pick([f"{unknown} my {n} minute {timer}", f"pause my {n} minute {timer}",
                            f"stop my {timer} after {n} minutes", f"set a {n} second {timer}",
                            f"how much time is left on my {n} minute {timer}"])
    else:
        lamp = tool == "set_light"
        room = args["room"]
        noun = pick(["light", "lights", "brightness", "lamp", "lighting"]) if lamp else pick(
            ["heat", "heating", "thermostat", "temperature", "radiator"])
        verb = pick(["change", "set", "adjust", "turn", "put", "make", "bring"])
        if lamp:
            value = str(args["percent"]) + pick(["%", "%", " percent"])
            invalid = pick(["radio", "speaker", "audio", "television", "music volume", "fan speed"])
        else:
            value = str(args["degrees"]) + pick(["°C", " degrees", " C", " celsius", " degrees celsius"])
            invalid = pick(["oven", "freezer", "stove", "fridge", "kettle"])
        full = pick([f"{verb} my {room} {noun} to {value}", f"{value} for the {noun} in {room}",
                     f"{verb} the {noun} to {value} in the {room}", f"{room} {noun}: {value}",
                     f"in the {room}, {verb} the {noun} to {value}"])
        incomplete = pick([f"{verb} the {noun} to {value}", f"{value} for the {noun}",
                           f"{verb} the {room} {noun}", f"in {room}, {verb} the {noun} level"])
        unsupported = pick([f"{verb} my {invalid} to {value}", f"check if the {room} {noun} is at {value}",
                            f"is the {room} {noun} at {value}", f"show the {room} {noun} setting",
                            f"{verb} the {invalid} in {room} to {value}"])
    return full, incomplete, unsupported


def corpus():
    train = rows("train")
    grouped = defaultdict(list)
    for g in train:
        grouped[g["target"]["tool"]].append(g)
    rng = random.Random("pBrain/calendar-v3/training")
    data = []
    def add(src, kind, text, target):
        require(score.valid(target), "invalid training target")
        require(all(str(v) in text.lower() for v in target["args"].values()), "missing slot")
        data.append(dict(id=f"ev-{len(data):05}", source_id=src, kind=kind, prompt=text, target=target))
    prior = read(CONTROL/"plan.json")
    for epoch in range(3):
        path = CONTROL/f"prompts-{epoch}.json"
        require(sha(path) == prior["views"][epoch]["sha256"], "changed v2 prompts")
        prompts = read(path)
        for g in rng.sample(train, REPLAY//3):
            text = prompts[g["id"]]
            if rng.random() < .4:
                text = style(rng, text)
            add(g["id"], "replay", text, g["target"])
    for tool, n in POSITIVE.items():
        for index in range(n):
            g = rng.choice(grouped[tool])
            full, missing, other = contrast(rng, tool, g["target"]["args"])
            add(g["id"], "complete", style(rng, full), g["target"])
            if index % 2 == 0:
                add(g["id"], "missing", style(rng, missing), dict(tool="clarify", args={}))
            if index % 4 == 0:
                add(g["id"], "unsupported", style(rng, other), dict(tool="unsupported", args={}))
    require(len(data) == 65536, "wrong training budget")
    return data

