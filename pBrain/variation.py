"""Deterministic training views for the commands-v1 MQA experiment.

Only the training side calls these functions. No augmentation, intent rules,
slot matching or postprocessing runs during inference.
"""
import random
import re

from .common import digest, encode
from .data import record, tokenizer


def rephrase(row, epoch):
    """Keep each training target intact and vary the language around its slots."""
    rng = random.Random(f"mqa-views-v1/{epoch}/{row['id']}")
    if rng.random() >= (0.40, 0.80, 0.70)[epoch]:
        return row["prompt"]
    choose = rng.choice
    target = row["target"]
    tool, args = target["tool"], target["args"]
    prompt = row["prompt"]

    def number():
        return re.search(r"\d+", prompt).group()

    def clock():
        return re.search(r"\d\d:\d\d", prompt).group()

    def day():
        return re.search(r"\b[a-z]+day\b", prompt).group()

    def when(date, hour):
        pieces = []
        if date:
            pieces.append(choose(["on ", "for ", "this ", ""]) + date)
        if hour:
            pieces.append(choose(["at ", "at ", "for ", ""]) + hour)
        rng.shuffle(pieces)
        return " ".join(pieces)

    def event(title, date, hour):
        action = choose(["schedule", "add", "put", "book", "plan", "arrange", "block", "create"])
        name = title or choose(["an appointment", "an event", "a meeting", "something"])
        calendar = choose(["in my calendar", "to the diary", "in my diary", "on the calendar", "", ""])
        time = when(date, hour)
        return choose([f"{action} {name} {calendar} {time}", f"{action} {time} for {name} {calendar}",
                       f"{time} {action} {name} {calendar}", f"{action} {calendar} {name} {time}"])

    def light(room, n):
        noun = choose(["light", "brightness", "lights", "lighting", "light level"])
        level = str(n) + choose(["%", "%", "%", " percent"])
        command = choose(["make", "adjust", "set", "change", "put", "turn", "dim"])
        place = "in the " + room if room else ""
        return choose([f"{command} the {room} {noun} at {level}", f"{command} {noun} {place} to {level}",
                       f"{command} the {noun} to {level} {place}", f"{level} for the {room} {noun}",
                       f"{command} {level} {noun} {place} please"])

    def timer(n, complete):
        amount = str(n)
        if complete:
            amount += " " + ("minute" if n == 1 else choose(["minutes", "minutes", "minute"]))
        action = choose(["start", "set", "make", "give me", "begin"])
        noun = choose(["timer", "countdown"])
        return choose([f"{action} the {noun} at {amount}", f"{action} a {noun} for {amount} please",
                       f"{action} counting down for {amount}", f"{amount} on the {noun}",
                       f"count down {amount} for me", f"timer please for {amount}"])

    if tool == "set_light":
        text = light(args["room"], args["percent"])
    elif tool == "set_timer":
        text = timer(args["minutes"], True)
    elif tool == "set_heat":
        unit = choose(["degrees", "C", "celsius"])
        value = f"{args['degrees']} {unit}"
        room = args["room"]
        noun = choose(["heating", "heat", "thermostat", "temperature"])
        verb = choose(["make", "adjust", "change", "turn", "set", "put"])
        text = choose([f"{verb} the {room} at {value}", f"{verb} {noun} in {room} to {value}",
                       f"{verb} {noun} to {value} for the {room}", f"{value} in the {room} please",
                       f"{verb} the {room} {noun} at {value}"])
    elif tool == "set_alarm":
        time = when(args["day"], args["time"])
        action = choose(["set an alarm", "wake me", "alert me", "add an alarm", "make an alarm",
                         "wake me up please", "ring the alarm", "create my alarm"])
        text = choose([f"{action} {time}", f"{time} {action}", f"{action} please {time}",
                       f"set my {args['day']} alarm at {args['time']}", f"alarm please {time}"])
    elif tool == "add_event":
        text = event(args["title"], args["day"], args["time"])
    elif tool == "add_item":
        goods = f"{args['quantity']} {args['item']}"
        action = choose(["add", "list", "put", "get", "buy", "note", "remember"])
        dest = choose(["the groceries", "my list", "the shopping list", "my grocery list", "groceries"])
        text = choose([f"{action} {goods} to {dest}", f"{action} {goods} for {dest}",
                       f"for {dest} {action} {goods}", f"{goods} on {dest} please",
                       f"{action} {goods} on {dest} for me"])
    elif tool == "clarify":
        # Preserve exactly which information the training request omits.
        if "%" in prompt:
            text = light("", number())
        elif "timer" in prompt:
            text = timer(number(), False)
        elif "schedule " in prompt:
            text = event(prompt.split("schedule ")[1].split(" on ")[0], day(), None)
        elif "to my calendar" in prompt:
            text = event(prompt.split("add ")[1].split(" to my calendar")[0], None, clock())
        elif "add an event" in prompt:
            text = event(None, day(), clock())
        else:
            raise ValueError("unrecognised incomplete training request")
    elif tool == "unsupported":
        if "speaker" in prompt:
            noun = choose(["speaker", "audio", "volume level", "sound", "music", "radio"])
            text = choose([f"adjust my {noun} to {number()}%", f"turn the {noun} to {number()} percent",
                           f"set {number()}% for the {noun}", f"play at {number()}% {noun} level"])
        elif "oven" in prompt:
            text = f"{choose(['preheat','warm','set','turn'])} my oven to {number()} {choose(['C','degrees','celsius'])}"
        elif "cancel" in prompt:
            time = when(day(), clock())
            verb = choose(["cancel", "remove", "delete", "stop", "clear", "erase", "switch off"])
            text = choose([f"{verb} my alarm {time}", f"{time} {verb} the alarm", f"{verb} my {day()} alarm at {clock()}"])
        elif "remove" in prompt:
            goods = prompt.split("remove ")[1].split(" from my shopping list")[0]
            verb = choose(["remove", "delete", "drop", "erase", "cancel"])
            dest = choose(["the shopping list", "my groceries", "my grocery list", "the list"])
            text = choose([f"{verb} {goods} from {dest}", f"from {dest} {verb} {goods}",
                           f"{verb} {goods} off {dest}", f"take {goods} off my list please"])
        elif "taxi" in prompt:
            text = f"{choose(['find','request','reserve','book','call'])} me a taxi {when(day(),clock())}"
        else:
            raise ValueError("unrecognised unsupported training request")
    else:
        raise ValueError(tool)
    wrapped = choose(["{}", "{}", "please {}", "can you {}?", "could you {}?",
                      "{}, please", "would you {}?", "please {} now", "i want you to {}"])
    if "please" in text and "please" in wrapped:
        wrapped = "{}"
    return " ".join(wrapped.format(text).split())


def view(train, epoch):
    tok = tokenizer()
    data, prompts = {}, {}
    for row in train:
        prompt = rephrase(row, epoch)
        prompts[row["id"]] = prompt
        data[row["id"]] = record(tok, dict(row, prompt=prompt))
    return data, prompts, digest(encode(prompts))
