"""Generate commands-v1. Local text only. Requires Python 3.11+."""
import argparse
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path
from string import Formatter

VERSION = "commands-v1"
SIZES = {"train": 3000, "val": 125, "test": 125}  # Per output class.
FIELDS = {
    "set_timer": ("minutes",),
    "set_light": ("room", "percent"),
    "set_heat": ("room", "degrees"),
    "add_event": ("title", "day", "time"),
    "set_alarm": ("day", "time"),
    "add_item": ("item", "quantity"),
    "clarify": (),
    "unsupported": (),
}
VALUES = {
    "minutes": range(1, 241),
    "room": "kitchen|office|lounge|hall|garage|study|bedroom|bathroom|loft|studio|dining room|guest room".split("|"),
    "percent": range(101),
    "degrees": range(15, 31),
    "day": "monday tuesday wednesday thursday friday saturday sunday".split(),
    "time": [f"{h:02}:{m:02}" for h in range(24) for m in (0, 15, 30, 45)],
    "title": ("team meeting|book club|training|football|yoga|lunch|dinner|design review|"
              "workshop|rehearsal|practice|class|demo|code review|run|gym|swimming|"
              "project update|tennis|planning|choir|art class|coffee|study group").split("|"),
    "item": ("apples|oranges|bread rolls|bagels|tea bags|towels|mugs|batteries|"
             "pears|peaches|carrots|tomatoes|spoons|pencils|pens|green apples|"
             "lemons|postcards|envelopes|notebooks|red onions|plates|limes|bananas").split("|"),
    "quantity": range(2, 51),
    "oven": range(80, 251),
}
# Each tuple contains train, validation, then test phrasings. Hold the entire
# base pattern out, including every value substitution and politeness wrapper.
PATTERNS = {
    "set_timer": (
        ["set a timer for {minutes} {unit}", "start a {minutes} minute countdown",
         "count down {minutes} {unit}", "give me a timer lasting {minutes} {unit}",
         "start timing for {minutes} {unit}"],
        ["let me know in {minutes} {unit}", "run a timer for {minutes} {unit}"],
        ["notify me after {minutes} {unit}", "start the clock for {minutes} {unit}"]),
    "set_light": (
        ["set the {room} lights to {percent}%", "put the lights in the {room} at {percent} percent",
         "adjust the {room} brightness to {percent}%", "set light level to {percent}% in the {room}",
         "change the lights in the {room} to {percent}%"],
        ["make the {room} lights {percent}% bright", "use {percent}% brightness in the {room}"],
        ["bring the {room} lighting to {percent} percent", "put {percent}% brightness on the {room} lights"]),
    "set_heat": (
        ["set the {room} thermostat to {degrees} degrees", "make the {room} {degrees} degrees",
         "set the temperature in the {room} to {degrees} celsius", "set {room} heating to {degrees} C",
         "adjust the {room} temperature to {degrees} degrees"],
        ["keep the {room} at {degrees} degrees", "set the heat to {degrees} C in the {room}"],
        ["bring the {room} to {degrees} degrees", "use {degrees} celsius for the {room} thermostat"]),
    "add_event": (
        ["schedule {title} for {day} at {time}", "add {title} to my calendar on {day} at {time}",
         "put {title} in my diary at {time} on {day}", "block {day} at {time} for {title}",
         "create an event called {title} at {time} on {day}"],
        ["add a calendar entry for {title} at {time} on {day}", "pencil in {title} for {day} at {time}"],
        ["save {day} at {time} in my calendar for {title}", "mark {title} down for {time} on {day}"]),
    "set_alarm": (
        ["set an alarm for {day} at {time}", "wake me at {time} on {day}",
         "add a {day} alarm for {time}", "create an alarm at {time} on {day}",
         "make my alarm ring at {time} on {day}"],
        ["wake me up on {day} at {time}", "schedule a {time} alarm on {day}"],
        ["get me up at {time} on {day}", "ring my alarm on {day} at {time}"]),
    "add_item": (
        ["add {quantity} {item} to my shopping list", "put {quantity} {item} on the grocery list",
         "list {quantity} {item} under groceries", "add {quantity} {item} to groceries",
         "put {quantity} {item} on my shopping list"],
        ["include {quantity} {item} on the shopping list", "list {quantity} {item} for my next shop"],
        ["write {quantity} {item} on the grocery list", "update my shopping list with {quantity} {item}"]),
    "clarify": (
        ["set the lights to {percent}%", "make a timer for {minutes}",
         "schedule {title} on {day}", "add {title} to my calendar at {time}",
         "add an event at {time} on {day}"],
        ["use {percent}% brightness", "count down from {minutes}",
         "pencil in {title} for {day}", "put {title} in the diary at {time}",
         "put an event in my diary for {day} at {time}"],
        ["bring the lighting to {percent} percent", "start a {minutes} timer",
         "add {title} to my calendar for {day}", "mark {title} down for {time}",
         "schedule something for {day} at {time}"]),
    "unsupported": (
        ["set the speaker to {percent}%", "preheat the oven to {oven} degrees",
         "cancel the alarm on {day} at {time}", "remove {quantity} {item} from my shopping list",
         "book a taxi for {day} at {time}"],
        ["use {percent}% volume", "heat the oven to {oven} C", "delete the {time} alarm on {day}",
         "take {quantity} {item} off the grocery list", "arrange a taxi at {time} on {day}"],
        ["bring the volume to {percent} percent", "set the oven to {oven} degrees",
         "disable my {day} alarm at {time}", "cross {quantity} {item} off my shopping list",
         "order a cab for {time} on {day}"]),
}
WRAPS = ("{}", "please {}", "can you {}?", "could you {}?", "{}, please", "would you {}?")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def normalise(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.casefold()))


def examples(tool, pattern, family, count):
    fields = sorted({f for _, f, _, _ in Formatter().parse(pattern) if f and f != "unit"})
    options = list(itertools.product(*(VALUES[f] for f in fields)))
    # Fixed order across processes. Always include two nearby values without a wrapper.
    keys = list(range(len(options) * len(WRAPS)))
    keys.sort(key=lambda k: digest(f"{VERSION}/{family}/{k}".encode()))
    choices = itertools.chain([0, 1], (i for i in keys if i > 1))
    for k in itertools.islice(choices, count):
        wrapper, idx = divmod(k, len(options))
        values = dict(zip(fields, options[idx]))
        values["unit"] = "minute" if values.get("minutes") == 1 else "minutes"
        text = pattern.format(**values)
        prompt = WRAPS[wrapper].format(text)
        args = {f: values[f] for f in FIELDS[tool]}
        yield {"id": digest(normalise(prompt).encode())[:20], "family": family,
               "category": "call" if args else tool, "prompt": prompt,
               "target": {"tool": tool, "args": args}}


def build():
    seen, files, info = set(), {}, {}
    for position, (split, size) in enumerate(SIZES.items()):
        rows = []
        for tool, patterns in PATTERNS.items():
            offset = sum(map(len, patterns[:position]))
            base, extra = divmod(size, len(patterns[position]))
            for i, pattern in enumerate(patterns[position]):
                rows.extend(examples(tool, pattern, f"{tool}-{i+offset:02d}", base + (i < extra)))
        counts = Counter(row["target"]["tool"] for row in rows)
        if counts != {key: size for key in FIELDS}:
            raise ValueError(f"Insufficient or unbalanced rows in {split}: {counts}")
        rows.sort(key=lambda row: row["id"])
        for row in rows:
            if row["id"] in seen:
                raise ValueError(f"Duplicate prompt: {row['prompt']}")
            seen.add(row["id"])
        name = split + ".jsonl"
        files[name] = b"".join(map(encode, rows))
        info[name] = {"rows": len(rows), "by_tool": counts, "sha256": digest(files[name])}
    files["manifest.json"] = encode({"version": VERSION, "files": info})
    return files


def save(out, files):
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = out / name
        if path.is_symlink() or (path.exists() and path.read_bytes() != data):
            raise FileExistsError(f"Refusing to replace {path}. Choose a new --out.")
    for name, data in files.items():
        if not (out / name).exists():
            with (out / name).open("xb") as stream:
                stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    artifacts = build()
    save(output, artifacts)
    print(artifacts["manifest.json"].decode().strip())
