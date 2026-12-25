"""Exploratory replication after the recorded Q960 screen. No selection changes."""
import argparse
import fcntl
from pathlib import Path
import time

from .ablate import (BASE, PLAN, SEEDS, audit, execute, root, screen_gate,
                     stages, verify_primary)
from .audit import require
from .common import recorded_sha
from .common import atomic, encode, read, sha, pressure
from .data import freeze

REPEAT = BASE / "exploratory-plan.json"
DONE = BASE / "exploratory-receipts.json"


def plan():
    gate = screen_gate()
    require(read(BASE/"screen-gate.json") == gate and not gate["promote"],
            "this follow-up requires the original unpromoted screen")
    return dict(purpose="Exploratory validation of exact and false-call deltas only",
                source=recorded_sha(Path(__file__)), plan=sha(PLAN),
                screen=sha(BASE/"screen-gate.json"), changes_selection=False,
                runs=[root("Q960","confirm",s).name for s in SEEDS])


def verify():
    require(read(REPEAT) == plan(), "repeat plan changed")
    return {root("Q960","confirm",s).name:audit("confirm",s) for s in SEEDS}


def run():
    require(verify_primary() == read(PLAN), "changed baseline")
    audit("screen",17)
    freeze(REPEAT, encode(plan()))
    if not (BASE/"repeat-start.json").exists():
        atomic(BASE/"repeat-start.json", dict(time=time.time(), memory=pressure()))
    specs = list(stages("confirm"))
    for seed in SEEDS:
        for spec in specs[:3]:
            execute("confirm",seed,spec)
    for i,spec in enumerate(specs[3:]):
        j = i % len(SEEDS)
        for seed in SEEDS[j:] + SEEDS[:j]:
            execute("confirm",seed,spec)
    freeze(DONE,encode(verify()))
    require(verify_primary() == read(PLAN), "changed control")
    print("Exploratory repeats verified. Original gate and selection unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True, action="store_true")
    parser.parse_args()
    with (BASE/"suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
