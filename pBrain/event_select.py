"""Freeze independent prompts before evaluation, then select only on known cohorts."""
import argparse
from collections import Counter
from pathlib import Path
import runpy

import score
from make_data import normalise
from .audit import require
from .common import ROOT, encode, read, sha
from .confirm import SEEDS
from .data import freeze, prefix, rows, tokenizer
from .event_bench import BENCH, CHOICE, results
from .event_data import CONTROL
from .event_train import BASE, CORPUS, PLAN, RULE, STRESS, verify

FIXTURE = ROOT / "tests/calendar_challenge.py"
SOURCE_SHA = "0882d01e46cfe9ddac1f19f9733269225138a4a27c1c224d0c041a36a73f366f"
HOLDOUT = BASE / "challenge.jsonl"
RESERVATION = BASE / "challenge-manifest.json"


def reserve(verify_only=False):
    """Check only derivation, lengths, balance and disjointness. No predictions."""
    require(sha(FIXTURE) == SOURCE_SHA, "challenge generator changed")
    gold = runpy.run_path(str(FIXTURE))["build"]()
    prompts = {normalise(g["prompt"]) for g in gold}
    counts = Counter(g["target"]["tool"] for g in gold)
    tok = tokenizer()
    require(len(prompts) == len(score.index(gold)) == len(gold) == 240, "duplicate challenge")
    require(counts == dict(add_event=60, clarify=60, unsupported=60, set_timer=12, set_alarm=12,
                           set_heat=12, set_light=12, add_item=12), "unbalanced challenge")
    require(all(score.valid(g["target"]) and len(prefix(tok, g["prompt"]))+63 <= 128 for g in gold),
            "invalid or overlong challenge")
    require(read(PLAN)["corpus"] == sha(CORPUS), "fine-tuning data changed")
    overlap = {}
    def check(name, texts):
        overlap[name] = len(prompts.intersection(map(normalise, texts)))
        require(not overlap[name], f"challenge overlap with {name}")
    for split in ("train", "val"):
        check(split, (g["prompt"] for g in rows(split)))
    for i in range(3):
        view = CONTROL/f"prompts-{i}.json"
        require(sha(view) == read(CONTROL/"plan.json")["views"][i]["sha256"], "changed v2 views")
        check(f"v2-{i}", read(view).values())
    for file in (STRESS, CORPUS):
        check(file.name, (g["prompt"] for g in score.load(file)))
    raw = b"".join(map(encode, gold))
    if verify_only:
        require(HOLDOUT.read_bytes() == raw, "changed reserved requests")
    else:
        require(RESERVATION.exists() or not BENCH.exists(), "reserve before benchmarking")
        freeze(HOLDOUT, raw)
    data = dict(generator=SOURCE_SHA, manifest=sha(PLAN), prompts=sha(HOLDOUT), counts=dict(counts),
                overlap=overlap, size=len(gold))
    if verify_only:
        require(read(RESERVATION) == data, "changed reservation")
    else:
        freeze(RESERVATION, encode(data))
    return data


def compare(cohort):
    r = cohort["records"]
    arms = [[x for x in r if x["arm"] == name] for name in ("control","candidate")]
    require(len(r) == 6 and all([x["seed"] for x in arm] == list(SEEDS) for arm in arms),
            "missing, unexpected or unordered seeds")
    changes = []
    for a, b in zip(*arms, strict=True):
        require(all(a[k] == b[k] > 0 for k in ("n","events","negatives","calls")), "unpaired data")
        changes.append({k: b[k]-a[k] for k in ("exact","add_event","false","actions")})
    return changes


def criteria(val, stress):
    require(val["cohort"]=="val" and stress["cohort"]=="stress", "wrong selection data")
    a, b = compare(val), compare(stress)
    return dict(validation_each_seed=all(r["exact"]>0 for r in a),
                validation_events=sum(r["add_event"] for r in a)>0,
                validation_false=sum(r["false"] for r in a)<=0,
                stress_exact=sum(r["exact"] for r in b)>0,
                stress_events=sum(r["add_event"] for r in b)>0,
                stress_false=sum(r["false"] for r in b)<0)


def decision():
    reservation = reserve(verify_only=True)
    trained = {str(s): verify(s)["weights"] for s in SEEDS}
    known = {}
    for name in ("val", "stress"):
        stored = BENCH/name/"results.json"
        require(stored.read_bytes() == encode(results(name)), "benchmark changed")
        known[name] = sha(stored)
    checks = criteria(read(BENCH/"val/results.json"), read(BENCH/"stress/results.json"))
    passed = all(checks.values())
    return dict(selected="v3" if passed else "v2", passed=passed, checks=checks,
                rule=RULE, weights=trained, controls=read(PLAN)["controls"], default_seed=17,
                manifest=sha(PLAN), results=known, selector=sha(Path(__file__)),
                challenge_sha256=reservation["prompts"], reservation=sha(RESERVATION))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--reserve", action="store_true")
    cmd.add_argument("--select", action="store_true")
    cmd.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.reserve:
        print(reserve())
    else:
        data = decision()
        if args.verify:
            require(CHOICE.read_bytes()==encode(data), "decision changed")
        else:
            freeze(CHOICE, encode(data))
        print(data["selected"], data["checks"])

