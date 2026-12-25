"""Apply the predeclared development rule before unlocking the new evaluation."""
import argparse
from pathlib import Path

import score
from . import instruction_bench as bench, instruction_holdout as holdout
from .audit import require
from .common import encode, read, sha
from .confirm import SEEDS
from .data import freeze
from .instruction_train import BASE, PLAN, RULE, verify

PROBES = BASE / "preview-checks.json"
CHOICE = bench.CHOICE
WORDING = ("stress", "intent", "operations")


def preview_checks(run):
    require(sha(holdout.PROBES) == read(PLAN)["probes"], "manual examples changed")
    examples = [r for r in read(holdout.PROBES) if r["model"] == "v3"]
    require([r["seed"] for r in examples] == [s for s in SEEDS for _ in range(3)], "missing probe")
    if run and not PROBES.exists():
        from .instruction_predict import infer
        outputs = []
        for seed in SEEDS:
            prompts = [g["prompt"] for g in examples if g["seed"] == seed]
            outputs.extend(infer(seed, prompts))
        freeze(PROBES, encode(outputs))
    hits = 0
    for g, p in zip(examples, read(PROBES), strict=True):
        require(p["seed"] == g["seed"] and p["prompt"] == g["prompt"]
                and p["weights"] == sha(BASE/f"seed-{g['seed']}/model.pt"), "wrong preview")
        hits += score.assess(dict(target=g["expected"]), p["output"])["exact"]
    return hits


def criteria(known, probes):
    require(set(known) == {"val", *WORDING}, "only development sets allowed")
    delta = {}
    for name, result in known.items():
        rows = result["records"]
        require(name == result["cohort"] and len(rows) == 2*len(SEEDS), "wrong trial count")
        arms = [[r for r in rows if r["arm"] == arm] for arm in bench.ARMS]
        require(all([r["seed"] for r in group] == list(SEEDS) for group in arms), "wrong seed set")
        for a, b in zip(*arms, strict=True):
            require(all(a[k] == b[k] > 0 for k in ("n", "calls", "events", "negatives")),
                    "unpaired denominators")
        delta[name] = {k:sum(b[k]-a[k] for a, b in zip(*arms, strict=True))
                       for k in ("exact", "add_event", "false")}
    val = delta["val"]
    other = {k:sum(delta[name][k] for name in WORDING) for k in val}
    checks = dict(validation_exact=val["exact"] >= 0, validation_events=val["add_event"] >= 0,
                  validation_false=val["false"] <= 0, wording_exact=other["exact"] >= 0,
                  wording_events=other["add_event"] >= 0, wording_false=other["false"] < 0,
                  manual=probes == 9)
    return checks, delta


def decision(run=False):
    receipt = holdout.reserve(check=True)
    plan = read(PLAN)
    require(plan["rule"] == RULE and plan["challenge"] == receipt["sha256"], "plan changed")
    weights = {str(s):verify(s)["weights"] for s in SEEDS}
    known = {k:bench.results(k) for k in bench.KNOWN}
    files = {k:bench.BENCH/k/"results.json" for k in known}
    require(all(files[k].read_bytes() == encode(r) for k, r in known.items()), "unverified scores")
    probes = preview_checks(run)
    checks, changes = criteria(known, probes)
    passed = all(checks.values())
    return dict(passed=passed, selected=BASE.name if passed else "v5", checks=checks, rule=RULE,
                delta_counts=changes, preview_exact=probes, probes=sha(PROBES), manifest=sha(PLAN),
                selector=sha(Path(__file__)), controls=plan["controls"], parent=plan["parent"],
                weights=weights, results={k:sha(p) for k,p in files.items()},
                challenge_sha256=receipt["sha256"], reservation=sha(holdout.RESERVATION))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--select", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = decision(args.select)
    if args.select:
        freeze(CHOICE, encode(result))
    require(CHOICE.read_bytes() == encode(result), "decision changed")
    print(result["selected"], result["checks"], result["delta_counts"], result["preview_exact"])

