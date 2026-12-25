"""Freeze a development-only decision before allowing the new blind measurements."""
import argparse
from pathlib import Path

import score
from . import edit_bench as bench, edit_holdout as holdout
from .audit import require
from .common import encode, read, sha
from .confirm import SEEDS
from .data import freeze
from .instruction_holdout import PROBES as ORIGINAL
from .edit_bench import BASE, BENCH, CHOICE, KNOWN, PLAN
from .edit_diagnostics import inspect
from .edit_train import RULE, verify

PREVIEWS = BASE/"preview-checks.json"
WORDING = ("stress","intent","operations","previous","repair")
LABELED = ("intent","operations","previous","repair")


def preview(run):
    require(sha(ORIGINAL)==read(PLAN)["probes"],"changed book-club prompts")
    examples = [g for g in read(ORIGINAL) if g["model"]=="v3"]
    require([r["seed"] for r in examples]==[s for s in SEEDS for _ in range(3)],"wrong previews")
    if run and not PREVIEWS.exists():
        from .edit_predict import infer
        results = []
        for s in SEEDS:
            results.extend(infer(s,[g["prompt"] for g in examples if g["seed"]==s]))
        freeze(PREVIEWS,encode(results))
    hits = 0
    for g,p in zip(examples, read(PREVIEWS),strict=True):
        require(p["seed"]==g["seed"] and p["prompt"]==g["prompt"]
                and p["weights"]==sha(BASE/f"seed-{g['seed']}/model.pt"),"wrong preview")
        hits += score.assess(dict(target=g["expected"]),p["output"])["exact"]
    return hits


def criteria(counts, previews):
    require(set(counts)==set(KNOWN),"only development data allowed")
    deltas = {}
    for name, arms in counts.items():
        a,b = [arms[arm] for arm in bench.ARMS]
        require(all([r["seed"] for r in group]==list(SEEDS) for group in (a,b)),"missing seed")
        for x,y in zip(a,b,strict=True):
            require(all(x[k]==y[k]>0 for k in ("n","negatives","create_n","missing_n"))
                    and (name not in LABELED or (x["cancel_n"]==y["cancel_n"]>0
                         and x["modify_n"]==y["modify_n"]>0)), "unpaired prompts")
        deltas[name] = {k:sum(y.get(k,0)-x.get(k,0) for x,y in zip(a,b,strict=True))
                        for k in ("exact","create_ok","missing_ok","false","cancel_false","modify_false","modify_ok")}
    val = deltas["val"]
    other = {k:sum(deltas[name][k] for name in WORDING) for k in val}
    checks = dict(validation_exact=val["exact"]>=0,validation_calendar=val["create_ok"]>=0,
                  validation_false=sum(r["false"] for r in counts["val"]["candidate"])==0,
                  wording_exact=other["exact"]>=0,wording_calendar=other["create_ok"]>=0,
                  wording_false=other["false"]<0,
                  cancellations=sum(deltas[n]["cancel_false"] for n in LABELED)<=0,
                  edits=sum(deltas[n]["modify_false"] for n in LABELED)<0,
                  previews=previews==9)
    return checks,deltas


def decision(run=False):
    reservation = holdout.reserve(check=True)
    plan = read(PLAN)
    require(plan["rule"]==RULE and plan["challenge"]==reservation["sha256"],"changed comparison rule")
    weights = {str(s):verify(s)["weights"] for s in SEEDS}
    counts = {}
    for name in KNOWN:
        result = bench.results(name)
        require((BENCH/name/"results.json").read_bytes()==encode(result),"unchecked comparison")
        gold = score.load(KNOWN[name])
        counts[name] = {arm:inspect(name,arm,gold,result["records"])[0]["seeds"] for arm in bench.ARMS}
    hits = preview(run)
    checks,deltas = criteria(counts,hits)
    passed = all(checks.values())
    return dict(passed=passed,selected=BASE.name if passed else "mqa-intent-repair-v2",default="v5",
                rule=RULE,checks=checks,delta_counts=deltas,counts=counts,preview_exact=hits,
                previews=sha(PREVIEWS),manifest=sha(PLAN),weights=weights,controls=plan["controls"],
                selector=sha(Path(__file__)),
                diagnostics=sha(Path(inspect.__code__.co_filename)),reservation=sha(holdout.MANIFEST),
                results={n:sha(BENCH/n/"results.json") for n in KNOWN},challenge_sha256=reservation["sha256"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--select",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    result = decision(args.select)
    if args.select:
        freeze(CHOICE,encode(result))
    require(CHOICE.read_bytes()==encode(result),"decision changed")
    print(result["selected"],result["checks"],result["delta_counts"],result["preview_exact"])

