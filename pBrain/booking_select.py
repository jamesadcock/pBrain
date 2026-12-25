"""Freeze a development-only decision before allowing the new blind measurements."""
import argparse
from pathlib import Path

import score
from importlib.util import module_from_spec, spec_from_file_location
from . import booking_bench as bench, edit_holdout as holdout, edit_diagnostics as original
from .audit import require
from .common import encode, read, sha
from .confirm import SEEDS
from .data import freeze
from .instruction_holdout import PROBES as ORIGINAL
from .booking_bench import BASE, BENCH, CHOICE, KNOWN, PLAN
from .edit_select import criteria, WORDING
from .booking_train import RULE, verify, FIRST_CHOICE

PREVIEWS = BASE/"preview-checks.json"

# Apply the original metrics to the second set of journals in isolation.
_spec = spec_from_file_location(f"{__package__}._booking_stats", original.__file__)
_stats = module_from_spec(_spec)
_spec.loader.exec_module(_stats)
_stats.BENCH = BENCH
inspect = _stats.inspect
switches = _stats.switches


def preview(run):
    require(sha(ORIGINAL)==read(PLAN)["probes"],"changed book-club prompts")
    examples = [g for g in read(ORIGINAL) if g["model"]=="v3"]
    require([r["seed"] for r in examples]==[s for s in SEEDS for _ in range(3)],"wrong previews")
    if run and not PREVIEWS.exists():
        from .booking_predict import infer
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
                first_decision=sha(FIRST_CHOICE),criteria=sha(Path(criteria.__code__.co_filename)),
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

