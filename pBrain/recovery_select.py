"""Choose between the two v5 passes before opening the 360-request evaluation."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from . import operation_select as initial, recovery_bench as bench
from .audit import require
from .common import encode, read, sha
from .confirm import SEEDS
from .data import freeze
from .recovery_train import BASE, MANIFEST, PLAN, RULE, reservation, verify

PROBES = BASE/"preview-checks.json"
CHOICE = bench.CHOICE


def preview_checks(run):
    spec = spec_from_file_location(f"{__package__}._recovery_probes", initial.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BASE, module.PLAN, module.PROBES = BASE, PLAN, PROBES
    return module.preview_checks(run)


def criteria(known, probes, previous):
    checks, delta = initial.criteria(known, probes)
    changes = {k:{metric:value-previous[k][metric] for metric,value in row.items()}
               for k,row in delta.items()}
    checks["event_gain"] = changes["stress"]["add_event"]+changes["intent"]["add_event"]>0
    for name,d in changes.items():
        n = sum(r["n"] for r in known[name]["records"] if r["arm"]=="candidate")
        checks[name+"_preserve_events"] = d["add_event"]>=0
        checks[name+"_limit_false"] = d["false"]<=1
        checks[name+"_preserve_exact"] = 100*d["exact"]>=-n
    return checks,delta,changes


def decision(run=False):
    parent = initial.decision()
    require(parent["passed"] and initial.CHOICE.read_bytes()==encode(parent), "changed first pass")
    plan = read(PLAN)
    receipt = reservation()
    require(plan["rule"]==RULE and plan["parents"]==parent["weights"]
            and read(MANIFEST)==receipt, "changed recovery plan or reservation")
    weights={str(s):verify(s)["weights"] for s in SEEDS}
    known = {k:bench.results(k) for k in bench.KNOWN}
    require(all((bench.BENCH/name/"results.json").read_bytes()==encode(r)
                for name,r in known.items()), "unverified development scores")
    probes = preview_checks(run)
    checks,counts,changes = criteria(known,probes,parent["delta_counts"])
    passed=all(checks.values())
    return dict(passed=passed,selected="v5.1" if passed else "v5",checks=checks,delta_counts=counts,
                vs_first=changes,preview_exact=probes,probes=sha(PROBES),manifest=sha(PLAN),
                selector=sha(Path(__file__)),controls=plan["controls"],references=plan["references"],
                parents=plan["parents"],weights=weights,default_seed=17,rule=RULE,
                parent_decision=sha(initial.CHOICE),results={k:sha(bench.BENCH/k/"results.json") for k in known},
                challenge_sha256=receipt["sha256"],reservation=sha(MANIFEST))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--select",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    result=decision(args.select)
    if args.select:
        freeze(CHOICE,encode(result))
    else:
        require(CHOICE.read_bytes()==encode(result),"decision changed")
    print(result["selected"],result["checks"],result["vs_first"],result["preview_exact"])

