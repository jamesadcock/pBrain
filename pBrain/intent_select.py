"""Independently reserve and select the follow-up, without scoring on the v3 challenge."""
import argparse
from collections import Counter
from pathlib import Path
import runpy

import score
from make_data import normalise
from .audit import require
from .common import ROOT, read, sha, encode
from .confirm import SEEDS
from .data import prefix, rows, tokenizer, freeze
from .event_select import criteria
from .intent_train import BASE, CORPUS, PLAN, RULE, V3, previous, verify
from .intent_bench import BENCH, CHOICE, results

GEN = ROOT / "tests/intent_challenge.py"
HASH = "1822fc5d74a4bfc90553e8926aefddbc22dbcf3209cc27c7f654ba6f59234c54"
HOLDOUT = BASE / "challenge.jsonl"
RESERVE = BASE / "challenge-manifest.json"
PROBE = BASE / "preview-checks.json"


def reserve(verify_only=False):
    require(sha(GEN) == HASH, "blind fixture changed")
    gold = runpy.run_path(str(GEN))["build"]()
    texts = {normalise(g["prompt"]) for g in gold}
    counts = Counter(g["group"] for g in gold)
    tok = tokenizer()
    require(len(texts) == len(score.index(gold)) == len(gold) == 216 and all(
        score.valid(g["target"]) and len(prefix(tok,g["prompt"]))+63 <= 128 for g in gold), "invalid cohort")
    require(counts == dict(create=48, cancel=24, modify=12, query=12, other=12, missing=48, action=60),
            "unbalanced challenge")
    overlap = {}
    def check(label, inputs):
        overlap[label] = len(texts.intersection(map(normalise,inputs)))
        require(not overlap[label], "challenge duplicate")
    for label, rs in [("v4", score.load(CORPUS)), ("v3",score.load(previous.CORPUS)),
                      ("train",rows("train")),("val",rows("val")),("stress",score.load(previous.STRESS)),
                      ("v3-check",score.load(V3/"challenge.jsonl")), ("probes",read(V3/"preview-checks.json"))]:
        check(label, (g["prompt"] for g in rs))
    for i in range(3):
        check(f"v2-{i}",read(previous.event_data.CONTROL/f"prompts-{i}.json").values())
    raw = b"".join(map(encode,gold))
    if verify_only:
        require(HOLDOUT.read_bytes()==raw, "changed challenge")
    else:
        require(RESERVE.exists() or not BENCH.exists(),"challenge was not reserved")
        freeze(HOLDOUT,raw)
    receipt=dict(source=HASH,counts=dict(counts),overlap=overlap,sha256=sha(HOLDOUT),manifest=sha(PLAN))
    if verify_only:
        require(read(RESERVE)==receipt,"changed reservation")
    else:
        freeze(RESERVE,encode(receipt))
    return receipt


def probes(run):
    """The manually spotted regression is a development check, excluded from measured sets."""
    require(sha(V3/"preview-checks.json")==read(PLAN)["preview"], "changed reference probes")
    inputs=[g for g in read(V3/"preview-checks.json") if g["model"]=="v3"]
    if run and not PROBE.exists():
        import torch
        from .stack import build
        from .train import load, generate
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        tok=tokenizer()
        out=[]
        for seed in SEEDS:
            weights=BASE/f"seed-{seed}"/"model.pt"
            model=build("mqa").eval()
            model.load_state_dict(load(weights))
            with torch.inference_mode():
                for g in inputs:
                    if g["seed"]==seed:
                        p=generate(model,tok,g["prompt"],model.cache())[0]
                        out.append(dict(seed=seed,prompt=g["prompt"],weight=sha(weights),output=p))
        freeze(PROBE,encode(out))
    answers=read(PROBE)
    require(len(answers)==len(inputs)==9, "missing previews")
    hits = []
    for g,p in zip(inputs,answers,strict=True):
        require(g["prompt"]==p["prompt"] and g["seed"]==p["seed"] and
                p["weight"]==sha(BASE/f"seed-{p['seed']}"/"model.pt"),"mismatched preview")
        hits.append(score.assess({"target":g["expected"]},p["output"])["exact"])
    return sum(hits)


def decision(run=False):
    reserve(verify_only=True)
    plan=read(PLAN)
    require(plan["rule"]==RULE and plan["v3"]==sha(V3/"selection.json"),"changed criteria")
    weights={str(s):verify(s)["weights"] for s in SEEDS}
    sets = {}
    diffs = {}
    for name in ("val","stress"):
        r=results(name)
        require(read(BENCH/name/"results.json")==r, "changed cohort")
        sets[name]=r
        prior=V3/f"bench/{name}/results.json"
        require(sha(prior)==read(V3/"selection.json")["results"][name],"changed v3 results")
        def total(d,k):
            return sum(t[k] for t in d["records"] if t["arm"]=="candidate")
        diffs[name]={k:total(r,k)-total(read(prior),k) for k in ("exact","false","add_event")}
    checks=criteria(sets["val"],sets["stress"])
    hits=probes(run)
    checks.update(previews=hits==9, stress_false_v3=diffs["stress"]["false"]<=0)
    for name in sets:
        checks[name+"_vs_v3"] = 100*diffs[name]["exact"] >= -3*sets[name]["n"]
    passed=all(checks.values())
    return dict(passed=passed,selected="v4" if passed else "v3",weights=weights,checks=checks,
                manifest=sha(PLAN),controls=plan["controls"],parents=plan["parents"],rule=RULE,
                challenge_sha256=sha(HOLDOUT),reservation=sha(RESERVE),selector=sha(Path(__file__)),
                preview_exact=hits,previews=sha(PROBE),differences_vs_v3=diffs,
                results={k:sha(BENCH/k/"results.json") for k in sets},default_seed=17)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reserve",action="store_true")
    mode.add_argument("--select",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.reserve:
        print(reserve())
    else:
        r=decision(args.select)
        if args.select:
            freeze(CHOICE,encode(r))
        else:
            require(read(CHOICE)==r,"selection changed")
        print(r["selected"],r["checks"],r["preview_exact"],r["differences_vs_v3"])

