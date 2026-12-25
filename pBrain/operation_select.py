"""Reserve the new evaluation before scoring, and select using development data only."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import runpy

import score
from make_data import normalise
from .audit import require
from .common import DATA, ROOT, RUNS, encode, read, sha
from .confirm import SEEDS
from .data import freeze, prefix, tokenizer
from .operation_bench import BENCH, CHOICE, KNOWN, results
from .operation_train import BASE, CORPUS, PLAN, RULE, V3, V4, verify

GENERATOR = ROOT / "tests/operation_challenge.py"
FIXTURE_SHA = "eb6bacb80bc114631adc68aba1116a09ffd54aab047ec4fa152b05bb0e7cf4fe"
CHALLENGE = BASE / "challenge.jsonl"
MANIFEST = BASE / "challenge-manifest.json"
PROBES = BASE / "preview-checks.json"


def validate_pairs(gold):
    groups = defaultdict(list)
    for g in gold:
        if g.get("pair"):
            groups[g["pair"]].append(g)
    counts = Counter()
    for pair in groups.values():
        require(len(pair)==2 and sum(g["group"]=="create" for g in pair)==1,
                "expected one creation in each pair")
        yes, no = sorted(pair, key=lambda g: g["group"]!="create")
        require(yes["target"]["tool"]=="add_event" and no["target"]["tool"]=="unsupported"
                and no["group"] in ("cancel","modify","query"), "wrong paired intent")
        require(all(str(v) in g["prompt"].casefold() for g in pair
                    for v in yes["target"]["args"].values()), "event details do not match")
        counts[no["group"]] += 1
    return dict(counts)


def reserve(check=False):
    require(sha(GENERATOR)==FIXTURE_SHA, "fixture changed")
    gold = runpy.run_path(str(GENERATOR))["build"]()
    ids = score.index(gold)
    prompts = {normalise(r["prompt"]) for r in gold}
    counts = Counter(g["group"] for g in gold)
    tok = tokenizer()
    require(len(prompts)==len(ids)==len(gold)==360 and all(
        score.valid(g["target"]) and len(prefix(tok,g["prompt"]))+63<=128 for g in gold),
        "duplicate or invalid request")
    require(counts==dict(create=90, cancel=40, modify=24, query=24, unrelated=32, missing=60, action=90),
            "changed challenge composition")
    pairs = validate_pairs(gold)
    require(pairs==dict(cancel=20,modify=12,query=12),"changed contrasts")
    overlap = {}
    def inspect(key, texts):
        overlap[key] = len(prompts.intersection(map(normalise, texts)))
        require(overlap[key]==0, f"challenge overlaps {key}")
    for name,path in dict(**KNOWN, train=DATA/"train.jsonl", retired=V3/"challenge.jsonl",
                          v3=V3/"training.jsonl", v4=V4/"training.jsonl", v5=CORPUS).items():
        inspect(name,(g["prompt"] for g in score.load(path)))
    inspect("probes", (r["prompt"] for r in read(V3/"preview-checks.json")))
    for version in (1,2):
        for i in range(3):
            file=RUNS/f"mqa-accuracy-v{version}/prompts-{i}.json"
            inspect(f"v{version}-{i}",read(file).values())
    raw=b"".join(map(encode,gold))
    if check:
        require(CHALLENGE.read_bytes()==raw, "holdout changed")
    else:
        require(MANIFEST.exists() or not BENCH.exists(), "reserve before benchmarking")
        freeze(CHALLENGE,raw)
    receipt=dict(sha256=sha(CHALLENGE),generator=FIXTURE_SHA,size=len(gold),pairs=pairs,
                 groups=dict(counts),overlap=overlap,manifest=sha(PLAN))
    if check:
        require(read(MANIFEST)==receipt, "challenge manifest changed")
    else:
        freeze(MANIFEST,encode(receipt))
    return receipt


def preview_checks(run):
    path=V3/"preview-checks.json"
    require(sha(path)==read(PLAN)["probes"], "manual probes changed")
    examples=[g for g in read(path) if g["model"]=="v3"]
    if run and not PROBES.exists():
        import torch
        from .stack import build
        from .train import generate,load
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        tok=tokenizer()
        saved=[]
        for s in SEEDS:
            p=BASE/f"seed-{s}/model.pt"
            model=build("mqa").eval()
            model.load_state_dict(load(p),strict=True)
            with torch.inference_mode():
                for g in examples:
                    if g["seed"]==s:
                        pred=generate(model,tok,g["prompt"],model.cache())[0]
                        saved.append(dict(seed=s,weights=sha(p),prompt=g["prompt"],output=pred))
        freeze(PROBES,encode(saved))
    hits=0
    for g,p in zip(examples,read(PROBES),strict=True):
        require(p["seed"]==g["seed"] and p["prompt"]==g["prompt"] and
                p["weights"]==sha(BASE/f"seed-{g['seed']}/model.pt"), "wrong preview")
        hits+=score.assess(dict(target=g["expected"]),p["output"])["exact"]
    return hits


def criteria(cohorts, probes):
    require(set(cohorts)==set(KNOWN), "only development cohorts allowed")
    delta={}
    for name,r in cohorts.items():
        require(name==r["cohort"] and len(r["records"])==6, "unexpected cohort or trial count")
        halves = [[row for row in r["records"] if row["arm"]==arm]
                  for arm in ("control","candidate")]
        require(all([row["seed"] for row in group]==list(SEEDS) for group in halves), "incomplete seed set")
        for a,b in zip(*halves,strict=True):
            require(all(a[k]==b[k]>0 for k in ("n","calls","events","negatives")), "unpaired samples")
        delta[name]={k:sum(b[k]-a[k] for a,b in zip(*halves,strict=True))
                     for k in ("exact","add_event","false")}
    checks={f"{name}_exact":d["exact"]>=0 for name,d in delta.items()}
    checks.update(validation_events=delta["val"]["add_event"]>=0,
                  validation_false=delta["val"]["false"]<=0,
                  wording_events=delta["intent"]["add_event"]+delta["stress"]["add_event"]>0,
                  wording_false=delta["intent"]["false"]+delta["stress"]["false"]<0,
                  intent_false=delta["intent"]["false"]<=0, manual=probes==9)
    return checks,delta


def decision(run=False):
    reservation=reserve(check=True)
    plan=read(PLAN)
    require(plan["rule"]==RULE, "unexpected rule")
    weights={str(s):verify(s)["weights"] for s in SEEDS}
    known={}
    for name in KNOWN:
        known[name]=results(name)
        require((BENCH/name/"results.json").read_bytes()==encode(known[name]), "results changed")
    probes=preview_checks(run)
    checks,changes=criteria(known,probes)
    passed=all(checks.values())
    return dict(passed=passed, selected="v5" if passed else "v4", checks=checks,
                delta_counts=changes, preview_exact=probes, probes=sha(PROBES),
                manifest=sha(PLAN), selector=sha(Path(__file__)), controls=plan["controls"],
                references=plan["references"],weights=weights,rule=RULE,default_seed=17,
                results={n:sha(BENCH/n/"results.json") for n in KNOWN},
                challenge_sha256=reservation["sha256"],reservation=sha(MANIFEST))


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
        result=decision(args.select)
        if args.select:
            freeze(CHOICE,encode(result))
        else:
            require(CHOICE.read_bytes()==encode(result), "decision changed")
        print(result["selected"],result["checks"],result["delta_counts"],result["preview_exact"])

