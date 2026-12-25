"""Independent instruction evaluation, reserved before any model fitting."""
from collections import Counter
from pathlib import Path
import runpy

import score
from make_data import normalise
from tokenizers import Tokenizer

from .audit import require
from .common import DATA, ROOT, RUNS, encode, read, sha
from .data import freeze, prefix, record, tokenizer
from .operation_select import validate_pairs
from . import operation_bench as v5

BASE=RUNS/"mqa-instruct-v1"
EXPORT=RUNS/"mqa-pretrain-v1/export"
TOKEN=EXPORT/"tokenizer.json"
GENERATOR=ROOT/"tests/instruction_challenge.py"
CHALLENGE=BASE/"challenge.jsonl"
RESERVATION=BASE/"challenge-manifest.json"
CORPUS=BASE/"training.jsonl"
KNOWN=dict(**v5.KNOWN,operations=v5.BASE/"challenge.jsonl")
PROBES=RUNS/"mqa-calendar-v3/preview-checks.json"
REPLAY={name:RUNS/name/"training.jsonl" for name in
        ("mqa-calendar-v3","mqa-intent-v4","mqa-operations-v5","mqa-recovery-v5-1")}


def history():
    for key,path in dict(**KNOWN,train=DATA/"train.jsonl",retired=PROBES.parent/"challenge.jsonl",
                         **REPLAY).items():
        yield key, (row["prompt"] for row in score.load(path))
    yield "previews", (r["prompt"] for r in read(PROBES))
    for version in (1,2):
        for i in range(3):
            yield f"v{version}-{i}",read(RUNS/f"mqa-accuracy-v{version}/prompts-{i}.json").values()


def audit():
    gold=runpy.run_path(str(GENERATOR))["build"]()
    require(len(score.index(gold))==len(gold)==400,"400 distinct IDs required")
    mapped={normalise(r["prompt"]):r for r in gold}
    counts=Counter(r["group"] for r in gold)
    require(counts==dict(create=100,cancel=40,modify=32,query=28,missing=60,unrelated=40,action=100),"groups")
    pairs=validate_pairs(gold)
    require(pairs==dict(cancel=24,modify=20,query=16),"wrong pair counts")
    sets={normalise(r["prompt"]) for r in gold}
    errors=[g["id"] for g in gold if mapped[normalise(g["prompt"])]!=g]
    toks=[tokenizer(),Tokenizer.from_file(str(TOKEN))]
    for g in gold:
        expected={"create":"add_event","missing":"clarify"}.get(g["group"],"unsupported")
        tool=g["target"]["tool"]
        if not (score.valid(g["target"]) and g["prompt"]==g["prompt"].strip()
                and (tool in ("set_alarm","set_heat","set_light","set_timer","add_item")
                     if g["group"]=="action" else tool==expected)
                and all(str(v) in g["prompt"].casefold() for v in g["target"]["args"].values())
                and all(len(prefix(tok,g["prompt"]))+63<=128 for tok in toks)):
            errors.append(g["id"])
    require(Counter(r["target"]["tool"] for r in gold if r["group"]=="action")
            ==dict.fromkeys(("set_alarm","set_heat","set_light","set_timer","add_item"),20),"action balance")
    overlap={}
    for k,previous in history():
        hits=sets.intersection(map(normalise,previous))
        overlap[k]=len(hits)
        errors.extend(mapped[p]["id"] for p in hits)
    return gold,dict(groups=dict(counts),pairs=pairs,overlap=overlap,generator=sha(GENERATOR)),sorted(set(errors))


def reserve(check=False):
    gold,info,bad=audit()
    require(not bad,f"challenge collisions or invalid rows: {bad}")
    raw=b"".join(map(encode,gold))
    if check:
        require(CHALLENGE.read_bytes()==raw,"changed benchmark inputs")
    else:
        require(RESERVATION.exists() or not (BASE/"plan.json").exists(),"reserve first")
        freeze(CHALLENGE,raw)
    info.update(sha256=sha(CHALLENGE),size=len(gold))
    if check:
        require(read(RESERVATION)==info,"wrong challenge manifest")
    else:
        freeze(RESERVATION,encode(info))
    return info


if __name__=="__main__":
    _,_,errors=audit()
    print("IDs needing revision:",errors)

