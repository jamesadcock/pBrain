"""Reserve independent, paired calendar requests before any continuation updates."""
from collections import Counter
import runpy

import score
from make_data import normalise
from . import instruction_holdout as prior
from .audit import require
from .common import ROOT, encode, read, sha
from .data import freeze, prefix, tokenizer
from .intent_repair_bench import BASE, PLAN
from .intent_repair_data import tokenizer as native
from .operation_select import validate_pairs

FIXTURE = ROOT/"tests/intent_repair_challenge.py"
CHALLENGE = BASE/"challenge.jsonl"
MANIFEST = BASE/"challenge-manifest.json"
OTHER = ("set_alarm","set_light","set_heat","set_timer","add_item")


def audit():
    gold = runpy.run_path(str(FIXTURE))["build"]()
    require(len(gold)==len(score.index(gold))==480, "wrong request count")
    groups = Counter(r["group"] for r in gold)
    require(groups==dict(create=120,cancel=80,modify=40,query=40,missing=120,action=60,unrelated=20),
            "incorrect distribution")
    require(Counter(r["target"]["tool"] for r in gold if r["group"]=="action")==dict.fromkeys(OTHER,12),
            "wrong action balance")
    require(Counter(r.get("domain") for r in gold if r["group"]=="missing")
            ==dict(dict.fromkeys(OTHER,12),add_event=60), "missing-detail balance")
    pairs = validate_pairs(gold)
    require(pairs==dict(cancel=48,modify=16,query=16),"invalid pairing")
    toks = [tokenizer(), native()]
    ids, errors = {}, []
    for r in gold:
        text, group, target = r["prompt"], r["group"], r["target"]
        key = normalise(text)
        tool = {"create":"add_event","missing":"clarify"}.get(group,"unsupported")
        if not (key and key not in ids and text.strip()==text and score.valid(target)
                and (target["tool"] in OTHER if group=="action" else target["tool"]==tool)
                and all(str(v) in text.casefold() for v in target["args"].values())
                and all(len(prefix(tok,text))+63<=128 for tok in toks)):
            errors.append(r["id"])
        ids[key]=r["id"]
    overlaps = {}
    def compare(key, texts):
        shared = ids.keys() & set(map(normalise,texts))
        overlaps[key]=len(shared)
        errors.extend(ids[p] for p in shared)
    for key, texts in prior.history():
        compare(key,texts)
    for key, path in [("sft",prior.CORPUS), ("previous",prior.CHALLENGE)]:
        compare(key,(r["prompt"] for r in score.load(path)))
    return gold,dict(generator=sha(FIXTURE),size=len(gold),groups=groups,pairs=pairs,
                     overlaps=overlaps),sorted(set(errors))


def reserve(check=False):
    gold, info, errors = audit()
    require(not errors,f"overlap or invalid prompts: {errors}")
    raw = b"".join(map(encode,gold))
    if check:
        require(CHALLENGE.read_bytes()==raw, "changed challenge")
    else:
        require(not PLAN.exists() and not (BASE/"bench").exists(), "reserve before fitting")
        freeze(CHALLENGE,raw)
    info["sha256"] = sha(CHALLENGE)
    if check:
        require(read(MANIFEST)==info, "reservation changed")
    else:
        freeze(MANIFEST,encode(info))
    return info


if __name__=="__main__":
    _,counts,bad = audit()
    print(counts, bad)

