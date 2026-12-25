"""Count exact responses, unsafe actions and paired changes directly from the saved outputs."""
from collections import Counter, defaultdict
import score
from .audit import require
from .confirm import SEEDS
from .edit_bench import BENCH


def inspect(name, arm, gold, records):
    """Return per-seed and pooled counts without treating an invalid output as a correct rejection."""
    groups, pairs = defaultdict(Counter), defaultdict(Counter)
    per_seed, errors, flags = [], [], {}
    for s in SEEDS:
        matches = defaultdict(dict)
        lines = score.load(BENCH/name/f"{arm}-{s}"/"predictions.jsonl")
        counts = Counter()
        for g,p in zip(gold,lines,strict=True):
            require(g["id"]==p["id"], "unpaired intent")
            f = score.assess(g,p)
            exact = int(f["exact"])
            false = int(not g["target"]["args"] and f["emitted_call"])
            target = g["target"]["tool"]
            group = {"add_event":"create","clarify":"missing"}.get(target,g.get("group",target))
            counts.update(n=1, exact=exact, false=false, negatives=int(not g["target"]["args"]))
            counts[group+"_n"] += 1
            counts[group+"_ok"] += exact
            counts[group+"_false"] += false
            groups[group].update(n=1,exact=exact,false=false)
            if group=="missing" and g.get("domain"):
                groups["missing_"+g["domain"]].update(n=1,exact=exact,false=false)
            if group=="modify" and g.get("subtype"):
                groups["edit_"+g["subtype"]].update(n=1,exact=exact,false=false)
            if name=="challenge" and g.get("pair"):
                matches[g["pair"]][group] = exact
            flags[s,g["id"]] = (group, exact, false)
            if not exact:
                response = score.parse(p["text"])["tool"] if f["schema_valid"] else "invalid"
                errors.append(dict(id=g["id"],seed=s,prompt=g["prompt"],target=g["target"],
                                   group=group,output=p["text"],ended=p["ended"],response=response,false=false))
        if name=="challenge":
            require(len(matches)==144,"incomplete matched pairs")
            for items in matches.values():
                op, = [k for k in items if k!="create"]
                ok = items["create"]*items[op]
                pairs[op].update(n=1,exact=ok)
                counts["pair_ok"] += ok
                counts[op+"_pair_ok"] += ok
                counts[op+"_pair_n"] += 1
        rec, = [r for r in records if r["arm"]==arm and r["seed"]==s]
        require(all(counts[k]==rec[k] for k in ("n","exact","false","negatives"))
                and counts["create_ok"]==rec["add_event"] and counts["missing_ok"]==rec["clarify"]
                and counts["create_n"]==rec["events"], "inconsistent grouped counts")
        per_seed.append(dict(seed=s,**counts))
    return dict(groups=dict(groups),pairs=dict(pairs),seeds=per_seed,errors=errors), flags


def switches(before, after):
    require(before.keys()==after.keys(),"unpaired prompt keys")
    changes = defaultdict(Counter)
    for key,(group,ok,false) in before.items():
        kind, hit, unsafe = after[key]
        require(kind==group,"changed group")
        for bucket in (group,"all"):
            changes[bucket].update(fixed=int(hit>ok),lost=int(ok>hit),prevented=int(false>unsafe),
                                   introduced=int(false<unsafe))
    return dict(changes)

