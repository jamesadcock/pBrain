"""Reconstruct the Q960 comparisons without invoking any model or reading test examples."""

import csv
import io
import math
from collections import Counter
from statistics import mean, stdev

import score
from .ablate import (BASE, LABELS, PLAN, audit, root, scored, screen_gate,
                     verify_primary)
from .audit import require
from .bench import diagnostics, stats
from .common import REPORT, atomic, digest, encode, read, sha
from .confirm import SEEDS
from .data import rows
from .pipeline import jobs

OUT = REPORT / BASE.name
MIB = 2**20
PAIRS = (("A960","Q960"), ("Q960","Q1152"), ("A960","Q1152"))
METRICS = ("exact_pct","action_pct","false_pct","p50_ms","p95_ms","correct_s",
           "rss_mib","train_s","val_nats","parameters","weight_mib","cache128_mib")


def distribution(values):
    require(len(values) in (1,3) and all(math.isfinite(v) for v in values), "seed count")
    return dict(mean=mean(values), sd=stdev(values) if len(values)>1 else None, values=values)


def summaries(records):
    return {k:distribution([r[k] for r in records]) for k in METRICS}


def collect_row(label, profile, seed, fixed):
    path = root(label,profile,seed)
    a = scored(path,profile)
    m = a["meta"]
    screen = profile == "screen"
    ref = rows("screen" if screen else "val")
    preds = score.load(path / ("predictions.jsonl" if screen else "val-predictions.jsonl"))
    q = diagnostics(ref, preds)
    tr = read(path/"training.json")
    log = score.load(path/"history.jsonl")
    ids = [r["id"] for r in ref]
    require(q == a["metrics"] and ids == [r["id"] for r in a["raw"]]
            and len(ids) == len(set(ids)) == (200 if screen else 1000), "predictions")
    hits, negative = set(), Counter()
    for g,p in zip(ref,preds,strict=True):
        flags = score.assess(g,p)
        if flags["exact"]:
            hits.add(g["id"])
        if not g["target"]["args"]:
            category = ("action" if flags["emitted_call"] else "exact" if flags["exact"]
                        else "invalid" if not flags["schema_valid"] else "other")
            negative[g["target"]["tool"],category] += 1
    require(sum(negative.values()) == q["no_call_count"] and
            sum(negative[k,"action"] for k in ("clarify","unsupported")) == q["false_call_count"],
            "negative outcomes")
    elapsed = [r["ns"] for r in a["raw"]]
    require(stats(elapsed) == a["summary"] and all(
        r["end_ns"]-r["start_ns"] == r["ns"] > 0 for r in a["raw"])
        and math.isclose(a["successes_s"], len(hits)*1e9/sum(elapsed)), "request timing")
    loss = read(path/"loss-1-0.json")
    for _,t,n in jobs(False)[2:]:
        f = read(path/f"fixed-{t}-{n}.json")
        s = f["summary"]
        fixed.append(dict(run=path.name, label=label, profile=profile, seed=seed,
                          threads=t, prefix=n, trials=len(f["raw"]),
                          prompt_bytes=f["prompt_live"],reserved_bytes=f["end_cache"]["reserved"],
                          prefill_ms=s["prefill_ns"]["median"]/1e6,
                          ttft_ms=s["ttft_ns"]["median"]/1e6, ttft_p95_ms=s["ttft_ns"]["p95"]/1e6,
                          decode_ms=s["decode_ns"]["median"]/1e6,decode_p95_ms=s["decode_ns"]["p95"]/1e6,
                          tokens_s=s["tokens_s"]["median"], rss_mib=f["meta"]["peak_rss"]/MIB,
                          startup_ms=f["meta"]["startup_ns"]/1e6,load_ms=f["meta"]["load_ns"]/1e6,
                          checkpoint=tr["checkpoint"],fixed_hash=f["meta"]["fixed"]))
    meta = dict(label=label, profile=profile, seed=seed, run=path.name, count=len(ids),
                exact=len(hits), exact_pct=100*len(hits)/len(ids),
                action_exact=q["counts"]["correct_calls"],actions=q["counts"]["calls"],
                action_pct=100*q["counts"]["correct_calls"]/q["counts"]["calls"],
                wrong_args=q["counts"].get("tool_right_wrong_args",0),
                false_calls=q["false_call_count"],negatives=q["no_call_count"],
                false_pct=q["false_call_rate"]*100,parameters=m["parameters"],
                weight_mib=m["weight_bytes"]/MIB, file_bytes=m["file_bytes"],
                cache128_mib=a["reserved"]/MIB, rss_mib=m["peak_rss"]/MIB,
                p50_ms=a["summary"]["median"]/1e6,p95_ms=a["summary"]["p95"]/1e6,
                mean_ms=a["summary"]["mean"]/1e6, correct_s=a["successes_s"],
                emitted=a["emitted"],startup_ms=m["startup_ns"]/1e6,first_call_ms=a["warmups"][0]["ns"]/1e6,
                train_s=tr["train_s"], val_nats=loss["nats"], ppl=loss["ppl"],
                updates=tr["steps"],inputs=tr["inputs"],labels=tr["labels"],
                trained_on=m["trained_on"],device=m["device"], precision=m["precision"],
                implementation=m["implementation"],runtime=m["torch"],threads=m["threads"],
                source=m["source"],checkpoint=tr["checkpoint"],tokenizer=m["data"]["hashes"]["tokenizer.json"],
                schedule=digest(encode([[r[k] for k in ("step","order","lr","micro","labels","inputs")] for r in log])),
                validation_ids=digest(encode(ids)),status=sha(path/"status.json"))
    meta.update({key+"_pct":100*v for key,v in q["rates"].items() if key!="exact"})
    meta.update({"exact_"+k:round(v["exact"]*v["n"]) for k,v in q["per_tool"].items()})
    meta.update({tool+"_"+kind:negative[tool,kind] for tool in ("clarify","unsupported")
                 for kind in ("action","invalid","other")})
    return meta,hits,q


def paired(a,b,hits_a,hits_b):
    require(all(a[k]==b[k] for k in ("seed","profile","count","schedule","validation_ids",
                "trained_on","device","precision","threads","tokenizer","runtime","updates","labels")),
            "unpaired observations")
    gained,lost = hits_b-hits_a,hits_a-hits_b
    require(len(gained)-len(lost)==b["exact"]-a["exact"],"paired count")
    return dict(seed=a["seed"], gained=len(gained), lost=len(lost),
                gained_ids=sorted(gained), lost_ids=sorted(lost),
                **{k:b[k]-a[k] for k in METRICS})


def assemble():
    require(verify_primary() == read(PLAN), "primary evidence changed")
    audit("screen",17)
    gate=screen_gate()
    require(gate==read(BASE/"screen-gate.json"), "gate changed")
    result = dict(gate=gate, plan=sha(PLAN), fixed=[], rows=[], measurements={})
    from .ablate_repeat import REPEAT, DONE, verify
    exploratory = REPEAT.exists()
    if exploratory:
        require(DONE.exists() and verify() == read(DONE), "incomplete replication")
        result["exploratory_plan"] = sha(REPEAT)
        result["exploratory_receipts"] = sha(DONE)
    profiles = ["screen", "confirm"] if gate["promote"] or exploratory else ["screen"]
    for profile in profiles:
        seeds = SEEDS if profile=="confirm" else (17,)
        if profile=="confirm" and not exploratory:
            for seed in seeds:
                audit(profile,seed)
        by, hits, details = {},{},{}
        for label in LABELS:
            for seed in seeds:
                r,h,q=collect_row(label,profile,seed,result["fixed"])
                by[label,seed]=r
                hits[label,seed]=h
                details[r["run"]]=q
                result["rows"].append(r)
        summary={k:summaries([by[k,s] for s in seeds]) for k in LABELS}
        pairs={}
        for a,b in PAIRS:
            ds=[paired(by[a,s],by[b,s],hits[a,s],hits[b,s]) for s in seeds]
            pairs[a+" → "+b]=dict(stats=summaries(ds),differences=ds)
        result["measurements"][profile]=dict(summary=summary,pairs=pairs,details=details)
    result["elapsed_s"] = {
        r["run"]:sum(read(f)["elapsed_s"] for f in
                     root(r["label"],r["profile"],r["seed"]).glob("*.receipt.json"))
        for r in result["rows"] if r["label"] == "Q960"
    }
    return result


def fmt(stat, digits=2, signed=False):
    value = format(stat["mean"], ("+" if signed else "") + f".{digits}f")
    if stat["sd"] is not None:
        value += f" ± {stat['sd']:.{digits}f}"
    return value


def performance(d, profile):
    summary = d["measurements"][profile]["summary"]
    lines = [
        "| Model | Parameters | FP32 MiB | 128-token cache (MiB) | Exact % | Actions exact % | False calls % | Median ms | p95 ms | Correct/s | Peak RSS MiB | Train s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("A960", "Q960", "Q1152"):
        s = summary[label]
        cells = [f"{s['parameters']['mean']:,}", f"{s['weight_mib']['mean']:.2f}",
                 f"{s['cache128_mib']['mean']:.2f}"]
        cells += [fmt(s[k]) for k in ("exact_pct","action_pct","false_pct","p50_ms",
                                      "p95_ms","correct_s","rss_mib","train_s")]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines += ["", "| Run | Exact | Actions exact | False calls | Valid tool, wrong args | Loss in nats | Median ms |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in d["rows"]:
        if r["profile"] != profile:
            continue
        parent = BASE.name + "/" if r["label"]=="Q960" else ""
        file = "requests-1-0.json" if profile=="screen" else "val-1-0.json"
        link = f"../../runs/{parent}{r['run']}/{file}"
        lines.append(f"| [{r['label']} · {r['seed']}]({link}) | {r['exact']}/{r['count']} | "
                     f"{r['action_exact']}/{r['actions']} | {r['false_calls']}/{r['negatives']} | "
                     f"{r['wrong_args']} | {r['val_nats']:.4f} | {r['p50_ms']:.2f} |")
    lines += ["", "Pairs subtract the left model from the right. Gains and losses count individual requests that changed exact-match status, in seed order.",
              "", "| Pair | Exact Δ pp | False calls Δ pp | Median Δ ms | Peak RSS Δ MiB | Gains / losses |",
              "|---|---:|---:|---:|---:|---|"]
    for name,pair in d["measurements"][profile]["pairs"].items():
        cells=[fmt(pair["stats"][k],signed=True) for k in ("exact_pct","false_pct","p50_ms","rss_mib")]
        cells.append(", ".join(f"{r['gained']}/{r['lost']}" for r in pair["differences"]))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def fixed_table(d):
    lines = ["## Fixed CPU workloads", "",
             "One thread, batch one. Values show the mean of the seed medians, with sample SD when repeated. Each worker used three warmups and 10 screen or 30 repeat trials. Live cache excludes the 32 extra positions reserved for forced decoding. Longer prefixes measure speed and storage only.",
             "", "| Profile | Model | Prefix | Live MiB | Reserved MiB | First token ms | Decode tokens/s |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for profile in d["measurements"]:
        for label in ("A960","Q960","Q1152"):
            for n in (128,2048):
                rs=[r for r in d["fixed"] if (r["profile"],r["label"],r["prefix"],r["threads"]) ==
                    (profile,label,n,1)]
                tt=distribution([r["ttft_ms"] for r in rs])
                rate=distribution([r["tokens_s"] for r in rs])
                lines.append(f"| {profile} | {label} | {n} | {rs[0]['prompt_bytes']/MIB:.2f} | "
                             f"{rs[0]['reserved_bytes']/MIB:.2f} | {fmt(tt)} | {fmt(rate,1)} |")
    return lines


def export(name, records):
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
    atomic(OUT/name,stream.getvalue().encode())


def render(d):
    lines = [
        "# pBrain · Does MQA need the wider feed-forward layer?",
        "",
        "**Keep Q1152 as the selected model.** The original screen rule declined Q960. "
        "The smaller model saves 1,179,648 parameters (11.68%) and 4.50 MiB of FP32 weights. "
        "The validation results below distinguish the effects of sharing KV heads and widening the feed-forward layer.",
        "",
        "[Per-run results](validation.csv) · [Fixed CPU work](fixed.csv) · "
        "[Paired IDs and diagnostics](ablation.json) · [Screen decision](../../runs/mqa-ffn-v1/screen-gate.json) · "
        "[Lab ledger](../../LAB.md)",
        "",
        "A960 has four key/value heads and a 960-wide feed-forward layer. Q960 shares one KV head across four queries at that same width. "
        "Q1152 uses the saved parameters to widen the feed-forward layer to 1,152. Only A960 and Q1152 have equal parameter counts. "
        "The experiment reuses their original measured rows and trains Q960 from scratch. All have 12 independent blocks.",
        "",
    ]
    if "confirm" in d["measurements"]:
        m = d["measurements"]["confirm"]
        pairs = m["pairs"]
        def delta(key,metric):
            return fmt(pairs[key]["stats"][metric],signed=True)
        lines += [
            "## Decisions from the three-seed validation comparison",
            "",
            "| Hypothesis | Change | Exact Δ pp | False-call Δ pp | Weight and latency cost | Uncertainty and decision |",
            "|---|---|---:|---:|---|---|",
        ]
        decisions = [
            ("KV sharing helps at fixed width","A960 → Q960","−4.50","Keep sharing. The change also reduces parameter count."),
            ("The extra FFN capacity helps MQA","Q960 → Q1152","+4.50","Keep the width for the selected model. Treat Q960 as a smaller research option."),
            ("Reallocating the dense budget helps","A960 → Q1152","0.00","Keep Q1152. Both the KV head count and FFN width change."),
        ]
        for hypothesis,key,weight,decision in decisions:
            v = pairs[key]["stats"]["exact_pct"]["values"]
            lines.append(f"| {hypothesis} | {key} | {delta(key,'exact_pct')} | "
                         f"{delta(key,'false_pct')} | {weight} MiB, {delta(key,'p50_ms')} ms | "
                         f"Exact improved in {sum(x>0 for x in v)}/3 seeds. {decision} |")
        lines += [
            "",
            "Positive exact differences are better. Negative false-call and latency differences are better. "
            "Values with ± show the mean and sample standard deviation of paired differences across three initialisations.",
            "",
            "## Exploratory repeats · 1,125 updates",
            "",
            "The screen decision stayed in force. Its large accuracy gain and false-call cost motivated "
            "[a separate follow-up](../../runs/mqa-ffn-v1/exploratory-plan.json) after inspecting the screen. "
            "This comparison uses validation only and makes no new final selection. "
            "Each run used three passes, 72,000 presentations and 1,234,029 supervised labels. "
            "Means and sample standard deviations use the same 1,000 requests at seeds 17, 29 and 43.",
            "",
            *performance(d,"confirm"),
            "",
            "### What changed on incomplete and unsupported requests",
            "",
            "Counts pool three seeds. Each row covers 375 cases, or the same 125 requests evaluated three times. A false call is a schema-valid action. An invalid response also fails exact match.",
            "",
            "| Model | Expected | Exact | False call | Invalid schema | Other non-call |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for label in ("A960","Q960","Q1152"):
            group=[r for r in d["rows"] if r["profile"]=="confirm" and r["label"]==label]
            for tool in ("clarify","unsupported"):
                keys=("exact_"+tool,tool+"_action",tool+"_invalid",tool+"_other")
                values=[sum(r[key] for r in group) for key in keys]
                require(sum(values)==375, "negative cohort")
                lines.append(f"| {label} | {tool} | "+" | ".join(map(str,values))+" |")
        lines += [
            "",
            "Q960 produced 49 fewer false calls than Q1152, but also 51 more invalid negative responses and 11 fewer correct clarifications. "
            "Q960 never gave the exact clarification response. Its lower false-call rate does not establish more reliable handling of incomplete requests. "
            "The direction of the false-call difference changed between seeds.",
            "",
            "On the 2,250 actionable cases, Q1152 gave 1,778 exact answers versus 1,690 for Q960 and 1,476 for A960. "
            "Among valid proposals with the right tool, wrong arguments accounted for 162, 210 and 326 failures respectively. "
            "The one-epoch accuracy advantage of Q960 over Q1152 reversed at every longer run. The schedules and scoring cohort both changed, so these measurements cannot isolate the effect of training longer.",
            "",
        ]
    lines += [
        "## Initial screen · 375 updates",
        "",
        "One pass over 24,000 training examples with 411,343 supervised labels. "
        "Seed 17 used 25 validation requests per tool and 50 negatives overall. "
        "These are separate runs with a shorter learning-rate schedule and different scoring cohort.",
        "",
        *performance(d,"screen"),
        "",
        "Q960 gained 45 exact matches over Q1152 but made ten additional false calls. "
        "Its 33/50 false calls exceeded the Q1152 allowance of 28 and the dense comparison limit of 31. "
        "The gate therefore dropped Q960 from automatic promotion. Close performance on one screen would not establish equivalence.",
        "",
        *fixed_table(d),
        "",
        "## Scope and next experiments",
        "",
        "The Apple M6 used FP32 MPS training and fresh FP32 CPU workers. Batches, supervised labels, learning-rate schedules and request IDs were paired within each profile and seed. "
        "Request timing includes tokenisation, greedy generation, decoding and parsing. RSS includes the Python process and allocator. "
        "Controls were measured earlier, so small latency differences can reflect system conditions. "
        "Training seconds cover the training loop. Worker totals including setup, export, loss, request and fixed-work measurement are in the JSON.",
        "",
        "These results describe synthetic commands with familiar values and unfamiliar wording. "
        "No model should execute actions unattended. Independent human commands and target-device testing remain necessary. No new test scoring was performed.",
        "",
        "Remaining prompt 12 experiments in expected-value order",
        "",
        "1. Share a four-layer MQA group across three uses. This directly targets model size while holding executed depth fixed. Measure independent caches, quality, peak RSS and latency.",
        "2. Compare a 256-token MQA window with full history if longer requests matter. Check RoPE offsets and bounded ring storage through 8,192 tokens. A separately trained retrieval task is needed to assess retention.",
        "3. Replace the hybrid S mixers with C at unchanged FFN widths, then vary state size to 16 and 64 separately. These isolate recurrence costs in a family that trailed MQA on validation.",
        "",
        "Rebuild with `python -m pBrain.ablation_report` in the project environment.",
    ]
    return "\n".join(lines)+"\n"


def report():
    data=assemble()
    export("validation.csv",data["rows"])
    export("fixed.csv",data["fixed"])
    atomic(OUT/"ablation.json",data)
    atomic(OUT/"ablation.md",render(data).encode())
    print(OUT, len(data["rows"]), "validation rows,",len(data["fixed"]),"fixed settings")


if __name__=="__main__":
    report()
