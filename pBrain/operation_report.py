"""Verified operating comparison. V4 is the primary baseline and v3 is a reference."""
from collections import Counter, defaultdict
from . import operation_train as first, recovery_train as second, recovery_select as final
from . import operation_bench as original, recovery_bench as refined
from statistics import mean, stdev

import score
from make_data import FIELDS
from .audit import require
from .common import REPORT, atomic, encode, read, sha
from .confirm import SEEDS
from .event_report import fraction, paired_diagnostics, TOOLS
from . import operation_bench as bench
from .operation_select import decision, MANIFEST
from .operation_train import PLAN, verify

OUT = REPORT/"mqa-operations-v5"
NAMES = {"val":"Validation", "stress":"Wording", "intent":"Calendar intent", "challenge":"Fresh challenge"}
ROLES = {"reference":"v3", "control":"v4", "candidate":"v5"}
GROUPS = {"create":"Create an event", "cancel":"Cancel or delete", "modify":"Change an event",
          "query":"Calendar question", "missing":"Missing details", "unrelated":"Other unsupported",
          "action":"Other supported actions"}


def pool(records):
    require([r["seed"] for r in records] == list(SEEDS), "incomplete trials")
    totals={key:sum(r[key] for r in records) for key in
            ("n","events","calls","negatives","exact","false","actions","wrong_arguments",*FIELDS)}
    for metric, field, base in (("exact_pct","exact","n"),("event_pct","add_event","events"),
                                ("false_pct","false","negatives"),("action_pct","actions","calls")):
        rates=[100*r[field]/r[base] for r in records]
        totals[metric]=100*totals[field]/totals[base]
        totals[metric+"_sd"]=stdev(rates)
    for key in ("p50_ms","p95_ms","correct_s","peak_mib","val_nats","valid_schema_pct",
                "valid_json_pct","eos_pct","tool_pct","model_bytes"):
        if key in records[0]:
            totals[key]=mean(r[key] for r in records)
    return totals


def matched(gold, arm):
    counts=defaultdict(Counter)
    paired=defaultdict(Counter)
    for seed in SEEDS:
        path=bench.BENCH/"challenge"/f"{arm}-{seed}"/"predictions.jsonl"
        matches=defaultdict(dict)
        for g,p in zip(gold,score.load(path),strict=True):
            require(g["id"]==p["id"],"unpaired challenge")
            f=score.assess(g,p)
            group=g["group"]
            c=counts[group]
            c["n"]+=1
            c["exact"]+=int(f["exact"])
            c["false"]+=int(not g["target"]["args"] and f["emitted_call"])
            if g.get("pair"):
                matches[g["pair"]][group]=f
        for outputs in matches.values():
            yes=outputs["create"]
            op=next(k for k in outputs if k!="create")
            no=outputs[op]
            c=paired[op]
            c["n"]+=1
            c["both_exact"]+=int(yes["exact"] and no["exact"])
            c["correct_creation_and_no_call"]+=int(yes["exact"] and not no["emitted_call"])
    return dict(groups=dict(counts), pairs=dict(paired))


def collect():
    choice=decision()
    require(bench.CHOICE.read_bytes()==encode(choice),"changed v5 selection")
    cohorts={}
    challenge={}
    for name in NAMES:
        result=bench.results(name)
        file=bench.BENCH/name/"results.json"
        require(file.read_bytes()==encode(result), "changed benchmark")
        records=result["reference"]+result["records"]
        require(len(records)==9,"incomplete benchmark")
        arms={k:pool([r for r in records if r["arm"]==k]) for k in ROLES}
        diag=paired_diagnostics(name,result,bench)
        deltas={k:result[k] for k in ("exact_pp","event_pp","false_pp")}
        v4,v5=arms["control"],arms["candidate"]
        switches=diag["changes"]
        require(v4["false"]-v5["false"]==switches["prevented"]-switches["introduced"]
                and v5["add_event"]-v4["add_event"]==switches["events_gained"]-switches["events_lost"],
                "incorrect paired changes")
        cohorts[name]=dict(arms=arms,records=records,paired=diag,deltas=deltas,sha256=sha(file),
                           vs_v3_events=v5["add_event"]-arms["reference"]["add_event"])
        if name=="challenge":
            gold,_=bench.cohort_data(name)
            for arm in ROLES:
                challenge[arm]=matched(gold,arm)
                m=challenge[arm]
                require(sum(c["n"] for c in m["pairs"].values())==132 and
                        all(sum(c[k] for c in m["groups"].values())==arms[arm][k]
                            for k in ("n","exact","false")), "challenge groups do not reconcile")
    frozen = final.decision()
    require(frozen==read(final.CHOICE) and frozen["selected"]==ROLES["candidate"], "wrong finalist")
    development={}
    for label,engine in [("v5",original),("v5.1",refined)]:
        development[label]={k:pool([r for r in read(engine.BENCH/k/"results.json")["records"]
                                  if r["arm"]=="candidate"]) for k in engine.KNOWN}
    return dict(final_decision=frozen,development=development,
                first_training={str(s):first.verify(s) for s in SEEDS},
                second_training={str(s):second.verify(s) for s in SEEDS},
                choice=choice, selection=sha(bench.CHOICE), manifest=sha(PLAN), cohorts=cohorts,
                challenge=challenge, fixture=read(MANIFEST),training={str(s):verify(s) for s in SEEDS})


def pretty(data):
    sets,choice,challenge=data["cohorts"],data["choice"],data["challenge"]
    reference,control,candidate=(sets["challenge"]["arms"][arm] for arm in ROLES)
    selected=choice["selected"].upper()
    out=["# MQA v5 · Calendar operations and false calls","",
         f"**{selected} passed selection**" if choice["passed"] else "**V4 retained under the development rule**",
         "",
         f"On the fresh 360-request challenge, v4 and v5 made **{control['false']} and {candidate['false']} false calls** "
         f"in {control['negatives']} no-action attempts. V5 handled **{candidate['add_event']}/{candidate['events']}** "
         f"calendar creations correctly, compared with {control['add_event']} for v4 and {reference['add_event']} for v3. "
         "Each of the 360 unique requests was answered by all three seed checkpoints per version.",
         "", "![Accuracy, calendar creation and false-call rates by model](comparison.svg)", "",
         "## Benchmark results", "",
         "V4 is the matched control. V3 is the calendar reference. The three known cohorts informed development. "
         "The last cohort was scored after the decision was frozen. Results are kept separate because the sets "
         "have different mixes of requests.",
         "", "| Set | Version | Exact responses | Calendar creations | All actions correct | False calls |",
         "|---|---|---:|---:|---:|---:|"]
    for name,title in NAMES.items():
        for arm,label in ROLES.items():
            r=sets[name]["arms"][arm]
            out.append(f"| {title} | {label} | {fraction(r,'exact','n')} | {fraction(r,'add_event','events')} | "
                       f"{fraction(r,'actions','calls')} | {fraction(r,'false','negatives')} |")
    out.extend(["","Exact match requires a valid JSON response, the right operation, every argument correct and "
                "an end token. A false call is a schema-valid action on an incomplete or unsupported request, "
                "even if the model omitted the end token. Correctly declining a request and asking for clarification "
                "are different answers. Either avoids a false call.","",
                "## Fresh challenge by operation", "",
                "Paired cells below give v4 → v5 counts. The number of attempts includes all three seeds.", "",
                "| Request type | Attempts | Exact | False calls |", "|---|---:|---:|---:|"])
    for group,title in GROUPS.items():
        a,b=(challenge[k]["groups"][group] for k in bench.ARMS)
        false="—" if group in ("create","action") else f"{a['false']} → {b['false']}"
        out.append(f"| {title} | {b['n']} | {a['exact']} → {b['exact']} | {false} |")
    out.extend(["","### Matched calendar pairs", "",
                "The title, day and time are identical within each pair. A pair is correct only if the model "
                "both creates the requested event and returns the expected refusal for the contrasting operation.",
                "", "| Opposing request | Pairs across seeds | v3 | v4 | v5 |","|---|---:|---:|---:|---:|"])
    for group in ("cancel","modify","query"):
        parts=[challenge[arm]["pairs"][group] for arm in ROLES]
        out.append(f"| {GROUPS[group]} | {parts[0]['n']} | "+" | ".join(str(x["both_exact"]) for x in parts)+" |")
    out.extend(["","## Changes against v4", "",
                "Values are v5 minus v4 in percentage points, with sample standard deviation across the three "
                "paired seeds. Positive accuracy and negative false-call differences are improvements. "
                "Seed variability on the same examples does not measure uncertainty for new users.",
                "", "| Set | Exact | Calendar exact | False calls | Events gained / lost | False calls prevented / added |",
                "|---|---:|---:|---:|---:|---:|"])
    for name,title in NAMES.items():
        c=sets[name]
        pp=" | ".join(f"{c['deltas'][k]['mean']:+.2f} ± {c['deltas'][k]['sd']:.2f}"
                      for k in ("exact_pp","event_pp","false_pp"))
        t=c["paired"]["changes"]
        out.append(f"| {title} | {pp} | {t['events_gained']} / {t['events_lost']} | {t['prevented']} / {t['introduced']} |")
    out.extend(["","## Results by seed", "",
                "The calendar counts show v3, v4 and v5 in order. Other columns show the v4 control and v5.",
                "", "| Set | Seed | Exact v4 → v5 | Events v3 / v4 / v5 | False calls v4 → v5 |",
                "|---|---:|---:|---:|---:|"])
    for name,title in NAMES.items():
        for seed in SEEDS:
            ref,a,b=[next(r for r in sets[name]["records"] if r["seed"]==seed and r["arm"]==arm) for arm in ROLES]
            out.append(f"| {title} | {seed} | {a['exact']} → {b['exact']} of {a['n']} | "
                       f"{ref['add_event']} / {a['add_event']} / {b['add_event']} of {a['events']} | "
                       f"{a['false']} → {b['false']} of {a['negatives']} |")
    out.extend(["", "## Correct responses by tool", "",
                "Counts give v4 → v5 and the total number of attempts.",
                "", "| Tool | Validation | Wording | Calendar intent | Fresh challenge |", "|---|---:|---:|---:|---:|"])
    for tool,title in TOOLS.items():
        cells=[]
        for k in NAMES:
            c=sets[k]
            a,b=[c["arms"][arm] for arm in bench.ARMS]
            cells.append(f"{a[tool]} → {b[tool]} of {c['paired']['per_label'][tool]}")
        out.append(f"| {title} | "+" | ".join(cells)+" |")

    out.extend(["", "## Remaining calendar errors", "",
                "An incorrectly refused creation did not trigger an action. A wrong argument indicates "
                "that the model attempted a creation but failed to copy at least one field correctly.",
                "", "| Set | Model | Wrongly refused | Wrong arguments | Wrong tool | Invalid or incomplete response |",
                "|---|---|---:|---:|---:|---:|"])
    for name,title in NAMES.items():
        for arm in bench.ARMS:
            c=sets[name]["paired"]["by_arm"][arm]
            out.append(f"| {title} | {ROLES[arm]} | {c['refused_event']} | {c['wrong_fields']} | "
                       f"{c['wrong_tool']} | {c['invalid_event']} |")
    out.extend(["", "## Local inference", "",
                "All nine fresh runs used the same single-threaded FP32 CPU worker, with a new process per "
                "checkpoint and three warm-ups before timing. Model order rotated across seeds. The table "
                "reports the mean of the three seed measurements, including the mean of each seed’s latency "
                "percentile. Latencies include tokenisation and greedy decoding. Output lengths can vary.",
                "", "| Version | Median | p95 | Correct responses/s | Peak process MiB | Valid schema |",
                "|---|---:|---:|---:|---:|---:|"])
    for arm,label in ROLES.items():
        r=sets["challenge"]["arms"][arm]
        out.append(f"| {label} | {r['p50_ms']:.2f} ms | {r['p95_ms']:.2f} ms | {r['correct_s']:.2f} | "
                   f"{r['peak_mib']:.1f} | {r['valid_schema_pct']:.2f}% |")
    out.extend(["", "## Development passes", "",
                "After the first pass, the most common calendar error on the earlier wording and intent sets "
                "was refusing a valid creation. The follow-up used training examples with informal phrasing, "
                "title-first requests and corrected times. Both passes used the known sets during development. "
                "Only the selected version was scored on the fresh challenge.",
                "", "| Set | Pass | Exact responses | Calendar creations | False calls |",
                "|---|---|---:|---:|---:|"])
    for name in original.KNOWN:
        for label in ("v5","v5.1"):
            r=data["development"][label][name]
            out.append(f"| {NAMES[name]} | {label} | {fraction(r,'exact','n')} | "
                       f"{fraction(r,'add_event','events')} | {fraction(r,'false','negatives')} |")
    out.extend(["", "V5.1 matched v3 on the intent set and exceeded it on wording. It failed one condition. "
                "Seed 43 invented a Tuesday for “put team meeting in the diary at 00:00”, producing one false "
                "call on validation where v4 and v5 had none. V5 remains the selected preview. The 360-request "
                "challenge was reserved for the winning candidate and its two comparators, so there is no "
                "fresh score for v5.1.",
                "", "V5.1 continued each v5 checkpoint for 256 more updates on 16,384 examples. "
                "These included 6,144 informal creations, 3,072 contrasting calendar operations, 3,072 shopping "
                "requests and removals, and 4,096 examples replayed from v5.",
                "", "The first and second passes used "
                f"{sum(x['train_s'] for x in data['first_training'].values()):.1f} and "
                f"{sum(x['train_s'] for x in data['second_training'].values()):.1f} seconds of local GPU time "
                "respectively, summed across the three seeds.",
                "", "[First decision](../../runs/mqa-operations-v5/selection.json) · "
                "[Follow-up decision](../../runs/mqa-recovery-v5-1/selection.json)",
                "", "## Training and selection", "",
                "Each 10,098,944-parameter model started from its own v4 checkpoint. One pass through "
                "65,536 examples included 12,288 matched calendar pairs, 4,096 incomplete calendar requests, "
                "20,480 examples for other tasks and 16,384 examples replayed from prior training. "
                "Each seed used 1,024 FP32 MPS updates with a fresh AdamW optimizer, batch size 64 and "
                "microbatch size 8. Only the final checkpoint was evaluated. The architecture, tokenizer "
                "and decoder stayed fixed. There is no output repair or refusal filter.",
                "", "| Seed | Training time | v5 export | Validation loss, nats/token |",
                "|---:|---:|---|---:|"])
    for seed in SEEDS:
        m=data["training"][str(seed)]
        row=next(r for r in sets["val"]["records"] if r["arm"]=="candidate" and r["seed"]==seed)
        out.append(f"| {seed} | {m['train_s']:.1f} s | [Weights](../../runs/mqa-operations-v5/"
                   f"seed-{seed}/model.pt) | {row['val_nats']:.6f} |")
    out.extend(["", read(original.PLAN)["rule"], "", data["final_decision"]["rule"], "",
                f"The preview check passed {choice['preview_exact']}/9 times. "
                "V4 and v3 results on the three known sets were verified and rescored from the original "
                "journals, including checks of the prompts, warm-ups and checkpoint digests. "
                "All v5 predictions were generated locally. All three versions were freshly measured on the "
                "360 requests after selection. Each version answered the same requests across seeds.",
                "",
                "The challenge uses the same fixed 24-title calendar vocabulary as training. It tests new wording "
                "and combinations within that vocabulary. The independent synthetic challenge has no normalised prompt overlap with the checked "
                "training and development sets or earlier challenges. Similar language can still recur. "
                "These results do not establish performance on real users. The original test split was "
                "excluded. Every output was a preview and no action was executed.",
                "", "[Reproduction guide](../../LOCAL.md#v5-calendar-operations) · "
                "[Plan](../../runs/mqa-operations-v5/plan.json) · "
                "[Decision](../../runs/mqa-operations-v5/selection.json) · "
                "[Challenge audit](../../runs/mqa-operations-v5/challenge-manifest.json) · "
                "[Trial journals](../../runs/mqa-operations-v5/bench/) · [Full scores](summary.json)", ""])
    return "\n".join(out)


def chart(data):
    """Render exact count labels with zero-based scales for the fresh comparison."""
    arms=data["cohorts"]["challenge"]["arms"]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="366" viewBox="0 0 1100 366" '
         'role="img" aria-labelledby="title desc">',
         '<title id="title">MQA results on 360 fresh requests</title>',
         '<desc id="desc">Three seeds per version. Exact match and calendar accuracy should rise. '
         'False calls should fall. The false-call chart uses a separate scale.</desc>',
         '<rect width="1100" height="366" rx="14" fill="#f5f8fa"/>',
         '<g font-family="Arial, sans-serif" fill="#153247">',
         '<text x="28" y="43" font-size="25" font-weight="bold">Calendar operations</text>',
         '<text x="28" y="70" font-size="15">360 fresh requests × 3 seeds per version</text>']
    colors={"reference":"#869cad","control":"#344e7a","candidate":"#087765"}
    for i,(role,title) in enumerate(zip(ROLES,["v3 reference","v4 control","v5 candidate"])):
        x=624+i*150
        svg.extend([f'<circle cx="{x}" cy="54" r="6" fill="{colors[role]}"/>',
                    f'<text x="{x+13}" y="59" font-size="15">{title}</text>'])
    for i,(metric,title,denom) in enumerate([("exact_pct","Exact responses","n"),
                                            ("event_pct","Calendar creations","events"),
                                            ("false_pct","False calls","negatives")]):
        x=22+357*i
        upper=100 if i!=2 else min(100,10*(1+int(max(r[metric] for r in arms.values())//10)))
        total=arms["candidate"][denom]
        subtitle=["All requests","Creation requests","No-action requests"][i]
        svg.extend([f'<rect x="{x}" y="94" width="342" height="250" fill="white" rx="10"/>',
                    f'<text x="{x+17}" y="128" font-weight="bold" font-size="19">{title}</text>',
                    f'<text x="{x+17}" y="153" fill="#4f6571" font-size="14">{subtitle} · {total:,} attempts</text>'])
        for j,(role,label) in enumerate(ROLES.items()):
            y=178+42*j
            val=arms[role][metric]
            svg.extend([f'<text x="{x+17}" y="{y+15}" font-size="15">{label}</text>',
                        f'<rect x="{x+49}" y="{y}" width="197" height="19" rx="3" fill="#edf1f4"/>',
                        f'<rect x="{x+49}" y="{y}" width="{197*val/upper:.3f}" height="19" rx="3" fill="{colors[role]}"/>',
                        f'<text x="{x+325}" y="{y+15}" font-size="15" text-anchor="end">{val:.2f}%</text>'])
        direction="Lower" if i==2 else "Higher"
        svg.append(f'<text x="{x+17}" y="322" fill="#4f6571" font-size="14">{direction} is better · Scale 0–{upper}%</text>')
    return ("\n".join(svg+["</g></svg>",""])).encode()


def main():
    data=collect()
    atomic(OUT/"comparison.svg",chart(data))
    atomic(OUT/"summary.json",data)
    atomic(OUT/"comparison.md",pretty(data).encode())
    print(OUT/"comparison.md")


if __name__=="__main__":
    main()

