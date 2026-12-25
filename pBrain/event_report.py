"""Rebuild the paired calendar comparison from local predictions and receipts."""
from collections import Counter
from statistics import mean, stdev

import score
from make_data import FIELDS
from .audit import require
from .common import REPORT, atomic, encode, read, sha
from .confirm import SEEDS
from . import event_bench
from .event_bench import ARMS, CHOICE
from .event_select import decision
from .event_train import BASE, PLAN, verify

OUT = REPORT / "mqa-calendar-v3"
NAMES = {"val": "Validation", "stress": "Earlier wording check", "challenge": "Fresh challenge"}
TOOLS = dict(add_event="Calendar event", set_alarm="Alarm", set_timer="Timer", set_heat="Heating",
             set_light="Lighting", add_item="Shopping", clarify="Clarify", unsupported="Unsupported")


def paired_diagnostics(name, result, evaluator=event_bench):
    """Count when changed decisions fixed a problem and when they created a new one."""
    gold, _ = evaluator.cohort_data(name)
    totals = {arm: Counter() for arm in ARMS}
    switches = Counter()
    per_label = Counter(r["target"]["tool"] for r in gold)
    for seed in SEEDS:
        predictions = [score.load(evaluator.BENCH/name/f"{arm}-{seed}"/"predictions.jsonl") for arm in ARMS]
        for g, a, b in zip(gold, *predictions, strict=True):
            require(a["id"] == b["id"] == g["id"], "unpaired predictions")
            expected = g["target"]["tool"]
            flags = [score.assess(g,p) for p in (a,b)]
            for arm, p, f in zip(ARMS,(a,b),flags,strict=True):
                t = totals[arm]
                if expected == "add_event":
                    if f["exact"]:
                        t["event_ok"] += 1
                    elif not f["schema_valid"] or not f["eos"]:
                        t["invalid_event"] += 1
                    elif f["tool_correct"]:
                        t["wrong_fields"] += 1
                        args = score.parse(p["text"])["args"]
                        for key, value in g["target"]["args"].items():
                            if args[key] != value:
                                t["wrong_" + key] += 1
                    elif f["emitted_call"]:
                        t["wrong_tool"] += 1
                    else:
                        t["refused_event"] += 1
                if not FIELDS[expected] and f["emitted_call"]:
                    t["false_" + expected] += 1
                    t["called_" + score.parse(p["text"])["tool"]] += 1
                if FIELDS[expected] and f["schema_valid"] and not f["emitted_call"]:
                    t["missed_action"] += 1
            if expected == "add_event":
                switches["events_gained"] += flags[1]["exact"] and not flags[0]["exact"]
                switches["events_lost"] += flags[0]["exact"] and not flags[1]["exact"]
            if not FIELDS[expected]:
                switches["prevented"] += flags[0]["emitted_call"] and not flags[1]["emitted_call"]
                switches["introduced"] += flags[1]["emitted_call"] and not flags[0]["emitted_call"]
    for arm in ARMS:
        trials = [x for x in result["records"] if x["arm"] == arm]
        t = totals[arm]
        require(t["event_ok"] == sum(x["add_event"] for x in trials) and
                sum(t[k] for k in ("event_ok", "invalid_event", "wrong_fields", "wrong_tool", "refused_event"))
                == sum(x["events"] for x in trials) and
                t["false_clarify"] + t["false_unsupported"] == sum(x["false"] for x in trials),
                "diagnostic count mismatch")
    return dict(by_arm=totals, changes=switches, per_label={k: v*len(SEEDS) for k,v in per_label.items()})


def combine(name, evaluator=event_bench):
    result = evaluator.results(name)
    path = evaluator.BENCH/name/"results.json"
    require(path.read_bytes() == encode(result), "changed cohort result")
    diag = paired_diagnostics(name, result, evaluator)
    combined = {}
    for arm in ARMS:
        trials = [r for r in result["records"] if r["arm"]==arm]
        require([r["seed"] for r in trials]==list(SEEDS), "bad seeds")
        totals = {k: sum(r[k] for r in trials) for k in
                  ("n","events","calls","negatives","exact","false","actions","wrong_arguments",*FIELDS)}
        for k, a, b in (("exact_pct","exact","n"),("event_pct","add_event","events"),
                        ("false_pct","false","negatives"),("action_pct","actions","calls")):
            totals[k] = 100 * totals[a] / totals[b]
            if k in trials[0]:
                totals[k+"_sd"] = stdev(r[k] for r in trials)
        for k in ("p50_ms","p95_ms","correct_s","peak_mib","val_nats","valid_schema_pct",
                  "valid_json_pct","eos_pct","tool_pct"):
            if k in trials[0]:
                totals[k] = mean(r[k] for r in trials)
        combined[arm] = totals
    return dict(sha256=sha(path), arms=combined, diagnostic=diag, records=result["records"],
                deltas={k:result[k] for k in ("exact_pp","event_pp","false_pp")},
                changes=[dict(seed=p["seed"], gained=len(p["gained"]), lost=len(p["lost"]))
                         for p in result["pairs"]])


def fraction(row, k, n):
    return f"{row[k]:,}/{row[n]:,} ({100*row[k]/row[n]:.2f}%)"


def comparison_tables(cohorts, revision):
    md = [
          "", "## Accuracy by evaluation set", "",
          "Each checkpoint answered every request once. Counts pool the same requests across seeds "
          "17, 29 and 43. The three sets have different class balances and are reported separately. "
          "The prior wording check informed development. Only the fresh challenge was held out for this follow-up.",
          "", "| Set | Model | Exact | Calendar exact | All actions exact | False calls |",
          "|---|---|---:|---:|---:|---:|"]
    for name, label in NAMES.items():
        for arm, model in zip(ARMS, ("v2", revision)):
            r = cohorts[name]["arms"][arm]
            md.append(f"| {label} | {model} | {fraction(r,'exact','n')} | {fraction(r,'add_event','events')} "
                      f"| {fraction(r,'actions','calls')} | {fraction(r,'false','negatives')} |")
    md.extend(["", "Higher exact match is better. Lower false-call rate is better. A false call is a "
               "schema-valid action on an incomplete or unsupported request, even without an end token. "
               "Exact match needs a valid response, the correct tool and all arguments, and an end token.",
               "", "## Paired changes", "",
               f"Values are percentage points for {revision} minus v2, with sample standard deviation across "
               "the three seed differences. These describe seed variability on shared examples.",
               "", "| Set | Exact | Calendar exact | False calls | Calendar fixed / lost | False calls prevented / introduced |",
               "|---|---:|---:|---:|---:|---:|"])
    for name, label in NAMES.items():
        c = cohorts[name]
        ch = c["diagnostic"]["changes"]
        dp = " | ".join(f"{d['mean']:+.2f} ± {d['sd']:.2f}" for d in c["deltas"].values())
        md.append(f"| {label} | {dp} | {ch['events_gained']} / {ch['events_lost']} | "
                  f"{ch['prevented']} / {ch['introduced']} |")
    md.extend(["", "## Seed results", "",
               f"Each pair shows v2 → {revision}. Counts use the denominators in the column labels below.",
               "", "| Set | Seed | Exact / requests | Calendar / events | False / negatives | Newly correct / wrong |",
               "|---|---:|---:|---:|---:|---:|"])
    for name,label in NAMES.items():
        c = cohorts[name]
        for i, change in enumerate(c["changes"]):
            a,b = c["records"][2*i:2*i+2]
            md.append(f"| {label} | {a['seed']} | {a['exact']} → {b['exact']} / {a['n']} | "
                      f"{a['add_event']} → {b['add_event']} / {a['events']} | "
                      f"{a['false']} → {b['false']} / {a['negatives']} | {change['gained']} / {change['lost']} |")
    md.extend(["", "## Calendar errors and false calls", "",
               "The first four columns of errors account for every missed calendar request. "
               "The final two columns count actions emitted where the required answer was a non-call.",
               "", "| Set | Model | Clarified or refused | Wrong fields | Other action | Invalid or unfinished | Should clarify | Should refuse |",
               "|---|---|---:|---:|---:|---:|---:|---:|"])
    for name,label in NAMES.items():
        for arm,model in zip(ARMS,("v2",revision)):
            t = cohorts[name]["diagnostic"]["by_arm"][arm]
            md.append(f"| {label} | {model} | {t['refused_event']} | {t['wrong_fields']} | {t['wrong_tool']} | "
                      f"{t['invalid_event']} | {t['false_clarify']} | {t['false_unsupported']} |")
    md.extend(["", "## Exact answers by tool", "", f"Each cell gives v2 → {revision} and the number of attempts.", "",
               "| Tool | Validation | Earlier wording check | Fresh challenge |", "|---|---:|---:|---:|"])
    for tool, label in TOOLS.items():
        cells = []
        for c in cohorts.values():
            a,b = (c["arms"][arm] for arm in ARMS)
            cells.append(f"{a[tool]} → {b[tool]} / {c['diagnostic']['per_label'][tool]}")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.extend(["", "## Local performance", "",
               "Each measurement used a fresh one-thread CPU process, FP32 weights, batch one and three "
               "disjoint warm-ups. Request latency includes tokenization, greedy decoding and parsing. "
               "Values below average the three seeds’ measurements. Response lengths can change. "
               "Peak memory is the process high-water mark before the separate validation loss pass.",
               "", "| Set | Model | Median ms | p95 ms | Correct/s | Peak MiB | Valid schema |",
               "|---|---|---:|---:|---:|---:|---:|"])
    for name,label in NAMES.items():
        for arm,model in zip(ARMS,("v2",revision)):
            r = cohorts[name]["arms"][arm]
            md.append(f"| {label} | {model} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
                      f"{r['correct_s']:.2f} | {r['peak_mib']:.1f} | {r['valid_schema_pct']:.2f}% |")
    a,b = (cohorts["val"]["arms"][arm] for arm in ARMS)
    md.extend(["", f"Mean validation loss changed from {a['val_nats']:.5f} to {b['val_nats']:.5f} nats "
               "per response token. Both models have 10,098,944 parameters and reserve 0.75 MiB "
               "for a 128-token cache.", "",
    ])
    return md


def pretty(data):
    choice, cohorts = data["decision"], data["cohorts"]
    version = choice["selected"]
    headline = ("V3 passed the predeclared comparison against the optimised v2 control."
                if choice["passed"] else "V2 remains the selected model under the predeclared criteria.")
    x, y = (cohorts["challenge"]["arms"][arm] for arm in ARMS)
    md = ["# Calendar accuracy and false calls", "", headline, "",
          f"On 240 fresh synthetic requests, exact match changed from **{x['exact_pct']:.2f}%** to "
          f"**{y['exact_pct']:.2f}%**. Calendar exact match changed from **{x['event_pct']:.2f}%** "
          f"to **{y['event_pct']:.2f}%**. Across the three seeds, the two models made "
          f"**{x['false']} and {y['false']} false calls** in {x['negatives']} no-action attempts.",
          "", "![Exact, calendar and false-call percentages across all three sets](comparison.svg)",
          "", "**Manual preview regression.** All three v3 checkpoints generated an add-event action for "
          "“Cancel book club on Monday at 19:00.” The [separate preview results](../../runs/mqa-calendar-v3/preview-checks.json) "
          "motivated a [follow-up comparison](../mqa-intent-v4/comparison.md)."]
    md.extend(comparison_tables(cohorts, "v3"))
    md.extend([
               "## Training and selection", "",
               "Each v3 run started from the matching verified v2 weights and a fresh AdamW optimizer. "
               "The 65,536-example fine-tune combined 15,360 replay examples, 28,672 complete commands, "
               "14,336 variants missing a required detail and 7,168 unsupported operations. "
               "The training examples varied field order, punctuation and capitalization. "
               "There were 1,024 additional updates per seed at batch 64, with 5% warm-up and "
               "cosine decay from 0.00024 to 0.000024. All weights were trained on the local Apple GPU.",
               "",
               "| Seed | Additional training (s) | Training tokens | Supervised tokens | Weights |",
               "|---|---:|---:|---:|---|"])
    for seed in SEEDS:
        r = data["training"][str(seed)]
        md.append(f"| {seed} | {r['train_s']:.1f} | {r['inputs']:,} | {r['labels']:,} | "
                  f"[v2](../../runs/mqa-accuracy-v2/mqa-views-{seed}-mps/model.pt) · "
                  f"[v3](../../runs/mqa-calendar-v3/seed-{seed}/model.pt) |")
    md.extend(["", choice["rule"], "", f"The rule selected **{version}**. Seed 17 was fixed for previews. "
               "The comparison used the final weights at each seed. Freshly measured v2 predictions "
               "matched every historical response on validation and the earlier wording check. "
               "All runs used the same greedy decoder with a 64-token limit. No repair or action dispatch ran.",
               "",
               "The fresh challenge consists of 60 complete events, 60 incomplete requests, "
               "60 unsupported operations and 12 examples for each of the other five actions. "
               "A separate model instance wrote the examples without seeing the prompts, training code "
               "or results. Two duplicate prompts were replaced before scoring. The frozen challenge "
               "has no normalized overlap with the training or previous evaluation inputs checked. "
               "The original released test split was unused. These synthetic results do not establish "
               "safety on real user requests.", "",
               "[Training plan](../../runs/mqa-calendar-v3/plan.json) · "
               "[Decision](../../runs/mqa-calendar-v3/selection.json) · "
               "[Challenge manifest](../../runs/mqa-calendar-v3/challenge-manifest.json) · "
               "[Comparison data](summary.json) · "
               "[Per-request evidence](../../runs/mqa-calendar-v3/bench/) · "
               "[Reproduction guide](../../LOCAL.md#calendar-focused-fine-tuning)", ""])
    return "\n".join(md)


def chart(cohorts, revision="v3"):
    """Show the three denominators separately on a common 0–100% scale."""
    ink, label = "#102E3E", "#475F6E"
    colors = {"control": "#687F94", "candidate": "#00786A"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="562" '
             'viewBox="0 0 1260 562" role="img" aria-labelledby="title desc">',
             '<title id="title">pBrain MQA performance by evaluation set</title>',
             '<desc id="desc">Paired percentages for the three seeds. The report table gives all counts.</desc>',
             '<rect width="1260" height="562" fill="#F7FAFB"/>',
             '<g font-family="Arial,Helvetica,sans-serif">']

    def text(x, y, value, size=18, color=ink, bold=False, align="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{700 if bold else 400}" text-anchor="{align}">{value}</text>')

    text(32,48,"pBrain   /   Calendar and false-call benchmark",31,ink,True)
    for arm, name, x in [("control","v2 control",883), ("candidate",revision+" fine-tune",1045)]:
        parts.append(f'<rect x="{x}" y="30" width="23" height="15" rx="3" fill="{colors[arm]}"/>')
        text(x+32,44,name,19,ink,True)
    text(33,82,"Three seeds per model   ·   Percentages pool the same requests across seeds   ·   All bars use a 0–100% scale",18,label)
    columns = [(300,"Exact match","exact_pct"),(618,"Calendar exact","event_pct"),(936,"False calls","false_pct")]
    text(32,138,"Evaluation set",21,ink,True)
    for x,title,key in columns:
        text(x,138,title+("   ↓" if key=="false_pct" else "   ↑"),21,ink,True)
    for i,(name,title) in enumerate(NAMES.items()):
        r = cohorts[name]
        y = 160+i*110
        parts.append(f'<path d="M32 {y}H1228" stroke="#CCD9DE"/>')
        text(32,y+46,title,21,ink,True)
        text(32,y+76,f'{r["records"][0]["n"]:,} requests',18,label)
        for x,_,metric in columns:
            for j,arm in enumerate(ARMS):
                v = r["arms"][arm][metric]
                top = y+25+j*34
                for width, fill in ((207,"#E2EAEE"),(2.07*v,colors[arm])):
                    parts.append(f'<rect x="{x}" y="{top}" width="{width:.3f}" height="18" rx="4" fill="{fill}"/>')
                text(x+290,top+16,f"{v:.1f}%",19,colors[arm],True,"end")
    parts.append('<path d="M32 490H1228" stroke="#CCD9DE"/>')
    text(32,529,"↑  Higher is better for exact matches.     ↓  Lower is better for false calls on incomplete or unsupported requests.",18,label)
    parts.append("</g></svg>")
    return "\n".join(parts).encode()


def main():
    choice = decision()
    require(CHOICE.read_bytes() == encode(choice), "selection changed")
    data = dict(decision=choice, plan=sha(PLAN),
                training={str(s):verify(s) for s in SEEDS},
                cohorts={name:combine(name) for name in NAMES})
    atomic(OUT/"summary.json",data)
    atomic(OUT/"comparison.svg",chart(data["cohorts"]))
    atomic(OUT/"comparison.md",pretty(data).encode())
    for name,c in data["cohorts"].items():
        print(name, [(r["exact"], r["add_event"], r["false"]) for r in c["arms"].values()])
    print(OUT/"comparison.md")


if __name__ == "__main__":
    main()

