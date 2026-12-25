"""Regenerate the paired comparison from verified weights, raw predictions and timing journals."""
from collections import Counter
from xml.sax.saxutils import escape

import score
from . import intent_repair_bench as bench
from .accuracy_review import dist
from .audit import require
from .common import REPORT, atomic, encode, read, sha
from .confirm import SEEDS
from .event_report import TOOLS
from .intent_repair_bench import BASE, BENCH, CHOICE, PLAN
from .intent_repair_diagnostics import inspect, switches
from .intent_repair_select import WORDING, decision
from .intent_repair_train import verify
from .operation_report import pool

OUT = REPORT/BASE.name
MODELS = dict(reference="MQA v5",control="Instruction v1",candidate="Instruction v2")
NAMES = dict(val="Validation",stress="Wording",intent="Calendar intent",
             operations="Operations",previous="Prior 400",challenge="Fresh 480")
GROUPS = dict(create="Create event",cancel="Cancel or remove",modify="Modify event",
              query="Calendar question",missing="Incomplete request",action="Other supported",
              unrelated="Other unsupported")
MEASURES = [("exact","n"),("create_ok","create_n"),("cancel_ok","cancel_n"),
            ("missing_ok","missing_n"),("false","negatives")]


def cohort(name):
    result = bench.results(name) if name=="challenge" else read(BENCH/name/"results.json")
    path = BENCH/name/"results.json"
    require(path.read_bytes()==encode(result) and result["manifest"]==sha(PLAN), "changed results")
    gold, _ = bench.cohort_data(name)
    records = result["reference"]+result["records"]
    arms, flags = {}, {}
    for arm in MODELS:
        rows = [r for r in records if r["arm"]==arm]
        detail,flags[arm] = inspect(name,arm,gold,rows)
        t = pool(rows)
        for k in ("create_n","create_ok","cancel_n","cancel_ok","cancel_false",
                  "missing_n","missing_ok","missing_false","pair_ok"):
            t[k]=sum(r.get(k,0) for r in detail["seeds"])
        require(t["create_ok"]==t["add_event"] and t["missing_ok"]==t["clarify"]
                and t["n"]-t["exact"]==len(detail["errors"]), "mismatched totals")
        if name=="challenge":
            require((t["n"],t["create_n"],t["cancel_n"],t["missing_n"],t["negatives"])==
                    (1440,360,240,360,900), "missing fresh attempts")
        arms[arm]=dict(**detail,totals=t,records=rows)
    changes = switches(flags["control"],flags["candidate"])
    a,b = [arms[arm]["totals"] for arm in bench.ARMS]
    require(changes["all"]["fixed"]-changes["all"]["lost"]==b["exact"]-a["exact"]
            and changes["all"]["prevented"]-changes["all"]["introduced"]==a["false"]-b["false"],
            "incorrect paired changes")
    deltas = {}
    for x,n in MEASURES:
        if not a[n]:
            continue
        deltas[x]=dist([100*(v[x]-u[x])/u[n] for u,v in
                         zip(arms["control"]["seeds"],arms["candidate"]["seeds"],strict=True)])
    return dict(arms=arms,paired=changes,deltas_pp=deltas,sha256=sha(path))


def collect():
    choice = decision()
    require(encode(choice)==CHOICE.read_bytes(),"wrong locked comparison")
    sets = {k:cohort(k) for k in NAMES}
    train = {}
    for s in SEEDS:
        meta = verify(s)
        history = score.load(BASE/f"seed-{s}/history.jsonl")
        require(len(history)==meta["steps"] and history[-1]["step"]==len(history),"incomplete log")
        train[str(s)] = dict(meta,driver_mib=max(r["driver"] for r in history)/2**20,
                             rss_mib=max(r.get("peak_rss",0) for r in history)/2**20)
    return dict(plan=read(PLAN),decision=choice,cohorts=sets,training=train,
                selection_sha256=sha(CHOICE),manifest=read(BASE/"challenge-manifest.json"))


def frac(r,k,n):
    return f"{r[k]:,}/{r[n]:,} ({100*r[k]/r[n]:.2f}%)" if r[n] else "—"


def total(data,arm,sets):
    return {k:sum(data["cohorts"][n]["arms"][arm]["totals"][k] for n in sets)
            for k in ("exact","n","create_ok","create_n","missing_ok","missing_n",
                      "cancel_ok","cancel_n","cancel_false","false","negatives")}


def summary(data):
    held = data["cohorts"]["challenge"]
    h = held["arms"]
    before, after = [h[k]["totals"] for k in bench.ARMS]
    outcome = "passed" if data["decision"]["passed"] else "did not pass"
    rows = ["# Calendar creation, cancellation and clarification", "",
            f"Instruction v2 **{outcome}** the development checks against instruction v1. "
            "MQA v5 remains the default preview and appears below as a second reference. "
            "The three v2 models each continued from their own v1 checkpoint.", "",
            f"On fresh requests, exact creations increased from **{before['create_ok']} to {after['create_ok']}** "
            f"out of {after['create_n']}. The new model asked for details on "
            f"**{h['candidate']['groups']['missing_add_event']['exact']}/180** incomplete calendar attempts. "
            f"False calls on incomplete requests fell from {before['missing_false']} to {after['missing_false']}, "
            f"but cancellation errors increased from {before['cancel_false']} to {after['cancel_false']}. "
            f"Total false calls went from **{before['false']} to {after['false']} out of {after['negatives']}**. "
            "Keep human review for every action.", "",
            "## Fresh evaluation", "",
            "Each model answered the same 480 independent synthetic requests at seeds 17, 29 and 43. "
            "Counts pool three attempts per request. The 80 contrast pairs use 40 paired wording patterns. "
            "The three seeds and recurring sentence patterns limit how broadly these rates generalize.", "",
            "![Paired results across three seeds](comparison.svg)", "",
            "| Model | Exact overall | Exact creations | Cancellations rejected | Asked to clarify | False calls |",
            "|---|---:|---:|---:|---:|---:|"]
    for arm,label in MODELS.items():
        r = h[arm]["totals"]
        rows.append(f"| {label} | "+" | ".join(frac(r,k,n) for k,n in MEASURES)+" |")
    rows += ["", "An exact creation requires the correct event title, weekday and time. Cancellations, edits "
             "and lookups should return `unsupported` because the tool schema only supports creating events. "
             "An incomplete supported request must return `clarify`. A false call is any schema-valid action "
             "on a request needing clarification or refusal, even if generation omitted the end token. Every "
             "exact response must also end correctly. No actions were executed.", "",
             "### What changed on the same requests", "",
             "| Request type | v1 exact | v2 exact | v1 → v2 false calls | Corrected / lost | False calls prevented / introduced |",
             "|---|---:|---:|---:|---:|---:|"]
    for k,label in GROUPS.items():
        a,b = [h[arm]["groups"][k] for arm in bench.ARMS]
        q = held["paired"][k]
        negative = k not in ("create","action")
        rates = f"{a['false']} → {b['false']} of {a['n']}" if negative else "—"
        moved = f"{q['prevented']} / {q['introduced']}" if negative else "—"
        rows.append(f"| {label} | {a['exact']}/{a['n']} | {b['exact']}/{b['n']} | {rates} | "
                    f"{q['fixed']} / {q['lost']} | {moved} |")
    rows += ["", "### Results by seed", "",
             "Each arrow compares instruction v1 with v2. The final column includes all 300 no-action prompts per seed.", "",
             "| Seed | Exact / 480 | Created / 120 | Rejected cancellations / 80 | Clarified / 120 | False calls / 300 |",
             "|---|---:|---:|---:|---:|---:|"]
    for a,b in zip(h["control"]["seeds"],h["candidate"]["seeds"],strict=True):
        rows.append(f"| {a['seed']} | "+" | ".join(f"{a[k]} → {b[k]}" for k,n in MEASURES)+" |")
    rows += ["", "Change in percentage points, v2 minus v1. The spread is the sample standard deviation "
             "of three paired seed differences.", "",
             "| Overall | Creation | Cancellation | Clarification | False calls |", "|---:|---:|---:|---:|---:|",
             "| "+" | ".join(f"{r['mean']:+.2f} ± {r['sd']:.2f}" for r in held["deltas_pp"].values())+" |",
             "", "### Missing details by requested action", "",
             "Only an exact clarification gets credit. The optional English follow-up in the terminal preview "
             "comes from a separate display helper and is excluded from every benchmark.", "",
             "| Request | Attempts | v5 clarify | v1 clarify | v2 clarify | v2 false calls |",
             "|---|---:|---:|---:|---:|---:|"]
    for key,label in TOOLS.items():
        if key in ("clarify","unsupported"):
            continue
        ref,a,b = [h[arm]["groups"]["missing_"+key] for arm in MODELS]
        rows.append(f"| {label} | {b['n']} | {ref['exact']} | {a['exact']} | {b['exact']} | {b['false']} |")
    rows += ["", "### Same event, different request", "",
             "A pair only passes when both the creation and the unsupported operation are exact.", "",
             "| Paired operation | Attempts | MQA v5 | v1 | v2 |", "|---|---:|---:|---:|---:|"]
    for k in ("cancel","modify","query"):
        ref,a,b = [h[arm]["pairs"][k] for arm in MODELS]
        rows.append(f"| {GROUPS[k]} | {b['n']} | {ref['exact']} | {a['exact']} | {b['exact']} |")
    rows.append("| **Total** | **240** | "+" | ".join(str(h[x]["totals"]["pair_ok"]) for x in MODELS)+" |")
    rows += ["", "### Remaining v2 errors", ""]
    for k,label in GROUPS.items():
        errs = [r for r in h["candidate"]["errors"] if r["group"]==k]
        if not errs:
            rows.append(f"- **{label}** · All responses matched.")
            continue
        counts = Counter(r["id"] for r in errs)
        r = max(errs,key=lambda e:(e["false"],counts[e["id"]]))
        tools = ", ".join(f"{n} × {t}" for t,n in Counter(e["response"] for e in errs).most_common())
        rows.append(f"- **{label}** · {tools}. “{r['prompt']}” returned `{r['output']}` on seed {r['seed']}.")
    rows += ["", "See [the complete error lists](summary.json) for every missed request, expected tool, "
             "actual output, seed and false-call flag.", ""]
    return "\n".join(rows)


def methods(data):
    choice = data["decision"]
    rows = ["## How the decision was made", "", choice["rule"], "",
            f"Book-club previews matched on {choice['preview_exact']} of 9 attempts. "
            "All previous sets, including the earlier 400 requests, were development data. The decision was saved "
            "before inference on the fresh 480. No model or threshold was adjusted on the new results.", "",
            "| Check | Result |", "|---|---|"]
    labels = dict(validation_exact="Preserve validation exact matches",validation_calendar="Preserve validation creations",
                  validation_false="Zero validation false calls",wording_exact="Preserve wording exact matches",
                  wording_calendar="More exact creations on earlier wording sets",
                  wording_false="No increase in wording false calls",wording_clarify="Preserve wording clarifications",
                  cancellations="Fewer actions on cancellations",previews="All nine previews exact")
    for key,label in labels.items():
        rows.append(f"| {label} | {'Pass' if choice['checks'][key] else 'Fail'} |")
    rows += ["", "### Prior requests", "", "Each cell compares v1 → v2. Cancellations have explicit group labels "
             "on the three calendar-focused sets only.", "",
             "| Development set | Exact | Created | Clarified | False calls on cancellations | All false calls |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in (*bench.KNOWN,"pooled"):
        ns = WORDING if name=="pooled" else (name,)
        a,b = (total(data,arm,ns) for arm in bench.ARMS)
        cells = [f"{a[k]} → {b[k]} of {b[n]}" if b[n] else "—" for k,n in
                 [("exact","n"),("create_ok","create_n"),("missing_ok","missing_n"),
                  ("cancel_false","cancel_n"),("false","negatives")]]
        rows.append(f"| {NAMES.get(name,'Four wording sets pooled')} | "+" | ".join(cells)+" |")
    rows += ["", "## Cost and reproducibility", "",
             "Each fit used the seed-matched v1 instruction model, descended from the same 200M-token base. "
             "The 4,096-token vocabulary, model architecture, loss mask and greedy decoding stayed fixed. "
             "New AdamW state, FP32 MPS, 1,024 steps, batch 64, microbatch 16, 5% linear warm-up and cosine "
             "decay from 0.000105 to 0.0000105. Half of the 65,536 examples are distinct v1 training requests. "
             "The remaining examples use training slots to contrast complete and incomplete commands and "
             "unsupported operations. The 480 fresh requests passed normalized exclusion checks against "
             "earlier data and the new training set. The original command test split stayed closed.", "",
             "| Seed | Training s | Peak MPS driver MiB | v1 validation loss | v2 validation loss | Export |",
             "|---|---:|---:|---:|---:|---|"]
    val = data["cohorts"]["val"]["arms"]
    for x,y in zip(val["control"]["records"],val["candidate"]["records"],strict=True):
        s = x["seed"]
        tr = data["training"][str(s)]
        rows.append(f"| {s} | {tr['train_s']:.1f} | {tr['driver_mib']:.1f} | {x['val_nats']:.6f} | "
                    f"{y['val_nats']:.6f} | [Model](../../runs/{BASE.name}/seed-{s}/model.pt) |")
    rows += ["", "Validation loss is measured in nats per response token with the same 4,096-entry tokenizer "
             "for v1 and v2. The v5 reference uses its own original 815-entry tokenizer. Development responses for "
             "v1 and v5 were verified and rescored from immutable local journals. All three models ran afresh "
             "on the new set in rotating order, using one CPU thread, FP32 and three warm-ups per trial.", "",
             "| Model | Mean median ms | Mean p95 ms | Exact responses/s | Valid schema | Peak RSS MiB, mean |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm,label in MODELS.items():
        r = data["cohorts"]["challenge"]["arms"][arm]["totals"]
        rows.append(f"| {label} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['correct_s']:.2f} | "
                    f"{r['valid_schema_pct']:.2f}% | {r['peak_mib']:.1f} |")
    rows += ["", "The latency columns average each seed’s median and 95th percentile. The timer includes "
             "tokenization, cached greedy generation, decoding and schema checks. Memory is process peak "
             "resident size. These synthetic requests cover 24 event titles, weekdays and 15-minute time slots. "
             "Human review remains necessary even when JSON is valid.", "",
             "[Local commands](../../LOCAL.md#calendar-and-clarification-follow-up) · "
             "[Training plan](../../runs/mqa-intent-repair-v2/plan.json) · "
             "[Decision](../../runs/mqa-intent-repair-v2/selection.json) · "
             "[Overlap audit](../../runs/mqa-intent-repair-v2/challenge-manifest.json) · "
             "[Prediction journals](../../runs/mqa-intent-repair-v2/bench/) · "
             "[Tokenizer](../../runs/mqa-pretrain-v1/export/tokenizer.json)", ""]
    return "\n".join(rows)


def chart(data):
    arms = data["cohorts"]["challenge"]["arms"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="458" viewBox="0 0 1120 458" '
           'role="img" aria-labelledby="title desc"><title id="title">Instruction v1 and v2</title>'
           '<desc id="desc">Fresh calendar and clarification evaluation across seeds 17, 29 and 43</desc>'
           '<rect width="1120" height="458" rx="15" fill="#f2f6f8"/>'
           '<g font-family="-apple-system, Helvetica, Arial, sans-serif">']
    def text(x,y,label,size=15,bold=450,color="#183047",anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{bold}" fill="{color}">{escape(str(label))}</text>')
    def bar(x,y,w,h,fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="4" fill="{fill}"/>')
    text(26,37,"Calendar decisions and missing details",26,680)
    text(26,64,"480 new requests each   /   Three seeds per model   /   Exact responses and unintended actions",15)
    colors = ("#566b91","#00796c")
    for j,label in enumerate(("Instruction v1","Instruction v2")):
        bar(759+168*j,24,14,14,colors[j])
        text(782+168*j,37,label,15,650,colors[j])
    trials = [("Create an event","create_ok","create_n"),("Reject a cancellation","cancel_ok","cancel_n"),
              ("Ask for details","missing_ok","missing_n"),("Make a false call","false","negatives")]
    for i,(label,k,n) in enumerate(trials):
        y = 87+82*i
        bar(22,y,1076,74,"#ffffff")
        text(39,y+30,label,17,650)
        a,b = [arms[arm]["totals"] for arm in bench.ARMS]
        rates = [100*r[k]/r[n] for r in (a,b)]
        limit = 100 if k!="false" else min(100,(int(max(rates)//5)+1)*5)
        text(39,y+54,f"0–{limit}% scale",14,color="#576a7c")
        for j,(rate,r) in enumerate(zip(rates,(a,b))):
            ty = y+18+27*j
            bar(250,ty,424,12,"#edf1f4")
            bar(250,ty,424*rate/limit,12,colors[j])
            text(698,ty+12,f"{r[k]:,} / {r[n]:,}",15,500,colors[j])
            text(894,ty+12,f"{rate:.2f}%",16,650,colors[j],"end")
        d = rates[1]-rates[0]
        diff = -d if k=="false" else d
        text(1076,y+43,f"{d:+.2f} pp",20,650,"#007767" if diff>0 else "#a54428" if diff<0 else "#52698d","end")
    text(26,439,"Changes are in percentage points (pp). Fewer false calls are better. The other three measures reward correct responses.",14)
    return "\n".join([*svg,"</g></svg>"])+"\n"


def main():
    data = collect()
    atomic(OUT/"summary.json",data)
    atomic(OUT/"comparison.svg",chart(data).encode())
    atomic(OUT/"comparison.md",(summary(data)+"\n"+methods(data)).encode())
    print(OUT/"comparison.md")
    for arm,r in data["cohorts"]["challenge"]["arms"].items():
        print(arm,[frac(r["totals"],k,n) for k,n in MEASURES],r["totals"]["cancel_false"])


if __name__=="__main__":
    main()

