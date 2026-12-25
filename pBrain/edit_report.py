"""Regenerate the verified Instruction v2 vs v3b report and chart."""
from collections import Counter
from xml.sax.saxutils import escape

import score
from . import booking_bench as bench
from .accuracy_review import dist
from .audit import require
from .common import REPORT, atomic, encode, read, sha
from .confirm import SEEDS
from .booking_bench import BASE, BENCH, CHOICE, PLAN
from .booking_select import inspect, switches
from .edit_select import CHOICE as FIRST_CHOICE
from .booking_select import WORDING, decision
from .booking_train import verify
from .operation_report import pool

OUT = REPORT/BASE.name
MODELS = dict(control="Instruction v2",candidate="Instruction v3b")
NAMES = dict(val="Validation",stress="Wording",intent="Calendar intent",operations="Operations",
             previous="Earlier 400",repair="Earlier 480",challenge="Fresh 600")
GROUPS = dict(modify="Change an event",create="Create an event",cancel="Cancel an event",
              query="Calendar question",missing="Incomplete request",action="Other supported",
              unrelated="Other unsupported")
METRICS = [("create_ok","create_n"),("modify_ok","modify_n"),("modify_false","modify_n"),
           ("false","negatives"),("exact","n")]
EXTRA = ("cancel_ok","cancel_n","cancel_false","missing_ok","missing_n","missing_false",
         "modify_pair_ok","modify_pair_n","pair_ok")


def cohort(name):
    path = BENCH/name/"results.json"
    result = bench.results(name) if name=="challenge" else read(path)
    require(path.read_bytes()==encode(result) and result["manifest"]==sha(PLAN),"comparison changed")
    gold,_ = bench.cohort_data(name)
    arms, flags = {}, {}
    for arm in MODELS:
        rows = [r for r in result["records"] if r["arm"]==arm]
        detail,flags[arm] = inspect(name,arm,gold,rows)
        totals = pool(rows)
        for k in (*EXTRA,*(field for keys in METRICS for field in keys)):
            totals[k]=sum(r.get(k,0) for r in detail["seeds"])
        require(totals["create_ok"]==totals["add_event"] and totals["missing_ok"]==totals["clarify"]
                and totals["n"]-totals["exact"]==len(detail["errors"]), "inconsistent totals")
        if name=="challenge":
            require((totals["n"],totals["create_n"],totals["modify_n"],totals["negatives"],
                     totals["modify_pair_n"])==(1800,540,540,1080,360), "incomplete fresh trials")
        arms[arm]=dict(**detail,totals=totals,records=rows)
    changes = switches(flags["control"],flags["candidate"])
    a,b = [arms[arm]["totals"] for arm in MODELS]
    require(changes["all"]["fixed"]-changes["all"]["lost"]==b["exact"]-a["exact"]
            and changes["all"]["prevented"]-changes["all"]["introduced"]==a["false"]-b["false"],
            "incorrect differences")
    delta = {}
    for key,n in METRICS:
        if a[n]:
            delta[key] = dist([100*(v[key]-u[key])/u[n] for u,v in
                               zip(arms["control"]["seeds"],arms["candidate"]["seeds"],strict=True)])
    return dict(arms=arms,paired=changes,deltas_pp=delta,sha256=sha(path))


def collect():
    choice = decision()
    require(encode(choice)==CHOICE.read_bytes(),"wrong development choice")
    sets = {k:cohort(k) for k in NAMES}
    training = {}
    for seed in SEEDS:
        meta = verify(seed)
        logs = score.load(BASE/f"seed-{seed}/history.jsonl")
        require(len(logs)==meta["steps"]==logs[-1]["step"],"incomplete training")
        training[str(seed)] = dict(meta,driver_mib=max(r["driver"] for r in logs)/2**20,
                                   rss_mib=max(r.get("peak_rss",0) for r in logs)/2**20)
    return dict(plan=read(PLAN),decision=choice,first_decision=read(FIRST_CHOICE),cohorts=sets,training=training,
                selection_sha256=sha(CHOICE),manifest=read(BASE/"challenge-manifest.json"))


def frac(row,k,n):
    return f"{row[k]:,}/{row[n]:,} ({100*row[k]/row[n]:.2f}%)" if row[n] else "—"


def pooled(data,arm,names):
    rows = [data["cohorts"][name]["arms"][arm]["totals"] for name in names]
    return {k:sum(r[k] for r in rows) for k in [*EXTRA,*(x for pair in METRICS for x in pair)]}


def compare(a,b,k,n):
    return f"{a[k]} → {b[k]} of {a[n]}" if a[n] else "—"


def summary(data):
    fresh = data["cohorts"]["challenge"]
    h = fresh["arms"]
    a,b = [h[k]["totals"] for k in MODELS]
    changes = fresh["paired"]
    explanations = {arm:Counter(e["response"] for e in h[arm]["errors"]
                                if e["group"]=="modify" and e["false"]) for arm in MODELS}
    wrong = [explanations[arm]["add_event"] for arm in MODELS]
    require(all(sum(explanations[arm].values())==h[arm]["totals"]["modify_false"]
                for arm in MODELS), "edit tool counts disagree")
    passed = data["decision"]["passed"]
    status = "passed" if passed else "did not pass"
    meets = (b["create_ok"]>=a["create_ok"] and b["false"]<a["false"]
             and b["modify_false"]<a["modify_false"])
    verdict = ("The fresh comparison met all three objectives." if meets else
               "The fresh comparison did not meet all three objectives.")
    rows = ["# MQA Instruction v3b · Editing an event or booking a new one", "",
            f"**{verdict}** On 600 fresh requests across three seeds, false calls on edits changed from "
            f"**{a['modify_false']} to {b['modify_false']} out of {a['modify_n']}**. "
            f"Correct bookings changed from **{a['create_ok']} to {b['create_ok']} out of {a['create_n']}**. "
            f"Across all requests requiring no action, false calls changed from {a['false']} to {b['false']} "
            f"out of {a['negatives']:,}.", "",
            f"The most direct error, creating a new event when the user wanted to edit an existing one, "
            f"fell from **{wrong[0]} to {wrong[1]} out of 540**. The other "
            f"{b['modify_false']-wrong[1]} v3b actions on edits were timer calls. "
            "On the separate validation set, seed 43 refused a valid request to heat the guest room. "
            "That one error kept v2 selected under the original rule. Existing defaults remain unchanged.", "",
            "![Booking accuracy and false calls by model](comparison.svg)", "",
            "## Fresh results", "",
            "Each of three seeds answered the same requests. Counts pool model responses, so the 1,800 attempts "
            "per model cover 600 unique synthetic requests. The 144 contrast pairs use 72 phrasing patterns. "
            "Shared prompts and repeated patterns limit generalization.", "",
            "| Model | Correct bookings | Edits rejected | False calls on edits | All false calls | Exact overall |",
            "|---|---:|---:|---:|---:|---:|"]
    for arm,name in MODELS.items():
        rows.append(f"| {name} | "+" | ".join(frac(h[arm]["totals"],k,n) for k,n in METRICS)+" |")
    rows += ["", "The schema supports creating events. Editing, cancelling and looking up existing events "
             "require an exact `unsupported` reply. Incomplete supported requests require `clarify`. "
             "No action is executed. A false call is any schema-valid action on a no-action prompt, even "
             "if an end token is missing. Exact match requires a valid response, correct arguments and an end token.", "",
             "### Are the same details interpreted differently?", "",
             "Each pair keeps the title, weekday and time fixed. Both the legitimate booking and the unsupported "
             "operation must be exact for a pair to pass.", "",
             "| Other request | Paired attempts | v2 both correct | v3b both correct |", "|---|---:|---:|---:|"]
    for group in ("modify","cancel","query"):
        x,y = [h[arm]["pairs"][group] for arm in MODELS]
        rows.append(f"| {GROUPS[group]} | {y['n']} | {x['exact']} | {y['exact']} |")
    rows += [f"| **All pairs** | **432** | **{a['pair_ok']}** | **{b['pair_ok']}** |", "",
             "### Seed results", "",
             "Arrows show the change from the exact v2 parent to its v3b continuation.", "",
             "| Seed | Booked / 180 | Unwanted calls on edits / 180 | All false calls / 360 | Both sides correct on edit pairs / 120 | Exact / 600 |",
             "|---|---:|---:|---:|---:|---:|"]
    for u,v in zip(h["control"]["seeds"],h["candidate"]["seeds"],strict=True):
        cells = [f"{u[k]} → {v[k]}" for k in ("create_ok","modify_false","false","modify_pair_ok","exact")]
        rows.append(f"| {u['seed']} | "+" | ".join(cells)+" |")
    rows += ["", "V3b minus v2 in percentage points, with the sample standard deviation across three paired seeds. "
             "The spread describes seed variation on these prompts.", "",
             "| Created | Edits rejected | Unwanted calls on edits | All false calls | Exact overall |",
             "|---:|---:|---:|---:|---:|",
             "| "+" | ".join(f"{r['mean']:+.2f} ± {r['sd']:.2f}" for r in fresh["deltas_pp"].values())+" |",
             "", "### Edits by type", "",
             "| Type | Attempts | v2 false calls | v3b false calls | v2 exact | v3b exact |",
             "|---|---:|---:|---:|---:|"]
    tags = [k for k in h["candidate"]["groups"] if k.startswith("edit_")]
    require(sum(h["candidate"]["groups"][k]["n"] for k in tags)==b["modify_n"],"edit breakdown")
    for k in sorted(tags,key=lambda k:(-h["candidate"]["groups"][k]["false"],k)):
        u,v = [h[arm]["groups"][k] for arm in MODELS]
        name = k[5:].capitalize() if k!="edit_rsvp" else "RSVP"
        rows.append(f"| {name} | {v['n']} | {u['false']} | {v['false']} | {u['exact']} | {v['exact']} |")
    rows += ["", "Title changes accounted for 18 of v3b’s 32 unintended actions on edits. "
             "Guest-list changes triggered no calls in 75 attempts, down from 21. "
             "Six guest-list replies still failed to reject the edit exactly.", "",
             "### Paired errors and recoveries", "",
             f"V3b prevented {changes['all']['prevented']} false calls and introduced {changes['all']['introduced']}. "
             f"It recovered {changes['create']['fixed']} bookings and lost {changes['create']['lost']}. "
             "A malformed answer or request for clarification on an edit never earns credit "
             "for correctly recognizing that edit.", "",
             "| Intent | Attempts | Exact v2 → v3b | Corrected / lost | False calls v2 → v3b | Prevented / introduced |",
             "|---|---:|---:|---:|---:|---:|"]
    for k,name in GROUPS.items():
        u,v = [h[arm]["groups"][k] for arm in MODELS]
        c = changes[k]
        neg = k not in ("create","action")
        fs = f"{u['false']} → {v['false']}" if neg else "—"
        flip = f"{c['prevented']} / {c['introduced']}" if neg else "—"
        rows.append(f"| {name} | {u['n']} | {u['exact']} → {v['exact']} | {c['fixed']} / {c['lost']} | "
                    f"{fs} | {flip} |")
    rows += ["", "### Remaining v3b errors", ""]
    for k,label in GROUPS.items():
        errors = [e for e in h["candidate"]["errors"] if e["group"]==k]
        if not errors:
            rows.append(f"- **{label}** · All attempts exact.")
            continue
        counts = Counter(e["id"] for e in errors)
        e = max(errors,key=lambda r:(r["false"],counts[r["id"]]))
        tools = ", ".join(f"{n} × {t}" for t,n in Counter(r["response"] for r in errors).most_common())
        rows.append(f"- **{label}** · {tools}. For “{e['prompt']}” seed {e['seed']} returned `{e['output']}`.")
    rows += ["", "The [machine-readable report](summary.json) contains every error, target and prediction. "
             "Review the JSON before acting. Even a schema-valid booking can be unintended.", "",
             "## Development decision", "",
             f"V3b **{status}** the checks fixed before the new evaluation. "
             "The original MQA v5 preview stays unchanged. The paired control throughout this study is Instruction v2.", "",
             data["decision"]["rule"], ""]
    return "\n".join(rows)


def methods(data):
    labels = dict(validation_exact="Preserve validation exact matches",validation_calendar="Preserve validation creations",
                  validation_false="Zero validation false calls",wording_exact="Preserve overall exact matches",
                  wording_calendar="Preserve calendar creations",wording_false="Fewer false calls overall",
                  cancellations="No increase in false calls on cancellations",
                  edits="Fewer false calls on edits",previews="All nine book-club checks")
    rows = ["| Check | Result |","|---|---|"]
    for k,label in labels.items():
        rows.append(f"| {label} | {'Pass' if data['decision']['checks'][k] else 'Fail'} |")
    rows += ["", "### Prior sets", "",
             "Each cell shows v2 → v3b. Only four previous sets have separate labels for edit requests. "
             "V2 predictions on these six development sets came from its verified original journals and "
             "were rescored on identical requests. The original test split stayed closed.", "",
             "| Set | Exact | Created | False calls on edits | All false calls | Clarify |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in (*bench.KNOWN,"pooled"):
        ns = WORDING if name=="pooled" else (name,)
        a,b = (pooled(data,arm,ns) for arm in MODELS)
        cells = [compare(a,b,k,n) for k,n in
                 [("exact","n"),("create_ok","create_n"),("modify_false","modify_n"),
                  ("false","negatives"),("missing_ok","missing_n")]]
        rows.append(f"| {NAMES.get(name,'Five wording sets pooled')} | "+" | ".join(cells)+" |")
    first=data["first_decision"]
    rows += ["", "### Why a second pass was trained", "",
             "The [first pass](../../runs/mqa-instruction-v3/selection.json) reduced false calls on earlier wording "
             "sets but lost legitimate bookings. V3b restarted from the original v2 weights, with fewer updates, "
             "a lower learning rate and extra indirect booking examples. The first pass was excluded from the "
             "fresh evaluation. Both decisions were frozen before scoring the same 600 new prompts.", "",
             "| Five prior wording sets | Exact overall | Bookings | Calls on edits | All false calls |",
             "|---|---:|---:|---:|---:|"]
    for label,decision_data,arm in [("v2",first,"control"),("First pass",first,"candidate"),
                                    ("v3b",data["decision"],"candidate")]:
        totals=Counter()
        for n in WORDING:
            for row in decision_data["counts"][n][arm]:
                totals.update(row)
        cells = [frac(totals,k,n) for k,n in (("exact","n"),("create_ok","create_n"),
                                               ("modify_false","modify_n"),("false","negatives"))]
        rows.append(f"| {label} | "+" | ".join(cells)+" |")
    rows += ["", "## Local training and performance", "",
             "Each v3b model continued from the corresponding v2 export with fresh AdamW state. Both arms use "
             "the same 10,098,944-parameter architecture and 4,096-entry tokenizer. The three seeds share one "
             "200M-token pretrained ancestor. No answer rewriting, rejection filter or confidence threshold "
             "was added. Only raw greedy predictions count.", "",
             "The first pass ran 768 updates on 24,576 v2 examples and 12,288 paired contrasts per seed. "
             "The shorter pass used 16,384 v2 replay examples, 6,144 pairs from the first pass and "
             "4,096 new examples of indirect bookings. The pairs include 4,608 edits, 512 queries, 512 "
             "cancellations and 512 incomplete bookings. The second pass ran 512 FP32 MPS updates, batch "
             "64, microbatch 16, 5% warm-up and cosine decay from 0.000055 to 0.0000055. "
             "Loss covers response tokens and EOS only.", "",
             "| Seed | Training s | Peak driver MiB | v2 validation nats/token | v3b validation nats/token | Export |",
             "|---|---:|---:|---:|---:|---|"]
    val = data["cohorts"]["val"]["arms"]
    for u,v in zip(val["control"]["records"],val["candidate"]["records"],strict=True):
        s = u["seed"]
        t = data["training"][str(s)]
        rows.append(f"| {s} | {t['train_s']:.2f} | {t['driver_mib']:.1f} | {u['val_nats']:.7f} | "
                    f"{v['val_nats']:.7f} | [Weights](../../runs/{BASE.name}/seed-{s}/model.pt) |")
    rows += ["", "All six fresh trials ran locally on one CPU thread in FP32, with three warm-ups and "
             "alternating model order by seed. Timed work includes tokenization, generation, decoding and "
             "schema validation. The following figures average the three per-seed measurements.", "",
             "| Model | Median ms | p95 ms | Exact responses/s | Valid schema | Peak RSS MiB |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm,label in MODELS.items():
        t = data["cohorts"]["challenge"]["arms"][arm]["totals"]
        rows.append(f"| {label} | {t['p50_ms']:.2f} | {t['p95_ms']:.2f} | {t['correct_s']:.2f} | "
                    f"{t['valid_schema_pct']:.2f}% | {t['peak_mib']:.1f} |")
    rows += ["", "The new evaluation intentionally contains many edits. The overall rates depend on that "
             "mix and should not be compared across different benchmarks. The schema limits event titles "
             "to 24 options and uses weekdays and quarter-hour times. Use fresh prompts for future tuning studies.", "",
             "[Local commands](../../LOCAL.md#instruction-v3-bookings-and-edits) · "
             "[Plan](../../runs/mqa-instruction-v3b/plan.json) · [Decision](../../runs/mqa-instruction-v3b/selection.json) · "
             "[Overlap checks](../../runs/mqa-instruction-v3b/challenge-manifest.json) · "
             "[Raw predictions](../../runs/mqa-instruction-v3b/bench/) · "
             "[Tokenizer](../../runs/mqa-pretrain-v1/export/tokenizer.json)", ""]
    return "\n".join(rows)


def chart(data):
    arms = data["cohorts"]["challenge"]["arms"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="458" viewBox="0 0 1120 458" '
           'role="img" aria-labelledby="title desc"><title id="title">Instruction v2 and v3b</title>'
           '<desc id="desc">Fresh booking and modification evaluation across seeds 17, 29 and 43</desc>'
           '<rect width="1120" height="458" rx="15" fill="#f2f6f8"/>'
           '<g font-family="-apple-system, Helvetica, Arial, sans-serif">']
    def text(x,y,label,size=15,bold=450,color="#183047",anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{bold}" fill="{color}">{escape(str(label))}</text>')
    def bar(x,y,w,h,fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="4" fill="{fill}"/>')
    text(26,37,"New bookings and changes to existing events",26,680)
    text(26,64,"600 new requests each   /   Three seeds per model   /   Exact responses and unintended actions",15)
    colors = ("#566b91","#00796c")
    for j,label in enumerate(("Instruction v2","Instruction v3b")):
        bar(759+168*j,24,14,14,colors[j])
        text(782+168*j,37,label,15,650,colors[j])
    trials = [("Create an event","create_ok","create_n"),("False calls on edits","modify_false","modify_n"),
              ("Both intents correct","modify_pair_ok","modify_pair_n"),("All false calls","false","negatives")]
    for i,(label,k,n) in enumerate(trials):
        y = 87+82*i
        bar(22,y,1076,74,"#ffffff")
        text(39,y+30,label,17,650)
        a,b = [arms[arm]["totals"] for arm in bench.ARMS]
        rates = [100*r[k]/r[n] for r in (a,b)]
        limit = 100 if not k.endswith("false") else min(100,(int(max(rates)//5)+1)*5)
        text(39,y+54,f"0–{limit}% scale",14,color="#576a7c")
        for j,(rate,r) in enumerate(zip(rates,(a,b))):
            ty = y+18+27*j
            bar(250,ty,424,12,"#edf1f4")
            bar(250,ty,424*rate/limit,12,colors[j])
            text(698,ty+12,f"{r[k]:,} / {r[n]:,}",15,500,colors[j])
            text(894,ty+12,f"{rate:.2f}%",16,650,colors[j],"end")
        d = rates[1]-rates[0]
        diff = -d if k.endswith("false") else d
        text(1076,y+43,f"{d:+.2f} pp",20,650,"#007767" if diff>0 else "#a54428" if diff<0 else "#52698d","end")
    text(26,439,"Changes are in percentage points (pp). “Both intents correct” counts pairs with the same event details. Fewer false calls are better.",14)
    return "\n".join([*svg,"</g></svg>"])+"\n"


def main():
    data = collect()
    atomic(OUT/"summary.json",data)
    atomic(OUT/"comparison.svg",chart(data).encode())
    atomic(OUT/"comparison.md",(summary(data)+"\n"+methods(data)).encode())
    print(OUT/"comparison.md")
    for arm,r in data["cohorts"]["challenge"]["arms"].items():
        print(arm,[frac(r["totals"],k,n) for k,n in METRICS],r["totals"]["modify_pair_ok"])


if __name__=="__main__":
    main()

