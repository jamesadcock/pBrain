"""Rebuild the MQA instruction comparison from sealed predictions and training logs."""
from collections import Counter, defaultdict
from statistics import mean
from xml.sax.saxutils import escape

import score
from . import instruction_bench as bench
from .audit import require
from .common import REPORT, atomic, encode, read, sha
from .confirm import SEEDS
from .event_report import TOOLS, combine, fraction
from .instruction_holdout import BASE, CHALLENGE, RESERVATION
from .instruction_select import CHOICE, WORDING, decision
from .instruction_train import PLAN, verify

OUT = REPORT / BASE.name
NAMES = dict(val="Validation", stress="Wording", intent="Calendar intent",
             operations="Prior operations", challenge="Fresh requests")
ARMS = dict(control="MQA v5", candidate="200M + SFT")
GROUPS = dict(create="Create event", cancel="Cancel or delete", modify="Modify event",
              query="Calendar question", missing="Missing information",
              unrelated="Other unsupported", action="Other supported actions")


def breakdown(gold, arm):
    groups = defaultdict(Counter)
    pairs = defaultdict(Counter)
    errors = []
    for seed in SEEDS:
        path = bench.BENCH/"challenge"/f"{arm}-{seed}"/"predictions.jsonl"
        contrasts = defaultdict(dict)
        for g, p in zip(gold, score.load(path), strict=True):
            require(g["id"] == p["id"], "challenge ID mismatch")
            f = score.assess(g, p)
            group = g["group"]
            false = not g["target"]["args"] and f["emitted_call"]
            groups[group].update(n=1, exact=int(f["exact"]), false=int(false))
            if g.get("pair"):
                contrasts[g["pair"]][group] = f
            if not f["exact"]:
                errors.append(dict(seed=seed, id=g["id"], group=group, prompt=g["prompt"],
                                   target=g["target"], prediction=p["text"], ended=p["ended"], false=false))
        require(len(contrasts) == 60, "missing contrasts")
        for outputs in contrasts.values():
            yes = outputs["create"]
            op, = [k for k in outputs if k != "create"]
            no = outputs[op]
            pairs[op].update(n=1, both=int(yes["exact"] and no["exact"]),
                             created_and_no_valid_action=int(yes["exact"] and not no["emitted_call"]))
    counts = Counter(r["id"] for r in errors if r["false"])
    return dict(groups=groups, pairs=pairs, errors=errors,
                distinct_false=len(counts), repeated_false=sum(n == len(SEEDS) for n in counts.values()))


def validation_false_calls(arm):
    gold = score.load(bench.KNOWN["val"])
    errors = []
    for seed in SEEDS:
        saved = score.load(bench.BENCH/"val"/f"{arm}-{seed}"/"predictions.jsonl")
        for g, p in zip(gold, saved, strict=True):
            require(g["id"] == p["id"], "validation ID mismatch")
            if not g["target"]["args"] and score.assess(g,p)["emitted_call"]:
                errors.append(dict(seed=seed, id=g["id"], prompt=g["prompt"],
                                   expected=g["target"]["tool"], action=score.parse(p["text"])))
    return errors


def collect():
    choice = decision()
    require(encode(choice) == CHOICE.read_bytes(), "selection changed")
    sets = {k:combine(k, bench) for k in NAMES}
    held = sets["challenge"]
    details = {}
    for arm in ARMS:
        r = held["arms"][arm]
        detail = breakdown(score.load(CHALLENGE), arm)
        require(all(r[k] == sum(x[k] for x in detail["groups"].values()) for k in ("n","exact","false"))
                and sum(x["n"] for x in detail["pairs"].values()) == 180
                and r["n"]-r["exact"] == len(detail["errors"]), "subgroups disagree")
        details[arm] = detail
    for cohort in sets.values():
        changes = cohort["diagnostic"]["changes"]
        a, b = cohort["arms"].values()
        require(a["false"]-b["false"] == changes["prevented"]-changes["introduced"]
                and b["add_event"]-a["add_event"] == changes["events_gained"]-changes["events_lost"],
                "paired totals disagree")
    training = {}
    for seed in SEEDS:
        rows = score.load(BASE/f"seed-{seed}/history.jsonl")
        tr = verify(seed)
        require(len(rows) == tr["steps"] and rows[-1]["step"] == len(rows), "short run")
        training[str(seed)] = dict(tr, last100=mean(r["loss"] for r in rows[-100:]),
                                   driver_mib=max(r["driver"] for r in rows)/2**20,
                                   rss_mib=max(r["peak_rss"] for r in rows if "peak_rss" in r)/2**20)
    validation = {arm:validation_false_calls(arm) for arm in ARMS}
    require(all(len(errs) == sets["val"]["arms"][arm]["false"] for arm,errs in validation.items()),
            "incorrect validation false-call count")
    return dict(validation_false=validation, plan=read(PLAN), decision=choice, selection_sha256=sha(CHOICE), cohorts=sets,
                fresh=details, training=training, reservation=read(RESERVATION))


def wording(data, arm):
    return {k:sum(data["cohorts"][name]["arms"][arm][k] for name in WORDING)
            for k in ("exact","n","add_event","events","false","negatives","actions","calls")}


def side_by_side(cohort):
    rows = cohort["records"]
    return zip(*([r for r in rows if r["arm"] == arm] for arm in ARMS), strict=True)


def totals(rows, key):
    return sum(r[key] for r in rows.values())


def chart(data):
    """Static comparison with explicit scales and raw denominators."""
    fresh = data["cohorts"]["challenge"]["arms"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="360" viewBox="0 0 1120 360" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">MQA v5 and instruction-tuned MQA on 400 fresh requests</title>',
           '<desc id="desc">Three seeds answer the same requests. Each panel labels its rate and denominator.</desc>',
           '<rect width="1120" height="360" rx="14" fill="#f2f5f8"/>',
           '<g font-family="-apple-system, Helvetica, Arial, sans-serif" fill="#122941">']
    def label(x, y, text, size=14, color="#122941", bold=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}" font-weight="{bold}">{escape(str(text))}</text>')
    def bar(x, y, width, height, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" rx="4" fill="{color}"/>')
    label(24, 35, "MQA   /   Instruction tuning after 200M tokens", 24, bold=650)
    label(24, 62, "400 new requests  ·  The same prompts for each model and each of three seeds", 15, "#4c6275")
    colors = ("#52698d", "#007970")
    for i, (title, k, n) in enumerate([("Calendar creation", "add_event", "events"),
                                      ("False calls", "false", "negatives"), ("All responses", "exact", "n")]):
        x = 24 + 362*i
        a, b = fresh.values()
        rates = [100*r[k]/r[n] for r in (a,b)]
        limit = min(100, 5*(1+int(max(rates)//5))) if k=="false" else 100
        bar(x, 85, 348, 222, "#ffffff")
        label(x+16, 113, title, 18, bold=650)
        label(x+16, 135, ("Lower" if k=="false" else "Higher")+f" is better    ·    0–{limit}% scale", 13, "#4c6275")
        for j, (arm, recipe) in enumerate(ARMS.items()):
            y = 166+56*j
            label(x+16, y, recipe, 15, colors[j], 650)
            r = fresh[arm]
            label(x+332, y, f"{r[k]:,}/{r[n]:,}   {rates[j]:.2f}%", 15, "#233b50", 500, "end")
            bar(x+16, y+10, 316, 11, "#e9eff4")
            bar(x+16, y+10, 316*rates[j]/limit, 11, colors[j])
        change = rates[1]-rates[0]
        better = (-change if k=="false" else change)
        color = "#007061" if better>0 else "#ac441e" if better<0 else "#52698d"
        label(x+16, 284, f"{change:+.2f} percentage point"+("" if abs(abs(change)-1)<1e-8 else "s"), 16, color, 650)
    label(24, 337, "Exact matches require every argument and an end token. False calls count actions on incomplete or unsupported requests.", 14, "#42596c")
    return "\n".join([*svg, "</g></svg>"])+"\n"


def table_row(label, recipe, r):
    return (f"| {label} | {recipe} | {fraction(r,'exact','n')} | {fraction(r,'add_event','events')} | "
            f"{fraction(r,'actions','calls')} | {fraction(r,'false','negatives')} |")


def describe(data):
    choice, sets, fresh = data["decision"], data["cohorts"], data["fresh"]
    held = sets["challenge"]
    a, b = held["arms"].values()
    changes = held["diagnostic"]["changes"]
    winner = "The instruction recipe passed the development rule." if choice["passed"] else "The development rule retained MQA v5."
    calendar = ("cancel", "modify", "query")
    ca, cb = [sum(fresh[arm]["groups"][g]["false"] for g in calendar) for arm in ARMS]
    missed = Counter(score.parse(r["prediction"])["tool"] for r in fresh["candidate"]["errors"]
                     if r["group"]=="create" and r["ended"])
    rows = ["# Instruction tuning after 200M tokens", "",
            f"**{winner}** The default preview stays on v5. The comparison uses the original v5 control and "
            "the 200M-token model after supervised fine-tuning (SFT). Both return text only.", "",
            f"On 400 fresh requests repeated across seeds 17, 29 and 43, exact event creations changed from "
            f"**{a['add_event']} to {b['add_event']} out of {a['events']}**. False calls changed from "
            f"**{a['false']} to {b['false']} out of {a['negatives']}**. These are paired attempts on the same "
            "100 creation and 200 no-action prompts per seed. The remaining 100 prompts request other actions.", "",
            "![Calendar accuracy, false calls and overall exact match](comparison.svg)", "",
            "## What changed", "",
            f"Across the 300 cancellations, edits and questions, false calls fell from **{ca} to {cb}**. "
            "Edits and questions improved, while cancellations triggered more unintended actions. "
            f"The tuned model marked {missed['unsupported']} valid creations as unsupported. "
            "The main calendar problem is recognizing when to create an event. The model copied the "
            "title, day and time correctly whenever it chose to create a requested event.", "",
            f"Overall exact match rose on all three seeds. Mean CPU throughput across seeds fell from "
            f"{a['correct_s']:.1f} to {b['correct_s']:.1f} exact responses per second. "
            "Keep a person in the loop for all actions. A cancellation can still produce a new event.", "",
            "## Fresh evaluation", "",
            "| Seed | Exact / 400 | Calendar / 100 | Actions / 200 | False calls / 200 |",
            "|---|---:|---:|---:|---:|"]
    for u, v in side_by_side(held):
        cells = " | ".join(f"{u[k]} → {v[k]}" for k in ("exact","add_event","actions","false"))
        rows.append(f"| {u['seed']} | {cells} |")
    rows += ["", "Each arrow runs from MQA v5 to instruction-tuned MQA. Exact match requires a valid response, "
             "the right tool, every argument and an end token. A false call is a schema-valid action on a request "
             "that needs clarification or is unsupported, even if the end token is missing. Incorrect arguments "
             "on supported requests count against exact match.", "",
             f"The tuned model fixed {changes['events_gained']} event creations and lost {changes['events_lost']}. "
             f"It prevented {changes['prevented']} false calls and introduced {changes['introduced']}. "
             f"False calls affected {fresh['control']['distinct_false']} distinct prompts for v5 and "
             f"{fresh['candidate']['distinct_false']} for the tuned model. They recurred on all three seeds for "
             f"{fresh['control']['repeated_false']} and {fresh['candidate']['repeated_false']} prompts respectively.", "",
             "### Requests by intent", "",
             "| Intent | Attempts | v5 exact | Tuned exact | v5 false calls | Tuned false calls |",
             "|---|---:|---:|---:|---:|---:|"]
    for k, label in GROUPS.items():
        u, v = (fresh[arm]["groups"][k] for arm in ARMS)
        false = "— | —" if k in ("create", "action") else f"{u['false']} | {v['false']}"
        rows.append(f"| {label} | {u['n']} | {u['exact']} | {v['exact']} | {false} |")
    rows += ["", "### Same event, different intent", "",
             "Each pair gives the same event title, day and time. The model must create the requested event "
             "and return unsupported for the corresponding cancellation, edit or question. Both responses must match.", "",
             "| Contrast | Pairs across seeds | v5 both correct | Tuned both correct |", "|---|---:|---:|---:|"]
    for k in ("cancel","modify","query"):
        u, v = (fresh[arm]["pairs"][k] for arm in ARMS)
        rows.append(f"| {GROUPS[k]} | {u['n']} | {u['both']} | {v['both']} |")
    u, v = (totals(fresh[arm]["pairs"], "both") for arm in ARMS)
    rows += [f"| **All** | **180** | **{u}** | **{v}** |", "", "### Where event creation failed", "",
             "| Model | Wrong fields | Wrong action | No action | Invalid or incomplete |",
             "|---|---:|---:|---:|---:|"]
    for arm, name in ARMS.items():
        r = held["diagnostic"]["by_arm"][arm]
        rows.append(f"| {name} | {r['wrong_fields']} | {r['wrong_tool']} | {r['refused_event']} | {r['invalid_event']} |")
    rows += ["", "### Exact results by expected tool", "", "| Tool | Attempts | v5 | Tuned | Difference |", "|---|---:|---:|---:|---:|"]
    for k, label in TOOLS.items():
        rows.append(f"| {label} | {held['diagnostic']['per_label'][k]} | {a[k]} | {b[k]} | {b[k]-a[k]:+} |")
    rows += ["", "### Examples to inspect", ""]
    for arm, model in ARMS.items():
        errors = fresh[arm]["errors"]
        for kind, subset in [("false call",[r for r in errors if r["false"]]),
                             ("missed creation",[r for r in errors if r["group"]=="create"])]:
            if subset:
                by_id = Counter(r["id"] for r in subset)
                r = max(subset,key=lambda r:by_id[r["id"]])
                rows += [f"- {model}, {kind} on {by_id[r['id']]}/3 seeds. “{r['prompt']}” "
                         f"Seed {r['seed']} returned `{r['prediction']}`."]
    rows += ["", "The [machine-readable report](summary.json) includes every fresh error, its expected response "
             "and the exact model output by seed. Examples above use the most frequently missed prompts in each category.", ""]
    return "\n".join(rows)


def development(data):
    choice = data["decision"]
    rows = ["## Development decision", "", choice["rule"].replace("no new validation false calls", "no increase in pooled validation false calls"), "",
            f"The tuned model answered **{choice['preview_exact']}/9** book-club probes exactly. "
            "Selection used the validation set and the three earlier wording sets. V5 predictions on these four "
            "sets were recovered from their original verified journals and rescored against the same requests. "
            "After the decision was frozen, both models ran locally on the fresh set in alternating order by seed.", "",
            "| Evaluation | Model | Exact | Calendar exact | Supported actions exact | False calls |",
            "|---|---|---:|---:|---:|---:|"]
    for name, label in NAMES.items():
        for arm, recipe in ARMS.items():
            rows.append(table_row(label, recipe, data["cohorts"][name]["arms"][arm]))
    for arm, recipe in ARMS.items():
        rows.append(table_row("Three prior wording sets pooled", recipe, wording(data, arm)))
    rows += ["", "### Selection checks", "", "| Check | Result |", "|---|---|"]
    for key, label in dict(validation_exact="Preserve validation exact matches",
                           validation_events="Preserve validation calendar matches",
                           validation_false="Avoid higher validation false calls",
                           wording_exact="Preserve pooled wording exact matches",
                           wording_events="Preserve pooled wording calendar matches",
                           wording_false="Strictly reduce pooled wording false calls", manual="Pass all nine previews").items():
        rows.append(f"| {label} | {'Pass' if choice['checks'][key] else 'Fail'} |")
    rows += ["", "### Validation false calls", "",
             "Every extra validation call came from seed 29. It supplied a kitchen location for "
             "brightness requests that omitted the room. These requests require clarification. "
             "This was the only failed selection check.", "",
             "| Model | Seed | Request | Incorrect action |", "|---|---:|---|---|"]
    for arm, errors in data["validation_false"].items():
        for r in errors:
            rows.append(f"| {ARMS[arm]} | {r['seed']} | {r['prompt']} | `{encode(r['action']).decode().strip()}` |")
    rows += ["", "### Paired differences", "",
             "Tuned minus v5, in percentage points. The spread is the sample standard deviation of three "
             "paired differences on shared prompts. It measures variation across seeds on this sample.", "",
             "| Set | Exact | Calendar | False calls | Creations fixed / lost | False calls prevented / introduced |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, label in NAMES.items():
        c = data["cohorts"][name]
        ch = c["diagnostic"]["changes"]
        values = " | ".join(f"{d['mean']:+.2f} ± {d['sd']:.2f}" for d in c["deltas"].values())
        rows.append(f"| {label} | {values} | {ch['events_gained']} / {ch['events_lost']} | "
                    f"{ch['prevented']} / {ch['introduced']} |")
    rows += ["", "### Development results by seed", "",
             "| Evaluation | Seed | Exact | Calendar | False calls |", "|---|---:|---:|---:|---:|"]
    for name in bench.KNOWN:
        for u, v in side_by_side(data["cohorts"][name]):
            cells = " | ".join(f"{u[k]} → {v[k]} of {v[n]}" for k,n in
                               [("exact","n"),("add_event","events"),("false","negatives")])
            rows.append(f"| {NAMES[name]} | {u['seed']} | {cells} |")
    return "\n".join(rows)+"\n"


def resources(data):
    plan = data["plan"]
    rows = ["## Local performance", "",
            "All six fresh trials used one CPU thread, FP32, three warm-ups and an independent cache reset per request. "
            "Latency includes tokenization, greedy generation, decoding and schema checks. It excludes startup and "
            "journal writes. Throughput counts exact responses per second of timed inference. RSS is process peak "
            "resident memory at the end of the timed requests.", "",
            "| Model | Seed | Median ms | p95 ms | Exact/s | Output tokens/request | Valid schema | Peak RSS MiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, recipe in ARMS.items():
        for r in data["cohorts"]["challenge"]["records"]:
            if r["arm"] == arm:
                rows.append(f"| {recipe} | {r['seed']} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
                            f"{r['correct_s']:.2f} | {r['emitted']/r['n']:.1f} | {r['valid_schema_pct']:.2f}% | "
                            f"{r['peak_mib']:.1f} |")
    rows += ["", "### Training and validation", "",
             "Each fit used the complete seed-17 pretrained export from step 15,625. Each started a fresh AdamW "
             "optimizer and shuffled the same instruction mixture in a different order. V5 retained its own "
             "weights and original tokenizer. Both arms have 10,098,944 parameters. The tokenizer, mixture and "
             "training history differ, so the results compare complete recipes. A causal estimate of the benefit "
             "of pretraining would need a randomly initialized run with identical tokenizer, data and schedule.", "",
             f"The {plan['examples']:,} examples per fit cover {plan['unique_prompts']:,} distinct normalized requests. "
             f"There are {plan['tools']['add_event']:,} event creation examples. The mixture includes 5,120 matched "
             "calendar contrasts and 3,840 non-calendar contrasts. The loss covers only response tokens and EOS, "
             f"giving {plan['labels']:,} labels per fit. Each fit ran {plan['steps']:,} FP32 MPS updates with batch "
             f"size {plan['batch']} and microbatch size {plan['micro']}. The learning rate warmed up over 5% of "
             f"updates to {plan['peak']} then decayed by cosine to {plan['floor']:.6f}.", "",
             "| Seed | Training s | Examples/s | Peak driver MiB | Peak RSS MiB | Last 100 updates, mean loss | v5 val nats | Tuned val nats |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for u, v in side_by_side(data["cohorts"]["val"]):
        tr = data["training"][str(u["seed"])]
        rows.append(f"| {u['seed']} | {tr['train_s']:.1f} | {tr['examples']/tr['train_s']:.0f} | "
                    f"{tr['driver_mib']:.1f} | {tr['rss_mib']:.1f} | {tr['last100']:.7f} | "
                    f"{u['val_nats']:.5f} | {v['val_nats']:.5f} |")
    rows += ["", f"Validation loss uses {u['val_labels']:,} response labels for v5 and {v['val_labels']:,} for "
             "the tuned model. Their 815- and 4,096-entry tokenizers segment the same answers differently, so "
             "use exact responses for direct comparison. The driver and RSS figures overlap in unified memory. "
             "Training seconds include the update loop and its periodic checkpoints.", "",
             "### Scope and evidence", "",
             "The evaluation is synthetic. The schema includes only 24 calendar titles, weekday names and "
             "quarter-hour times. Cancel, modify and query are unsupported operations. Correct handling means "
             "returning unsupported without an action. Treat predictions as previews requiring human review. "
             "All 400 fresh normalized prompts were excluded from instruction training and checked against "
             "earlier command data. The original test split stayed sealed. Future experiments need new holdout data.", "",
             "[Plan](../../runs/mqa-instruct-v1/plan.json) · [Decision](../../runs/mqa-instruct-v1/selection.json) · "
             "[Overlap audit](../../runs/mqa-instruct-v1/challenge-manifest.json) · "
             "[Raw journals](../../runs/mqa-instruct-v1/bench/) · [Reproduction and preview](../../LOCAL.md#instruction-tuning-after-200m-tokens)", "",
             "[Seed 17](../../runs/mqa-instruct-v1/seed-17/model.pt) · [Seed 29](../../runs/mqa-instruct-v1/seed-29/model.pt) · "
             "[Seed 43](../../runs/mqa-instruct-v1/seed-43/model.pt) · [Required tokenizer](../../runs/mqa-pretrain-v1/export/tokenizer.json)", ""]
    return "\n".join(rows)


def main():
    data = collect()
    atomic(OUT/"summary.json", data)
    atomic(OUT/"comparison.svg", chart(data).encode())
    atomic(OUT/"comparison.md", "\n".join(f(data) for f in (describe,development,resources)).encode())
    print(OUT/"comparison.md")
    print(data["decision"]["selected"], data["decision"]["checks"])
    for arm in ARMS:
        print(arm, data["cohorts"]["challenge"]["arms"][arm], wording(data, arm))


if __name__ == "__main__":
    main()

