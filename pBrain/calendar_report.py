"""Final matched control comparison, including all rejected recipes."""
from . import event_report as report, intent_average as avg, intent_bench as v4
from .intent_report import breakdown, GROUPS
from .audit import require
from .common import REPORT, atomic, encode, read, sha
from .confirm import SEEDS

OUT=REPORT/"mqa-calendar"


def collect():
    choice=avg.decision()
    require(choice==read(avg.CHOICE),"selection changed")
    cohorts={}
    for name in report.NAMES:
        runner=avg if (choice["passed"] or name=="challenge") else report.event_bench
        cohorts[name]=report.combine(name,runner)
    comparisons={}
    for version,runner in (("v3",report.event_bench),("v4",v4),("average",avg)):
        comparisons[version]={}
        for name in ("val","stress"):
            comparisons[version][name]=report.combine(name,runner)["arms"]["candidate"]
    breakdowns=breakdown(avg)
    alternative=report.combine("challenge",v4)
    alt_groups=breakdown(v4)
    require(alternative["arms"]["control"]==cohorts["challenge"]["arms"]["control"]
            and alt_groups["control"]==breakdowns["control"], "controls drifted")
    for arm, groups in breakdowns.items():
        for key in ("exact","n","false"):
            require(sum(x[key] for x in groups.values())==cohorts["challenge"]["arms"][arm][key],
                    "incorrect breakdown")
    return dict(decision=choice,cohorts=cohorts,groups=breakdowns,selection=sha(avg.CHOICE),
                comparisons=comparisons, full_update=alternative, full_groups=alt_groups)


def pretty(data):
    choice, sets, groups = data["decision"], data["cohorts"], data["groups"]
    selected=choice["selected"]
    title="Midpoint" if choice["passed"] else "v3"
    root="mqa-intent-average" if choice["passed"] else "mqa-calendar-v3"
    a,b=(sets["challenge"]["arms"][k] for k in avg.ARMS)
    old,new=(groups[k]["cancel"] for k in avg.ARMS)
    alt = data["full_update"]["arms"]["candidate"]
    alt_cancel = data["full_groups"]["candidate"]["cancel"]
    md=["# pBrain MQA · Calendar accuracy and false calls", "",
        "**V3 retained the highest validation accuracy. V4 made fewer false calls on cancellation requests.** "
        "The predeclared rule kept v3 as the default. Use the experimental `--v4` preview when the "
        "cost of mistaking a cancellation for a creation matters most. Neither is safe for automatic dispatch.", "",
        f"On the final 216 synthetic requests, average exact match was {a['exact_pct']:.2f}% for v2, "
        f"{b['exact_pct']:.2f}% for v3 and {alt['exact_pct']:.2f}% for v4. "
        f"V2 and v3 each made {b['false']}/{b['negatives']} false calls overall. "
        f"V4 made {alt['false']}/{alt['negatives']}. On cancellations alone, v3 increased false calls "
        f"from {old['false']} to {new['false']} out of {old['n']}. V4 reduced them to {alt_cancel['false']}.", "",
        "## Final challenge", "",
        "| Model | Exact match | Event creation | False calls | False calls on cancellations |",
        "|---|---:|---:|---:|---:|"]
    for label,r,c in [("v2 control",a,old),("v3 default",b,new),("v4 alternative",alt,alt_cancel)]:
        md.append(f"| {label} | {report.fraction(r,'exact','n')} | {report.fraction(r,'add_event','events')} "
                  f"| {report.fraction(r,'false','negatives')} | {report.fraction(c,'false','n')} |")
    md.extend([
        "", "![Comparison of control and final checkpoint](comparison.svg)", "",
        "## Which model to use", "",
        "The first stage (v3) fine-tuned each control on complete commands, missing details and unsupported "
        "operations. On a separate manual preview, every v3 seed tried to create an event when asked to cancel it. "
        "V4 added matched pairs differing only in the operation. It corrected all nine manual probes but lost "
        "more than the allowed percentage point of accuracy on the known sets. The last candidate averaged "
        "v3 and v4 weights equally within each seed. The architecture and decoder stayed fixed.", "",
        f"The midpoint returned {choice['preview_exact']}/9 correct manual previews. "
        "It missed the preview requirement and lost more than one percentage point on the earlier wording check. "
        "No model was selected using the final challenge results.", "",
        "| Candidate | Validation exact | Validation events | Earlier wording exact | Earlier wording events | Earlier false calls |",
        "|---|---:|---:|---:|---:|---:|"])
    for key,name in (("v2","v2 control"),("v3","v3"),("v4","v4"),("average","Midpoint")):
        val,stress = (sets[k]["arms"]["control"] if key=="v2" else data["comparisons"][key][k]
                     for k in ("val","stress"))
        md.append(f"| {name} | {val['exact_pct']:.2f}% | {val['add_event']}/375 | "
                  f"{stress['exact_pct']:.2f}% | {stress['add_event']}/60 | {stress['false']}/120 |")
    md.extend(["", "## Final challenge by intent", "",
               "Each of 216 requests was answered once per seed. The 24 cancellation or deletion requests "
               "include matching creation requests with the same details. An exact response must distinguish "
               "a request for clarification from an unsupported operation. Both avoid dispatching an action.",
               "", f"| Request | Attempts | v2 exact | {title} exact | v4 exact | v2 false | {title} false | v4 false |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for group,label in GROUPS.items():
        before,after=(groups[arm][group] for arm in avg.ARMS)
        other=data["full_groups"]["candidate"][group]
        neg=group not in ("create","action")
        md.append(f"| {label} | {after['n']} | {before['exact']} | {after['exact']} | {other['exact']} | "
                  f"{before['false'] if neg else '—'} | {after['false'] if neg else '—'} | {other['false'] if neg else '—'} |")
    md.extend(["", "## Final challenge by seed", "",
               "Each cell shows the number of correct responses out of 216, followed by false calls out of 108 negatives.",
               "", "| Seed | v2 control | v3 default | v4 alternative |", "|---|---:|---:|---:|"])
    for seed in SEEDS:
        trio = [r for r in sets["challenge"]["records"] if r["seed"]==seed]
        trio += [r for r in data["full_update"]["records"] if r["seed"]==seed and r["arm"]=="candidate"]
        md.append(f"| {seed} | " + " | ".join(f"{r['exact']} / {r['false']}" for r in trio) + " |")
    md.extend(["", "The remaining tables compare the default against the control. "
               "The [v4 results](../mqa-intent-v4/comparison.md) include the same breakdown for the alternative."])
    md.extend(report.comparison_tables(sets,title))
    md.extend(["## Saved models and evidence", "", choice["rule"], "",
               "The final decision was frozen before opening the 216-request challenge. All variants used "
               "the same greedy 64-token decoder with no repair. On the two known sets the original v2 "
               "measurements were reused after byte-level checks. For the new challenge, v2 ran once per seed "
               "and its measurements were shared. The v3 study’s separate 240-request challenge was used "
               "only for duplicate screening during this follow-up. The original released test set was left alone.",
               "", "These are synthetic requests with a limited vocabulary. The results do not establish safety "
               "on human requests. Seed 17 is the designated example.", "",
               " · ".join(f"[Seed {s}](../../runs/{root}/seed-{s}/model.pt)" for s in SEEDS), "",
               "[First stage](../mqa-calendar-v3/comparison.md) · [Full cancellation update](../mqa-intent-v4/comparison.md) · "
               "[Selection](../../runs/mqa-intent-average/selection.json) · [Evidence](summary.json) · "
               "[Reproduction instructions](../../LOCAL.md#calendar-intent-follow-up)", ""])
    return "\n".join(md)


if __name__=="__main__":
    data=collect()
    atomic(OUT/"summary.json",data)
    atomic(OUT/"comparison.md",pretty(data).encode())
    atomic(OUT/"comparison.svg",report.chart(data["cohorts"],"v3"))
    print(OUT/"comparison.md")

