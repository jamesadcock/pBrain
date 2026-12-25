"""Report the independently frozen follow-up against the same v2 control."""
from collections import Counter

import score
from . import event_report as report
from . import intent_bench as bench
from .audit import require
from .common import REPORT, atomic, encode, read, sha
from .confirm import SEEDS
from .intent_select import decision, PROBE, HOLDOUT, V3
from .intent_train import verify

OUT = REPORT/"mqa-intent-v4"
GROUPS = dict(create="New event", cancel="Cancellation or deletion", modify="Change request",
              query="Calendar query", missing="Missing details", other="Other unsupported", action="Other actions")


def breakdown(evaluator=bench):
    target = score.load(HOLDOUT)
    summary = {}
    for arm in bench.ARMS:
        by_group = {name:Counter(n=0, exact=0, false=0) for name in GROUPS}
        for seed in SEEDS:
            predictions = score.load(evaluator.BENCH/"challenge"/f"{arm}-{seed}"/"predictions.jsonl")
            for g,p in zip(target,predictions,strict=True):
                require(g["id"]==p["id"],"unpaired challenge")
                f = score.assess(g,p)
                counts = by_group[g["group"]]
                counts["n"] += 1
                counts["exact"] += int(f["exact"])
                counts["false"] += int(not g["target"]["args"] and f["emitted_call"])
        summary[arm] = by_group
    return summary


def collect():
    choice = decision()
    require(read(bench.CHOICE)==choice,"intent decision changed")
    cohorts = {name:report.combine(name,bench) for name in report.NAMES}
    groups = breakdown()
    for arm,group in groups.items():
        for field in ("n","exact","false"):
            require(sum(r[field] for r in group.values())==cohorts["challenge"]["arms"][arm][field],
                    "group totals do not reconcile")
    return dict(decision=choice, cohorts=cohorts, groups=groups, selection=sha(bench.CHOICE),
                training={str(s):verify(s) for s in SEEDS}, v3={str(s):read(V3/f"seed-{s}/training.json")
                for s in SEEDS})


def pretty(data):
    choice, groups, cohorts = data["decision"],data["groups"],data["cohorts"]
    a,b = [cohorts["challenge"]["arms"][arm] for arm in bench.ARMS]
    u,v = [groups[arm]["cancel"] for arm in bench.ARMS]
    md = ["# Calendar intent and cancellation follow-up", "",
          f"**{choice['selected'].upper()} was retained over v4.** See the [final comparison](../mqa-calendar/comparison.md). The comparison control is the optimised v2 "
          "checkpoint for each seed. The final 216-request challenge was reserved before benchmarking "
          "and evaluated after the decision. It includes 24 matched pairs that differ in the requested operation.",
          "",
          f"On this challenge, overall exact match changed from **{a['exact_pct']:.2f}% to {b['exact_pct']:.2f}%**. "
          f"Complete event requests changed from {a['add_event']}/{a['events']} to {b['add_event']}/{b['events']} correct. "
          f"False calls changed from {a['false']}/{a['negatives']} to {b['false']}/{b['negatives']}. "
          f"Among cancellation or deletion requests, v2 made {u['false']} false calls and v4 made {v['false']} "
          f"across {v['n']} attempts.",
          "", "![Paired comparison across three evaluation sets](comparison.svg)", "",
          "## New challenge by request type", "",
          "Each request was scored at all three seeds. A correct refusal and a clarification have different targets. "
          "Either avoids an action. Only the expected response counts as an exact match.",
          "", "| Request type | Attempts | v2 exact | v4 exact | v2 false calls | v4 false calls |",
          "|---|---:|---:|---:|---:|---:|"]
    for group, label in GROUPS.items():
        old,new = (groups[arm][group] for arm in bench.ARMS)
        no_call = group not in ("create","action")
        md.append(f"| {label} | {new['n']} | {old['exact']} | {new['exact']} | "
                  f"{old['false'] if no_call else '—'} | {new['false'] if no_call else '—'} |")
    md.extend(["", "## Why a second pass was necessary", "",
               "The [first fine-tune](../mqa-calendar-v3/comparison.md) improved calendar accuracy, "
               "but all three v3 models turned “Cancel book club on Monday at 19:00.” into an event creation. "
               "V4 continued from those weights with 6,144 matched pairs of supported and unsupported "
               "requests plus 8,192 replay examples. The pairs keep the same literal details while changing "
               "the operation. The three manual examples were excluded from the v4 training corpus.",
               "",
               f"The v4 models returned {choice['preview_exact']}/9 exact responses on the [manual checks]"
               "(../../runs/mqa-intent-v4/preview-checks.json) across seeds 17, 29 and 43. "
               "These checks informed selection. The [previous 240-request challenge](../mqa-calendar-v3/comparison.md) "
               "was used only for duplicate screening in this follow-up. Its scores are separate.",
               "",
               "The original v2 validation and wording-check measurements from the v3 study were verified and "
               "reused byte for byte. V4 ran on the same prompts. Both arms ran fresh on the 216 new "
               "synthetic requests. Timings across runs can reflect machine load."])
    md.extend(report.comparison_tables(cohorts,"v4"))
    md.extend(["## Training cost and weights", "",
               "Each seed used its own matching parent. V3 added 1,024 updates and v4 added 320, both "
               "using FP32 on the local Apple GPU at batch size 64. V4 reset AdamW and used a 0.00016 "
               "peak learning rate with 5% warm-up and cosine decay. Tokenizer, architecture and greedy "
               "decoding stayed fixed. No postprocessing or external actions were used.",
               "", "| Seed | v3 training (s) | v4 training (s) | Total added (s) | Saved models |",
               "|---|---:|---:|---:|---|"])
    for s in SEEDS:
        v3,v4 = (data[k][str(s)]["train_s"] for k in ("v3","training"))
        md.append(f"| {s} | {v3:.1f} | {v4:.1f} | {v3+v4:.1f} | "
                  f"[v2](../../runs/mqa-accuracy-v2/mqa-views-{s}-mps/model.pt) · "
                  f"[v3](../../runs/mqa-calendar-v3/seed-{s}/model.pt) · "
                  f"[v4](../../runs/mqa-intent-v4/seed-{s}/model.pt) |")
    md.extend(["", "## Selection and limits", "", choice["rule"], "",
               "All three final checkpoints were measured. The new 216-request fixture was written by "
               "a separate model instance without access to project data, model code or predictions. "
               "Three duplicates were replaced before evaluation. Normalised overlap was zero with all "
               "checked training views, known cohorts, v3 challenge and manual probes. "
               "This small synthetic challenge cannot establish safety on real requests. "
               "Keep human review in place. The original released test split was not evaluated again.",
               "", "[Training plan](../../runs/mqa-intent-v4/plan.json) · "
               "[Selection](../../runs/mqa-intent-v4/selection.json) · "
               "[Fresh challenge manifest](../../runs/mqa-intent-v4/challenge-manifest.json) · "
               "[Benchmarks](../../runs/mqa-intent-v4/bench/) · [Comparison data](summary.json) · "
               "[Reproduction](../../LOCAL.md#calendar-intent-follow-up)", ""])
    return "\n".join(md)


if __name__=="__main__":
    data = collect()
    atomic(OUT/"summary.json", data)
    atomic(OUT/"comparison.svg", report.chart(data["cohorts"],"v4"))
    atomic(OUT/"comparison.md", pretty(data).encode())
    print(OUT/"comparison.md")

