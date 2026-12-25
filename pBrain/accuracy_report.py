"""Rebuild the MQA comparison from frozen validation decisions and independent journals."""
from statistics import mean, stdev

from make_data import FIELDS

from .accuracy_check import CHOICE, RESULTS, run as check
from .accuracy_select import observations, selection
from .audit import require
from .common import REPORT, RUNS, atomic, read, sha
from .confirm import SEEDS

OUT = REPORT / "mqa-accuracy"


def total(records, field):
    return sum(r[field] for r in records)


def summary(records):
    def pct(field, count):
        return 100 * total(records, field) / total(records, count)

    result = dict(exact_pct=pct("exact", "n"), action_pct=pct("actions", "calls"),
                  false_pct=pct("false", "negatives"), sd=stdev(r["exact_pct"] for r in records))
    for field in ["exact", "n", "actions", "calls", "false", "negatives", "wrong_arguments", *FIELDS]:
        result[field] = total(records, field)
    for field in ["valid_schema_pct", "p50_ms", "p95_ms", "val_nats", "train_s", "correct_s", "peak_mib"]:
        if field in records[0]:
            result[field] = mean(r[field] for r in records)
    return result


def ratio(r, field, denom, metric):
    return f"{r[field]:,}/{r[denom]:,} ({r[metric]:.2f}%)"


def describe(name, r):
    return (f"| {name} | {ratio(r,'exact','n','exact_pct')} | {r['sd']:.2f} | "
            f"{ratio(r,'actions','calls','action_pct')} | {ratio(r,'false','negatives','false_pct')} | "
            f"{r['valid_schema_pct']:.2f}% |")


def main():
    first, second = trials = [read(RUNS / f"mqa-accuracy-v{i}" / "validation-decision.json")
                              for i in (1, 2)]
    choice = read(CHOICE)
    require(choice == selection(trials), "selection disagrees with frozen decisions")
    check(verify=True)
    independent = read(RESULTS)
    version = choice["experiment"]
    chosen = next(t for t in trials if t["experiment"] == version)
    require(independent["experiment"] == version and independent["n"] == 160, "wrong check")
    labels = ["Original MQA", "Rephrasing (v1)", "Rephrasing + noise (v2)"]
    groups = [observations(first, "control"), observations(first), observations(second)]
    validation = [summary(g) for g in groups]
    extra = [summary(observations(independent, a)) for a in ("control", "candidate")]
    idx = 1 if chosen is first else 2
    selected = validation[idx]
    inputs = [read(RUNS / groups[0][0]["run"] / "training.json")["inputs"]]
    inputs.extend(sum(v["inputs"] for v in read(RUNS / t["experiment"] / "plan.json")["views"])
                  for t in trials)
    raw = dict(selection=choice, validation=dict(zip(labels, validation)),
               independent=dict(zip(["Original MQA", labels[idx]], extra)),
               inputs=dict(zip(labels, inputs)), independent_result=sha(RESULTS))
    atomic(OUT / "summary.json", raw)
    head = ["| Training | Exact match | Seed SD (pp) | Correct actions | False calls | Valid schema |",
            "|---|---:|---:|---:|---:|---:|"]
    lines = [
        "# MQA accuracy experiments",
        "",
        f"**{labels[idx]}** reached **{selected['exact_pct']:.2f}%** validation exact match, "
        f"up **{chosen['exact_pp']['mean']:.2f} percentage points** from "
        f"{validation[0]['exact_pct']:.2f}%. On independent synthetic commands, exact match rose "
        f"from {extra[0]['exact_pct']:.2f}% to **{extra[1]['exact_pct']:.2f}%**.",
        "",
        f"**Calendar events regressed.** Correct calendar actions fell from {validation[0]['add_event']} "
        f"to {selected['add_event']} out of 375 validation attempts. The selected checkpoints handled "
        f"{extra[1]['add_event']}/60 independent calendar attempts correctly and emitted "
        f"{extra[1]['false']}/{extra[1]['negatives']} false calls across all independent no-action requests. "
        "Keep these models in preview mode.",
        "",
        "## Validation",
        "",
        "All three seeds answered the same 1,000 requests. Counts pool predictions across seeds. "
        "Each request has one expected JSON object. Exact match requires EOS, a valid schema, the "
        "right tool and every argument. False calls count valid actions on requests that require "
        "clarification or refusal. A malformed answer can avoid a false call and still fail exact match.",
        "", *head, *[describe(n,r) for n,r in zip(labels,validation)], "",
        "### Paired changes by seed",
        "",
        "| Recipe | Seed | Control | Candidate | Gain (pp) | Newly correct | Newly wrong | False calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, trial in enumerate(trials, 1):
        for a, b, p in zip(groups[0], groups[i], trial["pairs"], strict=True):
            lines.append(f"| v{i} | {b['seed']} | {a['exact']} | {b['exact']} | {p['exact_pp']:+.2f} | "
                         f"{len(p['gained'])} | {len(p['lost'])} | {a['false']} → {b['false']} |")
    lines.extend([
        "",
        f"Across the three matched seeds the selected gain was {chosen['exact_pp']['mean']:+.2f} ± "
        f"{chosen['exact_pp']['sd']:.2f} points (sample SD). The score distribution measures seed "
        "variation on a common set of prompts. It does not quantify uncertainty on new language.",
        "",
        "## Independent synthetic check",
        "",
        "A separate model instance wrote 20 commands per label without the training prompts, "
        "validation examples, model code or predictions. The fixture was frozen before selection. "
        "It had no normalized matches with the training data, selected prompt variants or validation. "
        "The three control and three selected checkpoints each answered all 160 requests once.",
        "", *head, describe(labels[0],extra[0]), describe(labels[idx],extra[1]), "",
        "| Seed | Control | Selected | Gain (pp) | Newly correct | Newly wrong | False calls |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for a,b,p in zip(observations(independent,"control"), observations(independent), independent["pairs"], strict=True):
        lines.append(f"| {p['seed']} | {a['exact']}/160 | {b['exact']}/160 | {p['exact_pp']:+.2f} | "
                     f"{len(p['gained'])} | {len(p['lost'])} | {a['false']} → {b['false']} |")
    lines.extend([
        "", "## Correct responses by tool", "",
        "| Tool | Control /375 | v1 /375 | v2 /375 | Independent control /60 | Independent selected /60 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for field in FIELDS:
        lines.append(f"| `{field}` | " + " | ".join(str(r[field]) for r in [*validation,*extra]) + " |")
    lines.extend(["", "## Cost", "",
        "The training examples, number of steps and response tokens were fixed. Longer prompts "
        "increase training work. Each latency column averages the three seeds’ one-thread CPU "
        "request percentiles. Output lengths vary. Training times are for one seed on MPS. "
        "The original measurements were reused, so small speed differences can reflect machine load.",
        "",
        "| Training | Input tokens per seed | Train (s) | Loss (nats) | p50 (ms) | p95 (ms) | Correct/s |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for name,x,r in zip(labels, inputs, validation, strict=True):
        lines.append(f"| {name} | {x:,} | {r['train_s']:.1f} | {r['val_nats']:.4f} | "
                     f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['correct_s']:.2f} |")
    lines.extend([
        "", "## Method and limits", "",
        "The [MQA decoder](../../spec/mqa-overview.svg) has 12 blocks, four queries per key/value "
        "head, width 256 and a 1,152-wide feed-forward layer. All variants use 10,098,944 parameters, "
        "a tied embedding and the same tokenizer. Training used seeds 17, 29 and 43 with 1,125 updates, "
        "72,000 examples and 1,234,029 supervised tokens per seed. The audit matched batch order, "
        "learning rates, label counts, precision and final checkpoints. Generation used one FP32 CPU "
        "thread and a greedy 64-token limit with no output correction.",
        "",
        "The [first recipe](../../pBrain/variation.py) varies wording and order during training. "
        "It improved overall validation accuracy but rejected more valid actions. The [second recipe]"
        "(../../pBrain/refine.py) added random letter sequences and filler words to training prompts. "
        "Its design used the first validation results. Both recipes kept the same targets. "
        "Candidates had to improve each seed and avoid increasing pooled false calls. "
        "The highest mean validation exact match won, with correct actions as a tie-breaker.",
        "",
        "The original released test split was left alone. The independent check uses synthetic "
        "requests and the same limited argument vocabulary. Human requests and deployment safety "
        "remain unmeasured. No generated actions were executed.",
        "",
        "## Evidence", "",
        "The first control journal was complete when its read-only SQLite connection failed. "
        "The [reader correction](../../runs/mqa-accuracy-check-v1/reader-fix.json) pins the original plan, "
        "both reader versions and the unchanged journal. All 160 answers were reused. "
        "The audit verified the six journals without regenerating any requests.", "",
        "[Validation v1](../../runs/mqa-accuracy-v1/validation-decision.json) · "
        "[Validation v2](../../runs/mqa-accuracy-v2/validation-decision.json) · "
        "[Selection](../../runs/mqa-accuracy-check-v1/selection.json) · "
        "[Independent results](../../runs/mqa-accuracy-check-v1/results.json) · "
        "[Machine-readable summary](summary.json)", "",
        "Seed 17 was designated in advance for examples. All three selected weight files are available locally.",
        "",
        " · ".join(f"[Seed {s}](../../runs/{version}/mqa-views-{s}-mps/model.pt)" for s in SEEDS),
        "",
    ])
    atomic(OUT / "comparison.md", "\n".join(lines).encode())
    print(OUT / "comparison.md")


if __name__ == "__main__":
    main()

