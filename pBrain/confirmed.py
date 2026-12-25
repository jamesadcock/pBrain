"""Build descriptive confirmation tables from frozen observations only.

Test references are only hashed for integrity. Observations come from
committed per-ID predictions, classifications and strict failure traces.
"""

import csv
import io
import json
import math
from collections import Counter
from itertools import combinations
from statistics import mean, stdev

import score
from budget import estimate

from .audit import require
from .bench import stats, times
from .common import REPORT, RUNS, atomic, digest, encode, read, sha
from .confirm import (
    MANIFEST,
    NAMES,
    SEEDS,
    SELECTION,
    receipt,
    run_id,
    verify_plan,
    verify_selection,
)
from .pipeline import jobs
from .confirm_chart import plot

MIB = 2**20
FIELDS = ("minutes", "percent", "degrees", "quantity", "time")
METRICS = (
    "exact_pct",
    "false_pct",
    "actions_pct",
    "json_pct",
    "schema_pct",
    "tool_pct",
    "eos_pct",
    "clarify_pct",
    "unsupported_pct",
    "p50_ms",
    "p95_ms",
    "mean_ms",
    "successes_s",
    "peak_mib",
    "emitted",
    "request_s",
)


def distribution(values):
    require(
        len(values) == 3 and all(math.isfinite(x) for x in values),
        "expected three finite observations",
    )
    return {"mean": mean(values), "sd": stdev(values), "values": values}


def summarise(records, keys):
    return {key: distribution([r[key] for r in records]) for key in keys}


def frontier(observations):
    """Maximise exact rate and minimise warm latency and peak RSS."""
    return [
        name
        for name, (quality, latency, rss) in observations.items()
        if not any(
            q >= quality and t <= latency and r <= rss
            and (q, t, r) != (quality, latency, rss)
            for q, t, r in observations.values()
        )
    ]


def export_csv(file, rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(REPORT / file, out.getvalue().encode())


def errors(rows):
    categories = Counter()
    fields = Counter()
    confusion = Counter()
    examples = {}
    families = Counter()
    false_tools = Counter()
    number_misses = Counter()
    for row in rows:
        target = row["target"]
        f = row["flags"]
        pred = row["prediction"]
        tool = target["tool"]
        families[row.get("family", "unknown")] += 1
        obj = score.parse(pred["text"]) if f["json_valid"] else None
        name = obj.get("tool") if isinstance(obj, dict) else None
        if not f["tool_correct"]:
            confusion[f"{tool} → {name or 'unreadable'}"] += 1
        if not target["args"] and f["emitted_call"]:
            categories[tool + "_false"] += 1
            false_tools[tool + " → " + name] += 1
        if f["tool_correct"]:
            args = obj.get("args")
            for k, value in target["args"].items():
                if k in FIELDS and (
                    not isinstance(args, dict)
                    or type(args.get(k)) is not type(value)
                    or args[k] != value
                ):
                    number_misses[k] += 1
                    examples.setdefault("number", row)
        if not f["schema_valid"]:
            category = "schema"
        elif not f["tool_correct"]:
            category = "wrong_tool"
        elif obj != target:
            category = "arguments"
            for k, v in target["args"].items():
                if obj["args"].get(k) != v:
                    fields[k] += 1
        else:
            category = "termination"
        categories[category] += 1
        examples.setdefault(category, row)
        if not target["args"] and f["emitted_call"]:
            examples.setdefault(tool, row)
    return {
        "categories": dict(categories),
        "wrong_fields": dict(fields),
        "confusion": dict(confusion.most_common()),
        "false_tools": dict(false_tools.most_common()),
        "families": dict(families.most_common()),
        "wrong_numbers_right_tool": dict(number_misses),
        "examples": examples,
    }


def requests(path, split, info, checkpoint):
    a = read(path / f"{split}-1-0.json")
    m = a["meta"]
    q = a["metrics"]
    preds = score.load(path / f"{split}-predictions.jsonl")
    failures = score.load(path / f"{split}-failures.jsonl")
    ids = [p["id"] for p in preds]
    bad = {f["id"] for f in failures}
    require(
        len(set(ids)) == len(ids) == q["count"] == 1000
        and q["no_call_count"] == 250
        and ids == [r["id"] for r in a["raw"]],
        "request IDs",
    )
    require(
        m["checkpoint"] == checkpoint
        and m["manifest"] == sha(MANIFEST)
        and m["model"] == info["model"]
        and m["seed"] == info["seed"]
        and m["source"] == info["source"]
        and m["kind"] == split
        and m["threads"] == m["interop"] == 1
        and m["profile"] == "confirm"
        and m["samples"] == 1000
        and m["precision"] == "float32"
        and m["device"] == "cpu"
        and m["split_hash"] == info["inputs"]["hashes"][split + ".jsonl"],
        "request provenance",
    )
    if split == "test":
        require(m["selection"] == sha(SELECTION), "wrong selection")
    by_id = score.index(preds)
    require(
        len(bad) == len(failures) == 1000 - round(q["rates"]["exact"] * 1000)
        and all(
            by_id[f["id"]] == f["prediction"]
            and f["flags"] == score.assess(f, f["prediction"])
            and not f["flags"]["exact"]
            for f in failures
        ),
        "error trace",
    )
    durations = [r["ns"] for r in a["raw"]]
    require(
        stats(durations) == a["summary"]
        and len(a["warmups"]) == 3
        and all(
            r["end_ns"] - r["start_ns"] == r["ns"] > 0 and 1 <= r["emitted"] <= 64
            for r in a["raw"]
        ),
        "raw times",
    )
    require(
        math.isclose((1000 - len(bad)) * 1e9 / sum(durations), a["successes_s"]),
        "incorrect throughput",
    )
    tools = {k: round(v["n"] * v["exact"]) for k, v in q["per_tool"].items()}
    require(
        sum(tools.values()) == 1000 - len(bad)
        and all(v["n"] == 125 for v in q["per_tool"].values()),
        "tools",
    )
    traces = errors(failures)
    cats = traces["categories"]
    require(
        cats.get("clarify_false", 0) + cats.get("unsupported_false", 0)
        == q["false_call_count"],
        "false calls",
    )
    row = {
        "split": split,
        "model": info["model"],
        "seed": info["seed"],
        "run": path.name,
        "exact": 1000 - len(bad),
        "count": 1000,
        "exact_pct": (1000 - len(bad)) / 10,
        "false_calls": q["false_call_count"],
        "negatives": 250,
        "false_pct": q["false_call_count"] * 0.4,
        "correct_actions": q["counts"]["correct_calls"],
        "actions_pct": q["counts"]["correct_calls"] / 7.5,
        "json_pct": q["rates"]["json_valid"] * 100,
        "schema_pct": q["rates"]["schema_valid"] * 100,
        "tool_pct": q["rates"]["tool_correct"] * 100,
        "eos_pct": q["rates"]["eos"] * 100,
        "clarify_pct": tools["clarify"] * 0.8,
        "unsupported_pct": tools["unsupported"] * 0.8,
        "p50_ms": a["summary"]["median"] / 1e6,
        "p95_ms": a["summary"]["p95"] / 1e6,
        "mean_ms": a["summary"]["mean"] / 1e6,
        "successes_s": a["successes_s"],
        "peak_mib": m["peak_rss"] / MIB,
        "emitted": a["emitted"],
        "request_s": sum(durations) / 1e9,
        "startup_ms": m["startup_ns"] / 1e6,
        "first_call_ms": a["warmups"][0]["ns"] / 1e6,
        "load_ms": m["load_ns"] / 1e6,
        "parameter_bytes": m["weight_bytes"],
        "file_bytes": m["file_bytes"],
        "max_live_bytes": max(r["live"] for r in a["raw"]),
        "reserved_bytes": a["reserved"],
        "controls": sum(len(r["controls"]) for r in a["raw"]),
        "profile": m["profile"],
        "device": m["device"],
        "trained_on": m["trained_on"],
        "precision": m["precision"],
        "implementation": m["implementation"],
        "runtime": m["torch"],
        "threads": m["threads"],
        "interop": m["interop"],
        "source": m["source"],
        "manifest": m["manifest"],
        "split_hash": m["split_hash"],
        "tokenizer": info["inputs"]["hashes"]["tokenizer.json"],
        "ordered_ids": digest(encode(ids)),
        "checkpoint": checkpoint,
    }
    for k, v in tools.items():
        row["exact_" + k] = v
    for k in FIELDS:
        row[k + "_correct"] = q["fields"][k + "_correct"]
        row[k + "_total"] = q["fields"][k]
    for k in (
        "wrong_tool",
        "schema",
        "arguments",
        "termination",
        "unsupported_false",
        "clarify_false",
    ):
        row[k] = cats.get(k, 0)
    return row, bad, digest(encode(ids)), traces


def training(path):
    tr = read(path / "training.json")
    history = score.load(path / "history.jsonl")
    epochs = []
    for k in range(3):
        group = history[k * 375 : (k + 1) * 375]
        epochs.append(
            sum(r["loss"] * r["labels"] for r in group)
            / sum(r["labels"] for r in group)
        )
    steady = history[5:]
    t = sum(r["seconds"] for r in steady)
    loss = read(path / "loss-1-0.json")
    return {
        "train_s": tr["train_s"],
        "stage_s": read(path / "train.receipt.json")["elapsed_s"],
        "model_mib": (path / "model.pt").stat().st_size / MIB,
        "parameters": loss["meta"]["parameters"],
        "labels": tr["labels"],
        "inputs": tr["inputs"],
        "train_peak_mib": tr["memory"]["peak_rss"] / MIB,
        "mps_live_mib": max(r["live"] for r in history) / MIB,
        "mps_driver_mib": max(r["driver"] for r in history) / MIB,
        "examples_s": len(steady) * 64 / t,
        "input_tokens_s": sum(r["inputs"] for r in steady) / t,
        "supervised_s": sum(r["labels"] for r in steady) / t,
        "epoch1": epochs[0],
        "epoch2": epochs[1],
        "epoch3": epochs[2],
        "val_nats": loss["nats"],
        "ppl": loss["ppl"],
        "gap_nats": loss["nats"] - epochs[2],
        "validation_s": loss["ns"] / 1e9,
        "export_error": tr["export_error"],
        "cache_error": tr["cache_error"],
    }


def fixed_rows(path, info):
    cfg = info["config"]
    pattern = next(m["pattern"] for m in cfg["models"] if m["id"] == info["model"])
    for _, t, n in jobs(False)[2:]:
        a = read(path / f"fixed-{t}-{n}.json")
        s = a["summary"]
        require(
            a["prompt_live"] == estimate(cfg, pattern, n)[1]
            and a["end_cache"]["live"]
            == a["end_cache"]["reserved"]
            == estimate(cfg, pattern, n + 32)[1],
            "state mismatch",
        )
        for key in times(a["raw"][0]["stamps_ns"]):
            require(stats([r[key] for r in a["raw"]]) == s[key], "timing mismatch")
        yield {
            "model": info["model"],
            "seed": info["seed"],
            "threads": t,
            "prefix": n,
            "trials": len(a["raw"]),
            "allocation_ms": a["allocation_ns"] / 1e6,
            "startup_ms": a["meta"]["startup_ns"] / 1e6,
            "load_ms": a["meta"]["load_ns"] / 1e6,
            "prefill_ms": s["prefill_ns"]["median"] / 1e6,
            "prefill_p95_ms": s["prefill_ns"]["p95"] / 1e6,
            "ttft_ms": s["ttft_ns"]["median"] / 1e6,
            "ttft_p95_ms": s["ttft_ns"]["p95"] / 1e6,
            "tokens_s": s["tokens_s"]["median"],
            "decode_ms": s["decode_ns"]["median"] / 1e6,
            "decode_p95_ms": s["decode_ns"]["p95"] / 1e6,
            "live_mib": a["prompt_live"] / MIB,
            "reserved_mib": a["end_cache"]["reserved"] / MIB,
            "peak_mib": a["meta"]["peak_rss"] / MIB,
            "run": path.name,
            "checkpoint": a["meta"]["checkpoint"],
            "manifest": a["meta"]["manifest"],
            "input_hash": a["meta"]["fixed"],
        }


def aggregate(rows, failures):
    by = {(r["model"], r["seed"]): r for r in rows}
    require(len(by) == len(rows) == 15, "duplicate or missing runs")
    summary = {}
    pairs = {}
    for name in NAMES:
        group = [by[name, s] for s in SEEDS]
        common = set.intersection(*(failures[name, s] for s in SEEDS))
        union = set.union(*(failures[name, s] for s in SEEDS))
        summary[name] = {
            "stats": summarise(group, METRICS),
            "always_failed": len(common),
            "always_correct": 1000 - len(union),
            "repeated_failure_ids": sorted(common),
        }
    for a, b in combinations(NAMES, 2):
        changes = []
        for seed in SEEDS:
            x, y = by[a, seed], by[b, seed]
            changes.append(
                dict(
                    seed=seed,
                    gained=len(failures[a, seed] - failures[b, seed]),
                    lost=len(failures[b, seed] - failures[a, seed]),
                    **{k: y[k] - x[k] for k in METRICS},
                )
            )
        pairs[a + " → " + b] = {
            "differences": changes,
            "stats": summarise(changes, METRICS),
        }
    return summary, pairs


def assemble():
    plan = verify_plan()
    frozen = verify_selection(plan)
    final = read(REPORT / "final-eval.json")
    require(
        final["selection"] == sha(SELECTION)
        and set(final["receipts"]) == set(frozen["runs"]),
        "final freeze",
    )
    metrics = {}
    training_rows = []
    fixed = []
    cohorts = {}
    stage_totals = Counter()
    for split in ("val", "test"):
        seen = set()
        reports = []
        failures = {}
        traces = {}
        for trial in plan["trials"]:
            name, seed, run = trial["model"], trial["seed"], trial["run"]
            path = RUNS / run
            info = read(path / "identity.json")
            stages = ["test-1-0"] if split == "test" else frozen["runs"][run]["stages"]
            for key in stages:
                stage_totals[key.split("-")[0]] += read(
                    path / f"{key}.receipt.json"
                )["elapsed_s"]
            if split == "test":
                require(receipt(path, "test") == final["receipts"][run], "test receipt")
            else:
                training_rows.append(
                    dict(model=name, seed=seed, run=run, **training(path))
                )
                fixed.extend(fixed_rows(path, info))
            r, bad, h, trace = requests(
                path, split, info, frozen["runs"][run]["checkpoint"]
            )
            seen.add(h)
            ids = {p["id"] for p in score.load(path / f"{split}-predictions.jsonl")}
            require(ids == cohorts.setdefault(split, ids), "inconsistent cohort")
            r["schedule"] = frozen["runs"][run]["schedule"]
            reports.append(r)
            failures[name, seed] = bad
            traces[run] = trace
        require(len(seen) == 1, "unpaired IDs")
        summary, pairs = aggregate(reports, failures)
        metrics[split] = {
            "frontier": frontier({
                name: tuple(v["stats"][k]["mean"]
                            for k in ("exact_pct", "p50_ms", "peak_mib"))
                for name, v in summary.items()
            }),
            "rows": reports,
            "summary": summary,
            "paired": pairs,
            "errors": traces,
            "ids": seen.pop(),
        }
    require(cohorts["val"].isdisjoint(cohorts["test"]), "split overlap")
    return dict(
        manifest=sha(MANIFEST),
        selection=sha(SELECTION),
        final=sha(REPORT / "final-eval.json"),
        decision=frozen["decision"],
        elapsed_s=dict(stage_totals),
        training=training_rows,
        fixed=fixed,
        **metrics,
    )


def pm(d, decimals=2):
    return f"{d['mean']:.{decimals}f} ± {d['sd']:.{decimals}f}"


def quality_table(data, split):
    part = data[split]
    lines = [
        "| Model | Exact % | Actions % | False calls % | JSON % | Valid schema % | p50 ms | p95 ms | Correct/s | Peak MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        s = part["summary"][name]["stats"]
        keys = (
            "exact_pct",
            "actions_pct",
            "false_pct",
            "json_pct",
            "schema_pct",
            "p50_ms",
            "p95_ms",
            "successes_s",
            "peak_mib",
        )
        lines.append(f"| {name} | " + " | ".join(pm(s[k]) for k in keys) + " |")
    lines += [
        "",
        "The models on the quality, latency and memory frontier are "
        + ", ".join(part["frontier"])
        + ". No other model matched or improved all three seed means with at least one strict improvement. This descriptive comparison does not change the selection rule.",
        "",
        "### Exact rates by tool and termination",
        "",
        "Each tool has 125 references per seed. EOS and correct tool rates use all 1,000 requests per seed. All values are percentages.",
        "",
        "| Model | Timer | Light | Heat | Item | Alarm | Event | Clarify | Unsupported | Correct tool | EOS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        rs = [r for r in part["rows"] if r["model"] == name]
        keys = ("set_timer", "set_light", "set_heat", "add_item", "set_alarm",
                "add_event", "clarify", "unsupported")
        values = [distribution([r["exact_" + k] * 0.8 for r in rs]) for k in keys]
        values += [part["summary"][name]["stats"][k] for k in ("tool_pct", "eos_pct")]
        lines.append(f"| {name} | " + " | ".join(pm(v, 1) for v in values) + " |")
    lines += [
        "",
        "### Individual seeds",
        "",
        "| Run | Exact /1,000 | Actions /750 | False calls /250 | Clarify /125 | Unsupported /125 | Correct tool /1,000 | Median ms | Peak MiB | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in part["rows"]:
        base = "../runs/" + r["run"]
        lines.append(
            f"| [{r['model']} · {r['seed']}]({base}/{split}-1-0.json) | {r['exact']} | {r['correct_actions']} | {r['false_calls']} | {r['exact_clarify']} | {r['exact_unsupported']} | {round(r['tool_pct'] * 10)} | {r['p50_ms']:.2f} | {r['peak_mib']:.1f} | [trace]({base}/{split}-failures.jsonl) |"
        )
    lines += [
        "",
        "### Differences paired by seed",
        "",
        "Subtract the model on the left from the one on the right. Higher exact and lower false-call rate are better. The first three columns show exact-rate differences in percentage points.",
        "",
        "| Pair | 17 | 29 | 43 | Exact Δ pp | False Δ pp | Median Δ ms | Peak Δ MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair, v in part["paired"].items():
        s = v["stats"]
        diffs = " | ".join(f"{r['exact_pct']:+.1f}" for r in v["differences"])
        lines.append(
            f"| {pair} | {diffs} | "
            + " | ".join(
                pm(s[k]) for k in ("exact_pct", "false_pct", "p50_ms", "peak_mib")
            )
            + " |"
        )
    return lines


def error_table(data, split):
    lines = [
        "| Model | Wrong tool | Wrong arguments | Invalid schema | Missing EOS only | False on clarify /375 | False on unsupported /375 | Missed by all seeds /1,000 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        rows = [r for r in data[split]["rows"] if r["model"] == name]
        totals = [
            sum(r[k] for r in rows)
            for k in (
                "wrong_tool",
                "arguments",
                "schema",
                "termination",
                "clarify_false",
                "unsupported_false",
            )
        ]
        lines.append(
            f"| {name} | "
            + " | ".join(map(str, totals))
            + f" | {data[split]['summary'][name]['always_failed']} |"
        )
    lines += [
        "",
        "The first four categories are mutually exclusive across 3,000 outputs per model. Invalid schema takes priority over routing and argument errors. False calls are also counted separately by negative class. The last column counts distinct prompts.",
        "",
        "| Model | Minutes /375 | Percent /375 | Degrees /375 | Quantity /375 | Time /750 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        rows = [r for r in data[split]["rows"] if r["model"] == name]
        lines.append(
            f"| {name} | "
            + " | ".join(str(sum(r[k + "_correct"] for r in rows)) for k in FIELDS)
            + " |"
        )
    lines += [
        "",
        "A field match requires the correct tool, type and value. Other fields may still be wrong. Counts combine the same prompts across three seeds.",
    ]
    return lines


def fixed_table(data):
    lines = [
        "## Fixed work on CPU",
        "",
        "Each cell summarises three seed-level measurements. A fresh batch-one worker ran three warmups and 30 measured trials per setting. Prefill includes final prompt logits. Decode consumes 32 forced tokens after the initial prediction. Live cache is measured at the prompt end and the reservation allows 32 additional tokens. Prefixes over 128 test speed only. The suite rotated the model order between settings. The fixed-work CSV includes median and nearest-rank p95 times. Tail estimates from 30 trials are approximate.",
        "",
        "| Model | Threads | Tokens | Live MiB | Reserved MiB | Prefill ms | First token ms | Decode tokens/s | Peak MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        for _, t, n in jobs(False)[2:]:
            rs = [
                r
                for r in data["fixed"]
                if (r["model"], r["threads"], r["prefix"]) == (name, t, n)
            ]
            s = summarise(rs, ("prefill_ms", "ttft_ms", "tokens_s", "peak_mib"))
            lines.append(
                f"| {name} | {t} | {n} | {rs[0]['live_mib']:.3f} | {rs[0]['reserved_mib']:.3f} | {pm(s['prefill_ms'])} | {pm(s['ttft_ms'])} | {pm(s['tokens_s'], 1)} | {pm(s['peak_mib'], 1)} |"
            )
    return lines


def examples(data, name):
    lines = []
    traces = data["test"]["errors"]
    seen = set()
    for key in ("number", "unsupported", "clarify", "wrong_tool", "schema"):
        for seed in SEEDS:
            run = run_id(name, seed)
            row = traces[run]["examples"].get(key)
            if row and row["id"] not in seen:
                seen.add(row["id"])
                target = json.dumps(row["target"], separators=(",", ":"))
                lines.append(
                    f"- [{name} · {seed} · {row['id']}](../runs/{run}/test-failures.jsonl) — {row['prompt']}  \n  Expected `{target}`  \n  Generated `{row['prediction']['text']}` (EOS {row['prediction']['ended']})"
                )
                break
    return lines


def interpretation(data, split, name):
    traces = [data[split]["errors"][run_id(name, seed)] for seed in SEEDS]

    def pool(key):
        return sum((Counter(t[key]) for t in traces), Counter())

    misses = pool("wrong_numbers_right_tool")
    categories = pool("categories")
    routes = pool("false_tools")
    families = pool("families")
    lines = [
        f"For {name}, {categories['unsupported_false']}/375 unsupported requests and "
        f"{categories['clarify_false']}/375 incomplete requests elicited a schema-valid action proposal. "
        f"Even with the intended tool, {sum(misses.values())} numeric or time fields were incorrect or absent."
    ]
    if misses:
        lines.append("The affected fields were " + ", ".join(
            f"`{key}` ({count})" for key, count in misses.most_common()
        ) + ".")
    if routes:
        route, n = routes.most_common(1)[0]
        lines.append(f"The most frequent false-call route was {route} ({n} outputs).")
    if families:
        family, n = families.most_common(1)[0]
        lines.append(f"The wording family with the most failures was `{family}` ({n} outputs across the three seeds).")
    return " ".join(lines)


def render(data):
    decision = data["decision"]
    selected = decision["overall"]["selected"]
    leaders = [d["leader"] for d in decision["per_seed"].values()]
    picks = [d["selected"] for d in decision["per_seed"].values()]
    val = data["val"]["summary"][selected]["stats"]
    test = data["test"]["summary"][selected]["stats"]
    eligible = ", ".join(decision["overall"]["eligible"])
    elapsed = data["elapsed_s"]
    exacts = test["exact_pct"]["values"]
    failed = data["test"]["summary"][selected]["always_failed"]
    comparisons = []
    if selected != "dense":
        diff = data["test"]["paired"][f"dense → {selected}"]["stats"]["exact_pct"]
        comparisons.append(
            f"Compared with dense, the paired test difference was {pm(diff)} percentage points. "
            f"Across seeds, {selected} scored between {min(exacts):.1f}% and {max(exacts):.1f}% exact. "
            f"All three initialisations failed on the same {failed} test prompts."
        )
    stable = (
        "The same model was selected at all three seeds."
        if len(set(picks)) == 1
        else "The choice changed with the seed. Treat the pooled selection as provisional."
    )
    lines = [
        "# pBrain · Three-seed confirmation",
        "",
        (
            f"**Validation selected {selected}.** Its exact rate averaged {pm(val['exact_pct'])}% on validation and {pm(test['exact_pct'])}% on the sealed test. "
            f"On test, it produced actionable calls on {pm(test['false_pct'])}% of requests requiring clarification or refusal. "
            "The false calls and argument mistakes make unattended use unsafe."
        ),
        "",
        f"At one CPU thread, the selected model averaged {pm(val['successes_s'])} exact validation requests/s, with a mean of seed medians of {pm(val['p50_ms'])} ms and peak process RSS of {pm(val['peak_mib'])} MiB. {stable}",
        "",
        *comparisons,
        "",
        "[Per-run CSV](confirmed.csv) · [Statistics and paired differences](confirmed.json) · [Training CSV](confirmed-training.csv) · [Fixed-work CSV](confirmed-fixed.csv) · [Frozen selection](frozen-selection.json) · [Final receipts](final-eval.json)",
        "",
        "![Exact matches and false calls for all three seeds on validation and final test](confirmed.svg)",
        "",
        "## Design and selection",
        "",
        "Fifteen independent FP32 MPS runs on the 32 GiB Apple M6. Seeds 17, 29 and 43 each used the same three frozen shuffles across architectures. Every run started from fresh weights, with 72,000 example presentations, 1,234,029 supervised labels, 1,125 AdamW updates, a 57-step warmup and cosine decay. The screen checkpoints were excluded.",
        "",
        (
            f"Recorded stage times include {elapsed['train']/60:.1f} minutes of training workers with setup, checkpointing and export, "
            f"{elapsed['loss']/60:.1f} minutes of teacher-forced validation, {elapsed['val']/60:.1f} minutes of validation requests, "
            f"{elapsed['fixed']/60:.1f} minutes of fixed work and {elapsed['test']/60:.1f} minutes of final evaluation. "
            "These times exclude verification between workers. The training CSV also gives steady throughput after the first five updates and separate peaks for MPS live tensors and driver allocations sampled after each update."
        ),
        "",
        (
            f"At seeds 17, 29 and 43 the exact leaders were {', '.join(leaders)}, respectively. Applying the full rule gave {', '.join(picks)}. "
            f"The pooled exact leader was {decision['overall']['leader']}. The eligible set contained {eligible}. "
            "The rule retained models within two percentage points of the leader's mean exact rate and no more than one point above its false-call rate. It then minimised pooled warm median latency, breaking ties by mean peak RSS and experiment order."
        ),
        "",
        "All values with ± are arithmetic means and sample standard deviations across three seeds. Seed-level rates use the same 1,000 requests per split, including 750 actions and 250 negatives. This is descriptive evidence, with only three initialisations and repeated prompts.",
        "",
        "## Validation",
        "",
        "These measurements alone determined selection. Warm request timing spans tokenisation, greedy decoding, detokenisation and strict parsing. Three warmups on training prompts, gold comparisons and disk writes are excluded. Correct/s divides exact responses by summed request time. Each process has one intra-op and one inter-op thread.",
        "",
        *quality_table(data, "val"),
        "",
        "### Validation failure patterns",
        "",
        *error_table(data, "val"),
        "",
        interpretation(data, "val", selected),
        "",
        "## Final test",
        "",
        "The selection receipt was frozen before opening the holdout. Every final checkpoint received the same unseen 1,000 requests once. Greedy generation was capped at 64 tokens including EOS. No repair, retry, external action or tuning was performed. Test RSS includes loading the full optimiser checkpoint to verify the export. Use the validation workers for deployment-proxy RSS.",
        "",
        *quality_table(data, "test"),
        "",
        "### Test failure patterns",
        "",
        *error_table(data, "test"),
        "",
        interpretation(data, "test", selected),
        "",
        f"### Examples from {selected}",
        "",
        *examples(data, selected),
        "",
        "## Training and generalisation",
        "",
        "| Model | Training s | Epoch 1 | Epoch 2 | Epoch 3 | Validation | Validation − epoch 3 | Test − validation exact pp |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        summaries = summarise(
            [r for r in data["training"] if r["model"] == name],
            ("train_s", "epoch1", "epoch2", "epoch3", "val_nats", "gap_nats"),
        )
        differences = [
            b - a
            for a, b in zip(
                data["val"]["summary"][name]["stats"]["exact_pct"]["values"],
                data["test"]["summary"][name]["stats"]["exact_pct"]["values"],
                strict=True,
            )
        ]
        lines.append(
            f"| {name} | {pm(summaries['train_s'], 1)} | "
            + " | ".join(
                pm(summaries[k], 5)
                for k in ("epoch1", "epoch2", "epoch3", "val_nats", "gap_nats")
            )
            + f" | {pm(distribution(differences))} |"
        )
    positive = sum(r["gap_nats"] > 0 for r in data["training"])
    lines += [
        "",
        (
            f"Loss is response-only cross-entropy in nats including EOS. Epoch values are label-weighted online losses. Final teacher-forced validation loss exceeded third-epoch training loss in {positive}/15 runs. "
            "Low training loss alongside persistent errors on unfamiliar phrasings is consistent with overfitting to training wording. The validation and test splits use different template families, so split differences also reflect difficulty. Only the final checkpoint was evaluated, which precludes identifying the best epoch."
        ),
        "",
        *fixed_table(data),
        "",
        "## Scope and reproducibility",
        "",
        "The synthetic benchmark measures familiar values in held-out wording families. Independent human requests are needed to assess corrections, ambiguity and unfamiliar combinations. CPU RSS includes Python, transient work and allocator overhead. Measure memory, power and latency again on the intended device. A thread limit does not establish physical core affinity.",
        "",
        "The test set has now been released. Use validation for subsequent development and a fresh independent holdout for new final claims.",
        "",
        (
            "[Trial manifest](confirm-manifest.json) · [Environment](confirm-environment.json) · [Ledger](../LAB.md) · [Reproduction commands](../LOCAL.md). "
            "The per-seed links point to raw timings and failure traces. The same directories contain predictions, epoch records, individual fixed trials, model exports and verification receipts. Rebuild from those files with `python -m pBrain compare --profile confirm`."
        ),
    ]
    return "\n".join(lines) + "\n"


def report():
    data = assemble()
    export_csv("confirmed.csv", data["val"]["rows"] + data["test"]["rows"])
    export_csv("confirmed-training.csv", data["training"])
    export_csv("confirmed-fixed.csv", data["fixed"])
    atomic(REPORT / "confirmed.json", data)
    atomic(REPORT / "confirmed.svg", plot(data, NAMES).encode())
    atomic(REPORT / "confirmed.md", render(data).encode())
    print("verified", data["decision"]["overall"])
