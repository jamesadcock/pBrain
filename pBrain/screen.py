"""Reproducible validation-only comparison and registered selection rule."""

import csv
import io
from itertools import combinations
from statistics import median

from .audit import collect, require
from .charts import plot
from .common import REPORT, CONFIG, atomic, encode, sha, read, digest


def select(rows):
    require(len({r["model"] for r in rows}) == len(rows), "duplicate model")
    best = max(rows, key=lambda r: r["exact"] / r["total"])
    eligible = [
        r
        for r in rows
        if r["exact"] / r["total"] >= best["exact"] / best["total"] - 0.02
        and r["false_calls"] / r["negatives"]
        <= best["false_calls"] / best["negatives"] + 0.01
    ]
    winner = min(eligible, key=lambda r: (r["p50_ms"], r["peak_mib"]))

    def costs(r):
        return -r["exact"], r["p50_ms"], r["peak_mib"]

    dominated = {
        r["model"]: [
            b["model"]
            for b in rows
            if costs(b) != costs(r) and all(i <= j for i, j in zip(costs(b), costs(r)))
        ]
        for r in rows
    }
    return dict(
        leader=best["model"],
        selected=winner["model"],
        eligible=[r["model"] for r in eligible],
        dominated_by=dominated,
    )


def paired(items):
    result = {}
    for a, b in combinations(items, 2):
        left, right = set(a["exact_ids"]), set(b["exact_ids"])
        key = a["row"]["model"] + " → " + b["row"]["model"]
        result[key] = dict(
            gained=sorted(right - left),
            lost=sorted(left - right),
            both=len(left & right),
            neither=200 - len(left | right),
        )
    return result


def forecast(items):
    train = 9 * sum(v["row"]["train_s"] for v in items)
    evaluation = 3 * sum(v["confirm_eval_s"] for v in items)
    store = 3 * sum(v["storage_bytes"] for v in items)
    return dict(
        training_s=train,
        evaluation_s=evaluation,
        total_s=train + evaluation,
        retained_gib=store / 2**30,
    )


def document(items, decision, pairs, forecast, device):
    rows = [item["row"] for item in items]
    d, m, s, c, h = rows
    pick = next(r for r in rows if r["model"] == decision["selected"])
    doctor = read(REPORT / "doctor.json")
    leaders = max(r["exact"] for r in rows)
    df = items[0]["fields"]
    hq = items[4]["quality"]
    md = [
        "# pBrain · Five-model screen",
        "",
        f"**{pick['model'].capitalize()} leads this screen.** It answered {pick['exact']}/200 requests exactly at {pick['successes_s']:.2f} correct requests/s. "
        f"Median latency was {pick['p50_ms']:.2f} ms and peak request RSS was {pick['peak_mib']:.2f} MiB. "
        f"It emitted actionable calls on {pick['false_calls']}/50 requests needing clarification or refusal. **None is reliable enough for unattended use.**",
        "",
        f"One seed (17), {device.upper()} FP32 training on an {doctor['cpu']} with {int(doctor['ram']) / 2**30:.0f} GiB. Power at preflight was {doctor['power'].split(chr(39))[1] if chr(39) in doctor['power'] else 'unavailable'}. CPU FP32 deployment proxy. "
        "All five trained from scratch for 375 updates each on the same 24,000 rows and 411,343 supervised labels. "
        "The full validation loss covers 1,000 rows. Free generation uses 25 fixed requests per expected tool. Test remains sealed.",
        "",
        "[CSV](screen.csv) · [Raw comparison and paired IDs](screen.json) · [Hardware](doctor.json) · [Dataset](dataset.json) · [Registered rule](../LAB.md)",
        "",
        "## One-thread commands",
        "",
        "| Model | Parameters | File MiB | Peak RSS MiB | Exact /200 | False /50 | JSON /200 | Correct/s | p50 ms | p95 ms | Train s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        name = r["model"]
        link = "control" if name == "dense" else name
        md.append(
            f"| [{name}]({link}.md) | {r['parameters']:,} | {r['model_mib']:.3f} | {r['peak_mib']:.2f} | {r['exact']} | {r['false_calls']} | {r['json_valid']} | {r['successes_s']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['train_s']:.2f} |"
        )
    dominated = [k for k, v in decision["dominated_by"].items() if v]
    md += [
        "",
        "File size includes only exported model weights and serialization. RSS is the lifetime process peak including framework and temporary tensors. "
        "Warm timings include tokenisation, greedy generation, detokenisation and strict parsing. Three training warmups and disk I/O are excluded. "
        "Correct/s divides exact successes by total measured request time. Each request was timed once.",
        "",
        "![Validation quality versus one-thread median latency](screen-quality.svg)",
        "",
        f"The registered rule keeps models within 2 percentage points of the highest exact rate ({leaders / 2:.1f}%) and at most 1 point above that leader's false-call rate. "
        f"Eligible models included {', '.join(decision['eligible'])}. Median latency decides, then peak RSS. "
        f"Using higher exact count, lower median latency and lower peak RSS as the three Pareto objectives, {', '.join(dominated)} were dominated. "
        f"False calls are a separate safety concern. The lowest rate was still {min(r['false_calls'] / r['negatives'] for r in rows):.0%}.",
        "",
        "## What changed",
        "",
        f"- **MQA** cut live state at 128 tokens from 3 to 0.75 MiB. The request process used only {d['peak_mib'] - m['peak_mib']:.2f} MiB less peak RSS ({1 - m['peak_mib'] / d['peak_mib']:.2%}), a small single-run difference. "
        f"It lost {d['exact'] - m['exact']} net successes and took {m['p50_ms'] - d['p50_ms']:.2f} ms longer at the median. Its FFN also widened from 960 to 1,152.",
        f"- **Mamba-2** kept state constant at 869,376 bytes. {round(items[2]['quality']['rates']['schema_valid'] * 200)}/200 outputs were schema-valid, yet only {s['exact']} were exact. Incorrect arguments accounted for {items[2]['wrong']} failures on correctly identified actionable tools. "
        "The chunked path uses 32 steps per chunk and a direct recurrence during decode. No sequential oracle timings enter the table.",
        f"- **Convolution plus MQA** shortened median latency by {m['p50_ms'] - c['p50_ms']:.2f} ms relative to MQA but lost {m['exact'] - c['exact']} net successes. It had the fewest false calls.",
        f"- **Hybrid** gained {len(pairs['conv_mqa → hybrid']['gained'])} and lost {len(pairs['conv_mqa → hybrid']['lost'])} exact requests versus conv_mqa. Correct throughput rose from {c['successes_s']:.2f} to {h['successes_s']:.2f}/s, "
        f"but median latency rose by {h['p50_ms'] - c['p50_ms']:.2f} ms and false calls increased from {c['false_calls']} to {h['false_calls']}. The accuracy gain was useful, but the safety and latency trade-off missed the selection rule. "
        "Layers 2, 6 and 10 also changed FFN width from 960 to 672, so recurrence alone cannot explain the difference.",
        "",
        "## Where answers failed",
        "",
        f"Dense missed or misidentified the tool on {200 - round(items[0]['quality']['rates']['tool_correct'] * 200)} requests. Among correctly routed requests it missed {df.get('title', 0)} event titles, {df.get('item', 0)} item names and {df.get('minutes', 0)} timer values. "
        f"Hybrid copied {hq['fields']['minutes_correct']}/25 timer lengths, yet got only {round(hq['per_tool']['add_event']['exact'] * 25)}/25 complete events and {round(hq['per_tool']['set_alarm']['exact'] * 25)}/25 alarms right.",
        "",
        "| Model | Loss (nats) | Correct tool /200 | Exact actions /150 | Wrong arguments / correctly routed actions | Minutes /25 | Time /50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in items:
        r, q = v["row"], v["quality"]
        md.append(
            f"| {r['model']} | {r['val_nats']:.4f} | {round(q['rates']['tool_correct'] * 200)} | {q['counts']['correct_calls']} | {v['wrong']}/{v['routed']} | {q['fields']['minutes_correct']} | {q['fields']['time_correct']} |"
        )
    md += [
        "",
        "Wrong arguments include schema failures on a correctly named action. Field matches require the expected tool, value and type. "
        "Paired differences below are from identical IDs. Gains and losses refer to the model on the right.",
        "",
        "| Pair | Gained | Lost | Both correct | Neither correct |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in pairs.items():
        md.append(
            f"| {k} | {len(v['gained'])} | {len(v['lost'])} | {v['both']} | {v['neither']} |"
        )
    md += [
        "",
        "## Fixed work",
        "",
        "Each setting used a fresh process, batch one, three complete warmups and ten measured trials. Prefill ends at final prompt logits. "
        "Decode feeds 32 fixed tokens after the first selection. Models used identical stored training IDs. Prefixes over 128 are speed stress tests only. "
        "Thread counts do not establish core affinity. Per-run reports link to all trials, startup costs and nearest-rank p95 estimates.",
        "",
        "![Live FP32 state versus context length](screen-cache.svg)",
    ]
    for key, title in [
        ("live_bytes", "Live state at prompt end (MiB)"),
        ("prefill_ms", "Median prefill (ms)"),
        ("tokens_s", "Median decode (tokens/s)"),
        ("peak_mib", "Peak process RSS (MiB)"),
    ]:
        md += [
            "",
            "### " + title,
            "",
            "| Model | Threads | 32 | 128 | 512 | 2,048 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for v in items:
            for t in [1] if key == "live_bytes" else [1, 2]:
                vals = [p["primary"][key] for p in v["fixed"] if p["threads"] == t]
                display = [
                    f"{x / 2**20:.3f}" if key == "live_bytes" else f"{x:.2f}"
                    for x in vals
                ]
                md.append(
                    f"| {v['row']['model']} | {'Both' if key == 'live_bytes' else t} | "
                    + " | ".join(display)
                    + " |"
                )
    changes = [
        100 * (f["repeat"]["tokens_s"] / f["primary"]["tokens_s"] - 1)
        for v in items
        for f in v["fixed"]
    ]
    md += [
        "",
        "State totals were measured from allocated tensors and checked against the independent analytical budget. Reserved sizes include another 32 positions for attention. "
        f"At 2,048 tokens MQA used 12 MiB for KV versus 48 for dense. The one-thread process peaks were {items[1]['fixed'][3]['primary']['peak_mib']:.2f} and {items[0]['fixed'][3]['primary']['peak_mib']:.2f} MiB respectively. "
        "The same large difference did not appear on short commands.",
        "",
        f"A second [rotating-order pass](repeat-{device}.json) remeasured all 40 settings. Median decode speed changed by {median(changes):+.1f}% across settings (range {min(changes):+.1f}% to {max(changes):+.1f}%). "
        "The tables retain the original pass. Timing variation can change close rankings. Temperature was not measured, so its contribution is unknown.",
        "",
        "## Confirmation estimate",
        "",
        f"Allow **about {forecast['total_s'] / 60:.0f} minutes** for 15 fresh runs at these speeds, including {forecast['training_s'] / 60:.1f} minutes for training and {forecast['evaluation_s'] / 60:.1f} for validation and one CPU sweep per run. "
        f"Retaining latest and final checkpoints plus the model files scales to {forecast['retained_gib']:.2f} GiB. Allow at least 5 GiB of free space for logs and temporary saves.",
        "",
        "This estimate triples each measured training duration for three epochs, then multiplies by three seeds. Evaluation keeps measured process overhead and loss work, scales request work from 200 to 1,000 and fixed trials from 10 to 30. "
        "It excludes a second timing pass, final test scoring and interruptions. A single seed and synthetic wording cannot establish deployment reliability. Confirmation has not been launched.",
        "",
        "## Reproduction",
        "",
        "Run `python -m pBrain compare --profile screen` inside the environment. The [comparison JSON](screen.json) records source and checkpoint hashes, paired IDs, the common schedule digest and both timing passes. "
        "Each receipt hashes the stage receipts and their raw outputs. The original control was reused after regression checks. The other four models used the same update, scoring and timing code with model-specific construction and state accounting.",
        "",
    ]
    for r in rows:
        base = "../runs/" + r["run"]
        md.append(
            f"- **{r['model']}** · [receipt]({base}/status.json) · [updates]({base}/history.jsonl) · [requests]({base}/requests-1-0.json) · [predictions]({base}/predictions.jsonl) · [fixed work]({base}/fixed-1-128.json) · [repeat](../runs/repeat-{r['run']}/fixed-1-128.json)"
        )
    return "\n".join(md) + "\n"


def compare(device):
    try:
        items = collect(device)
    except (ValueError, KeyError, OSError, AssertionError) as exc:
        atomic(
            REPORT / "screen-incomplete.json",
            dict(status="incomplete", reason=str(exc)),
        )
        raise
    rows = [v["row"] for v in items]
    decision = select(rows)
    pairs = paired(items)
    estimate = forecast(items)
    raw = dict(
        status="verified",
        profile="screen",
        config=sha(CONFIG),
        runs=items,
        selection=decision,
        paired=pairs,
        forecast=estimate,
    )
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    suffix = ""
    if (REPORT / "screen.json").exists() and read(REPORT / "screen.json") != raw:
        suffix = "-" + digest(encode(raw))[:12] + "-" + device
    stem = "screen" + suffix
    text = document(items, decision, pairs, estimate, device)
    for ext in (".json", ".csv", "-quality.svg", "-cache.svg"):
        text = text.replace("(screen" + ext + ")", "(" + stem + ext + ")")
    files = {
        ".json": encode(raw),
        ".csv": out.getvalue().encode(),
        ".md": text.encode(),
        "-quality.svg": plot(items),
        "-cache.svg": plot(items, True),
    }
    for ext, data in files.items():
        p = REPORT / (stem + ext)
        if not p.exists() or p.read_bytes() != data:
            atomic(p, data)
    print(decision, estimate)
