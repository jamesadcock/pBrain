import json

from .common import REPORT, read

MIB = 2**20


def render(path, status, debug):
    req = read(path / "requests-1-0.json")
    loss = read(path / "loss-1-0.json")
    meta = req["meta"]
    q = req["metrics"]
    n = q["count"]
    r = req["summary"]
    h = meta["data"]["hashes"]
    lines = [
        "# pBrain • "
        + ("Debug benchmark only" if debug else "Dense Transformer control"),
        "",
        f"Run `{path.name}` • seed 17 • {meta['trained_on'].upper()} training • CPU FP32 evaluation",
        "",
        (
            f"Measured stages took {status['elapsed_s']:.2f} s in total, including worker startup. "
            f"PyTorch {meta['torch']}, {meta['parameters']:,} unique parameters. "
            f"Weights occupy {meta['weight_bytes']:,} bytes ({meta['weight_bytes'] / MIB:.3f} MiB). "
            f"The model-only file is {meta['file_bytes']:,} bytes."
        ),
    ]
    if not debug:
        tr = read(path / "training.json")
        rows = [
            json.loads(s) for s in (path / "history.jsonl").read_text().splitlines()
        ]
        steady = sum(a["seconds"] for a in rows[5:])
        d = read(REPORT / "doctor.json")
        lines += [
            "",
            (
                f"{d['cpu']}, {int(d['ram']) / 2**30:.0f} GiB, {d['arch']}, macOS {d['os']} "
                f"({d['build']}), Python {d['python']}. {d['power']}. Energy unavailable."
            ),
            "",
            "## Training",
            "",
            (
                f"One epoch over {tr['examples']:,} unique rows, {tr['inputs']:,} non-pad inputs, "
                f"{tr['labels']:,} response labels including EOS. {tr['steps']} AdamW updates, "
                f"batch 64, microbatch {sorted({a['micro'] for a in rows})}. "
                f"Training including setup and saves took {tr['train_s']:.2f} s. "
                f"Data loading, training and export together took {tr['stage_s']:.2f} s. "
                f"After five warmups, update time averaged {steady / 370:.4f} s "
                f"({370 * 64 / steady:.1f} examples/s, {sum(a['inputs'] for a in rows[5:]) / steady:.0f} input "
                f"and {sum(a['labels'] for a in rows[5:]) / steady:.0f} supervised tokens/s)."
            ),
            "",
            (
                f"Final optimiser checkpoint {(path / 'final.pt').stat().st_size:,} bytes. "
                f"Maximum absolute logit error after CPU export {tr['export_error']:.3g}, "
                f"cached CPU versus full {tr['cache_error']:.3g}."
            ),
            "",
            (
                f"Training process peak RSS {tr['rss']['peak_rss'] / MIB:.1f} MiB. "
                f"Pressure readings {sorted({a['pressure'] for a in rows if 'pressure' in a})} "
                "at step 1, every 10 updates and at completion."
            ),
        ]
        if "live" in rows[0]:
            lines += [
                (
                    f"Post-update MPS samples peaked at {max(a['live'] for a in rows) / MIB:.1f} MiB "
                    f"live tensors and {max(a['driver'] for a in rows) / MIB:.1f} MiB driver allocations. "
                    "These overlap and can miss within-step peaks."
                )
            ]
        lines += [
            "",
            "| Update | LR | Response loss | Gradient norm before clip |",
            "|---:|---:|---:|---:|",
        ]
        for a in rows:
            if a["step"] in (1, 19, 375) or a["step"] % 50 == 0:
                lines.append(
                    f"| {a['step']} | {a['lr']:.7f} | {a['loss']:.5f} | {a['norm']:.4f} |"
                )
        lines += [
            "",
            f"[All updates](../runs/{path.name}/history.jsonl) • [Training receipt](../runs/{path.name}/train.receipt.json)",
        ]
    lines += [
        "",
        "## Validation",
        "",
        (
            f"Teacher-forced loss on {loss['n']:,} rows and {loss['labels']:,} labels was "
            f"{loss['nats']:.5f} nats (perplexity {loss['ppl']:.3f}) in {loss['ns'] / 1e9:.2f} s."
        ),
        "",
        "Greedy generation stops at EOS or 64 tokens. Exact success requires EOS and strict parsed equality.",
        "",
        "| Metric | Count | Rate |",
        "|---|---:|---:|",
    ]

    def rate(key, a, b):
        lines.append(f"| {key} | {a}/{b} | {a / b:.1%} |")

    for k, v in q["rates"].items():
        rate(k.replace("_", " "), round(v * n), n)
    c = q["counts"]
    if c["calls"]:
        rate("Six actionable tools", c["correct_calls"], c["calls"])
    if q["no_call_count"]:
        rate("False calls on negatives", q["false_call_count"], q["no_call_count"])
    for k, v in q["per_tool"].items():
        rate(k, round(v["n"] * v["exact"]), v["n"])
    lines += [
        "",
        (
            f"{c['tool_right_wrong_args']} schema-valid predictions chose the right tool with wrong arguments. "
            f"{sum(bool(a['controls']) for a in req['raw'])} continuations contained unexpected control tokens."
        ),
        "",
        "Number and time copying counts a field as correct only with the expected tool, type and value.",
        "",
    ]
    for k, v in q["fields"].items():
        if not k.endswith("_correct"):
            lines.append(
                f"- {k} matched on {q['fields'][k + '_correct']}/{v} requests."
            )
    if not debug:
        wrong = n - round(q["rates"]["exact"] * n)
        badtool = n - round(q["rates"]["tool_correct"] * n)
        lines += [
            "",
            "### Error breakdown",
            "",
            (
                f"Of {wrong} unsuccessful requests, {badtool} lacked the correct tool name "
                f"and {wrong - badtool} named it but failed the complete answer check. "
                f"{q['false_call_count']} of the failures were actionable false calls. "
                "The tool and field breakdowns separate routing errors from copying errors. "
                "A single synthetic validation split cannot establish reliability on independently written requests."
            ),
        ]
    lines += [
        "",
        "## One-thread requests",
        "",
        (
            f"End-to-end median {r['median'] / 1e6:.2f} ms, p95 {r['p95'] / 1e6:.2f} ms, "
            f"mean {r['mean'] / 1e6:.2f} ms. {req['emitted']:,} tokens emitted over {n} requests, "
            f"{req['successes_s']:.2f} exact successes/s. Peak process RSS {meta['peak_rss'] / MIB:.1f} MiB. "
            f"Maximum live KV {max(a['live'] for a in req['raw']) / MIB:.3f} MiB, reserved {req['reserved'] / MIB:.3f} MiB."
        ),
        "",
        (
            f"Cold startup {meta['startup_ns'] / 1e6:.1f} ms including model load {meta['load_ns'] / 1e6:.1f} ms. "
            f"First call {req['warmups'][0]['ns'] / 1e6:.2f} ms. Three training warmups excluded. "
            "Each measured request includes tokenisation through parsing. Gold scoring and file I/O are excluded."
        ),
        "",
        f"[Raw predictions](../runs/{path.name}/predictions.jsonl) • [Request timings](../runs/{path.name}/requests-1-0.json)",
        "",
        "## Fixed work",
        "",
        (
            "Batch one. Three warmups per fresh CPU process. Each row uses the final prompt logits, first selection "
            "and 32 forced single-token steps. TTFT includes selection. Times are in ms and memory in MiB."
        ),
        "",
        "| Threads | Prefix | n | Load | Prefill p50/p95 | TTFT p50/p95 | Decode p50/p95 | Median tok/s | KV prompt / reserved | Peak RSS |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in status["stages"]:
        if not key.startswith("fixed-"):
            continue
        a = read(path / (key + ".json"))
        s, m = a["summary"], a["meta"]

        def pair(k, s=s):
            return f"{s[k]['median'] / 1e6:.2f}/{s[k]['p95'] / 1e6:.2f}"

        lines.append(
            f"| {m['threads']} | [{a['length']}](../runs/{path.name}/{key}.json) | {m['samples']} | "
            f"{m['load_ns'] / 1e6:.1f} | {pair('prefill_ns')} | {pair('ttft_ns')} | {pair('decode_ns')} | "
            f"{s['tokens_s']['median']:.1f} | {a['prompt_live'] / MIB:.3f} / {a['end_cache']['reserved'] / MIB:.3f} | {m['peak_rss'] / MIB:.1f} |"
        )
    lines += [
        "",
        (
            "The final cache fills the reservation. Nearest-rank p95 is approximate at small sample sizes. "
            "Thread settings do not establish affinity. Lengths over 128 measure speed only. Python RSS includes "
            "framework and temporary storage. These synthetic requests cannot establish general or edge-device performance."
        ),
        "",
        "## Examples",
        "",
    ]
    for k, v in q["examples"].items():
        lines += [
            f"- {k.replace('_', ' ')} • {v['prompt']}  ",
            f"  Expected `{json.dumps(v['gold'], separators=(',', ':'))}`  ",
            f"  Generated `{v['prediction']['text']}` (EOS {v['prediction']['ended']})",
        ]
    lines += ["", "## SHA-256 evidence", ""]
    for k, v in [
        ("Source", meta["source"]),
        ("Configuration", meta["data"]["config"]),
        ("Model", meta["checkpoint"]),
        ("Fixed work", meta["fixed"]),
    ] + [
        (k, h[k])
        for k in (
            "train.jsonl",
            "val.jsonl",
            "screen.jsonl",
            "tokenizer.json",
            "17-0-order.json",
            "17-0-batches.json",
            "17-0-labels.json",
        )
    ]:
        lines.append(f"- {k} `{v}`")
    if not debug:
        lines.append(f"- Final checkpoint `{tr['checkpoint']}`")
    return "\n".join(lines) + "\n"
