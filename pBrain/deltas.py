from collections import Counter
import score
from .common import read, REPORT
from .data import rows
from .evidence import location


def outcomes(path):
    gold = rows("screen")
    preds = score.load(path / "predictions.jsonl")
    assert [r["id"] for r in gold] == [p["id"] for p in preds]
    exact = set()
    fields = Counter()
    correct = wrong = 0
    for r, p in zip(gold, preds, strict=True):
        a = score.assess(r, p)
        if a["exact"]:
            exact.add(r["id"])
        if a["tool_correct"] and r["target"]["args"]:
            correct += 1
            obj = score.parse(p["text"])
            args = obj.get("args")
            if not a["schema_valid"] or args != r["target"]["args"]:
                wrong += 1
                for k, v in r["target"]["args"].items():
                    if (
                        not isinstance(args, dict)
                        or type(args.get(k)) != type(v)
                        or args[k] != v
                    ):
                        fields[k] += 1
    return exact, wrong, correct, dict(fields)


def values(path):
    r = read(path / "requests-1-0.json")
    q = r["metrics"]
    return [
        q["rates"]["exact"] * 100,
        q["false_call_rate"] * 100,
        r["meta"]["peak_rss"] / 2**20,
        r["summary"]["median"] / 1e6,
    ]


def supplement(path, info):
    name = info["model"]
    lines = ["", "## Paired validation and CPU comparison", ""]
    check = read(REPORT / f"check-{name}.json")
    lines.append(
        f"Pattern `{check['pattern']}`. Maximum cached/full logit error {check['cpu']['max_error']:.3g} CPU and {check[info['device']]['max_error']:.3g} training device. [State checks](check-{name}.json)."
    )
    if "Q" in check["pattern"]:
        lines += [
            "",
            "Q uses one stored KV head and four queries. The expanded views have zero head stride and share storage. Backend workspace may include temporary copies. Q also widens the FFN from 960 to 1,152. The unchanged-width ablation is deferred.",
        ]
    if "S" in check["pattern"]:
        lines += [
            "",
            "S uses FP32 PyTorch chunks of 32 and direct single-step recurrence. Each S mixer uses an FFN of 672, so changes relative to C (960) also include the narrower FFN. Fixed recurrent state excludes activations and runtime allocations.",
        ]
    if "S" in check["pattern"] or "C" in check["pattern"]:
        lines += [
            "",
            "Depthwise filters use a uniform distribution on [−0.5, 0.5], the inverse square root of fan-in four. Live bytes by mixer at 128 and 2,048 tokens are "
            + str(check["cpu"]["bytes"]["128"])
            + " and "
            + str(check["cpu"]["bytes"]["2048"])
            + ".",
        ]
    if name == "mamba2":
        rss = [
            read(path / f"fixed-1-{n}.json")["meta"]["peak_rss"] / 2**20
            for n in (32, 2048)
        ]
        lines += [
            "",
            f"Despite 0.829 MiB of live recurrent state throughout, the one-thread process peaked at {rss[0]:.1f} MiB for 32 tokens and {rss[1]:.1f} MiB for 2,048. Peak RSS includes weights, PyTorch and temporary computation.",
            "",
            "The sequential oracle is used only for correctness. [CPU numerical errors](oracle-cpu.json) and [MPS numerical errors](oracle-mps.json) cover outputs, carry, input and parameter gradients.",
        ]
    ids, wrong, n, fields = outcomes(path)
    lines += [
        "",
        f"Wrong or invalid arguments among correctly routed actionable requests occurred on {wrong}/{n}. Mismatched fields by name were {fields}.",
    ]
    for ref in {
        "mqa": ["dense"],
        "mamba2": ["dense", "mqa"],
        "conv_mqa": ["mqa"],
        "hybrid": ["conv_mqa"],
    }[name]:
        other = location(ref, info["device"])
        base, bad, count, _ = outcomes(other)
        if name == "hybrid":
            lines += [
                "",
                "### Changed outcomes by request",
                "",
                "Only layers 2, 6 and 10 changed from C to S. Their FFN widths also changed. [Mixed-state parity](hybrid-parity.json).",
                "",
                "| Change | Expected tool | Request |",
                "|---|---|---|",
            ]
            for r in rows("screen"):
                uid = r["id"]
                if uid in ids ^ base:
                    lines.append(
                        f"| {'Gained' if uid in ids else 'Lost'} | {r['target']['tool']} | {r['prompt']} |"
                    )
        lines += [
            "",
            f"### Against {ref}",
            "",
            f"On the same IDs, gained {len(ids - base)} exact and lost {len(base - ids)}. The reference had {bad}/{count} argument errors conditional on a correct actionable tool.",
            "",
            "| Metric | Reference | Candidate | Difference | Relative |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, a, b in zip(
            [
                "Exact (%)",
                "False calls (%)",
                "Peak request RSS (MiB)",
                "Request median (ms)",
            ],
            values(other),
            values(path),
        ):
            lines.append(
                f"| {k} | {a:.3f} | {b:.3f} | {b - a:+.3f} | {(b - a) / a:+.2%} |"
            )
        lines += [
            "",
            "Rate differences are percentage points. One-thread timing pairs below show reference → candidate. Decode is mean ms per step within the median 32-step interval.",
            "",
            "| Prefix | Prefill ms | First token ms | Step ms | Live bytes | Peak RSS MiB |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for length in (32, 128, 512, 2048):
            vals = []
            for p in (other, path):
                a = read(p / f"fixed-1-{length}.json")
                s = a["summary"]
                vals.append(
                    [
                        s["prefill_ns"]["median"] / 1e6,
                        s["ttft_ns"]["median"] / 1e6,
                        s["decode_ns"]["median"] / 32e6,
                        a["prompt_live"],
                        a["meta"]["peak_rss"] / 2**20,
                    ]
                )
            lines.append(
                f"| {length} | "
                + " | ".join(f"{a:.3f} → {b:.3f}" for a, b in zip(*vals))
                + " |"
            )
        slots = [
            read(p / "requests-1-0.json")["metrics"]["fields"] for p in (other, path)
        ]
        lines += [
            "",
            "| Field | Reference correct | Candidate correct |",
            "|---|---:|---:|",
        ]
        for key in sorted(k for k in slots[0] if not k.endswith("_correct")):
            lines.append(
                f"| {key} | "
                + " | ".join(f"{s[key + '_correct']}/{s[key]}" for s in slots)
                + " |"
            )
        lines += [
            "",
            f"Exact gains by ID — {', '.join(sorted(ids - base)) or 'none'}",
            "",
            f"Exact losses by ID — {', '.join(sorted(base - ids)) or 'none'}",
        ]
    return "\n".join(lines) + "\n"
