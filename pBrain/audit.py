"""Reconstruct each screen row from the original receipts and raw samples."""

import json
import math
from functools import lru_cache
from importlib.metadata import version

import score
from budget import estimate
from .common import CONFIG, DATA, REPORT, REGISTRY, digest, encode, read, sha, source
from .data import rows, record, tokenizer, order
from .bench import stats, times, diagnostics
from .evidence import verified, location
from .pipeline import jobs
from .suite import repeat_path, pass_order
from .deltas import outcomes

MIB = 2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=1)
def expected():
    tok = tokenizer()
    records = {r["id"]: record(tok, r) for r in rows("train")}
    seq = order(records.keys(), 17, 0)
    batches = read(DATA / "17-0-batches.json")
    require(
        len(batches) == 375
        and len(set(seq)) == 24000
        and seq == [k for b in batches for k in b] == read(DATA / "17-0-order.json"),
        "bad shuffle",
    )
    labels = read(DATA / "17-0-labels.json")
    plan = []
    for step, (b, n) in enumerate(zip(batches, labels, strict=True), 1):
        count = sum(len(records[k][1]) - records[k][1].count(-100) for k in b)
        require(len(b) == 64 and n == count, "missing labels")
        rate = (
            0.0006 * step / 19
            if step <= 19
            else 0.00006 + 0.00054 * (1 + math.cos(math.pi * (step - 19) / 356)) / 2
        )
        plan.append(
            (step, digest(encode(b)), n, sum(len(records[k][0]) for k in b), rate)
        )
    gold = rows("screen")
    val = rows("val")
    ids = sorted(
        k
        for tool in score.FIELDS
        for k in sorted(r["id"] for r in val if r["target"]["tool"] == tool)[:25]
    )
    require(ids == [r["id"] for r in gold] and len(ids) == 200, "cohort changed")
    return plan, gold, ids


def history(path):
    log = [
        json.loads(line) for line in (path / "history.jsonl").read_bytes().splitlines()
    ]
    for row, (step, h, n, x, rate) in zip(log, expected()[0], strict=True):
        require(
            (row["step"], row["order"], row["labels"], row["inputs"])
            == (step, h, n, x),
            "order/count mismatch",
        )
        require(
            math.isclose(rate, row["lr"], abs_tol=1e-14) and row["micro"] == 8,
            "schedule mismatch",
        )
        require(
            all(
                math.isfinite(row[k]) and row[k] > 0
                for k in ("loss", "seconds", "norm")
            ),
            "invalid update",
        )
    return digest(
        encode(
            [
                [r[k] for k in ("step", "order", "inputs", "labels", "lr", "micro")]
                for r in log
            ]
        )
    )


def metadata(meta, info, kind, t, n, weights, size, params, src):
    wanted = dict(
        model=info["model"],
        profile="screen",
        seed=17,
        device="cpu",
        trained_on=info["device"],
        implementation=info["implementation"],
        precision="float32",
        torch=info["torch"],
        source=src,
        checkpoint=weights,
        data=info["inputs"],
        fixed=info["fixed"],
        threads=t,
        interop=1,
        kind=kind,
        parameters=params,
        weight_bytes=4 * params,
        file_bytes=size,
        samples=n,
        units="ns, bytes, tokens/s, nats",
    )
    for k, v in wanted.items():
        require(meta[k] == v, f"metadata mismatch {k}")
    require(
        all(
            math.isfinite(meta[k]) and meta[k] > 0
            for k in ("wall_ns", "peak_rss", "load_ns", "startup_ns")
        ),
        "empty process measurement",
    )


def fixed_row(a, n, pattern):
    cfg = read(CONFIG)
    require(
        a["length"] == n and len(a["raw"]) == 10 and len(a["warmups"]) == 3,
        "trial count",
    )
    for r in a["warmups"] + a["raw"]:
        stamps = r["stamps_ns"]
        require(
            all(y > x for x, y in zip(stamps, stamps[1:])) and len(stamps) == 4,
            "timestamps",
        )
        require(
            all(r[k] == v for k, v in times(stamps).items())
            and math.isfinite(r["checksum"]),
            "fixed work",
        )
    s = {k: stats([r[k] for r in a["raw"]]) for k in times(a["raw"][0]["stamps_ns"])}
    require(s == a["summary"], "timing summary")
    require(
        a["prompt_live"] == estimate(cfg, pattern, n)[1]
        and a["end_cache"]["reserved"]
        == a["end_cache"]["live"]
        == estimate(cfg, pattern, n + 32)[1],
        "state bytes",
    )
    return dict(
        prefill_ms=s["prefill_ns"]["median"] / 1e6,
        ttft_ms=s["ttft_ns"]["median"] / 1e6,
        tokens_s=s["tokens_s"]["median"],
        live_bytes=a["prompt_live"],
        reserved_bytes=a["end_cache"]["reserved"],
        peak_mib=a["meta"]["peak_rss"] / MIB,
    )


def audit(name, device, manifest):
    info = verified(name, device)
    cfg = read(CONFIG)
    pattern = next(r["pattern"] for r in cfg["models"] if r["id"] == name)
    params = estimate(cfg, pattern, 128)[0]
    path = location(name, device)
    ident = dict(
        config=cfg,
        profile="screen",
        seed=17,
        steps=375,
        batch=64,
        debug=False,
        peak=0.0006,
        floor=0.00006,
        precision="float32",
        torch=version("torch"),
        usable=815,
    )
    for k, v in ident.items():
        require(info[k] == v, f"{name} incompatible {k}")
    tr = read(path / "training.json")
    size = (path / "model.pt").stat().st_size
    weights = sha(path / "model.pt")
    require(
        tr["weights"] == weights
        and tr["checkpoint"] == sha(path / "final.pt") == sha(path / "latest.pt"),
        "checkpoint identity",
    )
    require(
        (tr["steps"], tr["examples"], tr["labels"], tr["inputs"])
        == (375, 24000, 411343, 718352)
        and tr["train_s"] > 0,
        "training totals",
    )
    schedule = history(path)
    gold, ids = expected()[1:]
    fixed = []
    eval_seconds = 0
    for kind, t, n in jobs(False):
        key = f"{kind}-{t}-{n}"
        a = read(path / f"{key}.json")
        samples = {"fixed": 10, "requests": 200, "loss": 1000}[kind]
        metadata(
            a["meta"], info, kind, t, samples, weights, size, params, info["source"]
        )
        elapsed = read(path / f"{key}.receipt.json")["elapsed_s"]
        eval_seconds += elapsed
        if kind == "loss":
            require(
                a["labels"] == 17121
                and a["n"] == 1000
                and a["nats"] > 0
                and math.isclose(math.exp(a["nats"]), a["ppl"]),
                "loss mismatch",
            )
            loss = a["nats"]
        elif kind == "requests":
            preds = score.load(path / "predictions.jsonl")
            require(
                ids == [p["id"] for p in preds] == [r["id"] for r in a["raw"]],
                "validation IDs",
            )
            require(
                len(a["warmups"]) == 3
                and all(
                    r["end_ns"] - r["start_ns"] == r["ns"] > 0
                    and 1 <= r["emitted"] <= 64
                    for r in a["raw"]
                ),
                "request samples",
            )
            q = diagnostics(gold, preds)
            duration = [r["ns"] for r in a["raw"]]
            require(
                q == a["metrics"] and stats(duration) == a["summary"],
                "score or latency mismatch",
            )
            exact, wrong, routed, fields = outcomes(path)
            require(
                math.isclose(a["successes_s"], len(exact) * 1e9 / sum(duration)),
                "success rate",
            )
            req = a
            eval_seconds += 4 * sum(duration) / 1e9
        else:
            v = fixed_row(a, n, pattern)
            rep = repeat_path(name, device)
            receipt = rep / f"{key}.receipt.json"
            rr = read(receipt)
            require(
                sha(receipt) == manifest[name, t, n]
                and rr["status"] == "passed"
                and rr["files"] == {key + ".json": sha(rep / f"{key}.json")},
                "repeat mismatch",
            )
            b = read(rep / f"{key}.json")
            metadata(
                b["meta"], info, kind, t, samples, weights, size, params, source(name)
            )
            w = fixed_row(b, n, pattern)
            require(
                a["raw"][0]["first"] == b["raw"][0]["first"]
                and math.isclose(
                    a["raw"][0]["checksum"], b["raw"][0]["checksum"], abs_tol=1e-4
                ),
                "repeat logits",
            )
            fixed.append(dict(threads=t, length=n, primary=v, repeat=w))
            # Thirty measured and three warmups instead of ten and three.
            eval_seconds += (
                sum(r["stamps_ns"][-1] - r["stamps_ns"][0] for r in a["raw"]) * 2e-9
            )
    storage = sum(
        (path / f).stat().st_size for f in ("model.pt", "latest.pt", "final.pt")
    )
    row = dict(
        model=name,
        seed=17,
        training_device=device,
        parameters=params,
        model_mib=size / MIB,
        peak_mib=req["meta"]["peak_rss"] / MIB,
        exact=len(exact),
        total=200,
        false_calls=q["false_call_count"],
        negatives=50,
        json_valid=round(200 * q["rates"]["json_valid"]),
        successes_s=req["successes_s"],
        p50_ms=req["summary"]["median"] / 1e6,
        p95_ms=req["summary"]["p95"] / 1e6,
        train_s=tr["train_s"],
        val_nats=loss,
        run=path.name,
    )
    return dict(
        row=row,
        quality=q,
        fixed=fixed,
        exact_ids=sorted(exact),
        wrong=wrong,
        routed=routed,
        fields=fields,
        source=info["source"],
        schedule=schedule,
        checkpoint=tr["checkpoint"],
        receipt=sha(path / "status.json"),
        storage_bytes=storage,
        confirm_eval_s=eval_seconds,
    )


def collect(device):
    manifest = read(REPORT / f"repeat-{device}.json")
    require(
        [tuple(r[:3]) for r in manifest] == list(pass_order()),
        "missing or duplicated repeat",
    )
    lookup = {(name, t, n): h for name, t, n, h in manifest}
    items = [audit(name, device, lookup) for name in REGISTRY]
    require(
        len(set(v["row"]["model"] for v in items)) == 5
        and len({v["schedule"] for v in items}) == 1,
        "duplicates or divergent schedules",
    )
    return items
