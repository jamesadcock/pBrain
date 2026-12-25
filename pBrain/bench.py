"""Fresh-process CPU measurements. Only the worker imports torch."""

import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from time import perf_counter_ns as now

import score

from .common import DATA, RUNS, atomic, config, encode, read, rss, sha, source
from .data import batch, freeze, loss, record, rows, tokenizer, verify

FIXED = DATA / "fixed.json"


def fixed_inputs():
    tok = tokenizer()
    stream = [k for r in rows("train")[:128] for k in record(tok, r)[0]]
    assert len(stream) >= 2080
    freeze(FIXED, encode({"prompt": stream[:2048], "forced": stream[2048:2080]}))


def stats(values):
    return {
        "n": len(values),
        "median": statistics.median(values),
        "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
        "mean": statistics.mean(values),
    }


def times(stamps):
    start, prefill, first, end = stamps
    return {
        "prefill_ns": prefill - start,
        "select_ns": first - prefill,
        "ttft_ns": first - start,
        "decode_ns": end - first,
        "tokens_s": 32e9 / (end - first),
    }


def fixed(model, length, trials):
    import torch

    data = read(FIXED)
    prompt = torch.tensor([data["prompt"][:length]])
    forced = torch.tensor([data["forced"]]).split(1, dim=1)
    start = now()
    cache = model.cache(1, length + 32)
    alloc = now() - start

    def trial():
        cache.reset()
        assert cache.pos == 0
        t0 = now()
        logits, _ = model.prefill(prompt, cache)
        t1 = now()
        first = logits.argmax(-1)
        t2 = now()
        assert cache.pos == length
        for token in forced:
            logits, _ = model.decode(token, cache)
        t3 = now()
        assert cache.pos == length + 32
        stamps = [t0, t1, t2, t3]
        return dict(
            stamps_ns=stamps,
            first=first.item(),
            checksum=logits.double().sum().item(),
            **times(stamps),
        )

    warm = [trial() for _ in range(3)]
    measured = [trial() for _ in range(trials)]
    assert all(
        math.isfinite(r["checksum"]) and abs(r["checksum"] - warm[0]["checksum"]) < 1e-4
        for r in warm + measured
    )
    return {
        "length": length,
        "allocation_ns": alloc,
        "warmups": warm,
        "raw": measured,
        "prompt_live": sum(cache.contributions(length).values())
        if hasattr(cache, "contributions")
        else cache.kv.nbytes * length // cache.capacity,
        "end_cache": cache.sizes(),
        "summary": {
            k: stats([r[k] for r in measured]) for k in times(measured[0]["stamps_ns"])
        },
    }


def diagnostics(golds, preds):
    metrics = score.summarise(golds, preds)
    counts = Counter()
    fields = Counter()
    cases = {}
    for r, p in zip(golds, preds, strict=True):
        assert r["id"] == p["id"]
        a = score.assess(r, p)
        target = r["target"]
        actual = bool(target["args"])
        counts["calls"] += actual
        counts["correct_calls"] += actual and a["exact"]
        obj = score.parse(p["text"]) if a["json_valid"] else None
        args = obj.get("args") if a["tool_correct"] else None
        counts["tool_right_wrong_args"] += (
            a["tool_correct"] and a["schema_valid"] and obj != target
        )
        numeric_error = False
        for key, value in target["args"].items():
            if type(value) is int or key == "time":
                fields[key] += 1
                ok = (
                    isinstance(args, dict)
                    and type(args.get(key)) is type(value)
                    and args[key] == value
                )
                fields[key + "_correct"] += ok
                numeric_error |= not ok and a["tool_correct"]
        tag = (
            "success"
            if a["exact"] and actual
            else "negative"
            if not actual and not a["exact"]
            else "invalid"
            if not a["schema_valid"]
            else "number"
            if numeric_error
            else "failure"
            if not a["exact"]
            else "correct_negative"
        )
        cases.setdefault(tag, {"prompt": r["prompt"], "gold": target, "prediction": p})
    return dict(**metrics, counts=dict(counts), fields=dict(fields), examples=cases)


def requests(model, path, debug):
    from .train import generate

    tok = tokenizer()
    cache = model.cache()
    golds = rows("screen")[: 4 if debug else None]
    warm = []
    preds, raw = [], []

    def request(prompt):
        start = now()
        pred, n, controls = generate(model, tok, prompt, cache)
        try:
            score.valid(score.parse(pred["text"]))
        except (ValueError, RecursionError):
            pass
        end = now()
        return pred, {
            "start_ns": start,
            "end_ns": end,
            "ns": end - start,
            "emitted": n,
            "controls": controls,
            "live": cache.sizes()["live"],
        }

    for r in rows("train")[:3]:
        warm.append(request(r["prompt"])[1])
    for r in golds:
        pred, timing = request(r["prompt"])
        preds.append(dict(id=r["id"], **pred))
        raw.append(dict(id=r["id"], **timing))
    metrics = diagnostics(golds, preds)
    atomic(path / "predictions.jsonl", b"".join(map(encode, preds)))
    elapsed = [r["ns"] for r in raw]
    return {
        "raw": raw,
        "warmups": warm,
        "summary": stats(elapsed),
        "metrics": metrics,
        "emitted": sum(r["emitted"] for r in raw),
        "reserved": cache.sizes()["reserved"],
        "successes_s": metrics["rates"]["exact"] * len(raw) * 1e9 / sum(elapsed),
    }


def validation(model, debug=False):
    tok = tokenizer()
    golds = rows("val")[: 8 if debug else None]
    total, count = 0.0, 0
    usable = tok.get_vocab_size()
    start = now()
    for i in range(0, len(golds), 16):
        records = [record(tok, r) for r in golds[i : i + 16]]
        x, y = batch(records, "cpu")
        total += loss(model(x, usable=usable), y, usable).item()
        count += int((y != -100).sum())
    return {
        "n": len(golds),
        "labels": count,
        "nats": total / count,
        "ppl": math.exp(total / count),
        "ns": now() - start,
    }


def launch(path, kind, threads=1, length=0):
    env = dict(os.environ)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[key] = str(threads)
    env["PBRAIN_START"] = str(now())
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pBrain.bench",
            path.name,
            kind,
            str(threads),
            str(length),
        ],
        env=env,
        check=True,
    )


def worker(path, kind, threads, length):
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    from .model import DEBUG, Dense
    from .stack import build
    from .train import load

    debug = path.name == "bench-smoke"
    file = path / "model.pt"
    tick = now()
    info = read(path / "identity.json")
    model = (Dense(DEBUG) if debug else build(info["model"])).eval()
    model.load_state_dict(load(file))
    loaded = now()
    info = read(path / "identity.json")
    assert (
        info.get("runtime_source", info["source"]) == source(info["model"])
        and info["inputs"] == verify()
    )
    assert torch.get_num_threads() == threads and torch.get_num_interop_threads() == 1
    meta = {
        "model": info["model"],
        "profile": info["profile"],
        "seed": info["seed"],
        "device": "cpu",
        "trained_on": info["device"],
        "implementation": info["implementation"],
        "precision": "float32",
        "torch": str(torch.__version__),
        "source": source(info["model"]),
        "checkpoint": sha(file),
        "data": info["inputs"],
        "fixed": sha(FIXED),
        "threads": threads,
        "interop": 1,
        "kind": kind,
        "units": "ns, bytes, tokens/s, nats",
        "parameters": sum(p.numel() for p in model.parameters()),
        "weight_bytes": sum(p.nbytes for p in model.parameters()),
        "file_bytes": file.stat().st_size,
        "load_ns": loaded - tick,
        "startup_ns": loaded - int(os.environ["PBRAIN_START"]),
    }
    start, cpu = now(), time.process_time_ns()
    with torch.inference_mode():
        if kind == "fixed":
            result = fixed(
                model, length, 2 if debug else config().benchmark["screen_trials"]
            )
        elif kind == "requests":
            result = requests(model, path, debug)
        elif kind == "loss":
            result = validation(model, debug)
        else:
            raise ValueError(kind)
    wall = now() - start
    meta.update(
        peak_rss=rss(),
        cpu_ratio=(time.process_time_ns() - cpu) / wall,
        wall_ns=wall,
        samples=len(result["raw"]) if "raw" in result else result["n"],
    )
    atomic(path / f"{kind}-{threads}-{length}.json", dict(meta=meta, **result))


if __name__ == "__main__":
    worker(RUNS / sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
