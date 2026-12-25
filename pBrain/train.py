"""One global update per group. Checkpoints refer to the next unconsumed group."""

import math
import random
import re
import signal
import time
from dataclasses import asdict

import numpy as np
import score
import torch

from .common import (
    CONFIG,
    DATA,
    REPORT,
    RUNS,
    atomic,
    config,
    digest,
    encode,
    pressure,
    read,
    sha,
    source,
)
from .data import EOS, batch, loss, prefix, record, rows, tokenizer, verify
from .model import DEBUG, Dense, dense_shape, groups


def lr(step, total, peak=0.0006, floor=0.00006, warmup=0.05):
    warm = math.ceil(total * warmup)
    if step <= warm:
        return peak * step / warm
    return (
        floor
        + (peak - floor) * (1 + math.cos(math.pi * (step - warm) / (total - warm))) / 2
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng(device):
    alg, keys, *rest = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (alg, keys.tolist(), *rest),
        "cpu": torch.get_rng_state(),
        "mps": torch.mps.get_rng_state() if device == "mps" else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["mps"] is not None:
        torch.mps.set_rng_state(state["mps"])


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def restore(path, identity, model, opt):
    ck = load(path)
    if ck["identity"] != identity or ck["next"] != ck["step"] * identity["batch"]:
        raise ValueError("incompatible run")
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    restore_rng(ck["rng"])
    return ck


def optimizer(model):
    t = config().train
    return torch.optim.AdamW(
        groups(model, t["weight_decay"]), betas=tuple(t["betas"]), eps=t["eps"]
    )


def gradients(model, records, device, usable, micro, labels):
    model.zero_grad(set_to_none=True)
    n = max(len(x) for x, y in records)
    total = 0
    for i in range(0, len(records), micro):
        x, y = batch(records[i : i + micro], device, n)
        part = loss(model(x, usable=usable), y, usable) / labels
        part.backward()
        total = total + part.detach()
    return total


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def run_steps(
    path, identity, records, batches, targets, micro, stop=None, resume=False
):
    device, total = identity["device"], identity["steps"]
    start = time.perf_counter()
    seed_all(identity["seed"])
    from .stack import build

    model = (Dense(DEBUG) if identity["debug"] else build(identity["model"])).to(device)
    opt = optimizer(model)
    logs, prior = [], 0.0
    latest = path / "latest.pt"
    if resume and latest.exists():
        ck = restore(latest, identity, model, opt)
        logs, prior = ck["logs"], ck["elapsed_s"]
        assert len(logs) == ck["step"]
        del ck
    elif latest.exists():
        raise FileExistsError(latest.name)
    path.mkdir(exist_ok=True, parents=True)
    interrupted = False

    def interrupt(*_):
        nonlocal interrupted
        interrupted = True

    handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    samples = []
    t = config().train
    try:
        for step in range(len(logs) + 1, total + 1):
            ids = batches[step - 1]
            group = [records[k] for k in ids]
            labels = sum(len(y) - y.count(-100) for x, y in group)
            assert labels == targets[step - 1] and len(group) == identity["batch"]
            rate = lr(
                step, total, identity["peak"], identity["floor"], t["warmup_fraction"]
            )
            for g in opt.param_groups:
                g["lr"] = rate
            sync(device)
            tick = time.perf_counter()
            value = gradients(model, group, device, identity["usable"], micro, labels)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), t["grad_clip"], error_if_nonfinite=True
            )
            opt.step()
            sync(device)
            seconds = time.perf_counter() - tick
            inputs = sum(len(x) for x, y in group)
            row = {
                "step": step,
                "lr": rate,
                "loss": value.item(),
                "norm": norm.item(),
                "inputs": inputs,
                "labels": labels,
                "seconds": seconds,
                "examples_s": len(group) / seconds,
                "input_s": inputs / seconds,
                "supervised_s": labels / seconds,
                "order": digest(encode(ids)),
                "micro": micro,
            }
            if device == "mps":
                row.update(
                    live=torch.mps.current_allocated_memory(),
                    driver=torch.mps.driver_allocated_memory(),
                )
            logs.append(row)
            if not identity["debug"] and (step == 1 or step % 10 == 0 or step == total):
                row.update(pressure())
                print(
                    step,
                    round(row["loss"], 4),
                    round(seconds, 3),
                    row["pressure"],
                    row["swap"],
                    flush=True,
                )
                match = re.search(r"used =\s*([\d.]+)M", row["swap"] or "")
                if match:
                    samples.append(float(match[1]))
                if row["pressure"] in ("2", "4") or (
                    len(samples) >= 3
                    and samples[-1] > samples[-2] > samples[-3]
                    and samples[-1] - samples[-3] > 128
                ):
                    interrupted = True
            if step % 50 == 0 or step == total or interrupted or step == stop:
                save(
                    latest,
                    {
                        "identity": identity,
                        "step": step,
                        "next": step * len(group),
                        "logs": logs,
                        "schedule": {"total": total, "lr": rate, "step": step},
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "rng": rng(device),
                        "elapsed_s": prior + time.perf_counter() - start,
                    },
                )
                if interrupted or step == stop:
                    break
            if step % 10 == 0 or step == total or interrupted:
                atomic(path / "progress.json", {"step": step, "logs": logs})
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)
    if interrupted:
        raise InterruptedError(
            f"saved update {len(logs)}, check pressure before resuming"
        )
    return model, logs, prior + time.perf_counter() - start


@torch.inference_mode()
def generate(model, tok, prompt, cache):
    cache.reset()
    device = model.cos.device
    ids = torch.tensor([prefix(tok, prompt)], device=device)
    logits, _ = model.prefill(ids, cache)
    out = []
    for _ in range(64):
        token = logits[:, : tok.get_vocab_size()].argmax(-1, keepdim=True)
        k = token.item()
        if k == EOS:
            break
        out.append(k)
        if len(out) < 64:
            logits, _ = model.decode(token, cache)
    pred = {"text": tok.decode(out, skip_special_tokens=False), "ended": k == EOS}
    return pred, len(out) + int(k == EOS), [i for i in out if i < 4]


def identity(device, steps=375, debug=False):
    return {
        "device": device,
        "model": "dense",
        "profile": "smoke" if debug or steps != 375 else "screen",
        "seed": 17,
        "steps": steps,
        "debug": debug,
        "batch": 16 if debug else 64,
        "peak": 0.003 if debug else 0.0006,
        "floor": 0.0003 if debug else 0.00006,
        "usable": verify()["usable"],
        "source": source(),
        "config": read(CONFIG),
        "inputs": verify(),
        "precision": "float32",
        "torch": str(torch.__version__),
        "implementation": "pytorch-sdpa-rope",
        "shape": asdict(DEBUG if debug else dense_shape()),
    }


def train_data():
    tok = tokenizer()
    recs = {r["id"]: record(tok, r) for r in rows("train")}
    batches = read(DATA / "17-0-batches.json")
    labels = read(DATA / "17-0-labels.json")
    seq = [k for g in batches for k in g]
    assert (
        seq == read(DATA / "17-0-order.json")
        and len(seq) == len(set(seq)) == len(recs) == 24000
    )
    assert len(labels) == len(batches) == 375
    return recs, batches, labels


def memorise():
    start = time.perf_counter()
    tok = tokenizer()
    train = rows("train")
    gold = [
        r
        for k in sorted(score.FIELDS)
        for r in [r for r in train if r["target"]["tool"] == k][:2]
    ]
    recs = {r["id"]: record(tok, r) for r in gold}
    labels = sum(len(y) - y.count(-100) for x, y in recs.values())
    path = RUNS / "memorise"
    if (REPORT / "memorise.json").exists() and (path / "latest.pt").exists():
        old = read(REPORT / "memorise.json")
        if (
            old["source"] == source()
            and old["checkpoint"] == sha(path / "latest.pt")
            and old["rates"]["exact"] >= 15 / 16
        ):
            print("verified memorisation")
            return
    info = identity("cpu", 300, True)
    model, logs, elapsed = run_steps(
        path, info, recs, [list(recs)] * 300, [labels] * 300, 16, resume=True
    )
    model.eval()
    with torch.inference_mode():
        predictions = [
            dict(id=r["id"], **generate(model, tok, r["prompt"], model.cache())[0])
            for r in gold
        ]
    result = score.summarise(gold, predictions)
    result.update(
        loss=[logs[0]["loss"], logs[-1]["loss"]],
        elapsed_s=time.perf_counter() - start,
        train_s=elapsed,
        checkpoint=sha(path / "latest.pt"),
        source=source(),
    )
    atomic(path / "predictions.jsonl", b"".join(map(encode, predictions)))
    atomic(REPORT / "memorise.json", result)
    print(result)
    assert (
        result["rates"]["exact"] >= 15 / 16 and logs[-1]["loss"] < logs[0]["loss"] * 0.2
    )


def pilot(device):
    assert read(REPORT / "memorise.json")["rates"]["exact"] >= 15 / 16
    path = RUNS / f"pilot-{device}"
    if (REPORT / "pilot.json").exists() and (path / "latest.pt").exists():
        old = read(REPORT / "pilot.json")
        if (
            old["source"] == source()
            and old["device"] == device
            and old["checkpoint"] == sha(path / "latest.pt")
        ):
            print("verified pilot")
            return
    info = identity(device, 20)
    _model, logs, elapsed = run_steps(path, info, *train_data(), 8, resume=True)
    steady = sum(r["seconds"] for r in logs[5:]) / 15
    result = {
        "checkpoint": sha(path / "latest.pt"),
        "steady_s": steady,
        "estimate_s": 375 * steady,
        "eval_allowance_s": 180,
        "checkpoint_bytes": (path / "latest.pt").stat().st_size,
        "train_s": elapsed,
        "micro": 8,
        "peak_rss": max(r.get("peak_rss", 0) for r in logs),
        "device": device,
        "logs": logs,
        "source": source(),
    }
    atomic(REPORT / "pilot.json", result)
    print({k: v for k, v in result.items() if k != "logs"})
