"""Serial confirmation workers. Test data only enters a verified final-eval worker."""

import os
import sqlite3
import sys
import time
from time import perf_counter_ns as now

import score

from .audit import require
from .bench import diagnostics, fixed, stats, validation
from .common import DATA, RUNS, atomic, digest, encode, pressure, read, rss, sha
from .data import order, record, rows, tokenizer


def train(path, info):
    import torch

    from .stack import build
    from .train import load, lr, run_steps, save

    require(
        torch.backends.mps.is_available()
        and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0",
        "MPS required",
    )
    start = time.perf_counter()
    tok = tokenizer()
    records = {r["id"]: record(tok, r) for r in rows("train")}
    batches, labels = [], []
    for epoch in range(3):
        base = f"{info['seed']}-{epoch}"
        seq = read(DATA / f"{base}-order.json")
        groups = read(DATA / f"{base}-batches.json")
        counts = read(DATA / f"{base}-labels.json")
        require(
            seq == order(records, info["seed"], epoch) == [k for g in groups for k in g]
            and len(set(seq)) == 24000,
            "order",
        )
        require(len(groups) == len(counts) == 375 and sum(counts) == 411343, "labels")
        batches.extend(groups)
        labels.extend(counts)
    latest = path / "latest.pt"
    prior = 0
    if latest.exists():
        ck = load(latest)
        require(
            ck["identity"] == info and ck["next"] == ck["step"] * 64,
            "partial checkpoint",
        )
        prior = ck["step"]
        if (
            prior in (375, 750, 1125)
            and not (path / f"epoch-{prior // 375}.json").exists()
        ):
            atomic(
                path / f"epoch-{prior // 375}.json",
                {"step": prior, "sha256": sha(latest), "elapsed_s": ck["elapsed_s"]},
            )
        del ck
    # Reuse the screen optimiser loop. End each epoch at a durable checkpoint,
    # carrying the same 1,125-step schedule, RNG, weights and AdamW moments.
    for end in (375, 750, 1125):
        if prior >= end:
            continue
        model, logs, elapsed = run_steps(
            path, info, records, batches, labels, 8, stop=end, resume=True
        )
        require(len(logs) == end, "incomplete epoch")
        atomic(
            path / f"epoch-{end // 375}.json",
            {"step": end, "sha256": sha(latest), "elapsed_s": elapsed},
        )
        del model, logs
    ck = load(latest)
    require(
        ck["identity"] == info and ck["step"] == 1125 and ck["next"] == 72000,
        "wrong final step",
    )
    logs = ck["logs"]
    for i, (g, n, r) in enumerate(zip(batches, labels, logs, strict=True), 1):
        require(
            (r["step"], r["order"], r["labels"], r["lr"], r["micro"])
            == (i, digest(encode(g)), n, lr(i, 1125), 8),
            "schedule mismatch",
        )
        require(r["inputs"] == sum(len(records[k][0]) for k in g), "input count")
    import shutil

    shutil.copyfile(latest, path / "final.tmp")
    (path / "final.tmp").replace(path / "final.pt")
    save(path / "model.pt", ck["model"])
    cpu = build(info["model"]).eval()
    cpu.load_state_dict(load(path / "model.pt"))
    with torch.inference_mode():
        ids = torch.tensor([records[batches[0][0]][0][:10]])
        z = cpu(ids)[:, -1]
        cached, _ = cpu.prefill(ids)
        torch.testing.assert_close(cached, z, atol=1e-5, rtol=1e-4)
        ref = cpu.to("mps")(ids.to("mps"))[:, -1].cpu()
        torch.testing.assert_close(z, ref, atol=2e-4, rtol=1e-3)
        save(path / "probe.pt", {"ids": ids, "logits": ref})
    atomic(path / "history.jsonl", b"".join(map(encode, logs)))
    atomic(
        path / "training.json",
        {
            "steps": 1125,
            "examples": 72000,
            "labels": sum(labels),
            "inputs": sum(r["inputs"] for r in logs),
            "checkpoint": sha(path / "final.pt"),
            "weights": sha(path / "model.pt"),
            "cache_error": (cached - z).abs().max().item(),
            "export_error": (ref - z).abs().max().item(),
            "train_s": read(path / "epoch-3.json")["elapsed_s"]
            if (path / "epoch-3.json").exists()
            else ck["elapsed_s"],
            "attempt_s": time.perf_counter() - start,
            "threads": torch.get_num_threads(),
            "interop": torch.get_num_interop_threads(),
            "memory": pressure(),
        },
    )


def journal(file, binding, golds, predict):
    """Commit every completed ID independently. Replays only read committed rows."""
    ids = [g["id"] for g in golds]
    require(len(ids) == len(set(ids)) and ids, "duplicate references")
    db = sqlite3.connect(file, timeout=0)
    try:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS binding(key TEXT PRIMARY KEY, val TEXT)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS answers(idx INTEGER PRIMARY KEY, uid TEXT UNIQUE, payload BLOB)"
        )
        stamp = digest(encode([binding, ids]))
        with db:
            db.execute("INSERT OR IGNORE INTO binding VALUES ('stamp',?)", (stamp,))
            require(
                db.execute("SELECT val FROM binding WHERE key='stamp'").fetchone()
                == (stamp,),
                "journal identity changed",
            )
        import json

        saved = db.execute(
            "SELECT idx,uid,payload FROM answers ORDER BY idx"
        ).fetchall()
        require(
            [(i, k) for i, k, _ in saved] == list(enumerate(ids[: len(saved)])),
            "journal order",
        )
        result = [json.loads(data) for _, _, data in saved]
        for i in range(len(saved), len(ids)):
            with db:
                db.execute("BEGIN IMMEDIATE")
                require(
                    db.execute("SELECT 1 FROM answers WHERE idx=?", (i,)).fetchone()
                    is None,
                    "concurrent invocation",
                )
                value = predict(golds[i]["prompt"])
                db.execute(
                    "INSERT INTO answers VALUES (?,?,?)", (i, ids[i], encode(value))
                )
            result.append(value)
        return result
    finally:
        db.close()


def requests(model, path, info, split, binding):
    from .train import generate

    tok = tokenizer()
    cache = model.cache()
    if split == "test":
        require(
            binding["selection"] and sha(DATA / "test.jsonl") == binding["split_hash"],
            "test not frozen",
        )
        golds = score.load(DATA / "test.jsonl")
    else:
        golds = rows("val")
    require(len(golds) == 1000, "wrong cohort")

    def request(prompt):
        start = now()
        pred, n, controls = generate(model, tok, prompt, cache)
        try:
            score.valid(score.parse(pred["text"]))
        except (ValueError, RecursionError):
            pass
        end = now()
        return {
            "pred": pred,
            "start_ns": start,
            "end_ns": end,
            "ns": end - start,
            "emitted": n,
            "controls": controls,
            "live": cache.sizes()["live"],
        }

    warm = [request(g["prompt"]) for g in rows("train")[:3]]
    answers = journal(path / f"{split}.sqlite", binding, golds, request)
    preds = [dict(id=g["id"], **a["pred"]) for g, a in zip(golds, answers, strict=True)]
    raw = [
        dict(id=g["id"], **{k: v for k, v in a.items() if k != "pred"})
        for g, a in zip(golds, answers, strict=True)
    ]
    metrics = diagnostics(golds, preds)
    failures = []
    for g, p in zip(golds, preds, strict=True):
        flags = score.assess(g, p)
        if not flags["exact"]:
            failures.append(dict(**g, prediction=p, flags=flags))
    atomic(path / f"{split}-predictions.jsonl", b"".join(map(encode, preds)))
    atomic(path / f"{split}-failures.jsonl", b"".join(map(encode, failures)))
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


def worker(path, kind, t, n):
    import torch

    from .confirm import MANIFEST, SELECTION, identity, verify_plan, verify_selection

    info = read(path / "identity.json")
    plan = verify_plan()
    require(
        info == identity(plan, info["model"], info["seed"])
        and path.name == info["run"],
        "invalid worker identity",
    )
    if kind == "train":
        train(path, info)
        return
    torch.set_num_threads(t)
    torch.set_num_interop_threads(1)
    from .stack import build
    from .train import load

    tr = read(path / "training.json")
    require(sha(path / "model.pt") == tr["weights"], "weights changed")
    binding = {
        "run": path.name,
        "manifest": sha(MANIFEST),
        "checkpoint": tr["checkpoint"],
        "split_hash": info["inputs"]["hashes"]["val.jsonl"],
    }
    if kind == "test":
        verify_selection(plan, only=path.name)
        binding.update(
            selection=sha(SELECTION), split_hash=plan["test_manifest"]["sha256"]
        )
    tick = now()
    model = build(info["model"]).eval()
    # The exported state dictionary is verified against the exact frozen checkpoint.
    weights = load(path / "model.pt")
    if kind == "test":
        ck = load(path / "final.pt")
        require(ck["identity"] == info and ck["step"] == 1125, "test checkpoint")
        torch.testing.assert_close(weights, ck["model"], atol=0, rtol=0)
        del ck
    model.load_state_dict(weights)
    del weights
    ready = now()
    meta = dict(
        model=info["model"],
        profile="confirm",
        seed=info["seed"],
        device="cpu",
        trained_on="mps",
        implementation=info["implementation"],
        precision="float32",
        torch=str(torch.__version__),
        source=info["source"],
        data=info["inputs"],
        fixed=info["fixed"],
        weights=tr["weights"],
        threads=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),
        kind=kind,
        units="ns, bytes, tokens/s, nats",
        parameters=sum(p.numel() for p in model.parameters()),
        weight_bytes=sum(p.nbytes for p in model.parameters()),
        file_bytes=(path / "model.pt").stat().st_size,
        load_ns=ready - tick,
        startup_ns=ready - int(os.environ["PBRAIN_START"]),
        **binding,
    )
    start, cpu = now(), time.process_time_ns()
    with torch.inference_mode():
        if kind == "fixed":
            result = fixed(model, n, 30)
        elif kind == "loss":
            result = validation(model)
        elif kind in {"val", "test"}:
            result = requests(model, path, info, kind, binding)
        else:
            raise ValueError(kind)
    wall = now() - start
    meta.update(
        peak_rss=rss(),
        wall_ns=wall,
        cpu_ratio=(time.process_time_ns() - cpu) / wall,
        samples=len(result["raw"]) if "raw" in result else result["n"],
    )
    atomic(path / f"{kind}-{t}-{n}.json", dict(meta=meta, **result))


if __name__ == "__main__":
    worker(RUNS / sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
