"""Orchestrate sequential stages and verify their receipts on resume."""

from .evidence import verified, report_path
import math
import shutil
import time

from .bench import FIXED, fixed_inputs, launch
from .common import (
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
from .data import verify


def train(path, info, micro, resume):
    import torch

    from .stack import build
    from .train import load, lr, run_steps, save, train_data

    start = time.perf_counter()
    records, batches, labels = train_data()
    model, logs, elapsed = run_steps(
        path, info, records, batches, labels, micro, resume=resume
    )
    assert len(logs) == 375 and sum(labels) == 411343
    for i, (group, row) in enumerate(zip(batches, logs, strict=True), 1):
        assert (
            row["step"] == i
            and row["labels"] == labels[i - 1]
            and row["lr"] == lr(i, 375)
        )
        assert row["order"] == digest(encode(group)) and math.isfinite(row["loss"])
    shutil.copyfile(path / "latest.pt", path / "final.tmp")
    (path / "final.tmp").replace(path / "final.pt")
    final = load(path / "final.pt")
    assert final["step"] == 375 and final["next"] == 24000 and final["identity"] == info
    save(path / "model.pt", final["model"])
    cpu = build(info["model"]).eval()
    cpu.load_state_dict(load(path / "model.pt"))
    with torch.inference_mode():
        x = torch.tensor([records[batches[0][0]][0][:10]])
        ref = model.eval()(x.to(info["device"]))[:, -1].cpu()
        save(path / "probe.pt", {"ids": x, "logits": ref})
        logits = cpu(x)[:, -1]
        torch.testing.assert_close(logits, ref, atol=2e-4, rtol=1e-3)
        cached, _ = cpu.prefill(x)
        torch.testing.assert_close(cached, logits, atol=1e-5, rtol=1e-4)
    atomic(path / "history.jsonl", b"".join(map(encode, logs)))
    result = {
        "train_s": elapsed,
        "stage_s": time.perf_counter() - start,
        "steps": len(logs),
        "examples": 24000,
        "labels": sum(labels),
        "inputs": sum(r["inputs"] for r in logs),
        "export_error": (logits - ref).abs().max().item(),
        "cache_error": (cached - logits).abs().max().item(),
        "checkpoint": sha(path / "final.pt"),
        "weights": sha(path / "model.pt"),
        "rss": pressure(),
        "threads": torch.get_num_threads(),
        "interop": torch.get_num_interop_threads(),
    }
    atomic(path / "training.json", result)


def stage(path, name, files, action, resume):
    receipt = path / (name + ".receipt.json")
    if receipt.exists():
        old = read(receipt)
        if old["status"] == "passed":
            if not resume:
                raise FileExistsError(name)
            if old["files"] != {f: sha(path / f) for f in files}:
                raise ValueError(f"changed evidence at {name}")
            print("verified", name, flush=True)
            return
    start = time.perf_counter()
    state = {
        "stage": name,
        "status": "running",
        "source": read(path / "identity.json")["source"],
        "started": time.time(),
    }
    atomic(receipt, state)
    print("running", name, flush=True)
    try:
        action()
        state.update(files={f: sha(path / f) for f in files}, status="passed")
    except BaseException as exc:
        state.update(status="failed", reason=type(exc).__name__)
        raise
    finally:
        state["elapsed_s"] = time.perf_counter() - start
        atomic(receipt, state)


def jobs(debug):
    cfg = config().benchmark
    return [("loss", 1, 0), ("requests", 1, 0)] + [
        ("fixed", t, n)
        for t in cfg["cpu_threads"]
        for n in cfg["context_lengths"]
        if not debug or (t, n) == (1, 32)
    ]


def pipeline(
    device="cpu", resume=False, dry=False, debug=False, micro=8, model="dense"
):
    name = "bench-smoke" if debug else f"{model}-screen-17-{device}"
    path = RUNS / name
    if dry:
        print(
            {
                "run": name,
                "data": "data/commands-v1",
                "steps": 0 if debug else 375,
                "order": jobs(debug),
                "destination": "runs/" + name,
            }
        )
        return
    if not debug and resume and (path / "status.json").exists():
        verified(model, device)
        print("verified and reused", name)
        return
    from .report import render
    from .train import identity, load, save

    fixed_inputs()
    info = identity(device, 300 if debug else 375, debug)
    info["fixed"] = sha(FIXED)
    if model != "dense":
        base = verified("dense", device)
        from .common import REGISTRY

        info.update(
            model=model,
            source=source(model),
            implementation="pytorch-" + REGISTRY[model],
            shape={
                "pattern": config().patterns[model],
                "ffn": config().ffn,
                "width": 256,
                "head": 64,
            },
        )
        for key in (
            "inputs",
            "fixed",
            "config",
            "torch",
            "device",
            "seed",
            "profile",
            "precision",
            "steps",
            "peak",
            "floor",
            "batch",
            "usable",
        ):
            if info[key] != base[key]:
                raise ValueError(f"control mismatch {key}")
    if debug:
        info["debug_weights"] = sha(RUNS / "memorise/latest.pt")
    if (path / "identity.json").exists():
        if read(path / "identity.json") != info:
            raise ValueError("run identity changed, preserve existing run")
        if not resume:
            raise FileExistsError("use --resume")
    else:
        atomic(path / "identity.json", info)
    if debug:
        stage(
            path,
            "export",
            ["model.pt"],
            lambda: save(path / "model.pt", load(RUNS / "memorise/latest.pt")["model"]),
            resume,
        )
    else:
        if model == "dense":
            for filename in ("doctor", "check", "pilot", "memorise"):
                assert read(REPORT / (filename + ".json"))["source"] == source(), (
                    f"stale {filename} gate"
                )
            assert read(REPORT / "doctor.json")[device + "_step"] == "passed"
            assert read(REPORT / "check.json")[device]["params"] == 10098944
            assert read(REPORT / "pilot.json")["device"] == device
            assert read(REPORT / "memorise.json")["rates"]["exact"] >= 15 / 16
            assert read(RUNS / "bench-smoke/status.json")["status"] == "passed"
            assert read(RUNS / "bench-smoke/identity.json")["source"] == source()
        else:
            gate = read(REPORT / f"check-{model}.json")
            assert gate["source"] == info["source"] and gate[device]["grad_norm"] > 0
        stage(
            path,
            "train",
            [
                "final.pt",
                "latest.pt",
                "model.pt",
                "probe.pt",
                "history.jsonl",
                "training.json",
            ],
            lambda: train(path, info, micro, resume),
            resume,
        )
    stages = ["export" if debug else "train"]
    for kind, t, n in jobs(debug):
        key = f"{kind}-{t}-{n}"
        files = [key + ".json"] + (["predictions.jsonl"] if kind == "requests" else [])
        stage(
            path,
            key,
            files,
            lambda kind=kind, t=t, n=n: launch(path, kind, t, n),
            resume,
        )
        stages.append(key)
    for key in stages[1:]:
        meta = read(path / f"{key}.json")["meta"]
        assert (
            meta["checkpoint"] == sha(path / "model.pt")
            and meta["source"] == info["source"]
        )
        assert meta["fixed"] == info["fixed"] and meta["data"] == info["inputs"]
    result = {
        "run": name,
        "status": "passed",
        "identity": sha(path / "identity.json"),
        "stages": {k: sha(path / f"{k}.receipt.json") for k in stages},
        "elapsed_s": sum(read(path / f"{k}.receipt.json")["elapsed_s"] for k in stages),
    }
    report = REPORT / "smoke.md" if debug else report_path(model)
    content = render(path, result, debug).encode()
    if model != "dense":
        from .deltas import supplement

        content = (
            content.replace(b"Dense Transformer control", model.encode())
            .replace(b"live KV", b"live state")
            .replace(b"KV prompt", b"State prompt")
        )
        content += supplement(path, info).encode()
    if not report.exists() or report.read_bytes() != content:
        atomic(report, content)
    result["report"] = sha(report)
    if (path / "status.json").exists() and read(path / "status.json") != result:
        raise ValueError("baseline receipt changed")
    atomic(path / "status.json", result)
    print(name, result["status"], result["elapsed_s"], flush=True)
