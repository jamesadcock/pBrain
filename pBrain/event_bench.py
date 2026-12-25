"""Paired, serial CPU measurements for the calendar fine-tune and its v2 parents."""
import argparse
import fcntl
import json
import math
import os
import sqlite3
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns as now

import score
from make_data import normalise

from .accuracy_review import dist, grade, paired
from .audit import require
from .bench import stats, validation
from .common import DATA, ROOT, RUNS, digest, encode, read, rss, sha, source
from .confirm import SEEDS
from .confirm_eval import journal
from .data import TOKEN, freeze, prefix, rows, tokenizer

BASE = RUNS / "mqa-calendar-v3"
BENCH = BASE / "bench"
PLAN = BASE / "plan.json"
CHOICE = BASE / "selection.json"
PREVIOUS = RUNS / "mqa-accuracy-check-v1"
ARMS = ("control", "candidate")
COHORTS = ("val", "stress", "challenge")
FILES = ("answers.sqlite", "predictions.jsonl", "metrics.json", "timing.jsonl", "runtime.json")
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def cohort_data(cohort):
    require(cohort in COHORTS, "unknown calendar cohort")
    hashes = read(DATA / "freeze.json")["hashes"]
    require(sha(TOKEN) == hashes["tokenizer.json"] and
            sha(DATA / "train.jsonl") == hashes["train.jsonl"], "tokenizer or warmup data changed")
    if cohort == "val":
        require(sha(DATA / "val.jsonl") == hashes["val.jsonl"], "validation changed")
        gold = rows("val")
        require(len(gold) == 1000, "validation size")
    elif cohort == "stress":
        gold = score.load(PREVIOUS / "commands.jsonl")
        require(len(gold) == 160 and digest(encode(gold)) == read(PREVIOUS / "plan.json")["cohort"],
                "previous independent commands changed")
    else:
        # Do not even open the new fixture before a recipe has been selected.
        choice = read(CHOICE)
        require(set(choice["weights"]) == set(map(str, SEEDS)), "missing selected seeds")
        for seed in SEEDS:
            require(choice["weights"][str(seed)] == sha(BASE / f"seed-{seed}" / "model.pt"),
                    "selection does not match the trained weights")
        path = BASE / "challenge.jsonl"
        require(choice["challenge_sha256"] == sha(path), "challenge changed")
        gold = score.load(path)
    tok = tokenizer()
    prompts = {normalise(g["prompt"]) for g in gold}
    require(len(gold) == len(score.index(gold)) == len(prompts) > 0 and
            all(score.valid(g["target"]) and len(prefix(tok, g["prompt"])) + 63 <= 128
                for g in gold), "duplicate, invalid or overlong request")
    warm = [g for g in rows("train")[:3] if normalise(g["prompt"]) not in prompts]
    require(len(warm) == 3, "warmup overlap")
    return gold, warm


def setup(cohort, arm, seed, gold, warm):
    require(arm in ARMS and seed in SEEDS, "unknown trial")
    control = read(PLAN)["controls"][str(seed)]
    old = read(PREVIOUS / "selection.json")
    require(old["experiment"] == "mqa-accuracy-v2" and old["weights"][str(seed)] == control,
            "wrong v2 parent")
    directory = BASE / f"seed-{seed}"
    training = read(directory / "training.json")
    require(training["manifest"] == sha(PLAN) and training["control"] == control,
            "wrong training manifest or parent")
    if arm == "control":
        directory = RUNS / "mqa-accuracy-v2" / f"mqa-views-{seed}-mps"
    weights = directory / "model.pt"
    expected = control if arm == "control" else training["weights"]
    require(sha(weights) == expected, "model file changed")
    path = BENCH / cohort / f"{arm}-{seed}"
    binding = dict(
        cohort=cohort, arm=arm, seed=seed, manifest=sha(PLAN), weights=expected,
        model=weights.relative_to(RUNS).as_posix(), model_bytes=weights.stat().st_size,
        selection=sha(CHOICE) if cohort == "challenge" else None,
        prompts=digest(encode(gold)), warmups=digest(encode(warm)), tokenizer=sha(TOKEN),
        architecture=source("mqa"), evaluator=sha(Path(__file__)),
        dependencies={f: sha(ROOT / "pBrain" / f) for f in ("accuracy_review.py", "confirm_eval.py")},
        device="cpu", precision="float32", threads=1, interop=1, torch=version("torch"),
    )
    return path, weights, binding


def worker(cohort, arm, seed):
    import torch
    from .stack import build
    from .train import generate, load

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gold, warm = cohort_data(cohort)
    path, weights, binding = setup(cohort, arm, seed, gold, warm)
    require(not (path / "receipt.json").exists(), "trial already sealed")
    path.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    start = now()
    model = build("mqa").eval()
    model.load_state_dict(load(weights), strict=True)
    ready = now()
    cache = model.cache()
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1 and
            sum(p.numel() for p in model.parameters()) == 10098944 and
            all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()),
            "wrong inference configuration")

    def request(prompt):
        t0 = now()
        pred, emitted, controls = generate(model, tok, prompt, cache)
        try:
            score.valid(score.parse(pred["text"]))
        except (ValueError, RecursionError):
            pass
        t1 = now()
        return dict(pred=pred, start_ns=t0, end_ns=t1, ns=t1-t0, emitted=emitted,
                    controls=controls, live=cache.sizes()["live"])

    with torch.inference_mode():
        warmups = [request(g["prompt"]) for g in warm]
        journal(path / "answers.sqlite", binding, gold, request)
        # Sample peak memory before the separate teacher-forced loss pass.
        runtime = dict(binding=binding, warmups=warmups, peak_rss=rss(),
                       load_ns=ready-start, startup_ns=ready-int(os.environ["PBRAIN_START"]),
                       reserved=cache.sizes()["reserved"], parameters=10098944)
        if cohort == "val":
            runtime["loss"] = validation(model)
    if not (path / "runtime.json").exists():
        freeze(path / "runtime.json", encode(runtime))
    reconstruct(path, binding, gold, verify=False)


def saved_answers(file, binding, ids):
    db = sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)
    try:
        stamp = db.execute("SELECT val FROM binding WHERE key='stamp'").fetchone()
        require(stamp == (digest(encode([binding, ids])),), "changed evaluation binding")
        raw = db.execute("SELECT idx,uid,payload FROM answers ORDER BY idx").fetchall()
    finally:
        db.close()
    require([(i, uid) for i, uid, _ in raw] == list(enumerate(ids)), "incomplete journal")
    return [json.loads(payload) for _, _, payload in raw]


def verify_parent_predictions(binding, preds):
    if binding["arm"] != "control" or binding["cohort"] == "challenge":
        return
    if binding["cohort"] == "val":
        parent = (RUNS / binding["model"]).parent
        receipt = parent / "val-1-0.receipt.json"
        reference = parent / "val-predictions.jsonl"
    else:
        parent = PREVIOUS / f"candidate-{binding['seed']}"
        receipt = parent / "receipt.json"
        reference = parent / "predictions.jsonl"
    require(sha(reference) == read(receipt)["files"][reference.name] and
            preds == score.load(reference), f"historical v2 predictions differ for {parent.name}")


def reconstruct(path, binding, gold, verify=True):
    receipt = path / "receipt.json"
    if verify:
        require(read(receipt) == dict(binding=binding, files={name: sha(path / name) for name in FILES}),
                f"receipt mismatch at {path.name}")
    runtime = read(path / "runtime.json")
    require(runtime["binding"] == binding and runtime["parameters"] == 10098944 and
            runtime["reserved"] == 786432 and runtime["peak_rss"] > 0 and
            runtime["startup_ns"] >= runtime["load_ns"] > 0 and len(runtime["warmups"]) == 3,
            "wrong runtime metadata")
    ids = [r["id"] for r in gold]
    answers = saved_answers(path / "answers.sqlite", binding, ids)
    require(all(a["end_ns"] - a["start_ns"] == a["ns"] > 0 and
                1 <= a["emitted"] <= 64 and 0 < a["live"] <= runtime["reserved"]
                for a in answers + runtime["warmups"]), "invalid timing or generation")
    preds = [dict(id=uid, **a["pred"]) for uid, a in zip(ids, answers, strict=True)]
    timing = [dict(id=uid, **{k: v for k, v in a.items() if k != "pred"})
              for uid, a in zip(ids, answers, strict=True)]
    verify_parent_predictions(binding, preds)
    summary, hits, metrics = grade(gold, preds)
    elapsed = [a["ns"] for a in answers]
    latency = stats(elapsed)
    rates = metrics["rates"]
    event = metrics["per_tool"]["add_event"]
    summary.update(
        arm=binding["arm"], seed=binding["seed"], weights=binding["weights"], run=path.name,
        model_bytes=binding["model_bytes"], peak_mib=runtime["peak_rss"] / 2**20,
        p50_ms=latency["median"] / 1e6, p95_ms=latency["p95"] / 1e6,
        correct_s=len(hits) * 1e9 / sum(elapsed), emitted=sum(a["emitted"] for a in answers),
        valid_json_pct=100*rates["json_valid"], eos_pct=100*rates["eos"],
        tool_pct=100*rates["tool_correct"], events=event["n"], event_pct=100*event["exact"],
    )
    if binding["cohort"] == "val":
        loss = runtime["loss"]
        require(loss["n"] == len(gold) and loss["labels"] == 17121 and
                math.isfinite(loss["nats"]) and loss["nats"] >= 0 and
                math.isclose(loss["ppl"], math.exp(loss["nats"])), "invalid validation loss")
        summary["val_nats"] = loss["nats"]
    outputs = {"predictions.jsonl": b"".join(map(encode, preds)),
               "timing.jsonl": b"".join(map(encode, timing)),
               "metrics.json": encode(dict(summary=summary, latency_ns=latency, metrics=metrics))}
    for name, content in outputs.items():
        if verify:
            require((path / name).read_bytes() == content, f"rescoring differs at {path.name}/{name}")
        else:
            freeze(path / name, content)
    if not verify:
        freeze(receipt, encode(dict(binding=binding, files={name: sha(path / name) for name in FILES})))
    return summary, hits, metrics


def results(cohort):
    """Re-score the six trials without loading torch or generating predictions."""
    gold, warm = cohort_data(cohort)
    records, pairs, receipts = [], [], {}
    for seed in SEEDS:
        scored = []
        for arm in ARMS:
            path, _, binding = setup(cohort, arm, seed, gold, warm)
            result = reconstruct(path, binding, gold)
            scored.append(result)
            records.append(result[0])
            receipts[path.name] = sha(path / "receipt.json")
        pair = paired(seed, *scored)
        pair["event_pp"] = scored[1][0]["event_pct"] - scored[0][0]["event_pct"]
        pairs.append(pair)
    output = dict(cohort=cohort, manifest=sha(PLAN), n=len(gold), records=records,
                  pairs=pairs, receipts=receipts)
    for name in ("exact_pp", "event_pp", "false_pp"):
        output[name] = dist([p[name] for p in pairs])
    saved = BENCH / cohort / "results.json"
    if saved.exists():
        require(saved.read_bytes() == encode(output), "cohort result changed")
    return output


def run(cohort, verify):
    summary = BENCH / cohort / "results.json"
    if not verify:
        for i, seed in enumerate(SEEDS):
            for arm in ARMS[::1 if i % 2 == 0 else -1]:
                path = BENCH / cohort / f"{arm}-{seed}"
                if (path / "receipt.json").exists():
                    continue
                require(not summary.exists(), "lost trial receipt")
                env = dict(os.environ, **dict.fromkeys(THREADS, "1"), PBRAIN_START=str(now()))
                print("Measuring", cohort, arm, seed, flush=True)
                subprocess.run([sys.executable, "-B", "-m", "pBrain.event_bench",
                                "--worker", cohort, arm, str(seed)], env=env, check=True)
    output = results(cohort)
    if verify:
        require(summary.read_bytes() == encode(output), "incomplete cohort")
    else:
        freeze(summary, encode(output))
    print(cohort, {key: output[key]["mean"] for key in ("exact_pp", "event_pp", "false_pp")},
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--challenge", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker[0], args.worker[1], int(args.worker[2]))
    else:
        with PLAN.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in COHORTS if args.verify else ("challenge",) if args.challenge else ("val", "stress"):
                run(name, args.verify)

