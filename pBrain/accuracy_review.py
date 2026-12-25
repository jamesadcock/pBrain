"""Re-score stored validation observations, pair by request and freeze the decision."""
from math import isclose, isfinite
from statistics import mean, stdev

import score
from .accuracy import (BASE, PLAN, SEEDS, STAGES, VERSION, candidate, control,
                       trial, verify_control)
from .audit import require
from .bench import diagnostics, stats
from .common import digest, encode, read, sha
from .confirm import receipt
from .data import freeze, rows

DECISION = BASE / "validation-decision.json"
ARMS = {"control": control, "candidate": candidate}


def audit_training(seed):
    path = candidate(seed)
    info = read(path / "identity.json")
    require(info == trial(seed), "invalid candidate identity")
    stamps = {kind: receipt(path, kind) for kind in STAGES}
    training = read(path / "training.json")
    require(read(path / "status.json") == dict(
        stages=stamps, run=path.name, status="passed", identity=sha(path / "identity.json"),
        checkpoint=training["checkpoint"]), "trial status")
    require(sha(path / "model.pt") == training["weights"]
            and sha(path / "latest.pt") == sha(path / "final.pt") == training["checkpoint"]
            and read(path / "epoch-3.json")["sha256"] == training["checkpoint"], "wrong export")
    logs = score.load(path / "history.jsonl")
    original = score.load(control(seed) / "history.jsonl")
    require(len(original) == len(logs) == training["steps"] == 1125
            and training["examples"] == 72000 and training["labels"] == 1234029, "training budget")
    for a, b in zip(original, logs, strict=True):
        require(all(a[k] == b[k] for k in ("order", "step", "lr", "micro", "labels"))
                and isfinite(b["loss"]) and isfinite(b["norm"]), "training pair mismatch")
    for i, v in enumerate(read(PLAN)["views"]):
        require(sha(BASE / f"prompts-{i}.json") == v["sha256"]
                and sum(r["inputs"] for r in logs[i*375:(i+1)*375]) == v["inputs"],
                "training inputs changed")
    require(training["inputs"] == sum(r["inputs"] for r in logs), "input count")
    return stamps


def grade(gold, preds):
    ids = [g["id"] for g in gold]
    require(len(set(ids)) == len(ids) and [r["id"] for r in preds] == ids, "unpaired requests")
    metrics = diagnostics(gold, preds)
    correct = {g["id"] for g,p in zip(gold,preds,strict=True) if score.assess(g,p)["exact"]}
    count = len(ids)
    summary = dict(n=count, exact=len(correct), exact_pct=100*len(correct)/count,
                   false=metrics["false_call_count"], negatives=metrics["no_call_count"],
                   false_pct=100*metrics["false_call_rate"],
                   actions=metrics["counts"]["correct_calls"], calls=metrics["counts"]["calls"],
                   wrong_arguments=metrics["counts"].get("tool_right_wrong_args",0),
                   valid_schema_pct=100*metrics["rates"]["schema_valid"])
    for tool, r in metrics["per_tool"].items():
        summary[tool] = round(r["n"] * r["exact"])
    return summary, correct, metrics


def measure(arm, seed, gold):
    path = ARMS[arm](seed)
    tr = read(path / "training.json")
    obs = read(path / "val-1-0.json")
    info = read(path / "identity.json")
    loss = read(path / "loss-1-0.json")
    summary, hits, metrics = grade(gold, score.load(path / "val-predictions.jsonl"))
    require(metrics == obs["metrics"] and len(gold) == 1000 and loss["labels"] == 17121,
            "scoring mismatch")
    for kind, record in (("val",obs),("loss",loss)):
        m = record["meta"]
        require(m["kind"] == kind and m["weights"] == tr["weights"]
                and m["checkpoint"] == tr["checkpoint"] and m["model"] == "mqa"
                and m["seed"] == seed and m["parameters"] == 10098944
                and m["profile"] == "confirm" and m["threads"] == m["interop"] == 1
                and m["source"] == info["source"] and m["torch"] == info["torch"]
                and m["precision"] == "float32" and m["samples"] == 1000
                and m["data"] == info["inputs"] and m["trained_on"] == "mps"
                and m["split_hash"] == info["inputs"]["hashes"]["val.jsonl"]
                and m["manifest"] == info["manifest"] and m["device"] == "cpu", "wrong evaluation")
    require([r["id"] for r in obs["raw"]] == [g["id"] for g in gold]
            and len(obs["warmups"]) == 3 and obs["reserved"] == 786432
            and all(r["end_ns"]-r["start_ns"] == r["ns"] > 0 and 1 <= r["emitted"] <= 64
                    for r in obs["raw"]), "request records")
    times = [r["ns"] for r in obs["raw"]]
    require(stats(times) == obs["summary"] and isclose(len(hits)*1e9/sum(times),obs["successes_s"]),
            "latency summary")
    summary.update(arm=arm, seed=seed, run=path.name, checkpoint=tr["checkpoint"],
                   weights=tr["weights"], val_nats=loss["nats"], train_s=tr["train_s"],
                   p50_ms=obs["summary"]["median"]/1e6,p95_ms=obs["summary"]["p95"]/1e6,
                   correct_s=obs["successes_s"], peak_mib=obs["meta"]["peak_rss"]/2**20)
    return summary, hits, metrics


def paired(seed, before, after):
    a, b = before[1], after[1]
    gained, lost = sorted(b-a), sorted(a-b)
    require(len(gained)-len(lost) == after[0]["exact"]-before[0]["exact"],"paired delta")
    return dict(seed=seed,gained=gained,lost=lost,
                exact_pp=after[0]["exact_pct"]-before[0]["exact_pct"],
                false_pp=after[0]["false_pct"]-before[0]["false_pct"])


def dist(values):
    require(len(values)==3, "three seeds required")
    return {"mean":mean(values),"sd":stdev(values),"values":values}


def review():
    plan = read(PLAN)
    require(verify_control()==plan["controls"], "changed control")
    gold = rows("val")
    status, pairs, records = {}, [], []
    for seed in SEEDS:
        status[str(seed)] = audit_training(seed)
        a,b = [measure(arm,seed,gold) for arm in ARMS]
        records.extend([a[0],b[0]])
        pairs.append(paired(seed,a,b))
    exact = dist([r["exact_pp"] for r in pairs])
    false = dist([r["false_pp"] for r in pairs])
    passed = min(exact["values"]) > 0 and sum(r["false"] for r in records if r["arm"]=="candidate") <= sum(
        r["false"] for r in records if r["arm"]=="control")
    result = dict(experiment=VERSION, manifest=sha(PLAN), validation_ids=digest(encode([r["id"] for r in gold])),
                  status=status, records=records, pairs=pairs, exact_pp=exact, false_pp=false,
                  rule=plan["rule"], improved=passed, default_seed=17)
    freeze(DECISION,encode(result))
    return result


if __name__ == "__main__":
    d = review()
    print("Accuracy improved",d["improved"],"paired gain (percentage points)",d["exact_pp"])
