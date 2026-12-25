"""Compare final 200M-base instruction checkpoints with their paired v5 controls."""
import argparse
import fcntl
import math
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns as now

import score
from make_data import normalise
from tokenizers import Tokenizer

from . import event_bench as previous, operation_bench as v5
from .accuracy_review import dist, grade, paired
from .audit import require
from .bench import stats
from .common import DATA, ROOT, RUNS, digest, encode, read, rss, sha, source
from .confirm import SEEDS
from .confirm_eval import journal
from .data import SPECIAL, TOKEN, batch, freeze, loss, prefix, record, rows

BASE = RUNS / "mqa-instruct-v1"
BENCH = BASE / "bench"
PLAN = BASE / "plan.json"
CHOICE = BASE / "selection.json"
EXPORT = RUNS / "mqa-pretrain-v1/export"
TOKENS = {"control": TOKEN, "candidate": EXPORT / "tokenizer.json"}
ARMS = ("control", "candidate")
KNOWN = {**v5.KNOWN, "operations": v5.BASE / "challenge.jsonl"}
COHORTS = (*KNOWN, "challenge")
SIZES = {"val": 1000, "stress": 160, "intent": 216, "operations": 360, "challenge": 400}


def _plan():
    plan = read(PLAN)
    base = read(EXPORT / "manifest.json")
    control = read(v5.CHOICE)
    require(plan["seeds"] == list(SEEDS) and control["selected"] == "v5"
            and control["weights"] == plan["controls"]
            and control["manifest"] == sha(v5.PLAN), "wrong v5 comparison")
    require(base["metadata"]["targets"] == 200_000_000 and not base["metadata"]["disposable"]
            and base["files"]["model.pt"] == plan["parent"]
            and base["files"]["tokenizer.json"] == plan["tokenizer"] == sha(TOKENS["candidate"])
            and plan["control_tokenizer"] == sha(TOKEN) == read(DATA / "freeze.json")["hashes"]["tokenizer.json"],
            "changed instruction parent or tokenizer")
    return plan


def native_tokenizer(arm):
    require(arm in ARMS, "unknown tokenizer arm")
    tok = Tokenizer.from_file(str(TOKENS[arm]))
    require(tok.get_vocab_size() == (815 if arm == "control" else 4096)
            and [tok.token_to_id(t) for t in SPECIAL] == [0, 1, 2, 3], "wrong tokenizer contract")
    return tok


def _prior_name(name):
    return "challenge" if name == "operations" else name


def _sealed_challenge(plan):
    require(CHOICE.exists(), "freeze selection before the fresh evaluation")
    decision = read(CHOICE)
    require(decision["manifest"] == sha(PLAN)
            and decision["weights"] == {str(s): sha(BASE / f"seed-{s}/model.pt") for s in SEEDS},
            "selection does not match these exports")
    path = BASE / "challenge.jsonl"
    require(decision["challenge_sha256"] == plan["challenge"] == sha(path), "challenge changed")
    return score.load(path)


def cohort_data(name):
    require(name in COHORTS, "unknown instruction cohort")
    plan = _plan()
    if name in KNOWN:
        require(plan["cohorts"][name] == sha(KNOWN[name]), "changed development set")
        gold, warm = v5.cohort_data(_prior_name(name))
    else:
        gold = _sealed_challenge(plan)
        require(sha(DATA / "train.jsonl") == read(DATA / "freeze.json")["hashes"]["train.jsonl"],
                "warm-up source changed")
        warm = rows("train")[:3]
    prompts = {normalise(g["prompt"]) for g in gold}
    require(len(gold) == len(prompts) == len(score.index(gold)) == SIZES[name]
            and len(warm) == 3 and prompts.isdisjoint(normalise(r["prompt"]) for r in warm)
            and all(score.valid(g["target"]) for g in gold), "invalid or duplicate benchmark requests")
    for arm in ARMS:
        tok = native_tokenizer(arm)
        require(all(len(prefix(tok, r["prompt"])) + 63 <= 128 for r in gold + warm),
                f"overlong input for {arm}")
    return gold, warm


def setup(name, arm, seed, gold, warm):
    require(name in COHORTS and arm in ARMS and seed in SEEDS
            and (arm == "candidate" or name == "challenge"), "unexpected new trial")
    key, plan = str(seed), _plan()
    new = read(BASE / f"seed-{seed}/training.json")
    control = plan["controls"][key]
    require(new["manifest"] == sha(PLAN) and new["control"] == plan["parent"]
            and len({control, plan["parent"], new["weights"]}) == 3, "wrong training ancestry")
    directory, expected = (v5.BASE, control) if arm == "control" else (BASE, new["weights"])
    model = directory / f"seed-{seed}/model.pt"
    require(sha(model) == expected, "checkpoint hash mismatch")
    if name == "challenge":
        require(read(CHOICE)["weights"][key] == new["weights"], "changed finalist")
    binding = dict(cohort=name, arm=arm, seed=seed, manifest=sha(PLAN), weights=expected,
                   model=model.relative_to(RUNS).as_posix(), model_bytes=model.stat().st_size,
                   selection=sha(CHOICE) if name == "challenge" else None,
                   prompts=digest(encode(gold)), warmups=digest(encode(warm)), tokenizer=sha(TOKENS[arm]),
                   architecture=source("mqa"), evaluator=sha(Path(__file__)),
                   dependencies={f: sha(ROOT / "pBrain" / f) for f in
                                 ("accuracy_review.py", "confirm_eval.py", "event_bench.py", "operation_bench.py")},
                   device="cpu", precision="float32", threads=1, interop=1, torch=version("torch"))
    return BENCH / name / f"{arm}-{seed}", model, binding


def response_labels(tok, gold):
    return sum(len(y) - y.count(-100) for _, y in (record(tok, g) for g in gold))


def _validation(model, tok, gold):
    # Teacher forcing is separate from request timing. Token counts depend on the BPE.
    start = now()
    count, total = 0, 0.0
    usable = tok.get_vocab_size()
    for i in range(0, len(gold), 16):
        x, y = batch([record(tok, g) for g in gold[i:i + 16]], "cpu")
        total += loss(model(x, usable=usable), y, usable).item()
        count += int((y != -100).sum())
    return dict(n=len(gold), labels=count, nats=total/count, ppl=math.exp(total/count), ns=now()-start)


def worker(name, arm, seed):
    import torch
    from .stack import build
    from .train import generate, load

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gold, warm = cohort_data(name)
    path, model_path, binding = setup(name, arm, seed, gold, warm)
    require(not (path / "receipt.json").exists(), "trial already sealed")
    path.mkdir(parents=True, exist_ok=True)
    tok = native_tokenizer(arm)
    start = now()
    model = build("mqa").eval()
    model.load_state_dict(load(model_path), strict=True)
    ready = now()
    cache = model.cache()
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1
            and sum(p.numel() for p in model.parameters()) == 10098944
            and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()),
            "unexpected inference configuration")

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
        runtime = dict(binding=binding, warmups=warmups, peak_rss=rss(), load_ns=ready-start,
                       startup_ns=ready-int(os.environ["PBRAIN_START"]),
                       reserved=cache.sizes()["reserved"], parameters=10098944)
        if name == "val":
            runtime["loss"] = _validation(model, tok, gold)
    if not (path / "runtime.json").exists():
        freeze(path / "runtime.json", encode(runtime))
    reconstruct(path, binding, gold, verify=False)

def reconstruct(path, binding, gold, verify=True):
    """Replay the raw SQLite journal against the arm's real target-token count."""
    receipt = path / "receipt.json"
    if verify:
        require(read(receipt) == dict(binding=binding, files={k:sha(path / k) for k in previous.FILES}),
                "instruction trial receipt mismatch")
    runtime = read(path / "runtime.json")
    require(runtime["binding"] == binding and runtime["parameters"] == 10098944
            and runtime["reserved"] == 786432 and runtime["peak_rss"] > 0
            and runtime["startup_ns"] >= runtime["load_ns"] > 0 and len(runtime["warmups"]) == 3,
            "wrong inference metadata")
    ids = [r["id"] for r in gold]
    answers = previous.saved_answers(path / "answers.sqlite", binding, ids)
    require(all(a["end_ns"] - a["start_ns"] == a["ns"] > 0 and 1 <= a["emitted"] <= 64
                and 0 < a["live"] <= runtime["reserved"] for a in answers + runtime["warmups"]),
            "invalid generation or timings")
    preds = [dict(id=uid, **a["pred"]) for uid, a in zip(ids, answers, strict=True)]
    timing = [dict(id=uid, **{k:v for k,v in a.items() if k != "pred"})
              for uid, a in zip(ids, answers, strict=True)]
    summary, hits, metrics = grade(gold, preds)
    elapsed = [a["ns"] for a in answers]
    latency = stats(elapsed)
    rates = metrics["rates"]
    event = metrics["per_tool"]["add_event"]
    summary.update(arm=binding["arm"], seed=binding["seed"], weights=binding["weights"], run=path.name,
                   model_bytes=binding["model_bytes"], peak_mib=runtime["peak_rss"]/2**20,
                   p50_ms=latency["median"]/1e6, p95_ms=latency["p95"]/1e6,
                   correct_s=len(hits)*1e9/sum(elapsed), emitted=sum(a["emitted"] for a in answers),
                   valid_json_pct=100*rates["json_valid"], eos_pct=100*rates["eos"],
                   tool_pct=100*rates["tool_correct"], events=event["n"], event_pct=100*event["exact"])
    if binding["cohort"] == "val":
        obs = runtime["loss"]
        require(obs["labels"] == response_labels(native_tokenizer(binding["arm"]), gold)
                and obs["n"] == len(gold) and obs["ns"] > 0 and math.isfinite(obs["nats"])
                and obs["nats"] >= 0 and math.isclose(obs["ppl"], math.exp(obs["nats"])),
                "wrong validation loss or tokenizer label count")
        summary.update(val_nats=obs["nats"], val_labels=obs["labels"])
    outputs = {"predictions.jsonl":b"".join(map(encode, preds)),
               "timing.jsonl":b"".join(map(encode, timing)),
               "metrics.json":encode(dict(summary=summary, latency_ns=latency, metrics=metrics))}
    for file, raw in outputs.items():
        if verify:
            require((path / file).read_bytes() == raw, f"rescoring differs for {file}")
        else:
            freeze(path / file, raw)
    if not verify:
        freeze(receipt, encode(dict(binding=binding, files={k:sha(path / k) for k in previous.FILES})))
    return summary, hits, metrics


def _controls(name, gold, warm, copy=False):
    """Recover the verified v5 arm only, retaining its original receipt and timing samples."""
    old_name = _prior_name(name)
    original = v5.BENCH / old_name
    evidence = read(original / "results.json")
    plan = _plan()
    require(evidence["manifest"] == sha(v5.PLAN) and evidence["cohort"] == old_name,
            "wrong historical benchmark")
    scores = {}
    for seed in SEEDS:
        src, _, binding = v5._setup(old_name, "candidate", seed, gold, warm)
        dest = BENCH / name / f"control-{seed}"
        require(binding["weights"] == plan["controls"][str(seed)]
                and binding["tokenizer"] == plan["control_tokenizer"]
                and binding["prompts"] == digest(encode(gold))
                and binding["warmups"] == digest(encode(warm))
                and sha(src / "receipt.json") == evidence["receipts"][src.name],
                "wrong historical v5 weights, inputs or receipt")
        if copy:
            for file in (*previous.FILES, "receipt.json"):
                freeze(dest / file, (src / file).read_bytes())
        require(sha(dest / "receipt.json") == evidence["receipts"][src.name], "changed reused receipt")
        # The old worker's immutable files identify the original v5 arm as candidate.
        # Reconstruct at the original path to preserve its original run name in metrics.
        summary, hits, metrics = previous.reconstruct(src, binding, gold)
        require(summary in evidence["records"] and
                all(sha(dest / f) == h for f,h in read(src / "receipt.json")["files"].items()),
                "mismatched control journal")
        record = dict(summary, arm="control", run=dest.name, reused_from=src.relative_to(RUNS).as_posix())
        if name == "val":
            record["val_labels"] = response_labels(native_tokenizer("control"), gold)
            require(record["val_labels"] == read(dest / "runtime.json")["loss"]["labels"],
                    "wrong control tokenizer label count")
        scores[seed] = record, hits, metrics
    return scores


def results(name):
    gold, warm = cohort_data(name)
    reused = _controls(name, gold, warm) if name in KNOWN else {}
    records, pairs, receipts = [], [], {}
    for seed in SEEDS:
        scored = []
        for arm in ARMS:
            path = BENCH / name / f"{arm}-{seed}"
            if arm == "control" and seed in reused:
                item = reused[seed]
            else:
                _, _, binding = setup(name, arm, seed, gold, warm)
                item = reconstruct(path, binding, gold)
            records.append(item[0])
            scored.append(item)
            receipts[path.name] = sha(path / "receipt.json")
        pair = paired(seed, *scored)
        pair["event_pp"] = scored[1][0]["event_pct"] - scored[0][0]["event_pct"]
        pairs.append(pair)
    output = dict(cohort=name, manifest=sha(PLAN), n=len(gold), records=records,
                  pairs=pairs, receipts=receipts)
    for key in ("exact_pp", "event_pp", "false_pp"):
        output[key] = dist([p[key] for p in pairs])
    summary = BENCH / name / "results.json"
    if summary.exists():
        require(summary.read_bytes() == encode(output), "changed comparison")
    return output


def run(name, verify=False):
    summary = BENCH / name / "results.json"
    if not verify and not summary.exists():
        gold, warm = cohort_data(name)
        if name in KNOWN:
            _controls(name, gold, warm, copy=True)
        for i, seed in enumerate(SEEDS):
            order = ("candidate",) if name in KNOWN else ARMS[::1 if i % 2 == 0 else -1]
            for arm in order:
                if (BENCH / name / f"{arm}-{seed}/receipt.json").exists():
                    continue
                env = dict(os.environ, **dict.fromkeys(previous.THREADS, "1"), PBRAIN_START=str(now()))
                print("Measuring", name, arm, seed, flush=True)
                subprocess.run([sys.executable, "-B", "-m", "pBrain.instruction_bench",
                                "--worker", name, arm, str(seed)], env=env, check=True)
    result = results(name)
    if verify:
        require(summary.exists(), "missing sealed benchmark")
    else:
        freeze(summary, encode(result))
    print(name, {k:result[k]["mean"] for k in ("exact_pp", "event_pp", "false_pp")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--challenge", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        name, arm, seed = args.worker
        worker(name, arm, int(seed))
        return
    with PLAN.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in COHORTS if args.verify else ("challenge",) if args.challenge else KNOWN:
            run(name, verify=args.verify)


if __name__ == "__main__":
    main()

