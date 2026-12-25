"""Fine-tune each selected MQA checkpoint, keeping the v2 control read-only."""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import score
from make_data import normalise
from . import event_data
from .accuracy_check import CHOICE
from .audit import require
from .common import (CONFIG, DATA, REPORT, ROOT, RUNS, atomic, digest, encode,
                     pressure, query, read, sha, source)
from .confirm import SEEDS
from .data import TOKEN, freeze, order, record, rows, tokenizer
from .pipeline import stage

BASE = RUNS / "mqa-calendar-v3"
PLAN = BASE / "plan.json"
CORPUS = BASE / "training.jsonl"
STRESS = CHOICE.parent / "commands.jsonl"
STEPS, BATCH, MICRO = 1024, 64, 8
PEAK, FLOOR = 0.00024, 0.000024
FILES = ["latest.pt", "model.pt", "training.json", "history.jsonl", "probe.pt"]
RULE = ("Use final weights only. Require higher exact at every validation seed, higher pooled "
        "calendar exact on validation and prior stress, no increase in validation false calls, "
        "and higher pooled exact with strictly fewer false calls on prior stress. "
        "Use the new challenge only after selection. No retuning on challenge results.")


def control(seed):
    require(seed in SEEDS, "unknown control")
    return event_data.CONTROL / f"mqa-views-{seed}-mps" / "model.pt"


def controls():
    require(sha(CHOICE) == "e494af390e12887eb7539cd18c45d71838e38eff5766ba3401f419be191f4ca5",
            "changed v2 selection")
    choice = read(CHOICE)
    prior = event_data.CONTROL / "validation-decision.json"
    require(choice["experiment"] == event_data.CONTROL.name and sha(prior) == choice["decision_sha256"]
            and read(prior)["manifest"] == sha(event_data.CONTROL/"plan.json"), "changed control plan")
    for seed in SEEDS:
        p = control(seed)
        require(sha(p) == choice["weights"][str(seed)] == read(p.parent/"training.json")["weights"],
                "wrong v2 weights")
    require(sha(STRESS) == "ab53fc263337be10ae62d2f09277cc2b6a549884cc5a7aa37d00ecd5faf84720",
            "changed prior stress cohort")
    hashes = read(control(17).parent/"identity.json")["inputs"]["hashes"]
    for path in (TOKEN, DATA/"train.jsonl", DATA/"val.jsonl"):
        require(sha(path) == hashes[path.name], "original data changed")
    return choice["weights"]


def implementation():
    return dict(base=source("mqa"), runner=sha(Path(__file__)),
                generator=sha(Path(event_data.__file__)), config=sha(CONFIG),
                torch=version("torch"), tokenizer=sha(TOKEN))


def schedule(seed, records):
    ids = order(records.keys(), seed, 3)
    batches = [ids[i:i+BATCH] for i in range(0, len(ids), BATCH)]
    labels = [sum(len(records[i][1]) - records[i][1].count(-100) for i in batch)
              for batch in batches]
    return dict(batches=batches, labels=labels)


def prepare():
    prior = controls()
    samples = event_data.corpus()
    tok = tokenizer()
    records = {g["id"]: record(tok, g) for g in samples}
    require(len(records) == len(samples) == STEPS*BATCH, "duplicate training ID")
    normalized = {normalise(g["prompt"]) for g in samples}
    for gold in (rows("val"), score.load(STRESS)):
        require(not normalized.intersection(normalise(g["prompt"]) for g in gold),
                "training data overlaps evaluation")
    freeze(CORPUS, b"".join(map(encode, samples)))
    schedules = {}
    for seed in SEEDS:
        batch_file = BASE/f"schedule-{seed}.json"
        freeze(batch_file, encode(schedule(seed, records)))
        schedules[str(seed)] = sha(batch_file)
    plan = dict(experiment=BASE.name, controls=prior, selection=sha(CHOICE), seeds=list(SEEDS),
                model="mqa", source=implementation(), corpus=sha(CORPUS), schedules=schedules,
                train=sha(DATA/"train.jsonl"), validation=sha(DATA/"val.jsonl"), stress=sha(STRESS),
                kinds=dict(Counter(g["kind"] for g in samples)),
                tools=dict(Counter(g["target"]["tool"] for g in samples)),
                steps=STEPS, batch=BATCH, micro=MICRO, peak=PEAK, floor=FLOOR, rule=RULE,
                inputs=sum(len(x) for x,y in records.values()),
                labels=sum(len(y)-y.count(-100) for x,y in records.values()),
                max_length=max(len(x)+1 for x,y in records.values()),
                optimizer="Fresh AdamW, 5% warmup, cosine decay. FP32 MPS. Final weights only.")
    freeze(PLAN, encode(plan))
    env = BASE/"environment.json"
    if not env.exists():
        atomic(env, dict(start=time.time(), hardware=read(REPORT/"doctor.json"),
                         memory=pressure(), power=(query("pmset", "-g", "batt") or "").splitlines()[:1]))
    print("Frozen training plan", sha(PLAN), plan["kinds"], plan["labels"], flush=True)


def identity(seed):
    plan = read(PLAN)
    require(plan["controls"] == controls() and plan["source"] == implementation()
            and plan["corpus"] == sha(CORPUS) and plan["rule"] == RULE
            and plan["schedules"][str(seed)] == sha(BASE/f"schedule-{seed}.json"), "plan mismatch")
    return dict(model="mqa", experiment=BASE.name, control=plan["controls"][str(seed)],
                source=plan["source"], seed=seed, batch=BATCH, steps=STEPS, micro=MICRO,
                peak=PEAK, floor=FLOOR, usable=tokenizer().get_vocab_size(),
                device="mps", debug=False, manifest=sha(PLAN))


def train(seed):
    import torch
    from .stack import build
    from .train import load, lr, optimizer, rng, run_steps, save, seed_all

    start = time.perf_counter()
    path = BASE/f"seed-{seed}"
    info = identity(seed)
    require(read(path/"identity.json") == info, "wrong worker identity")
    require(torch.backends.mps.is_available() and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0",
            "native MPS required")
    tok = tokenizer()
    records = {g["id"]: record(tok,g) for g in score.load(CORPUS)}
    steps = read(BASE/f"schedule-{seed}.json")
    require(schedule(seed, records) == steps, "batch order mismatch")
    latest = path/"latest.pt"
    if not latest.exists():
        seed_all(seed)
        model = build("mqa")
        model.load_state_dict(load(control(seed)), strict=True)
        model.to("mps")
        opt = optimizer(model)
        # A step-zero checkpoint reuses the audited training loop and its resume semantics.
        save(latest, dict(identity=info, step=0, next=0, model=model.state_dict(),
                          optimizer=opt.state_dict(), rng=rng("mps"), logs=[], elapsed_s=0.0,
                          schedule=dict(total=STEPS, lr=0.0, step=0)))
        del opt, model
    model, logs, _ = run_steps(path, info, records, steps["batches"], steps["labels"], MICRO, resume=True)
    ck = load(latest)
    require(ck["identity"] == info and ck["step"] == len(logs) == STEPS and
            ck["next"] == STEPS*BATCH and ck["logs"] == logs, "incomplete training")
    for i,(obs,ids,n) in enumerate(zip(logs,steps["batches"],steps["labels"],strict=True),1):
        require((obs["step"],obs["lr"],obs["order"],obs["labels"],obs["micro"]) ==
                (i,lr(i,STEPS,PEAK,FLOOR),digest(encode(ids)),n,MICRO)
                and math.isfinite(obs["loss"]) and math.isfinite(obs["norm"]), "bad step")
    save(path/"model.pt", ck["model"])
    cpu = build("mqa").eval()
    cpu.load_state_dict(load(path/"model.pt"), strict=True)
    probe = torch.tensor([records[steps["batches"][0][0]][0][:10]])
    with torch.inference_mode():
        full = cpu(probe)[:,-1]
        cached,_ = cpu.prefill(probe)
        gpu = model.eval()(probe.to("mps"))[:,-1].cpu()
        torch.testing.assert_close(full,cached,atol=1e-5,rtol=1e-4)
        torch.testing.assert_close(full,gpu,atol=2e-4,rtol=1e-3)
        save(path/"probe.pt",dict(ids=probe,logits=gpu))
    atomic(path/"history.jsonl",b"".join(map(encode,logs)))
    result = dict(seed=seed,manifest=sha(PLAN),control=info["control"],weights=sha(path/"model.pt"),
                  checkpoint=sha(latest),examples=ck["next"],steps=STEPS,train_s=ck["elapsed_s"],
                  worker_s=time.perf_counter()-start,loss=logs[-1]["loss"],memory=pressure(),
                  inputs=sum(r["inputs"] for r in logs),labels=sum(r["labels"] for r in logs),
                  parameters=sum(p.numel() for p in cpu.parameters()),
                  cache_error=(full-cached).abs().max().item(),export_error=(full-gpu).abs().max().item())
    require(result["weights"] != result["control"] and result["parameters"] == 10098944
            and all(result[k] == read(PLAN)[k] for k in ("inputs","labels")), "invalid export")
    atomic(path/"training.json",result)


def verify(seed):
    path = BASE/f"seed-{seed}"
    stamp = read(path/"train.receipt.json")
    meta = read(path/"training.json")
    require(read(path/"identity.json")==identity(seed) and stamp["status"]=="passed"
            and stamp["files"]=={f:sha(path/f) for f in FILES}
            and meta["weights"]==sha(path/"model.pt") and meta["manifest"]==sha(PLAN)
            and meta["control"]==sha(control(seed)) and meta["checkpoint"]==sha(path/"latest.pt"),
            "changed training receipt")
    return meta


def run(verify_only):
    if not verify_only:
        prepare()
    for seed in SEEDS:
        path = BASE/f"seed-{seed}"
        def launch():
            with (path/"train.log").open("a") as log:
                subprocess.run([sys.executable,"-B","-m","pBrain.event_train","--worker",str(seed)],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        if not verify_only:
            freeze(path/"identity.json",encode(identity(seed)))
            print("Fine-tuning from v2 seed",seed,flush=True)
            stage(path,"train",FILES,launch,True)
        result = verify(seed)
        print("Verified",seed,result["train_s"],result["weights"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--worker",type=int,choices=SEEDS,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        train(args.worker)
    else:
        BASE.mkdir(exist_ok=True,parents=True)
        with (BASE/"suite.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.verify)

