"""MQA accuracy experiment. Preserve the frozen control and its evaluation code."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import score
from make_data import normalise
from . import variation
from .audit import require
from .bench import validation
from .common import DATA, REPORT, RUNS, atomic, digest, encode, pressure, query, read, rss, sha
from .confirm import SEEDS, SELECTION, identity, receipt, run_id, stage_files, verify_plan, verify_selection
from .confirm_eval import requests
from .data import freeze, record, rows, tokenizer
from .lineage import SELECTION_SHA
from .pipeline import stage

VERSION = "mqa-accuracy-v1"
BASE = RUNS / VERSION
PLAN = BASE / "plan.json"
STAGES = ("train", "loss", "val")


def candidate(seed):
    require(seed in SEEDS, "unknown seed")
    return BASE / f"mqa-views-{seed}-mps"


def control(seed):
    return RUNS / run_id("mqa", seed)


def sources():
    return {p.name: sha(p) for p in (Path(__file__), Path(variation.__file__))}


def verify_control():
    require(sha(SELECTION) == SELECTION_SHA, "changed control receipt")
    frozen = verify_selection(verify_plan())
    require(frozen["decision"]["overall"]["selected"] == "mqa", "unexpected control")
    return {str(s): frozen["runs"][control(s).name]["checkpoint"] for s in SEEDS}


def prepare():
    controls = verify_control()
    train = rows("train")
    references = {normalise(g["prompt"]) for g in rows("val")}
    tok = tokenizer()
    original = {g["id"]: record(tok, g) for g in train}
    views = []
    for epoch in range(3):
        records, prompts, fingerprint = variation.view(train, epoch)
        require(not references.intersection(map(normalise, prompts.values())),
                "training variation overlaps validation")
        for g in train:
            uid = g["id"]
            expected = original[uid][1]
            labels = records[uid][1]
            require([i for i in labels if i != -100] == [i for i in expected if i != -100],
                    "training response changed")
        freeze(BASE / f"prompts-{epoch}.json", encode(prompts))
        views.append(dict(sha256=fingerprint, count=len(records),
                          altered=sum(prompts[r["id"]] != r["prompt"] for r in train),
                          inputs=sum(len(x) for x,y in records.values()),
                          max_length=max(len(x)+1 for x,y in records.values())))
    plan = dict(experiment=VERSION, model="mqa", source=sources(), selection=SELECTION_SHA,
                controls=controls, seeds=list(SEEDS), views=views, steps=1125,
                rule="Higher mean validation exact, positive gain at each seed and no higher pooled false-call count",
                evaluation="Final weights only, FP32 CPU, greedy 64-token limit including EOS")
    freeze(PLAN, encode(plan))
    if not (BASE/"environment.json").exists():
        atomic(BASE/"environment.json",dict(time=time.time(),memory=pressure(),
               power=(query("pmset","-g","batt") or "unknown").splitlines()[0],
               hardware=read(REPORT/"doctor.json")))
    print("Training views verified", views, flush=True)


def trial(seed):
    plan = read(PLAN)
    require(plan["source"] == sources() and plan["selection"] == sha(SELECTION) == SELECTION_SHA
            and plan["experiment"] == VERSION and plan["seeds"] == list(SEEDS), "plan changed")
    info = identity(verify_plan(), "mqa", seed)
    info.update(experiment=VERSION, run=candidate(seed).name, manifest=sha(PLAN),
                source=digest(encode([info["source"], sources()])))
    return info


def train(path, info):
    import torch
    from .stack import build
    from .train import load, run_steps, save

    require(torch.backends.mps.is_available() and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]=="0",
            "MPS required")
    tok = tokenizer()
    data = rows("train")
    batches, counts = [], []
    for i in range(3):
        stem = f"{info['seed']}-{i}"
        batch = read(DATA / f"{stem}-batches.json")
        labels = read(DATA / f"{stem}-labels.json")
        require(len(batch)==len(labels)==375 and sum(labels)==411343, "batch schedule")
        batches.extend(batch)
        counts.extend(labels)
    latest = path / "latest.pt"
    done = 0
    if latest.exists():
        ck = load(latest)
        require(ck["identity"] == info and ck["step"]*64 == ck["next"], "wrong resume")
        done = ck["step"]
        if done in (375,750,1125) and not (path/f"epoch-{done//375}.json").exists():
            atomic(path/f"epoch-{done//375}.json", dict(step=done,sha256=sha(latest),elapsed_s=ck["elapsed_s"]))
        del ck
    for i, stop in enumerate((375,750,1125)):
        if done >= stop:
            continue
        file = BASE / f"prompts-{i}.json"
        require(sha(file)==read(PLAN)["views"][i]["sha256"], "prompt data changed")
        prompts = read(file)
        records = {g["id"]:record(tok,dict(g,prompt=prompts[g["id"]])) for g in data}
        model, log, elapsed = run_steps(path,info,records,batches,counts,8,stop=stop,resume=True)
        require(len(log)==stop, "epoch incomplete")
        atomic(path/f"epoch-{i+1}.json",dict(step=stop,sha256=sha(latest),elapsed_s=elapsed))
        del model, log, records
    ck=load(latest)
    require(ck["identity"] == info and ck["step"]==1125 and ck["next"]==72000, "wrong checkpoint")
    logs=ck["logs"]
    require(sum(r["inputs"] for r in logs)==sum(v["inputs"] for v in read(PLAN)["views"]),
            "input count mismatch")
    shutil.copyfile(latest,path/"final.tmp")
    (path/"final.tmp").replace(path/"final.pt")
    save(path/"model.pt",ck["model"])
    model=build("mqa").eval()
    weights=load(path/"model.pt")
    torch.testing.assert_close(weights,ck["model"],rtol=0,atol=0)
    model.load_state_dict(weights)
    with torch.inference_mode():
        ids=torch.tensor([record(tok,data[0])[0][:10]])
        z=model(ids)[:,-1]
        cached,_=model.prefill(ids)
        torch.testing.assert_close(cached,z,atol=1e-5,rtol=1e-4)
        ref=model.to("mps")(ids.to("mps"))[:,-1].cpu()
        torch.testing.assert_close(z,ref,atol=2e-4,rtol=1e-3)
        save(path/"probe.pt",{"ids":ids,"logits":ref})
    atomic(path/"history.jsonl",b"".join(map(encode,logs)))
    atomic(path/"training.json",dict(steps=len(logs),examples=ck["next"],labels=sum(counts),
           inputs=sum(r["inputs"] for r in logs), checkpoint=sha(path/"final.pt"),weights=sha(path/"model.pt"),
           train_s=read(path/"epoch-3.json")["elapsed_s"],memory=pressure(),
           cache_error=(cached-z).abs().max().item(),export_error=(ref-z).abs().max().item()))


def evaluate(path,info,kind):
    import torch
    from .stack import build
    from .train import load

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tr=read(path/"training.json")
    require(sha(path/"model.pt")==tr["weights"],"changed weights")
    tick=time.perf_counter_ns()
    model=build("mqa").eval()
    model.load_state_dict(load(path/"model.pt"))
    ready=time.perf_counter_ns()
    binding=dict(run=path.name,checkpoint=tr["checkpoint"],manifest=sha(PLAN),
                 split_hash=info["inputs"]["hashes"]["val.jsonl"])
    with torch.inference_mode():
        result=validation(model) if kind=="loss" else requests(model,path,info,"val",binding)
    meta=dict(**binding,model="mqa",seed=info["seed"],experiment=VERSION,profile="confirm",
              device="cpu",trained_on="mps",kind=kind,precision="float32",torch=str(torch.__version__),
              source=info["source"],weights=tr["weights"],threads=torch.get_num_threads(),
              interop=torch.get_num_interop_threads(),parameters=sum(p.numel() for p in model.parameters()),
              data=info["inputs"],peak_rss=rss(),samples=1000,load_ns=ready-tick,
              startup_ns=ready-int(os.environ["PBRAIN_START"]),wall_ns=time.perf_counter_ns()-ready)
    atomic(path/f"{kind}-1-0.json",dict(meta=meta,**result))


def worker(seed,kind):
    info=trial(seed)
    path=candidate(seed)
    require(kind in STAGES and read(path/"identity.json")==info, "unexpected stage or identity")
    if kind=="train":
        train(path,info)
    else:
        evaluate(path,info,kind)


def execute(seed,kind):
    path=candidate(seed)
    key, files=stage_files(kind)
    def launch():
        env=dict(os.environ)
        if kind!="train":
            for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
                env[var]="1"
        env["PBRAIN_START"]=str(time.perf_counter_ns())
        with (path/(key+".log")).open("a") as log:
            subprocess.run([sys.executable,"-m","pBrain.accuracy","--worker",str(seed),kind],
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    stage(path,key,files,launch,True)
    return receipt(path,kind)


def run():
    prepare()
    for seed in SEEDS:
        path=candidate(seed)
        print(path.name,flush=True)
        freeze(path/"identity.json",encode(trial(seed)))
        stamps={kind:execute(seed,kind) for kind in STAGES}
        freeze(path/"status.json",encode(dict(stages=stamps,run=path.name,status="passed",
               identity=sha(path/"identity.json"),checkpoint=sha(path/"final.pt"))))
    require(read(PLAN)["controls"]==verify_control(),"control changed")
    print("All three runs verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--resume",action="store_true")
    group.add_argument("--worker",nargs=2,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        worker(int(args.worker[0]),args.worker[1])
    else:
        BASE.mkdir(parents=True,exist_ok=True)
        with (BASE/"suite.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
