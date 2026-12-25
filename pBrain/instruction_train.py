"""Three independent instruction fits from one immutable, fully pretrained MQA."""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import random
import subprocess
import sys
import time

import score
from make_data import normalise
from . import event_train, instruction_data as mixture, instruction_holdout as holdout
from . import operation_train as v5, operation_select as v5_choice, recovery_select
from .audit import require
from .common import RUNS, atomic, encode, pressure, read, sha, source
from .confirm import SEEDS
from .data import TOKEN as ORIGINAL, freeze, record
from .instruction_holdout import BASE, CORPUS, CHALLENGE, EXPORT, KNOWN, RESERVATION, TOKEN
from .pipeline import stage

PLAN=BASE/"plan.json"
PARENT=EXPORT/"model.pt"
EXPORT_SHA="5af651b628c531153bb93e66eebdf72e12aa32f2a7b3823ebda4e15347daf7b4"
CONTROL_SHA="f1315daa9220c11a99a4589594b0792f6face8b98262df84253bf838ddf182f5"
BATCH,MICRO=64,16
STEPS=mixture.SIZE//BATCH
PEAK,FLOOR=.00045,.000045
RULE=("Use only final weights. Compare pooled matched counts with v5. Require no loss of validation exact "
      "or calendar matches and no new validation false calls. Across the wording, intent and operations "
      "sets combined, require at least as many exact responses, at least as many exact event creations, "
      "and strictly fewer false calls. Require all nine book-club probes. Freeze the decision before "
      "scoring both arms on the independent 400 requests. Do not tune on this challenge. "
      "Keep the existing v5 preview default.")


def controls():
    require(sha(v5_choice.CHOICE)==CONTROL_SHA, "changed v5 control decision")
    decision=read(v5_choice.CHOICE)
    weights={str(s):sha(v5.BASE/f"seed-{s}/model.pt") for s in SEEDS}
    require(decision["selected"]=="v5" and decision["passed"] and weights==decision["weights"]
            and read(recovery_select.CHOICE)["selected"]=="v5","wrong control exports")
    return weights


def ancestry():
    require(sha(EXPORT/"manifest.json")==EXPORT_SHA, "wrong pretrained export")
    manifest=read(EXPORT/"manifest.json")
    meta=manifest["metadata"]
    status=read(EXPORT.parent/"status.json")
    require(status["status"]=="complete" and status["export"]==EXPORT_SHA
            and meta["targets"]==200_000_000 and meta["step"]==15625 and not meta["disposable"]
            and meta["run_id"]=="mqa-pretrain-v1" and manifest["model"]=="mqa"
            and manifest["files"]["model.pt"]==sha(PARENT)
            and manifest["files"]["tokenizer.json"]==sha(TOKEN), "invalid pretrained parent")
    return manifest


def implementation():
    return dict(architecture=source("mqa"),runner=sha(Path(__file__)),mixture=sha(Path(mixture.__file__)),
                holdout=sha(Path(holdout.__file__)),loop=sha(Path(event_train.__file__)),
                generator=sha(Path(mixture.calendar.__code__.co_filename)),
                tokenizer=sha(TOKEN),torch=version("torch"),tokenizers=version("tokenizers"))


def schedule(seed,records):
    # Shuffle before sorting short windows by length. Shuffle complete batches once more.
    # This limits padding without a curriculum by output length.
    keys=sorted(records)
    rng=random.Random(f"pBrain/200m-sft/order/{seed}")
    rng.shuffle(keys)
    batches=[]
    for start in range(0,len(keys),BATCH*8):
        window=sorted(keys[start:start+BATCH*8],key=lambda k:len(records[k][0]))
        batches.extend(window[i:i+BATCH] for i in range(0,len(window),BATCH))
    rng.shuffle(batches)
    require(all(len(b)==BATCH for b in batches),"incomplete update")
    return dict(batches=batches,labels=[sum(len(records[k][1])-records[k][1].count(-100)
                                            for k in batch) for batch in batches])


def prepare():
    if PLAN.exists():
        for seed in SEEDS:
            identity(seed)
        holdout.reserve(check=True)
        return
    require(not (BASE/"bench").exists(),"untracked benchmark folder")
    parent=ancestry()
    from .pretrain_export import verify_export
    require(verify_export(EXPORT)["passed"] and sha(EXPORT.parent/"final.pt")==parent["metadata"]["checkpoint"],
            "CPU verification or final checkpoint failed")
    weights=controls()
    require(all(v5.verify(s)["weights"]==weights[str(s)] for s in SEEDS),"unverified control")
    reservation=holdout.reserve()
    print("Challenge reserved",reservation,flush=True)
    inputs=mixture.inputs()
    samples=mixture.corpus()
    ntext={normalise(g["prompt"]) for g in samples}
    require(ntext.isdisjoint(mixture.reserved()),"evaluation prompt in training")
    tok=mixture.tokenizer()
    records={g["id"]:record(tok,g) for g in samples}
    require(len(records)==len(samples)==STEPS*BATCH,"wrong batch count")
    freeze(CORPUS,b"".join(map(encode,samples)))
    schedules={}
    for seed in SEEDS:
        path=BASE/f"schedule-{seed}.json"
        freeze(path,encode(schedule(seed,records)))
        schedules[str(seed)]=sha(path)
    plan=dict(experiment=BASE.name,seeds=list(SEEDS),model="mqa",parent=sha(PARENT),
              export=EXPORT_SHA,pretraining=parent["metadata"],controls=weights,
              control_decision=CONTROL_SHA,control_tokenizer=sha(ORIGINAL),tokenizer=sha(TOKEN),
              source=implementation(),training_sources=inputs,corpus=sha(CORPUS),schedules=schedules,
              challenge=sha(CHALLENGE),reservation=sha(RESERVATION),probes=sha(holdout.PROBES),
              cohorts={k:sha(p) for k,p in KNOWN.items()},rule=RULE,batch=BATCH,micro=MICRO,steps=STEPS,
              peak=PEAK,floor=FLOOR,usable=tok.get_vocab_size(),unique_prompts=len(ntext),
              examples=len(samples),kinds=dict(Counter(g["kind"] for g in samples)),
              tools=dict(Counter(g["target"]["tool"] for g in samples)),
              inputs=sum(len(x) for x,y in records.values()),labels=sum(len(y)-y.count(-100) for x,y in records.values()),
              max_length=max(len(x)+1 for x,y in records.values()),
              max_response=max(len(y)-y.count(-100) for x,y in records.values()),
              optimizer="Fresh FP32 AdamW per seed, 5% warmup then cosine, prompt and padding masked")
    freeze(PLAN,encode(plan))
    atomic(BASE/"environment.json",dict(start=time.time(),memory=pressure(),base=read(EXPORT.parent/"identity.json")))
    print("Frozen plan",sha(PLAN),plan["examples"],plan["kinds"],plan["tools"],plan["labels"],
          plan["max_length"],plan["max_response"],flush=True)


def identity(seed):
    require(seed in SEEDS,"unknown instruction seed")
    plan=read(PLAN)
    require(plan["source"]==implementation() and plan["controls"]==controls()
            and plan["parent"]==ancestry()["files"]["model.pt"] and plan["tokenizer"]==sha(TOKEN)
            and plan["corpus"]==sha(CORPUS) and plan["schedules"][str(seed)]==sha(BASE/f"schedule-{seed}.json")
            and plan["challenge"]==sha(CHALLENGE) and plan["reservation"]==sha(RESERVATION)
            and plan["rule"]==RULE and plan["usable"]==4096,"changed instruction setup")
    return dict(model="mqa",experiment=BASE.name,control=plan["parent"],v5=plan["controls"][str(seed)],
                source=plan["source"],seed=seed,batch=BATCH,steps=STEPS,micro=MICRO,
                peak=PEAK,floor=FLOOR,usable=4096,device="mps",debug=False,manifest=sha(PLAN))


def isolated():
    # Reuse the audited step-zero optimizer, checkpoint and export tests without
    # rebinding any prior experiment. 'control' in training.json is its init only.
    spec=spec_from_file_location(f"{__package__}._instruction_worker",event_train.__file__)
    worker=module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.BASE,worker.PLAN,worker.CORPUS=BASE,PLAN,CORPUS
    worker.STEPS,worker.BATCH,worker.MICRO=STEPS,BATCH,MICRO
    worker.PEAK,worker.FLOOR=PEAK,FLOOR
    worker.tokenizer,worker.identity,worker.schedule=mixture.tokenizer,identity,schedule
    worker.control=lambda seed:PARENT
    return worker


runner=isolated()


def verify(seed):
    info=runner.verify(seed)
    plan=read(PLAN)
    require(info["control"]==plan["parent"] and info["weights"] not in {plan["parent"],*plan["controls"].values()}
            and info["parameters"]==10098944 and info["steps"]==STEPS and info["examples"]==mixture.SIZE
            and info["labels"]==plan["labels"] and info["inputs"]==plan["inputs"],"incorrect instruction receipt")
    return info


def run(resume):
    if resume:
        prepare()
    else:
        holdout.reserve(check=True)
        require(mixture.inputs()==read(PLAN)["training_sources"],"training source changed")
    for seed in SEEDS:
        path=BASE/f"seed-{seed}"
        if resume:
            def launch():
                with (path/"train.log").open("a") as log:
                    subprocess.run([sys.executable,"-B","-m","pBrain.instruction_train","--worker",str(seed)],
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
            freeze(path/"identity.json",encode(identity(seed)))
            print("Instruction tuning",seed,flush=True)
            stage(path,"train",runner.FILES,launch,True)
        m=verify(seed)
        print("Verified",seed,m["train_s"],m["loss"],m["weights"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--worker",type=int,choices=SEEDS,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        runner.train(args.worker)
    else:
        BASE.mkdir(exist_ok=True)
        with (BASE/"suite.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.prepare:
                prepare()
            else:
                run(args.resume)

