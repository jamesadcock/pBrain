"""Durable full-run orchestration. A pilot never enters the start/resume path."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from time import perf_counter

import torch
from tokenizers import Tokenizer

from . import pretrain_runtime as rt, pretrain_data as data, pretrain_engine as engine
from .common import ROOT, atomic, digest, encode, read, sha
from .data import freeze
from .pretrain_data import check

RUN = rt.RUN
STOP = RUN/"STOP"


def identity():
    return dict(rt.fingerprint(),controller=sha(Path(__file__)),pilot=sha(rt.PILOT/"result.json"))


def checked_setup():
    check(not rt.active(rt.PILOT),"the pilot is active")
    data.verify()
    rt.pilot_receipt()
    config=identity()
    if (RUN/"identity.json").is_file():
        check(read(RUN/"identity.json")==config, "incompatible run, refusing to reset")
    elif any((RUN/name).exists() for name in ("latest.json","rolling-0.pt","rolling-1.pt","final.pt","events.jsonl")):
        raise ValueError("existing run has no identity, refusing to reset")
    return config


def status(folder):
    path=folder/"status.json"
    result=read(path) if path.is_file() else dict(status="not-started",run=folder.name,step=0,targets=0)
    result["active"]=rt.active(folder)
    if (folder/"latest.json").exists():
        result["recovery_step"]=read(folder/"latest.json")["step"]
    if not result["active"] and result["status"] in ("training","starting","evaluating","exporting"):
        result["status"]="interrupted"
    return result


def current_state():
    return dict(step=0,train_s=0.0,validations=[],best=None,best_step=None,
                pressure=[],micro_history=[],last=None)


def validate_and_save(folder,config,model,opt,state,streams,tok,micro):
    n=state["step"]
    rt.progress(folder,"evaluating",n)
    row=rt.validate(model,streams,tok,n,micro)
    value=row["metrics"]["weighted"]["loss"]
    check(math.isfinite(value),"non-finite validation loss")
    if state["best"] is not None and value>state["best"]+3.0:
        raise RuntimeError("validation loss rose by over three nats, keep previous recovery point")
    state["validations"].append(row)
    if state["best"] is None or value<state["best"]:
        state.update(best=value,best_step=n)
    rt.event(folder,"validation",**row)
    rt.checkpoint(folder,config,model,opt,state)
    return row


def ensure_ready(folder,config,model,opt,state,streams,tok,micro):
    # On recovery, finish any validation pending when a signal or a fault occurred.
    n=state["step"]
    if n in rt.EVAL_STEPS and (not state["validations"] or state["validations"][-1]["step"]!=n):
        return validate_and_save(folder,config,model,opt,state,streams,tok,micro)


def stop_requested():
    return STOP.exists()


def loop(folder,config,model,opt,state,streams,tok,micro,stop):
    """Commit completed updates only. Recompute any work after the last durable checkpoint."""
    ensure_ready(folder,config,model,opt,state,streams,tok,micro)
    begin=perf_counter()
    initial=state["step"]
    interval=[]
    while state["step"]<engine.STEPS:
        if stop():
            n=state["step"]
            if read(folder/"latest.json")["step"]!=n:
                rt.checkpoint(folder,config,model,opt,state)
            rt.event(folder,"stopped",step=n,targets=n*engine.TARGETS)
            rt.progress(folder,"stopped",n,checkpoint=read(folder/"latest.json"))
            return False
        n=state["step"]+1
        try:
            row=rt.training_step(model,opt,streams,n,micro)
        except (RuntimeError,FloatingPointError) as exc:
            # Non-finite loss/norm is detected before AdamW mutates the weights.
            # A backend error may occur during AdamW. Keep the prior verified slot then.
            if "non-finite" in str(exc).lower() and read(folder/"latest.json")["step"]!=state["step"]:
                rt.checkpoint(folder,config,model,opt,state)
            raise
        state.update(step=n,train_s=state["train_s"]+row["seconds"],last=row)
        interval.append(row)
        if len(interval)>=3 and all(x["loss"]>12.0 for x in interval[-3:]):
            raise RuntimeError("three consecutive losses above 12 nats, keep previous recovery point")
        if n%25==0 or n in rt.MILESTONES:
            try:
                snapshot=rt.guard(state["pressure"])
            except RuntimeError:
                if n not in rt.EVAL_STEPS:
                    rt.checkpoint(folder,config,model,opt,state)
                raise
            rate=len(interval)*engine.TARGETS/sum(x["seconds"] for x in interval)
            eta=(engine.STEPS-n)*(perf_counter()-begin)/(n-initial)
            stats=dict(step=n,targets=n*engine.TARGETS,progress=n/engine.STEPS,
                       sources=data.cursors(n),loss=sum(x["loss"] for x in interval)/len(interval),
                       grad_norm=row["grad_norm"],lr=row["lr"],throughput=rate,eta_s=eta,
                       micro=micro,metal_live=row["metal_live"],metal_driver=row["metal_driver"],
                       memory=snapshot,train_s=state["train_s"])
            rt.event(folder,"training",**stats)
            rt.progress(folder,"training",n,throughput=rate,loss=stats["loss"],eta_s=eta,micro=micro)
            interval.clear()
        if n in rt.EVAL_STEPS:
            validate_and_save(folder,config,model,opt,state,streams,tok,micro)
            rt.progress(folder,"training",n,best=state["best"],best_step=state["best_step"])
        elif n%250==0:
            rt.checkpoint(folder,config,model,opt,state)
    return True


def finish(folder,config,model,state):
    check(state["step"]==engine.STEPS and {r["step"] for r in state["validations"]}==rt.EVAL_STEPS,
          "pretraining is incomplete")
    for name in ["best","final",*(f"milestone-{n}" for n in rt.MILESTONES.values())]:
        m=read(folder/f"{name}.json")
        check(m["identity"]==digest(encode(config)) and sha(folder/f"{name}.pt")==m["sha256"],
              f"missing or damaged {name}")
    rt.progress(folder,"exporting",engine.STEPS)
    receipt=rt.bundle.export(model,data.TOKEN,folder/"export",dict(
        run_id=folder.name,step=engine.STEPS,targets=engine.STEPS*engine.TARGETS,manifest=config["data"],
        checkpoint=sha(folder/"final.pt"),profile=config["config"],disposable=False))
    check(receipt["passed"],"export failed")
    summary=dict(best=state["best"],best_step=state["best_step"],final=state["validations"][-1],
                 train_s=state["train_s"],sources=data.cursors(engine.STEPS),verification=receipt)
    atomic(folder/"summary.json",summary)
    rt.event(folder,"complete",**summary)
    rt.progress(folder,"complete",engine.STEPS,best=state["best"],best_step=state["best_step"],
                final=summary["final"]["metrics"]["weighted"],export=receipt["manifest_sha256"])


def worker(micro):
    stopping=False
    def request_stop(*_):
        nonlocal stopping
        stopping=True
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(sig,request_stop)
    try:
        config=checked_setup()
        env=rt.system_info()
        freeze(RUN/"identity.json",encode(config))
        streams=data.Shards()
        tok=Tokenizer.from_file(str(data.TOKEN))
        model,opt=engine.make_model("mps")
        if (RUN/"latest.json").exists():
            state=rt.recover(RUN,config,model,opt,repair=True)
        else:
            check(not any(RUN.glob("rolling-*.pt")) and not (RUN/"events.jsonl").exists(),
                  "missing recovery pointer, refusing to restart")
            state=current_state()
            rt.checkpoint(RUN,config,model,opt,state)
        state["micro_history"].append(dict(step=state["step"],micro=micro))
        rt.event(RUN,"launch",step=state["step"],micro=micro,environment=env)
        rt.progress(RUN,"training",state["step"],micro=micro)
        if loop(RUN,config,model,opt,state,streams,tok,micro,lambda:stopping or stop_requested()):
            finish(RUN,config,model,state)
    except BaseException as exc:
        n=read(RUN/"latest.json")["step"] if (RUN/"latest.json").exists() else 0
        rt.progress(RUN,"failed",n,error=repr(exc))
        rt.event(RUN,"failed",recovery_step=n,error=repr(exc))
        raise

def launch(micro,foreground,resume):
    with rt.exclusive(RUN) as lock:
        config=checked_setup()
        if resume:
            check((RUN/"latest.json").exists(),"no recovery point, use start for a new run")
        if (RUN/"latest.json").exists():
            m=read(RUN/"latest.json")
            check(m["identity"]==digest(encode(config)) and sha(RUN/m["path"])==m["sha256"],
                  "incompatible or corrupted last checkpoint")
        if status_file_complete():
            rt.bundle.verify_export(RUN/"export")
            print("Already complete and verified", RUN/"export")
            return
        rt.system_info()
        STOP.unlink(missing_ok=True)
        if foreground:
            worker(micro)
            return
        # Keep the same open file description in the child. The lock covers startup too.
        with (RUN/"console.log").open("ab") as log:
            process=subprocess.Popen([sys.executable,"-B","-m","pBrain.pretrain_run",str(lock.fileno()),str(micro)],
                                     cwd=ROOT,pass_fds=(lock.fileno(),),start_new_session=True,
                                     stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        print(f"Started {RUN.name} PID {process.pid}. Log {RUN/'console.log'}")


def status_file_complete():
    path=RUN/"status.json"
    return path.exists() and read(path).get("status")=="complete"


def evaluate(folder,which):
    with rt.exclusive(folder):
        data.verify()
        rt.system_info()
        config=rt.fingerprint() if folder==rt.PILOT else identity()
        model,opt=engine.make_model("mps")
        state=rt.recover(folder,config,model,opt,which)
        micro=state["micro"] if folder==rt.PILOT else state["micro_history"][-1]["micro"] if state["micro_history"] else 10
        row=rt.validate(model,data.Shards(),Tokenizer.from_file(str(data.TOKEN)),state["step"],micro)
        print(json.dumps(row,indent=2,ensure_ascii=False))


def dispatch(args):
    if args.command=="status":
        print(json.dumps([status(f) for f in (rt.PILOT,RUN)],indent=2))
    elif args.command=="stop":
        check(rt.active(RUN),"no active full run")
        atomic(STOP,dict(requested=time.time()))
        print("Stop requested at the next completed update")
    elif args.command=="evaluate":
        folder=rt.PILOT if args.pilot else RUN
        check((folder/(args.checkpoint+".json")).exists(),"checkpoint is not available")
        evaluate(folder,args.checkpoint)
    elif args.command in ("start","resume"):
        launch(args.microbatch,args.foreground,args.command=="resume")
    else:
        raise ValueError("unknown command")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Internal worker with inherited lock")
    parser.add_argument("lock_fd",type=int)
    parser.add_argument("micro",type=int,choices=engine.MICROS)
    args=parser.parse_args()
    check(os.path.samestat(os.fstat(args.lock_fd),(RUN/"worker.lock").stat()),"missing inherited worker lock")
    fcntl.flock(args.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    worker(args.micro)

