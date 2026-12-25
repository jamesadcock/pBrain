"""Local MPS runtime shared by the disposable pilot and the 200M-target job."""
from contextlib import contextmanager
import fcntl
import importlib.metadata as md
import math
import os
from pathlib import Path
import platform
import re
import signal
import statistics
import sys
import time
from time import perf_counter

import torch
from tokenizers import Tokenizer

from .common import (ROOT, RUNS, atomic, digest, encode, pressure, query, read, rss, sha, source)
from .data import freeze
from . import pretrain_data as data, pretrain_engine as engine, pretrain_export as bundle
from .pretrain_data import check
from .train import load, save, rng, restore_rng

RUN = RUNS/"mqa-pretrain-v1"
PILOT = RUNS/"mqa-pretrain-v1-pilot"
MILESTONES = {3907:50_009_600, 7813:100_006_400, 15625:200_000_000}
EVAL_STEPS = {0, *range(500,engine.STEPS+1,500), *MILESTONES}


def fingerprint():
    cfg=read(data.PROFILE)
    check(cfg["id"]==RUN.name and cfg["seed"]==17 and cfg["blocks"]==data.BLOCKS
          and cfg["updates"]==engine.STEPS and cfg["milestones"]==list(MILESTONES.values())
          and cfg["validation_blocks"]*256==data.VALID and cfg["warmup"]==engine.WARMUP
          and cfg["pilot"]==dict(warmup=10,measured=50), "wrong training profile")
    return dict(profile=cfg,config=sha(data.PROFILE),architecture=source("mqa"),
                implementation={Path(m.__file__).name:sha(Path(m.__file__))
                                for m in (data,engine,bundle,sys.modules[__name__])},
                data=sha(data.MANIFEST),tokenizer=sha(data.TOKEN),
                python=platform.python_version(),library={k:md.version(k) for k in ("torch","numpy","tokenizers")})


def system_info():
    info=dict(platform=platform.platform(),macos=platform.mac_ver()[0],build=query("sw_vers","-buildVersion"),
              architecture=platform.machine(),translated=query("sysctl","-in","sysctl.proc_translated") or "0",
              ram=int(query("sysctl","-n","hw.memsize") or 0),chip=query("sysctl","-n","machdep.cpu.brand_string"),
              runtime=platform.python_version(),venv=sys.prefix!=sys.base_prefix,
              packages={k:md.version(k) for k in ("torch","numpy","tokenizers","pyarrow","pytest")},
              mps=torch.backends.mps.is_available(),built=torch.backends.mps.is_built(),
              fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
              threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
              power=(query("pmset","-g","batt") or "").splitlines()[:1],
              power_mode=[x.strip() for x in (query("pmset","-g") or "").splitlines() if "powermode" in x],
              thermal=query("pmset","-g","therm"),**pressure())
    check(info["architecture"]=="arm64" and info["translated"]!="1" and info["venv"] and info["macos"]
          and info["mps"] and info["built"] and info["fallback"]=="0","native arm64 MPS environment required")
    check(float(os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO","1"))>0, "allocator safeguard disabled")
    check(info["free_disk"]>4*2**30 and info["pressure"]=="1","insufficient free disk or elevated memory pressure")
    return info


def samples():
    return dict(metal_live=torch.mps.current_allocated_memory(),
                metal_driver=torch.mps.driver_allocated_memory(),peak_rss=rss())


def guard(history):
    point=pressure()
    match=re.search(r"used\s*=\s*([\d.]+)M",point["swap"] or "")
    point["swap_mib"]=float(match[1]) if match else None
    history.append(point)
    if point["free_disk"]<2*2**30 or point["pressure"] not in ("1","2"):
        raise RuntimeError("critical memory pressure, unknown pressure or low disk space")
    if len(history)>=2 and all(p["pressure"]!="1" for p in history[-2:]):
        raise RuntimeError("sustained memory pressure")
    levels=[p["swap_mib"] for p in history[-3:]]
    if len(levels)==3 and None not in levels and levels[0]<levels[1]<levels[2] and levels[2]-levels[0]>256:
        raise RuntimeError("sustained rise in swap use")
    return point


@contextmanager
def exclusive(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"worker.lock").open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"active worker in {folder.name}") from exc
        yield f


def active(folder):
    if not (folder/"worker.lock").exists():
        return False
    try:
        with exclusive(folder):
            return False
    except RuntimeError:
        return True


def event(folder, kind, **fields):
    row=dict(time=time.time(),event=kind,**fields)
    with (folder/"events.jsonl").open("ab") as f:
        f.write(encode(row))
        f.flush()
        os.fsync(f.fileno())
    print(encode(row).decode().strip(),flush=True)


def progress(folder, state, step, **fields):
    atomic(folder/"status.json",dict(status=state,run=folder.name,pid=os.getpid(),time=time.time(),
                                    step=step,targets=step*engine.TARGETS,sources=data.cursors(step),**fields))


def position(step):
    return dict(step=step,targets=step*engine.TARGETS,cursors=data.cursors(step),
                shuffle=dict(seed=17,next_step=step+1,order=data.permutation(step+1)),
                schedule=dict(step=step,total=engine.STEPS,lr=engine.learning_rate(step) if step else 0.0))


def checkpoint(folder,identity,model,opt,state):
    """Alternate files and atomically move the verified pointer after the file is durable."""
    pointer=folder/"latest.json"
    slot=1-read(pointer)["slot"] if pointer.exists() else 0
    path=folder/f"rolling-{slot}.pt"
    step=state["step"]
    device=next(model.parameters()).device.type
    save(path,dict(identity=identity,model=model.state_dict(),optimizer=opt.state_dict(),
                   rng=rng(device),state=state,**position(step)))
    with path.open("rb") as f:
        os.fsync(f.fileno())
    meta=dict(slot=slot,path=path.name,step=step,sha256=sha(path),identity=digest(encode(identity)))
    atomic(pointer,meta)
    publish(folder,state,meta)
    return meta


def publish(folder,state,meta):
    """Keep independent links when a rolling slot is replaced on the next save."""
    step=state["step"]
    src=folder/meta["path"]
    names=[]
    if state.get("best_step")==step:
        names.append("best")
    if step in MILESTONES:
        names.append(f"milestone-{MILESTONES[step]}")
    if step==engine.STEPS:
        names.append("final")
    for name in names:
        path=folder/(name+".pt")
        if name.startswith("milestone-") and path.exists():
            check(sha(path)==meta["sha256"],"immutable milestone conflict")
        elif not path.exists() or not os.path.samefile(src,path):
            tmp=folder/f"{name}.{time.time_ns()}.tmp"
            os.link(src,tmp)
            tmp.replace(path)
        atomic(folder/(name+".json"),dict(meta,path=path.name))


def recover(folder,identity,model,opt,which="latest",repair=False):
    meta=read(folder/(which+".json"))
    check(meta["identity"]==digest(encode(identity)),"incompatible resume")
    path=folder/meta["path"]
    check(path.parent==folder and sha(path)==meta["sha256"],"checkpoint hash mismatch")
    ck=load(path)
    n=meta["step"]
    check(0<=n<=engine.STEPS and ck["identity"]==identity and ck["state"]["step"]==n
          and all(ck[k]==v for k,v in position(n).items()),"checkpoint progress mismatch")
    model.load_state_dict(ck["model"],strict=True)
    opt.load_state_dict(ck["optimizer"])
    check(all(group["lr"]==ck["schedule"]["lr"] for group in opt.param_groups),"optimizer LR mismatch")
    restore_rng(ck["rng"])
    if repair and which=="latest":
        publish(folder,ck["state"],meta)
    return ck["state"]


def validate(model,streams,tok,step,micro):
    torch.mps.synchronize()
    begin=perf_counter()
    result=engine.evaluate(model,streams.validation,micro)
    torch.mps.synchronize()
    scored=perf_counter()
    texts={p:bundle.generate(model,tok,p,24) for p in read(data.PROFILE)["prompts"]}
    torch.mps.synchronize()
    return dict(step=step,targets=step*engine.TARGETS,metrics=result,completions=texts,
                eval_s=scored-begin,generation_s=perf_counter()-scored)


def training_step(model,opt,streams,step,micro):
    torch.mps.synchronize()
    start=perf_counter()
    record=engine.update(model,opt,streams.batch(step),step,micro)
    torch.mps.synchronize()
    seconds=perf_counter()-start
    return dict(step=step,seconds=seconds,**record,**samples())


def recovery_probe(folder,identity,streams,micro):
    """Compare the second real update with and without a checkpoint round trip."""
    model,opt=engine.make_model("mps")
    row=training_step(model,opt,streams,1,micro)
    checkpoint(folder,identity,model,opt,dict(step=1))
    ref=training_step(model,opt,streams,2,micro)
    weights={k:v.detach().cpu() for k,v in model.state_dict().items()}
    del model,opt
    model,opt=engine.make_model("mps")
    recovered=recover(folder,identity,model,opt)
    check(recovered["step"]==1, "probe recovery cursor")
    replay=training_step(model,opt,streams,2,micro)
    difference=max((weights[k]-v.detach().cpu()).abs().max().item() for k,v in model.state_dict().items())
    check(difference<2e-5 and abs(replay["loss"]-ref["loss"])<1e-4,"MPS recovery diverged")
    return dict(first=row,uninterrupted=ref,resumed=replay,max_abs_weight_error=difference,
                loss_delta=abs(replay["loss"]-ref["loss"]),passed=True)

def pilot_receipt():
    result=read(PILOT/"result.json")
    check(result["identity"]==fingerprint() and result["passed"] and result["timed_targets"]==640000
          and result["steps"]==60 and result["recovery"]["passed"],"incompatible or failed pilot")
    for f,h in result["files"].items():
        check(sha(PILOT/f)==h,f"changed pilot evidence {f}")
    return result


def pilot(micro=10):
    with exclusive(PILOT):
        check(not active(RUN), "do not benchmark during full training")
        data.verify()
        identity=fingerprint()
        if (PILOT/"result.json").exists():
            print("Verified existing pilot",pilot_receipt()["throughput"])
            return
        freeze(PILOT/"identity.json",encode(identity))
        info=system_info()
        atomic(PILOT/"environment.json",info)
        progress(PILOT,"starting",0,micro=micro)
        try:
            measure(identity,micro)
        except BaseException as exc:
            progress(PILOT,"failed",read(PILOT/"status.json")["step"],error=repr(exc))
            raise


def measure(identity,micro):
    start=perf_counter()
    probe=read(PILOT/"probe/result.json")
    check(probe["identity"]==identity and probe["passed"] and probe["micro"]==micro,"run the recovery probe")
    streams=data.Shards()
    tok=Tokenizer.from_file(str(data.TOKEN))
    model,opt=engine.make_model("mps")
    history=[]
    guard(history)
    before=validate(model,streams,tok,0,micro)
    event(PILOT,"initial",**before)
    progress(PILOT,"warmup",0)
    warm_start=perf_counter()
    warm=[training_step(model,opt,streams,i,micro) for i in range(1,11)]
    warm_seconds=perf_counter()-warm_start
    guard(history)
    progress(PILOT,"timing",10)
    rows=[]
    torch.mps.synchronize()
    t0=perf_counter()
    for step in range(11,61):
        row=training_step(model,opt,streams,step,micro)
        rows.append(row)
        if step%10==0:
            guard(history)
        if step in (25,50):
            rate=(step-10)*engine.TARGETS/(perf_counter()-t0)
            event(PILOT,"training",**row,sources=data.cursors(step),targets=step*engine.TARGETS,
                  throughput=rate,eta_s=(60-step)*engine.TARGETS/rate)
            progress(PILOT,"timing",step)
    torch.mps.synchronize()
    elapsed=perf_counter()-t0
    rate=640000/elapsed
    progress(PILOT,"evaluating",60)
    after=validate(model,streams,tok,60,micro)
    guard(history)
    check(history[-1]["pressure"]=="1" and after["metrics"]["weighted"]["loss"]
          <before["metrics"]["weighted"]["loss"],"unhealthy pilot or validation divergence")
    event(PILOT,"validation",**after)
    state=dict(step=60,best_step=60,best=after["metrics"]["weighted"]["loss"],
               validations=[before,after],micro=micro)
    save_start=perf_counter()
    checkpoint(PILOT,identity,model,opt,state)
    save_s=perf_counter()-save_start
    export_start=perf_counter()
    receipt=bundle.export(model,data.TOKEN,PILOT/"export",
                          dict(run_id=PILOT.name,step=60,targets=768000,disposable=True,
                               manifest=identity["data"],checkpoint=read(PILOT/"latest.json")["sha256"]))
    export_s=perf_counter()-export_start
    check(receipt["passed"],"pilot reload failed")
    atomic(PILOT/"steps.jsonl",b"".join(map(encode,warm+rows)))
    atomic(PILOT/"validation.json",[before,after])
    evaluation=statistics.mean(r["eval_s"]+r["generation_s"] for r in (before,after))
    estimated_200=200_000_000/rate+len(EVAL_STEPS)*evaluation+len(EVAL_STEPS|set(range(250,15626,250)))*save_s+export_s
    measured=dict(steps=60,warmup_steps=10,timed_steps=50,timed_targets=640000,elapsed_s=elapsed,
                  train_s=sum(r["seconds"] for r in rows),warmup_s=warm_seconds,
                  micro=micro,throughput=rate,checkpoint_s=save_s,export_s=export_s,
                  total_s=perf_counter()-start,memory_samples=history,
                  peak={k:max(r[k] for r in rows) for k in ("metal_live","metal_driver","peak_rss")},
                  loss=statistics.mean(r["loss"] for r in rows),last_loss=rows[-1]["loss"],
                  grad_mean=statistics.mean(r["grad_norm"] for r in rows),
                  grad_max=max(r["grad_norm"] for r in rows),initial=before,final=after,
                  estimates_s={str(n):n/rate for n in (200_000_000,500_000_000,1_000_000_000)},
                  with_overhead_200_s=estimated_200,validation_count=len(EVAL_STEPS),
                  completion=receipt,recovery=probe,identity=identity,passed=True,
                  files={k:sha(PILOT/k) for k in ("environment.json","identity.json","steps.jsonl",
                         "validation.json","probe/result.json","latest.json",read(PILOT/"latest.json")["path"],
                         "export/manifest.json","export/verification.json","export/model.pt","export/tokenizer.json")})
    atomic(PILOT/"result.json",measured)
    progress(PILOT,"pilot-complete",60,throughput=rate)
    print("Pilot complete",rate,"targets/s",after["metrics"],flush=True)


def probe(micro=10):
    folder=PILOT/"probe"
    with exclusive(PILOT):
        check(not active(RUN), "full training already active")
        data.verify()
        identity=fingerprint()
        system_info()
        folder.mkdir(exist_ok=True)
        if (folder/"result.json").exists():
            old=read(folder/"result.json")
            check(old["identity"]==identity,"probe source changed")
            if old["micro"]==micro and old["passed"]:
                print("Verified recovery probe")
                return
        result=recovery_probe(folder,identity,data.Shards(),micro)
        atomic(folder/"result.json",dict(identity=identity,micro=micro,**result))
        print(result,flush=True)

