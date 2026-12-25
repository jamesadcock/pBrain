"""Exercise recovery and the controller on temporary fixtures, never on the full run."""
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from pBrain import pretrain_data as data, pretrain_engine as engine
from pBrain import pretrain_run as job, pretrain_runtime as rt
from pBrain.common import read, sha


def fixture():
    torch.manual_seed(17)
    opt_model=torch.nn.Embedding(13,13)
    return opt_model,torch.optim.AdamW(opt_model.parameters(),lr=0.0)


def test_real_cpu_update_recovers_rng_weights_and_optimizer(tmp_path):
    model,opt=fixture()
    settings={"source":"test","data":"a"}
    batch=np.random.default_rng(17).integers(3,13,(50,257),dtype=np.uint16)
    engine.update(model,opt,batch,1)
    rt.checkpoint(tmp_path,settings,model,opt,dict(step=1))
    reference=(random.random(),np.random.rand(),torch.rand(2))
    expected=engine.update(model,opt,batch,2)
    new,newopt=fixture()
    with pytest.raises(ValueError,match="incompatible"):
        rt.recover(tmp_path,dict(settings,data="wrong"),new,newopt)
    assert rt.recover(tmp_path,settings,new,newopt)["step"]==1
    assert random.random()==reference[0] and np.random.rand()==reference[1]
    assert torch.equal(torch.rand(2),reference[2])
    assert engine.update(new,newopt,batch,2)==expected
    assert torch.equal(new.weight,model.weight)
    for key in ("step","exp_avg","exp_avg_sq"):
        assert torch.equal(newopt.state[new.weight][key],opt.state[model.weight][key])
    path=tmp_path/read(tmp_path/"latest.json")["path"]
    with path.open("ab") as f:
        f.write(b"corruption")
    with pytest.raises(ValueError,match="hash"):
        rt.recover(tmp_path,settings,new,newopt)


def test_stopping_resume_and_immutable_milestones(tmp_path,monkeypatch):
    config={"test":True,"data":"fixture-data","config":"fixture-config"}
    monkeypatch.setattr(engine,"STEPS",5)
    monkeypatch.setattr(rt,"EVAL_STEPS",{0,3,4,5})
    monkeypatch.setattr(rt,"MILESTONES",{3:38400,5:64000})
    batch=np.random.default_rng(5).integers(3,13,(50,257),dtype=np.uint16)
    def train(model,opt,streams,step,micro):
        metrics=engine.update(model,opt,batch,step,micro)
        return dict(step=step,seconds=0.02,metal_live=0,metal_driver=0,**metrics)
    def validate(model,streams,tok,n,micro):
        return dict(step=n,metrics=dict(weighted=dict(loss=1+abs(n-3))))
    monkeypatch.setattr(rt,"training_step",train)
    monkeypatch.setattr(rt,"validate",validate)
    monkeypatch.setattr(rt,"guard",lambda history:{"pressure":"1"})
    model,opt=fixture()
    state=job.current_state()
    rt.checkpoint(tmp_path,config,model,opt,state)
    assert not job.loop(tmp_path,config,model,opt,state,None,None,10,lambda:state["step"]==2)
    assert read(tmp_path/"status.json")["status"]=="stopped"
    assert read(tmp_path/"latest.json")["step"]==2
    model,opt=fixture()
    state=rt.recover(tmp_path,config,model,opt,repair=True)
    assert job.loop(tmp_path,config,model,opt,state,None,None,10,lambda:False)
    assert [r["step"] for r in state["validations"]]==[0,3,4,5]
    assert state["best_step"]==3
    assert sha(tmp_path/"best.pt")==sha(tmp_path/"milestone-38400.pt")
    assert sha(tmp_path/"final.pt")==sha(tmp_path/"milestone-64000.pt")
    assert sha(tmp_path/"best.pt")!=sha(tmp_path/"final.pt")
    assert rt.recover(tmp_path,config,model,opt,"best")["step"]==3
    assert rt.recover(tmp_path,config,model,opt,"final")["step"]==5
    monkeypatch.setattr(job.rt.bundle,"export",lambda *args:dict(passed=False))
    with pytest.raises(ValueError,match="export failed"):
        job.finish(tmp_path,config,model,state)
    assert read(tmp_path/"status.json")["status"]!="complete"
    monkeypatch.setattr(job.rt.bundle,"export",lambda *args:dict(passed=True,manifest_sha256="verified"))
    job.finish(tmp_path,config,model,state)
    assert read(tmp_path/"status.json")["status"]=="complete"


def test_lock_stays_exclusive_in_child(tmp_path):
    with rt.exclusive(tmp_path) as lock:
        assert rt.active(tmp_path)
        with pytest.raises(RuntimeError,match="active"):
            with rt.exclusive(tmp_path):
                pass
        code="import fcntl,sys; fcntl.flock(int(sys.argv[1]),fcntl.LOCK_EX|fcntl.LOCK_NB)"
        subprocess.run([sys.executable,"-B","-c",code,str(lock.fileno())],
                       pass_fds=(lock.fileno(),),check=True)
    assert not rt.active(tmp_path)


def test_budget_schedule_and_safeguards(monkeypatch):
    assert rt.EVAL_STEPS=={0,*range(500,15626,500),3907,7813,15625}
    assert {n:n*12800 for n in rt.MILESTONES}==rt.MILESTONES
    assert rt.position(15625)["cursors"]==data.TARGETS
    assert rt.position(249)["shuffle"]["order"]==data.permutation(250)
    monkeypatch.setattr(rt,"pressure",lambda:dict(pressure="2",swap="",free_disk=5*2**30))
    points=[]
    rt.guard(points)
    with pytest.raises(RuntimeError,match="sustained"):
        rt.guard(points)


@pytest.mark.skipif(not (rt.PILOT/"result.json").exists(),reason="local disposable pilot absent")
def test_pilot_measurement_integrity():
    result=rt.pilot_receipt()
    assert result["timed_targets"]==50*12800
    assert result["throughput"]==pytest.approx(640000/result["elapsed_s"])
    assert result["completion"]["passed"]
    assert result["final"]["metrics"]["weighted"]["loss"]<result["initial"]["metrics"]["weighted"]["loss"]
    assert result["final"]["metrics"]["fine"]["tokens"]==391*256
    assert result["final"]["metrics"]["tiny"]["tokens"]==391*256
    assert rt.PILOT!=rt.RUN and job.identity()["data"]==result["identity"]["data"]

