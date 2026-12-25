"""No inference, holdout data or writes to any real experiment."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from pBrain import booking_bench as bench, edit_bench as first
from pBrain.common import atomic, read, sha


def test_private_copy_rebinds_every_experiment_location_and_callback():
    assert bench.BASE.name=="mqa-instruction-v3b" and first.BASE.name=="mqa-instruction-v3"
    assert bench._runner is not first._runner and bench._runner.setup is bench.setup
    assert bench._runner.run is bench.run and first._runner.run is first.run
    assert first._runner.setup is first.setup
    for key in ("BASE","PLAN","CHOICE","BENCH"):
        assert getattr(bench._trials,key)==getattr(bench._runner,key)==getattr(bench,key)
        assert getattr(first,key)==getattr(first._runner,key)!=getattr(bench,key)
    assert bench._runner._controls is bench._controls and bench._runner._plan is bench._plan
    assert bench.results.__globals__["BASE"]==bench.BASE
    assert bench.results.__globals__["CHOICE"]==bench.CHOICE


def test_binding_hashes_both_evaluators(monkeypatch):
    original = sha(Path(first.__file__))
    stub = dict(dependencies={"core":"fixed"},evaluator=original)
    monkeypatch.setattr(bench,"_base_setup",lambda *args:("trial","export",stub))
    path,model,trial = bench.setup("val","candidate",17,[],[])
    assert (path,model)==("trial","export")
    assert trial["evaluator"]==sha(Path(bench.__file__))
    assert trial["dependencies"]=={"edit_bench.py":original,"core":"fixed"}


def test_worker_command_and_order_without_inference(monkeypatch,tmp_path):
    jobs=[]
    monkeypatch.setattr(bench,"BENCH",tmp_path)
    monkeypatch.setattr(bench,"subprocess",SimpleNamespace(run=lambda cmd,**kw:jobs.append(cmd)))
    monkeypatch.setattr(bench,"cohort_data",lambda name:([],[]))
    monkeypatch.setattr(bench,"_controls",lambda *args,**kwargs:None)
    monkeypatch.setattr(bench,"results",lambda name:dict.fromkeys(
        ("exact_pp","event_pp","false_pp"),dict(mean=0)))
    for name in ("val","challenge"):
        jobs.clear()
        bench.run(name)
        assert all(cmd[2:5]==["-m","pBrain.booking_bench","--worker"] for cmd in jobs)
        assert [cmd[5:] for cmd in jobs]==[[name,arm,str(s)] for i,s in enumerate(bench.SEEDS)
                                            for arm in bench.trial_order(name,i)]


@pytest.mark.skipif(not bench.prior.CHOICE.exists(),reason="requires prior v2 trials")
def test_reuse_original_v2_only_with_private_paths(tmp_path,monkeypatch):
    old = bench.prior
    plan = dict(seeds=list(bench.SEEDS),parent_decision=sha(old.CHOICE),
                controls=read(old.CHOICE)["weights"],tokenizer=read(old.PLAN)["tokenizer"],
                cohorts={k:sha(v) for k,v in bench.KNOWN.items()})
    atomic(tmp_path/"plan.json",plan)
    monkeypatch.setattr(bench._trials,"PLAN",tmp_path/"plan.json")
    monkeypatch.setattr(bench._trials,"BENCH",tmp_path/"bench")
    gold,warm = bench.cohort_data("stress")
    trials = bench._controls("stress",gold,warm,copy=True)
    for s,(row,hits,_) in trials.items():
        assert row["weights"]==plan["controls"][str(s)] and row["exact"]==len(hits)
        assert row["arm"]=="control"
        assert sha(tmp_path/f"bench/stress/control-{s}/receipt.json")==sha(
            old.BENCH/f"stress/candidate-{s}/receipt.json")
    assert list(trials)==list(bench.SEEDS)

