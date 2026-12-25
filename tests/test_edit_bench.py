"""Offline checks for the paired v2 and v3 evaluation."""
import pytest

from pBrain import edit_bench as bench
from pBrain.common import atomic, encode, read, sha
from pBrain.data import rows


def test_alternation_and_no_reuse_on_new_inputs():
    assert [bench.trial_order("challenge", i) for i in range(3)] == [
        ("control","candidate"),("candidate","control"),("control","candidate")]
    assert all(bench.trial_order(n,0)==("candidate",) for n in bench.KNOWN)
    with pytest.raises(ValueError,match="development"):
        bench._controls("challenge",[],[])
    with pytest.raises(ValueError,match="new trial"):
        bench.setup("repair","control",17,[],[])
    with pytest.raises(ValueError,match="tokenizer arm"):
        bench.native_tokenizer("reference")


def test_missing_selection_wrong_weights_and_changed_input(tmp_path,monkeypatch):
    runner = bench._runner
    monkeypatch.setattr(runner,"BASE",tmp_path)
    monkeypatch.setattr(runner,"PLAN",tmp_path/"plan.json")
    monkeypatch.setattr(runner,"CHOICE",tmp_path/"selection.json")
    atomic(runner.PLAN,dict(test=True))
    with pytest.raises(ValueError,match="freeze selection"):
        runner._sealed_challenge({})
    fixture = tmp_path/"challenge.jsonl"
    atomic(fixture,encode(dict(id="artificial")))
    weights = {}
    for s in bench.SEEDS:
        path = tmp_path/f"seed-{s}/model.pt"
        atomic(path,str(s).encode())
        weights[str(s)] = sha(path)
    plan = dict(challenge=sha(fixture))
    atomic(runner.CHOICE,dict(manifest=sha(runner.PLAN),weights=weights,challenge_sha256=sha(fixture)))
    assert runner._sealed_challenge(plan)==[dict(id="artificial")]
    atomic(fixture,encode(dict(id="tampered")))
    with pytest.raises(ValueError,match="challenge changed"):
        runner._sealed_challenge(plan)
    atomic(tmp_path/"seed-17/model.pt",b"invalid")
    with pytest.raises(ValueError,match="exports"):
        runner._sealed_challenge(plan)


def test_training_receipt_must_match_initialization_and_all_files(tmp_path):
    plan = tmp_path/"plan.json"
    path = tmp_path/"seed-17"
    atomic(plan,dict(controls={"17":"init"},source={"code":"local"}))
    common = dict(seed=17,manifest=sha(plan),control="init")
    for filename in bench.TRAIN_FILES:
        atomic(path/filename,filename.encode())
    atomic(path/"identity.json",dict(common,source={"code":"local"}))
    atomic(path/"training.json",dict(common,checkpoint=sha(path/"latest.pt"),weights=sha(path/"model.pt")))
    atomic(path/"train.receipt.json",dict(status="passed",stage="train",source={"code":"local"},
                                        files={f:sha(path/f) for f in bench.TRAIN_FILES}))
    tr, receipt = bench._training(tmp_path,17)
    assert tr["weights"]==sha(path/"model.pt") and receipt==sha(path/"train.receipt.json")
    atomic(path/"identity.json",dict(common,source={"code":"local"},control="wrong"))
    with pytest.raises(ValueError,match="parent"):
        bench._training(tmp_path,17)
    atomic(path/"identity.json",dict(common,source={"code":"local"}))
    atomic(path/"model.pt",b"changed")
    with pytest.raises(ValueError,match="receipt"):
        bench._training(tmp_path,17)


@pytest.mark.skipif(not bench.prior.CHOICE.exists(),reason="needs local instruction v2 controls")
def test_all_eighteen_original_v2_journals_and_native_labels(tmp_path,monkeypatch):
    old = bench.prior
    path = tmp_path/"plan.json"
    plan = dict(seeds=list(bench.SEEDS),parent_decision=sha(old.CHOICE),
                controls=read(old.CHOICE)["weights"],tokenizer=read(old.PLAN)["tokenizer"],
                cohorts={k:sha(v) for k,v in bench.KNOWN.items()})
    atomic(path,plan)
    monkeypatch.setattr(bench,"PLAN",path)
    monkeypatch.setattr(bench,"BENCH",tmp_path/"bench")
    for arm in bench.ARMS:
        tok = bench.native_tokenizer(arm)
        assert tok.get_vocab_size()==4096
        assert bench.engine.response_labels(tok,rows("val"))==20798
    for name in bench.KNOWN:
        gold,warm = bench.cohort_data(name)
        original = old.BENCH/bench._prior_name(name)
        trials = bench._controls(name,gold,warm,copy=True)
        assert list(trials)==list(bench.SEEDS) and len(gold)==bench.SIZES[name]
        for s,(r,hits,_) in trials.items():
            assert r["seed"]==s and r["arm"]=="control" and len(hits)==r["exact"]
            assert r["weights"]==plan["controls"][str(s)]
            assert r["training_receipt"]==sha(old.BASE/f"seed-{s}/train.receipt.json")
            src = original/f"candidate-{s}"
            assert all((src/f).read_bytes()==(bench.BENCH/name/r["run"]/f).read_bytes()
                       for f in (*bench.FILES,"receipt.json"))
    with pytest.raises(ValueError,match="prompts"):
        bench._controls("repair",gold[::-1],warm)
    atomic(bench.BENCH/"repair/control-29/timing.jsonl",b"changed")
    with pytest.raises(ValueError,match="journal"):
        bench._controls("repair",gold,warm)
    atomic(path,dict(plan,controls=read(old.CHOICE)["controls"]))
    with pytest.raises(ValueError,match="v2 control"):
        bench._plan()

