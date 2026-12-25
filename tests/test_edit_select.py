"""Selection, diagnostics and optional local checkpoint checks."""
from collections import Counter

import pytest

from pBrain import booking_bench as bench, booking_train as train
from pBrain import edit_train as first, booking_select
from pBrain.common import read, sha
from pBrain.confirm import SEEDS
from pBrain.booking_select import criteria
from pBrain.edit_diagnostics import switches
import score


def scenario():
    result = {}
    for name in bench.KNOWN:
        result[name] = {}
        for arm in bench.ARMS:
            ahead = int(name=="repair" and arm=="candidate")
            result[name][arm] = [
                dict(seed=s,n=90,negatives=45,create_n=25,missing_n=15,cancel_n=10,
                     exact=72+ahead,create_ok=19,cancel_false=0,missing_ok=12,
                     modify_n=10,modify_false=1-ahead,modify_ok=9+ahead,
                     false=0 if name=="val" else 3-ahead) for s in SEEDS]
    return result


def test_require_edit_and_total_false_reductions_and_preserve_events():
    counts = scenario()
    assert all(criteria(counts,9)[0].values())
    assert not criteria(counts,8)[0]["previews"]
    for name,metric,value,rule in [
        ("val","false",1,"validation_false"), ("val","exact",71,"validation_exact"),
        ("repair","create_ok",18,"wording_calendar"),("repair","modify_false",1,"edits"),
        ("previous","cancel_false",1,"cancellations"),("operations","false",4,"wording_false")]:
        changed = scenario()
        for row in changed[name]["candidate"]:
            row[metric]=value
        assert not criteria(changed,9)[0][rule]


def test_require_matched_development_data_and_seeds():
    c = scenario()
    with pytest.raises(ValueError,match="development"):
        criteria(dict(c,challenge={}),9)
    c["previous"]["candidate"][1]["cancel_n"]=4
    with pytest.raises(ValueError,match="unpaired"):
        criteria(c,9)
    c["previous"]["candidate"].pop()
    with pytest.raises(ValueError,match="seed"):
        criteria(c,9)


def test_switches_count_unsafe_actions_separately_from_matching():
    a = {"a":("cancel",0,1),"b":("missing",0,0),"c":("create",1,0)}
    b = {"a":("cancel",0,0),"b":("missing",1,0),"c":("create",0,0)}
    assert switches(a,b)["all"] == Counter(fixed=1,lost=1,prevented=1,introduced=0)
    with pytest.raises(ValueError,match="unpaired"):
        switches(a,{})


@pytest.mark.skipif(not (bench.BENCH/"challenge/results.json").exists(),reason="requires local trials")
@pytest.mark.parametrize("seed",SEEDS)
def test_saved_model_tensors_and_fresh_replay(seed):
    import torch
    from pBrain.train import load,generate
    from pBrain.stack import build

    tr = train.verify(seed)
    path = train.BASE/f"seed-{seed}"
    parent = train.parent(seed)
    assert sha(parent)==tr["control"]==read(bench.CHOICE)["controls"][str(seed)]
    checkpoint = load(path/"latest.pt")
    exported = load(path/"model.pt")
    assert checkpoint["step"]==train.STEPS and checkpoint["next"]==train.data.SIZE
    assert checkpoint["model"].keys()==exported.keys()
    assert all(torch.equal(t,checkpoint["model"][k]) and torch.isfinite(t).all() for k,t in exported.items())
    model=build("mqa").eval()
    model.load_state_dict(exported,strict=True)
    probe=load(path/"probe.pt")
    gold=score.load(train.holdout.CHALLENGE)
    saved=score.load(bench.BENCH/f"challenge/candidate-{seed}/predictions.jsonl")
    tok=bench.native_tokenizer("candidate")
    with torch.inference_mode():
        full=model(probe["ids"])[:,-1]
        cached,_=model.prefill(probe["ids"])
        torch.testing.assert_close(full,cached,atol=1e-5,rtol=1e-4)
        torch.testing.assert_close(full,probe["logits"],atol=2e-4,rtol=1e-3)
        cache=model.cache()
        for group in ("create","cancel","modify","query","missing","action","unrelated"):
            i=next(i for i,g in enumerate(gold) if g["group"]==group)
            r=generate(model,tok,gold[i]["prompt"],cache)[0]
            assert dict(id=gold[i]["id"],**r)==saved[i]

@pytest.mark.skipif(not first.PLAN.exists(),reason="requires initial trial")
@pytest.mark.parametrize("seed",SEEDS)
def test_initial_trial_did_not_replace_the_control(seed):
    from pBrain.train import load
    import torch
    a = first.verify(seed)
    original = first.parent(seed)
    assert a["control"]==sha(original)
    folder=first.BASE/f"seed-{seed}"
    weights=load(folder/"model.pt")
    checkpoint=load(folder/"latest.pt")
    assert checkpoint["step"]==768 and checkpoint["next"]==49152
    assert weights.keys()==checkpoint["model"].keys()
    assert all(torch.equal(t,checkpoint["model"][k]) for k,t in weights.items())


@pytest.mark.skipif(not bench.CHOICE.exists(),reason="requires shorter trial")
def test_both_passes_share_controls_and_neither_trained_on_a_benchmark():
    from make_data import normalise
    assert booking_select._stats.BENCH==bench.BENCH
    one,two=read(first.PLAN),read(train.PLAN)
    assert one["controls"]==two["controls"]==read(bench.CHOICE)["controls"]
    assert one["rule"]==two["rule"] and one["challenge"]==two["challenge"]
    assert not read(train.FIRST_CHOICE)["passed"]
    assert not (first.BASE/"bench/challenge").exists()
    exclude={normalise(g["prompt"]) for p in (*bench.KNOWN.values(),train.holdout.CHALLENGE)
             for g in score.load(p)}
    for module in (first,train):
        corpus=score.load(module.CORPUS)
        normalized={normalise(r["prompt"]) for r in corpus}
        assert len(normalized)==len(corpus)==module.data.SIZE
        assert normalized.isdisjoint(exclude)
        assert sum(g.get("kind")=="indirect" for g in corpus)==(0 if module==first else 4096)

