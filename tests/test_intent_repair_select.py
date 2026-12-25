"""Selection, diagnostics and optional local checkpoint checks."""
from collections import Counter

import pytest

from pBrain import intent_repair_bench as bench, intent_repair_train as train
from pBrain.common import read, sha
from pBrain.confirm import SEEDS
from pBrain.intent_repair_select import criteria
from pBrain.intent_repair_diagnostics import switches
import score


def scenario():
    result = {}
    for name in bench.KNOWN:
        result[name] = {}
        for arm in bench.ARMS:
            ahead = int(name=="previous" and arm=="candidate")
            result[name][arm] = [
                dict(seed=s,n=90,negatives=45,create_n=25,missing_n=15,cancel_n=10,
                     exact=72+ahead,create_ok=19+ahead,cancel_false=1-ahead,missing_ok=12,
                     false=0 if name=="val" else 3-ahead) for s in SEEDS]
    return result


def test_require_all_intent_gains_and_no_loss_of_clarifications():
    counts = scenario()
    assert all(criteria(counts,9)[0].values())
    assert not criteria(counts,8)[0]["previews"]
    for name,metric,value,rule in [
        ("val","false",1,"validation_false"), ("val","exact",71,"validation_exact"),
        ("previous","create_ok",19,"wording_calendar"),("intent","missing_ok",11,"wording_clarify"),
        ("previous","cancel_false",1,"cancellations"),("operations","false",6,"wording_false")]:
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

