"""Test edit supervision and split isolation using synthetic inputs only."""
from random import Random
from types import SimpleNamespace

import pytest

from pBrain import edit_data as data, edit_holdout as holdout, edit_train as train
from pBrain.common import atomic, encode, sha
from make_data import normalise

EVENT = dict(title="study group",day="saturday",time="14:00")
CREATE = dict(tool="add_event",args=EVENT)


def missing(text):
    return {k for k,v in EVENT.items() if v not in text.casefold()}


@pytest.mark.parametrize("kind", data.PAIRS)
def test_paired_requests_preserve_details_except_one_omitted_field(kind):
    rng = Random(17)
    omitted = set()
    for _ in range(90):
        yes, no = data.render(rng, EVENT, kind)
        assert normalise(yes) != normalise(no) and not missing(yes)
        absent = missing(no)
        assert len(absent)==int(kind=="missing")
        omitted.update(absent)
    if kind=="missing":
        assert omitted==set(EVENT)


@pytest.fixture
def small_mix(monkeypatch):
    src = dict(id="event",prompt="schedule study group on Saturday at 14:00",target=CREATE)
    replay = dict(id="old",prompt="old version",target=data.DENY)
    monkeypatch.setattr(data,"rows",lambda split:[src] if split=="train" else pytest.fail("wrong split"))
    monkeypatch.setattr(data,"reserved",lambda:{"previous validation"})
    histories = {data.V1:[dict(prompt="oldest")],data.V2:[replay],
                 data.PRIOR_TEST:[dict(prompt="prior challenge")]}
    monkeypatch.setattr(data,"score",SimpleNamespace(load=histories.__getitem__,valid=data.score.valid))
    monkeypatch.setattr(data,"REPLAY",1)
    monkeypatch.setattr(data,"PAIRS",dict(guest=1,missing=1))
    monkeypatch.setattr(data,"SIZE",5)
    return src,replay


def test_corpus_labels_pair_ids_and_exclusions(small_mix,monkeypatch):
    src,replay = small_mix
    yes = src["prompt"]
    alter = "Invite Sam to study group on Saturday at 14:00"
    forbidden = ["Previously held", "Oldest", "Old version", "Prior challenge", "Previous validation"]
    samples = iter([(yes,p.upper()+"!") for p in forbidden] +
                   [(yes,alter),("Book study group at 14:00 on Saturday","Book study group on Saturday")])
    monkeypatch.setattr(data,"render",lambda *_:next(samples))
    out = data.corpus([dict(prompt=forbidden[0])])
    assert [g["kind"] for g in out]==["replay","create","guest","create","missing"]
    assert [g["target"] for g in out]==[replay["target"],CREATE,data.DENY,CREATE,data.CLARIFY]
    assert out[2]["prompt"]==alter and out[0]["source_id"]==replay["id"]
    assert [g["pair"] for g in out[1:]]==["guest-0","guest-0","missing-0","missing-0"]
    assert all(g["source_id"]==src["id"] for g in out[1:])
    assert len({normalise(g["prompt"]) for g in out})==5
    # A replay collision cannot slip into the saved examples.
    monkeypatch.setattr(data,"PAIRS",{})
    monkeypatch.setattr(data,"SIZE",1)
    with pytest.raises(ValueError,match="overlap"):
        data.corpus([dict(prompt="OLD VERSION!")])


def test_mismatched_edit_rejected(small_mix,monkeypatch):
    monkeypatch.setattr(data,"render",lambda *_:(small_mix[0]["prompt"],"Move study group to Friday at 14:00"))
    with pytest.raises(ValueError,match="mismatched event"):
        data.corpus([])


@pytest.fixture
def synthetic(tmp_path,monkeypatch):
    # A miniature vocabulary repeated in the prescribed proportions. Never use the actual fixture.
    prompts = []
    def add(group,target=data.DENY,**fields):
        uid = f"dummy-{len(prompts):03}"
        text = " ".join([uid,group,*(str(v) for v in target["args"].values())])
        prompts.append(dict(id=uid,group=group,target=target,prompt=text,**fields))
    for kind,count,paired in (("modify",180,120),("cancel",48,12),("query",36,12)):
        for i in range(count):
            if i<paired:
                pair = f"{kind}-{i}"
                add("create",CREATE,pair=pair)
                add(kind,pair=pair)
                prompts[-1]["prompt"] += " study group saturday 14:00"
            else:
                add(kind)
    for _ in range(36):
        add("create",CREATE)
    tools = dict(set_alarm=dict(day="sunday",time="06:15"),set_timer=dict(minutes=10),
                 set_light=dict(room="hall",percent=20),set_heat=dict(room="office",degrees=21),
                 add_item=dict(quantity=3,item="apples"))
    for tool,args in tools.items():
        for _ in range(12):
            add("action",dict(tool=tool,args=args))
        for _ in range(8):
            add("missing",data.CLARIFY,domain=tool)
    for _ in range(44):
        add("missing",data.CLARIFY,domain="add_event")
    for _ in range(12):
        add("unrelated")
    for field,path in dict(BASE=tmp_path,PLAN=tmp_path/"plan.json",FIXTURE=tmp_path/"fixture.py",
                           MANIFEST=tmp_path/"receipt",CHALLENGE=tmp_path/"fixture.jsonl").items():
        monkeypatch.setattr(holdout,field,path)
    atomic(holdout.FIXTURE,b"# synthetic rows")
    monkeypatch.setattr(holdout,"runpy",SimpleNamespace(run_path=lambda _:{"build":lambda:prompts}))
    monkeypatch.setattr(holdout,"native",lambda:SimpleNamespace(encode=lambda text:SimpleNamespace(ids=text.split())))
    prior = SimpleNamespace(CORPUS=tmp_path/"sft",CHALLENGE=tmp_path/"previous",history=lambda:[])
    v2 = SimpleNamespace(BASE=tmp_path/"v2",CHALLENGE=tmp_path/"repair")
    monkeypatch.setattr(holdout,"prior",prior)
    monkeypatch.setattr(holdout,"v2",v2)
    for p in (prior.CORPUS,prior.CHALLENGE,v2.BASE/"training.jsonl",v2.CHALLENGE):
        atomic(p,encode(dict(prompt="unseen development prompt")))
    return prompts


def test_holdout_identity_and_late_reservation(synthetic):
    info = holdout.reserve()
    assert info["size"]==600 and info["sha256"]==sha(holdout.CHALLENGE)
    assert info["pairs"]==dict(modify=120,cancel=12,query=12)
    atomic(holdout.PLAN,{})
    with pytest.raises(ValueError,match="reserve before"):
        holdout.reserve()
    assert holdout.reserve(check=True)==info
    atomic(holdout.MANIFEST,dict(info,size=1))
    with pytest.raises(ValueError,match="reservation changed"):
        holdout.reserve(check=True)
    atomic(holdout.CHALLENGE,b"changed")
    with pytest.raises(ValueError,match="changed challenge"):
        holdout.reserve(check=True)


def test_normalized_old_and_v2_collisions_block_reservation(synthetic):
    def collision(i):
        return synthetic[i]["prompt"].upper()+"!"
    holdout.prior.history=lambda:[("train",[collision(0)])]
    atomic(holdout.v2.BASE/"training.jsonl",encode(dict(prompt=collision(1))))
    atomic(holdout.v2.CHALLENGE,encode(dict(prompt=collision(2))))
    synthetic[-1]["prompt"]=collision(-2)
    _,info,bad=holdout.audit()
    assert info["overlaps"]==dict(train=1,previous=0,sft=0,v2=1,repair=1)
    assert bad==[synthetic[i]["id"] for i in (0,1,2,-1)]
    with pytest.raises(ValueError,match="overlap"):
        holdout.reserve()
    assert not holdout.MANIFEST.exists() and not holdout.CHALLENGE.exists()


def test_unpaired_and_missing_domain_changes_fail(synthetic):
    incomplete=next(g for g in synthetic if g.get("domain")=="add_event")
    incomplete["domain"]="set_timer"
    with pytest.raises(ValueError,match="missing-detail balance"):
        holdout.audit()
    incomplete["domain"]="add_event"
    synthetic[1]["prompt"]=synthetic[1]["prompt"].replace("saturday","friday")
    with pytest.raises(ValueError,match="event details"):
        holdout.audit()


def test_continuation_requires_matching_seed_and_new_weights(monkeypatch):
    plan=dict(controls={str(s):f"parent-{s}" for s in train.SEEDS},inputs=150,labels=75,examples=8)
    meta=dict(plan,control="parent-43",weights="new",parameters=10098944,steps=train.STEPS)
    monkeypatch.setattr(train,"read",lambda path:plan)
    monkeypatch.setattr(train.runner,"verify",lambda s:meta)
    assert train.verify(43)==meta
    with pytest.raises(ValueError,match="continuation"):
        train.verify(29)
    meta["weights"]="parent-17"
    with pytest.raises(ValueError,match="continuation"):
        train.verify(43)

