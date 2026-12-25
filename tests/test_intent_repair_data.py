"""Small synthetic tests. No trained checkpoints or challenge fixtures are opened."""
from random import Random
from types import SimpleNamespace

import pytest

from pBrain import intent_repair_data as data, intent_repair_holdout as holdout
from pBrain import intent_repair_train as train
from pBrain.common import atomic, encode, sha
from make_data import normalise

EVENT = dict(title="book club", day="friday", time="19:00")
SLOTS = dict(set_timer=dict(minutes=23), set_light=dict(room="office", percent=67),
             set_heat=dict(room="hall", degrees=21), add_item=dict(quantity=12, item="tea bags"),
             set_alarm=dict(day="wednesday", time="07:45"))


def absent(prompt, args):
    return {k for k,v in args.items() if str(v) not in prompt.casefold()}


@pytest.mark.parametrize("operation", ["cancel", "modify", "query"])
def test_same_event_details_and_one_missing_slot(operation):
    rng = Random(29)
    for field in [None, *EVENT]:
        for _ in range(40):
            yes, no, partial = data.calendar(rng, EVENT, operation, field)
            assert not absent(yes, EVENT) and not absent(no, EVENT)
            assert normalise(yes) != normalise(no)
            if field:
                assert absent(partial, EVENT) == {field}
                assert normalise(partial) not in (normalise(yes), normalise(no))
            else:
                assert partial is None


@pytest.mark.parametrize("tool", SLOTS)
def test_complete_missing_and_unsupported_are_distinct(tool):
    rng, args, missing = Random(43), SLOTS[tool], set()
    for i in range(80):
        yes, incomplete, unsupported = data.action(rng, tool, args, i)
        assert len(set(map(normalise, (yes, incomplete, unsupported)))) == 3
        assert not absent(yes, args)
        omitted = absent(incomplete, args)
        assert len(omitted) == 1
        missing.update(omitted)
        if tool in ("set_heat", "set_light") and i % 7 == 1:
            assert omitted == {"room"}
    assert missing == set(args)


def fixture_rows():
    rows = []
    def add(group, tool="unsupported", args=None, **meta):
        uid = f"fixture-{len(rows):03}"
        args = args or {}
        text = " ".join([uid, group, *(str(v) for v in args.values())])
        rows.append(dict(id=uid, prompt=text, group=group, target=dict(tool=tool, args=args), **meta))
    for op, count, paired in (("cancel",80,48), ("modify",40,16), ("query",40,16)):
        for i in range(count):
            if i < paired:
                key = f"{op}-{i}"
                add("create", "add_event", EVENT, pair=key)
                add(op, pair=key)
                rows[-1]["prompt"] += " book club friday 19:00"
            else:
                add(op)
    for _ in range(40):
        add("create", "add_event", EVENT)
    for tool, args in SLOTS.items():
        for _ in range(12):
            add("action", tool, args)
            add("missing", "clarify", domain=tool)
    for _ in range(60):
        add("missing", "clarify", domain="add_event")
    for _ in range(20):
        add("unrelated")
    return rows


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    rows = fixture_rows()
    for key, path in dict(BASE=tmp_path, PLAN=tmp_path/"plan.json", FIXTURE=tmp_path/"fixture.py",
                          MANIFEST=tmp_path/"receipt.json", CHALLENGE=tmp_path/"data.jsonl").items():
        monkeypatch.setattr(holdout, key, path)
    atomic(holdout.FIXTURE, b"# synthetic fixture")
    monkeypatch.setattr(holdout, "runpy", SimpleNamespace(run_path=lambda path:{"build":lambda: rows}))
    tokenizer = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=text.split()))
    monkeypatch.setattr(holdout, "tokenizer", lambda:tokenizer)
    monkeypatch.setattr(holdout, "native", lambda:tokenizer)
    prior = SimpleNamespace(CORPUS=tmp_path/"replay", CHALLENGE=tmp_path/"previous", history=lambda:[])
    monkeypatch.setattr(holdout, "prior", prior)
    for path in (prior.CORPUS, prior.CHALLENGE):
        atomic(path, encode(dict(prompt="unrelated old example")))
    return rows


def test_verify_reservation_and_reject_late_or_changed_inputs(synthetic):
    receipt = holdout.reserve()
    assert receipt["size"] == 480 and receipt["sha256"] == sha(holdout.CHALLENGE)
    assert receipt["pairs"] == {"cancel":48, "modify":16, "query":16}
    atomic(holdout.PLAN, {})
    with pytest.raises(ValueError, match="reserve before"):
        holdout.reserve()
    assert holdout.reserve(check=True) == receipt
    atomic(holdout.MANIFEST, dict(receipt, size=123))
    with pytest.raises(ValueError, match="reservation changed"):
        holdout.reserve(check=True)
    atomic(holdout.CHALLENGE, b"changed")
    with pytest.raises(ValueError, match="changed challenge"):
        holdout.reserve(check=True)


def test_normalized_overlap_from_either_history_and_duplicate_inputs(synthetic):
    collision = lambda i: "  " + synthetic[i]["prompt"].upper() + "!"
    holdout.prior.history = lambda:[("train", [collision(0)])]
    atomic(holdout.prior.CORPUS, encode(dict(prompt=collision(1))))
    atomic(holdout.prior.CHALLENGE, encode(dict(prompt=collision(2))))
    synthetic[-1]["prompt"] = collision(-2).strip()
    _, receipt, errors = holdout.audit()
    assert receipt["overlaps"] == {"train":1, "previous":1, "sft":1}
    assert errors == [synthetic[i]["id"] for i in (0,1,2,-1)]
    with pytest.raises(ValueError, match="overlap"):
        holdout.reserve()
    assert not holdout.MANIFEST.exists() and not holdout.CHALLENGE.exists()


def test_bad_domain_and_mismatched_event_fail_before_reservation(synthetic):
    incomplete = next(r for r in synthetic if r.get("domain") == "add_event")
    incomplete["domain"] = "set_alarm"
    with pytest.raises(ValueError, match="missing-detail balance"):
        holdout.audit()
    incomplete["domain"] = "add_event"
    synthetic[1]["prompt"] = synthetic[1]["prompt"].replace("friday", "monday")
    with pytest.raises(ValueError, match="event details"):
        holdout.audit()


def test_export_requires_its_own_seed_parent_and_new_weights(monkeypatch):
    plan = dict(controls={str(s):f"v1-{s}" for s in train.SEEDS},
                references={str(s):f"v5-{s}" for s in train.SEEDS}, inputs=541, labels=297, examples=48)
    receipt = dict(plan, steps=train.STEPS, parameters=10098944, control="v1-29", weights="tuned")
    monkeypatch.setattr(train, "read", lambda path:plan)
    monkeypatch.setattr(train.runner, "verify", lambda seed:receipt)
    assert train.verify(29) == receipt
    with pytest.raises(ValueError, match="continuation"):
        train.verify(43)
    for duplicate in ("v1-17", "v5-29"):
        receipt["weights"] = duplicate
        with pytest.raises(ValueError, match="continuation"):
            train.verify(29)

