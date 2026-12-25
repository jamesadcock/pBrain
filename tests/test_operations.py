"""Checks on the matched v4 control and the independent calendar benchmark."""
from collections import Counter

import pytest

from pBrain.common import read, sha
from pBrain.confirm import SEEDS
from pBrain.operation_bench import BENCH, CHOICE
from pBrain import recovery_bench as recovery, recovery_select

FRESH = recovery.BENCH if recovery.CHOICE.exists() and read(recovery.CHOICE)["passed"] else BENCH
from pBrain.operation_select import MANIFEST, criteria, decision, reserve, validate_pairs
from pBrain.operation_train import BASE, PLAN, CORPUS, controls, parent, verify

import score


def test_calibration_is_with_v4_and_requires_more_than_overall_accuracy():
    def cohort(name):
        records=[]
        for seed in SEEDS:
            for arm, n in (("control",0), ("candidate",1)):
                records.append(dict(arm=arm, seed=seed, exact=8+n, false=2-n, add_event=3+n,
                                    n=17, events=6, negatives=8, calls=9))
        return dict(cohort=name,records=records)
    sets={name:cohort(name) for name in ("val","stress","intent")}
    assert all(criteria(sets,9)[0].values())
    assert not criteria(sets,8)[0]["manual"]
    for r in sets["intent"]["records"]:
        if r["arm"]=="candidate":
            r["false"]=3
    flags,_=criteria(sets,9)
    assert not flags["intent_false"] and not flags["wording_false"]
    with pytest.raises(ValueError,match="development"):
        criteria(dict(sets,challenge=cohort("challenge")),9)
    sets["val"]["records"][1]["seed"]=29
    with pytest.raises(ValueError,match="seed"):
        criteria(sets,9)


def test_pairing_needs_literal_event_details():
    create=dict(group="create",pair="p",prompt="Schedule yoga Monday at 11:00",
                target=dict(tool="add_event",args=dict(title="yoga",day="monday",time="11:00")))
    cancel=dict(group="cancel",pair="p",prompt="Cancel yoga Monday at 11:00",
                target=dict(tool="unsupported",args={}))
    assert validate_pairs([create,cancel])=={"cancel":1}
    with pytest.raises(ValueError,match="details"):
        validate_pairs([create,dict(cancel,prompt="Cancel yoga Monday at 11:15")])
    with pytest.raises(ValueError,match="creation"):
        validate_pairs([create])


@pytest.mark.skipif(not MANIFEST.exists(),reason="local training data unavailable")
def test_corpus_and_challenge_are_distinct():
    manifest=reserve(check=True)
    assert manifest["size"]==360 and sum(manifest["pairs"].values())==44
    assert not any(manifest["overlap"].values())
    plan=read(PLAN)
    assert controls()==plan["controls"] and all(plan["controls"][str(s)]==sha(parent(s)) for s in SEEDS)
    assert not (set(plan["controls"].values()) & set(plan["references"].values()))
    data=score.load(CORPUS)
    assert len(data)==65536 and sha(CORPUS)==plan["corpus"]
    assert Counter(x["kind"] for x in data)==plan["kinds"]
    for a,b in zip(data[16384:40960:2],data[16385:40960:2],strict=True):
        assert a["source_id"]==b["source_id"] and a["target"]["tool"]=="add_event"
        assert b["target"]==dict(tool="unsupported",args={})
        assert all(str(v) in g["prompt"].casefold() for g in (a,b) for v in a["target"]["args"].values())


@pytest.mark.skipif(not CHOICE.exists(),reason="local results unavailable")
def test_frozen_choice_and_controls():
    choice=decision()
    assert choice==read(CHOICE)
    for seed in SEEDS:
        data=verify(seed)
        assert data["control"]==sha(parent(seed))
        assert data["weights"]==choice["weights"][str(seed)]
        assert data["weights"]!=data["control"]
        assert len(score.load(BASE/f"seed-{seed}/history.jsonl"))==1024


@pytest.mark.skipif(not (FRESH/"challenge/results.json").exists(),reason="challenge not yet scored")
def test_measured_previews():
    from pBrain.predict import current_checkpoint, cancellation_checkpoint, selected_checkpoint
    evidence=read(FRESH/"challenge/results.json")
    for seed in SEEDS:
        for arm,fn in [("reference",selected_checkpoint),("control",cancellation_checkpoint),
                       ("candidate",current_checkpoint)]:
            actual=next(r for r in evidence["records"]+evidence["reference"]
                        if r["arm"]==arm and r["seed"]==seed)
            assert actual["weights"]==sha(fn(seed))



@pytest.mark.skipif(not CHOICE.exists(), reason="no local decision")
def test_current_preview_uses_verified_choice():
    from pBrain.predict import current_checkpoint, operation_checkpoint, selected_checkpoint
    choice = read(CHOICE)
    assert choice["selected"] == ("v5" if choice["passed"] else "v4")
    for seed in SEEDS:
        expected = operation_checkpoint(seed) if choice["passed"] else selected_checkpoint(seed)
        if recovery.CHOICE.is_file() and read(recovery.CHOICE)["passed"]:
            from pBrain.predict import recovery_checkpoint
            expected = recovery_checkpoint(seed)
        assert current_checkpoint(seed) == expected


@pytest.mark.skipif(not (FRESH/"challenge/results.json").exists(), reason="no challenge journal")
def test_fresh_group_totals_and_pairs():
    from pBrain.operation_report import ROLES, matched, pool
    from pBrain.operation_report import bench
    cohort_data = bench.cohort_data
    gold, _ = cohort_data("challenge")
    result = read(FRESH/"challenge/results.json")
    for arm in ROLES:
        details = matched(gold, arm)
        records = [r for r in result["records"] + result["reference"] if r["arm"] == arm]
        totals = pool(records)
        assert (totals["n"], totals["events"], totals["negatives"]) == (1080, 270, 540)
        assert sum(c["n"] for c in details["pairs"].values()) == 132
        assert sum(c["false"] for c in details["groups"].values()) == totals["false"]
        assert sum(c["exact"] for c in details["groups"].values()) == totals["exact"]
        for c in details["pairs"].values():
            assert c["both_exact"] <= c["correct_creation_and_no_call"] <= c["n"]


@pytest.mark.skipif(not recovery.CHOICE.is_file(), reason="no local recovery decision")
def test_second_pass_is_paired_and_the_holdout_is_unchanged():
    from pBrain import recovery_train
    choice = recovery_select.decision()
    assert choice == read(recovery.CHOICE)
    assert choice["controls"] == controls()
    assert choice["parents"] == read(CHOICE)["weights"]
    assert choice["challenge_sha256"] == read(CHOICE)["challenge_sha256"]
    assert read(recovery_train.MANIFEST)["recovery_overlap"] == 0
    assert choice["selected"] == ("v5.1" if all(choice["checks"].values()) else "v5")
    for seed in SEEDS:
        m = recovery_train.verify(seed)
        assert m["steps"] == 256 and m["examples"] == 16384
        assert m["control"] == verify(seed)["weights"]
        assert m["weights"] == choice["weights"][str(seed)]


def test_recovery_requires_both_accuracy_and_false_call_guards():
    earlier = {k:dict(exact=3,add_event=3,false=-3) for k in ("val","stress","intent")}
    known = {k:dict(cohort=k,records=[
        dict(seed=s,arm=arm,n=100,calls=50,events=25,negatives=50,
             exact=85+i,add_event=20+i,false=3-i)
        for s in SEEDS for i,arm in enumerate(["control","candidate"])]) for k in earlier}
    assert not recovery_select.criteria(known,9,earlier)[0]["event_gain"]
    known["intent"]["records"][1]["add_event"] += 1
    assert all(recovery_select.criteria(known,9,earlier)[0].values())
    known["intent"]["records"][1]["false"] += 2
    assert not recovery_select.criteria(known,9,earlier)[0]["intent_limit_false"]
