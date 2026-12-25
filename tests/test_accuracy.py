"""Invariants of the validation-only MQA training comparison."""
from collections import Counter
import json
import runpy

import pytest

from pBrain.accuracy import BASE, PLAN, SEEDS, candidate, control, read, sha
from pBrain.accuracy_review import grade, paired
from pBrain.common import ROOT
from pBrain.data import record, rows, tokenizer
from pBrain.variation import rephrase
import score
from make_data import normalise


def test_rephrase_preserves_slots_and_targets():
    tok = tokenizer()
    seen = Counter()
    for row in rows("train"):
        family = row["family"]
        if seen[family] >= 12:
            continue
        seen[family] += 1
        gold = [x for x in record(tok,row)[1] if x != -100]
        for epoch in range(3):
            text = rephrase(row,epoch)
            assert text == rephrase(row,epoch)
            for value in row["target"]["args"].values():
                assert str(value) in text
            labels = record(tok,dict(row,prompt=text))[1]
            assert [x for x in labels if x != -100] == gold
    assert len(seen) == 40


def test_separate_folders_and_heldout_prompts():
    for seed in SEEDS:
        assert not candidate(seed).is_relative_to(control(seed))
    extra = runpy.run_path(str(ROOT/"tests/independent_commands.py"))["build"]()
    assert len(score.index(extra)) == len(extra) == 160
    assert all(score.valid(g["target"]) for g in extra)
    assert set(Counter(g["target"]["tool"] for g in extra).values()) == {20}
    def texts(rs):
        return {normalise(g["prompt"]) for g in rs}
    heldout = texts(extra)
    validation = texts(rows("val"))
    assert not (heldout & (texts(rows("train")) | validation))
    if PLAN.exists():
        for epoch,view in enumerate(read(PLAN)["views"]):
            p=BASE/f"prompts-{epoch}.json"
            assert sha(p) == view["sha256"]
            assert not set(map(normalise, read(p).values())) & (heldout | validation)


def test_strict_pairing_and_false_calls():
    gold = [{"id":str(i),"prompt":"x","target":{"tool":k,"args":{}}}
            for i,k in enumerate(("clarify","unsupported"))]
    correct = [dict(id=g["id"], text=json.dumps(g["target"]), ended=True) for g in gold]
    wrong = [dict(correct[0], text='{"tool":"set_timer","args":{"minutes":5}}',ended=False),
             dict(correct[1], ended=False)]
    a,b=grade(gold,wrong),grade(gold,correct)
    assert a[0]["false"]==1 and a[0]["exact"]==0 and b[0]["exact"]==2
    assert paired(17,a,b)["gained"] == ["0","1"]
    with pytest.raises(ValueError,match="unpaired"):
        grade(gold,correct[::-1])
    with pytest.raises(ValueError,match="unpaired"):
        grade(gold,correct[:1])



def test_noise_keeps_arguments_and_is_reproducible():
    from pBrain.refine import rephrase as noisy

    samples = {}
    for row in rows("train"):
        samples.setdefault(row["family"], row)
    assert len(samples) == 40
    for row in samples.values():
        for epoch in range(3):
            text = noisy(row, epoch)
            assert text == noisy(row, epoch)
            assert all(str(v) in text for v in row["target"]["args"].values())
            # The noisy prompt contains the complete clean view in order.
            tokens = iter(text.split())
            assert all(token in tokens for token in rephrase(row, epoch).split())


def test_selection_enforces_safety_and_every_seed():
    from pBrain.accuracy_select import choose

    def result(scores, false, actions, passed):
        records = []
        for seed, exact in zip(SEEDS, scores, strict=True):
            records.append(dict(arm="control", seed=seed, exact=600, false=30, actions=550))
            records.append(dict(arm="candidate", seed=seed, exact=exact, false=false, actions=actions))
        return dict(records=records, improved=passed)

    balanced = result([700, 720, 735], 10, 660, True)
    unsafe = result([995]*3, 31, 745, False)
    regression = result([920, 600, 999], 0, 580, False)
    tie = result([700, 735, 720], 10, 600, True)
    assert choose([unsafe, regression, tie, balanced]) is balanced
    with pytest.raises(ValueError, match="neither candidate"):
        choose([unsafe, regression])
    with pytest.raises(ValueError, match="inconsistent"):
        choose([dict(unsafe, improved=True)])
    with pytest.raises(ValueError, match="missing"):
        choose([dict(balanced, records=balanced["records"][:-1])])


def test_verified_choices_and_weights():
    from pBrain.accuracy_check import CHOICE
    from pBrain.accuracy_select import selection
    from pBrain.common import RUNS
    from pBrain.predict import checkpoint

    if not CHOICE.exists():
        pytest.skip("run the validation comparison first")
    results = [read(RUNS / f"mqa-accuracy-v{i}" / "validation-decision.json") for i in (1, 2)]
    choice = selection(results)
    assert choice == read(CHOICE)
    for seed in SEEDS:
        assert checkpoint(seed, control=True) == control(seed) / "model.pt"
        assert sha(checkpoint(seed)) == choice["weights"][str(seed)]
    with pytest.raises(ValueError, match="unknown seed"):
        checkpoint(999)

