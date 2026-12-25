"""The v3 trial must preserve its parent, keep the challenge blind and pair every seed."""
from collections import Counter
import random

import pytest

from pBrain.common import read, sha
from pBrain.confirm import SEEDS
from pBrain.data import rows
from pBrain.event_data import POSITIVE, contrast, style
from pBrain.event_select import HOLDOUT, RESERVATION, compare, criteria, reserve
from pBrain.event_train import BASE, CORPUS, PLAN, control, controls, schedule, verify, STEPS, BATCH

import score


def test_training_triplets_keep_literal_arguments():
    rng = random.Random(3041)
    counts = Counter()
    for row in rows("train"):
        target = row["target"]
        tool = target["tool"]
        if tool not in POSITIVE or counts[tool] >= 80:
            continue
        counts[tool] += 1
        full, missing, unsupported = contrast(rng, tool, target["args"])
        styled = style(rng, full)
        assert all(str(v) in styled.lower() for v in target["args"].values())
        assert len({full, missing, unsupported}) == 3
        if tool == "add_event":
            assert sum(v in missing for v in target["args"].values()) == 2
    assert counts == {t: 80 for t in POSITIVE}


def test_matched_controls_and_frozen_challenge():
    if not RESERVATION.exists():
        pytest.skip("local experiment data unavailable")
    plan = read(PLAN)
    assert plan["controls"] == controls() == {str(s):sha(control(s)) for s in SEEDS}
    assert plan["corpus"] == sha(CORPUS)
    assert plan["steps"] * plan["batch"] == sum(plan["kinds"].values()) == 65536
    assert 0 < plan["max_length"] <= 128
    reservation = reserve(verify_only=True)
    assert reservation["prompts"] == sha(HOLDOUT)
    assert all(n == 0 for n in reservation["overlap"].values())
    assert reservation["counts"]["add_event"] == 60


def test_seed_order_repeats_without_replacement():
    data = {str(i): ([1, 2, 3], [-100, 4, 5]) for i in range(BATCH * 3)}
    a = schedule(SEEDS[0], data)
    assert a == schedule(SEEDS[0], data)
    assert a != schedule(SEEDS[1], data)
    assert a["labels"] == [2*BATCH]*3
    assert Counter(k for b in a["batches"] for k in b) == Counter(data.keys())


def cohort(name):
    records = []
    for seed in SEEDS:
        for arm, gain in (("control", 0), ("candidate", 1)):
            records.append(dict(arm=arm, seed=seed, n=40, events=10, negatives=12, calls=28,
                                exact=21+gain, add_event=3+gain, actions=14+gain,
                                false=0 if name == "val" else 3-gain))
    return dict(cohort=name, records=records)


def test_calendar_rule_cannot_trade_more_false_calls_for_accuracy():
    val, stress = cohort("val"), cohort("stress")
    assert all(criteria(val, stress).values())
    val["records"][1]["false"] = 1
    assert not criteria(val, stress)["validation_false"]
    val["records"][3]["exact"] = 21
    assert not criteria(val, stress)["validation_each_seed"]
    stress["records"][1]["false"] = 5
    assert not criteria(val, stress)["stress_false"]
    stress["records"][1]["add_event"] = 1
    assert not criteria(val, stress)["stress_events"]
    with pytest.raises(ValueError, match="wrong selection data"):
        criteria(val, cohort("challenge"))


def test_incomplete_or_unpaired_trials_are_rejected():
    bad = cohort("val")
    bad["records"][-1]["n"] += 1
    with pytest.raises(ValueError, match="unpaired"):
        compare(bad)
    with pytest.raises(ValueError, match="missing"):
        compare(dict(records=bad["records"][:-1]))


def test_each_new_model_has_its_own_weights_and_budget():
    if not all((BASE/f"seed-{s}/training.json").exists() for s in SEEDS):
        pytest.skip("training results unavailable")
    weights = []
    for seed in SEEDS:
        training = verify(seed)
        assert training["steps"] == STEPS
        assert training["examples"] == STEPS * BATCH
        assert training["control"] == sha(control(seed))
        assert training["weights"] != training["control"]
        assert training["inputs"] == read(PLAN)["inputs"]
        assert training["labels"] == read(PLAN)["labels"]
        assert len(score.load(BASE/f"seed-{seed}/history.jsonl")) == STEPS
        weights.append(training["weights"])
    assert len(set(weights)) == len(SEEDS)



def test_frozen_selection_and_preview_match_the_evaluated_weights():
    from pBrain.event_bench import CHOICE
    from pBrain.event_select import decision
    from pBrain.predict import selected_checkpoint

    if not CHOICE.exists():
        pytest.skip("paired benchmarks unavailable")
    choice = read(CHOICE)
    assert choice == decision()
    for seed in SEEDS:
        expected = "weights" if choice["passed"] else "controls"
        assert sha(selected_checkpoint(seed)) == choice[expected][str(seed)]


def test_verified_calendar_deltas_match_prediction_counts():
    from pBrain.event_bench import BENCH
    from pBrain.event_report import NAMES, combine

    if not (BENCH/"challenge/results.json").exists():
        pytest.skip("challenge not scored")
    for name in NAMES:
        result = combine(name)
        a, b = [result["arms"][arm] for arm in ("control", "candidate")]
        switches = result["diagnostic"]["changes"]
        assert switches["events_gained"] - switches["events_lost"] == b["add_event"] - a["add_event"]
        assert switches["prevented"] - switches["introduced"] == a["false"] - b["false"]
        assert sum(change["gained"] - change["lost"] for change in result["changes"]) == b["exact"] - a["exact"]

