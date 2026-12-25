"""Check that a validation improvement cannot hide increased false calls."""
import pytest

from pBrain import instruction_select as select


def fixture():
    sets = {}
    for name in select.bench.KNOWN:
        rows = []
        for seed in select.SEEDS:
            for arm in select.bench.ARMS:
                rows.append(dict(arm=arm, seed=seed, n=100, events=25, calls=50, negatives=50,
                                 exact=90, add_event=23, false=3))
        sets[name] = dict(cohort=name, records=rows)
    return sets


def test_strict_reduction_and_combined_wording_counts():
    data = fixture()
    checks, _ = select.criteria(data, 9)
    assert {k for k, ok in checks.items() if not ok} == {"wording_false"}
    data["operations"]["records"][3]["false"] -= 2
    data["intent"]["records"][1]["false"] += 1
    checks, deltas = select.criteria(data, 9)
    assert all(checks.values())
    assert deltas["operations"]["false"] == -2
    assert not select.criteria(data, 8)[0]["manual"]


@pytest.mark.parametrize("field,bad", [("exact",-1), ("add_event",-1), ("false",1)])
@pytest.mark.parametrize("name", ["val","intent"])
def test_each_regression_blocks_selection(field, bad, name):
    data = fixture()
    data["operations"]["records"][5]["false"] -= 1
    assert all(select.criteria(data, 9)[0].values())
    data[name]["records"][3][field] += bad
    assert not all(select.criteria(data, 9)[0].values())


def test_no_challenge_or_unmatched_records():
    sets = fixture()
    with pytest.raises(ValueError, match="development"):
        select.criteria(dict(sets, challenge={}), 9)
    sets["intent"]["records"][1]["seed"] = 43
    with pytest.raises(ValueError, match="seed set"):
        select.criteria(sets, 9)
    sets = fixture()
    sets["val"]["records"][1]["negatives"] -= 1
    with pytest.raises(ValueError, match="denominators"):
        select.criteria(sets, 9)

