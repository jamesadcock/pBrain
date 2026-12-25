"""Check descriptive reporting on small, disposable examples only."""

import json

import pytest

from pBrain.confirmed import (
    METRICS, NAMES, SEEDS, aggregate, distribution, errors, frontier, score,
)


def test_report_requires_three_finite_values():
    assert distribution([5, 3, 4]) == {"values": [5, 3, 4], "mean": 4, "sd": 1}
    for values in ([1, 2], [0, 1, float("nan")], [1, 2, 3, 4]):
        with pytest.raises(ValueError):
            distribution(values)


def test_pairing_by_seed_and_request_id():
    records, missed = [], {}
    for i, name in enumerate(NAMES):
        for j, seed in enumerate(SEEDS):
            row = {key: 0.0 for key in METRICS}
            row.update(model=name, seed=seed, exact_pct=50 + i * j)
            records.append(row)
            missed[name, seed] = {"same", str(seed)} if i == 0 else {"same", "other"}
    summary, paired = aggregate(records[::-1], missed)
    assert summary[NAMES[0]]["always_failed"] == 1
    assert summary[NAMES[1]]["always_correct"] == 998
    assert len(paired) == 10
    pair = paired[f"{NAMES[0]} → {NAMES[1]}"]
    assert pair["stats"]["exact_pct"] == distribution([0, 1, 2])
    assert all(r["gained"] == r["lost"] == 1 for r in pair["differences"])
    with pytest.raises(ValueError):
        aggregate(records + records[:1], missed)


def test_failure_categories_do_not_double_count():
    target = {"tool": "set_timer", "args": {"minutes": 13}}
    other = {"tool": "set_timer", "args": {"minutes": 12}}
    decline = {"tool": "unsupported", "args": {}}

    def trace(gold, response, ended=True):
        pred = {"text": json.dumps(response), "ended": ended}
        row = dict(target=gold, prediction=pred)
        return dict(**row, flags=score.assess(row, pred))

    result = errors([
        trace(target, other),
        trace(decline, target, False),
        trace(target, target, False),
        trace(target, None),
    ])
    assert result["categories"] == {
        "arguments": 1, "wrong_tool": 1, "schema": 1,
        "termination": 1, "unsupported_false": 1,
    }
    assert result["wrong_fields"] == {"minutes": 1}


def test_frontier_respects_minimisation_and_ties():
    observations = {
        "fast": (65, 12, 320),
        "duplicate": (65, 12, 320),
        "accurate": (70, 14, 330),
        "small": (60, 14, 310),
        "dominated": (65, 13, 320),
    }
    assert frontier(observations) == ["fast", "duplicate", "accurate", "small"]
