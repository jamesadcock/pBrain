import pytest

from pBrain.common import DATA, read
from pBrain.confirm import choose, trials
from pBrain.confirm_eval import journal


def test_order():
    ts = list(trials())
    assert len({t["run"] for t in ts}) == 15
    assert [t["model"] for t in ts[::5]] == ["dense", "mqa", "mamba2"]
    for seed in (17, 29, 43):
        for epoch in range(3):
            groups = read(DATA / f"{seed}-{epoch}-batches.json")
            seq = read(DATA / f"{seed}-{epoch}-order.json")
            assert [x for g in groups for x in g] == seq and len(set(seq)) == 24000
            assert sum(read(DATA / f"{seed}-{epoch}-labels.json")) == 411343


def test_policy():
    base = {
        "exact": 1500,
        "n": 3000,
        "false": 300,
        "negatives": 750,
        "p50_ns": 30,
        "mean_peak_bytes": 10,
    }
    fast = dict(base, exact=1440, false=307, p50_ns=10)
    assert choose({"a": base, "b": fast})["selected"] == "b"
    for change in (
        {"exact": 1439},
        {"false": 308},
        {"p50_ns": 30, "mean_peak_bytes": 11},
    ):
        assert choose({"a": base, "b": {**fast, **change}})["selected"] == "a"


def test_disposable_final_eval(tmp_path):
    fake = [{"id": str(i), "prompt": f"example {i}"} for i in range(5)]
    path = tmp_path / "fake.sqlite"
    calls = []

    def generate(prompt):
        assert prompt not in calls
        calls.append(prompt)
        return {"text": prompt, "ended": True}

    def interrupted(prompt):
        if len(calls) == 2:
            raise InterruptedError
        return generate(prompt)

    with pytest.raises(InterruptedError):
        journal(path, "A", fake, interrupted)
    assert len(calls) == 2
    results = journal(path, "A", fake, generate)
    assert calls == [r["prompt"] for r in fake] and len(results) == 5
    assert journal(path, "A", fake, generate) == results and len(calls) == 5
    for binding, gold in (("B", fake), ("A", fake[::-1]), ("A", fake + fake)):
        with pytest.raises(ValueError):
            journal(path, binding, gold, generate)
