import pytest
import torch

from pBrain.train import (
    DEBUG,
    Dense,
    gradients,
    load,
    lr,
    record,
    rows,
    run_steps,
    seed_all,
    tokenizer,
)


def fixture():
    tok = tokenizer()
    return {i: record(tok, r) for i, r in enumerate(rows("train")[:16])}


def count(recs):
    return sum(len(y) - y.count(-100) for x, y in recs)


def test_gradients():
    seed_all(17)
    m = Dense(DEBUG)
    recs = list(fixture().values())[:7]
    gradients(m, recs, "cpu", 815, 7, count(recs))
    ref = [p.grad.clone() for p in m.parameters()]
    gradients(m, recs, "cpu", 815, 3, count(recs))
    for p, g in zip(m.parameters(), ref):
        torch.testing.assert_close(p.grad, g, atol=1e-6, rtol=1e-4)
    ids = torch.tensor([recs[0][0]])
    torch.testing.assert_close(m(ids)[..., :815], m(ids, usable=815))


def test_schedule():
    assert [lr(i, 4, 1.0, 0.0, 0.5) for i in range(1, 5)] == pytest.approx(
        [0.5, 1.0, 0.5, 0.0]
    )
    assert lr(19, 375) == 0.0006 and lr(375, 375) == 0.00006


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_resume(tmp_path, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    recs = fixture()
    groups = [[2 * i, 2 * i + 1] for i in range(8)]
    labels = [count([recs[k] for k in g]) for g in groups]
    info = {
        "batch": 2,
        "seed": 17,
        "debug": True,
        "steps": 8,
        "peak": 0.001,
        "floor": 0.0001,
        "device": device,
        "usable": 815,
        "inputs": "a",
    }
    a, b = tmp_path / "a", tmp_path / "b"
    run_steps(a, info, recs, groups, labels, 1)
    run_steps(b, info, recs, groups, labels, 1, stop=3)
    assert load(b / "latest.pt")["next"] == 6
    for change in ({"inputs": "b"}, {"peak": 0.002}):
        with pytest.raises(ValueError):
            run_steps(b, {**info, **change}, recs, groups, labels, 1, resume=True)
    run_steps(b, info, recs, groups, labels, 1, resume=True)
    left, right = [load(p / "latest.pt") for p in (a, b)]
    atol, rtol = (0, 0) if device == "cpu" else (2e-4, 1e-3)
    print(
        device,
        "maximum weight difference",
        max(
            (v - right["model"][k]).abs().max().item() for k, v in left["model"].items()
        ),
    )
    for k in ("model", "optimizer"):
        torch.testing.assert_close(left[k], right[k], rtol=rtol, atol=atol)
    for k in ("schedule", "next"):
        assert left[k] == right[k]
    for k in ("python", "numpy"):
        assert left["rng"][k] == right["rng"][k]
    for k in {"cpu", device}:
        assert torch.equal(left["rng"][k], right["rng"][k])
    assert left["next"] == 16 and sum(r["labels"] for r in left["logs"]) == count(
        recs.values()
    )
    for x, y in zip(left["logs"], right["logs"], strict=True):
        for k in ("loss", "norm"):
            assert x[k] == pytest.approx(y[k], abs=atol, rel=rtol)
        for k in ("step", "order", "lr", "inputs", "labels"):
            assert x[k] == y[k]
