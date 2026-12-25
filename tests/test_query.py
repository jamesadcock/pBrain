import pytest
import torch
from pBrain.model import Dense, attention
from pBrain.query import shared
from pBrain.stack import build
from pBrain.common import RUNS, REPORT, read, source, atomic
from pBrain.train import load


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_shared(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip()
    for pos, t in [(0, 9), (3, 4), (7, 1)]:
        q, k, v = [
            torch.randn(2, h, n, 64, device=device, requires_grad=True)
            for h, n in [(4, t), (1, pos + t), (1, pos + t)]
        ]
        a = shared(q, k, v, pos)
        b = attention(q, k.repeat(1, 4, 1, 1), v.repeat(1, 4, 1, 1), pos, True)
        g = torch.randn_like(a)
        tol = (
            dict(atol=2e-4, rtol=1e-3)
            if device == "mps"
            else dict(atol=1e-5, rtol=1e-4)
        )
        torch.testing.assert_close(a, b, **tol)
        torch.testing.assert_close(
            torch.autograd.grad(a, (q, k, v), g),
            torch.autograd.grad(b, (q, k, v), g),
            **tol,
        )
        assert k.expand(-1, 4, -1, -1).stride(1) == 0


@torch.inference_mode()
def test_padded():
    model = build("mqa")
    x = torch.randint(0, 815, (2, 14))
    x[0, 7:] = 0
    y = model(x)
    cache = model.cache(2, 128)
    assert all(layer.data.shape == (2, 2, 1, 128, 64) for layer in cache.layers)
    for n in [1, 4, 7, 14]:
        z, _ = model.prefill(x[:, cache.pos : n], cache)
        torch.testing.assert_close(z, y[:, n - 1], atol=1e-5, rtol=1e-4)
    cache.reset()
    torch.testing.assert_close(
        model.prefill(x[:, :2], cache)[0], y[:, 1], atol=1e-5, rtol=1e-4
    )


@torch.inference_mode()
def test_dense_regression():
    path = RUNS / "dense-screen-17-mps"
    if not (path / "probe.pt").exists():
        pytest.skip()
    probe = load(path / "probe.pt")
    model = Dense().eval()
    model.load_state_dict(load(path / "model.pt"))
    z = model(probe["ids"])[:, -1]
    torch.testing.assert_close(z, probe["logits"], atol=2e-4, rtol=1e-3)
    err = (z - probe["logits"]).abs().max().item()
    assert err == read(path / "training.json")["export_error"]
    if not (REPORT / "dense-regression.json").exists():
        atomic(
            REPORT / "dense-regression.json", dict(runtime_source=source(), error=err)
        )
