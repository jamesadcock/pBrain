import torch
from torch.nn import functional as F
from pBrain.local import Depthwise
from pBrain.stack import build


@torch.inference_mode()
def test_impulse():
    conv = Depthwise(1, False)
    conv.weight[:, 0] = torch.tensor([1.0, 2.0, 4.0, 8.0])
    x = torch.tensor([[[1.0], [0.0], [0.0], [0.0], [0.0]]])
    history = torch.zeros(1, 3, 1)
    assert conv(x, history)[0].flatten().tolist() == [8.0, 4.0, 2.0, 1.0, 0.0]
    for i, value in enumerate((8.0, 4.0, 2.0, 1.0, 0.0)):
        y, history = conv(x[:, i : i + 1], history)
        assert y.item() == value


@torch.inference_mode()
def test_local():
    model = build("conv_mqa").eval()
    assert sum(p.numel() for p in model.parameters()) == 10108160
    assert [i + 1 for i, b in enumerate(model.blocks) if b.kind == "Q"] == [4, 8, 12]
    cache = model.cache(2, 17)
    assert "".join(b.kind for b in cache.layers) == "CCCQ" * 3
    assert cache.contributions(4) == {
        "C": 9 * 3 * 256 * 4 * 2,
        "Q": 3 * 2 * 64 * 4 * 4 * 2,
    }
    assert (
        cache.contributions(5)["Q"] - cache.contributions(4)["Q"] == 3 * 2 * 64 * 4 * 2
    )
    x = torch.randint(0, 815, (2, 17))
    y = model(x)
    torch.testing.assert_close(y[0, :4], model(x[:1, :4])[0], atol=1e-5, rtol=1e-4)
    for n in (1, 2, 3, 4, 7):
        cache.reset()
        z, _ = model.prefill(x[:, :n], cache)
        torch.testing.assert_close(z, y[:, n - 1], atol=1e-5, rtol=1e-4)
        for j in range(n, 17):
            z, _ = model.decode(x[:, j : j + 1], cache)
            torch.testing.assert_close(z, y[:, j], atol=1e-5, rtol=1e-4)
    b = model.blocks[0]
    a, _, v = b.mixer.input(b.norm1(model.embedding(x[:, -3:]))).chunk(3, -1)
    torch.testing.assert_close(cache.layers[0].history, F.silu(a) * v)
    cache.reset()
    assert all(not h.history.any() for h in cache.layers if h.kind == "C")
