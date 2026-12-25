import torch
from pBrain.stack import build
from pBrain.common import REPORT, atomic, source


@torch.inference_mode()
def test_hybrid():
    torch.manual_seed(17)
    model = build("hybrid").eval()
    assert sum(p.numel() for p in model.parameters()) == 10121480
    cache = model.cache(1, 129)
    pattern = "".join(b.kind for b in cache.layers)
    assert pattern == "CSCQ" * 3
    assert [i + 1 for i, (a, b) in enumerate(zip(pattern, "CCCQ" * 3)) if a != b] == [
        2,
        6,
        10,
    ]
    tensors = [v for layer in cache.layers for v in vars(layer).values()]
    assert len({t.data_ptr() for t in tensors}) == len(tensors) == 15
    assert cache.contributions(128) == dict(
        C=6 * 3 * 256 * 4, S=3 * (512 * 32 + 3 * 576) * 4, Q=3 * 2 * 64 * 128 * 4
    )
    assert cache.contributions(129) == dict(C=18432, S=217344, Q=129 * 1536)
    x = torch.randint(0, 815, (1, 129))
    y = model(x)
    errors = []
    for cuts in [(31, 32, 33, 127, 128, 129), range(1, 130)]:
        cache.reset()
        for end in cuts:
            chunk = x[:, cache.pos : end]
            z, _ = (model.decode if chunk.size(1) == 1 else model.prefill)(chunk, cache)
            errors.append((z - y[:, end - 1]).abs().max().item())
            torch.testing.assert_close(z, y[:, end - 1], atol=1e-5, rtol=1e-4)
    cache.reset()
    assert cache.pos == 0
    for layer in cache.layers:
        if layer.kind != "Q":
            assert not layer.history.any()
        if layer.kind == "S":
            assert not layer.hidden.any()
    short = torch.tensor([[1, 72, 2]])
    torch.testing.assert_close(
        model.prefill(short, cache)[0], model(short)[:, -1], atol=1e-5, rtol=1e-4
    )
    atomic(
        REPORT / "hybrid-parity.json",
        dict(
            source=source("hybrid"),
            max_error=max(errors),
            checks=len(errors),
            storages=len(tensors),
        ),
    )
