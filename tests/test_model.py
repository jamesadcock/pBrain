import pytest
import torch

from pBrain.model import DEBUG, Dense, attention, groups


@pytest.mark.parametrize("offset,t", [(0, 1), (0, 13), (7, 1), (3, 5)])
def test_attention(offset, t):
    q, k, v = [torch.randn(2, 4, n, 64) for n in (t, t + offset, t + offset)]
    torch.testing.assert_close(
        attention(q, k, v, offset),
        attention(q, k, v, offset, True),
        atol=1e-5,
        rtol=1e-4,
    )


@torch.inference_mode()
def test_cache():
    m = Dense(DEBUG).eval()
    assert m.output_weight is m.embedding.weight
    params = [p for g in groups(m) for p in g["params"]]
    assert len(set(map(id, params))) == len(params)
    x = torch.randint(0, 815, (2, 17))
    y = m(x)
    torch.testing.assert_close(m(x[:1, :9]), y[:1, :9])
    c = m.cache(2, 17)
    for split in [1, 6, 16]:
        c.reset()
        assert c.sizes()["live"] == 0
        z, _ = m.prefill(x[:, :split], c)
        torch.testing.assert_close(z, y[:, split - 1])
        for i in range(split, 17):
            z, _ = m.decode(x[:, i : i + 1], c)
            torch.testing.assert_close(z, y[:, i], atol=1e-5, rtol=1e-4)
        with pytest.raises(ValueError):
            m.decode(x[:, :1], c)
        x = x.flip(0)
        y = y.flip(0)
