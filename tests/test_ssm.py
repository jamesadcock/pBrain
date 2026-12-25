import math

import pytest
import torch

from pBrain.common import REPORT, atomic, source
from pBrain.ssm import Mixer, sequential


def test_hand():
    # Half the previous value, add x * B, then read with C.
    x = torch.tensor([[[[2.0], [3.0]]]])
    y, h = sequential(
        x,
        torch.ones_like(x) * 2,
        torch.ones_like(x) * 3,
        torch.ones(1, 1, 2),
        torch.tensor([-math.log(2)]),
        torch.full((1, 1, 1, 1), 4.0),
    )
    assert y.flatten().tolist() == [18.0, 27.0] and h.item() == 9.0


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_oracle(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip()
    torch.manual_seed(17)
    m = Mixer().to(device)
    atol, rtol = (1e-5, 1e-4) if device == "cpu" else (2e-4, 1e-3)
    maximum = {}

    def compare(name, a, b):
        maximum[name] = max(
            maximum.get(name, 0), (a.detach() - b.detach()).abs().max().item()
        )
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)

    for batch in (1, 2):
        for n in (1, 3, 4, 31, 32, 33, 65, 129):
            x = torch.randn(batch, n, 256, device=device, requires_grad=True)
            h = torch.randn(batch, 3, 576, device=device, requires_grad=True)
            s = (torch.randn(batch, 8, 64, 32, device=device) * 0.01).requires_grad_()
            args = [x, h, s, *m.parameters()]
            ref = m.scan(x, h, s, True)
            out = m.scan(x, h, s)
            for k, a, b in zip(("output", "history", "state"), out, ref):
                compare(k, a, b)
            probe = torch.randn_like(out[0][:, -1])

            def gradients(triple):
                return torch.autograd.grad((triple[0][:, -1] * probe).mean(), args)

            actual = gradients(out)
            expected = gradients(ref)
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                compare("input_grad" if i < 3 else "parameter_grad", a, b)
            if n == 33:
                assert actual[0][:, 0].abs().max() > 0
            if n == 65:
                with torch.no_grad():
                    y = x.detach().clone()
                    y[:, -1] += 5
                    compare("causality", m.scan(y, h, s)[0][:, :-1], out[0][:, :-1])
                    y1, h1, s1 = m.scan(x[:, :31], h, s)
                    y2, h2, s2 = m.scan(x[:, 31:], h1, s1)
                    compare("split", torch.cat((y1, y2), 1), out[0])
                    compare("split_state", s2, out[2])
                    compare("split_history", h2, out[1])
    with torch.no_grad():
        m.dt_bias[::2].fill_(80)
        m.dt_bias[1::2].fill_(-80)
        for a, b in zip(m.scan(x, h, s), m.scan(x, h, s, True)):
            assert torch.isfinite(a).all()
            compare("extreme_dt", a, b)
    print(device, maximum)
    atomic(
        REPORT / f"oracle-{device}.json",
        dict(source=source("mamba2"), maximum=maximum, atol=atol, rtol=rtol),
    )
