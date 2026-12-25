"""Portable FP32 recurrence. Inputs are [batch, heads, time, channels]."""

import math
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from .local import Depthwise
from .stack import projection


def step(x, b, c, dt, a, state):
    decay = (dt * a).exp()[..., None, None]
    state = decay * state + (dt[..., None] * x).unsqueeze(-1) * b.unsqueeze(-2)
    return (state * c.unsqueeze(-2)).sum(-1), state


def sequential(x, b, c, dt, a, state):
    result = []
    for j in range(x.size(2)):
        y, state = step(x[:, :, j], b[:, :, j], c[:, :, j], dt[:, :, j], a, state)
        result.append(y)
    return torch.stack(result, 2), state


CHUNK = 32


def chunked(x, b, c, dt, a, state):
    ys = []
    for i in range(0, x.size(2), CHUNK):
        u, v, w, t = (z[:, :, i : i + CHUNK] for z in (x, b, c, dt))
        l = t * a[:, None]
        n = l.size(-1)
        # Segment (j, i] excludes the write. Sum only the eligible log decays,
        # avoiding both differences of large prefixes and division by decays.
        idx = torch.arange(n, device=x.device)
        below = idx[:, None] > idx[None, :]
        segments = (l[..., None] * below).cumsum(-2)
        decay = segments.masked_fill(idx[:, None] < idx[None, :], -torch.inf).exp()
        initial = l.cumsum(-1).exp()
        writes = t[..., None] * u
        y = ((w @ v.transpose(-1, -2)) * decay) @ writes
        y = y + initial[..., None] * (w @ state.transpose(-1, -2))
        state = initial[:, :, -1, None, None] * state + (
            (writes * decay[:, :, -1, :, None]).transpose(-1, -2) @ v
        )
        ys.append(y)
    return torch.cat(ys, dim=2), state


@dataclass
class Recurrent:
    kind: ClassVar[str] = "S"
    history: torch.Tensor
    hidden: torch.Tensor

    def reset(self):
        self.history.zero_()
        self.hidden.zero_()

    def live(self, pos):
        return self.history.nbytes + self.hidden.nbytes


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = projection(256, 1096)
        self.conv = Depthwise(576, True)
        self.A_log = nn.Parameter(torch.empty(8).uniform_(1, 16).log())
        dt = torch.empty(8).uniform_(math.log(0.001), math.log(0.1)).exp()
        self.dt_bias = nn.Parameter(dt.expm1().log())
        self.Dskip = nn.Parameter(torch.ones(8))
        self.norm = nn.RMSNorm(512, eps=1e-5)
        self.out = projection(512, 256, True)

    def allocate(self, batch, capacity, device):
        return Recurrent(
            torch.zeros(batch, 3, 576, device=device),
            torch.zeros(batch, 8, 64, 32, device=device),
        )

    def scan(self, u, history, state, oracle=False):
        batch, n, _ = u.shape
        z, raw, delta = self.input(u).split((512, 576, 8), dim=-1)
        filtered, history = self.conv(raw, history)
        x, b, c = F.silu(filtered).split((512, 32, 32), dim=-1)
        x = x.view(batch, n, 8, 64).transpose(1, 2)
        b, c = b[:, None], c[:, None]
        dt = F.softplus(delta + self.dt_bias).transpose(1, 2)
        a = -self.A_log.exp()
        if oracle:
            y, state = sequential(x, b, c, dt, a, state)
        elif n == 1:
            y, state = step(x[:, :, 0], b[:, :, 0], c[:, :, 0], dt[:, :, 0], a, state)
            y = y.unsqueeze(2)
        else:
            y, state = chunked(x, b, c, dt, a, state)
        y = (y + self.Dskip[:, None, None] * x).transpose(1, 2).reshape(batch, n, 512)
        return self.out(self.norm(y * F.silu(z))), history, state

    def forward(self, u, rope, pos, cache):
        initial = self.allocate(len(u), 0, u.device) if cache is None else cache
        y, h, s = self.scan(u, initial.history, initial.hidden)
        if cache is not None:
            cache.history.copy_(h)
            cache.hidden.copy_(s)
        return y
