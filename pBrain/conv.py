"""Local gated mixer with three prior gated vectors per layer."""

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F
from .local import Depthwise
from .stack import projection


@dataclass
class History:
    kind: ClassVar[str] = "C"
    history: torch.Tensor

    def reset(self):
        self.history.zero_()

    def live(self, pos):
        return self.history.nbytes


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = projection(256, 768)
        self.conv = Depthwise(256, False)
        self.out = projection(256, 256, True)

    def allocate(self, batch, capacity, device):
        return History(torch.zeros(batch, 3, 256, device=device))

    def forward(self, u, rope, pos, cache):
        a, b, v = self.input(u).chunk(3, -1)
        history = u.new_zeros(len(u), 3, 256) if cache is None else cache.history
        y, next_history = self.conv(F.silu(a) * v, history)
        if cache is not None:
            cache.history.copy_(next_history)
        return self.out(F.silu(b) * y)
