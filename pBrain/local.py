"""Causal four-tap cross-correlation with explicit three-sample history."""

import torch
from torch import nn


class Depthwise(nn.Module):
    def __init__(self, channels, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(4, channels).uniform_(-0.5, 0.5))
        self.bias = nn.Parameter(torch.zeros(channels)) if bias else None

    def forward(self, x, history):
        n = x.size(1)
        full = torch.cat((history, x), dim=1)
        # Vectorise over channels, rows and all positions. Never replay a prefix.
        w0, w1, w2, w3 = self.weight.unbind()
        y = (
            full[:, :n] * w0
            + full[:, 1 : n + 1] * w1
            + full[:, 2 : n + 2] * w2
            + x * w3
        )
        if self.bias is not None:
            y = y + self.bias
        return y, full[:, -3:].clone()
