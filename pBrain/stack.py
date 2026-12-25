"""Mixed stacks use the same tied head, residual layout, RoPE and decoding as dense."""

import math
from importlib import import_module
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
from .common import config
from .model import Dense, dense_shape

MODULES = {"Q": "query", "S": "ssm", "C": "conv"}


def projection(n, m, residual=False):
    layer = nn.Linear(n, m, bias=False)
    nn.init.normal_(layer.weight, std=0.02 / math.sqrt(24) if residual else 0.02)
    return layer


class Layer(nn.Module):
    def __init__(self, kind, width, hidden):
        super().__init__()
        self.kind = kind
        self.norm1 = nn.RMSNorm(width, eps=1e-5)
        self.norm2 = nn.RMSNorm(width, eps=1e-5)
        self.mixer = import_module("." + MODULES[kind], __package__).Mixer()
        self.up = projection(width, hidden)
        self.down = projection(hidden, width, True)

    def forward(self, x, rope, pos, state):
        x = x + self.mixer(self.norm1(x), rope, pos, state)
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class State:
    def __init__(self, model, batch, capacity):
        self.batch = batch
        self.capacity = capacity
        self.layers = [
            b.mixer.allocate(batch, capacity, model.cos.device) for b in model.blocks
        ]
        self.reset()

    def reset(self):
        self.pos = 0
        for layer in self.layers:
            layer.reset()

    def contributions(self, pos=None):
        pos = self.pos if pos is None else pos
        totals = Counter()
        for layer in self.layers:
            totals[layer.kind] += layer.live(pos)
        return dict(totals)

    def sizes(self):
        return dict(
            live=sum(self.contributions().values()),
            reserved=sum(self.contributions(self.capacity).values()),
        )


class Stack(Dense):
    def __init__(self, name):
        cfg = config()
        pattern = cfg.patterns[name]
        super().__init__(
            dense_shape(), lambda i, s: Layer(pattern[i], s.width, cfg.ffn[pattern[i]])
        )

    def cache(self, batch=1, capacity=128):
        if not 0 < capacity <= len(self.cos):
            raise ValueError("invalid capacity")
        return State(self, batch, capacity)


def build(name):
    return Dense() if name == "dense" else Stack(name)
