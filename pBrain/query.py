from dataclasses import dataclass
from typing import ClassVar
import torch
from torch import nn
from .model import rotate, attention
from .stack import projection


@dataclass
class KV:
    kind: ClassVar[str] = "Q"
    data: torch.Tensor

    def reset(self):
        # The common offset hides every stale slot until overwritten.
        pass

    def live(self, pos):
        return self.data.nbytes // self.data.shape[-2] * pos


def shared(q, k, v, pos):
    # Zero-stride views retain one physical KV head.
    return attention(q, k.expand(-1, 4, -1, -1), v.expand(-1, 4, -1, -1), pos)


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = projection(256, 384)
        self.out = projection(256, 256, True)

    def allocate(self, batch, capacity, device):
        return KV(torch.empty(2, batch, 1, capacity, 64, device=device))

    def forward(self, x, rope, pos, state):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 6, 64).transpose(1, 2).split((4, 1, 1), dim=1)
        q, k = rotate(q, *rope), rotate(k, *rope)
        if state is not None:
            kv = state.data
            kv[0, :, :, pos : pos + t].copy_(k)
            kv[1, :, :, pos : pos + t].copy_(v)
            k, v = kv[:, :, :, : pos + t].unbind()
        return self.out(shared(q, k, v, pos).transpose(1, 2).reshape(b, t, d))
