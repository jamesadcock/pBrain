import math
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .common import REPORT, atomic, config, source


@dataclass(frozen=True)
class Shape:
    width: int
    head: int
    depth: int
    hidden: int
    vocab: int = 4096


def dense_shape():
    c = config()
    assert c.patterns["dense"] == "A" * 12
    return Shape(c.width, c.head_dim, 12, c.ffn["A"], c.vocab_size)


DEBUG = Shape(96, 32, 3, 256)


class Cache:
    def __init__(self, s, batch, capacity, device):
        self.kv = torch.empty(
            s.depth,
            2,
            batch,
            s.width // s.head,
            capacity,
            s.head,
            device=device,
            dtype=torch.float32,
        )
        self.batch = batch
        self.layers = self.kv
        self.capacity = capacity
        self.reset()

    def reset(self):
        self.pos = 0

    def sizes(self):
        return {
            "live": self.kv.nbytes // self.capacity * self.pos,
            "reserved": self.kv.nbytes,
        }


def rotate(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def attention(q, k, v, offset=0, reference=False):
    if not reference and offset == 0:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if not reference and q.size(-2) == 1:
        return F.scaled_dot_product_attention(q, k, v)
    i = torch.arange(q.size(-2), device=q.device)[:, None] + offset
    mask = torch.arange(k.size(-2), device=q.device) <= i
    if reference:
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
        return logits.masked_fill(~mask, -torch.inf).softmax(-1) @ v
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class Block(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.head = s.head
        self.norm1 = nn.RMSNorm(s.width, eps=1e-5)
        self.norm2 = nn.RMSNorm(s.width, eps=1e-5)
        self.qkv = nn.Linear(s.width, 3 * s.width, bias=False)
        self.out = nn.Linear(s.width, s.width, bias=False)
        self.up = nn.Linear(s.width, s.hidden, bias=False)
        self.down = nn.Linear(s.hidden, s.width, bias=False)
        for layer in (self.qkv, self.up, self.out, self.down):
            std = (
                0.02 / math.sqrt(2 * s.depth)
                if layer in (self.out, self.down)
                else 0.02
            )
            nn.init.normal_(layer.weight, std=std)

    def forward(self, x, rope, pos, kv):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, t, 3, d // self.head, self.head)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        q, k = rotate(q, *rope), rotate(k, *rope)
        if kv is not None:
            kv[0, :, :, pos : pos + t].copy_(k)
            kv[1, :, :, pos : pos + t].copy_(v)
            k, v = kv[:, :, :, : pos + t].unbind()
        x = x + self.out(attention(q, k, v, pos).transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Dense(nn.Module):
    def __init__(self, shape=None, factory=None):
        super().__init__()
        s = self.shape = shape or dense_shape()
        self.embedding = nn.Embedding(
            s.vocab, s.width, _weight=torch.empty(s.vocab, s.width)
        )
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(
            (Block(s) if factory is None else factory(i, s)) for i in range(s.depth)
        )
        self.norm = nn.RMSNorm(s.width, eps=1e-5)
        angles = torch.outer(
            torch.arange(2112).float(),
            10000 ** (-torch.arange(0, s.head, 2).float() / s.head),
        )
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    @property
    def output_weight(self):
        return self.embedding.weight

    def cache(self, batch=1, capacity=128):
        if not 0 < capacity <= len(self.cos):
            raise ValueError("invalid capacity")
        return Cache(self.shape, batch, capacity, self.cos.device)

    def forward(self, ids, cache=None, usable=None):
        pos = 0 if cache is None else cache.pos
        end = pos + ids.size(1)
        if not ids.size(1) or end > (
            len(self.cos) if cache is None else cache.capacity
        ):
            raise ValueError("invalid prefix or cache overflow")
        if cache is not None and ids.size(0) != cache.batch:
            raise ValueError("cache batch mismatch")
        x = self.embedding(ids)
        rope = self.cos[pos:end], self.sin[pos:end]
        for i, block in enumerate(self.blocks):
            x = block(x, rope, pos, None if cache is None else cache.layers[i])
        if cache is not None:
            cache.pos = end
            x = x[:, -1]
        return F.linear(self.norm(x), self.output_weight[:usable])

    def prefill(self, ids, cache=None):
        cache = cache if cache is not None else self.cache(len(ids))
        return self(ids, cache), cache

    def decode(self, ids, cache):
        if ids.size(1) != 1:
            raise ValueError("decode consumes one token")
        return self.prefill(ids, cache)


def groups(model, decay=0.1):
    return [
        {
            "params": [p for p in model.parameters() if (p.ndim > 1) == matrix],
            "weight_decay": decay if matrix else 0.0,
        }
        for matrix in (True, False)
    ]


def check():
    start = perf_counter()
    torch.manual_seed(17)
    result = {"source": source()}
    for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
        model = Dense().to(device)
        count = sum(p.numel() for p in model.parameters())
        assert count == 10098944
        ids = torch.randint(0, 815, (1, 128), device=device)
        model(ids).square().mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        ).item()
        assert norm > 0
        with torch.inference_mode():
            model.eval()
            full = model(ids)
            cache = model.cache()
            errors = []
            atol, rtol = (1e-5, 1e-4) if device == "cpu" else (2e-4, 1e-3)
            for a, b in [(0, 1), (1, 25), (25, 127), (127, 128)]:
                z, _ = model.prefill(ids[:, a:b], cache)
                errors.append((z - full[:, b - 1]).abs().max().item())
                torch.testing.assert_close(z, full[:, b - 1], atol=atol, rtol=rtol)
            assert cache.pos == 128 and cache.sizes()["live"] == 3145728
            result[device] = {
                "params": count,
                "grad_norm": norm,
                "cache": cache.sizes(),
                "max_error": max(errors),
                "atol": atol,
                "rtol": rtol,
            }
    result["elapsed_s"] = perf_counter() - start
    atomic(REPORT / "check.json", result)
    print(result)
