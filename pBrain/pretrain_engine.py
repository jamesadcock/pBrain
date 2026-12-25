"""Next-token training for the unchanged pBrain MQA, with no instruction mask."""
import math
import os

import numpy as np
import torch
from torch.nn import functional as F

from .stack import build
from .train import lr, optimizer as make_optimizer, seed_all

STEPS, WARMUP = 15_625, 782
BLOCKS, LENGTH, VOCAB = 50, 256, 4096
TARGETS = BLOCKS * LENGTH
MICROS = (10, 5, 2, 1)


def learning_rate(step: int) -> float:
    """The pilot and full run share the same one-based schedule."""
    if type(step) is not int or not 1 <= step <= STEPS:
        raise ValueError("pretraining update must be between 1 and 15625")
    return lr(step, STEPS, peak=0.0006, floor=0.00006, warmup=0.05)


def make_model(device: str, seed: int = 17):
    """Initialise from the registered architecture. Only the outer runner restores a checkpoint."""
    if device not in ("mps", "cpu"):
        raise ValueError("choose mps for training or cpu for correctness checks")
    if device == "mps" and (not torch.backends.mps.is_available()
                            or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"):
        raise RuntimeError("native MPS with CPU fallback disabled is required")
    seed_all(seed)
    model = build("mqa").to(device=device, dtype=torch.float32)
    if not (len(model.blocks) == 12 and all(b.kind == "Q" for b in model.blocks)
            and model.embedding.weight.shape == (VOCAB, 256)
            and model.output_weight is model.embedding.weight
            and sum(p.numel() for p in model.parameters()) == 10_098_944
            and len(model.cos) >= LENGTH):
        raise ValueError("the registered MQA differs from the selected model")
    opt = make_optimizer(model)
    for group in opt.param_groups:
        if not (group["betas"] == (0.9, 0.95) and group["eps"] == 1e-8
                and all(group["weight_decay"] == (0.1 if p.ndim > 1 else 0.0)
                        for p in group["params"])):
            raise ValueError("the registered optimizer differs from the pretraining profile")
        group["lr"] = 0.0
    return model, opt


def _spans(batch, device):
    """Copy potentially read-only, overlapping mmap views before moving to Metal."""
    a = np.asarray(batch)
    if a.ndim != 2 or a.shape[1] != LENGTH + 1 or not len(a):
        raise ValueError("expected one or more 257-token spans")
    if a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= VOCAB:
        raise ValueError("invalid token ID in pretraining stream")
    return torch.from_numpy(a.astype(np.int64, order="C", copy=True)).to(device)


def _loss_sum(model, spans):
    # Stack.forward returns logits for the input positions and never shifts labels.
    # Passing no cache starts every packed row at position zero. All 4096 IDs compete.
    logits = model(spans[:, :-1].contiguous())
    return F.cross_entropy(logits.flatten(0, 1), spans[:, 1:].reshape(-1), reduction="sum")


def update(model, optimizer, batch, step: int, micro: int = 10) -> dict:
    """Accumulate all 12,800 targets before clipping and taking one AdamW step."""
    if micro not in MICROS or len(batch) != BLOCKS:
        raise ValueError("an update requires 50 blocks and a microbatch of 10, 5, 2 or 1")
    rate = learning_rate(step)
    spans = _spans(batch, next(model.parameters()).device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    values = []
    for part in spans.split(micro):
        loss = _loss_sum(model, part) / TARGETS
        loss.backward()
        values.append(loss.detach())
    value = torch.stack(values).sum().item()
    if not math.isfinite(value):
        raise FloatingPointError(f"non-finite training loss before update {step}")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.step()
    return dict(loss=value, grad_norm=norm.item(), lr=rate)


def _metrics(loss, tokens):
    if not math.isfinite(loss):
        raise FloatingPointError("non-finite validation loss")
    return dict(loss=loss, perplexity=math.exp(loss), tokens=tokens)


@torch.inference_mode()
def evaluate(model, batches, micro: int = 10) -> dict:
    """Score every held-out target, including the final partial microbatch."""
    if set(batches) != {"tiny", "fine"} or micro not in MICROS:
        raise ValueError("expected tiny and fine validation spans and a supported microbatch")
    result = {}
    training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        for name in ("tiny", "fine"):
            spans = _spans(batches[name], device)
            counts = len(spans) * LENGTH
            sums = torch.stack([_loss_sum(model, part) for part in spans.split(micro)])
            result[name] = _metrics(math.fsum(sums.cpu().tolist()) / counts, counts)
    finally:
        model.train(training)
    weighted = 0.7 * result["tiny"]["loss"] + 0.3 * result["fine"]["loss"]
    result["weighted"] = _metrics(weighted, result["tiny"]["tokens"] + result["fine"]["tokens"])
    return result
