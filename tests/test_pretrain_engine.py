"""CPU-only checks for next-token MQA pretraining. No held-out command data."""
import math

import numpy as np
import pytest

import pBrain
import torch
from torch import nn
from torch.nn import functional as F

from pBrain.data import EOS, SEP, canonical, prefix, record, tokenizer
from pBrain.pretrain_engine import (STEPS, TARGETS, WARMUP, evaluate, learning_rate,
                                    make_model, update)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(count)


def test_mqa_profile_causality_and_row_isolation_through_position_256():
    model, opt = make_model("cpu")
    assert model.output_weight is model.embedding.weight
    assert model.embedding.weight.shape == (4096, 256)
    assert len(model.blocks) == 12
    assert all(b.kind == "Q" and b.up.out_features == 1152 for b in model.blocks)
    assert isinstance(opt, torch.optim.AdamW) and not opt.state
    params = [p for group in opt.param_groups for p in group["params"]]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    assert all(p.dtype == torch.float32 for p in params)
    for group in opt.param_groups:
        assert group["betas"] == (0.9, 0.95) and group["eps"] == 1e-8
        for p in group["params"]:
            assert group["weight_decay"] == (0.1 if p.ndim > 1 else 0)
    with torch.inference_mode():
        rows = torch.randint(3, 4096, (2, 256))
        rows[1, :180] = rows[0, :180]
        logits = model(rows)
        assert logits.shape == (2, 256, 4096) and logits.isfinite().all()
        torch.testing.assert_close(logits[0, :180], logits[1, :180])
        assert not torch.allclose(logits[0, 180:], logits[1, 180:])
        torch.testing.assert_close(model(rows[1:]), logits[1:], atol=2e-5, rtol=2e-5)
        repeated, _ = make_model("cpu")
        for p, q in zip(model.parameters(), repeated.parameters(), strict=True):
            assert torch.equal(p, q)


def test_one_based_warmup_and_cosine_for_full_budget():
    assert STEPS * TARGETS == 200_000_000 and WARMUP == 782
    assert learning_rate(1) == pytest.approx(0.0006 / 782)
    assert learning_rate(781) < learning_rate(782) == 0.0006
    assert learning_rate(783) < 0.0006
    assert learning_rate(10000) == pytest.approx(
        0.00006 + 0.00027 * (1 + math.cos(math.pi * (10000 - 782) / (15625 - 782))))
    assert learning_rate(15625) == 0.00006
    for step in (0, 15626):
        with pytest.raises(ValueError):
            learning_rate(step)


def test_heldout_counts_shift_eos_full_vocabulary_and_weighted_perplexity():
    # A three-token cycle makes off-by-one, EOS masking and vocabulary truncation observable.
    table = nn.Embedding(6, 4096)
    with torch.no_grad():
        table.weight.fill_(-2)
        table.weight[3, 4] = table.weight[4, 5] = table.weight[5, EOS] = 10
        table.weight[5, 4095] = 11
    tiny = (np.arange(11 * 257, dtype=np.uint16) % 3 + 3).reshape(11, 257)
    fine = np.full((2, 257), 4, np.uint16)
    fine[0, -1] = 4095
    inputs = dict(tiny=tiny, fine=fine)
    scores = evaluate(table, inputs)
    assert table.training
    for name, arr in inputs.items():
        ids = torch.as_tensor(arr, dtype=torch.long)
        with torch.no_grad():
            out = table(ids[:, :-1]).flatten(0, 1)
            gold = ids[:, 1:].reshape(-1)
            ref = (-out.log_softmax(-1)[torch.arange(len(gold)), gold]).double().mean().item()
        assert scores[name]["loss"] == pytest.approx(ref, abs=1e-5)
        assert scores[name]["tokens"] == len(arr) * 256
    weighted = 0.7 * scores["tiny"]["loss"] + 0.3 * scores["fine"]["loss"]
    assert scores["weighted"]["loss"] == pytest.approx(weighted)
    assert scores["weighted"]["perplexity"] == pytest.approx(math.exp(weighted))
    assert scores["weighted"]["tokens"] == 13 * 256
    assert scores["tiny"]["loss"] < 1 < scores["fine"]["loss"]


@pytest.mark.parametrize("micro", [10, 5, 2, 1])
def test_accumulation_matches_one_global_clip_and_update(micro):
    batch = np.random.default_rng(91).integers(3, 11, (50, 257), dtype=np.uint16)
    batch[:43, :] = 3
    # A float64 fixture isolates the accumulation formula from FP32 embedding sum order.
    torch.manual_seed(17)
    model = nn.Sequential(nn.Embedding(11, 9), nn.Linear(9, 11, bias=False)).double()
    ref = nn.Sequential(nn.Embedding(11, 9), nn.Linear(9, 11, bias=False)).double()
    ref.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=0.5)
    best = torch.optim.AdamW(ref.parameters(), lr=learning_rate(900))
    x = torch.as_tensor(batch, dtype=torch.long)
    loss = F.cross_entropy(ref(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
    assert norm.item() > 1
    best.step()
    row = update(model, opt, batch, 900, micro)
    assert row["loss"] == pytest.approx(loss.item(), rel=1e-10)
    assert row["grad_norm"] == pytest.approx(norm.item(), rel=1e-10)
    assert row["lr"] == learning_rate(900)
    for p, q in zip(model.parameters(), ref.parameters(), strict=True):
        assert opt.state[p]["step"].item() == 1
        torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-10)


def test_repeated_fixture_learns_and_bad_input_or_loss_cannot_advance_optimizer():
    batch = np.tile(np.arange(257, dtype=np.uint16) % 4 + 3, (50, 1))
    model = nn.Embedding(7, 7)
    opt = torch.optim.AdamW(model.parameters())
    values = [update(model, opt, batch, 782+i)["loss"] for i in range(8)]
    assert values[-1] < values[0]
    with pytest.raises(ValueError):
        update(model, opt, batch[:-1], 790)
    with pytest.raises(ValueError):
        update(model, opt, batch, 790, micro=4)
    bad = batch.copy()
    bad[0, -1] = 4096
    with pytest.raises(ValueError):
        update(model, opt, bad, 790)
    with torch.no_grad():
        model.weight[3, 3] = float("nan")
    with pytest.raises(FloatingPointError):
        update(model, opt, batch, 790)
    assert opt.state[model.weight]["step"].item() == 8


def test_instruction_prompt_still_masked_and_response_includes_eos():
    tok = tokenizer()
    example = dict(prompt="Set a timer for 12 minutes",
                   target=dict(tool="set_timer", args=dict(minutes=12)))
    x, labels = record(tok, example)
    start = prefix(tok, example["prompt"])
    assert x[:len(start)] == start and start[-1] == SEP
    assert labels[:len(start)-1] == [-100] * (len(start)-1)
    assert labels[len(start)-1:] == tok.encode(canonical(example)).ids + [EOS]
