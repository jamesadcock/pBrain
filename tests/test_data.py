import pytest
import torch

from pBrain.data import (
    DATA,
    EOS,
    SEP,
    SPECIAL,
    TOKEN,
    batch,
    canonical,
    fit,
    loss,
    order,
    prefix,
    read,
    record,
    rows,
    tokenizer,
    verify,
)


def test_format():
    tok = tokenizer()
    assert fit() == TOKEN.read_bytes()
    assert [tok.token_to_id(k) for k in SPECIAL] == list(range(4))
    for s in ("127, 01:27!", "🐦£ Жé", '{"time":"17:17"}'):
        assert tok.decode(tok.encode(s).ids) == s
        assert tok.encode("7").ids[0] in tok.encode(s).ids if "7" in s else True
    r = rows("train")[0]
    x, y = record(tok, r)
    p = prefix(tok, r["prompt"])
    assert x[: len(p)] == p and p[-1] == SEP and tok.decode(p) == r["prompt"]
    assert y[: len(p) - 1] == [-100] * (len(p) - 1)
    assert y[len(p) - 1 :] == tok.encode(canonical(r)).ids + [EOS] and y.count(EOS) == 1
    with pytest.raises(ValueError):
        record(tok, dict(r, prompt="7" * 128))
    with pytest.raises(ValueError):
        rows("test")


def test_masks():
    tok = tokenizer()
    records = [record(tok, r) for r in rows("train")[:2]]
    x, y = batch(records, "cpu")
    assert (y[x == 0] == -100).all() and x[0, : len(records[0][0])].tolist() == records[
        0
    ][0]
    z = torch.randn(*x.shape, 4096)
    a = loss(z, y, 815)
    z[y == -100] = 42
    z[:, :, 815:] = 100
    assert loss(z, y, 815) == a


def test_order():
    verify()
    train = rows("train")
    assert {r["family"] for r in train}.isdisjoint(r["family"] for r in rows("val"))
    for seed in (17, 29, 43):
        for e in range(3):
            assert order([r["id"] for r in train], seed, e) == read(
                DATA / f"{seed}-{e}-order.json"
            )
