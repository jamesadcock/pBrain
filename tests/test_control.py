"""Optional audit of a completed local control, independent of the timing process."""

import pytest
import torch

from pBrain.bench import score
from pBrain.common import DATA, RUNS, read, sha
from pBrain.data import prefix, rows, tokenizer
from pBrain.train import Dense, load

PATH = RUNS / "dense-screen-17-mps"
pytestmark = pytest.mark.skipif(
    not (PATH / "status.json").exists(), reason="control pending"
)


@torch.inference_mode()
def test_final_checkpoint():
    ck = load(PATH / "final.pt")
    assert ck["step"] == 375 and ck["next"] == 24000
    assert ck["identity"] == read(PATH / "identity.json")
    weights = load(PATH / "model.pt")
    torch.testing.assert_close(weights, ck["model"], atol=0, rtol=0)
    model = Dense().eval()
    model.load_state_dict(weights)
    tok = tokenizer()
    cache = model.cache()
    for row in rows("screen")[::20]:
        ids = torch.tensor([prefix(tok, row["prompt"])])
        cache.reset()
        z, _ = model.prefill(ids[:, :1], cache)
        for j in range(1, ids.shape[1]):
            z, _ = model.decode(ids[:, j : j + 1], cache)
        torch.testing.assert_close(z, model(ids)[:, -1], atol=1e-5, rtol=1e-4)


def test_results():
    gold = score.load(DATA / "screen.jsonl")
    preds = score.load(PATH / "predictions.jsonl")
    q = read(PATH / "requests-1-0.json")
    assert (
        [r["id"] for r in gold]
        == [r["id"] for r in q["raw"]]
        == [r["id"] for r in preds]
    )
    for k, v in score.summarise(gold, preds).items():
        assert q["metrics"][k] == v
    assert len(gold) == 200 and read(PATH / "loss-1-0.json")["labels"] == 17121
    for t in (1, 2):
        for n in (32, 128, 512, 2048):
            a = read(PATH / f"fixed-{t}-{n}.json")
            assert a["meta"]["checkpoint"] == sha(PATH / "model.pt")
            assert a["meta"]["threads"] == t and a["meta"]["interop"] == 1
            assert len(a["raw"]) == 10 and len(a["warmups"]) == 3
            assert a["prompt_live"] == 24576 * n
            assert (
                a["end_cache"]["live"] == a["end_cache"]["reserved"] == 24576 * (n + 32)
            )
            for r in a["raw"]:
                t0, t1, t2, t3 = r["stamps_ns"]
                assert t0 < t1 < t2 < t3 and r["tokens_s"] == 32e9 / (t3 - t2)


@pytest.mark.parametrize("name", ["mqa", "mamba2", "conv_mqa", "hybrid"])
@torch.inference_mode()
def test_candidate(name):
    from pBrain.evidence import verified, location
    from pBrain.stack import build
    from pBrain.common import encode, digest

    path = location(name)
    if not (path / "status.json").exists():
        pytest.skip("pending")
    info = verified(name)
    ck = load(path / "final.pt")
    assert ck["identity"] == info and (ck["step"], ck["next"]) == (375, 24000)
    model = build(name).eval()
    weights = load(path / "model.pt")
    torch.testing.assert_close(weights, ck["model"], atol=0, rtol=0)
    model.load_state_dict(weights)
    for entry, batch, labels in zip(
        ck["logs"],
        read(DATA / "17-0-batches.json"),
        read(DATA / "17-0-labels.json"),
        strict=True,
    ):
        assert entry["order"] == digest(encode(batch)) and entry["labels"] == labels
    probe = load(path / "probe.pt")
    torch.testing.assert_close(
        model(probe["ids"])[:, -1], probe["logits"], atol=2e-4, rtol=1e-3
    )
    # Compare real trained incremental outputs with full-sequence logits.
    tok = tokenizer()
    for r in rows("screen")[::40]:
        ids = torch.tensor([prefix(tok, r["prompt"])])
        full = model(ids)
        state = model.cache()
        for j in range(ids.shape[1]):
            logits, _ = model.decode(ids[:, j : j + 1], state)
            torch.testing.assert_close(logits, full[:, j], atol=1e-5, rtol=1e-4)
