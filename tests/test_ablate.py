import pytest
import torch
from pBrain import ablate, common
from pBrain.common import atomic, read
from pBrain.stack import build


def test_plan_changes_one_field():
    base = read(common.CONFIG)
    variant = ablate.settings()
    assert variant["ffn"]["Q"] == 960
    variant["ffn"]["Q"] = 1152
    assert variant == base
    for profile in ("screen", "confirm"):
        assert len(list(ablate.stages(profile))) == 11
        assert all(k in ("train", "loss", "requests", "val", "fixed")
                   for k, *_ in ablate.stages(profile))
    with pytest.raises(ValueError):
        ablate.root("Q960", "test", 17)


def test_screen_gate():
    def trial(exact, false):
        return ablate.promote({"A960":dict(exact=96, false=31),
                               "Q1152":dict(exact=76, false=23),
                               "Q960":dict(exact=exact, false=false)})
    assert trial(66,28) and trial(96,31)
    assert not trial(65,28) and not trial(95,29) and not trial(96,32)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_q960(tmp_path, monkeypatch, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable")
    path = tmp_path / "experiment.json"
    atomic(path, ablate.settings())
    monkeypatch.setattr(common, "CONFIG", path)
    m = build("mqa").to(device)
    assert sum(x.numel() for x in m.parameters()) == 8919296
    assert len({id(b.up.weight) for b in m.blocks}) == 12
    assert all(b.up.weight.shape == (960,256) and b.down.weight.shape == (256,960)
               and b.mixer.qkv.weight.shape == (384,256) for b in m.blocks)
    x = torch.randint(0,815,(1,19),device=device)
    y = m(x)
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with torch.inference_mode():
        cache = m.cache(capacity=128)
        for end in (5,18,19):
            z,_ = m.prefill(x[:,cache.pos:end],cache)
            torch.testing.assert_close(z,y[:,end-1],atol=2e-4,rtol=1e-3)
        assert cache.sizes() == dict(live=6144*19,reserved=6144*128)


def test_paired_ids_and_schedule_guard():
    from pBrain.ablation_report import METRICS, paired, distribution

    a = dict.fromkeys(METRICS, 0.0)
    a.update(seed=17, profile="screen", count=200, schedule="shared", validation_ids="ids",
             trained_on="mps", device="cpu", precision="float32", threads=1,
             tokenizer="bpe", runtime="same", updates=375, labels=411343, exact=1)
    b = dict(a, exact=2, exact_pct=0.5)
    delta = paired(a,b,{"x"},{"y","z"})
    assert (delta["gained"], delta["lost"], delta["exact_pct"]) == (2,1,0.5)
    for key in ("schedule","validation_ids","profile","seed"):
        with pytest.raises(ValueError):
            paired(a,{**b,key:"changed"},{"x"},{"y","z"})
    assert distribution([1.0])["sd"] is None
    assert distribution([1,2,3])["sd"] == 1
