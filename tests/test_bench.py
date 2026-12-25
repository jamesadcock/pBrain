import pytest
import torch

from pBrain.bench import fixed, fixed_inputs, rows, rss, score, stats, times
from pBrain.data import canonical
from pBrain.model import DEBUG, Dense


def test_scorer():
    gold = rows("screen")
    preds = [{"id": r["id"], "ended": True, "text": canonical(r)} for r in gold]
    perfect = score.summarise(gold, preds)
    assert perfect["rates"]["exact"] == 1 and perfect["false_call_rate"] == 0
    timer = next(i for i, r in enumerate(gold) if r["target"]["tool"] == "set_timer")
    n = gold[timer]["target"]["args"]["minutes"]
    wrong = 1 + n % 240
    for args, valid in [
        (f'{{"minutes":{wrong}}}', True),
        ("{}", False),
        ('{"minutes":"1"}', False),
        ('{"minutes":1,"x":1}', False),
        ('{"minutes":1,"minutes":2}', False),
    ]:
        p = dict(preds[timer], text='{"tool":"set_timer","args":' + args + "}")
        a = score.assess(gold[timer], p)
        assert not a["exact"] and a["schema_valid"] == valid
        assert a["json_valid"] == (args.count("minutes") <= 1)
    assert not score.assess(gold[timer], dict(preds[timer], ended=False))["exact"]
    assert not score.assess(gold[timer], dict(preds[timer], text="{"))["json_valid"]
    neg = next(i for i, r in enumerate(gold) if r["target"]["tool"] == "unsupported")
    preds[neg]["text"], preds[timer]["text"] = preds[timer]["text"], preds[neg]["text"]
    preds[neg]["ended"] = False
    result = score.summarise(gold, preds)
    assert result["false_call_count"] == 1 and result["rates"]["tool_correct"] == 0.99
    for bad in (preds[:-1], preds + [preds[0]]):
        with pytest.raises(ValueError):
            score.summarise(gold, bad)


def test_units():
    assert stats(range(1, 21)) == {"n": 20, "median": 10.5, "p95": 19, "mean": 10.5}
    t = times([10, 15, 18, 1000000018])
    assert t["ttft_ns"] == 8 and t["tokens_s"] == 32
    assert rss(2, "darwin") == 2 and rss(2, "linux") == 2048


@torch.inference_mode()
def test_fixed():
    fixed_inputs()
    model = Dense(DEBUG).eval()
    lengths = []
    model.embedding.register_forward_pre_hook(
        lambda m, args: lengths.append(args[0].size(1))
    )
    out = fixed(model, 32, 2)
    assert lengths == ([32] + [1] * 32) * 5
    assert len(out["warmups"]) == 3 and len(out["raw"]) == 2
    assert (
        out["prompt_live"] * 2
        == out["end_cache"]["live"]
        == out["end_cache"]["reserved"]
    )
