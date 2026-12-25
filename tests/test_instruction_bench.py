"""Network- and inference-free tests of matched MQA instruction measurements."""
import json
import math

import pytest

from pBrain import instruction_bench as bench
from pBrain.common import atomic, encode, read, sha
from pBrain.data import TOKEN, rows

TUNED_TOKEN = bench.TOKENS["candidate"]


@pytest.mark.skipif(not TUNED_TOKEN.is_file(), reason="requires local base tokenizer")
def test_native_validation_counts_and_prompt_limits():
    gold = rows("val")
    sizes = []
    for arm in bench.ARMS:
        tok = bench.native_tokenizer(arm)
        sizes.append((tok.get_vocab_size(), bench.response_labels(tok, gold)))
        assert max(len(bench.prefix(tok,g["prompt"]))+63 for g in gold) <= 128
    assert sizes == [(815, 17121), (4096, 20798)]
    with pytest.raises(ValueError, match="arm"):
        bench.native_tokenizer("alternative")


def test_new_requests_require_prior_decision_and_matching_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "BASE", tmp_path)
    monkeypatch.setattr(bench, "PLAN", tmp_path/"plan.json")
    monkeypatch.setattr(bench, "CHOICE", tmp_path/"selection.json")
    atomic(bench.PLAN, {"experiment":"fixture"})
    with pytest.raises(ValueError, match="freeze selection"):
        bench._sealed_challenge({})
    files = {str(seed):tmp_path/f"seed-{seed}/model.pt" for seed in bench.SEEDS}
    for seed,path in files.items():
        atomic(path, seed.encode())
    challenge = tmp_path/"challenge.jsonl"
    atomic(challenge, encode(dict(id="one")))
    plan = {"challenge":sha(challenge)}
    atomic(bench.CHOICE, dict(manifest=sha(bench.PLAN), weights={k:sha(p) for k,p in files.items()},
                              challenge_sha256=sha(challenge)))
    assert bench._sealed_challenge(plan) == [{"id":"one"}]
    atomic(challenge, encode(dict(id="two")))
    with pytest.raises(ValueError, match="challenge changed"):
        bench._sealed_challenge(plan)
    atomic(files["43"], b"changed")
    with pytest.raises(ValueError, match="exports"):
        bench._sealed_challenge(plan)


@pytest.mark.skipif(not bench.v5.CHOICE.is_file(), reason="requires original v5 measurement")
def test_reused_controls_match_every_original_journal(tmp_path, monkeypatch):
    plan = dict(controls=read(bench.v5.CHOICE)["weights"], control_tokenizer=sha(TOKEN))
    monkeypatch.setattr(bench, "_plan", lambda:plan)
    monkeypatch.setattr(bench, "BENCH", tmp_path)
    for name in bench.KNOWN:
        gold, warm = bench.v5.cohort_data(bench._prior_name(name))
        controls = bench._controls(name, gold, warm, copy=True)
        assert list(controls) == list(bench.SEEDS)
        for seed, (row,hits,_) in controls.items():
            assert row["arm"] == "control" and row["weights"] == plan["controls"][str(seed)]
            assert row["exact"] == len(hits)
            assert row["reused_from"].endswith(f"/candidate-{seed}")
            if name == "val":
                assert row["val_labels"] == 17121
    altered = tmp_path/"operations/control-29/timing.jsonl"
    altered.write_bytes(altered.read_bytes()+b" ")
    with pytest.raises(ValueError, match="control journal"):
        bench._controls(name, gold, warm)
    with pytest.raises(ValueError, match="receipt"):
        bench._controls(name, gold[::-1], warm)


@pytest.mark.skipif(not TUNED_TOKEN.is_file(), reason="requires local base tokenizer")
def test_recover_request_journal_and_reject_wrong_label_count(tmp_path):
    gold = [
        dict(id="a",prompt="Schedule yoga on Sunday at 11:00.",
             target=dict(tool="add_event",args=dict(title="yoga",day="sunday",time="11:00"))),
        dict(id="b",prompt="Cancel yoga on Sunday at 11:00.",target=dict(tool="unsupported",args={})),
    ]
    binding = dict(arm="candidate", cohort="val", seed=17, weights="fixture", model_bytes=1)
    answers = tmp_path/"answers.sqlite"
    def answer(prompt):
        return dict(pred=dict(text=json.dumps(gold[0]["target"]), ended=True),
                    start_ns=91,end_ns=101,ns=10,emitted=25,live=65536,controls=[])
    def fail_after_first(prompt):
        if prompt == gold[1]["prompt"]:
            raise InterruptedError
        return answer(prompt)
    with pytest.raises(InterruptedError):
        bench.journal(answers, binding, gold, fail_after_first)
    calls = []
    def resume(prompt):
        calls.append(prompt)
        return answer(prompt)
    bench.journal(answers, binding, gold, resume)
    assert calls == [gold[1]["prompt"]]
    count = bench.response_labels(bench.native_tokenizer("candidate"), gold)
    runtime = dict(binding=binding,parameters=10098944,reserved=786432,peak_rss=10,
                   startup_ns=12,load_ns=8,warmups=[answer("")]*3,
                   loss=dict(n=2, labels=count+1, nats=0.5, ppl=math.exp(0.5), ns=12))
    atomic(tmp_path/"runtime.json",runtime)
    with pytest.raises(ValueError, match="label count"):
        bench.reconstruct(tmp_path,binding,gold,verify=False)
    runtime["loss"]["labels"]=count
    atomic(tmp_path/"runtime.json",runtime)
    expected=bench.reconstruct(tmp_path,binding,gold,verify=False)
    assert expected==bench.reconstruct(tmp_path,binding,gold)
    result=expected[0]
    assert result["false"]==1 and result["add_event"]==result["exact"]==1
    assert result["val_labels"]==count
    with pytest.raises(ValueError, match="receipt"):
        bench.reconstruct(tmp_path,dict(binding,seed=43),gold)

