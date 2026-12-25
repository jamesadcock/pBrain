"""Offline provenance and split checks for the three-arm intent benchmark."""
import pytest

from pBrain import intent_repair_bench as bench
from pBrain.common import atomic, encode, read, sha
from pBrain.data import rows


def test_each_role_leads_one_fresh_seed_and_only_new_candidate_reruns():
    orders = [bench.trial_order("challenge", i) for i in range(3)]
    assert [order[0] for order in orders] == list(bench.ALL_ARMS)
    assert all(set(order) == set(bench.ALL_ARMS) for order in orders)
    assert all(bench.trial_order(name, 0) == ("candidate",) for name in bench.KNOWN)
    for arm in ("reference","control"):
        with pytest.raises(ValueError, match="new trial"):
            bench.setup("previous", arm, 17, [], [])
    with pytest.raises(ValueError, match="known cohorts"):
        bench._historical("challenge", [], [])
    with pytest.raises(ValueError, match="tokenizer arm"):
        bench.native_tokenizer("v3")


def test_unlocked_challenge_must_match_selection_and_all_three_models(tmp_path, monkeypatch):
    runner = bench._runner
    monkeypatch.setattr(runner, "BASE", tmp_path)
    monkeypatch.setattr(runner, "PLAN", tmp_path/"plan.json")
    monkeypatch.setattr(runner, "CHOICE", tmp_path/"selection.json")
    atomic(runner.PLAN, {"fixture":True})
    with pytest.raises(ValueError, match="freeze selection"):
        runner._sealed_challenge({})
    fixture = tmp_path / "challenge.jsonl"
    atomic(fixture, encode(dict(id="fixture")))
    weights = {}
    for s in bench.SEEDS:
        path = tmp_path / f"seed-{s}/model.pt"
        atomic(path, str(s).encode())
        weights[str(s)] = sha(path)
    plan = dict(challenge=sha(fixture))
    atomic(runner.CHOICE, dict(manifest=sha(runner.PLAN), weights=weights, challenge_sha256=sha(fixture)))
    assert runner._sealed_challenge(plan) == [dict(id="fixture")]
    atomic(fixture, encode(dict(id="modified")))
    with pytest.raises(ValueError, match="challenge changed"):
        runner._sealed_challenge(plan)
    atomic(tmp_path/"seed-43/model.pt", b"changed")
    with pytest.raises(ValueError, match="exports"):
        runner._sealed_challenge(plan)


@pytest.mark.skipif(not bench.prior.CHOICE.exists(), reason="needs frozen first instruction comparison")
def test_native_tokenizers_and_all_thirty_prior_journals(tmp_path, monkeypatch):
    prior = bench.prior
    plan = read(prior.PLAN)
    choice = read(prior.CHOICE)
    path = tmp_path/"plan.json"
    plan = dict(seeds=list(bench.SEEDS), references=choice["controls"], controls=choice["weights"],
                tokenizer=plan["tokenizer"], control_tokenizer=plan["control_tokenizer"],
                cohorts={k:sha(v) for k,v in bench.KNOWN.items()})
    atomic(path, plan)
    monkeypatch.setattr(bench, "PLAN", path)
    monkeypatch.setattr(bench, "BENCH", tmp_path/"bench")
    for arm in bench.ALL_ARMS:
        tok = bench.native_tokenizer(arm)
        labels = prior.response_labels(tok, rows("val"))
        assert (tok.get_vocab_size(), labels) == ((815,17121) if arm=="reference" else (4096,20798))
    for name in bench.KNOWN:
        gold, warm = bench.cohort_data(name)
        original = prior.BENCH/bench._prior_name(name)
        trials = bench._historical(name, gold, warm, copy=True)
        assert len(trials) == 6 and len(gold) == bench.SIZES[name]
        for (arm,seed), (row,hits,_) in trials.items():
            assert row["exact"] == len(hits)
            field = "references" if arm=="reference" else "controls"
            assert row["arm"] == arm and row["weights"] == plan[field][str(seed)]
            src = original / (("control" if arm=="reference" else "candidate")+f"-{seed}")
            assert all((src/f).read_bytes() == (bench.BENCH/name/row["run"]/f).read_bytes()
                       for f in (*bench.FILES,"receipt.json"))
    with pytest.raises(ValueError, match="prompts"):
        bench._historical("previous", gold[::-1], warm)
    altered = bench.BENCH/"previous/reference-29/timing.jsonl"
    atomic(altered, b"changed")
    with pytest.raises(ValueError, match="historical journal"):
        bench._historical("previous", gold, warm)
    atomic(path, dict(plan, controls=plan["references"]))
    with pytest.raises(ValueError, match="instruction control"):
        bench._plan()

