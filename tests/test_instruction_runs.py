"""Verify locally completed instruction runs, with no writes to any model or evaluation."""
import pytest

from pBrain import instruction_bench as bench
from pBrain import instruction_train as train
from pBrain.common import read, sha
from pBrain.confirm import SEEDS
from pBrain.instruction_select import criteria
import score

FRESH = bench.BENCH/"challenge"/"results.json"
pytestmark = pytest.mark.skipif(not FRESH.exists(), reason="needs completed local instruction experiment")


def test_ancestry_and_paired_benchmark_provenance():
    choice, plan = read(bench.CHOICE), read(train.PLAN)
    assert choice["manifest"] == sha(train.PLAN)
    assert choice["parent"] == sha(train.PARENT) == plan["parent"]
    assert plan["control_tokenizer"] != plan["tokenizer"]
    assert len(set(plan["schedules"].values())) == len(SEEDS)
    assert len(set(choice["weights"].values()) | set(plan["controls"].values()) | {plan["parent"]}) == 7
    known = {name:read(bench.BENCH/name/"results.json") for name in bench.KNOWN}
    checks, changes = criteria(known,choice["preview_exact"])
    assert choice["checks"] == checks and choice["passed"] == all(checks.values())
    assert choice["delta_counts"] == changes
    for name, r in dict(known,challenge=read(FRESH)).items():
        assert r["manifest"] == sha(train.PLAN) and r["n"] == bench.SIZES[name]
        assert [(q["seed"],q["arm"]) for q in r["records"]] == [(s,a) for s in SEEDS for a in bench.ARMS]
        for q in r["records"]:
            weights = choice["weights"] if q["arm"]=="candidate" else plan["controls"]
            assert q["weights"] == weights[str(q["seed"])]
            assert q["n"] == q["calls"] + q["negatives"] == r["n"]
            if name == "challenge":
                assert "reused_from" not in q
                binding = read(bench.BENCH/name/q["run"]/"receipt.json")["binding"]
                assert binding["selection"] == sha(bench.CHOICE)
                assert binding["tokenizer"] == sha(bench.TOKENS[q["arm"]])


@pytest.mark.parametrize("seed", SEEDS)
def test_cpu_export_tensor_parity_and_greedy_replay(seed):
    import torch
    from pBrain.stack import build
    from pBrain.train import generate, load

    meta = train.verify(seed)
    folder = train.BASE/f"seed-{seed}"
    ck = load(folder/"latest.pt")
    exported = load(folder/"model.pt")
    assert ck["step"] == meta["steps"] == train.STEPS
    assert ck["next"] == meta["examples"] == train.mixture.SIZE
    assert ck["model"].keys() == exported.keys()
    assert all(torch.equal(t,ck["model"][name]) for name,t in exported.items())
    assert all(torch.isfinite(t).all() for t in exported.values())
    probe = load(folder/"probe.pt")
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = build("mqa").eval()
        model.load_state_dict(exported, strict=True)
        prompts = score.load(train.CHALLENGE)
        saved = score.load(bench.BENCH/"challenge"/f"candidate-{seed}"/"predictions.jsonl")
        tok = bench.native_tokenizer("candidate")
        with torch.inference_mode():
            full = model(probe["ids"])[:, -1]
            cached, _ = model.prefill(probe["ids"])
            torch.testing.assert_close(full, cached, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(full, probe["logits"], atol=2e-4, rtol=1e-3)
            cache = model.cache()
            for group in ("create","cancel","modify","query","missing","action","unrelated"):
                i = next(i for i,g in enumerate(prompts) if g["group"] == group)
                g = prompts[i]
                prediction = generate(model,tok,g["prompt"],cache)[0]
                assert dict(id=g["id"],**prediction) == saved[i]
    finally:
        torch.set_num_threads(old_threads)

