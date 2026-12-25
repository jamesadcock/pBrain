"""Integrity of the matched-operation follow-up and its post-decision benchmark."""
import pytest

from pBrain import intent_average as avg, intent_bench as trial
from pBrain.common import read, sha
from pBrain.confirm import SEEDS
from pBrain.intent_select import decision, reserve
from pBrain.intent_train import CORPUS, PLAN, V3, verify
from pBrain.predict import cancellation_checkpoint, selected_checkpoint

import score

pytestmark = pytest.mark.skipif(not (avg.BENCH/"challenge/results.json").exists(),
                                reason="local experiment not measured")


def test_pair_integrity_and_fresh_requests():
    data=score.load(CORPUS)
    assert len(data)==20480 and sha(CORPUS)==read(PLAN)["corpus"]
    for a,b in zip(data[8192::2],data[8193::2],strict=True):
        assert a["source_id"]==b["source_id"] and a["prompt"]!=b["prompt"]
        assert a["target"]["args"] and b["target"]==dict(tool="unsupported",args={})
        for value in a["target"]["args"].values():
            assert all(str(value) in p["prompt"].lower() for p in (a,b))
    assert not any(reserve(verify_only=True)["overlap"].values())


def test_heldout_controls_identical_and_selection_frozen():
    assert decision()==read(trial.CHOICE)
    final=avg.decision()
    assert final==read(avg.CHOICE)
    assert all(final["checks"].values())==final["passed"]
    assert read(trial.CHOICE)["preview_exact"]==9
    for name in ("val","stress","challenge"):
        for seed in SEEDS:
            trial_path=trial.BENCH/name/f"control-{seed}"
            final_path=avg.BENCH/name/f"control-{seed}"
            assert sha(trial_path/"receipt.json")==sha(final_path/"receipt.json")
            assert sha(trial_path/"answers.sqlite")==sha(final_path/"answers.sqlite")


def test_preview_and_alternative_are_the_benchmarked_weights():
    decision=read(avg.CHOICE)
    evidence=read(avg.BENCH/"challenge/results.json")["records"]
    for s in SEEDS:
        assert sha(selected_checkpoint(s))==decision["weights"][str(s)]
        assert sha(cancellation_checkpoint(s))==verify(s)["weights"]
        assert read(PLAN)["parents"][str(s)]==sha(V3/f"seed-{s}/model.pt")
        assert next(r["weights"] for r in evidence if r["arm"]=="candidate" and r["seed"]==s)==sha(selected_checkpoint(s))

