"""Disposable MQA weights only. Never open an instruction checkpoint or command split."""
import os
import subprocess
import sys

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
import torch

from pBrain import pretrain_export as bundle
from pBrain.common import read, sha
from pBrain.stack import build


def _toy_tokenizer(path):
    # Byte-level BPE with unused entries to match the real tied output width.
    alphabet = list(bundle.SPECIAL) + sorted(pre_tokenizers.ByteLevel.alphabet())
    alphabet += [f"<test-{i}>" for i in range(4096 - len(alphabet))]
    tok = Tokenizer(models.BPE({k: i for i, k in enumerate(alphabet)}, []))
    tok.add_special_tokens(list(bundle.SPECIAL))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(path))
    return tok


def test_self_contained_export_and_checked_retry(tmp_path):
    tokenizer = tmp_path / "temporary-bpe.json"
    tok = _toy_tokenizer(tokenizer)
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            model = build("mqa").train()
        rng = torch.get_rng_state()
        path = tmp_path / "pilot-only"
        metadata = {"run_id": "fixture", "steps": 0}
        result = bundle.export(model, tokenizer, path, metadata)
        assert result["pid"] != os.getpid() and result["passed"] and result["device"] == "cpu"
        assert all(c["greedy_match"] and c["logits_match"] for c in result["checks"])
        assert read(path / "verification.json") == result
        assert read(path / "manifest.json")["files"]["tokenizer.json"] == sha(tokenizer)
        assert read(path / "experiment.json")["train"]["seq_len"] == 256
        restored, saved = bundle.load_export(path)
        assert torch.equal(rng, torch.get_rng_state()) and model.training
        assert restored.output_weight is restored.embedding.weight
        assert restored.training is False and saved.to_str() == tok.to_str()
        for name, parameter in restored.named_parameters():
            assert torch.equal(parameter, model.get_parameter(name))
        prompt = "A little bird"
        continuation = bundle.generate(model, tok, prompt, 5)
        assert model.training
        assert continuation == bundle.generate(restored, saved, prompt, 5)
        detached = tmp_path / "relocated"
        path.rename(detached)
        command = [sys.executable, "-I", "-B", str(detached / "generate.py"), prompt, "--count", "5"]
        assert subprocess.check_output(command, text=True, cwd=tmp_path) == continuation + "\n"
        assert bundle.export(model, tokenizer, detached, metadata)["passed"]
        with pytest.raises(ValueError, match="different run"):
            bundle.export(model, tokenizer, detached, {"run_id": "other"})
        with torch.no_grad():
            model.embedding.weight[0, 0] += 1
        with pytest.raises(ValueError, match="checkpoint"):
            bundle.export(model, tokenizer, detached, metadata)
        with pytest.raises(ValueError, match="256"):
            bundle.generate(model, tok, "a" * 256, 1)
        with pytest.raises(ValueError, match="nonempty"):
            bundle.generate(model, tok, "", 2)
        (detached / "tokenizer.json").write_bytes(b"{}")
        with pytest.raises(ValueError, match="hash mismatch"):
            bundle.load_export(detached)
    finally:
        torch.set_num_threads(old_threads)


def test_failed_reload_never_publishes(tmp_path, monkeypatch):
    path = tmp_path / "failed"
    tok = tmp_path / "bpe.json"
    _toy_tokenizer(tok)

    def fail(_path):
        raise RuntimeError("simulated CPU verification failure")

    monkeypatch.setattr(bundle, "_fresh_check", fail)
    with pytest.raises(RuntimeError, match="simulated"):
        bundle.export(build("mqa"), tok, path, {"run_id": "fixture"})
    assert not path.exists()
    error = read(tmp_path / f"failed.failed-{os.getpid()}.json")
    assert not error["passed"] and "simulated" in error["error"]

