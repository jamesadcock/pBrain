"""Build the standalone v3b seed 29 release from verified local experiment files."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pBrain.audit import require
from pBrain.booking_train import BASE, PLAN, verify
from pBrain.common import ROOT, read, sha
from pBrain.stack import build

SEED = 29
TOKENIZER = ROOT / "runs/mqa-pretrain-v1/export/tokenizer.json"
WEIGHTS = BASE / f"seed-{SEED}/model.pt"
BENCH = BASE / "bench/challenge"
RUN = f"candidate-{SEED}"
SOURCES = [
    "pBrain/__init__.py", "pBrain/common.py", "pBrain/data.py", "pBrain/model.py",
    "pBrain/query.py", "pBrain/stack.py", "pBrain/train.py", "pBrain/intent_repair_questions.py",
    "starter/make_data.py", "starter/score.py", "experiment.json",
]
EXAMPLES = [
    ("Schedule book club on Monday at 19:00.", "add_event",
     {"day": "monday", "time": "19:00", "title": "book club"}),
    ("Move training on Saturday at 10:30 to 11:00.", "unsupported", {}),
    ("Cancel book club on Monday at 19:00.", "unsupported", {}),
    ("Schedule training on Saturday.", "clarify", {}),
]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def package(out):
    training = verify(SEED)
    plan, choice = read(PLAN), read(BASE / "selection.json")
    receipt = read(BENCH / RUN / "receipt.json")
    binding = receipt["binding"]
    require(sha(WEIGHTS) == training["weights"] == choice["weights"][str(SEED)] == binding["weights"],
            "checkpoint differs from the evaluated model")
    require(sha(TOKENIZER) == plan["tokenizer"] == binding["tokenizer"], "tokenizer mismatch")
    require(sha(BASE / "selection.json") == binding["selection"]
            and sha(PLAN) == choice["manifest"] == training["manifest"]
            and sha(BENCH / RUN / "receipt.json") == read(BENCH / "results.json")["receipts"][RUN],
            "wrong evaluation or selection")
    require(plan["pretraining"]["targets"] == 200_000_000 and not plan["pretraining"]["disposable"],
            "wrong pretraining run")
    for name in SOURCES:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, out / name)
    shutil.copyfile(HERE / "predict.py", out / "predict.py")
    shutil.copyfile(HERE / "model_card.md", out / "README.md")
    shutil.copyfile(TOKENIZER, out / "tokenizer.json")
    packages = ("torch", "numpy", "tokenizers", "safetensors")
    (out / "requirements.txt").write_text("".join(f"{p}=={version(p)}\n" for p in packages))

    model = build("mqa").eval()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    require(sum(t.numel() for t in state.values()) == training["parameters"] == 10_098_944
            and all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in state.values()),
            "unexpected weight contents")
    target = out / "model.safetensors"
    save_file(state, str(target), metadata={"format": "pt"})
    saved = load_file(str(target))
    require(saved.keys() == state.keys() and all(torch.equal(saved[k], t) for k, t in state.items()),
            "SafeTensors conversion changed weights")

    cfg = read(out / "experiment.json")
    write_json(out / "config.json", {
        "model_type": "pbrain_mqa", "dtype": "float32", "vocab_size": cfg["vocab_size"],
        "hidden_size": cfg["width"], "num_hidden_layers": len(model.blocks),
        "intermediate_size": cfg["ffn"]["Q"], "num_attention_heads": cfg["width"] // cfg["head_dim"],
        "num_key_value_heads": 1, "head_dim": cfg["head_dim"], "tie_word_embeddings": True,
        "pad_token_id": 0, "bos_token_id": 1, "sep_token_id": 2, "eos_token_id": 3,
        "instruction_cache_size": 128, "max_new_tokens": 64, "parameters": training["parameters"],
    })
    write_json(out / "examples.json", [
        {"prompt": p, "expected": {"tool": tool, "args": args}} for p, tool, args in EXAMPLES
    ])
    write_json(out / "manifest.json", {
        "experiment": BASE.name, "seed": SEED, "pretraining_tokens": plan["pretraining"]["targets"],
        "source_weights_sha256": training["weights"], "parent_weights_sha256": training["control"],
        "tokenizer_sha256": plan["tokenizer"], "benchmark_receipt_sha256": sha(BENCH / RUN / "receipt.json"),
        "selection": "exploratory, after benchmark", "development_selection": choice["selected"],
        "files": {p.relative_to(out).as_posix(): sha(p) for p in out.rglob("*") if p.is_file()},
    })
    subprocess.run([sys.executable, "-B", "predict.py", "--verify"], cwd=out, check=True)
    print(f"{len(state)} tensors verified, {target.stat().st_size:,} bytes, SHA-256 {sha(target)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new release directory")
    dest = parser.parse_args().output.resolve()
    if dest.exists():
        parser.error("choose a new directory to avoid mixing releases")
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "release"
        staging.mkdir()
        package(staging)
        staging.rename(dest)
    print(dest)
