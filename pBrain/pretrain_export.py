"""Portable, independently verified CPU export of the base MQA.

Only use trusted local exports. Generated continuations are plain text.
"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer
import torch

from .common import CONFIG, ROOT, atomic, encode, read, sha
from .stack import build

CONTEXT = 256
SPECIAL = {"<PAD>": 0, "<BOS>": 1, "<SEP>": 2, "<EOS>": 3}
PROMPTS = ("Once upon a time", "The Earth moves around the Sun because")
TRACE_STEPS = 12
FORMAT = "pbrain-mqa-base-v1"
SOURCES = ("__init__", "model", "stack", "query", "common", "pretrain_export")
PACKAGE = {f"pBrain/{name}.py" for name in SOURCES}
FILES = PACKAGE | {"model.pt", "tokenizer.json", "experiment.json", "generate.py",
                   "requirements.txt", "reference.pt"}
LAUNCHER = """\
# Run with the Python environment containing torch and tokenizers.
# python -B generate.py "Once upon a time" --count 32
# python -B generate.py --verify
import sys
from pathlib import Path
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from pBrain.pretrain_export import main
main(root)
"""


def _tokenizer(path):
    tok = Tokenizer.from_file(str(path))
    if tok.get_vocab_size() != 4096 or any(tok.token_to_id(k) != v for k, v in SPECIAL.items()):
        raise ValueError("expected the 4,096-entry pretraining tokenizer with PAD/BOS/SEP/EOS")
    return tok


@torch.inference_mode()
def _decode(model, tok, prompt, count, trace=False):
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if not ids or count < 1 or len(ids) + count > CONTEXT:
        raise ValueError("need nonempty prompt and positive continuation fitting 256 tokens")
    device = model.embedding.weight.device
    cache = model.cache(batch=1, capacity=CONTEXT)
    output, scores = [], []
    training = model.training
    model.eval()
    try:
        logits, _ = model.prefill(torch.tensor([ids], device=device), cache)
        for i in range(count):
            if trace:
                scores.append(logits[0].cpu())
            token = logits.argmax(-1, keepdim=True)
            output.append(token.item())
            if output[-1] == SPECIAL["<EOS>"] or i + 1 == count:
                break
            logits, _ = model.decode(token, cache)
    finally:
        model.train(training)
    return output, scores


def generate(model, tok, prompt: str, count: int = 32) -> str:
    """Return just the continuation. No command template, response mask or execution."""
    tokens, _ = _decode(model, tok, prompt, count)
    if tokens[-1] == SPECIAL["<EOS>"]:
        tokens.pop()
    return tok.decode(tokens, skip_special_tokens=False)


def _cpu_model(state):
    # Avoid advancing the training RNG just to allocate an inference copy.
    with torch.random.fork_rng(devices=[]):
        model = build("mqa").eval()
    model.load_state_dict(state, strict=True)
    return model


def _fixture(model, tok):
    rows = []
    for prompt in PROMPTS:
        ids, scores = _decode(model, tok, prompt, TRACE_STEPS, trace=True)
        logits = torch.stack(scores)
        if logits.shape != (len(ids), 4096) or not torch.isfinite(logits).all():
            raise ValueError("invalid CPU reference logits")
        rows.append(dict(prompt=prompt, ids=ids, logits=logits))
    return rows


def _validate(path, published=True):
    manifest = read(path / "manifest.json")
    if (manifest["format"] != FORMAT or set(manifest["files"]) != FILES
            or manifest["special_ids"] != SPECIAL or manifest["context"] != CONTEXT):
        raise ValueError("incompatible base export")
    for filename, expected in manifest["files"].items():
        file = path / filename
        if file.is_symlink() or not file.is_file() or sha(file) != expected:
            raise ValueError(f"export hash mismatch for {filename}")
    if published:
        receipt = read(path / "verification.json")
        if not receipt["passed"] or receipt["manifest_sha256"] != sha(path / "manifest.json"):
            raise ValueError("missing or inconsistent export verification")
    return manifest


def _weights(path):
    return torch.load(path / "model.pt", map_location="cpu", weights_only=True)


def load_export(directory):
    """Load verified model-only weights and their matching tokenizer on CPU."""
    path = Path(directory)
    _validate(path)
    return _cpu_model(_weights(path)), _tokenizer(path / "tokenizer.json")


def _check_cpu(path):
    _validate(path, published=False)
    model = _cpu_model(_weights(path))
    tok = _tokenizer(path / "tokenizer.json")
    rows = torch.load(path / "reference.pt", map_location="cpu", weights_only=True)
    comparisons = []
    for a, b in zip(rows, _fixture(model, tok), strict=True):
        logits_a, logits_b = a["logits"], b["logits"]
        same_shape = logits_a.shape == logits_b.shape
        comparisons.append(dict(
            prompt=a["prompt"], greedy_match=a["prompt"] == b["prompt"] and a["ids"] == b["ids"],
            logits_match=same_shape and torch.allclose(logits_a, logits_b, atol=1e-5, rtol=1e-4),
            max_abs_error=(logits_a - logits_b).abs().max().item() if same_shape else None,
            reference_ids=a["ids"], generated_ids=b["ids"],
        ))
    return dict(passed=all(c["greedy_match"] and c["logits_match"] for c in comparisons),
                manifest_sha256=sha(path / "manifest.json"), checks=comparisons,
                device="cpu", atol=1e-5, rtol=1e-4, pid=os.getpid())


def _fresh_check(path):
    # Use the exported sources in an isolated interpreter with no project search path.
    proc = subprocess.run([sys.executable, "-I", "-B", str(path / "generate.py"), "--verify"],
                          cwd=path, capture_output=True, text=True, timeout=180)
    if proc.returncode:
        raise RuntimeError(f"fresh CPU check failed: {proc.stdout} {proc.stderr}")
    result = json.loads(proc.stdout)
    if (not result["passed"] or result["manifest_sha256"] != sha(path / "manifest.json")
            or result["pid"] == os.getpid()):
        raise RuntimeError(f"export verification failed: {result}")
    return result


def verify_export(directory):
    """Recheck all hashes and repeat the CPU comparison in a fresh interpreter."""
    path = Path(directory).resolve()
    _validate(path)
    return _fresh_check(path)


def _write_bundle(path, state, tokenizer_path, metadata):
    for name in PACKAGE:
        (path / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, path / name)
    shutil.copyfile(tokenizer_path, path / "tokenizer.json")
    tok = _tokenizer(path / "tokenizer.json")
    cfg = read(CONFIG)
    cfg["version"] = FORMAT
    cfg["train"].update(seq_len=CONTEXT, batch_examples=50, initial_microbatch=10,
                        loss="all_next_tokens_including_eos", profiles={})
    atomic(path / "experiment.json", cfg)
    atomic(path / "generate.py", LAUNCHER.encode())
    dependencies = {k: version(k) for k in ("torch", "tokenizers")}
    atomic(path / "requirements.txt", "".join(f"{k}=={v}\n" for k, v in dependencies.items()).encode())
    torch.save(state, path / "model.pt")
    reference = _cpu_model(state)
    torch.save(_fixture(reference, tok), path / "reference.pt")
    atomic(path / "manifest.json", dict(
        format=FORMAT, model="mqa", context=CONTEXT, vocab_size=4096, tied_embeddings=True,
        parameters=sum(p.numel() for p in reference.parameters()), special_ids=SPECIAL,
        prompts=list(PROMPTS), metadata=metadata, dependencies=dependencies,
        files={name: sha(path / name) for name in sorted(FILES)},
    ))


def export(model, tokenizer_path: Path, destination: Path, metadata: dict) -> dict:
    """Publish only after CPU reload succeeds. Never overwrite a different bundle."""
    destination = Path(destination).resolve()
    tokenizer_path = Path(tokenizer_path)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    if any(value.dtype != torch.float32 for value in state.values()):
        raise ValueError("pretraining exports require full FP32 weights")
    if destination.exists():
        manifest = _validate(destination)
        prior = _weights(destination)
        if (manifest["metadata"] != json.loads(encode(metadata))
                or sha(tokenizer_path) != manifest["files"]["tokenizer.json"]
                or state.keys() != prior.keys()
                or not all(torch.equal(value, prior[key]) for key, value in state.items())):
            raise ValueError("existing export belongs to a different run or checkpoint")
        return verify_export(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
            path = Path(tmp)
            _write_bundle(path, state, tokenizer_path, metadata)
            _validate(path, published=False)
            receipt = _fresh_check(path)
            atomic(path / "verification.json", receipt)
            _validate(path)
            path.rename(destination)
        return receipt
    except Exception as exc:
        atomic(destination.with_name(f"{destination.name}.failed-{os.getpid()}.json"),
               dict(passed=False, error=str(exc)))
        raise
    finally:
        torch.set_num_threads(old_threads)


def main(path):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.verify:
        receipt = _check_cpu(path)
        print(json.dumps(receipt))
        if not receipt["passed"]:
            raise SystemExit(1)
    elif args.prompt:
        model, tok = load_export(path)
        print(generate(model, tok, args.prompt, args.count))
    else:
        parser.error("provide a prompt or --verify")

