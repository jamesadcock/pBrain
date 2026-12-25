"""CPU preview for the standalone pBrain MQA release. Never dispatch a tool."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from pBrain.data import prefix
from pBrain.intent_repair_questions import question
from pBrain.stack import build
from pBrain.train import generate
import score

ROOT = Path(__file__).resolve().parent


def load_model():
    """Load the bundled FP32 state and its exact tokenizer, without a training run."""
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    for name, expected in manifest["files"].items():
        with (ROOT / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    special = ["<PAD>", "<BOS>", "<SEP>", "<EOS>"]
    if tokenizer.get_vocab_size() != 4096 or [tokenizer.token_to_id(s) for s in special] != list(range(4)):
        raise ValueError("Unexpected pBrain tokenizer")
    model = build("mqa").eval()
    model.load_state_dict(load_file(str(ROOT / "model.safetensors"), device="cpu"), strict=True)
    return model, tokenizer


@torch.inference_mode()
def predict(model, tokenizer, prompt):
    """Return the raw decoded text and whether generation reached EOS."""
    if not prompt.strip() or len(prefix(tokenizer, prompt)) + 63 > 128:
        raise ValueError("Supply a nonempty request of at most 63 prompt tokens")
    return generate(model, tokenizer, prompt, model.cache())[0]


def checked_output(prediction):
    if not prediction["ended"]:
        raise ValueError("Incomplete model output")
    obj = score.parse(prediction["text"])
    if not score.valid(obj):
        raise ValueError("Output outside the pBrain schema")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*")
    parser.add_argument("--ask", action="store_true", help="print a follow-up question on stderr for clarify")
    parser.add_argument("--verify", action="store_true", help="replay the packaged examples")
    args = parser.parse_args()
    if not args.verify and not args.prompts:
        parser.error("supply a prompt or --verify")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, tokenizer = load_model()
    if args.verify:
        examples = json.loads((ROOT / "examples.json").read_bytes())
        for row in examples:
            pred = predict(model, tokenizer, row["prompt"])
            if checked_output(pred) != row["expected"]:
                raise SystemExit(f"Unexpected result for {row['prompt']!r}")
        print(f"Verified checksums and {len(examples)} example predictions.", file=sys.stderr)
    for prompt in args.prompts:
        try:
            pred = predict(model, tokenizer, prompt)
            checked_output(pred)
        except (ValueError, RecursionError) as exc:
            raise SystemExit(f"{exc}. No action was taken.") from exc
        print(pred["text"], flush=True)
        if args.ask:
            follow_up = question(prompt, pred)
            if follow_up:
                print(follow_up, file=sys.stderr)


if __name__ == "__main__":
    main()
