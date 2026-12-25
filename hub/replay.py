"""Check a fresh Hub download against the local release and replay the experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/mqa-instruction-v3b"
BENCH = RUN / "bench/challenge/candidate-29"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_download(local, downloaded):
    # Check the local manifest before importing any downloaded Python source.
    trusted = local / "manifest.json"
    if (downloaded / "manifest.json").read_bytes() != trusted.read_bytes():
        raise ValueError("Downloaded manifest differs from the local release")
    manifest = json.loads(trusted.read_bytes())
    expected = set(manifest["files"]) | {"manifest.json"}
    actual = {
        p.relative_to(downloaded).as_posix() for p in downloaded.rglob("*")
        if p.is_file() and p.relative_to(downloaded).parts[0] not in {".cache", ".gitattributes"}
    }
    if actual != expected:
        raise ValueError(f"Unexpected or missing files: {actual ^ expected}")
    for name, digest in manifest["files"].items():
        if sha(downloaded / name) != digest:
            raise ValueError(f"Changed file: {name}")
    receipt = BENCH / "receipt.json"
    if sha(receipt) != manifest["benchmark_receipt_sha256"]:
        raise ValueError("Changed evaluation receipt")
    predictions = BENCH / "predictions.jsonl"
    if sha(predictions) != json.loads(receipt.read_bytes())["files"]["predictions.jsonl"]:
        raise ValueError("Changed benchmark predictions")
    challenge = RUN / "challenge.jsonl"
    if sha(challenge) != json.loads((RUN / "selection.json").read_bytes())["challenge_sha256"]:
        raise ValueError("Changed challenge")
    print(f"Matched {len(expected)} release files and verified the local benchmark inputs.", flush=True)
    return challenge, predictions


def replay(local, downloaded):
    challenge, predictions = verify_download(local, downloaded)
    sys.path.insert(0, str(downloaded))
    import predict
    import torch
    import score

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, tokenizer = predict.load_model()
    gold, previous = score.load(challenge), score.index(score.load(predictions))
    if len(gold) != 600 or set(score.index(gold)) != set(previous):
        raise ValueError("Benchmark IDs differ")
    answers = []
    for row in gold:
        answer = {"id": row["id"], **predict.predict(model, tokenizer, row["prompt"])}
        if answer != previous[row["id"]]:
            raise ValueError(f"Different output for {row['id']}")
        answers.append(answer)
    summary = score.summarise(gold, answers)
    n = summary["count"]
    print(f"{n}/{n} outputs reproduced. {round(n * summary['rates']['exact'])} exact, "
          f"{summary['false_call_count']}/{summary['no_call_count']} false calls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path, help="trusted local release directory")
    parser.add_argument("downloaded", type=Path, help="fresh download directory")
    args = parser.parse_args()
    replay(args.local.resolve(), args.downloaded.resolve())
