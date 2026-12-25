import json
import random
import subprocess
import sys
from collections import Counter
from time import perf_counter

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .common import (
    CONFIG,
    DATA,
    REPORT,
    STARTER,
    atomic,
    config,
    digest,
    encode,
    read,
    sha,
)

PAD, BOS, SEP, EOS = range(4)
SPECIAL = ["<PAD>", "<BOS>", "<SEP>", "<EOS>"]
TOKEN = DATA / "tokenizer.json"
MANIFEST = "f9b2f31ace028147c20047429502477fabf084d2a854b069927945d7ab7afb79"


def rows(split):
    if split not in ("train", "val", "screen"):
        raise ValueError("sealed split")
    return [json.loads(s) for s in (DATA / f"{split}.jsonl").read_bytes().splitlines()]


def canonical(row):
    t = row["target"]
    return json.dumps(
        {"tool": t["tool"], "args": dict(sorted(t["args"].items()))},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def fit():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=config().vocab_size,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(
        (text for r in rows("train") for text in (r["prompt"], canonical(r))), trainer
    )
    return tok.to_str().encode()


def tokenizer():
    return Tokenizer.from_file(str(TOKEN))


def prefix(tok, prompt):
    return [BOS, *tok.encode(prompt).ids, SEP]


def record(tok, row):
    p = prefix(tok, row["prompt"])
    y = tok.encode(canonical(row)).ids + [EOS]
    if len(p) + len(y) > 128 or len(y) > 64:
        raise ValueError("length budget exceeded")
    return p + y[:-1], [-100] * (len(p) - 1) + y


def batch(records, device, length=None):
    import torch

    n = length or max(len(x) for x, _ in records)
    return tuple(
        torch.tensor([r[i] + [pad] * (n - len(r[i])) for r in records], device=device)
        for i, pad in enumerate((PAD, -100))
    )


def loss(logits, labels, usable):
    from torch.nn.functional import cross_entropy

    return cross_entropy(
        logits[..., :usable].flatten(0, -2), labels.flatten(), reduction="sum"
    )


def order(ids, seed, epoch):
    result = sorted(ids)
    random.Random(f"commands-v1/{seed}/{epoch}").shuffle(result)
    return result


def freeze(path, data):
    if path.exists():
        if sha(path) != digest(data):
            raise ValueError(f"changed frozen file {path.name}")
    else:
        atomic(path, data)


def verify():
    frozen = read(DATA / "freeze.json")
    if sha(DATA / "manifest.json") != MANIFEST or frozen["config"] != sha(CONFIG):
        raise ValueError("manifest or experiment changed")
    for name, h in frozen["hashes"].items():
        if sha(DATA / name) != h:
            raise ValueError(f"changed input {name}")
    return frozen


def prepare():
    start = perf_counter()
    subprocess.run(
        [sys.executable, STARTER / "make_data.py", "--out", DATA],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    assert sha(DATA / "manifest.json") == MANIFEST
    if (DATA / "freeze.json").exists():
        verify()
    if not TOKEN.exists():
        subprocess.run([sys.executable, "-m", "pBrain.data"], check=True)
    tok = tokenizer()
    train, val = rows("train"), rows("val")
    seen = Counter()
    cohort = []
    for r in sorted(val, key=lambda x: x["id"]):
        key = r["target"]["tool"]
        if seen[key] < 25:
            seen[key] += 1
            cohort.append(r)
    assert len(cohort) == 200
    freeze(DATA / "screen.jsonl", b"".join(map(encode, cohort)))
    stats, counts = {}, {}
    for name, split in (("train", train), ("val", val)):
        lens, targets, masked = [], [], 0
        for r in split:
            x, y = record(tok, r)
            lens.append(len(x) + 1)
            masked += y.count(-100)
            targets.append(len(y) - y.count(-100))
            counts[r["id"]] = targets[-1]
        stats[name] = {
            "rows": len(lens),
            "length": [min(lens), sum(lens) / len(lens), max(lens)],
            "supervised": sum(targets),
            "max_target": max(targets),
            "masked_before_pad": masked,
            "input_tokens": sum(lens) - len(lens),
        }
    ids = [r["id"] for r in train]
    names = [
        "manifest.json",
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "screen.jsonl",
        TOKEN.name,
    ]
    for seed in config().train["profiles"]["confirm"]["seeds"]:
        for epoch in range(3):
            seq = order(ids, seed, epoch)
            groups = [seq[i : i + 64] for i in range(0, len(seq), 64)]
            for suffix, value in (
                ("order", seq),
                ("batches", groups),
                ("labels", [sum(counts[k] for k in g) for g in groups]),
            ):
                names.append(f"{seed}-{epoch}-{suffix}.json")
                freeze(DATA / names[-1], encode(value))
    frozen = {
        "config": sha(CONFIG),
        "hashes": {n: sha(DATA / n) for n in names},
        "usable": tok.get_vocab_size(),
    }
    freeze(DATA / "freeze.json", encode(frozen))
    examples = [
        next(r for r in train if r["category"] == k)
        for k in ("call", "clarify", "unsupported")
    ]
    result = dict(
        **verify(),
        statistics=stats,
        examples=examples,
        manifest=read(DATA / "manifest.json"),
        reserved=[tok.get_vocab_size(), 4095],
        cohort=[r["id"] for r in cohort],
        elapsed_s=perf_counter() - start,
    )
    atomic(REPORT / "dataset.json", result)
    print(stats, examples, frozen["usable"], result["elapsed_s"])


if __name__ == "__main__":
    freeze(TOKEN, fit())
