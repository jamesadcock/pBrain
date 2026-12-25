"""Add neutral distractions to the original training views, preserving arguments."""
import argparse
import fcntl
import os
from pathlib import Path
import random
import string
import subprocess
import sys
import time

from . import accuracy as suite, variation
from .audit import require
from .common import RUNS, digest, encode, sha
from .data import record, tokenizer

VERSION = "mqa-accuracy-v2"
BASE = RUNS / VERSION
PRIOR = "70ba5c50a46cc2e4678470ff9af9b924a502de266b68228bbaa8d01a7cf60f31"


def rephrase(row, epoch):
    """Mix clean prompts with prompts containing unfamiliar subword sequences."""
    rng = random.Random(f"mqa-noise/{epoch}/{row['id']}")
    text = variation.rephrase(row, epoch)
    if rng.random() >= (0.65, 0.85, 0.70)[epoch]:
        return text
    # Protect multi-word arguments. Even for no-call examples only insert words,
    # never remove any evidence of a missing value, cancellation or refusal.
    words = text.split()
    positions = [0, len(words)]
    protected = list(row["target"]["args"].values())
    for i in range(1, len(words)):
        start = len(" ".join(words[:i]))
        if not any(isinstance(v, str) and " " in v and text.find(v) <= start < text.find(v)+len(v)
                   for v in protected):
            positions.append(i)
    # New letter fragments are independent of intent. They simulate unfamiliar
    # phrasing without introducing numbers, times or extra known slot values.
    for pos in sorted(rng.sample(positions, rng.choice([1, 2, 2, 3])), reverse=True):
        if rng.random() < .75:
            noise = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 8)))
        else:
            noise = rng.choice(("okay", "please", "kindly", "just", "quickly", "if possible",
                                "for me", "now", "actually", "right away", "also", "again"))
        words.insert(pos, noise)
    prompt = " ".join(words)
    require(all(str(value) in prompt for value in protected), "missing argument")
    return prompt


def view(train, epoch):
    tok = tokenizer()
    prompts = {row["id"]: rephrase(row, epoch) for row in train}
    records = {r["id"]: record(tok, dict(r, prompt=prompts[r["id"]])) for r in train}
    return records, prompts, digest(encode(prompts))


def execute(seed, kind):
    path = suite.candidate(seed)
    key, files = suite.stage_files(kind)

    def launch():
        env = dict(os.environ)
        if kind != "train":
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                env[var] = "1"
        env["PBRAIN_START"] = str(time.perf_counter_ns())
        with (path / (key + ".log")).open("a") as log:
            subprocess.run([sys.executable, "-m", "pBrain.refine", "--worker", str(seed), kind],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    suite.stage(path, key, files, launch, True)
    return suite.receipt(path, kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--resume", action="store_true")
    cmd.add_argument("--review", action="store_true")
    cmd.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(sha(Path(variation.__file__)) == PRIOR, "changed original variation")
    # Configure the frozen v1 runner only inside this CLI process. Its source
    # receipt binds accuracy.py and this module, which in turn pins variation.py.
    suite.VERSION, suite.BASE, suite.PLAN = VERSION, BASE, BASE / "plan.json"
    suite.variation = sys.modules[__name__]
    suite.execute = execute
    if args.worker:
        suite.worker(int(args.worker[0]), args.worker[1])
    elif args.review:
        from .accuracy_review import review
        result = review()
        print("Accuracy improved", result["improved"], "paired gain (pp)", result["exact_pp"])
    else:
        BASE.mkdir(parents=True, exist_ok=True)
        with (BASE / "suite.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            suite.run()


if __name__ == "__main__":
    main()

