"""One-pass, paired CPU audit on the independently frozen command set.

Run once with --resume after sealing selection.json. The --verify mode
reconstructs all results from committed observations without running a model.
"""

import argparse
import fcntl
import json
import os
import runpy
import sqlite3
from importlib.metadata import version
from time import perf_counter_ns

import score
from make_data import normalise

from .accuracy_review import dist, grade, paired
from .audit import require
from .common import CONFIG, DATA, ROOT, RUNS, digest, encode, read, sha
from .confirm import SEEDS, SELECTION, code, run_id
from .confirm_eval import journal
from .data import TOKEN, freeze, prefix, record, rows, tokenizer
from .lineage import SELECTION_SHA

BASE = RUNS / "mqa-accuracy-check-v1"
CHOICE = BASE / "selection.json"
PLAN = BASE / "plan.json"
RESULTS = BASE / "results.json"
GENERATOR = ROOT / "tests" / "independent_commands.py"
GENERATOR_SHA = "fd3a13355b1ca734d12ce1ce21bf9bb31f4190fc0cc0488bfa0893859aee0a0e"
ARMS = ("control", "candidate")
FILES = ("answers.sqlite", "predictions.jsonl", "timing.jsonl", "metrics.json")


def freeze_or_verify(path, value, verify):
    if verify:
        require(path.is_file() and path.read_bytes() == value, f"changed evidence {path}")
    else:
        freeze(path, value)


def prepare():
    """Validate both trained arms before constructing any evaluation requests."""
    choice = read(CHOICE)
    experiment = choice["experiment"]
    require(experiment in ("mqa-accuracy-v1", "mqa-accuracy-v2"), "unrecognised trial")
    trial = RUNS / experiment
    decision_file = trial / "validation-decision.json"
    require(sha(decision_file) == choice["decision_sha256"], "decision changed")
    decision = read(decision_file)
    require(decision["experiment"] == experiment and decision["improved"] is True
            and decision["manifest"] == sha(trial / "plan.json"), "invalid validation choice")
    require(set(choice["weights"]) == {str(s) for s in SEEDS}, "missing selected seeds")
    require(sha(SELECTION) == SELECTION_SHA, "original selection changed")
    original = read(SELECTION)
    require(original["decision"]["overall"]["selected"] == "mqa"
            and original["code"] == code() and original["config"] == sha(CONFIG)
            and original["tokenizer"] == sha(TOKEN), "control, tokenizer or code changed")

    pairs = {}
    records = {(r["arm"], r["seed"]): r for r in decision["records"]}
    require(len(records) == len(decision["records"]) == 6, "incomplete validation")
    for seed in SEEDS:
        control = run_id("mqa", seed)
        baseline = original["runs"][control]
        candidate = f"mqa-views-{seed}-mps"
        for arm, path, expected in (
            ("control", RUNS / control, baseline["weights"]),
            ("candidate", trial / candidate, choice["weights"][str(seed)]),
        ):
            r = records[arm, seed]
            info = read(path / "identity.json")
            training = read(path / "training.json")
            require(sha(path / "model.pt") == expected == training["weights"] == r["weights"]
                    and r["run"] == path.name and info["model"] == "mqa" and info["seed"] == seed
                    and info["config"] == read(CONFIG) and info["inputs"]["hashes"]["tokenizer.json"] == sha(TOKEN)
                    and training["checkpoint"] == r["checkpoint"] and training["steps"] == 1125,
                    f"invalid export {arm} {seed}")
            if arm == "control":
                require(r["checkpoint"] == baseline["checkpoint"], "wrong primary checkpoint")
            else:
                require(info["experiment"] == experiment and info["manifest"] == decision["manifest"],
                        "candidate study changed")
            pairs[f"{arm}-{seed}"] = dict(arm=arm, seed=seed, run=path.name,
                    model=str((path / "model.pt").relative_to(RUNS)), weights=expected,
                    checkpoint=r["checkpoint"])
    require(len({item["weights"] for item in pairs.values()}) == 6, "duplicate weights")

    require(sha(GENERATOR) == GENERATOR_SHA, "changed independent generator")
    gold = runpy.run_path(str(GENERATOR))["build"]()
    ids = [g["id"] for g in gold]
    prompts = {normalise(g["prompt"]) for g in gold}
    require(len(prompts) == len(set(ids)) == len(gold) > 0, "duplicate independent requests")
    tok = tokenizer()
    for g in gold:
        require(score.valid(g["target"]), "invalid independent reference")
        record(tok, g)
        require(len(prefix(tok, g["prompt"])) + 63 <= 128, "generation may overflow cache")
    inputs = read(RUNS / run_id("mqa", SEEDS[0]) / "identity.json")["inputs"]["hashes"]
    overlap = {}
    for split in ("train", "val"):
        require(sha(DATA / f"{split}.jsonl") == inputs[split + ".jsonl"], "changed source split")
        overlap[split] = len(prompts.intersection(normalise(g["prompt"]) for g in rows(split)))
    views = read(trial / "plan.json")["views"]
    require(len(views) == 3, "missing training views")
    for i, view in enumerate(views):
        path = trial / f"prompts-{i}.json"
        require(sha(path) == view["sha256"], "changed training view")
        overlap[f"view-{i}"] = len(prompts.intersection(map(normalise, read(path).values())))
    require(not any(overlap.values()), f"independent request overlap {overlap}")
    sources = {name: sha(ROOT / "pBrain" / name) for name in (
        "accuracy_check.py", "accuracy_review.py", "train.py", "model.py", "query.py",
        "stack.py", "data.py", "bench.py", "confirm_eval.py",
    )}
    plan = dict(selection=sha(CHOICE), decision=sha(decision_file), control=SELECTION_SHA,
                experiment=experiment, generator=GENERATOR_SHA, tokenizer=sha(TOKEN),
                count=len(gold), ids=digest(encode(ids)), cohort=digest(encode(gold)),
                overlap=overlap, sources=sources, weights=pairs, torch=version("torch"),
                precision="float32", device="cpu", threads=1, interop=1,
                decoding="greedy, 64 tokens including EOS, no retries or repair")
    return gold, plan


def observe(path, binding, gold):
    """Run original generation on prompts only. Journal each answer before advancing."""
    import torch
    from .stack import build
    from .train import generate, load

    model_file = RUNS / binding["model"]
    require(sha(model_file) == binding["weights"], "wrong selected weights")
    model = build("mqa").eval()
    model.load_state_dict(load(model_file), strict=True)
    require(sum(p.numel() for p in model.parameters()) == 10098944 and
            all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()),
            "wrong architecture or precision")
    tok = tokenizer()
    cache = model.cache()

    def predict(prompt):
        tick = perf_counter_ns()
        pred, emitted, controls = generate(model, tok, prompt, cache)
        return dict(pred=pred, ns=perf_counter_ns() - tick, emitted=emitted, controls=controls)

    with torch.inference_mode():
        journal(path / "answers.sqlite", binding, gold, predict)


def reconstruct(path, binding, gold, verify):
    """Read the committed journal. An existing receipt must verify before scoring."""
    receipt = path / "receipt.json"
    if verify:
        require(read(receipt) == dict(binding=binding, files={f: sha(path/f) for f in FILES}),
                f"changed receipt {path.name}")
    ids = [g["id"] for g in gold]
    db = sqlite3.connect((path / "answers.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        require(db.execute("SELECT val FROM binding WHERE key='stamp'").fetchone()
                == (digest(encode([binding, ids])),), "journal mismatch")
        raw = db.execute("SELECT idx, uid, payload FROM answers ORDER BY idx").fetchall()
    finally:
        db.close()
    require([(i, uid) for i, uid, _ in raw] == list(enumerate(ids)), "journal order")
    answers = [json.loads(data) for _, _, data in raw]
    require(all(1 <= r["emitted"] <= 64 and r["ns"] > 0 for r in answers), "bad output")
    preds = [dict(id=uid, **r["pred"]) for uid, r in zip(ids, answers, strict=True)]
    timing = [dict(id=uid, ns=r["ns"], emitted=r["emitted"], controls=r["controls"])
              for uid, r in zip(ids, answers, strict=True)]
    result = grade(gold, preds)
    for name, data in (("predictions.jsonl", b"".join(map(encode, preds))),
                       ("timing.jsonl", b"".join(map(encode, timing))),
                       ("metrics.json", encode(result[2]))):
        freeze_or_verify(path / name, data, verify)
    stamp = dict(binding=binding, files={f: sha(path/f) for f in FILES})
    freeze_or_verify(receipt, encode(stamp), verify)
    return result


def run(verify):
    gold, plan = prepare()
    # The first journal was committed before a SQLite URI reader error. Keep
    # its exact plan binding and pin the corrected reader in a separate receipt.
    if PLAN.is_file() and sha(PLAN) == "666980688fae6ea3d86c2baf6ebd5ea20074b2ad67df8cdf07b83930b7da3648":
        original = read(PLAN)
        before = sha(BASE / "original-reader.py")
        after = plan["sources"]["accuracy_check.py"]
        require(before == original["sources"]["accuracy_check.py"] and
                plan == dict(original, sources={**original["sources"], "accuracy_check.py": after}),
                "independent plan changed")
        saved = sha(BASE / "control-17" / "answers.sqlite")
        require(saved == "802e4d13e1030edd2ee46abec99be928dc03ebe5771e574052413f2d2d8b4ae4",
                "original answers changed")
        fix = dict(plan=sha(PLAN), original=before, reader=after, first_journal=saved,
                   reason="Enable SQLite URI parsing for read-only journal verification")
        freeze_or_verify(BASE / "reader-fix.json", encode(fix), verify)
    else:
        freeze_or_verify(PLAN, encode(plan), verify)
    freeze_or_verify(BASE / "commands.jsonl", b"".join(map(encode, gold)), verify)
    records, pairs, receipts = [], [], {}
    initialized = False
    for seed in SEEDS:
        scored = []
        for arm in ARMS:
            key = f"{arm}-{seed}"
            path = BASE / key
            binding = dict(plan=sha(PLAN), **plan["weights"][key])
            complete = (path / "receipt.json").exists()
            if not complete and not verify:
                require(not RESULTS.exists(), "completed run lost its receipt")
                if not initialized:
                    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                "VECLIB_MAXIMUM_THREADS"):
                        os.environ[var] = "1"
                    import torch
                    torch.set_num_threads(1)
                    torch.set_num_interop_threads(1)
                    initialized = True
                print("Scoring", key, flush=True)
                path.mkdir(exist_ok=True)
                observe(path, binding, gold)
            result = reconstruct(path, binding, gold, verify or complete)
            records.append(dict(**result[0], **binding))
            receipts[key] = sha(path / "receipt.json")
            scored.append(result)
            print("Verified", key, flush=True)
        pairs.append(paired(seed, *scored))
    arms = {arm: {k: dist([r[k] for r in records if r["arm"] == arm])
                  for k in ("exact_pct", "false_pct", "exact", "false", "actions")}
            for arm in ARMS}
    output = dict(experiment=plan["experiment"], plan=sha(PLAN), selection=sha(CHOICE),
                  n=len(gold), overlap=plan["overlap"], records=records, pairs=pairs,
                  exact_pp=dist([p["exact_pp"] for p in pairs]),
                  false_pp=dist([p["false_pp"] for p in pairs]), arms=arms, receipts=receipts)
    freeze_or_verify(RESULTS, encode(output), verify)
    print("Independent paired exact gain (pp)", output["exact_pp"])
    print("Independent paired false-call change (pp)", output["false_pp"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume", action="store_true", help="score only outstanding requests")
    mode.add_argument("--verify", action="store_true", help="verify observations without inference")
    args = parser.parse_args()
    with CHOICE.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.verify)
