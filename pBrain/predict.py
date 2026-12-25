"""Preview one greedy response from the selected local MQA. Never execute it."""
import argparse
from pathlib import Path
import sys

import score

from .accuracy_check import CHOICE
from .audit import require
from .common import CONFIG, RUNS, read, sha
from .confirm import SEEDS, SELECTION, run_id
from .data import TOKEN, prefix, tokenizer
from .lineage import SELECTION_SHA


def checkpoint(seed, control=False):
    require(seed in SEEDS and sha(SELECTION) == SELECTION_SHA, "unknown seed or selection")
    frozen = read(SELECTION)
    require(sha(TOKEN) == frozen["tokenizer"] and sha(CONFIG) == frozen["config"],
            "tokenizer or model settings changed")
    if control:
        name = run_id("mqa", seed)
        path, expected = RUNS / name, frozen["runs"][name]["weights"]
    else:
        choice = read(CHOICE)
        require(choice["experiment"] in ("mqa-accuracy-v1", "mqa-accuracy-v2"), "unknown recipe")
        folder = RUNS / choice["experiment"]
        decision = folder / "validation-decision.json"
        require(sha(decision) == choice["decision_sha256"], "decision changed")
        info = read(decision)
        selected = next(r for r in info["records"] if r["seed"] == seed and r["arm"] == "candidate")
        path = folder / f"mqa-views-{seed}-mps"
        expected = choice["weights"][str(seed)]
        require(info["improved"] and selected["weights"] == expected, "wrong selected model")
    weights = path / "model.pt"
    require(sha(weights) == expected, "weight digest mismatch")
    return weights


def selected_checkpoint(seed):
    """Use v2 until the calendar recipe passes the paired comparison."""
    parent = checkpoint(seed)
    base = RUNS / "mqa-calendar-v3"
    choice = base / "selection.json"
    if not choice.exists():
        return parent
    decision = read(choice)
    plan = read(base / "plan.json")
    require(decision["manifest"] == sha(base / "plan.json") and
            decision["controls"] == plan["controls"] and
            decision["controls"][str(seed)] == sha(parent), "changed calendar parent")
    if not decision["passed"]:
        require(decision["selected"] == "v2", "inconsistent selection")
        return parent
    from . import event_select
    require(decision["selected"] == "v3" and decision["selector"] == sha(Path(event_select.__file__)),
            "changed calendar choice")
    results = [base / "bench" / c / "results.json" for c in ("val", "stress")]
    require(all(sha(p) == decision["results"][p.parent.name] for p in results),
            "changed comparison")
    checks = event_select.criteria(*(read(p) for p in results))
    require(checks == decision["checks"] and all(checks.values()), "failed calendar selection")
    weights = base / f"seed-{seed}" / "model.pt"
    meta = read(weights.parent / "training.json")
    require(meta["manifest"] == decision["manifest"] and meta["control"] == sha(parent) and
            sha(weights) == meta["weights"] == decision["weights"][str(seed)] and
            all(any(r["seed"] == seed and r["arm"] == "candidate" and r["weights"] == meta["weights"]
                    for r in read(p)["records"]) for p in results), "wrong calendar export")
    return weights


def cancellation_checkpoint(seed):
    """The more conservative experimental variant, available explicitly."""
    base = RUNS / "mqa-intent-v4"
    choice = read(base / "selection.json")
    p = base / f"seed-{seed}"
    meta = read(p / "training.json")
    require(meta["manifest"] == choice["manifest"] == sha(base / "plan.json")
            and meta["parent"] == choice["parents"][str(seed)] == sha(selected_checkpoint(seed))
            and meta["weights"] == choice["weights"][str(seed)] == sha(p / "model.pt"),
            "changed cancellation experiment")
    return p / "model.pt"


def operation_checkpoint(seed):
    """Locate the exact v5 export used for this seed's recorded comparison."""
    from . import operation_select as op
    from .operation_bench import BENCH, CHOICE, KNOWN
    from .operation_train import BASE, PLAN
    choice = read(CHOICE)
    plan = read(PLAN)
    key = str(seed)
    parent = cancellation_checkpoint(seed)
    require(choice["manifest"] == sha(PLAN) and choice["selector"] == sha(Path(op.__file__))
            and choice["controls"][key] == plan["controls"][key] == sha(parent)
            and choice["probes"] == sha(op.PROBES), "changed v5 evidence")
    cohorts = {}
    for name in KNOWN:
        path = BENCH / name / "results.json"
        require(sha(path) == choice["results"][name], "changed v5 comparison")
        cohorts[name] = read(path)
    checks, deltas = op.criteria(cohorts, choice["preview_exact"])
    require(checks == choice["checks"] and all(checks.values()) == choice["passed"]
            and deltas == choice["delta_counts"], "inconsistent v5 selection")
    folder = BASE / f"seed-{seed}"
    model = folder / "model.pt"
    training = read(folder / "training.json")
    expected = choice["weights"][key]
    require(training["control"] == sha(parent) and training["manifest"] == sha(PLAN)
            and sha(model) == training["weights"] == expected
            and all(any(row["arm"] == "candidate" and row["seed"] == seed and row["weights"] == expected
                        for row in cohort["records"]) for cohort in cohorts.values()), "wrong v5 export")
    return model


def recovery_checkpoint(seed):
    """Validate the complete v4 → v5 → v5.1 chain for a local preview."""
    from . import recovery_select as rec, operation_select as op
    from .recovery_train import BASE, PLAN
    choice, plan = read(rec.CHOICE), read(PLAN)
    key = str(seed)
    require(choice["manifest"] == sha(PLAN) and choice["parent_decision"] == sha(op.CHOICE)
            and choice["selector"] == sha(Path(rec.__file__)) and choice["probes"] == sha(rec.PROBES)
            and choice["controls"] == plan["controls"] == read(op.CHOICE)["controls"]
            and choice["parents"][key] == plan["parents"][key] == sha(operation_checkpoint(seed)),
            "changed recovery evidence")
    known = {}
    for name in rec.bench.KNOWN:
        path = rec.bench.BENCH / name / "results.json"
        require(sha(path) == choice["results"][name], "changed recovery comparison")
        known[name] = read(path)
    checks, counts, changes = rec.criteria(known, choice["preview_exact"], read(op.CHOICE)["delta_counts"])
    require(choice["checks"] == checks and choice["delta_counts"] == counts and choice["vs_first"] == changes
            and choice["passed"] == all(checks.values())
            and choice["selected"] == ("v5.1" if choice["passed"] else "v5"), "inconsistent recovery decision")
    path = BASE / f"seed-{seed}" / "model.pt"
    training = read(path.parent / "training.json")
    require(training["manifest"] == choice["manifest"] and training["control"] == choice["parents"][key]
            and sha(path) == training["weights"] == choice["weights"][key]
            and all(any(row["arm"] == "candidate" and row["seed"] == seed and row["weights"] == training["weights"]
                        for row in r["records"]) for r in known.values()), "wrong recovery export")
    return path


def current_checkpoint(seed):
    decision = RUNS / "mqa-recovery-v5-1" / "selection.json"
    if decision.is_file():
        checked = recovery_checkpoint(seed)
        return checked if read(decision)["passed"] else operation_checkpoint(seed)
    choice = RUNS / "mqa-operations-v5" / "selection.json"
    if choice.is_file() and read(choice)["passed"]:
        return operation_checkpoint(seed)
    return selected_checkpoint(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    recipe = parser.add_mutually_exclusive_group()
    recipe.add_argument("--control", action="store_true", help="use original confirmation weights")
    recipe.add_argument("--v2", action="store_true", help="use the optimised parent before calendar fine-tuning")
    recipe.add_argument("--v4", action="store_true", help="preview the experimental cancellation fine-tune")
    recipe.add_argument("--v3", action="store_true", help="use the calendar accuracy reference")
    recipe.add_argument("--v5", action="store_true", help="use the audited v5 operation model")
    recipe.add_argument("--v5-1", action="store_true", help="use the calendar recovery pass")
    args = parser.parse_args()
    tok = tokenizer()
    if not args.prompt.strip() or len(prefix(tok, args.prompt)) + 63 > 128:
        parser.error("supply a short, non-empty command that fits the 128-token cache")
    if args.control or args.v2:
        path = checkpoint(args.seed, args.control)
    elif args.v4:
        path = cancellation_checkpoint(args.seed)
    elif args.v3:
        path = selected_checkpoint(args.seed)
    elif args.v5_1:
        path = recovery_checkpoint(args.seed)
    elif args.v5:
        path = operation_checkpoint(args.seed)
    else:
        path = current_checkpoint(args.seed)
    import torch
    from .stack import build
    from .train import generate, load

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = build("mqa").eval()
    model.load_state_dict(load(path))
    with torch.inference_mode():
        result, _, _ = generate(model, tok, args.prompt, model.cache())
    print(result["text"])
    try:
        valid = result["ended"] and score.valid(score.parse(result["text"]))
    except (ValueError, RecursionError):
        valid = False
    if not valid:
        print("Incomplete or invalid response. No action was taken.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

