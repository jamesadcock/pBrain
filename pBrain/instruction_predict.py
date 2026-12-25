"""Preview greedy MQA instruction responses locally. No tools are executed."""
import argparse
import sys

import score
from .audit import require
from .common import read, sha
from .confirm import SEEDS
from .data import prefix
from .instruction_bench import BASE, PLAN, TOKENS, native_tokenizer


def infer(seed, prompts, v5=False):
    import torch
    from .stack import build
    from .train import generate, load
    from .instruction_train import verify
    from .predict import operation_checkpoint

    arm = "control" if v5 else "candidate"
    plan = read(PLAN)
    tok = native_tokenizer(arm)
    require(sha(TOKENS[arm]) == plan["control_tokenizer" if v5 else "tokenizer"], "tokenizer changed")
    require(all(p.strip() and len(prefix(tok,p))+63 <= 128 for p in prompts),
            "supply short, non-empty prompts that fit the 128-token cache")
    path = operation_checkpoint(seed) if v5 else BASE/f"seed-{seed}/model.pt"
    weights = plan["controls"][str(seed)] if v5 else verify(seed)["weights"]
    require(sha(path) == weights, "model changed")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    model = build("mqa").eval()
    model.load_state_dict(load(path), strict=True)
    with torch.inference_mode():
        cache = model.cache()
        return [dict(seed=seed, weights=weights, prompt=p, output=generate(model,tok,p,cache)[0])
                for p in prompts]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="+")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--v5", action="store_true", help="run the original v5 control")
    args = parser.parse_args()
    try:
        rows = infer(args.seed, args.prompts, args.v5)
    except ValueError as exc:
        parser.error(str(exc))
    for row in rows:
        pred = row["output"]
        print(pred["text"])
        try:
            valid = pred["ended"] and score.valid(score.parse(pred["text"]))
        except (ValueError, RecursionError):
            valid = False
        if not valid:
            print("Incomplete or invalid response. No action was taken.", file=sys.stderr)
            raise SystemExit(1)

