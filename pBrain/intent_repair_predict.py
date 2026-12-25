"""Preview a continuation locally, optionally displaying questions for valid clarification replies."""
import argparse
import sys

import score
from .audit import require
from .common import sha
from .confirm import SEEDS
from .data import prefix
from .intent_repair_bench import BASE, native_tokenizer
from .intent_repair_train import verify


def infer(seed, prompts):
    import torch
    from .stack import build
    from .train import generate, load

    tok = native_tokenizer("candidate")
    require(all(p.strip() and len(prefix(tok,p))+63<=128 for p in prompts),
            "supply short non-empty commands that fit the 128-token cache")
    path = BASE/f"seed-{seed}/model.pt"
    weight = verify(seed)["weights"]
    require(sha(path)==weight, "wrong preview weights")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    model = build("mqa").eval()
    model.load_state_dict(load(path),strict=True)
    with torch.inference_mode():
        cache = model.cache()
        return [dict(prompt=p,seed=seed,weights=weight,output=generate(model,tok,p,cache)[0]) for p in prompts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts",nargs="+")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=17)
    parser.add_argument("--ask",action="store_true",help="show a clarification question on stderr")
    parser.add_argument("--compare",choices=["v1","v5"],help="preview an earlier model instead")
    args = parser.parse_args()
    try:
        if args.compare:
            from .instruction_predict import infer as earlier
            rows = earlier(args.seed,args.prompts,v5=args.compare=="v5")
        else:
            rows = infer(args.seed,args.prompts)
    except ValueError as exc:
        parser.error(str(exc))
    for row in rows:
        p = row["output"]
        print(p["text"],flush=True)
        try:
            valid = p["ended"] and score.valid(score.parse(p["text"]))
        except (ValueError, RecursionError):
            valid = False
        if not valid:
            raise SystemExit("Incomplete or invalid response. No action was taken.")
        if args.ask:
            from .intent_repair_questions import question
            text = question(row["prompt"],p)
            if text:
                print(text,file=sys.stderr)


if __name__=="__main__":
    main()

