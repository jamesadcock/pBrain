"""Score one object per line with id, text (raw decoded string), and ended (saw EOS).

Example from a checkout
    python3 starter/score.py data/commands-v1/val.jsonl predictions.jsonl
Supply a gold file containing exactly the rows in the evaluation cohort.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from make_data import FIELDS, VALUES


def unique_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def parse(text):
    return json.loads(text, object_pairs_hook=unique_keys, parse_constant=invalid_constant)


def valid(obj):
    if not isinstance(obj, dict) or set(obj) != {"tool", "args"}:
        return False
    tool, args = obj["tool"], obj["args"]
    if not isinstance(tool, str) or tool not in FIELDS or not isinstance(args, dict):
        return False
    if set(args) != set(FIELDS[tool]):
        return False
    return all(type(value) is type(VALUES[key][0]) and value in VALUES[key]
               for key, value in args.items())


def assess(gold, pred):
    if type(pred.get("ended")) is not bool or type(pred.get("text")) is not str:
        raise ValueError("prediction requires ended:boolean and text:string")
    target = gold["target"]
    if not valid(target):
        raise ValueError("invalid reference")
    parsed = True
    try:
        obj = parse(pred["text"])
    except (ValueError, RecursionError):
        parsed, obj = False, None
    tool = obj.get("tool") if isinstance(obj, dict) else None
    schema_ok = valid(obj)
    exact = pred["ended"] and schema_ok and obj == target
    return {
        "json_valid": parsed, "schema_valid": schema_ok, "eos": pred["ended"],
        "tool_correct": tool == target["tool"], "exact": exact,
        "emitted_call": bool(schema_ok and FIELDS[tool]),
    }


def index(rows):
    out = {}
    for row in rows:
        if type(row["id"]) is not str or row["id"] in out:
            raise ValueError("bad or duplicate id")
        out[row["id"]] = row
    return out


def summarise(golds, predictions):
    refs, preds = index(golds), index(predictions)
    if not refs or refs.keys() != preds.keys():
        raise ValueError("need the exact same nonempty id set")
    totals, per_tool, correct = Counter(), Counter(), Counter()
    false_calls = negatives = 0
    for uid, ref in refs.items():
        row = assess(ref, preds[uid])
        totals.update(row)
        key = ref["target"]["tool"]
        per_tool[key] += 1
        correct[key] += int(row["exact"])
        if not FIELDS[key]:
            negatives += 1
            false_calls += int(row["emitted_call"])
    return {
        "count": len(refs),
        "rates": {k: v / len(refs) for k, v in totals.items() if k != "emitted_call"},
        "per_tool": {k: {"n": n, "exact": correct[k] / n} for k, n in sorted(per_tool.items())},
        "no_call_count": negatives, "false_call_count": false_calls,
        "false_call_rate": false_calls / negatives if negatives else None,
    }


def load(path):
    with path.open(encoding="utf-8") as stream:
        return [parse(line) for line in stream]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarise(load(args.gold), load(args.predictions)), indent=2))
