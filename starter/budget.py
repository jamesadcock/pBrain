"""Analytical design checks only. Run with Python 3.11+ from any directory."""
import argparse
import json
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "experiment.json"


def estimate(cfg, pattern, tokens, itemsize=4):
    """Return unique parameter count and logical cached bytes for batch one."""
    d, h, k = cfg["width"], cfg["head_dim"], cfg["kernel_size"]
    i, n, groups = cfg["ssm_inner"], cfg["ssm_state"], cfg["ssm_groups"]
    if d % h or i % h or groups != 1 or tokens < 1:
        raise ValueError("Expect whole heads, one SSM group and a positive length")
    heads, channels = i // h, i + 2 * n
    weights = {
        "A": 4 * d * d,
        "Q": 2 * d * d + 2 * d * h,
        "C": 4 * d * d + k * d,
        "S": ((2 * i + 2 * n + heads) * d + i * d + channels * (k + 1)
              + 3 * heads + i),
    }
    state = {
        "A": 2 * d * tokens,
        "Q": 2 * h * tokens,
        "C": d * (k - 1),
        "S": i * n + channels * (k - 1),
    }
    params = d * cfg["vocab_size"] + d
    for m in pattern:
        params += weights[m] + 2 * d + 2 * d * cfg["ffn"][m]
    return params, sum(state[m] for m in pattern) * itemsize


def table(cfg):
    lengths = cfg["benchmark"]["context_lengths"]
    rows = {}
    for model in cfg["models"]:
        p, _ = estimate(cfg, model["pattern"], 1)
        if not (9_500_000 <= p <= 10_500_000):
            raise ValueError(f"Outside 10M ±5% for {model['id']}")
        rows[model["id"]] = {
            "parameters": p, "fp32_weight_bytes": p * 4,
            "cache_bytes": {str(t): estimate(cfg, model["pattern"], t)[1] for t in lengths},
        }
    if rows["dense"]["parameters"] != rows["mqa"]["parameters"]:
        raise ValueError("Unmatched dense and MQA counts")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    rows = table(config)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print("Analytical FP32 weights and live cache only, in MiB. Excludes workspace and runtime.")
        labels = config["benchmark"]["context_lengths"]
        print(f"{'model':12}{'params':>12}{'weights':>10}" + "".join(f"{n:>10}" for n in labels))
        for name, row in rows.items():
            sizes = [row["fp32_weight_bytes"], *row["cache_bytes"].values()]
            print(f"{name:12}{row['parameters']:12,}" + "".join(f"{v / 2**20:10.3f}" for v in sizes))
