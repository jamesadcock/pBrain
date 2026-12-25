import hashlib
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "starter"
DATA = ROOT / "data/commands-v1"
RUNS = ROOT / "runs"
REPORT = ROOT / "reports"
CONFIG = ROOT / "experiment.json"
REGISTRY = {
    "dense": "Dense",
    "mqa": "Q",
    "mamba2": "S",
    "conv_mqa": "CQ",
    "hybrid": "CSQ",
}


def encode(obj):
    return (
        json.dumps(
            obj,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def recorded_sha(path):
    """Resolve only byte-exact, documented rename pairs for the frozen local study."""
    from .lineage import RENAMED, SELECTION_SHA

    actual = sha(path)
    try:
        key = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return actual
    entry = RENAMED.get(key)
    selection = REPORT / "frozen-selection.json"
    if entry and entry[0] == actual and selection.is_file() and sha(selection) == SELECTION_SHA:
        return entry[1]
    return actual


def source(name="dense"):
    # Independent mixer additions and reporting changes do not affect earlier runs.
    modules = [
        "__init__",
        "common",
        "data",
        "model",
        "train",
        "bench",
        "pipeline",
        "stack",
    ]
    if name != "dense":
        modules.extend(
            {"Q": "query", "C": "conv", "S": "ssm"}[k] for k in REGISTRY[name]
        )
        if "S" in REGISTRY[name] or "C" in REGISTRY[name]:
            modules.append("local")

    paths = [
        CONFIG,
        ROOT / "requirements.lock",
        *(ROOT / "pBrain" / (m + ".py") for m in modules),
        *sorted(STARTER.glob("*.py")),
    ]
    return digest(encode({p.name: recorded_sha(p) for p in paths}))


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else encode(data))
    tmp.replace(path)


@dataclass(frozen=True)
class Config:
    width: int
    head_dim: int
    vocab_size: int
    ffn: dict[str, int]
    train: dict
    benchmark: dict
    patterns: dict[str, str]


def config(raw=None, paths=(DATA, RUNS, REPORT)):
    c = read(CONFIG) if raw is None else raw
    patterns = {m["id"]: m["pattern"] for m in c["models"]}
    if len(patterns) != len(c["models"]) or any(
        len(p) != 12 or set(p) - set("AQCS") for p in patterns.values()
    ):
        raise ValueError("invalid mixer registry")
    t = c["train"]
    for a, b in [
        (c["width"], c["head_dim"]),
        (c["ssm_inner"], c["head_dim"]),
        (t["batch_examples"], t["initial_microbatch"]),
    ]:
        if min(a, b) <= 0 or a % b:
            raise ValueError("invalid division")
    opts = [
        t[k]
        for k in (
            "min_lr",
            "max_lr",
            "eps",
            "weight_decay",
            "grad_clip",
            "warmup_fraction",
        )
    ]
    if (
        any(not math.isfinite(v) or v < 0 for v in opts + t["betas"])
        or max(t["betas"]) >= 1
        or t["warmup_fraction"] > 1
        or t["min_lr"] > t["max_lr"]
    ):
        raise ValueError("invalid optimiser")
    for i, path in enumerate(paths):
        for other in paths[:i]:
            if path.resolve().is_relative_to(
                other.resolve()
            ) or other.resolve().is_relative_to(path.resolve()):
                raise ValueError("overlapping outputs")
    return Config(
        c["width"],
        c["head_dim"],
        c["vocab_size"],
        c["ffn"],
        t,
        c["benchmark"],
        patterns,
    )


def query(*args):
    try:
        return subprocess.check_output(
            args, stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def rss(value=None, system=sys.platform):
    if value is None:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value * (1 if system == "darwin" else 1024)


def pressure():
    return {
        "free_disk": shutil.disk_usage(ROOT).free,
        "swap": query("sysctl", "-n", "vm.swapusage"),
        "pressure": query("sysctl", "-n", "kern.memorystatus_vm_pressure_level"),
        "peak_rss": rss(),
    }


def doctor():
    start = perf_counter()
    import importlib.metadata as md

    import torch

    config()
    mps = torch.backends.mps
    info = dict(
        os=platform.mac_ver()[0],
        build=query("sw_vers", "-buildVersion"),
        arch=platform.machine(),
        translated=query("sysctl", "-in", "sysctl.proc_translated") or "0",
        ram=query("sysctl", "-n", "hw.memsize"),
        cpu=query("sysctl", "-n", "machdep.cpu.brand_string"),
        python=platform.python_version(),
        source=source(),
        mps_built=mps.is_built(),
        mps_available=mps.is_available(),
        fallback=os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
        deps={k: md.version(k) for k in ("numpy", "torch", "tokenizers", "pytest")},
        intra=torch.get_num_threads(),
        inter=torch.get_num_interop_threads(),
        power=(query("pmset", "-g", "batt") or "unavailable").splitlines()[0],
        power_mode=[
            s.strip()
            for s in (query("pmset", "-g") or "").splitlines()
            if "powermode" in s
        ],
        **pressure(),
    )
    for device in ["cpu"] + (["mps"] if info["mps_available"] else []):
        x = torch.nn.Parameter(torch.ones(2, 2, device=device))
        opt = torch.optim.AdamW([x], lr=0.01)
        (x @ x).sum().backward()
        opt.step()
        if device == "mps":
            torch.mps.synchronize()
        assert x.grad.isfinite().all() and (x < 1).all()
        info[device + "_step"] = "passed"
    info["elapsed_s"] = perf_counter() - start
    atomic(REPORT / "doctor.json", info)
    print(json.dumps(info, indent=2))
