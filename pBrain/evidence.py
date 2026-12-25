"""Match immutable receipts to their original sources and common data."""

from .common import recorded_sha
from .common import (
    REPORT,
    RUNS,
    ROOT,
    CONFIG,
    STARTER,
    read,
    sha,
    source,
    encode,
    digest,
)
from .data import verify
from .bench import FIXED


def location(name, device="mps"):
    return RUNS / f"{name}-screen-17-{device}"


def report_path(name):
    return REPORT / ("control.md" if name == "dense" else name + ".md")


def verified(name, device="mps"):
    path = location(name, device)
    status = read(path / "status.json")
    info = read(path / "identity.json")
    if (
        status["run"] != path.name
        or status["status"] != "passed"
        or status["identity"] != sha(path / "identity.json")
    ):
        raise ValueError("run identity mismatch")
    if (
        info["model"] != name
        or info["device"] != device
        or info["inputs"] != verify()
        or info["fixed"] != sha(FIXED)
    ):
        raise ValueError("input or backend mismatch")
    if info["source"] != source(name):
        if name != "dense":
            raise ValueError("model or shared code changed")
        paths = [
            CONFIG,
            ROOT / "requirements.lock",
            *(RUNS / "control-source").glob("*.py"),
            *STARTER.glob("*.py"),
        ]
        if (
            info["source"] != digest(encode({p.name: recorded_sha(p) for p in paths}))
            or source() != read(REPORT / "dense-regression.json")["runtime_source"]
        ):
            raise ValueError("unverified control version")
    from .pipeline import jobs

    expected = {"train", *(f"{k}-{t}-{n}" for k, t, n in jobs(False))}
    if set(status["stages"]) != expected or status["report"] not in {sha(report_path(name)), recorded_sha(report_path(name))}:
        raise ValueError("missing stages or changed report")
    for key, h in status["stages"].items():
        file = path / f"{key}.receipt.json"
        rec = read(file)
        if (
            sha(file) != h
            or rec["status"] != "passed"
            or rec["stage"] != key
            or rec["source"] != info["source"]
        ):
            raise ValueError(f"invalid receipt {key}")
        for f, v in rec["files"].items():
            if sha(path / f) != v:
                raise ValueError(f"changed evidence {f}")
    return info
