"""Serial orchestration. A second fixed-work pass rotates starting model by setting."""

import subprocess
import sys
from .bench import launch
from .common import RUNS, REGISTRY, REPORT, atomic, read, sha, source
from .data import freeze
from .common import encode
from .evidence import verified, location
from .pipeline import jobs, stage


def plan(device):
    problems = []
    for name in REGISTRY:
        path = location(name, device)
        state = "resume" if (path / "identity.json").exists() else "new"
        try:
            if (path / "status.json").exists():
                verified(name, device)
                state = "reuse"
            elif state == "resume":
                info = read(path / "identity.json")
                from .data import verify
                from .bench import FIXED

                if (
                    info["model"] != name
                    or info["device"] != device
                    or info["source"] != source(name)
                    or info["inputs"] != verify()
                    or info["fixed"] != sha(FIXED)
                ):
                    raise ValueError("incompatible partial identity")
        except (ValueError, KeyError, OSError, AssertionError) as exc:
            problems.append(name)
            state = f"mismatch ({exc})"
        print(
            name, state, "375 steps, data/commands-v1 → runs/" + path.name, flush=True
        )
    return problems


def pass_order():
    names = list(REGISTRY)
    for i, (kind, t, n) in enumerate(jobs(False)[2:]):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            yield name, t, n


def repeat_path(name, device):
    return RUNS / f"repeat-{name}-screen-17-{device}"


def repeat(device):
    paths = {}
    for name in REGISTRY:
        info = verified(name, device)
        path = repeat_path(name, device)
        path.mkdir(exist_ok=True)
        original = location(name, device) / "model.pt"
        if not (path / "model.pt").exists():
            (path / "model.pt").hardlink_to(original)
        if sha(path / "model.pt") != sha(original):
            raise ValueError("changed repeat checkpoint")
        freeze(
            path / "identity.json",
            encode(dict(info, trained_source=info["source"], source=source(name))),
        )
        paths[name] = path
    manifest = []
    for name, t, n in pass_order():
        path = paths[name]
        key = f"fixed-{t}-{n}"
        print(name, end=" ", flush=True)
        stage(
            path,
            key,
            [key + ".json"],
            lambda p=path, t=t, n=n: launch(p, "fixed", t, n),
            True,
        )
        manifest.append([name, t, n, sha(path / f"{key}.receipt.json")])
    freeze(REPORT / f"repeat-{device}.json", encode(manifest))


def suite(device, dry=False):
    problems = plan(device)
    if problems:
        raise ValueError(f"resolve mismatches before running {problems}")
    if dry:
        print("Then verify or run the 40 interleaved CPU jobs, followed by compare.")
        return
    for name in REGISTRY:
        path = location(name, device)
        if not (path / "status.json").exists():
            cmd = [sys.executable, "-m", "pBrain"]
            if name == "dense":
                for args in (
                    ["doctor"],
                    ["prepare"],
                    ["check", "--model", name],
                    ["memorise"],
                    ["pilot", "--device", device],
                    ["smoke"],
                ):
                    subprocess.run(cmd + args, check=True)
            else:
                subprocess.run(cmd + ["check", "--model", name], check=True)
            subprocess.run(
                cmd
                + [
                    "run",
                    "--model",
                    name,
                    "--profile",
                    "screen",
                    "--seed",
                    "17",
                    "--device",
                    device,
                    "--resume",
                ],
                check=True,
            )
        verified(name, device)
    repeat(device)
    from .screen import compare

    compare(device)
