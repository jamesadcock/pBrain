import csv
import xml.etree.ElementTree as ET

import pytest

from pBrain.audit import collect, metadata, fixed_row
from pBrain.common import REPORT, atomic, read, sha, REGISTRY
from pBrain.evidence import location
from pBrain.pipeline import stage
from pBrain.screen import select


def test_resume_stage(tmp_path):
    atomic(tmp_path / "identity.json", {"source": "local test"})
    calls = []

    def action():
        calls.append(1)
        if len(calls) == 1:
            raise InterruptedError
        atomic(tmp_path / "out.json", {"value": 1})

    def run():
        stage(tmp_path, "check", ["out.json"], action, True)

    with pytest.raises(InterruptedError):
        run()
    assert read(tmp_path / "check.receipt.json")["status"] == "failed"
    run()
    run()
    assert len(calls) == 2
    atomic(tmp_path / "out.json", {"value": 2})
    with pytest.raises(ValueError):
        run()


def test_rule():
    base = dict(
        exact=100,
        total=200,
        negatives=50,
        false_calls=5,
        peak_mib=300,
        p50_ms=25,
        model="a",
    )
    other = dict(base, model="b", exact=96, p50_ms=10)
    assert select([base, other])["selected"] == "b"
    assert select([base, dict(other, false_calls=6)])["selected"] == "a"
    with pytest.raises(ValueError):
        select([base, base])


@pytest.mark.skipif(not (REPORT / "screen.json").exists(), reason="screen pending")
def test_screen():
    items = collect("mps")
    assert items == read(REPORT / "screen.json")["runs"]
    assert [r["model"] for r in csv.DictReader((REPORT / "screen.csv").open())] == list(
        REGISTRY
    )
    for chart in ("cache", "quality"):
        ET.parse(REPORT / f"screen-{chart}.svg")
    p = location("dense")
    info = read(p / "identity.json")
    a = read(p / "fixed-1-32.json")
    for key, value in (
        ("fixed", "bad"),
        ("profile", "confirm"),
        ("precision", "float16"),
        ("trained_on", "cpu"),
        ("samples", 0),
        ("data", {}),
        ("threads", 2),
        ("checkpoint", "bad"),
        ("peak_rss", 0),
    ):
        with pytest.raises(ValueError):
            metadata(
                {**a["meta"], key: value},
                info,
                "fixed",
                1,
                10,
                sha(p / "model.pt"),
                (p / "model.pt").stat().st_size,
                10098944,
                info["source"],
            )
    a["raw"][0]["tokens_s"] = 0
    with pytest.raises(ValueError):
        fixed_row(a, 32, "A" * 12)
