"""The rename only relates specific source files of the archived experiment."""
from pBrain import common, lineage


def test_recorded_sha_requires_exact_content_path_and_study(tmp_path, monkeypatch):
    source = tmp_path / "module.py"
    source.write_text("original\n")
    candidate = tmp_path / "different.py"
    candidate.write_bytes(source.read_bytes())
    selection = tmp_path / "frozen-selection.json"
    selection.write_text("{}")
    current = common.sha(source)
    prior = common.digest(b"prior")
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "REPORT", tmp_path)
    monkeypatch.setattr(lineage, "RENAMED", {"module.py": (current, prior)})
    monkeypatch.setattr(lineage, "SELECTION_SHA", common.sha(selection))
    assert common.recorded_sha(source) == prior
    assert common.sha(source) == current
    assert common.recorded_sha(candidate) == current
    source.write_text("edited\n")
    assert common.recorded_sha(source) == common.sha(source) != prior
    source.write_bytes(candidate.read_bytes())
    selection.write_text("changed")
    assert common.recorded_sha(source) == current
    selection.unlink()
    assert common.recorded_sha(source) == current
