"""Network-free fixtures for the pinned streaming source and interruption recovery."""
from types import SimpleNamespace
import json

import pytest

from pBrain import pretrain_fineweb as stream
from pBrain.common import atomic, read, sha


@pytest.fixture
def local_source(tmp_path, monkeypatch):
    blocks = [["one", "two", "three", "四"], ["α", "", None, "β"], ["a long final item"]]
    requests = []

    def fetch(start, stop):
        requests.append(start)
        file = stream.DEST / f"{start}-{stop}"
        file.write_bytes(str(start).encode())
        atomic(file.with_suffix(".json"), dict(sha256=sha(file), start=start, end=stop))
        return file

    monkeypatch.setattr(stream, "DEST", tmp_path)
    monkeypatch.setattr(stream, "metadata", lambda: SimpleNamespace(num_row_groups=len(blocks)))
    monkeypatch.setattr(stream, "interval", lambda meta,g: (g,g+1))
    monkeypatch.setattr(stream, "texts", lambda meta,g,path: iter(blocks[g]))
    monkeypatch.setattr(stream, "fetch", fetch)
    return blocks,requests


def test_extend_preserves_prefix_and_skips_empty(local_source):
    blocks, requests = local_source
    small = stream.prepare(1)
    path = stream.DEST / "documents.jsonl"
    prefix = path.read_bytes()
    assert requests == [0] and small["documents"] == 1 and small["next_row"] == 1
    assert stream.prepare(1)==small and requests==[0]
    full=stream.prepare(19)
    assert path.read_bytes().startswith(prefix)
    assert requests==[0,0,1,2]
    expected=[s for n,block in enumerate(blocks) for s in stream.shuffled(list(block),n) if s]
    assert list(map(json.loads,path.read_bytes().splitlines()))==expected
    assert full["sha256"] == sha(path)
    assert full["text_bytes"] == sum(len(t.encode()) for t in expected)
    assert full["skipped"]==2 and full["documents"]==7
    assert len(full["ranges"]) == 3


def test_resume_discards_only_uncommitted_suffix(local_source, monkeypatch):
    _,requests=local_source
    fetch = stream.fetch
    def fail(start,stop):
        if start==1:
            raise ConnectionError("network interrupted")
        return fetch(start,stop)
    monkeypatch.setattr(stream,"fetch",fail)
    with pytest.raises(ConnectionError):
        stream.prepare(20)
    assert not (stream.DEST/"manifest.json").exists()
    state=read(stream.DEST/"progress.json")
    assert state["next_group"]==1
    path=stream.DEST/"documents.jsonl"
    with path.open("ab") as out:
        out.write(b"uncommitted")
    monkeypatch.setattr(stream,"fetch",fetch)
    assert stream.prepare(20)["documents"]==7
    assert b"uncommitted" not in path.read_bytes()
    assert requests == [0,1,2]


def test_reject_corruption_and_shortfall(local_source):
    with pytest.raises(ValueError, match="shortfall"):
        stream.prepare(1000000)
    path=stream.DEST/"documents.jsonl"
    path.write_bytes(b"x"+path.read_bytes()[1:])
    with pytest.raises(ValueError, match="hash changed"):
        stream.prepare(1000000)


def test_shuffle_is_deterministic_and_bounded():
    seq=list(range(stream.BUFFER))
    result=stream.shuffled(seq.copy(),0)
    assert result!=seq and result==stream.shuffled(seq.copy(),0)
    assert result!=stream.shuffled(seq.copy(),1) and sorted(result)==seq
    with pytest.raises(ValueError, match="oversize"):
        stream.shuffled(seq+[None],0)

