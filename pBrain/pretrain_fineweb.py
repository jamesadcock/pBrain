"""Fetch the pinned text column of FineWeb-Edu with a reproducible bounded shuffle."""
import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

from .common import ROOT, atomic, read, sha

DEST = ROOT / "data/pretrain-v1/raw/fine"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
REPO = "HuggingFaceFW/fineweb-edu"
BASE = f"https://huggingface.co/datasets/{REPO}"
SHARD = "sample/10BT/000_00000.parquet"
URL = f"{BASE}/resolve/{REVISION}/{SHARD}"
SIZE = 2_152_819_114
LFS_SHA = "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871"
FOOTER = 2_149_792_749
FOOTER_SHA = "a568b603db76be7d6a0d3b01dd014ebc185a617149b749821f16dbe0f418d86b"
DEFAULT_BYTES = 215_000_000
SEED = 17
BUFFER = 1000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fetch(start, end, expected=None):
    """Return a cached and verified byte interval [start, end)."""
    check(0 <= start < end <= SIZE, "range out of bounds")
    directory = DEST/"ranges"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/f"{start}-{end}"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        check(path.stat().st_size == end-start and read(receipt) ==
              dict(start=start, end=end, sha256=sha(path), revision=REVISION), "damaged cached range")
    else:
        if expected is None or not path.exists():
            tmp = path.with_suffix(".part")
            completed = subprocess.run([
                "curl", "-fsSL", "--retry", "5", "--retry-all-errors",
                "--max-time", "180", "--max-filesize", str(end-start),
                "--range", f"{start}-{end-1}", "--dump-header", "-",
                "--output", str(tmp), URL], check=True, capture_output=True)
            headers = completed.stdout.decode("latin1").lower().splitlines()
            check(f"content-range: bytes {start}-{end-1}/{SIZE}" in headers and
                  f"x-repo-commit: {REVISION}" in headers and
                  f'x-linked-etag: "{LFS_SHA}"' in headers and tmp.stat().st_size == end-start,
                  "unverified or incomplete FineWeb-Edu source range")
            tmp.replace(path)
        digest = sha(path)
        check(path.stat().st_size == end-start and expected in (None, digest), "wrong source range")
        atomic(receipt, dict(start=start, end=end, sha256=digest, revision=REVISION))
    if expected is not None:
        check(sha(path)==expected, "unexpected parquet metadata")
    return path


def metadata():
    import pyarrow as pa
    import pyarrow.parquet as pq
    footer = fetch(FOOTER, SIZE, FOOTER_SHA).read_bytes()
    meta = pq.ParquetFile(pa.BufferReader(b"PAR1"+footer)).metadata
    check(meta.schema.names[0]=="text" and meta.num_rows==726000, "unexpected source schema")
    return meta


def interval(meta, group):
    column = meta.row_group(group).column(0)
    start = column.dictionary_page_offset or column.data_page_offset
    return start, start+column.total_compressed_size

class Column(io.RawIOBase):
    """A seekable view, exposing only one downloaded parquet column range."""
    def __init__(self, start, stop, path):
        self.start, self.stop, self.pos = start, stop, 0
        self.chunk = path.read_bytes()

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0,self.pos,SIZE)[whence]+offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, count=-1):
        check(self.start <= self.pos <= self.stop and 0 <= count <= self.stop-self.pos,
              f"parquet request outside verified range: pos {self.pos} count {count}")
        i = self.pos-self.start
        self.pos += count
        return self.chunk[i:i+count]


def texts(meta, group, path):
    import pyarrow.parquet as pq
    with Column(*interval(meta, group), path) as stream:
        pf = pq.ParquetFile(stream, metadata=meta, pre_buffer=False)
        table = pf.read_row_group(group, columns=["text"], use_threads=False)
        check(table.num_rows == meta.row_group(group).num_rows, "incomplete text column")
        for value in table.column(0):
            try:
                yield value.as_py()
            except UnicodeDecodeError:
                yield None

def shuffled(values, group):
    """Each fixed source row group is an independently resumable shuffle window."""
    check(len(values) <= BUFFER, "oversize shuffle buffer")
    random.Random(SEED + group).shuffle(values)
    return values


def state_template(wanted):
    return dict(
        dataset=REPO, config="sample-10BT", split="train", field="text",
        revision=REVISION, url=URL, license="odc-by",
        license_url="https://opendatacommons.org/licenses/by/1-0/",
        card=f"{BASE}/blob/{REVISION}/README.md", shard=SHARD,
        shard_size=SIZE, hub_lfs_sha256=LFS_SHA, footer_sha256=FOOTER_SHA,
        source_config_path="sample/10BT/*", source_order="first shard, ascending row groups",
        shuffle="Python random.Random(17 + group_index).shuffle per row group",
        seed=SEED, buffer_docs=BUFFER,
        filters="Skip null, undecodable or empty rows. Further normalisation, deduplication and split occur downstream.",
        format="One UTF-8 JSON string per line", requested_text_bytes=wanted,
        documents=0, skipped=0, text_bytes=0, size=0, sha256=hashlib.sha256().hexdigest(),
        next_group=0, next_row=0, ranges=[], elapsed_s=0.0)


def hash_prefix(path, length):
    h = hashlib.sha256()
    if length:
        with path.open("rb") as src:
            while length:
                chunk = src.read(min(1024*1024, length))
                check(chunk, "short FineWeb-Edu document file")
                h.update(chunk)
                length -= len(chunk)
    return h


def prepare(wanted=DEFAULT_BYTES):
    check(wanted>0, "invalid size")
    DEST.mkdir(exist_ok=True, parents=True)
    with (DEST/"source.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _prepare(wanted)


def _prepare(wanted):
    start = time.monotonic()
    path, progress, manifest = (DEST/n for n in ("documents.jsonl","progress.json","manifest.json"))
    state = state_template(wanted)
    if progress.exists() or manifest.exists():
        previous = read(progress if progress.exists() else manifest)
        for key in ("dataset","config","split","field","revision","shard","hub_lfs_sha256",
                    "footer_sha256","seed","shuffle","buffer_docs","filters","format"):
            check(previous[key] == state[key], f"incompatible FineWeb-Edu {key}")
        state = previous
    else:
        check(not path.exists(), "untracked FineWeb-Edu output")
        atomic(progress,state)
    digest = hash_prefix(path,state["size"])
    check(state["sha256"] == digest.hexdigest(), "FineWeb-Edu document hash changed")
    if manifest.exists() and not progress.exists() and state["text_bytes"] >= wanted:
        check(path.stat().st_size == state["size"], "unexpected suffix in published FineWeb-Edu data")
        return state
    check(shutil.disk_usage(DEST).free > 2**30 + 2*max(0,wanted-state["text_bytes"]), "insufficient free space")
    state["requested_text_bytes"] = max(wanted,state["requested_text_bytes"])
    wanted = state["requested_text_bytes"]
    elapsed = state["elapsed_s"]
    meta = metadata()
    atomic(progress,state)
    if manifest.exists():
        manifest.unlink()  # Unpublish the old digest before explicitly extending the file.
    with path.open("a+b") as out:
        out.truncate(state["size"])  # Discard only a suffix past a verified, committed prefix.
        out.seek(0,2)
        while state["text_bytes"] < wanted:
            group, offset = state["next_group"], state["next_row"]
            check(group < meta.num_row_groups, "FineWeb-Edu source shortfall, first shard exhausted")
            a,b = interval(meta,group)
            source = fetch(a,b)
            record = dict(group=group,**read(source.with_suffix(".json")))
            if offset:
                check(state["ranges"][-1]==record, "changed row group while resuming")
            else:
                state["ranges"].append(record)
            block = shuffled(list(texts(meta,group,source)),group)
            check(0 <= offset < len(block), "bad row cursor")
            for i in range(offset, len(block)):
                value = block[i]
                if not value or not value.strip():
                    state["skipped"] += 1
                else:
                    data = (json.dumps(value,ensure_ascii=False)+"\n").encode()
                    digest.update(data)
                    out.write(data)
                    state["text_bytes"] += len(value.encode())
                    state["documents"] += 1
                if state["text_bytes"] >= wanted:
                    break
            state["next_group"], state["next_row"] = (group+1,0) if i+1==len(block) else (group,i+1)
            out.flush()
            os.fsync(out.fileno())
            state.update(sha256=digest.hexdigest(),size=out.tell(),elapsed_s=elapsed+time.monotonic()-start)
            atomic(progress,state)
            print(f"FineWeb-Edu {state['documents']:,} documents, {state['text_bytes']:,} text bytes",flush=True)
    check(path.stat().st_size==state["size"] and sha(path)==state["sha256"],"FineWeb-Edu output corrupt")
    atomic(manifest,state)
    progress.unlink()
    return state


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, default=DEFAULT_BYTES, help="Minimum UTF-8 document bytes to cache")
    args=parser.parse_args()
    result=prepare(args.bytes)
    print(result["revision"],result["documents"],result["text_bytes"],result["sha256"])

