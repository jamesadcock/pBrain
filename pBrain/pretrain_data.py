"""Pinned, document-isolated next-token data. No command validation/test access."""
from array import array
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import unicodedata

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .common import ROOT, DATA, atomic, digest, encode, read, sha
from .data import EOS, SPECIAL, canonical, freeze

PROFILE = ROOT / "pretrain-v1.json"
BASE = ROOT / "data/pretrain-v1"
TINY = BASE / "raw/tiny"
FINE = BASE / "raw/fine"
TOKEN = BASE / "tokenizer.json"
MANIFEST = BASE / "manifest.json"
TINY_REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
FINE_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
TINY_HASH = {"train": "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443",
             "valid": "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"}
DELIM = b"<|endoftext|>"
BLOCKS = {"tiny":35,"fine":15}
TARGETS = {"tiny":140_000_000, "fine":60_000_000}
VALID = 391 * 256
INDEX = np.dtype([("number","<u8"),("sha256","V32"),("end","<u8")])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def raw_tiny(split):
    return TINY/f"TinyStoriesV2-GPT4-{split}.txt"


def fetch_tiny():
    TINY.mkdir(parents=True, exist_ok=True)
    files = {}
    for split in ("valid","train"):
        dst = raw_tiny(split)
        url = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{TINY_REV}/{dst.name}"
        if not dst.exists():
            tmp = dst.with_suffix(".txt.part")
            subprocess.run(["curl","-fsSL","--retry","5","--retry-all-errors","--connect-timeout","25",
                            "--continue-at","-","-o",str(tmp),url], check=True)
            check(sha(tmp)==TINY_HASH[split], f"bad download {tmp}")
            tmp.replace(dst)
        check(sha(dst)==TINY_HASH[split], f"wrong TinyStories V2 {split}")
        with dst.open("rb") as f:
            check(DELIM in f.read(65536).splitlines(), "unexpected TinyStories separator")
        files[split]=dict(path=dst.name,url=url,sha256=TINY_HASH[split],bytes=dst.stat().st_size)
    return dict(repo="roneneldan/TinyStories",revision=TINY_REV,license="cdla-sharing-1.0",
                separator=DELIM.decode(),files=files)


def tiny_documents(path):
    with path.open("rb") as stream:
        parts=[]
        for line in stream:
            if line.strip()==DELIM:
                yield b"".join(parts)
                parts=[]
            else:
                parts.append(line)
        if parts:
            yield b"".join(parts)


def fine_documents(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def clean(raw):
    try:
        text=(raw.decode("utf8") if isinstance(raw,bytes) else raw).strip()
        if not text or len(text)>1_000_000 or "\x00" in text or "\ufffd" in text or any(t in text for t in SPECIAL):
            return None
        normal=" ".join(unicodedata.normalize("NFKC",text).casefold().split())
        if not normal:
            return None
        return text,hashlib.sha256(normal.encode()).digest()
    except (UnicodeError,AttributeError):
        return None


def held_out(key):
    return int.from_bytes(key[:8],"big") % 128 == 0


def filtered(raw, seen, stats, split):
    for i,doc in enumerate(raw):
        stats["scanned"]+=1
        item=clean(doc)
        if item is None:
            stats["corrupt_or_empty"]+=1
            continue
        text,key=item
        if split=="tiny-valid" and i==0:  # Official validation starts mid-sentence.
            seen.add(key)
            stats["fragment"]+=1
            continue
        if split.startswith("fine-") and held_out(key)!=(split=="fine-valid"):
            stats["other_split"]+=1
            continue
        if key in seen:
            stats["duplicate_or_reserved"]+=1
            continue
        seen.add(key)
        stats["eligible"]+=1
        yield i,key,text


def raw_stream(name):
    return (fine_documents(FINE/"documents.jsonl") if name=="fine"
            else tiny_documents(raw_tiny("train")))


def tokenizer_sample(seen):
    # Deterministic bounded training sample, about 70:30 by UTF-8 bytes.
    sample=[]
    taken=set(seen)
    info={}
    for name,limit in [("fine",4_500_000),("tiny",10_500_000)]:
        n=size=0
        for i,key,text in filtered(raw_stream(name),taken,Counter(),name+"-train"):
            if i%3:
                continue
            sample.append(text)
            size+=len(text.encode())
            n+=1
            if size>=limit:
                break
        check(size>=limit,f"insufficient {name} BPE sample")
        info[name]=dict(documents=n,bytes=size)
    commands=DATA/"train.jsonl"
    if commands.is_file():
        check(sha(commands)==read(DATA/"freeze.json")["hashes"]["train.jsonl"],"changed command train")
        with commands.open("rb") as f:
            for _ in range(512):
                r=json.loads(next(f))
                sample.extend((r["prompt"],canonical(r)))
        info["commands"]=dict(rows=512,sha256=sha(commands),purpose="tokenizer only")
    info["sample_sha256"]=digest(encode(sample))
    return sample,info


def fit(sample):
    tok=Tokenizer(models.BPE())
    tok.pre_tokenizer=pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=4096,special_tokens=SPECIAL,show_progress=False,
                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(iter(sample), trainer, length=len(sample))
    validate_tokenizer(tok)
    return tok


def validate_tokenizer(tok):
    check(tok.get_vocab_size()==4096 and [tok.token_to_id(t) for t in SPECIAL]==[0,1,2,3],"BPE contract")
    check(all(tok.token_to_id(b) is not None for b in pre_tokenizers.ByteLevel.alphabet()),"byte coverage")
    for text in ('🙂 naïve London £ हिन्दी 中文\n','{"tool":"add_event","args":{"time":"19:07"}}',
                 '09:35 0123456789','café\tÅ'):
        enc=tok.encode(text)
        check(tok.decode(enc.ids)==text,"lossy BPE")
        for c in text:
            if c.isdigit():
                check(len(tok.encode(c).ids)==1 and tok.encode(c).ids[0] in enc.ids,"merged digit")


def reserve(seen):
    valid={}
    stats={}
    for name,stream in [("tiny",tiny_documents(raw_tiny("valid"))),("fine",raw_stream("fine"))]:
        c=Counter()
        # Reserve *all* held-out hashes before fitting. Retain only a bounded prefix for scoring.
        keep=[]
        size=0
        for row in filtered(stream,seen,c,name+"-valid"):
            if size<2_000_000:
                keep.append(row)
                size+=len(row[2])
        valid[name]=keep
        stats[name]=dict(c)
    return valid,stats


def pack(folder,stem,documents,tok,targets):
    """One contiguous uint16 shard per source/split, plus a document end-offset index."""
    data=folder/(stem+".u16")
    index=folder/(stem+".idx")
    temporary=data.with_suffix(".u16.tmp")
    offsets=index.with_suffix(".idx.tmp")
    need=targets+1
    written=1
    count=0
    eos=0
    dropped=0
    check(sys.byteorder=="little","little-endian host required")
    with temporary.open("wb") as f, offsets.open("wb") as ids:
        array("H",[EOS]).tofile(f)
        iterator=iter(documents)
        while written<need:
            chunk=[]
            chars=0
            for item in iterator:
                chunk.append(item)
                chars+=len(item[2])
                if len(chunk)>=256 or chars>=512_000:
                    break
            check(chunk, f"{stem} shortfall at {written-1:,} of {targets:,} targets")
            encoded=tok.encode_batch_fast([x[2] for x in chunk],add_special_tokens=False)
            batch=array("H")
            for (number,key,_),enc in zip(chunk,encoded,strict=True):
                tokens=enc.ids
                check(tokens and min(tokens)>=4 and max(tokens)<4096,"special or invalid document token")
                tokens.append(EOS)
                take=min(len(tokens),need-written)
                batch.extend(tokens[:take])
                written+=take
                count+=1
                eos+=int(take==len(tokens))
                ids.write(number.to_bytes(8,"little")+key+written.to_bytes(8,"little"))
                if written==need:
                    dropped=len(tokens)-take
                    break
            batch.tofile(f)
            if count%32768==0:
                print(stem,format(written-1,","),"targets",flush=True)
    temporary.replace(data)
    offsets.replace(index)
    return dict(documents=count,targets=targets,tokens=written,terminal_trim=dropped,eos_targets=eos,
                sha256=sha(data),index_sha256=sha(index),bytes=data.stat().st_size)

def spans(tokens):
    check(len(tokens)>1 and (len(tokens)-1)%256==0, "incomplete token span")
    return np.lib.stride_tricks.sliding_window_view(tokens,257)[::256]


def cursors(completed):
    return {k:completed*v*256 for k,v in BLOCKS.items()}


def permutation(step):
    order=list(range(50))
    random.Random(f"mqa-pretrain-v1/17/{step}").shuffle(order)
    return order


class Shards:
    def __init__(self, root=BASE):
        self.training={}
        self.validation={}
        for name in BLOCKS:
            for split,group in [("train",self.training),("valid",self.validation)]:
                shard=np.memmap(root/f"{name}-{split}.u16",mode="r",dtype="<u2")
                group[name]=spans(shard)

    def batch(self,step):
        check(1<=step<=15625,"update outside the training budget")
        ordered=np.concatenate([self.training[name][(step-1)*n:step*n] for name,n in BLOCKS.items()])
        check(ordered.shape==(50,257),"not enough blocks")
        return ordered[permutation(step)]


def verify_shards(root, info, targets=TARGETS, val=VALID, audit=False):
    check(set(info)=={f"{n}-{s}" for n in targets for s in ("train","valid")},"incomplete shard set")
    hashes=set()
    for stem,m in info.items():
        name,split=stem.split("-")
        path=root/f"{stem}.u16"
        idx=root/f"{stem}.idx"
        n=targets[name] if split=="train" else val
        check(m["targets"]==n and m["tokens"]==n+1 and path.stat().st_size==2*(n+1)
              and sha(path)==m["sha256"] and sha(idx)==m["index_sha256"],f"corrupt data {stem}")
        records=np.memmap(idx,mode="r",dtype=INDEX)
        check(len(records)==m["documents"] and int(records[-1]["end"])==n+1
              and np.all(records["end"][1:]>records["end"][:-1]),"document index")
        if audit:
            tokens=np.memmap(path,dtype="<u2",mode="r")
            check(tokens[0]==EOS and tokens.min()>=EOS and tokens.max()<4096, "invalid packed tokens")
            check(sum(np.count_nonzero(tokens[i:i+1_000_000]==EOS)
                      for i in range(1,len(tokens),1_000_000))==m["eos_targets"],"EOS mismatch")
            before=len(hashes)
            hashes.update(bytes(h) for h in records["sha256"])
            check(len(hashes)==before+len(records),"duplicate document across shards")


def verify(audit=False):
    m=read(MANIFEST)
    check(m["profile"]==sha(PROFILE) and m["tokenizer"]["sha256"]==sha(TOKEN)
          and m["sources"]["tiny"]["revision"]==TINY_REV and m["sources"]["fine"]["revision"]==FINE_REV,
          "changed pretraining data recipe")
    validate_tokenizer(Tokenizer.from_file(str(TOKEN)))
    verify_shards(BASE,m["shards"],audit=audit)
    return m


def prepare():
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/"prepare.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if MANIFEST.exists():
            verify(audit=True)
            print("Verified",MANIFEST,sha(MANIFEST))
            return
        start=time.time()
        check(shutil.disk_usage(BASE).free>8*2**30,"need 8 GiB free space for data and checkpoints")
        tiny=fetch_tiny()
        if not (FINE/"manifest.json").exists():
            subprocess.run([sys.executable,"-B","-m","pBrain.pretrain_fineweb"],check=True)
        fine=read(FINE/"manifest.json")
        check(fine["revision"]==FINE_REV and sha(FINE/"documents.jsonl")==fine["sha256"],
              "changed FineWeb-Edu source")
        raw_ready=time.time()
        os.environ["TOKENIZERS_PARALLELISM"]="true"
        os.environ.setdefault("RAYON_NUM_THREADS","6")
        seen=set()
        valid,counts=reserve(seen)
        print("Reserved",counts,flush=True)
        samples,fit_info=tokenizer_sample(seen)
        fit_stamp=BASE/"bpe-fit.json"
        if fit_stamp.exists():
            info=read(fit_stamp)
            check(info["sample"]==fit_info and info["sha256"]==sha(TOKEN),"changed tokenizer or inputs")
            tok=Tokenizer.from_file(str(TOKEN))
            validate_tokenizer(tok)
        else:
            tok=fit(samples)
            freeze(TOKEN,tok.to_str().encode())
            info=dict(sha256=sha(TOKEN),sample=fit_info,entries=4096,special=SPECIAL,
                      method="ByteLevel BPE, no prefix space, individual digits, all 256 bytes")
            freeze(fit_stamp,encode(info))
        del samples
        bpe_ready=time.time()
        print("Tokenizer",info,flush=True)
        shards={}
        for name in BLOCKS:
            stem=name+"-valid"
            shards[stem]=pack(BASE,stem,valid[name],tok,VALID)
        for name in ("fine","tiny"):
            stem=name+"-train"
            stats=Counter()
            docs=filtered(raw_stream(name),seen,stats,stem)
            shards[stem]=pack(BASE,stem,docs,tok,TARGETS[name])
            counts[stem]=dict(stats)
            print(stem,shards[stem],flush=True)
        del seen
        verify_shards(BASE,shards,audit=True)
        end=time.time()
        m=dict(version="pretrain-v1",profile=sha(PROFILE),builder=sha(Path(__file__)),
               sources=dict(tiny=tiny,fine=fine),tokenizer=info,shards=shards,scan=counts,
               order="Source order within streams. Per-update Python Random keyed by mqa-pretrain-v1/17/step.",
               validation="Entire TinyStories V2 valid excluded. FineWeb-Edu first 64 digest bits mod 128 = 0.",
               filters=["Strip outer whitespace. Reject invalid UTF-8, NUL, replacement character, empty text, "
                        "literal special tokens and documents above 1M characters. Skip initial valid fragment.",
                        "Deduplicate NFKC casefolded whitespace-collapsed SHA-256. Validation takes precedence, "
                        "then FineWeb-Edu, then TinyStories. Scan counts include final bounded batch read-ahead."],
               layout="LE uint16. Initial EOS as context, EOS between documents. Each document index stores "
                      "zero-based input ordinal, 32-byte hash and exclusive end offset as <Q32sQ.",
               times=dict(start=start,raw_ready=raw_ready,bpe_ready=bpe_ready,end=end,
                          validation_split_and_fit_s=bpe_ready-raw_ready,packing_and_audit_s=end-bpe_ready,
                          preprocessing_s=end-raw_ready,invocation_s=end-start))
        freeze(MANIFEST,encode(m))
        print("Prepared",MANIFEST,sha(MANIFEST),m["times"],flush=True)


if __name__=="__main__":
    prepare()

