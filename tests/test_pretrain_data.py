from collections import Counter
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from pBrain import pretrain_data as data


def test_splits_before_tokenization_and_duplicate_precedence(tmp_path):
    docs = [f"document {i}" for i in range(1500)]
    seen = set()
    a = list(data.filtered(docs, seen, Counter(), "fine-valid"))
    b = list(data.filtered(docs, seen, Counter(), "fine-train"))
    assert len(a) + len(b) == len(docs) and a and b
    assert all(data.held_out(h) for _, h, _ in a)
    assert not any(data.held_out(h) for _, h, _ in b)
    assert not list(data.filtered(docs, seen, Counter(), "tiny-train"))
    assert data.clean("  Ｗorld\t  café ")[1] == data.clean("World CAFE\u0301")[1]
    for value in (b"\xff", "", "   ", "literal <EOS>", "ab\0c", "a\ufffdb"):
        assert data.clean(value) is None
    path=tmp_path/"tiny"
    path.write_bytes(b"first\nparagraph\n<|endoftext|>\nlast")
    assert list(data.tiny_documents(path)) == [b"first\nparagraph\n", b"last"]


def test_packed_boundary_and_no_repetition(tmp_path):
    class FakeBPE:
        def encode_batch_fast(self, texts, add_special_tokens):
            return [SimpleNamespace(ids=[int(t)]*255) for t in texts]
    docs=[(i,hashlib.sha256(str(i).encode()).digest(),str(40+i)) for i in range(2)]
    row=data.pack(tmp_path,"tiny-train",docs,FakeBPE(),512)
    mm=np.memmap(tmp_path/"tiny-train.u16",mode="r",dtype="<u2")
    s=data.spans(mm)
    assert row["targets"]==512 and row["eos_targets"]==2
    assert np.shares_memory(mm,s) and s.shape==(2,257)
    assert list(s[0])==[3]+[40]*255+[3] and list(s[1])==[3]+[41]*255+[3]
    np.testing.assert_array_equal(s[:,1:].reshape(-1),mm[1:])
    with pytest.raises(ValueError,match="shortfall"):
        data.pack(tmp_path,"short",docs,FakeBPE(),513)


def test_update_mix_order_and_exact_budget():
    streams=data.Shards.__new__(data.Shards)
    streams.training={k:np.repeat((np.arange(n*2)+(100 if k=="fine" else 0))[:,None],257,axis=1)
                      for k,n in data.BLOCKS.items()}
    assert data.cursors(15625)==data.TARGETS and sum(data.TARGETS.values())==200_000_000
    for i in (1,2):
        b=streams.batch(i)
        assert len(b)==50 and sum(b[:,0]<100)==35
        assert len(set(b[:,0]))==50 and all(len(set(row))==1 for row in b)
        np.testing.assert_array_equal(b,streams.batch(i))
    assert data.permutation(1)!=data.permutation(2)
    assert set(streams.batch(1)[:,0]).isdisjoint(streams.batch(2)[:,0])
    with pytest.raises(ValueError):
        streams.batch(15626)


@pytest.mark.skipif(not data.MANIFEST.exists(),reason="requires prepared local shards")
def test_prepared_local_shards_and_tokenizer():
    m=data.verify(audit=True)
    tok=data.Tokenizer.from_file(str(data.TOKEN))
    data.validate_tokenizer(tok)
    assert m["tokenizer"]["sha256"]==data.sha(data.TOKEN)
    assert data.Shards().batch(15625).shape==(50,257)
    assert all(b.shape==(391,257) for b in data.Shards().validation.values())

