"""Indexes built from a forward index (flash_retr/forward.py) equal those built from the same documents through
TiledWriter.add_csr, for both forward index layouts; zero weights are dropped."""
import json

import numpy as np
import pytest

from flash_retr import FlashIndex
from flash_retr import forward as fw
from flash_retr import tiled as tl


def write_forward(corpus, path, version=2, batch=50000, zeros=False):
    """corpus as a gass forward index: version 2 (pt_meta.json, indptr / tok / val, tok.txt) or 1 (no pt_meta.json,
    dtype extensions); with zeros, a zero-weight posting is appended to every 7th document (it must be dropped)."""
    path.mkdir()
    (path / 'tok.txt').write_text('\n'.join(corpus.vocab + ['unused']) + '\n')
    batches = []
    for i, d0 in enumerate(range(0, corpus.n, batch)):
        d1 = min(corpus.n, d0 + batch)
        b = path / f'b{i:04d}'
        b.mkdir()
        rows_t, rows_v = [], []
        for d in range(d0, d1):
            a, e = corpus.indptr[d], corpus.indptr[d + 1]
            t, v = corpus.tok[a:e], corpus.imp[a:e]
            if zeros and d % 7 == 0:
                t, v = np.append(t, len(corpus.vocab)), np.append(v, np.float16(0))
            rows_t.append(t)
            rows_v.append(v)
        ip = np.concatenate([[0], np.cumsum([len(t) for t in rows_t])]).astype(np.uint64)
        tok, val = np.concatenate(rows_t).astype(np.uint16), np.concatenate(rows_v).astype(np.float16)
        sfx = ('.u64', '.u16', '.f16') if version == 1 else ('', '', '')
        ip.tofile(b / f'indptr{sfx[0]}')
        tok.tofile(b / f'tok{sfx[1]}')
        val.tofile(b / f'val{sfx[2]}')
        (b / 'docnos.txt').write_text('\n'.join(corpus.docnos[d0:d1]) + '\n')
        (b / 'DONE').write_text('')
        batches.append({'path': b.name, 'first_doc': d0, 'docs': d1 - d0, 'postings': len(tok)})
    if version == 2:
        (path / 'pt_meta.json').write_text(json.dumps({'type': 'forward_index', 'format': 'gass', 'version': 2,
                                                       'tok_dtype': 'uint16', 'batches': batches}))
    return path


@pytest.fixture(scope='module')
def reference(rare, tmp_path_factory):
    return rare.write(tmp_path_factory.mktemp('ref') / 'ref.flash')


@pytest.mark.parametrize('version', [1, 2])
@pytest.mark.parametrize('zeros', [False, True])
def test_same_index(rare, reference, tmp_path, version, zeros):
    fwd = write_forward(rare, tmp_path / 'fwd', version=version, zeros=zeros)
    idx = FlashIndex(tmp_path / 'idx.flash')
    idx.indexer().index_forward(fwd)
    for f in ('post', 'skip', 'tile.ptr', 'tile.tok', 'tile.tok.off', 'tile.perm'):
        assert (idx.path / f).read_bytes() == (reference.path / f).read_bytes(), f
    # tok.max: the forward index's vocabulary has one token more (never used, or only with weight 0)
    tm, rm = np.fromfile(idx.path / 'tok.max', np.float32), np.fromfile(reference.path / 'tok.max', np.float32)
    assert np.array_equal(tm[:len(rm)], rm) and not tm[len(rm):].any()
    assert tl.read_meta(idx.path)['num_docs'] == rare.n
    from npids import Lookup
    lk = Lookup(str(idx.path / 'docnos.npids'))
    assert lk.fwd.lookup(np.array([0, 1, rare.n - 1])).tolist() == [rare.docnos[0], rare.docnos[1], rare.docnos[-1]]


def test_build_cli(rare, reference, tmp_path):
    fwd = write_forward(rare, tmp_path / 'fwd')
    fw.main([str(fwd), str(tmp_path / 'cli.flash'), '--no-block-max'])
    assert (tmp_path / 'cli.flash' / 'post').read_bytes() == (reference.path / 'post').read_bytes()


def test_incomplete_batch(rare, tmp_path):
    fwd = write_forward(rare, tmp_path / 'fwd')
    (fwd / 'b0001' / 'DONE').unlink()
    with pytest.raises(ValueError, match='not complete'):
        FlashIndex(tmp_path / 'x.flash').indexer().index_forward(fwd)
