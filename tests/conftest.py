"""Shared fixtures: a generated corpus with its brute-force reference, the index built from it, and which GPU
implementations can run here.

The corpus has 140000 documents: two full tiles of tiled.TILE = 65536 documents (each reordered by per-tile BP, with dense runs: the most
frequent tokens occur in most documents) and a partial third tile.

GPU tests: CUDA / HIP run when a device is visible. OpenCL and Metal are opt-in (FLASH_RETR_TEST_OPENCL=1,
FLASH_RETR_TEST_METAL=1), so that a plain ``pytest`` on a laptop never runs work on its GPU."""
import json
import os
import shutil

import numpy as np
import pytest
from pathlib import Path

from flash_retr import FlashIndex
from flash_retr import tiled as tl

T = tl.TILE   # 65536 documents per tile
N = 2 * T + 8928
TERM_COUNTS = (1, 2, 5, 12, 30)


class Corpus:
    """A random corpus as CSR rows (doc -> tokens, impacts) with zipf-ish token frequencies (token = x^2 // vocab for
    uniform x), so the first tokens occur in most documents."""

    def __init__(self, n, vocab, seed, ties=False, common=0):
        rng = np.random.default_rng(seed)
        width = 40
        x = rng.integers(0, vocab, (n, width))
        x[np.arange(width)[None, :] >= rng.integers(5, width, n)[:, None]] = -1
        t = np.where(x >= 0, (x * x) // vocab, -1)
        if common:   # tokens 0 .. common - 1 also in 70% of the documents each (dense runs)
            t = np.concatenate([t, np.where(rng.random((n, common)) < 0.7, np.arange(common)[None, :], -1)], axis=1)
        t.sort(axis=1)
        t[:, 1:][t[:, 1:] == t[:, :-1]] = -1                       # one posting per (doc, token)
        keep = t >= 0
        self.n = n
        self.indptr = np.concatenate([[0], np.cumsum(keep.sum(axis=1))]).astype(np.int64)
        self.tok = t[keep].astype(np.int64)
        imp = rng.integers(1, 4, len(self.tok)).astype(np.float32) if ties else np.round(rng.uniform(0.1, 3.0, len(self.tok)), 2)
        self.imp = imp.astype(np.float16)
        self.vocab = [f't{i}' for i in range(int(self.tok.max()) + 1)]
        self.docnos = [f'd{i}' for i in range(n)]
        doc = np.repeat(np.arange(n), np.diff(self.indptr))
        o = np.lexsort((doc, self.tok))
        self.tok_ptr = np.concatenate([[0], np.cumsum(np.bincount(self.tok, minlength=len(self.vocab)))]).astype(np.int64)
        self.did, self.timp = doc[o], self.imp[o]

    def write(self, path, lo=0, hi=None, mode='create', skip_g=None):
        """Documents [lo, hi) through TiledWriter.add_csr, in batches that straddle tiles."""
        hi = self.n if hi is None else hi
        with tl.TiledWriter(path, mode=mode, skip_g=skip_g) as w:
            w.add_tokens(self.vocab)
            for s0 in range(lo, hi, 33333):
                s1 = min(hi, s0 + 33333)
                a, b = self.indptr[s0], self.indptr[s1]
                w.add_csr(self.docnos[s0:s1], self.indptr[s0:s1 + 1] - a, self.tok[a:b], self.imp[a:b])
        return FlashIndex(path)

    def docs(self, lo=0, hi=None):
        for i in range(lo, self.n if hi is None else hi):
            a, b = self.indptr[i], self.indptr[i + 1]
            yield {'docno': self.docnos[i], 'toks': {self.vocab[t]: float(v) for t, v in zip(self.tok[a:b], self.imp[a:b])}}

    def postings(self, t):
        s, e = self.tok_ptr[t], self.tok_ptr[t + 1]
        return self.did[s:e], self.timp[s:e]

    def reference(self, ids, ws):
        """float64 scores of every document."""
        scores = np.zeros(self.n, dtype=np.float64)
        for t, w in zip(np.asarray(ids).tolist(), np.asarray(ws).tolist()):
            d, v = self.postings(t)
            np.add.at(scores, d, v.astype(np.float64) * w)
        return scores


def write_v1(src, dst, fmt='flash'):
    """The index at ``src`` in the layout of format version 1 (fmt 'flash') or gass version 5 ('gass'): skiplists
    inline, every tile re-encoded from its postings by the version 1 encoder (skip.encode_tile_inline, which the
    block-max index still uses). Its other files (and block.*) are copied. -> dst."""
    from flash_retr import skip as sk
    src, dst = Path(src), Path(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('blocks', 'skip', 'tile.skip.ptr', 'post', 'tile.ptr',
                                                            'tile.tok.off', 'pt_meta.json'))
    meta, a = tl.load_tiled(src)
    T, g = int(meta['tile_size']), int(meta['skip_g'])
    tile_ptr = [0]
    with open(dst / 'post', 'wb') as fp, open(dst / 'tile.tok.off', 'wb') as fo:
        for t in range(int(meta['num_tiles'])):
            s, e, p0, p1, start, n, dense = tl.tile_runs(meta, a, t)
            ri, doc, imp = tl.decode_runs(np.asarray(a['post'][s:e]), start, n, T, dense)
            cnt = np.bincount(ri, minlength=p1 - p0)
            assert cnt.all()
            words, off = tl.encode_tile_inline(cnt, doc, imp, T, tl.dense_cut(T), g)
            fp.write(words.tobytes())
            fo.write(off.astype(np.uint32).tobytes())
            tile_ptr.append(tile_ptr[-1] + len(words))
    np.array(tile_ptr, np.uint64).tofile(dst / 'tile.ptr')
    m = json.loads((src / 'pt_meta.json').read_text())
    if fmt == 'gass':
        m = dict(m, format='gass', version=5, package_hint='gass', layout='tiled', postings='skip', skip_version=1,
                 dense_min=0.5, num_tokens=meta['num_tokens'], model='some-encoder')
    else:
        m = dict(m, version=1)
    (dst / 'pt_meta.json').write_text(json.dumps(m))
    return dst


def queries(corpus, n, seed=0, max_terms=30):
    """n queries of token ids (= corpus token ids: the writer registers the vocabulary in order) and weights."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        nt = min(TERM_COUNTS[i % len(TERM_COUNTS)], max_terms)
        ids = rng.choice(len(corpus.vocab), nt, replace=False).astype(np.uint32)
        out.append((ids, rng.uniform(0.2, 2.0, nt).astype(np.float32)))
    return out


def check_exact(d, s, ref, k, label=''):
    """Same result size, scores sorted and equal to the reference ranking (up to float32 accumulation), every document
    strictly above the cutoff present, every returned document scored as the reference says (ties at the cutoff may
    differ)."""
    msg = f'{label} k={k}'
    d = np.asarray(d, dtype=np.int64)
    assert len(d) == min(k, int((ref > 0).sum())), msg
    assert len(set(d.tolist())) == len(d), msg + ' duplicate docs'
    assert np.all(np.diff(s) <= 0), msg + ' not sorted'
    top = np.sort(ref)[::-1][:len(d)]
    np.testing.assert_allclose(s, top, rtol=2e-5, atol=1e-5, err_msg=msg)
    np.testing.assert_allclose(s, ref[d], rtol=2e-5, atol=1e-5, err_msg=msg)
    if len(d):
        must = np.nonzero(ref > top[-1] * (1 + 1e-5) + 1e-5)[0]
        assert set(must.tolist()) <= set(d.tolist()), msg + ' missing docs above the cutoff'


def _has_native():
    try:
        from flash_retr import gpu
        return gpu.is_available()
    except Exception:
        return False


def _has_opencl():
    if os.environ.get('FLASH_RETR_TEST_OPENCL') != '1':
        return False
    try:
        from flash_retr.opencl import default_device
        default_device()
        return True
    except Exception:
        return False


def _has_metal():
    if os.environ.get('FLASH_RETR_TEST_METAL') != '1':
        return False
    try:
        from flash_retr.metal import default_device
        default_device()
        return True
    except Exception:
        return False


def _native():
    try:
        from flash_retr._backend import IS_HIP
        return 'hip' if IS_HIP else 'cuda'
    except Exception:
        return 'cuda'


HAS_NATIVE, HAS_OPENCL, HAS_METAL = _has_native(), _has_opencl(), _has_metal()
NATIVE = _native()
needs_native = pytest.mark.skipif(not HAS_NATIVE, reason='no CUDA / HIP device')
IMPLS = [pytest.param(NATIVE, marks=needs_native, id=NATIVE),
         pytest.param('opencl', marks=pytest.mark.skipif(not HAS_OPENCL, reason='opt-in: FLASH_RETR_TEST_OPENCL=1'), id='opencl'),
         pytest.param('metal', marks=pytest.mark.skipif(not HAS_METAL, reason='opt-in: FLASH_RETR_TEST_METAL=1'), id='metal')]


@pytest.fixture(scope='session')
def corpus():
    return Corpus(N, 500, 2)


@pytest.fixture(scope='session')
def index(corpus, tmp_path_factory):
    return corpus.write(tmp_path_factory.mktemp('idx') / 'rand.flash')


@pytest.fixture(scope='session')
def rare():
    """A larger vocabulary: its rarer tokens have runs of at most skip.SHORT postings in a tile (no skiplist); its
    first three tokens are in most documents (dense runs)."""
    return Corpus(N, 20000, 6, common=3)


@pytest.fixture(scope='session')
def rare_index(rare, tmp_path_factory):
    return rare.write(tmp_path_factory.mktemp('idx') / 'rare.flash')


@pytest.fixture(scope='session')
def ties():
    return Corpus(N, 300, 3, ties=True)


@pytest.fixture(scope='session')
def ties_index(ties, tmp_path_factory):
    return ties.write(tmp_path_factory.mktemp('idx') / 'ties.flash')
