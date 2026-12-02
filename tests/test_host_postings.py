"""Host postings (FlashRetriever max_gpu_mem_gb / enable_host_postings, CUDA): the document postings that do not fit
the GPU stay in page-locked host memory mapped into it, and both algorithms still return the exact top k. Skipped
without a CUDA device."""
import warnings

import numpy as np
import pytest

from flash_retr import FlashRetriever
from flash_retr import skip as sk
from flash_retr import tiled as tl

from conftest import NATIVE, T, needs_native, queries, check_exact

pytestmark = [needs_native, pytest.mark.skipif(NATIVE != 'cuda', reason='host postings are CUDA only')]

ALGOS = ('bm', 'scan')
HOST = dict(max_gpu_mem_gb=0)


@pytest.fixture(scope='module')
def small_tiles(rare, tmp_path_factory):
    """The rare corpus in tiles of 16384 documents."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(tl, 'TILE', 16384)
        return rare.write(tmp_path_factory.mktemp('t16k') / 'rare16k.flash')


def run(corpus, retr, n=15, seed=0, mask=None):
    qs = queries(corpus, n, seed)
    out = retr.search_ids_batch(qs)
    assert len(out) == n
    for (ids, ws), (d, s) in zip(qs, out):
        ref = corpus.reference(ids, ws)
        if mask is not None:
            ref[~mask] = 0
        check_exact(d, s, ref, retr.num_results)


def host_retriever(index, **kw):
    """A retriever expected to keep postings in host memory (it warns once)."""
    with pytest.warns(UserWarning, match='stay in host memory'):
        r = index.retriever(**kw)
    assert r.host_post is not None and r.post_split is not None
    return r


def tiles_on_gpu(monkeypatch, index, tiles):
    """Make exactly the first ``tiles`` tiles' postings fit the GPU."""
    ptr = tl.load_tiled(index.path)[1]['tile_ptr'].astype(np.int64)
    budget = 4 * (int(ptr[tiles] - ptr[0]) + sk.PAD + 2)
    monkeypatch.setattr(FlashRetriever, '_post_budget', lambda self, free0: budget)
    return int(ptr[tiles] - ptr[0])


@pytest.mark.parametrize('algo', ALGOS)
@pytest.mark.parametrize('k', [10, 1000])
@pytest.mark.parametrize('batch', [1, 8])
@pytest.mark.parametrize('which', ['index', 'rare'])
def test_host_exact(request, which, algo, k, batch):
    """Every posting in host memory (max_gpu_mem_gb=0): dense, skiplist and bare runs read over the bus."""
    idx = request.getfixturevalue('index' if which == 'index' else 'rare_index')
    corpus = request.getfixturevalue('corpus' if which == 'index' else 'rare')
    r = host_retriever(idx, num_results=k, algorithm=algo, max_batch=batch, **HOST)
    assert r.post_split == 0 and r._cuda.split
    run(corpus, r)


@pytest.mark.parametrize('algo', ALGOS)
@pytest.mark.parametrize('tiles', [1, 2])
@pytest.mark.parametrize('which', ['index', 'rare'])
def test_split(request, monkeypatch, which, algo, tiles):
    """The first tiles on the GPU, the rest in host memory: the split is the first word of the first host tile."""
    idx = request.getfixturevalue('index' if which == 'index' else 'rare_index')
    corpus = request.getfixturevalue('corpus' if which == 'index' else 'rare')
    split = tiles_on_gpu(monkeypatch, idx, tiles)
    r = host_retriever(idx, num_results=100, algorithm=algo, max_batch=4)
    assert r.post_split == split
    run(corpus, r)


@pytest.mark.parametrize('algo', ALGOS)
@pytest.mark.parametrize('tiles', [1, 3, 6])
def test_split_small_tiles(small_tiles, rare, monkeypatch, algo, tiles):
    """16K-document tiles (bm's per-item run lookup, scan's exact path) split at several tiles, odd word offsets
    included."""
    tiles_on_gpu(monkeypatch, small_tiles, tiles)
    run(rare, host_retriever(small_tiles, num_results=50, algorithm=algo, max_batch=4), n=10)


@pytest.mark.parametrize('algo', ALGOS)
def test_split_pairs(index, corpus, monkeypatch, algo):
    """The pairs run lookup (large vocabularies) with postings in host memory."""
    monkeypatch.setattr(sk, 'tok_off_auto', lambda meta: False)
    tiles_on_gpu(monkeypatch, index, 1)
    r = host_retriever(index, num_results=100, algorithm=algo)
    assert r.skip_pairs
    run(corpus, r)


@pytest.mark.parametrize('algo', ALGOS)
def test_fits_no_warning(index, corpus, algo):
    """An index that fits is uploaded whole, without a warning, and the kernels are built without the split."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        r = index.retriever(num_results=10, algorithm=algo)
    assert r.host_post is None and r.post_split is None and not r._cuda.split
    run(corpus, r, n=5)


def test_disabled_raises(index, monkeypatch):
    tiles_on_gpu(monkeypatch, index, 1)
    with pytest.raises(MemoryError, match='enable_host_postings'):
        index.retriever(num_results=10, enable_host_postings=False)
    with pytest.raises(MemoryError):
        index.retriever(num_results=10, enable_host_postings=False, max_gpu_mem_gb=0)


def test_dropped_memory_is_free(index):
    """A dropped device array's memory is free at once (numba deferred such frees, which made a retriever built
    after another one keep postings in host memory that fit): the postings budget is the same as before the array
    existed, and less while it lives."""
    from flash_retr import gpu
    r = index.retriever(num_results=10)
    before = r._post_budget(0)
    x = gpu.device_array((512 << 20) // 4, np.uint32)
    assert r._post_budget(0) <= before - (448 << 20)
    del x
    assert abs(r._post_budget(0) - before) < (64 << 20)


def test_rejects(index):
    with pytest.raises(AssertionError):
        index.retriever(num_results=10, max_gpu_mem_gb=-1)


@pytest.mark.parametrize('algo', ALGOS)
def test_max_gpu_mem(index, corpus, algo):
    """max_gpu_mem_gb caps the retriever's GPU memory: a cap just above what the rest needs leaves some postings
    on the device and the others in host memory."""
    r0 = index.retriever(num_results=10, algorithm=algo)
    post = 4 * len(r0.did)
    del r0
    # (the 64 MB slack of _state_bytes dominates at this size: cap at it plus half the postings)
    probe = host_retriever(index, num_results=10, algorithm=algo, **HOST)
    rest = probe._state_bytes() + sum(int(getattr(probe, f).nbytes) for f in ('t_skip', 'tok_max', 't_tile_ptr')
                                      if getattr(probe, f, None) is not None)
    del probe
    cap = (rest + post // 2 + (8 << 20)) / 2 ** 30
    r = index.retriever(num_results=10, algorithm=algo, max_gpu_mem_gb=cap)
    if r.post_split is not None:
        assert 0 <= r.post_split < post // 4
    run(corpus, r)


@pytest.mark.parametrize('algo', ALGOS)
def test_tiles_and_prefix(index, corpus, algo):
    """A tile range and a prefix with postings in host memory."""
    run(corpus, host_retriever(index, num_results=50, algorithm=algo, tiles=(1, 3), **HOST),
        mask=np.arange(corpus.n) >= T, n=8)
    run(corpus, host_retriever(index, num_results=50, algorithm=algo, num_docs=2 * T, **HOST),
        mask=np.arange(corpus.n) < 2 * T, n=8)


def test_exhaustive(index, corpus):
    """num_results=-1 (scan, every document with a non-zero score) from host memory."""
    r = host_retriever(index, num_results=-1, algorithm='scan', max_batch=2, **HOST)
    qs = queries(corpus, 4, seed=5, max_terms=5)
    for (ids, ws), (d, s) in zip(qs, r.search_ids_batch(qs)):
        ref = corpus.reference(ids, ws)
        keep = s > 0
        d, s = d[keep].astype(np.int64), s[keep]
        assert len(d) == int((ref > 0).sum())
        np.testing.assert_allclose(s, ref[d], rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize('algo', ALGOS)
def test_multi_device(index, corpus, algo):
    """Each GPU of a MultiDeviceRetriever keeps its range's postings in host memory (max_gpu_mem_gb per GPU), and
    a split on each."""
    from flash_retr import gpu
    devices = list(range(gpu.device_count()))
    if len(devices) < 2:
        devices = [0, 0]
    with pytest.warns(UserWarning, match='stay in host memory'):
        retr = index.multi_retriever(devices, num_results=100, algorithm=algo, max_batch=4, **HOST)
    assert all(p.host_post is not None for p in retr.parts)
    run(corpus, retr)
