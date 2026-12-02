"""Retrieval on a GPU: both algorithms return the exact top k against a brute-force reference computed from the
corpus (k, batch sizes, ties, prefixes, soft deletes, the pairs run lookup, several devices, dense / skiplist / bare
runs, skip group sizes, smaller tiles, migrated indexes). Skipped without a device; OpenCL and Metal are opt-in (see
conftest.py)."""
import shutil

import numpy as np
import pandas as pd
import pytest

from flash_retr import FlashIndex, MultiDeviceRetriever
from flash_retr import skip as sk
from flash_retr import tiled as tl

from flash_retr import migrate as mg

from conftest import IMPLS, NATIVE, Corpus, T, check_exact, needs_native, queries, write_v1

ALGOS = ('bm', 'scan')


def run(corpus, retr, n=15, seed=0, mask=None, label=''):
    qs = queries(corpus, n, seed)
    out = retr.search_ids_batch(qs)
    assert len(out) == n
    for (ids, ws), (d, s) in zip(qs, out):
        ref = corpus.reference(ids, ws)
        if mask is not None:
            ref[~mask] = 0
        check_exact(d, s, ref, retr.num_results, label)


@pytest.mark.parametrize('impl', IMPLS)
@pytest.mark.parametrize('algo', ALGOS)
@pytest.mark.parametrize('k', [10, 1000])
@pytest.mark.parametrize('batch', [1, 8])
@pytest.mark.parametrize('which', ['index', 'rare'])
def test_exact(request, which, impl, algo, k, batch):
    """'index': dense and skiplist runs; 'rare' (a larger vocabulary): mostly skiplist and bare runs, a few dense."""
    idx, corpus = request.getfixturevalue(f'{which}' if which == 'index' else 'rare_index'), \
        request.getfixturevalue('corpus' if which == 'index' else 'rare')
    retr = idx.retriever(num_results=k, algorithm=algo, implementation=impl, max_batch=batch)
    run(corpus, retr)
    if impl == NATIVE:   # the skiplists and their lookup are on the device, beside the postings
        assert retr.skip_bytes > 0


@pytest.fixture(scope='module')
def skip_g_index(tmp_path_factory):
    out = {}

    def get(g):
        if g not in out:
            c = Corpus(T + 7000, 3000, 21, common=2)
            out[g] = (c, c.write(tmp_path_factory.mktemp('g') / f'g{g}.flash', skip_g=g))
        return out[g]
    return get


@pytest.mark.parametrize('impl', IMPLS)
@pytest.mark.parametrize('algo', ALGOS)
@pytest.mark.parametrize('g', [2, 256])
def test_skip_group_sizes(skip_g_index, impl, algo, g):
    """Other skip group sizes (skip_g): many small groups, or one group per scan part."""
    corpus, idx = skip_g_index(g)
    run(corpus, idx.retriever(num_results=100, algorithm=algo, implementation=impl, max_batch=4), n=10)


@pytest.fixture(scope='module')
def migrated(rare_index, tmp_path_factory):
    d = tmp_path_factory.mktemp('mig')
    return mg.migrate(write_v1(rare_index.path, d / 'v1', 'gass'), d / 'v2')


@pytest.mark.parametrize('impl', IMPLS)
@pytest.mark.parametrize('algo', ALGOS)
def test_migrated(migrated, rare_index, rare, impl, algo):
    """An index converted from the inline layout (gass version 5) by flash_retr.migrate: exact, and the same
    results as the index written in the current layout."""
    a = migrated.retriever(num_results=100, algorithm=algo, implementation=impl, max_batch=4)
    b = rare_index.retriever(num_results=100, algorithm=algo, implementation=impl, max_batch=4)
    run(rare, a)
    qs = queries(rare, 10, seed=7)
    for (d0, s0), (d1, s1) in zip(a.search_ids_batch(qs), b.search_ids_batch(qs)):
        # (float atomics add a document's terms in arrival order: scores may differ in the last bit)
        np.testing.assert_allclose(s0, s1, rtol=1e-6)
        cut = s0[-1] * (1 + 1e-5)
        assert set(np.asarray(d0)[s0 > cut].tolist()) == set(np.asarray(d1)[s1 > cut].tolist())


@pytest.fixture(scope='module')
def small_tiles(rare, tmp_path_factory):
    """The rare corpus in tiles of 16384 documents (any power of two is read): bm's units span tiles (the kernels look
    runs up per item instead of once per unit) and scan's blocks are whole tiles (exact ranges)."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(tl, 'TILE', 16384)
        return rare.write(tmp_path_factory.mktemp('t16k') / 'rare16k.flash')


@pytest.mark.parametrize('impl', IMPLS)
@pytest.mark.parametrize('algo', ALGOS)
def test_small_tiles(small_tiles, rare, impl, algo, monkeypatch):
    assert tl.read_meta(small_tiles.path)['tile_size'] == 16384
    if algo == 'bm' and impl in ('opencl', 'metal'):   # (their bm keeps a unit within a tile)
        with pytest.raises(ValueError):
            small_tiles.retriever(num_results=50, algorithm=algo, implementation=impl)
        return
    run(rare, small_tiles.retriever(num_results=50, algorithm=algo, implementation=impl, max_batch=4))
    run(rare, small_tiles.retriever(num_results=50, algorithm=algo, implementation=impl, tiles=(2, 9)),
        mask=np.arange(rare.n) >= 2 * 16384, n=5)
    if impl == NATIVE:
        monkeypatch.setattr(sk, 'tok_off_auto', lambda meta: False)
        run(rare, small_tiles.retriever(num_results=50, algorithm=algo, implementation=impl, max_batch=4), n=8)


@pytest.mark.parametrize('impl', IMPLS)
@pytest.mark.parametrize('algo', ALGOS)
def test_ties(ties_index, ties, impl, algo):
    """Integer impacts: many documents share the k-th score."""
    run(ties, ties_index.retriever(num_results=100, algorithm=algo, implementation=impl, max_batch=4), seed=3)


@pytest.mark.parametrize('impl', IMPLS)
@pytest.mark.parametrize('algo', ALGOS)
def test_prefix(index, corpus, impl, algo):
    """num_docs: only the first tiles are searched."""
    for nd in (T, 2 * T):
        mask = np.arange(corpus.n) < nd
        run(corpus, index.prefix(nd).retriever(num_results=50, algorithm=algo, implementation=impl), mask=mask)
        run(corpus, index.retriever(num_results=50, algorithm=algo, implementation=impl, num_docs=nd), n=5, mask=mask)


@pytest.mark.parametrize('impl', IMPLS)
@pytest.mark.parametrize('algo', ALGOS)
def test_tile_range(index, corpus, impl, algo):
    """tiles=(t0, t1) past tile 0 (a multi-GPU range): results keep their global doc ids."""
    mask = (np.arange(corpus.n) >= T)
    run(corpus, index.retriever(num_results=50, algorithm=algo, implementation=impl, tiles=(1, 3)), mask=mask)


@pytest.mark.parametrize('impl', IMPLS)
def test_exhaustive(index, corpus, impl):
    """num_results=-1: every document with a non-zero score, sorted by score then doc id."""
    retr = index.retriever(num_results=-1, algorithm='scan', implementation=impl, max_batch=2)
    qs = queries(corpus, 4, seed=5, max_terms=5)
    for (ids, ws), (d, s) in zip(qs, retr.search_ids_batch(qs)):
        ref = corpus.reference(ids, ws)
        keep = s > 0
        d, s = d[keep].astype(np.int64), s[keep]
        assert len(d) == int((ref > 0).sum())
        np.testing.assert_allclose(s, ref[d], rtol=2e-5, atol=1e-5)
        assert np.all(np.diff(s) <= 0)


@pytest.mark.parametrize('impl', IMPLS)
@pytest.mark.parametrize('algo', ALGOS)
def test_soft_delete(tmp_path, index, corpus, impl, algo):
    path = tmp_path / 'del'
    shutil.copytree(index.path, path)
    idx = FlashIndex(path)
    rng = np.random.default_rng(1)
    gone = rng.choice(corpus.n, 5000, replace=False)
    idx.delete(doc_ids=gone[:2500])
    mask = np.ones(corpus.n, bool)
    mask[gone[:2500]] = False
    retr = idx.retriever(num_results=100, algorithm=algo, implementation=impl)
    run(corpus, retr, mask=mask)
    # in place, by docno, on a live retriever
    assert retr.delete([f'd{i}' for i in gone[2500:]]) == 2500
    mask[gone] = False
    run(corpus, retr, mask=mask, seed=2)
    run(corpus, idx.retriever(num_results=100, algorithm=algo, implementation=impl), mask=mask, seed=2)


@pytest.mark.parametrize('impl', IMPLS)
@pytest.mark.parametrize('algo', ALGOS)
def test_transform(index, corpus, impl, algo):
    """The PyTerrier interface: query_toks in, (qid, docno, score) out."""
    qs = queries(corpus, 5, seed=9)
    frame = pd.DataFrame({'qid': [f'q{i}' for i in range(len(qs))],
                          'query_toks': [{corpus.vocab[t]: float(w) for t, w in zip(ids, ws)} | {'not-a-token': 1.0}
                                         for ids, ws in qs]})
    retr = index.retriever(num_results=20, algorithm=algo, implementation=impl, max_batch=2)
    res = retr(frame)
    assert list(res.columns[:3]) == ['qid', 'docno', 'score']
    for i, (ids, ws) in enumerate(qs):
        r = res[res.qid == f'q{i}']
        d = np.array([int(x[1:]) for x in r.docno])
        check_exact(d, r.score.to_numpy(), corpus.reference(ids, ws), 20)
    # the lsr_benchmark-style interface
    out = retr.search([(f'q{i}', [corpus.vocab[t] for t in ids], ws.tolist()) for i, (ids, ws) in enumerate(qs)])
    assert len(out) == len(qs)
    for i, ((ids, ws), o) in enumerate(zip(qs, out)):
        assert all(qid == f'q{i}' for qid, _, _ in o)
        check_exact(np.array([d for _, d, _ in o], dtype=np.int64), np.array([s for _, _, s in o], dtype=np.float32),
                    corpus.reference(ids, ws), 20)


@needs_native
@pytest.mark.parametrize('algo', ALGOS)
@pytest.mark.parametrize('which', ['index', 'rare'])
@pytest.mark.parametrize('hot', [True, False])
def test_pairs_lookup(request, which, algo, hot, monkeypatch):
    """Large vocabularies find runs in the tiles' pair lists instead of the tok_off table, and skiplists through the
    hot rows or (hot=False: no hot rows) the tiles' lists of skiplist-bearing runs."""
    idx, corpus = request.getfixturevalue(f'{which}' if which == 'index' else 'rare_index'), \
        request.getfixturevalue('corpus' if which == 'index' else 'rare')
    monkeypatch.setattr(sk, 'tok_off_auto', lambda meta: False)
    if not hot:
        rows = sk.hot_rows
        monkeypatch.setattr(sk, 'hot_rows', lambda *a, **k: rows(*a, **dict(k, min_df=2.0)))
    retr = idx.retriever(num_results=100, algorithm=algo)
    assert retr.skip_pairs and (retr.skip_hot > 0) == hot and retr.t_s_tok is not None
    run(corpus, retr)
    run(corpus, idx.retriever(num_results=100, algorithm=algo, tiles=(1, 3)), mask=np.arange(corpus.n) >= T)


@needs_native
def test_bm_unit(index):
    """bm runs in unit order with the fixed 512-block unit."""
    from flash_retr import cuda as fc
    retr = index.retriever(num_results=10, algorithm='bm')
    assert fc.BM_UNIT == 512 and retr._cuda.unit == 512
    assert retr.block_size == 64 and retr.bound_chunk == tl.DEFAULT_BOUND_CHUNK


@needs_native
@pytest.mark.parametrize('algo', ALGOS)
@pytest.mark.parametrize('k', [10, 1000])
def test_multi_device(index, corpus, algo, k):
    """One range per device, merged on the host (every visible GPU; with one GPU, two ranges on it)."""
    from flash_retr import gpu
    devices = list(range(gpu.device_count()))
    if len(devices) < 2:
        devices = [0, 0]
    retr = index.multi_retriever(devices, num_results=k, algorithm=algo, max_batch=4)
    assert isinstance(retr, MultiDeviceRetriever) and len(retr.parts) == len(retr.ranges) >= 2
    run(corpus, retr)
    mask = np.arange(corpus.n) < 2 * T
    run(corpus, index.multi_retriever(devices[:2], num_results=k, algorithm=algo, num_docs=2 * T), mask=mask, n=5)
    # the frame interface is the single-device one
    frame = pd.DataFrame({'qid': ['a'], 'query_toks': [{'t3': 1.0, 't40': 0.5}]})
    assert len(retr(frame)) == k


@needs_native
@pytest.mark.parametrize('algo', ALGOS)
def test_multi_device_rare(rare_index, rare, small_tiles, algo):
    """Ranges over the rare corpus (bare runs), in 64K tiles and in 16K ones (more ranges than devices' tiles)."""
    from flash_retr import gpu
    devices = list(range(gpu.device_count()))
    if len(devices) < 2:
        devices = [0, 0]
    run(rare, rare_index.multi_retriever(devices, num_results=100, algorithm=algo, max_batch=4))
    run(rare, small_tiles.multi_retriever(devices + devices, num_results=100, algorithm=algo, max_batch=4), n=8)


@pytest.mark.parametrize('impl', IMPLS)
def test_bm_prunes(index, corpus, impl):
    """bm scores only the blocks whose bound can beat the threshold: fewer than there are."""
    retr = index.retriever(num_results=10, algorithm='bm', implementation=impl)
    qs = queries(corpus, 10, seed=4)
    retr.search_ids_batch(qs)
    assert 0 < retr.stats['visited_blocks'] < len(qs) * retr.num_blocks


@needs_native
@pytest.mark.parametrize('algo', ALGOS)
@pytest.mark.parametrize('k', [2, 31, 33, 1024, 1025, 3000, 4096])
@pytest.mark.parametrize('batch', [1, 8])
def test_select_sizes(index, corpus, algo, k, batch):
    """fr_select_topk's sort at every size it handles (one warp of single entries up to 32, then 4 entries per thread
    in up to 32 warps, through shared memory from 256 entries), with results written to pinned host memory (small
    result sets) or copied back (large ones: bm too since 2026-11-19)."""
    r = index.retriever(num_results=k, algorithm=algo, max_batch=batch)
    assert r._cuda.zero_copy_out == (batch * (2 * k + 1) <= 8192)
    run(corpus, r, n=max(batch, 9), seed=k, label=f'{algo} k={k} B={batch}')


@needs_native
@pytest.mark.parametrize('algo', ALGOS)
@pytest.mark.parametrize('k', [1500, 4096])
def test_select_ties(ties_index, ties, algo, k):
    """Many candidates share scores: the sort neither loses nor duplicates an entry among equal keys."""
    run(ties, ties_index.retriever(num_results=k, algorithm=algo, max_batch=8), n=8, seed=5, label=f'{algo} ties k={k}')
