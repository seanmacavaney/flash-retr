"""Index building and the on-disk format (CPU only): postings round-trip through per-tile BP and the skip encoding
(at several skip group sizes), appends, overwrite, soft deletes, the block-max index, vocabulary and docnos, format
versions and the migration of version 1 / gass indexes."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyterrier as pt
import pytest

from flash_retr import FlashIndex
from flash_retr import skip as sk
from flash_retr import tiled as tl
from flash_retr.vocab import open_vocab

from flash_retr import migrate as mg

from conftest import Corpus, T, write_v1


def meta_of(index):
    return json.loads((index.path / 'pt_meta.json').read_text())


def check_postings(corpus, path, tokens):
    """corpus token ids; the index's ids through its vocabulary."""
    vocab = open_vocab(path)
    for t in tokens:
        ids, imp = tl.postings_of(path, int(vocab.ids([corpus.vocab[t]])[0]))
        d, v = corpus.postings(t)
        np.testing.assert_array_equal(ids, d, err_msg=f'token {t}')
        np.testing.assert_array_equal(imp.view(np.uint16), v.view(np.uint16), err_msg=f'token {t}')


def test_meta(index, corpus):
    m = meta_of(index)
    assert (m['type'], m['format'], m['version'], m['package_hint']) == ('sparse_index', 'flash', 2, 'flash-retr')
    assert tuple(m) == tl.META_KEYS
    r = tl.read_meta(index.path)
    assert (m['num_docs'], m['tile_size'], m['skip_g']) == (corpus.n, tl.TILE, sk.DEFAULT_G)
    assert (r['num_docs'], r['num_tiles'], r['num_tokens']) == (corpus.n, 3, len(corpus.vocab))
    perm = np.fromfile(index.path / 'tile.perm', dtype=np.uint16)
    assert len(perm) == corpus.n
    for t in range(2):   # full tiles are permutations (BP), the partial tile keeps arrival order
        assert np.array_equal(np.sort(perm[t * tl.TILE:(t + 1) * tl.TILE]), np.arange(tl.TILE))
    np.testing.assert_array_equal(perm[2 * tl.TILE:], np.arange(corpus.n - 2 * tl.TILE))


def check_skiplists(path):
    """Every run of every tile: its skiplist (in skip, at the tile's place for it) consistent with its postings, its
    header the run's start; every tile's skip words exactly its skiplists'. -> (dense, skiplist, bare) run counts."""
    meta, a = tl.load_tiled(path)
    T, g = int(meta['tile_size']), int(meta['skip_g'])
    kinds = np.zeros(3, np.int64)
    for t in range(int(meta['num_tiles'])):
        s, e, p0, p1, start, n, dense = tl.tile_runs(meta, a, t)
        L = sk.skiplist_words(n, T, g)
        soff = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)
        sp = a['skip_ptr'].astype(np.int64)
        assert soff[-1] == sp[t + 1] - sp[t], t
        skip = np.asarray(a['skip'][sp[t]:sp[t + 1]])
        for j in range(len(n)):
            sk.decode_run(a['post'][s + start[j]:s + start[j] + n[j]], T, g, skiplist=skip[soff[j]:soff[j + 1]], start=start[j])
        kinds += [int(dense.sum()), int((L > 0).sum()), int((~dense & (L == 0)).sum())]
    # the table lookup's skiplist starts are the same
    so = sk.skip_offsets(path)
    NT = int(meta['num_tokens'])
    for t in range(int(meta['num_tiles'])):
        _, _, p0, p1, start, n, dense = tl.tile_runs(meta, a, t)
        L = sk.skiplist_words(n, T, g)
        row = np.asarray(so[t * (NT + 1):(t + 1) * (NT + 1)])
        np.testing.assert_array_equal(row[np.asarray(a['pair_tok'][p0:p1])], np.cumsum(L) - L)
        assert row[NT] == int(L.sum())
    return kinds


def test_postings_roundtrip(index, corpus):
    # the most frequent tokens are dense runs in the full tiles; rare ones sparse with or without skiplists
    meta, a = tl.load_tiled(index.path)
    dense = sum(int(tl.tile_runs(meta, a, t)[6].sum()) for t in range(2))
    assert dense > 0
    check_postings(corpus, index.path, [0, 1, 2, 5, 30, 100, 200, len(corpus.vocab) - 1])
    assert (check_skiplists(index.path)[:2] > 0).all()


def test_rare_roundtrip(rare_index, rare):
    """A larger vocabulary: bare runs (at most skip.SHORT postings) beside skiplist and dense ones."""
    check_postings(rare, rare_index.path, [0, 1, 50, 1000, 5000, len(rare.vocab) - 1])
    assert (check_skiplists(rare_index.path) > 0).all()


@pytest.mark.parametrize('g', [1, 4, 256, 4096])
def test_skip_group_sizes(tmp_path, g):
    """Round trips with other skip group sizes (pt_meta skip_g): from one posting per group to one group per scan part."""
    c = Corpus(T + 5000, 400, 11)
    idx = c.write(tmp_path / f'g{g}', skip_g=g)
    assert meta_of(idx)['skip_g'] == g
    check_postings(c, idx.path, [0, 1, 3, 20, 100, len(c.vocab) - 1])
    assert check_skiplists(idx.path)[1] > 0


def test_vocab_docnos(index, corpus):
    v = open_vocab(index.path)
    assert len(v) == len(corpus.vocab)
    np.testing.assert_array_equal(v.ids(['t0', 't7', 'missing']), [0, 7, -1])
    assert open_vocab(index.path, inmem=False).ids(['t7'])[0] == 7
    from npids import Lookup
    lk = Lookup(str(index.path / 'docnos.npids'))
    assert list(lk.fwd[[0, T, corpus.n - 1]]) == ['d0', f'd{T}', f'd{corpus.n - 1}']


def test_build_from_records(tmp_path):
    c = Corpus(3000, 200, 7)
    idx = FlashIndex.build(c.docs(), path=tmp_path / 'small')
    check_postings(c, idx.path, range(0, len(c.vocab), 17))
    with pytest.raises(FileExistsError):
        idx.indexer().index(c.docs(0, 10))


@pytest.mark.parametrize('cut', [1000, T, T + 4464])
def test_append(tmp_path, corpus, cut):
    """create [0, cut) + append [cut, n) == the whole corpus (the partial last tile is decoded and refilled)."""
    path = tmp_path / 'app'
    corpus.write(path, 0, cut)
    corpus.write(path, cut, corpus.n, mode='append')
    assert meta_of(FlashIndex(path))['num_docs'] == corpus.n
    check_postings(corpus, path, [0, 3, 40, 300])


def test_append_new_tokens(tmp_path):
    c = Corpus(2000, 100, 5)
    idx = FlashIndex.build(c.docs(0, 1500), path=tmp_path / 'tok')
    idx.indexer(mode='append').index([{'docno': 'new', 'toks': {'brand-new': 2.0, 't1': 1.0}}])
    v = open_vocab(idx.path)
    assert v.ids(['brand-new'])[0] >= 0
    ids, imp = tl.postings_of(idx.path, int(v.ids(['brand-new'])[0]))
    assert ids.tolist() == [1500] and float(imp[0]) == 2.0


def test_overwrite(tmp_path):
    c = Corpus(1000, 50, 1)
    p = tmp_path / 'ow'
    FlashIndex.build(c.docs(), path=p)
    FlashIndex(p).indexer(mode='overwrite').index(c.docs(0, 10))
    assert meta_of(FlashIndex(p))['num_docs'] == 10
    (tmp_path / 'other').mkdir()
    (tmp_path / 'other' / 'pt_meta.json').write_text('{"format": "something else"}')
    with pytest.raises(AssertionError):
        FlashIndex(tmp_path / 'other').indexer(mode='overwrite').index(c.docs(0, 10))


def test_soft_delete(tmp_path, corpus):
    path = tmp_path / 'del'
    shutil.copytree(corpus.write(tmp_path / 'src', 0, 70000).path, path)
    idx = FlashIndex(path)
    assert idx.delete(['d3', f'd{T + 4}']) == 2
    assert idx.delete(doc_ids=[3, 100]) == 1          # d3 again: a no-op
    assert int(tl.unpack_deleted(tl.read_deleted(path), 70000).sum()) == 3
    ids, _ = tl.postings_of(path, 0)
    assert not ({3, 100, T + 4} & set(ids.tolist()))
    # an append keeps the deletes, also those in the refilled partial tile
    corpus.write(path, 70000, 80000, mode='append')
    assert int(tl.unpack_deleted(tl.read_deleted(path), 80000).sum()) == 3
    ids, _ = tl.postings_of(path, 0)
    assert not ({3, 100, T + 4} & set(ids.tolist()))


def test_block_max_index(index, corpus):
    """Every block's bound is >= its true maximum (exact for sparse runs, a u8 code rounded up for dense ones)."""
    bm, _ = tl.block_max_index(index.path)
    assert bm['num_docs'] == -(-corpus.n // 64)
    assert tuple(meta_of(index)) == tl.META_KEYS and tl.block_tiles(index.path) == 1
    meta, a = tl.load_tiled(index.path)
    perm = np.asarray(a['tile_perm']).astype(np.int64)
    for t in (0, 1, 7, 50, 250):
        ids, imp = tl.postings_of(index.path, t, original=False)   # internal ids: blocks are over them
        true = np.zeros(bm['num_docs'], np.float32)
        np.maximum.at(true, ids // 64, imp.astype(np.float32))
        blocks, bounds, _ = tl.block_postings(index.path, t)
        got = np.zeros(bm['num_docs'], np.float32)
        got[blocks] = bounds
        assert np.all(got >= true), t
        assert np.array_equal(got > 0, true > 0), t
        assert np.all(got - true <= true.max() / 255 * 1.001 + 1e-6), t   # at most one u8 code step loose
    assert perm is not None


def test_append_keeps_block_tiles(tmp_path, corpus):
    """An append rebuilds the block-max index from its first touched tile; the result is byte for byte a fresh build."""
    a = tmp_path / 'a'
    corpus.write(a, 0, 100000)
    tl.block_max_index(a)
    corpus.write(a, 100000, corpus.n, mode='append')
    tl.block_max_index(a)
    b = tmp_path / 'b'
    corpus.write(b)
    tl.block_max_index(b)
    for f in ('block.post', 'block.tile.ptr', 'block.tile.tok', 'block.tile.tok.off'):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


def test_tok_offsets(index):
    meta, a = tl.load_tiled(index.path)
    off = sk.tok_offsets(index.path)
    NT = meta['num_tokens']
    assert len(off) == meta['num_tiles'] * (NT + 1)
    pp, ptok, poff = a['pair_ptr'], a['pair_tok'], a['pair_off']
    for t in range(meta['num_tiles']):
        row = off[t * (NT + 1):(t + 1) * (NT + 1)]
        np.testing.assert_array_equal(row[np.asarray(ptok[pp[t]:pp[t + 1]])], poff[pp[t]:pp[t + 1]])


def test_version_and_format(tmp_path):
    c = Corpus(1000, 50, 4)
    idx = FlashIndex.build(c.docs(), path=tmp_path / 'v')
    m = meta_of(idx)
    assert isinstance(pt.Artifact.load(str(idx.path)), FlashIndex)
    # the inline layout (flash version 1, gass version 5) is refused with the way to convert it
    for fmt, v in (('flash', 1), ('gass', 5)):
        (idx.path / 'pt_meta.json').write_text(json.dumps(dict(m, format=fmt, version=v)))
        with pytest.raises(ValueError, match='flash_retr.migrate'):
            tl.load_tiled(idx.path)
    # overwrite accepts it (and leaves the current version)
    FlashIndex(idx.path).indexer(mode='overwrite').index(c.docs(0, 5))
    m = meta_of(idx)
    assert (m['format'], m['version'], m['num_docs']) == ('flash', 2, 5)
    for fmt, v in (('flash', 3), ('flash', 5), ('gass', 4), ('gass', 1), ('other', 1)):
        (idx.path / 'pt_meta.json').write_text(json.dumps(dict(m, format=fmt, version=v)))
        with pytest.raises(ValueError, match='format'):
            tl.load_tiled(idx.path)


def test_prefix_tiles(index, corpus):
    from flash_retr.index import prefix_tiles
    m = meta_of(index)
    assert prefix_tiles(m, T) == (0, 1)
    assert prefix_tiles(m, corpus.n) == (0, 3)
    with pytest.raises(AssertionError):
        prefix_tiles(m, 1000)


def test_worker_processes(tmp_path, index, monkeypatch):
    """Large indexes fill the derived files in worker processes (fresh interpreters, not forks): same bytes."""
    path = tmp_path / 'w'
    shutil.copytree(index.path, path, ignore=shutil.ignore_patterns('blocks'))
    monkeypatch.setattr(sk, 'PARALLEL_TILES', 1)
    monkeypatch.setenv('FLASH_RETR_PROCS', '2')
    np.testing.assert_array_equal(sk.tok_offsets(path), sk.tok_offsets(index.path))
    assert tl._pool_map(tl.dense_cut, [(8,), (64,), (tl.TILE,)]) == [4, 32, tl.TILE // 2]


def _files(path):
    return {f.relative_to(path).as_posix(): f for f in Path(path).rglob('*') if f.is_file()}


@pytest.mark.parametrize('fmt', ['flash', 'gass'])
def test_migrate(tmp_path, index, corpus, fmt, monkeypatch):
    """A version 1 index (or gass version 5) -> migrate -> byte for byte the index the writer makes, the source
    untouched; docnos / vocabulary linked, the block-max index and its lookup cache copied."""
    tl.block_max_index(index.path)
    sk.tok_offsets(index.path, prefix=tl.block_prefix())
    old = write_v1(index.path, tmp_path / 'v1', fmt)
    assert (old / 'block.post').exists() and not (old / 'blocks').exists()
    shutil.copytree(index.path / 'blocks' / 'block.tok_off', old / 'blocks' / 'block.tok_off')
    before = {k: v.read_bytes() for k, v in _files(old).items()}
    with pytest.raises(ValueError, match='migrate'):
        tl.read_meta(old)
    monkeypatch.setattr(sk, 'PARALLEL_TILES', 2)        # (worker processes, several ranges, on 3 tiles)
    monkeypatch.setenv('FLASH_RETR_PROCS', '2')
    new = mg.migrate(old, tmp_path / 'v2')
    assert {k: v.read_bytes() for k, v in _files(old).items()} == before
    want, got = _files(index.path), _files(new.path)
    for f in tl.INDEX_FILES + tuple(tl.block_prefix() + n for n in tl.BLOCK_RUN_FILES) + ('blocks/block.tok_off/tok_off',):
        if f in want:
            assert got[f].read_bytes() == want[f].read_bytes(), f
    assert 'blocks/tok_off/tok_off' not in got        # (its offsets changed: built again on first use)
    assert (new.path / 'tok.npids').stat().st_ino == (old / 'tok.npids').stat().st_ino
    assert json.loads((new.path / 'migrate.json').read_text())['source'] == str(old)
    assert mg.check(old, new.path) == 3
    check_postings(corpus, new.path, [0, 2, 30, 300])
    with pytest.raises(FileExistsError):
        mg.migrate(old, new.path)
    with pytest.raises(ValueError):
        mg.migrate(new.path, tmp_path / 'again')       # already the current version
    # an append to the conversion leaves its source alone (the linked files are replaced, not written through)
    new.indexer(mode='append').index([{'docno': 'x', 'toks': {'t1': 1.0, 'new-token': 2.0}}])
    assert {k: v.read_bytes() for k, v in _files(old).items()} == before


def test_migrate_skip_g(tmp_path):
    """Other skip group sizes and a partial last tile, through the command line (with its check)."""
    c = Corpus(T + 3000, 300, 12)
    idx = c.write(tmp_path / 'g8', skip_g=8)
    old = write_v1(idx.path, tmp_path / 'g8.v1')
    import subprocess
    import sys
    subprocess.run([sys.executable, '-m', 'flash_retr.migrate', str(old), str(tmp_path / 'g8.v2'), '--check', '-1',
                    '--copy', '--procs', '2'], check=True, env=dict(os.environ, PYTHONPATH=str(Path(mg.__file__).parent.parent)))
    for f in ('post', 'skip', 'tile.ptr', 'tile.skip.ptr', 'tile.tok.off'):
        assert (tmp_path / 'g8.v2' / f).read_bytes() == (idx.path / f).read_bytes(), f
    assert (tmp_path / 'g8.v2' / 'tok.npids').stat().st_ino != (old / 'tok.npids').stat().st_ino
