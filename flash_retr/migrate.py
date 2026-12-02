"""Convert an index with inline skiplists (format 'flash' version 1, or 'gass' version 5: the same bytes) into the
current layout (format version 2, flash_retr/tiled.py and skip.py: the skiplists in ``skip``), in a NEW
directory. The source is only read.

    python -m flash_retr.migrate SRC DST [--procs N] [--copy] [--check TILES]

What changes: ``post`` loses each sparse run's inline skiplist words, which move (behind a header word: the run's new
first word in its tile) into ``skip``; ``tile.ptr`` and ``tile.tok.off`` follow; ``tile.skip.ptr`` is new;
pt_meta.json is written in the current form (its other fields go to ``migrate.json``, with the source's path).
What is copied as it is: tile.tok, tile.tok.ptr, tok.max, tile.perm, deleted and the block-max index (block.*, and its
run lookup cache blocks/block.tok_off: the block-max index has not changed). docnos.npids and tok.npids are hard
links when the file system allows them (the writer replaces docnos.npids by a new file and rewrites a linked
tok.npids, so the source keeps its own; --copy: copies instead). The document index's run lookup cache
(blocks/tok_off) is not copied: its offsets change, and it is built again on first use.

Every tile's runs keep their order, type (dense or sparse) and postings, so the result is byte for byte the index the
writer would have produced from the same documents. Tiles are converted by worker processes (tiled.table_procs,
--procs), each writing its tiles at their final offsets (a first pass sizes every tile from tile.ptr and tile.tok.off
alone), and the source's pages are dropped from the page cache as they are read (tiled.drop_cache).
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from . import skip as sk
from . import tiled as tl

COPIED = ('tile.tok', 'tile.tok.ptr', 'tok.max', 'tile.perm', tl.DELETED_FILE)
LINKED = ('docnos.npids', 'tok.npids')


def _runs(meta, tp, pair_off, pp, t):
    """Tile t of a version 1 index: (first word, words, each run's first word in the tile, words, inline skiplist
    words, dense flags)."""
    T, g = int(meta['tile_size']), int(meta['skip_g'])
    s, e = int(tp[t]), int(tp[t + 1])
    off = np.asarray(pair_off[int(pp[t]):int(pp[t + 1])]).astype(np.int64)
    w = np.diff(np.append(off, e - s))
    dense = w == T // 2
    h = np.where(dense, 0, sk.header_words(T, g)[np.minimum(w, T // 2 - 1)])
    return s, e, off, w, h, dense


def _sizes(src, t0, t1):
    """Tiles [t0, t1) of the source: their words in the new ``post`` and ``skip``."""
    meta, a = tl.load_tiled(src, old=True)
    T, g = int(meta['tile_size']), int(meta['skip_g'])
    post, skip = [], []
    for t in range(t0, t1):
        _, _, _, w, h, dense = _runs(meta, a['tile_ptr'], a['pair_off'], a['pair_ptr'], t)
        n = w - h
        L = sk.skiplist_words(np.where(dense, T // 2, n), T, g)
        # a run keeps its skiplist (behind a header word) or, under a higher skip.SHORT, drops it
        assert np.all((L == 0) | (L == h + 1)), f'tile {t}: skiplists do not match their runs'
        post.append(int(n.sum()))
        skip.append(int(L.sum()))
    return [post, skip]


def _pwrite(fd, arr, byte0):
    b = memoryview(np.ascontiguousarray(arr)).cast('B')
    while len(b):
        k = os.pwrite(fd, b, byte0)
        b, byte0 = b[k:], byte0 + k


def _convert(src, dst, t0, t1):
    """Write tiles [t0, t1) of the source into dst's post, skip and tile.tok.off (sized and placed by migrate)."""
    src, dst = Path(src), Path(dst)
    meta, a = tl.load_tiled(src, old=True)
    tp, pp = a['tile_ptr'], a['pair_ptr']
    ntp = np.fromfile(dst / 'tile.ptr', dtype=np.uint64)
    nsp = np.fromfile(dst / 'tile.skip.ptr', dtype=np.uint64)
    fds = {f: os.open(dst / f, os.O_WRONLY) for f in ('post', 'skip', 'tile.tok.off')}
    done = []   # byte ranges written since the last sync (dropped from the page cache after it)
    try:
        for t in range(t0, t1):
            s, e, off, w, h, dense = _runs(meta, tp, a['pair_off'], pp, t)
            words = np.array(a['post'][s:e])
            tl.drop_cache(src / 'post', 4 * s, 4 * (e - s))
            n = w - h
            noff = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
            keep = np.ones(len(words), bool)
            r = np.flatnonzero(h > 0)
            hr = h[r]
            within = np.arange(int(hr.sum()), dtype=np.int64) - np.repeat(np.cumsum(hr) - hr, hr)
            src_w = np.repeat(off[r], hr) + within          # the inline skiplists' words
            keep[src_w] = False
            post = words[keep]
            kept = sk.skiplist_words(n[r], int(meta['tile_size']), int(meta['skip_g'])) > 0   # (all, at SHORT 64)
            L = np.where(kept, hr + 1, 0)
            soff = np.concatenate([[0], np.cumsum(L)[:-1]]).astype(np.int64)
            skip = np.zeros(int(L.sum()), np.uint32)
            skip[soff[kept]] = noff[r[kept]]                 # header: the run's new first word
            sel = np.repeat(kept, hr)
            skip[(np.repeat(soff + 1, hr) + within)[sel]] = words[src_w[sel]]
            assert len(post) == int(ntp[t + 1] - ntp[t]) and len(skip) == int(nsp[t + 1] - nsp[t]), t
            _pwrite(fds['post'], post, 4 * int(ntp[t]))
            _pwrite(fds['skip'], skip, 4 * int(nsp[t]))
            _pwrite(fds['tile.tok.off'], noff.astype(np.uint32), 4 * int(pp[t]))
            done.append((4 * int(ntp[t]), 4 * len(post), 4 * int(nsp[t]), 4 * len(skip)))
            if len(done) >= 16 or t == t1 - 1:
                for fd in fds.values():
                    (getattr(os, 'fdatasync', None) or os.fsync)(fd)
                if hasattr(os, 'posix_fadvise'):   # (written and synced: the pages can go)
                    for p0, pn, s0, sn in done:
                        os.posix_fadvise(fds['post'], p0, pn, os.POSIX_FADV_DONTNEED)
                        os.posix_fadvise(fds['skip'], s0, sn, os.POSIX_FADV_DONTNEED)
                done = []
    finally:
        for fd in fds.values():
            os.close(fd)
    return t1 - t0


def _copy(a, b, link=False):
    """Copy (or hard-link) file a to b, then drop both from the page cache."""
    a, b = Path(a), Path(b)
    if link:
        try:
            os.link(a, b)
            return 'link'
        except OSError:
            pass
    with open(a, 'rb') as fa, open(b, 'wb') as fb:
        n, pos = os.fstat(fa.fileno()).st_size, 0
        try:
            while pos < n:
                k = os.copy_file_range(fa.fileno(), fb.fileno(), n - pos)
                if k == 0:
                    break
                pos += k
        except (AttributeError, OSError):
            fa.seek(pos)
            fb.seek(pos)
            shutil.copyfileobj(fa, fb, 1 << 24)
        fb.flush()
        os.fsync(fb.fileno())
    tl.drop_cache(a)
    tl.drop_cache(b)
    return 'copy'


def migrate(src, dst, procs=None, link=True, verbose=False):
    """Convert the version 1 (or gass version 5) index at ``src`` into the current layout at ``dst``, which must not
    exist (or be an empty directory). -> dst's FlashIndex."""
    src, dst = Path(src), Path(dst)
    t_start = time.time()
    meta = tl.read_meta(src, old=True)
    if dst.resolve() == src.resolve():
        raise ValueError('migrate writes a new index: dst must differ from src')
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f'{dst} already exists and is not empty')
    dst.mkdir(parents=True, exist_ok=True)
    if procs:
        os.environ['FLASH_RETR_PROCS'] = str(int(procs))
    ntile = int(meta['num_tiles'])
    tp = np.fromfile(src / 'tile.ptr', dtype=np.uint64)
    pp = np.fromfile(src / 'tile.tok.ptr', dtype=np.uint64)
    nproc = tl.table_procs()
    parts = max(1, min(ntile, 4 * nproc if nproc > 1 else 1))   # (one range: in this process)
    bounds = np.linspace(0, ntile, parts + 1).astype(int)
    ranges = [(int(bounds[i]), int(bounds[i + 1])) for i in range(parts) if bounds[i + 1] > bounds[i]]
    sizes = tl._pool_map(_sizes, [(str(src), t0, t1) for t0, t1 in ranges])
    post_w = np.concatenate([np.array(x[0], np.int64) for x in sizes]) if sizes else np.zeros(0, np.int64)
    skip_w = np.concatenate([np.array(x[1], np.int64) for x in sizes]) if sizes else np.zeros(0, np.int64)
    assert len(post_w) == ntile
    ntp = np.concatenate([[0], np.cumsum(post_w)]).astype(np.uint64)
    nsp = np.concatenate([[0], np.cumsum(skip_w)]).astype(np.uint64)
    ntp.tofile(dst / 'tile.ptr')
    nsp.tofile(dst / 'tile.skip.ptr')
    for f, words in (('post', int(ntp[-1])), ('skip', int(nsp[-1])), ('tile.tok.off', int(pp[-1]))):
        with open(dst / f, 'wb') as fh:
            fh.truncate(4 * words)
    t1 = time.time()
    if verbose:
        print(f'{src} -> {dst}: {ntile} tiles, post {4 * int(tp[-1]) / 2**30:.2f} -> {4 * int(ntp[-1]) / 2**30:.2f} GiB, '
              f'skip {4 * int(nsp[-1]) / 2**30:.3f} GiB (sized in {t1 - t_start:.0f}s)', flush=True)
    tl._pool_map(_convert, [(str(src), str(dst), t0, t1_) for t0, t1_ in ranges])
    t2 = time.time()
    how = {}
    for f in COPIED:
        if (src / f).exists():
            how[f] = _copy(src / f, dst / f)
    for f in LINKED:
        if (src / f).exists():
            how[f] = _copy(src / f, dst / f, link=link)
    # the block-max index (unchanged), when complete, and its run lookup cache
    bfiles = [tl.block_prefix() + n for n in tl.BLOCK_RUN_FILES]
    nb = -(-int(meta['num_docs']) // tl.BLOCK)
    if tl.block_tiles(src) == -(-nb // int(meta['tile_size'])):
        for f in bfiles:
            how[f] = _copy(src / f, dst / f)
        c = src / 'blocks' / (tl.block_prefix() + 'tok_off')
        if (c / 'done').exists():
            (dst / 'blocks' / c.name).mkdir(parents=True)
            for f in (c.name[len(tl.block_prefix()):], 'done'):
                how['blocks/' + c.name + '/' + f] = _copy(c / f, dst / 'blocks' / c.name / f)
    m = json.loads((src / 'pt_meta.json').read_text())
    (dst / 'migrate.json').write_text(json.dumps({'source': str(src), 'source_meta': m, 'files': how,
                                                  'secs': round(time.time() - t_start, 1)}, indent=1))
    tl._write_meta(dst, meta['num_docs'], meta['tile_size'], meta['skip_g'])   # last: the index is complete
    if verbose:
        print(f'{dst}: converted in {t2 - t1:.0f}s, copied in {time.time() - t2:.0f}s ({how})', flush=True)
    from .index import FlashIndex
    return FlashIndex(dst)


def check(src, dst, tiles=None):
    """Compare tiles (default: all) of a version 1 index and its conversion run by run: the same tokens, run types and
    postings, every skiplist consistent with its postings and its header with the run's start. -> tiles checked."""
    src, dst = Path(src), Path(dst)
    om, oa = tl.load_tiled(src, old=True)
    nm, na = tl.load_tiled(dst)
    T, g = int(om['tile_size']), int(om['skip_g'])
    assert (om['num_docs'], om['num_tiles'], om['num_tokens'], om['num_pairs'], T, g) == \
        (nm['num_docs'], nm['num_tiles'], nm['num_tokens'], nm['num_pairs'], int(nm['tile_size']), int(nm['skip_g']))
    assert np.array_equal(oa['pair_ptr'], na['pair_ptr'])
    tiles = range(int(om['num_tiles'])) if tiles is None else tiles
    for t in tiles:
        s, e, off, w, h, dense = _runs(om, oa['tile_ptr'], oa['pair_off'], oa['pair_ptr'], t)
        ns, ne, p0, p1, noff, nw, ndense = tl.tile_runs(nm, na, t)
        assert np.array_equal(np.asarray(oa['pair_tok'][p0:p1]), np.asarray(na['pair_tok'][p0:p1])), t
        assert np.array_equal(dense, ndense) and np.array_equal(w - h, nw), t
        L = sk.skiplist_words(nw, T, g)
        soff = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)    # in the tile's skip words
        new_skip = np.asarray(na['skip'][int(na['skip_ptr'][t]):int(na['skip_ptr'][t + 1])])
        assert len(new_skip) == soff[-1], t
        old_post, new_post = np.asarray(oa['post'][s:e]), np.asarray(na['post'][ns:ne])
        for j in range(len(w)):
            d0, v0 = sk.decode_run_inline(old_post[off[j]:off[j] + w[j]], T, g)
            sl = new_skip[soff[j]:soff[j + 1]]
            d1, v1 = sk.decode_run(new_post[noff[j]:noff[j] + nw[j]], T, g, skiplist=sl, start=noff[j])
            assert np.array_equal(d0, d1) and np.array_equal(v0, v1), (t, j)
            if L[j]:
                assert np.array_equal(old_post[off[j]:off[j] + h[j]], sl[1:]), (t, j)
    return len(tiles)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m flash_retr.migrate', description=__doc__.split('\n\n')[0])
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--procs', type=int, default=None, help='worker processes (default: tiled.table_procs())')
    ap.add_argument('--copy', action='store_true', help='copy docnos.npids / tok.npids instead of hard-linking them')
    ap.add_argument('--check', type=int, default=0, metavar='TILES',
                    help='afterwards compare this many tiles (spread over the index; -1: all) run by run')
    a = ap.parse_args(argv)
    migrate(a.src, a.dst, procs=a.procs, link=not a.copy, verbose=True)
    if a.check:
        nt = tl.read_meta(a.dst)['num_tiles']
        tiles = None if a.check < 0 else sorted(set(np.linspace(0, nt - 1, min(nt, a.check)).astype(int).tolist()))
        t0 = time.time()
        print(f'checked {check(a.src, a.dst, tiles)} tiles in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    # through the module's own name: the worker processes look its functions up there (tiled._pool_map)
    from flash_retr.migrate import main as _main
    sys.exit(_main())
