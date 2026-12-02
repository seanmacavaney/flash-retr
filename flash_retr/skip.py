"""Skip encoding of a document index's runs (flash_retr/tiled.py, format version 2): every sparse (token, tile)
run of more than SHORT postings has a block skiplist, kept apart from the postings in the index's ``skip`` array, and
every run's type and skip interval follow from its length alone, so a run needs no header in ``post``.
pt_meta.json has 'skip_g' (G).

A run of w u32 words in ``post``, with NB = T / 64 blocks of 64 docs per tile:

    w == T / 2     dense: T float16 impacts in doc order (word i: doc 2i low, 2i + 1 high; 0 = absent), as tiled
    otherwise      sparse: w = n postings, u32 (float16 impact << 16 | doc in tile), doc ascending
    n > SHORT      the run also has a skiplist in ``skip``: k = kfun(n) blocks per group (a power of two, <= KMAX),
                   one u32 word (the run's first word in ``post``, relative to its tile: so the kernels that keep a
                   skiplist's place need not also keep the run's), then NB / k - 1 u16 entries (group j >= 1: its first
                   posting's ordinal; group 0 starts at 0, the last group ends at n), padded to a word:
                   skiplist_words(n) = 1 + skip_words(k) words

kfun(n) = clamp(pow2floor(G x NB / n), 1, KMAX): about G postings per group. KMAX = min(NB / 2, PART / 64), so that
every 16K-doc scan part starts on a group. A sparse run whose skiplist entries would make n + skip_words(k) >= T / 2
(sparse_words) is stored dense instead: the runs that version 1 stored dense, so a sparse run is always shorter than
T / 2 words and the two versions hold the same runs.

``skip`` holds each tile's skiplists in token order (tile.skip.ptr: the first skip word of each tile). A run's
skiplist starts at the tile's skip words of the skiplist-bearing runs before it, which the run lookup carries (below).

Version 1 (and gass version 5, the same bytes) kept each skiplist inline, at the head of its run in ``post`` (the run
was n + skip_words(k) words); the kernels recovered (k, n) from w (skip_k, header_words). flash_retr.migrate
converts such an index into a new directory. The block-max index (tiled.block_max_index, block.*) keeps that inline
layout: bm's phase 1 reads it whole (encode_tile_inline / decode_run_inline below).

The kernels find a (token, tile) run through tok_off (tok_offsets: a derived cache under blocks/, u32 [tiles x (tokens
+ 1)], tile-major: each token's run start in its tile; an absent token has the next run's start, entry ``tokens`` is
the tile's length) and its skiplist through skip_off (skip_offsets, the same shape: each token's skiplist start in the
tile's skip words, the next one's for a run without), and read up to PAD words past a run's end (the retrievers pad
the device copies).

Run lookup: tok_off has tiles x (tokens + 1) entries, 42 GB for CW22-A
BM25 at 2^24 (41.4M tokens, 2% of the (tile, token) cells non-empty) against 1.7 GB of pairs, and PBs at 2^29. So for
large vocabularies (tok_off_auto) the native kernels instead binary-search the token in the tile's sorted pair list
(tile.tok.ptr / tile.tok / tile.tok.off, 8 bytes per non-empty (tile, token)), narrowed by a per-tile directory over buckets of
2^shift token ids (pair_directory, built at load); the tokens in most tiles (HOT_DF; BM25 query terms are mostly such
tokens) skip the search through a dense [tiles x hot tokens] table of their runs (hot_rows), which also holds their
skiplists' starts. The other skiplists are found by a binary search in the tile's list of (token, skiplist start)
over its skiplist-bearing runs only (skip_pairs, built at load: 8 bytes per skiplist, not 4 more per pair).
"""
import functools
import json
import time
from pathlib import Path

import numpy as np

from . import tiled as tl

BUCKET = 64
PART = 16384
SHORT = 64          # documents: a sparse run of more postings has a skiplist (skip)
INLINE_SHORT = 64   # the inline layout (the block-max index, version 1): likewise, at the head of the run
PAD = 64
DEFAULT_G = 32


def nblocks(T):
    return int(T) // BUCKET


def kmax(T):
    nb = nblocks(T)
    return min(nb // 2, min(int(T), PART) // BUCKET)


def has_skip(T):
    return kmax(T) >= 1


def kfun(n, T, g):
    """Blocks per skip group for sparse runs of n > SHORT postings."""
    n = np.asarray(n, np.int64)
    x = np.maximum(1, (int(g) * nblocks(T)) // np.maximum(n, 1))
    k = np.left_shift(1, np.floor(np.log2(x)).astype(np.int64))
    return np.clip(k, 1, kmax(T))


def skip_words(k, T):
    m = nblocks(T) // np.asarray(k, np.int64) - 1
    return (m + 1) // 2


def sparse_words(n, T, g):
    """u32 words of sparse runs of n postings with their skiplist entries inline (version 1, and the block-max index):
    also the rule that makes a sparse run dense (>= T / 2)."""
    n = np.asarray(n, np.int64)
    if not has_skip(T):
        return n.copy()
    return np.where(n > INLINE_SHORT, n + skip_words(kfun(n, T, g), T), n)


def skip_k(w, T, g):
    """(k, n) of an inline sparse run of w > INLINE_SHORT words (version 1 and the block-max index: the kernels' decode)."""
    k = kmax(T)
    while k >= 1:
        n = w - int(skip_words(k, T))
        if n > INLINE_SHORT and int(kfun(n, T, g)) == k:
            return k, n
        k //= 2
    raise ValueError(f'no skip layout for {w} words')


def encode_tile_inline(n, dense, raw, off, T, g):
    """One tile's runs with their skiplists inline (the block-max index; version 1) (source: tiled words ``raw``, run
    starts ``off``, lengths ``n``, ``dense`` per run) -> (u32 words, word offset of each run, words per run)."""
    T = int(T)
    n = np.asarray(n, np.int64)
    off = np.asarray(off, np.int64)
    dense = np.asarray(dense, bool)
    sw = sparse_words(n, T, g)
    to_dense = ~dense & (sw >= T // 2)
    words = np.where(dense | to_dense, T // 2, sw)
    woff = np.concatenate([[0], np.cumsum(words)]).astype(np.int64)
    out = np.zeros(int(woff[-1]), np.uint32)
    nb = nblocks(T)
    for j in np.flatnonzero(dense):
        out[woff[j]:woff[j] + T // 2] = raw[off[j]:off[j] + T // 2]
    for j in np.flatnonzero(to_dense):
        src = raw[off[j]:off[j] + n[j]]
        v = np.zeros(T, np.uint16)
        v[src & np.uint32(T - 1)] = (src >> np.uint32(16)).astype(np.uint16)
        out[woff[j]:woff[j] + T // 2] = v.view(np.uint32)
    sp = np.flatnonzero(~dense & ~to_dense)
    if len(sp):
        ns = n[sp]
        s_ = sw[sp] - ns                                                    # skiplist words per run
        tot = int(ns.sum())
        o = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(ns) - ns, ns)   # ordinal in its run
        x = raw[np.repeat(off[sp], ns) + o]
        out[np.repeat(woff[sp] + s_, ns) + o] = x
        sk = np.flatnonzero(s_ > 0)
        if len(sk):
            runs = sp[sk]
            k = kfun(n[runs], T, g)
            ng = nb // k
            gbase = np.concatenate([[0], np.cumsum(ng)]).astype(np.int64)
            sel = np.repeat(s_ > 0, ns)
            ri = np.repeat(np.arange(len(sk)), ns[sk])                      # skip run index of each posting
            grp = ((x[sel] & np.uint32(T - 1)).astype(np.int64) >> 6) // np.repeat(k, ns[sk])
            cnt = np.bincount(gbase[ri] + grp, minlength=int(gbase[-1]))
            excl = np.cumsum(cnt) - cnt - np.repeat(np.cumsum(cnt)[gbase[1:] - 1] - np.add.reduceat(cnt, gbase[:-1]), ng)
            gi = np.arange(int(gbase[-1]), dtype=np.int64) - np.repeat(gbase[:-1], ng)   # group index in its run
            keep = gi > 0
            assert excl.max(initial=0) <= np.iinfo(np.uint16).max
            o16 = out.view(np.uint16)
            o16[np.repeat(2 * woff[runs], ng)[keep] + gi[keep] - 1] = excl[keep].astype(np.uint16)
    return out, woff[:-1], words


def decode_run_inline(words, T, g):
    """(docs within the tile, float16 impact bits) of one inline run of len(words) words (the block-max index;
    version 1)."""
    T = int(T)
    w = np.asarray(words, np.uint32)
    if len(w) == T // 2:
        v = w.view(np.uint16)
        d = np.flatnonzero(v)
        return d, v[d]
    if len(w) > INLINE_SHORT and has_skip(T):
        k, n = skip_k(len(w), T, g)
        s = int(skip_words(k, T))
        x = w[s:]
        # check the skiplist against the postings
        grp = ((x & np.uint32(T - 1)).astype(np.int64) >> 6) // k
        e = w[:s].view(np.uint16)[:nblocks(T) // k - 1].astype(np.int64)
        assert np.array_equal(e, np.searchsorted(grp, np.arange(1, nblocks(T) // k))), 'bad skiplist'
    else:
        x = w
    return (x & np.uint32(T - 1)).astype(np.int64), (x >> np.uint32(16)).astype(np.uint16)


@functools.lru_cache(maxsize=None)
def header_words(T, g):
    """Inline skiplist words of a sparse run by its length (version 1 and the block-max index): an array h[w] for w < T / 2 (0 for bare runs and lengths no run
    has), so a run of w words holds its postings at words [h[w], w)."""
    T, half = int(T), int(T) // 2
    h = np.zeros(half, np.int64)
    n = np.arange(half, dtype=np.int64)
    sw = sparse_words(n, T, g)
    ok = sw < half
    h[sw[ok]] = sw[ok] - n[ok]
    h.flags.writeable = False
    return h


def skiplist_words(w, T, g):
    """Words in ``skip`` of the skiplists of runs of w words in ``post`` (0: dense or bare runs): the header word, then
    the u16 entries padded to a word."""
    w = np.asarray(w, np.int64)
    if not has_skip(T):
        return np.zeros_like(w)
    return np.where((w > SHORT) & (w < int(T) // 2), 1 + skip_words(kfun(np.maximum(w, 1), T, g), T), 0)


def encode_tile(n, dense, raw, off, T, g):
    """One tile's runs in the document layout (source: tiled words ``raw``, run starts ``off``, lengths ``n``,
    ``dense`` per run, as tiled.encode_runs writes them) -> (``post`` words, word offset of each run in them, ``skip``
    words). The runs dense in version 1 are dense here (sparse_words)."""
    T = int(T)
    n = np.asarray(n, np.int64)
    off = np.asarray(off, np.int64)
    dense = np.asarray(dense, bool)
    to_dense = ~dense & (sparse_words(n, T, g) >= T // 2)
    words = np.where(dense | to_dense, T // 2, n)
    woff = np.concatenate([[0], np.cumsum(words)]).astype(np.int64)
    out = np.zeros(int(woff[-1]), np.uint32)
    for j in np.flatnonzero(dense):
        out[woff[j]:woff[j] + T // 2] = raw[off[j]:off[j] + T // 2]
    for j in np.flatnonzero(to_dense):
        src = raw[off[j]:off[j] + n[j]]
        v = np.zeros(T, np.uint16)
        v[src & np.uint32(T - 1)] = (src >> np.uint32(16)).astype(np.uint16)
        out[woff[j]:woff[j] + T // 2] = v.view(np.uint32)
    sp = np.flatnonzero(~dense & ~to_dense)
    L = skiplist_words(words, T, g)
    soff = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)
    skip = np.zeros(int(soff[-1]), np.uint32)
    if len(sp):
        ns = n[sp]
        tot = int(ns.sum())
        o = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(ns) - ns, ns)   # ordinal in its run
        x = raw[np.repeat(off[sp], ns) + o]
        out[np.repeat(woff[sp], ns) + o] = x
        sel = L[sp] > 0
        if sel.any():
            runs = sp[sel]
            skip[soff[runs]] = woff[runs]                                       # header: the run's first word
            k = kfun(n[runs], T, g)
            ng = nblocks(T) // k
            gbase = np.concatenate([[0], np.cumsum(ng)]).astype(np.int64)
            psel = np.repeat(sel, ns)
            ri = np.repeat(np.arange(len(runs)), ns[sel])                       # skiplist run index of each posting
            grp = ((x[psel] & np.uint32(T - 1)).astype(np.int64) >> 6) // np.repeat(k, ns[sel])
            cnt = np.bincount(gbase[ri] + grp, minlength=int(gbase[-1]))
            excl = np.cumsum(cnt) - cnt - np.repeat(np.cumsum(cnt)[gbase[1:] - 1] - np.add.reduceat(cnt, gbase[:-1]), ng)
            gi = np.arange(int(gbase[-1]), dtype=np.int64) - np.repeat(gbase[:-1], ng)   # group index in its run
            keep = gi > 0
            assert excl.max(initial=0) <= np.iinfo(np.uint16).max
            s16 = skip.view(np.uint16)
            s16[np.repeat(2 * (soff[runs] + 1), ng)[keep] + gi[keep] - 1] = excl[keep].astype(np.uint16)
    return out, woff[:-1], skip


def decode_run(words, T, g, skiplist=None, start=None):
    """(docs within the tile, float16 impact bits) of one run of the document layout, len(words) words in ``post``;
    ``skiplist``: its words in ``skip`` (checked against the postings, and its header against ``start``, the run's
    first word in its tile, when given)."""
    T = int(T)
    w = np.asarray(words, np.uint32)
    if len(w) == T // 2:
        v = w.view(np.uint16)
        d = np.flatnonzero(v)
        return d, v[d]
    L = int(skiplist_words(len(w), T, g))
    if skiplist is not None:
        sl = np.asarray(skiplist, np.uint32)
        assert len(sl) == L, (len(sl), L)
        if L:
            if start is not None:
                assert int(sl[0]) == int(start), 'bad skiplist header'
            k = int(kfun(len(w), T, g))
            grp = ((w & np.uint32(T - 1)).astype(np.int64) >> 6) // k
            e = sl[1:].view(np.uint16)[:nblocks(T) // k - 1].astype(np.int64)
            assert np.array_equal(e, np.searchsorted(grp, np.arange(1, nblocks(T) // k))), 'bad skiplist'
    return (w & np.uint32(T - 1)).astype(np.int64), (w >> np.uint32(16)).astype(np.uint16)


def _skip_row(tok, w, NT, T, g):
    """One tile's skip_off row (u32 [NT + 1]) from its runs' tokens and words: each token's skiplist start (the
    skiplist words of the runs of smaller tokens)."""
    row = np.zeros(NT + 1, np.int64)
    np.add.at(row, np.asarray(tok, np.int64) + 1, skiplist_words(w, T, g))
    return np.cumsum(row)


def _tok_off_fill(path, t0, t1, prefix='', kind='tok_off'):
    meta, a = tl.load_tiled(path, prefix)
    NT, T, g = int(meta['num_tokens']), int(meta['tile_size']), int(meta['skip_g'])
    out = np.memmap(Path(path) / 'blocks' / (prefix + kind) / kind, dtype=np.uint32, mode='r+')
    tp, pp = a['tile_ptr'].astype(np.int64), a['pair_ptr'].astype(np.int64)
    for t in range(t0, t1):
        p0, p1 = int(pp[t]), int(pp[t + 1])
        size = int(tp[t + 1] - tp[t])
        tok = np.asarray(a['pair_tok'][p0:p1]).astype(np.int64)
        off = np.asarray(a['pair_off'][p0:p1]).astype(np.int64)
        if kind == 'skip_off':
            row = _skip_row(tok, np.diff(np.append(off, size)), NT, T, g)
        else:
            row = np.full(NT + 1, size, np.int64)
            if p1 > p0:
                row[:] = -1
                row[tok] = off
                row[NT] = size
                # absent tokens take the next present token's start: backward fill
                row = np.minimum.accumulate(np.where(row[::-1] >= 0, row[::-1], np.iinfo(np.int64).max))[::-1]
        out[t * (NT + 1):(t + 1) * (NT + 1)] = row.astype(np.uint32)
    out.flush()


def _table(path, prefix, kind, verbose):
    path = Path(path)
    meta, _ = tl.load_tiled(path, prefix)
    NT, ntile = int(meta['num_tokens']), int(meta['num_tiles'])
    cdir = path / 'blocks' / (prefix + kind)
    f, f_ok = cdir / kind, cdir / 'done'
    if not f_ok.exists():
        t_start = time.time()
        cdir.mkdir(parents=True, exist_ok=True)
        m = np.memmap(f, dtype=np.uint32, mode='w+', shape=(max(1, ntile * (NT + 1)),))
        m.flush()
        del m
        # in worker processes from PARALLEL_TILES tiles on (a few million documents), else here
        procs = tl.table_procs() if ntile >= PARALLEL_TILES else 1
        step = max(1, -(-ntile // procs))
        tl._pool_map(_tok_off_fill, [(str(path), t0, min(ntile, t0 + step), prefix, kind) for t0 in range(0, ntile, step)])
        f_ok.write_text(json.dumps({'secs': time.time() - t_start}))
        if verbose:
            print(f'{kind} {cdir}: {time.time() - t_start:.1f}s', flush=True)
    return np.memmap(f, dtype=np.uint32, mode='r')[:ntile * (NT + 1)]


def tok_offsets(path, verbose=False, prefix=''):
    """The run lookup of a document index, u32 [tiles x (tokens + 1)] (see the module docstring), cached under
    blocks/tok_off/ (derived from tile.tok / tile.tok.off). prefix: of its block-max index (tiled.block_max_index: the
    same lookup over its runs, cached under blocks/<prefix>tok_off/). -> memmap."""
    return _table(path, prefix, 'tok_off', verbose)


def skip_offsets(path, verbose=False):
    """The skiplist lookup of a document index, u32 [tiles x (tokens + 1)] like tok_offsets: each token's skiplist
    start in its tile's ``skip`` words (a run without one: the next skiplist's start; entry ``tokens``: the tile's skip
    words), cached under blocks/skip_off/ (derived from tile.tok / tile.tok.off). -> memmap."""
    return _table(path, '', 'skip_off', verbose)


def tok_off_bytes(meta):
    return 4 * int(meta['num_tiles']) * (int(meta['num_tokens']) + 1)


def pairs_bytes(meta):
    return 8 * int(meta['num_pairs']) + 8 * (int(meta['num_tiles']) + 1)


def tok_off_auto(meta):
    """Whether the retrievers use (and build) the dense tok_off table: when it is at most twice the pair lists."""
    return tok_off_bytes(meta) <= 2 * pairs_bytes(meta)


PARALLEL_TILES = 64   # tok_offsets: tiles from which the table is filled by worker processes
DIR_PER = 16   # pairs lookup directory: about one bucket per this many pairs of a tile (median)


def dir_shift(meta, pairs_per_tile):
    """log2 token ids per directory bucket: about DIR_PER pairs per bucket in a median tile (0: one bucket per id)."""
    NT = int(meta['num_tokens'])
    nb = max(1, int(pairs_per_tile) // DIR_PER)
    return max(0, int(np.ceil(np.log2(max(NT, 1) / nb))))


def pair_directory(ptok, pptr, NT, shift, t0, t1):
    """[tiles x (nb + 1)] u32: per tile in [t0, t1), each bucket (token >> shift) of token ids' first pair relative to
    the tile's first (ptok: pair tokens, ascending per tile; pptr: tile.tok.ptr). nb = ((NT - 1) >> shift) + 1."""
    nb = ((max(NT, 1) - 1) >> shift) + 1
    bounds = np.arange(nb + 1, dtype=np.int64) << shift
    out = np.zeros((t1 - t0, nb + 1), np.uint32)
    for t in range(t0, t1):
        tk = np.asarray(ptok[int(pptr[t]):int(pptr[t + 1])])
        out[t - t0] = np.searchsorted(tk, bounds).astype(np.uint32)
    return out


HOT_DF = 0.9   # pairs lookup: tokens in at least this fraction of a range's tiles get a dense row


def hot_rows(ptok, poff, pptr, tile_words, NT, t0, t1, min_df=HOT_DF, T=None, g=None):
    """Dense rows for the tokens present in at least ``min_df`` of tiles [t0, t1) -> (hot map u32 [NT]: each token's
    row or 0xFFFFFFFF, table u64 [tiles x H]: run start | words << 32, 0 if absent) or None when no token qualifies.
    tile_words: [t1 - t0] words per tile (a tile's last run ends there). T, g (a document index): also (third) the hot
    runs' skiplist starts in their tiles' skip words, u32 [tiles x H] (0: none)."""
    nt = t1 - t0
    df = np.zeros(NT, np.int32)
    for t in range(t0, t1):
        df[np.asarray(ptok[int(pptr[t]):int(pptr[t + 1])])] += 1
    hot = np.flatnonzero(df >= max(1, int(np.ceil(min_df * nt))))
    del df
    if not len(hot):
        return None
    hmap = np.full(NT, 0xFFFFFFFF, np.uint32)
    hmap[hot] = np.arange(len(hot), dtype=np.uint32)
    tab = np.zeros((nt, len(hot)), np.uint64)
    hsk = np.zeros((nt, len(hot)), np.uint32) if T is not None else None
    for t in range(t0, t1):
        tk = np.asarray(ptok[int(pptr[t]):int(pptr[t + 1])])
        of = np.asarray(poff[int(pptr[t]):int(pptr[t + 1])]).astype(np.uint64)
        end = np.append(of[1:], np.uint64(tile_words[t - t0]))
        h = hmap[tk]
        sel = h != 0xFFFFFFFF
        tab[t - t0, h[sel]] = of[sel] | ((end[sel] - of[sel]) << np.uint64(32))
        if hsk is not None:
            L = skiplist_words((end - of).astype(np.int64), T, g)
            hsk[t - t0, h[sel]] = (np.cumsum(L) - L)[sel].astype(np.uint32)
    return (hmap, tab) if hsk is None else (hmap, tab, hsk)


def skip_pairs(ptok, poff, pptr, tile_words, T, g, t0, t1):
    """The pairs lookup's skiplists (a document index): per tile in [t0, t1), its skiplist-bearing runs' tokens
    (ascending) and skiplist starts in the tile's skip words -> (ptr u64 [tiles + 1]: each tile's first entry, tokens
    u32, starts u32). tile_words: [t1 - t0] words per tile."""
    ptr, toks, offs = [0], [], []
    for t in range(t0, t1):
        p0, p1 = int(pptr[t]), int(pptr[t + 1])
        of = np.asarray(poff[p0:p1]).astype(np.int64)
        L = skiplist_words(np.diff(np.append(of, int(tile_words[t - t0]))), T, g)
        sel = L > 0
        toks.append(np.asarray(ptok[p0:p1])[sel].astype(np.uint32))
        offs.append((np.cumsum(L) - L)[sel].astype(np.uint32))
        ptr.append(ptr[-1] + int(sel.sum()))
    cat = lambda x: np.concatenate(x) if x else np.zeros(0, np.uint32)
    return np.array(ptr, np.uint64), cat(toks), cat(offs)
