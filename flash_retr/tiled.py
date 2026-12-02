"""Tiled index layout (format version 2): the documents are cut into tiles of ``tile_size`` consecutive doc ids
(TILE documents for every index written; the readers take any power of two up to that from pt_meta.json), and the
postings are stored tile by tile: within a tile by token, within a token's run by doc id. Every array is one raw
little-endian file (no extension; the dtypes are fixed, listed here) holding all tiles in sequence:

    post          u32 [W]            the runs' postings (see below)
    tile.ptr      u64 [tiles + 1]    first word of each tile (64-bit offsets)
    skip          u32 [S]            the runs' skiplists (flash_retr/skip.py)
    tile.skip.ptr u64 [tiles + 1]    first skip word of each tile
    tile.tok.ptr  u64 [tiles + 1]    each tile's first (tile, token) pair
    tile.tok      u32 [pairs]        each pair's token (ascending within its tile)
    tile.tok.off  u32 [pairs]        first word of the pair's run, relative to its tile's first word
    tok.max       f32 [tokens]       largest impact of each token
    tile.perm     u16 [docs]         per internal (reordered) doc, its original offset in its tile
    deleted       u32 [docs / 32]    soft deletes (only after the first one)
    tok.npids (flash_retr/vocab.py), docnos.npids (npids >= 1.1), pt_meta.json (read_meta: format 'flash',
    version 2, num_docs, tile_size, skip_g)

Runs are skip-encoded: sparse runs of more than skip.SHORT postings have a block skiplist, stored apart from the
postings in ``skip`` (flash_retr/skip.py; pt_meta 'skip_g'), so a run is its postings alone. Version 1 (and gass's
version 5, the same bytes) kept each skiplist at the head of its run in ``post``: flash_retr.migrate converts such
an index into a new directory (read_meta refuses it otherwise); nothing else is read.

A (token, tile) run holds at most one posting per document of the tile, so offsets inside a run fit in u16; offsets
inside a tile fit in u32. Appending documents appends tiles: the existing postings and pairs do not move.

Hybrid runs: a run with at least
DENSE_MIN x tile_size postings (half the tile's documents) is stored dense instead, as tile_size float16 impacts in doc order (0 = absent), i.e. tile_size / 2 u32 words (word i
holds doc 2i in its low and doc 2i + 1 in its high half). A run is dense exactly when it is tile_size / 2 words long:
sparse runs are shorter. Offsets and run lengths count u32 words either way.

bm's block-max index (block_max_index) is a second index in the same directory, its files named with a prefix:
block.post, block.tile.ptr, block.tile.tok.ptr, block.tile.tok and block.tile.tok.off (documents = blocks of
block_size documents, impacts = block maxima). It has the document index's tiles, pair lists, run lookup and sparse
runs (skip-encoded, float16 maxima, exact), but keeps each sparse run's skiplist inline, at the head of the run in
block.post (the version 1 layout, skip.encode_tile_inline: bm's phase 1 reads it whole, from the GPU), and no skip
files; its dense runs differ too:

    a run of tile_size / 4 + 1 words is dense: its first word is the run's scale (float32: its own largest block
    maximum), then one u8 code per block, in block order (0 = absent); the block's bound is code x scale / 255 >= the
    block's maximum (u8_codes: rounded up, so bounds stay upper bounds). A tile's codes depend on that tile's postings
    alone, not on tok.max, and the scale travels with the run: nothing else is stored for it.

Every run that would take at least tile_size / 4 words in the document format is stored dense (1 byte per block is
then no more than 4 bytes per entry); sparse runs are shorter, so a run's type still follows from its length. Its
counts follow from its files, and everything else in its meta is the document index's. load_tiled(path, prefix) and
skip.tok_offsets(path, prefix) read either; block_postings decodes its runs. Appending documents keeps the block-max
tiles that hold only untouched document tiles: the next block_max_index builds the tiles from there.
"""
import itertools
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

CHUNK = 64_000_000         # postings per pass-1/2 chunk
TILE = 65536               # documents per tile of every index written (bm 5-18% faster than 16384 at 2^24, A6000, BP SPLADE-v3)
NO_PAIR = np.uint32(0xFFFFFFFF)
DENSE_MIN = 1 / 2          # hybrid runs: the share of a tile's docs from which a run is dense (1/2: never larger)
DEFAULT_BOUND_CHUNK = 4096  # bm phase 1 over the block-max index: its blocks per CUDA block / work-group
FORMAT = 'flash'           # pt_meta 'format' written (pyterrier artifact sparse_index.flash)
PACKAGE = 'flash-retr'
BLOCK = 64                 # documents per block of the block-max index (bm's blocks)
VERSION = 2                # pt_meta 'version' written
# pt_meta 'format' -> the 'version' read
FORMATS = {'flash': 2}
# ... and the inline-skiplist layout that flash_retr.migrate converts: flash-retr's version 1, the identical
# layout as gass wrote it (its version 5)
OLD_FORMATS = {'flash': 1, 'gass': 5}


META_KEYS = ('type', 'format', 'version', 'package_hint', 'num_docs', 'tile_size', 'skip_g')


def read_meta(path, old=False):
    """The index's pt_meta.json and the counts that follow from its files:

        type 'sparse_index', format 'flash', version 2, package_hint     (pyterrier's artifact fields)
        num_docs
        tile_size       documents per tile
        skip_g          postings per skip group (flash_retr/skip.py)

    plus, not stored: num_tiles (from tile.ptr), num_pairs (the (tile, token) runs: tile.tok) and num_tokens
    (tok.max). Anything else is refused; old=True (flash_retr.migrate): reads the inline layout instead (format
    'flash' version 1, or 'gass' version 5)."""
    path = Path(path)
    m = json.loads((path / 'pt_meta.json').read_text())
    fmt, v = m.get('format'), int(m.get('version', 1))
    want = OLD_FORMATS if old else FORMATS
    if fmt not in FORMATS and fmt not in OLD_FORMATS:
        raise ValueError(f'{path} is not a flash-retr index (pt_meta format {fmt!r})')
    if v != want.get(fmt):
        if not old and OLD_FORMATS.get(fmt) == v:
            raise ValueError(f'{path} is a {fmt} index of format version {v} (skiplists inline); flash-retr reads '
                             f'format version {VERSION}: convert it into a new directory with '
                             f'python -m flash_retr.migrate {path} <new path>')
        newer = fmt in FORMATS and v > FORMATS[fmt]
        raise ValueError(f'{path} is a {fmt} index of format version {v}; flash-retr reads format version {VERSION} '
                         f'({"upgrade flash-retr" if newer else "rebuild it"})')
    if fmt == 'gass' and (m.get('layout'), m.get('postings'), m.get('skip_version')) != ('tiled', 'skip', 1):
        raise ValueError(f'{path} is not a gass document index')
    size = lambda f: (path / f).stat().st_size
    return {'num_docs': int(m['num_docs']), 'tile_size': int(m['tile_size']), 'skip_g': int(m['skip_g']),
            'num_tiles': size('tile.ptr') // 8 - 1, 'num_pairs': size('tile.tok') // 4, 'num_tokens': size('tok.max') // 4}


def _write_meta(path, num_docs, tile_size, skip_g):
    """Write pt_meta.json, atomically."""
    m = {'type': 'sparse_index', 'format': FORMAT, 'version': VERSION, 'package_hint': PACKAGE,
         'num_docs': int(num_docs), 'tile_size': int(tile_size), 'skip_g': int(skip_g)}
    tmp = Path(path) / 'pt_meta.json.tmp'
    tmp.write_text(json.dumps(m))
    os.replace(tmp, Path(path) / 'pt_meta.json')


def dense_cut(tile_size):
    """Fewest postings of a run that is stored dense: DENSE_MIN x tile_size."""
    return int(tile_size) // 2


def drop_cache(path, offset=0, length=0):
    """Drop a file range from the page cache (posix_fadvise DONTNEED). Uploads read every byte of an index once,
    and in a container the page cache can count against its memory limit."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def run_words(cnt, tile_size, cut):
    """u32 words of runs of ``cnt`` postings."""
    cnt = np.asarray(cnt).astype(np.int64)
    return np.where(cnt >= cut, int(tile_size) // 2, cnt)


def encode_runs(cnt, doc, imp, tile_size, cut):
    """Runs of one tile, given in order: ``cnt`` postings each, then all postings' doc ids within the tile (ascending
    per run) and float16 impact bits. -> (u32 words, word offset of each run)."""
    T = int(tile_size)
    cnt = np.asarray(cnt).astype(np.int64)
    words = run_words(cnt, T, cut)
    off = np.concatenate([[0], np.cumsum(words)]).astype(np.int64)
    out = np.zeros(int(off[-1]), dtype=np.uint32)
    if len(cnt):
        doc = np.asarray(doc).astype(np.int64)
        imp = np.asarray(imp).astype(np.uint32)
        r0 = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        dense_post = np.repeat(words == T // 2, cnt)
        dest = np.repeat(off[:-1] - r0, cnt) + np.arange(len(doc), dtype=np.int64)
        sp = ~dense_post
        out[dest[sp]] = (imp[sp] << np.uint32(16)) | doc[sp].astype(np.uint32)
        if dense_post.any():
            o16 = out.view(np.uint16)
            o16[2 * np.repeat(off[:-1], cnt)[dense_post] + doc[dense_post]] = imp[dense_post].astype(np.uint16)
    return out, off[:-1]


def decode_runs(post, start, n, tile_size, dense):
    """Postings of runs [start, start + n) (u32 words of ``post``; ``dense`` per run): (run index, doc id within the
    tile, float16 impact bits), by run then doc id."""
    T = int(tile_size)
    start, n = np.asarray(start).astype(np.int64), np.asarray(n).astype(np.int64)
    dense = np.asarray(dense, bool)
    post = np.asarray(post)
    sp = np.flatnonzero(~dense)
    w = np.repeat(start[sp], n[sp]) + (np.arange(int(n[sp].sum())) - np.repeat(np.cumsum(n[sp]) - n[sp], n[sp]))
    x = post[w]
    ri = [np.repeat(sp, n[sp])]
    doc = [(x & np.uint32(T - 1)).astype(np.int64)]
    imp = [(x >> np.uint32(16)).astype(np.uint16)]
    de = np.flatnonzero(dense)
    if len(de):
        v = np.stack([post[s:s + T // 2].view(np.uint16) for s in start[de]])     # [dense runs, T]
        r, d = np.nonzero(v)
        ri.append(de[r]); doc.append(d.astype(np.int64)); imp.append(v[r, d])
        ri, doc, imp = np.concatenate(ri), np.concatenate(doc), np.concatenate(imp)
        o = np.lexsort((doc, ri))
        return ri[o], doc[o], imp[o]
    return ri[0], doc[0], imp[0]


def encode_tile(cnt, doc, imp, tile_size, cut, skip_g):
    """A document index's tile: encode_runs, then the skip encoding of flash_retr/skip.py. -> (``post`` words, word
    offset of each run, ``skip`` words)."""
    words, off = encode_runs(cnt, doc, imp, tile_size, cut)
    if not len(off):
        return words, off, np.zeros(0, np.uint32)
    from . import skip as sk
    T = int(tile_size)
    n = np.diff(np.append(off, len(words)))
    return sk.encode_tile(n, n == T // 2, words, off, T, int(skip_g))


def encode_tile_inline(cnt, doc, imp, tile_size, cut, skip_g=None):
    """A block-max index's tile: encode_runs, then (skip_g) the skip encoding with the skiplists inline
    (skip.encode_tile_inline). -> (u32 words, word offset of each run)."""
    words, off = encode_runs(cnt, doc, imp, tile_size, cut)
    if skip_g is None or not len(off):
        return words, off
    from . import skip as sk
    T = int(tile_size)
    n = np.diff(np.append(off, len(words)))
    out, woff, _ = sk.encode_tile_inline(n, n == T // 2, words, off, T, int(skip_g))
    return out, woff


def tile_runs(meta, a, t):
    """Tile t's runs (a document index): (first word s, end word e, first pair p0, end pair p1, each run's first word
    relative to s, its words, dense flags), so that decode_runs(post[s:e], start, n, T, dense) reads them."""
    T = int(meta['tile_size'])
    tp, pp = a['tile_ptr'], a['pair_ptr']
    s, e, p0, p1 = int(tp[t]), int(tp[t + 1]), int(pp[t]), int(pp[t + 1])
    off = np.asarray(a['pair_off'][p0:p1]).astype(np.int64)
    w = np.diff(np.append(off, e - s))
    return s, e, p0, p1, off, w, w == T // 2


RUN_FILES = ('post', 'tile.tok', 'tile.tok.off')   # a block-max index's, appended tile by tile
DOC_RUN_FILES = ('post', 'skip', 'tile.tok', 'tile.tok.off')   # a document index's, appended tile by tile
INDEX_FILES = DOC_RUN_FILES + ('tile.ptr', 'tile.skip.ptr', 'tile.tok.ptr', 'tok.max', 'tok.npids', 'docnos.npids',
                               'pt_meta.json', 'tile.perm', 'deleted')


class TiledWriter:
    """Writes a tiled index document by document (doc ids in arrival order), one tile at a time. Every full tile is
    reordered by per-tile BP (flash_retr/bp.py) as it is written; a last partial tile keeps arrival order. tile.perm maps
    the internal order back, so docnos and result doc ids stay in arrival order. Runs are skip-encoded (flash_retr/skip.py,
    skip_g postings per skip group).

    mode='create': ``path`` must not exist. 'overwrite': an existing index at ``path`` is replaced (anything
    else there is refused). 'append': the documents are added after the existing ones; a partial last tile is
    decoded and refilled, later tiles are appended, and earlier tiles are not rewritten. New tokens get the next
    ids. Derived caches (blocks/) are dropped. Soft deletes (deleted) carry over: the refilled tile's deleted
    documents stay deleted at their new internal positions. Use as a context manager, or call close()."""

    def __init__(self, path, mode='create', skip_g=None):
        from . import skip as sk
        self.path = Path(path)
        self.skip_g = int(skip_g or sk.DEFAULT_G)
        mode = getattr(mode, 'value', mode)
        assert mode in ('create', 'overwrite', 'append'), f"mode must be 'create', 'overwrite' or 'append', not {mode!r}"
        if mode == 'overwrite' and self.path.exists():
            m = self.path / 'pt_meta.json'
            assert m.exists() and json.loads(m.read_text()).get('format') in {**FORMATS, **OLD_FORMATS}, \
                f'{self.path} exists and is not a flash-retr index: refusing to overwrite it'
            drop_block_files(self.path)
            for f in INDEX_FILES:
                (self.path / f).unlink(missing_ok=True)
            shutil.rmtree(self.path / 'blocks', ignore_errors=True)
            mode = 'create'
        self._vocab = None             # the index's vocabulary (flash_retr/vocab.py) when appending
        self._new_toks = {}            # tokens added by this writer -> their ids (after the vocabulary's)
        self._ntok0 = 0
        self._tm = np.zeros(1024, dtype=np.float32)   # per-token max impact (grows)
        self.tile_ptr, self.pair_ptr, self.skip_ptr = [0], [0], [0]
        self.num_docs = 0
        self.old_docnos = 0
        self._buf_tok, self._buf_doc, self._buf_imp = [], [], []
        self._docnos = []
        self._perm_parts = []          # tile.perm, tile by tile: per internal doc its original offset in the tile
        self._del_words = None         # append to an index with soft deletes: deleted of the tiles kept as they are
        self._del_local = None         #   and the refilled partial tile's deleted documents (original offsets),
        self._del_new = None           #   then their internal ids once it is written
        if mode == 'create':
            if self.path.exists() and any(self.path.iterdir()):
                raise FileExistsError(f'{self.path} already exists (use mode="overwrite" or mode="append")')
            self.path.mkdir(parents=True, exist_ok=True)
            self.T = TILE
            self._cut = dense_cut(self.T)
            for f in DOC_RUN_FILES:
                (self.path / f).write_bytes(b'')
        else:
            self._open_append()
        self._files = {f: open(self.path / f, 'ab') for f in DOC_RUN_FILES}

    def _open_append(self):
        meta, a = load_tiled(self.path)
        self.T = int(meta['tile_size'])
        self.skip_g = int(meta['skip_g'])
        self._cut = dense_cut(self.T)
        from .vocab import open_vocab
        self._vocab = open_vocab(self.path)
        self._ntok0 = len(self._vocab)
        # (a vocabulary longer than tok.max: tokens appended by an interrupted append, kept with max impact 0)
        self._tm = np.zeros(max(1024, 2 * self._ntok0, 2 * len(a['tok_max'])), dtype=np.float32)
        self._tm[:len(a['tok_max'])] = a['tok_max']
        N = int(meta['num_docs'])
        tile_ptr, pair_ptr = a['tile_ptr'].astype(np.int64), a['pair_ptr'].astype(np.int64)
        skip_ptr = a['skip_ptr'].astype(np.int64)
        ntile = len(tile_ptr) - 1
        self.old_docnos = N
        keep = ntile
        old_perm = a['tile_perm']
        old_del = read_deleted(self.path, meta)
        if N % self.T:
            # partial last tile: decode it into the buffer, in original order (it is written again, extended, at the
            # next flush; BP'd then if it is full)
            t = ntile - 1
            s, e, p0, p1, start, n, dense = tile_runs(meta, a, t)
            ri, doc, imp = decode_runs(np.asarray(a['post'][s:e]), start, n, self.T, dense)
            if old_perm is not None:   # internal -> original offsets
                doc = np.asarray(old_perm[t * self.T:N]).astype(np.int64)[doc]
            self._buf_tok.append(np.asarray(a['pair_tok'][p0:p1]).astype(np.int64)[ri])
            self._buf_doc.append(doc)
            self._buf_imp.append(imp)
            keep = t
            if old_del is not None:   # its deleted documents, by original offset (internal ids change when it is rewritten)
                i = np.flatnonzero(unpack_deleted(old_del, N)[t * self.T:N])
                self._del_local = np.asarray(old_perm[t * self.T:N]).astype(np.int64)[i] if old_perm is not None else i
        if old_del is not None:
            self._del_words = np.array(old_del[:keep * self.T // 32])
        self._perm_parts = [np.asarray(old_perm[:keep * self.T]) if old_perm is not None
                            else (np.arange(keep * self.T) & (self.T - 1)).astype(np.uint16)]
        self.tile_ptr = tile_ptr[:keep + 1].tolist()
        self.pair_ptr = pair_ptr[:keep + 1].tolist()
        self.skip_ptr = skip_ptr[:keep + 1].tolist()
        for f, n, itemsize in (('post', self.tile_ptr[-1], 4), ('skip', self.skip_ptr[-1], 4),
                               ('tile.tok', self.pair_ptr[-1], 4), ('tile.tok.off', self.pair_ptr[-1], 4)):
            os.truncate(self.path / f, n * itemsize)
        self.num_docs = keep * self.T + (N - keep * self.T)     # docs already in the buffer count as added
        shutil.rmtree(self.path / 'blocks', ignore_errors=True)
        # the block-max indexes keep their tiles over the kept document tiles; the rest is built again on first use
        block_keep_tiles(self.path, keep * self.T)

    def add(self, docno, tokens, impacts):
        """Add one document: its tokens (str, or anything str() maps to the vocabulary) and impacts (> 0)."""
        self.add_ids(docno, self.add_tokens(tokens), impacts)

    def add_ids(self, docno, token_ids, impacts):
        """Add one document whose tokens are already ids of this writer's vocabulary (e.g. after add_tokens())."""
        token_ids = np.asarray(token_ids, dtype=np.int64)
        imp = np.asarray(impacts, dtype=np.float16)
        assert len(token_ids) == len(imp)
        if len(np.unique(token_ids)) != len(token_ids):
            raise ValueError(f'document {docno!r} repeats a token')
        local = self.num_docs - (len(self.tile_ptr) - 1) * self.T
        self._buf_tok.append(token_ids)
        self._buf_doc.append(np.full(len(token_ids), local, dtype=np.int64))
        self._buf_imp.append(imp.view(np.uint16))
        self._docnos.append(str(docno))
        self.num_docs += 1
        if local + 1 == self.T:
            self._flush_tile()

    def add_csr(self, docnos, indptr, token_ids, impacts):
        """Add a batch of documents in CSR form: document i has tokens token_ids[indptr[i]:indptr[i + 1]] (ids of
        this writer's vocabulary, see add_tokens(); each at most once per document) with those impacts."""
        indptr = np.asarray(indptr, dtype=np.int64)
        n = len(indptr) - 1
        assert len(docnos) == n
        tok = np.asarray(token_ids).astype(np.int64)
        imp = np.asarray(impacts)
        imp = imp.view(np.uint16) if np.dtype(imp.dtype) == np.float16 else imp.astype(np.float16).view(np.uint16)
        if len(tok):
            assert int(tok.max()) < self.num_tokens, 'token id outside the vocabulary (register tokens with add_tokens())'
        d = 0
        while d < n:
            local = self.num_docs - (len(self.tile_ptr) - 1) * self.T
            take = min(n - d, self.T - local)
            s, e = int(indptr[d]), int(indptr[d + take])
            self._buf_tok.append(tok[s:e])
            self._buf_doc.append(np.repeat(np.arange(local, local + take, dtype=np.int64), np.diff(indptr[d:d + take + 1])))
            self._buf_imp.append(imp[s:e])
            self._docnos.extend(str(x) for x in docnos[d:d + take])
            self.num_docs += take
            d += take
            if local + take == self.T:
                self._flush_tile()

    def add_tokens(self, tokens):
        """Register tokens (in order) and return their ids; new ones get the next ids."""
        tokens = [str(t) for t in tokens]
        out = self._vocab.ids(tokens) if self._vocab is not None else np.full(len(tokens), -1, dtype=np.int64)
        new = self._new_toks
        for j in np.flatnonzero(out < 0).tolist():
            t = tokens[j]
            i = new.get(t)
            if i is None:
                i = new[t] = self._ntok0 + len(new)
                if i >= len(self._tm):
                    self._tm = np.concatenate([self._tm, np.zeros(len(self._tm), dtype=np.float32)])
            out[j] = i
        return out

    @property
    def num_tokens(self):
        return self._ntok0 + len(self._new_toks)

    @property
    def tok2id(self):
        """token -> id of every token so far (a dict; built on access: use add_tokens() for lookups)."""
        d = {t: i for i, t in enumerate(self._vocab)} if self._vocab is not None else {}
        d.update(self._new_toks)
        return d

    def _flush_tile(self):
        ndocs = self.num_docs - (len(self.tile_ptr) - 1) * self.T    # documents of this tile
        if ndocs <= 0:
            return
        tok = np.concatenate(self._buf_tok) if self._buf_tok else np.zeros(0, np.int64)
        doc = np.concatenate(self._buf_doc) if self._buf_doc else np.zeros(0, np.int64)
        imp = np.concatenate(self._buf_imp) if self._buf_imp else np.zeros(0, np.uint16)
        self._buf_tok, self._buf_doc, self._buf_imp = [], [], []
        order = np.lexsort((doc, tok))          # by token, then doc
        tok, doc, imp = tok[order], doc[order], imp[order]
        tp = np.arange(ndocs, dtype=np.int64)   # per internal doc its original offset (a partial tile: arrival order)
        if ndocs == self.T:
            from .bp import tile_order
            new = tile_order(tok, doc, self.T)  # old -> new offset
            tp[new] = np.arange(self.T)
            doc = new[doc]
            order = np.lexsort((doc, tok))
            tok, doc, imp = tok[order], doc[order], imp[order]
        self._perm_parts.append(tp.astype(np.uint16))
        if self._del_local is not None:
            # the refilled tile's deleted documents at their new internal positions (tp: internal -> original offset)
            inv = np.empty(ndocs, np.int64)
            inv[tp] = np.arange(ndocs)
            self._del_new = (len(self.tile_ptr) - 1) * self.T + inv[self._del_local]
            self._del_local = None   # only the first tile written is the refilled one
        nw = ns = 0
        if len(tok):
            starts = np.concatenate([[0], np.flatnonzero(np.diff(tok)) + 1])
            mx = np.maximum.reduceat(imp.view(np.float16).astype(np.float32), starts)
            ptok = tok[starts]
            np.maximum.at(self._tm, ptok, mx)
            words, off, skip = encode_tile(np.diff(np.append(starts, len(tok))), doc, imp, self.T, self._cut, self.skip_g)
            nw, ns = len(words), len(skip)
            self._files['post'].write(words.tobytes())
            self._files['skip'].write(skip.tobytes())
            self._files['tile.tok'].write(ptok.astype(np.uint32).tobytes())
            self._files['tile.tok.off'].write(off.astype(np.uint32).tobytes())
        self.tile_ptr.append(self.tile_ptr[-1] + nw)
        self.skip_ptr.append(self.skip_ptr[-1] + ns)
        self.pair_ptr.append(self.pair_ptr[-1] + (len(starts) if len(tok) else 0))

    def close(self):
        if self._files is None:
            return
        self._flush_tile()
        for f in self._files.values():
            f.close()
        self._files = None
        assert self.num_docs < 2**32, 'doc ids are u32'
        np.array(self.tile_ptr, dtype=np.uint64).tofile(self.path / 'tile.ptr')
        np.array(self.skip_ptr, dtype=np.uint64).tofile(self.path / 'tile.skip.ptr')
        np.array(self.pair_ptr, dtype=np.uint64).tofile(self.path / 'tile.tok.ptr')
        self._tm[:self.num_tokens].tofile(self.path / 'tok.max')
        from .vocab import extend_vocab
        extend_vocab(self.path, self._vocab, sorted(self._new_toks, key=self._new_toks.__getitem__))
        self._write_docnos()
        perm = np.concatenate(self._perm_parts) if self._perm_parts else np.zeros(0, np.uint16)
        assert len(perm) == self.num_docs, (len(perm), self.num_docs)
        perm.astype(np.uint16).tofile(self.path / 'tile.perm.tmp')
        (self.path / 'tile.perm.tmp').rename(self.path / 'tile.perm')
        if self._del_words is not None:
            bits = np.zeros(self.num_docs, bool)
            kept = unpack_deleted(self._del_words, 32 * len(self._del_words))
            bits[:len(kept)] = kept
            if self._del_new is not None:
                bits[self._del_new] = True
            write_deleted(self.path, np.packbits(bits, bitorder='little').view(np.uint8), self.num_docs)
        _write_meta(self.path, self.num_docs, self.T, self.skip_g)

    def _write_docnos(self):
        # rewritten (old docnos + new ones), not appended in place: the file may be a hardlink shared with another index
        from npids import Lookup
        f = self.path / 'docnos.npids'
        old = Lookup(str(f)) if self.old_docnos else None

        def ids():
            for s0 in range(0, self.old_docnos, 1 << 20):
                yield from old.fwd.lookup(np.arange(s0, min(self.old_docnos, s0 + (1 << 20))), as_bytes=True).tolist()
            yield from self._docnos
        write_docnos(f, ids())
        if old is not None:
            old.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            for f in (self._files or {}).values():
                f.close()
            self._files = None


def write_docnos(path, docnos, batch=TILE):
    """Write the docno lookup ``path`` (npids 1.0 format, no inverse index) from an iterable of str / bytes, atomically:
    built at path.tmp, fsynced, then renamed over ``path`` (a new inode: hardlinks to the old file keep it)."""
    from npids import Lookup
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    if tmp.exists():
        tmp.unlink()   # npids 1.0 builders append to an existing file
    it = iter(docnos)
    with Lookup.builder(str(tmp), build_inv=False) as b:
        while True:
            chunk = list(itertools.islice(it, batch))
            if not chunk:
                break
            b.add_many(chunk)
    _fsync_replace(tmp, path)


def _fsync_replace(tmp, path):
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    fd = os.open(Path(path).parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_tiled(path, prefix='', old=False):
    """The tiled index's arrays (memmaps / small arrays) and meta (read_meta).
    prefix: the files' name prefix: '' for the document index, block_prefix(bs) for its block-max index (the same
    format over blocks, block_max_index, but with its skiplists inline; it shares the document index's tok.max and has
    no tile.perm). old: a version 1 / gass index (read_meta(old=True); flash_retr.migrate): no skip arrays."""
    path = Path(path)
    meta = read_meta(path, old)
    if prefix:
        # the block-max index's meta: the document index's, with its own counts
        assert prefix == block_prefix()
        nb = -(-meta['num_docs'] // BLOCK)
        assert block_tiles(path) == -(-nb // meta['tile_size']), \
            f'{path}: no (complete) block-max index {prefix}* (tiled.block_max_index builds it)'
        meta = dict(meta, block_size=BLOCK, num_docs=nb, num_tiles=block_tiles(path),
                    num_pairs=(path / (prefix + 'tile.tok')).stat().st_size // 4)
    f = lambda n: path / (prefix + n)
    out = {
        'post': _memmap(f('post'), np.uint32),
        'tile_ptr': np.fromfile(f('tile.ptr'), dtype=np.uint64),
        'pair_ptr': np.fromfile(f('tile.tok.ptr'), dtype=np.uint64),
        'pair_tok': _memmap(f('tile.tok'), np.uint32),
        'pair_off': _memmap(f('tile.tok.off'), np.uint32),
        'tok_max': np.fromfile(f('tok.max') if f('tok.max').exists() else path / 'tok.max', dtype=np.float32),
        'tile_perm': _memmap(f('tile.perm'), np.uint16) if f('tile.perm').exists() else None,
    }
    if not prefix and not old:   # a document index: its skiplists
        out['skip'] = _memmap(f('skip'), np.uint32)
        out['skip_ptr'] = np.fromfile(f('tile.skip.ptr'), dtype=np.uint64)
    return meta, out


def _memmap(f, dtype):
    """A read-only memmap of f (an empty array for an empty file, which cannot be mapped)."""
    return np.memmap(f, dtype=dtype, mode='r') if os.path.getsize(f) else np.zeros(0, dtype)


# -- soft deletes ----------------------------------------------------------------------------------------------------
#
# deleted: one bit per document in internal (per-tile BP) order, u32 words (little-endian), bit d & 31 of word d >> 5
# set = document d is deleted. The file exists only once a document has been deleted; an index without it has no
# deletes and its retrievers carry no bitmap. Deleted documents keep their postings; the traversal kernels score them 0
# (flash_retr/cuda/kernels.cu glb_deleted), so they are never returned and top k stays exact over the live documents.

DELETED_FILE = 'deleted'


def unpack_deleted(words, n):
    """A bitmap's first n bits as a bool array (internal order)."""
    return np.unpackbits(np.asarray(words).view(np.uint8), count=n, bitorder='little').astype(bool)


def read_deleted(path, meta=None, perm=None):
    """The index's deleted-documents bitmap as u32 words (ceil(num_docs / 32)), or None when it has no deletes."""
    path = Path(path)
    meta = meta if meta is not None else read_meta(path)
    N = int(meta['num_docs'])
    nw = (N + 31) // 32
    f = path / DELETED_FILE
    if not f.exists():
        return None
    w = np.fromfile(f, dtype=np.uint32)
    assert len(w) == nw, f'{f} has {len(w)} words, the index {N} documents ({nw} words)'
    return w


def write_deleted(path, bitmap, num_docs):
    """Write the deleted bitmap (a bool array of num_docs entries, or packed bytes / u32 words) atomically."""
    path = Path(path)
    b = np.asarray(bitmap)
    if b.dtype == bool:
        b = np.packbits(b, bitorder='little')
    nw = (int(num_docs) + 31) // 32
    w = np.zeros(4 * nw, np.uint8)
    raw = b.view(np.uint8)[:4 * nw]
    w[:len(raw)] = raw
    tmp = path / (DELETED_FILE + '.tmp')
    w.view(np.uint32).tofile(tmp)
    os.replace(tmp, path / DELETED_FILE)


def internal_ids(path, doc_ids, meta=None, perm=None):
    """Internal (reordered) ids of original doc ids (docnos.npids positions) through tile.perm."""
    path = Path(path)
    meta = meta if meta is not None else read_meta(path)
    T, N = int(meta['tile_size']), int(meta['num_docs'])
    ids = np.asarray(doc_ids, dtype=np.int64).ravel()
    assert not len(ids) or (ids.min() >= 0 and ids.max() < N), f'doc ids must be in [0, {N})'
    if perm is None and (path / 'tile.perm').exists():
        perm = np.memmap(path / 'tile.perm', dtype=np.uint16, mode='r')
    if perm is None:
        return ids
    tiles = np.unique(ids // T)
    out = np.empty_like(ids)
    for t in tiles.tolist():   # tile by tile: the inverse map of one tile at a time (2 bytes x tile per step)
        lo, hi = t * T, min(N, (t + 1) * T)
        inv = np.empty(hi - lo, np.int64)
        inv[np.asarray(perm[lo:hi]).astype(np.int64)] = np.arange(hi - lo)
        m = (ids >= lo) & (ids < hi)
        out[m] = lo + inv[ids[m] - lo]
    return out


def soft_delete(path, doc_ids):
    """Soft-delete documents of the tiled index at ``path`` by their (original) doc ids, the docnos.npids positions:
    their bits in ``deleted`` are set (the file is created, covering the whole index, on the first deletion). Their
    postings stay; retrievers opened afterwards never return them and top k stays exact over the live documents
    (bm's bounds stay valid, only looser). Deleting a document twice is a no-op. -> the number of documents newly
    deleted."""
    path = Path(path)
    meta = read_meta(path)
    N = int(meta['num_docs'])
    ids = np.unique(internal_ids(path, doc_ids, meta))
    old = read_deleted(path, meta)
    bits = unpack_deleted(old, N) if old is not None else np.zeros(N, bool)
    new = int((~bits[ids]).sum())
    if new == 0:
        return 0
    bits[ids] = True
    write_deleted(path, bits, N)
    return new


def table_procs():
    """Worker processes for building the derived index files: FLASH_RETR_PROCS, else up to 8 of the CPUs this process may use.
    Each holds about one chunk's arrays (a few GB at most)."""
    v = os.environ.get('FLASH_RETR_PROCS')
    if v:
        return max(1, int(v))
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(8, n))


_WORKER = ('import importlib, json, sys\n'
           'fn = getattr(importlib.import_module(sys.argv[1]), sys.argv[2])\n'
           'out = fn(*json.loads(sys.argv[3]))\n'
           'sys.stdout.write("\\n" + json.dumps(out))\n')


def _pool_map(fn, args):
    """fn (a module-level function with JSON arguments and result) over args: in this process for a single call,
    else in up to table_procs() fresh Python processes at a time. Fresh processes rather than forks: a fork of a
    process whose GPU runtime has started threads (the block-max index and the run lookup are built on a retriever's
    first use) can deadlock in the child."""
    if len(args) <= 1:
        return [fn(*x) for x in args]
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parent.parent)] +
                                                      [p for p in [os.environ.get('PYTHONPATH')] if p]))
    out, running = [None] * len(args), {}
    todo = list(enumerate(args))
    while todo or running:
        while todo and len(running) < table_procs():
            i, x = todo.pop(0)
            running[i] = subprocess.Popen([sys.executable, '-c', _WORKER, fn.__module__, fn.__name__, json.dumps(list(x))],
                                          stdout=subprocess.PIPE, env=env)
        i = next(iter(running))
        p = running.pop(i)
        res = p.communicate()[0]
        if p.returncode != 0:
            for q in running.values():
                q.kill()
            raise RuntimeError(f'{fn.__name__}{tuple(args[i])} failed in a worker process (exit code {p.returncode})')
        out[i] = json.loads(res.decode().rsplit('\n', 1)[-1])
    return out


def _write_tiles(path, a, T, cut, tiles_fn, items, part, skip_g=None):
    """Encode block-max tiles into part files <part>.{post,tile.tok,tile.tok.off,cnt.npy} (skip_g: skip-encoded runs,
    skiplists inline):
    tiles_fn(item) yields per tile (run tokens, run posting counts, doc ids within the tile, float16 impact bits), runs
    by token."""
    files = {n: open(f'{part}.{n}', 'wb') for n in RUN_FILES}
    words_per_tile, pairs_per_tile = [], []
    for it in items:
        for tok, cnt, doc, imp in tiles_fn(it):
            words, off = encode_tile_inline(cnt, doc, imp, T, cut, skip_g)
            files['post'].write(words.tobytes())
            files['tile.tok'].write(np.asarray(tok, np.uint32).tobytes())
            files['tile.tok.off'].write(off.astype(np.uint32).tobytes())
            words_per_tile.append(len(words)); pairs_per_tile.append(len(cnt))
    for f in files.values():
        f.close()
    np.save(f'{part}.cnt.npy', np.array([words_per_tile, pairs_per_tile], dtype=np.int64).reshape(2, -1))


def _concat_parts(dst, parts, prefix=''):
    """Join part files (in order) into dst's index files (named with ``prefix``); -> (tile_ptr, pair_ptr)."""
    wp = [np.load(f'{p}.cnt.npy') for p in parts]
    words = np.concatenate([w[0] for w in wp]) if wp else np.zeros(0, np.int64)
    pairs = np.concatenate([w[1] for w in wp]) if wp else np.zeros(0, np.int64)
    for n in RUN_FILES:
        with open(Path(dst) / (prefix + n), 'wb') as out:
            for p in parts:
                with open(f'{p}.{n}', 'rb') as f:
                    shutil.copyfileobj(f, out, 1 << 24)
                os.remove(f'{p}.{n}')
    for p in parts:
        os.remove(f'{p}.cnt.npy')
    tile_ptr = np.concatenate([[0], np.cumsum(words)]).astype(np.uint64)
    pair_ptr = np.concatenate([[0], np.cumsum(pairs)]).astype(np.uint64)
    tile_ptr.tofile(Path(dst) / (prefix + 'tile.ptr'))
    pair_ptr.tofile(Path(dst) / (prefix + 'tile.tok.ptr'))
    return tile_ptr, pair_ptr


def _block_part(path, bs, BT, cut, g0, g1, part, skip_g=None):
    """Tiles [g0, g1) of the block index (BT blocks each) from the doc index's per-block maxima (skip_g: skip-encoded
    runs, as a document index's)."""
    meta, a = load_tiled(path)
    T, ntile = int(meta['tile_size']), int(meta['num_tiles'])
    bpt = T // bs
    D = BT * bs                       # documents per block-index tile

    shift = bs.bit_length() - 1
    ntok = int(meta['num_tokens'])

    def doc_tile(t, g):
        """(token, block within block-index tile g, max impact bits) of doc tile t's non-empty (token, block)
        pairs, by token then block. One doc tile decoded at a time: memory follows its postings, not pairs x
        blocks per tile (a dense [pairs, T / bs] matrix over the 128 doc tiles of one block-max tile took 40+ GB
        for BM25 at 2^20)."""
        s, e, p0, p1, start, n, dense = tile_runs(meta, a, t)
        ri, doc, imp = decode_runs(np.asarray(a['post'][s:e]), start, n, T, dense)
        if not len(ri):
            return np.zeros(0, np.uint32), np.zeros(0, np.uint32), np.zeros(0, np.uint16)
        lb = doc >> shift
        # a run's postings are in doc order, so each (run, block) is one segment; impacts are float16 bits of
        # non-negative values, whose integer order is their value order
        st = np.concatenate([[0], np.flatnonzero((np.diff(ri) != 0) | (np.diff(lb) != 0)) + 1])
        v = np.maximum.reduceat(imp, st)
        blk = t * bpt + lb[st] - g * BT
        keep = (v > 0) & (blk >= 0) & (blk < BT)
        tk = np.asarray(a['pair_tok'][p0:p1])[ri[st][keep]].astype(np.uint32)
        return tk, blk[keep].astype(np.uint32), v[keep]

    def tiles(g):
        if D >= T:                    # one block-index tile covers D / T doc tiles
            t0, t1 = g * (D // T), min(ntile, (g + 1) * (D // T))
        else:                         # a doc tile holds T / D block-index tiles
            t0 = (g * D) // T
            t1 = t0 + 1
        got = [doc_tile(t, g) for t in range(t0, t1)]
        cnt = np.zeros(ntok, np.int64)
        for tk, _, _ in got:
            cnt += np.bincount(tk, minlength=ntok)
        total = int(cnt.sum())
        if not total:
            yield np.zeros(0, np.uint32), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.uint16)
            return
        # counting sort by token; doc tiles come in order, so each token's blocks stay ascending
        cur = np.cumsum(cnt) - cnt
        out_b, out_v = np.empty(total, np.int64), np.empty(total, np.uint16)
        while got:
            tk, blk, v = got.pop(0)
            if not len(tk):
                continue
            st = np.concatenate([[0], np.flatnonzero(np.diff(tk)) + 1])
            c = np.diff(np.append(st, len(tk)))
            pos = cur[tk] + (np.arange(len(tk)) - np.repeat(st, c))
            out_b[pos], out_v[pos] = blk, v
            cur[tk[st]] += c
        present = np.flatnonzero(cnt)
        yield present.astype(np.uint32), cnt[present], out_b, out_v
    _write_tiles(path, a, BT, cut, tiles, range(g0, g1), part, skip_g)




def block_prefix(block_size=BLOCK):
    """File-name prefix of a document index's block-max index: 'block.'."""
    assert int(block_size) == BLOCK, f'the block-max index has blocks of {BLOCK} documents'
    return 'block.'


def drop_block_files(path):
    """Remove the block-max index's files (derived from the postings: an overwrite makes them stale)."""
    for f in Path(path).glob('block*.*'):
        if f.is_file():
            f.unlink()


def block_max_index(path, block_size=BLOCK, verbose=False):
    """The block-max index of a document index, stored beside it with the prefix block_prefix(block_size) (the module
    docstring: block.post, block.tile.ptr, block.tile.tok.ptr, block.tile.tok, block.tile.tok.off; tok.max, the
    vocabulary and pt_meta.json are the document index's: its counts go under pt_meta 'block_max'). Its "documents"
    are the blocks (block id = internal doc id // block_size) and a (token, block) posting's impact is the token's
    largest impact in the block: exact float16 in sparse runs, a u8 code rounded up under the run's scale in dense
    ones. Same tile size (as many blocks per tile as the document index has documents), the same skip encoding with
    the skiplists inline (flash_retr/skip.py encode_tile_inline), read through the same loader (load_tiled(path, prefix)) and run lookup (skip.tok_offsets(path,
    prefix)). Built on first use from the document index's runs, one document tile at a time (written by the
    document index's tile writer, then block_dense_u8); after an append only its tiles from the first one holding a
    rewritten or new document tile are built (the others are kept). -> (meta, arrays) as load_tiled.

    Soft deletes do not change it: a deleted document's impacts still count, so bounds only get looser."""
    path = Path(path)
    meta, a = load_tiled(path)
    T, bs = int(meta['tile_size']), int(block_size)
    BT = T
    prefix = block_prefix(bs)
    NB = (int(meta['num_docs']) + bs - 1) // bs
    nbt = (NB + BT - 1) // BT
    g0 = block_tiles(path)                                    # the tiles there are kept (all of them, or after an append)
    if g0 != nbt:
        t_start = time.time()
        g = int(meta['skip_g'])
        if g0 > nbt:
            g0 = 0
        new = prefix + 'new.'                                 # tiles [g0, nbt) as an index of their own, then joined
        nparts = max(1, min(table_procs(), nbt - g0))
        bounds = np.linspace(g0, nbt, nparts + 1).astype(int)
        parts = [str(path / f'{new}part{i}') for i in range(nparts)]
        _pool_map(_block_part, [(str(path), bs, BT, dense_cut(BT), int(bounds[i]), int(bounds[i + 1]), parts[i], g)
                                for i in range(nparts)])
        _concat_parts(path, parts, new)
        # written in the document format first (float16 dense runs), then its dense runs re-coded in u8, in place
        block_dense_u8(path, new, BT, g)
        shutil.rmtree(path / 'blocks' / (prefix + 'tok_off'), ignore_errors=True)
        tile_ptr, pair_ptr = _block_join(path, prefix, new, g0)   # its tile.tok.ptr last: complete from then on
        if verbose:
            print(f'block-max index {path}/{prefix}*: tiles {g0}-{nbt} built, {int(tile_ptr[-1])} words, '
                  f'{time.time() - t_start:.1f}s', flush=True)
    return load_tiled(path, prefix)


BLOCK_RUN_FILES = RUN_FILES + ('tile.ptr', 'tile.tok.ptr')   # in the order a build puts them in place




def _block_join(path, prefix, new, g0):
    """Join the freshly built tiles (files named with ``new``, an index of their own) onto the first g0 tiles of the
    block-max index ``prefix`` (g0 = 0: they become it); -> (tile_ptr, pair_ptr)."""
    path = Path(path)
    f, fn = (lambda n: path / (prefix + n)), (lambda n: path / (new + n))
    ntp, npp = np.fromfile(fn('tile.ptr'), np.uint64), np.fromfile(fn('tile.tok.ptr'), np.uint64)
    if g0 == 0:
        for n in BLOCK_RUN_FILES:
            os.replace(fn(n), f(n))
        return ntp, npp
    tp, pp = np.fromfile(f('tile.ptr'), np.uint64)[:g0 + 1], np.fromfile(f('tile.tok.ptr'), np.uint64)[:g0 + 1]
    for n, keep in (('post', int(tp[-1])), ('tile.tok', int(pp[-1])), ('tile.tok.off', int(pp[-1]))):
        os.truncate(f(n), keep * 4)   # (the writer truncated them already; a rebuild after a failed join repeats it)
        with open(f(n), 'ab') as out, open(fn(n), 'rb') as src:
            shutil.copyfileobj(src, out, 1 << 24)
        os.remove(fn(n))
    tile_ptr = np.concatenate([tp, tp[-1] + ntp[1:]]).astype(np.uint64)
    pair_ptr = np.concatenate([pp, pp[-1] + npp[1:]]).astype(np.uint64)
    tile_ptr.tofile(f('tile.ptr'))
    pair_ptr.tofile(f('tile.tok.ptr'))
    os.remove(fn('tile.ptr')); os.remove(fn('tile.tok.ptr'))
    return tile_ptr, pair_ptr


def block_tiles(path):
    """Tiles of the index's block-max index on disk (0: none). It is complete when they cover every block; an append
    leaves it shorter (block_keep_tiles) and block_max_index builds the rest."""
    f = lambda n: Path(path) / (block_prefix() + n)
    if not all(f(n).exists() for n in BLOCK_RUN_FILES):
        return 0
    return f('tile.tok.ptr').stat().st_size // 8 - 1


def block_keep_tiles(path, docs_kept):
    """An append is about to rewrite the document index from document ``docs_kept`` on (whole tiles before it stay):
    cut the block-max index back to its tiles that hold only kept documents, so that block_max_index builds only the
    rest. With no whole tile to keep it is removed."""
    path = Path(path)
    f = lambda n: path / (block_prefix() + n)
    g0 = min((int(docs_kept) // BLOCK) // read_meta(path)['tile_size'], block_tiles(path))
    if g0 <= 0:
        drop_block_files(path)
        return
    for fl in path.glob(block_prefix() + 'new.*'):
        fl.unlink()
    tp, pp = np.fromfile(f('tile.ptr'), np.uint64)[:g0 + 1], np.fromfile(f('tile.tok.ptr'), np.uint64)[:g0 + 1]
    pp.tofile(f('tile.tok.ptr'))          # first: the index is incomplete from here on
    tp.tofile(f('tile.ptr'))
    for n, keep in (('post', int(tp[-1])), ('tile.tok', int(pp[-1])), ('tile.tok.off', int(pp[-1]))):
        os.truncate(f(n), keep * 4)


U8_SLACK = 1 + 2.0 ** -18   # the kernels' scale is this much above scale / 255 (float32 rounding)


def u8_codes(bits, scale):
    """u8 codes of float16 block maxima (their bits) under ``scale`` / 255, rounded up: code x scale / 255 >= the
    maximum (0 stays 0: absent). scale: at least the largest of them."""
    v = np.asarray(bits, np.uint16).view(np.float16).astype(np.float64)
    c = np.ceil(v * 255.0 / np.maximum(np.float64(scale), 1e-30))
    return np.where(v > 0, np.clip(c, 1, 255), 0).astype(np.uint8)


def block_dense_words(T):
    """Words of a dense block-max run: its scale, then T u8 codes."""
    return int(T) // 4 + 1


def block_dense_u8(path, prefix, T, skip_g):
    """Rewrite block-max runs written in the document format (float16 dense runs of T / 2 words, as _write_tiles
    leaves them; files named with ``prefix``) into the block-max layout, in place: every run of at least T / 4 words
    becomes a dense u8 run (the module docstring: its scale, then a code per block); smaller sparse runs keep their
    words. -> (words, each tile's (token, block) entries)."""
    from . import skip as sk
    path, T = Path(path), int(T)
    f = lambda n: path / (prefix + n)
    post = np.memmap(f('post'), dtype=np.uint32, mode='r') if f('post').stat().st_size else np.zeros(0, np.uint32)
    tp = np.fromfile(f('tile.ptr'), dtype=np.uint64).astype(np.int64)
    pp = np.fromfile(f('tile.tok.ptr'), dtype=np.uint64).astype(np.int64)
    pair_off = np.fromfile(f('tile.tok.off'), dtype=np.uint32)
    hdr = sk.header_words(T, int(skip_g))
    DW = block_dense_words(T)
    new_tp, per_tile = [0], []
    with open(f('post.tmp'), 'wb') as f_post, open(f('tile.tok.off.tmp'), 'wb') as f_off:
        for t in range(len(tp) - 1):
            s, e, p0, p1 = int(tp[t]), int(tp[t + 1]), int(pp[t]), int(pp[t + 1])
            off = pair_off[p0:p1].astype(np.int64)
            w = np.diff(np.append(off, e - s))
            words = np.asarray(post[s:e])
            dense = w == T // 2                       # float16 dense runs
            big = ~dense & (w >= T // 4)              # sparse runs of a quarter tile or more
            to_dense = dense | big
            nw = np.where(to_dense, DW, w)
            noff = np.concatenate([[0], np.cumsum(nw)]).astype(np.int64)
            out = np.zeros(int(noff[-1]), np.uint32)
            o8 = out.view(np.uint8)
            keep = np.flatnonzero(~to_dense)          # small sparse runs: their words as they are
            cnt = int((w[keep] - hdr[w[keep]]).sum())
            if len(keep):
                n = w[keep]
                i = np.arange(int(n.sum()), dtype=np.int64) - np.repeat(np.cumsum(n) - n, n)
                out[np.repeat(noff[keep], n) + i] = words[np.repeat(off[keep], n) + i]
            for j in np.flatnonzero(dense):
                bits = words[off[j]:off[j] + T // 2].view(np.uint16)
                scale = np.array([bits.view(np.float16).max()], np.float32)
                out[noff[j]] = scale.view(np.uint32)[0]
                o8[4 * noff[j] + 4:4 * noff[j] + 4 + T] = u8_codes(bits, scale[0])
                cnt += int(np.count_nonzero(bits))
            for j in np.flatnonzero(big):
                x = words[off[j] + hdr[w[j]]:off[j] + w[j]]
                bits = (x >> np.uint32(16)).astype(np.uint16)
                scale = np.array([bits.view(np.float16).max()], np.float32)
                out[noff[j]] = scale.view(np.uint32)[0]
                o8[4 * noff[j] + 4 + (x & np.uint32(T - 1)).astype(np.int64)] = u8_codes(bits, scale[0])
                cnt += len(x)
            f_post.write(out.tobytes())
            f_off.write(noff[:-1].astype(np.uint32).tobytes())
            new_tp.append(new_tp[-1] + len(out))
            per_tile.append(cnt)
    del post
    np.array(new_tp, np.uint64).tofile(f('tile.ptr.tmp'))
    for n in ('tile.tok.off', 'tile.ptr', 'post'):
        os.replace(f(n + '.tmp'), f(n))
    return int(new_tp[-1]), per_tile


def block_postings(path, token, block_size=BLOCK):
    """(block ids, bounds float32, in a dense u8 run) of one token from the block-max index, across its tiles (for
    checks; host-side): a dense u8 run's bound is code x its scale / 255 (>= the block's maximum), a sparse run's
    the exact float16 maximum."""
    from . import skip as sk
    meta, a = load_tiled(path, block_prefix(block_size))
    T, g = int(meta['tile_size']), int(meta['skip_g'])
    tp, pp = a['tile_ptr'].astype(np.int64), a['pair_ptr'].astype(np.int64)
    ids, vals, dn = [np.zeros(0, np.int64)], [np.zeros(0, np.float32)], [np.zeros(0, bool)]
    for t in range(len(pp) - 1):
        p0, p1 = int(pp[t]), int(pp[t + 1])
        tk = np.asarray(a['pair_tok'][p0:p1])
        j = int(np.searchsorted(tk, token))
        if j == len(tk) or tk[j] != token:
            continue
        off = np.append(np.asarray(a['pair_off'][p0:p1]).astype(np.int64), tp[t + 1] - tp[t])
        words = np.asarray(a['post'][tp[t] + off[j]:tp[t] + off[j + 1]])
        if len(words) == block_dense_words(T):
            c = words[1:].view(np.uint8)
            b = np.flatnonzero(c)
            v = (c[b].astype(np.float64) * float(words[:1].view(np.float32)[0]) / 255).astype(np.float32)
        else:
            assert len(words) < T // 4, (token, t, len(words))
            b, bits = sk.decode_run_inline(words, T, g)
            v = bits.view(np.float16).astype(np.float32)
        ids.append(t * T + b); vals.append(v); dn.append(np.full(len(b), len(words) == block_dense_words(T)))
    return np.concatenate(ids), np.concatenate(vals), np.concatenate(dn)


def postings_of(path, token, original=True, prefix=''):
    """(doc ids, float16 impacts) of one token, gathered across the tiles (for checks; host-side). original: in
    original doc ids (through tile.perm; soft-deleted documents left out), ascending; else the internal ids. prefix:
    a block-max index (load_tiled): (block ids, bounds float32: block_postings)."""
    meta, a = load_tiled(path, prefix)
    if prefix:   # a block-max index: (block ids, bounds), block_postings
        return block_postings(path, token, int(meta['block_size']))[:2]
    T = int(meta['tile_size'])
    pair_ptr = a['pair_ptr'].astype(np.int64)
    tok = np.asarray(a['pair_tok'])
    ids, imps = [], []
    for t in range(len(pair_ptr) - 1):
        p0, p1 = int(pair_ptr[t]), int(pair_ptr[t + 1])
        j = int(np.searchsorted(tok[p0:p1], token))
        if p0 + j < p1 and tok[p0 + j] == token:
            s, _, _, _, start, n, dense = tile_runs(meta, a, t)
            _, doc, imp = decode_runs(a['post'], [s + start[j]], [n[j]], T, [dense[j]])
            ids.append(t * T + doc)
            imps.append(imp.view(np.float16))
    if not ids:
        return np.zeros(0, np.int64), np.zeros(0, np.float16)
    ids, imps = np.concatenate(ids), np.concatenate(imps)
    if original:
        dw = read_deleted(path, meta)
        if dw is not None:
            live = ~unpack_deleted(dw, int(meta['num_docs']))[ids]
            ids, imps = ids[live], imps[live]
    if original and a['tile_perm'] is not None:
        ids = (ids & ~np.int64(T - 1)) | np.asarray(a['tile_perm'])[ids].astype(np.int64)
        o = np.argsort(ids, kind='stable')
        ids, imps = ids[o], imps[o]
    return ids, imps
