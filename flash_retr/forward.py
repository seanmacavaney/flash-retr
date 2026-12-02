"""Build an index from a forward index: per-document sparse vectors stored as CSR batches (the ``forward_index``
artifact of gass, ``gass/forward.py``), read straight from disk without turning every document into a dict.

Layout read (format version 2; version 1, without ``pt_meta.json`` and with dtype extensions, is read too)::

    pt_meta.json       optional: tok_dtype, batches [{path, first_doc, docs, postings}, ...]
    tok.npids          the vocabulary (token strings by id), or tok.txt (one token per line)
    b0000/ ...         one directory per batch of consecutive documents:
        indptr         u64 row pointers (docs + 1, from 0)           (version 1: indptr.u64)
        tok            u16 / u32 token id of every posting             (version 1: tok.u16 / tok.u32)
        val            f16 weight of every posting                     (version 1: val.f16)
        docnos.txt     one docno per line
        DONE           written when the batch is complete

Postings with a zero (or negative) weight are dropped. ``python -m flash_retr.forward FWD OUT`` builds OUT,
including its block-max index."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

CHUNK_DOCS = 1 << 18   # documents handed to the writer at a time


def _first(d, names):
    for n in names:
        if (d / n).exists():
            return d / n
    raise FileNotFoundError(f'{d}: none of {", ".join(names)}')


def read_vocab(path):
    """The forward index's tokens by id (tok.npids or tok.txt)."""
    path = Path(path)
    if (path / 'tok.npids').exists():
        from npids import Lookup
        lk = Lookup(str(path / 'tok.npids'))
        return lk.fwd.lookup(np.arange(len(lk))).tolist()
    lines = (path / 'tok.txt').read_text(encoding='utf-8').split('\n')
    return lines[:-1] if lines and lines[-1] == '' else lines


def read_batches(path):
    """Yield (docnos, indptr, tok, val) per batch of the forward index at ``path``, in document order (memory-mapped
    arrays; indptr from 0)."""
    path = Path(path)
    meta = json.loads((path / 'pt_meta.json').read_text()) if (path / 'pt_meta.json').exists() else {}
    if 'batches' in meta:
        dirs = [path / b['path'] for b in meta['batches']]
    else:
        dirs = sorted(p for p in path.iterdir() if p.is_dir() and p.name[:1] == 'b' and p.name[1:].isdigit())
    assert dirs, f'{path}: no batches'
    for b in dirs:
        if not (b / 'DONE').exists():
            raise ValueError(f'{b} is not complete (no DONE)')
        tf = _first(b, ('tok', 'tok.u16', 'tok.u32'))
        dt = meta.get('tok_dtype', 'uint32') if tf.name == 'tok' else ('uint16' if tf.name.endswith('u16') else 'uint32')
        indptr = np.memmap(_first(b, ('indptr', 'indptr.u64')), dtype=np.uint64, mode='r')
        tok = np.memmap(tf, dtype=dt, mode='r') if tf.stat().st_size else np.zeros(0, dt)
        vf = _first(b, ('val', 'val.f16'))
        val = np.memmap(vf, dtype=np.float16, mode='r') if vf.stat().st_size else np.zeros(0, np.float16)
        docnos = (b / 'docnos.txt').read_text(encoding='utf-8').split('\n')
        docnos = docnos[:-1] if docnos and docnos[-1] == '' else docnos
        if not (len(indptr) == len(docnos) + 1 and int(indptr[0]) == 0 and int(indptr[-1]) == len(tok) == len(val)):
            raise ValueError(f'{b}: indptr ({len(indptr)}), docnos ({len(docnos)}), tok ({len(tok)}) and val ({len(val)}) '
                             'do not match')
        yield docnos, indptr, tok, val


def index_forward(writer, fwd, log=None):
    """Add every document of the forward index ``fwd`` to a TiledWriter (its tokens registered in id order).
    -> (documents, postings added, postings dropped for a weight <= 0)."""
    vocab = read_vocab(fwd)
    ids = writer.add_tokens(vocab)
    remap = None if np.array_equal(ids, np.arange(len(vocab))) else np.asarray(ids, np.int64)
    ndocs = npost = dropped = 0
    t0 = time.time()
    for docnos, indptr, tok, val in read_batches(fwd):
        n = len(docnos)
        for d0 in range(0, n, CHUNK_DOCS):
            d1 = min(n, d0 + CHUNK_DOCS)
            s, e = int(indptr[d0]), int(indptr[d1])
            cnt = np.diff(np.asarray(indptr[d0:d1 + 1]).astype(np.int64))
            t, v = np.asarray(tok[s:e]), np.asarray(val[s:e])
            keep = v > 0
            if not keep.all():
                cnt = np.bincount(np.repeat(np.arange(d1 - d0), cnt)[keep], minlength=d1 - d0)
                dropped += int((~keep).sum())
                t, v = t[keep], v[keep]
            if len(t) and int(t.max()) >= len(vocab):
                raise ValueError(f'{fwd}: token id {int(t.max())} outside its vocabulary of {len(vocab)}')
            ptr = np.zeros(d1 - d0 + 1, np.int64)
            np.cumsum(cnt, out=ptr[1:])
            writer.add_csr(docnos[d0:d1], ptr, t if remap is None else remap[t], v)
            ndocs += d1 - d0
            npost += len(t)
            if log:
                log(f'{ndocs} documents, {npost} postings, {len(writer.tile_ptr) - 1} tiles, {time.time() - t0:.0f} s')
    return ndocs, npost, dropped


def build(fwd, path, mode='create', block_max=True, log=None):
    """Build the index at ``path`` from the forward index ``fwd`` (and its block-max index, unless block_max=False).
    -> FlashIndex."""
    from . import tiled as tl
    from .index import FlashIndex
    with tl.TiledWriter(path, mode=mode) as w:
        ndocs, npost, dropped = index_forward(w, fwd, log)
    if log:
        log(f'{path}: {ndocs} documents, {npost} postings ({dropped} weights <= 0 dropped)')
    if block_max:
        tl.block_max_index(path, tl.BLOCK, verbose=bool(log))
    return FlashIndex(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m flash_retr.forward', description=__doc__.split('\n\n')[0])
    ap.add_argument('fwd', help='forward index directory')
    ap.add_argument('out', help='index to create')
    ap.add_argument('--no-block-max', action='store_true', help='leave the block-max index to its first use')
    a = ap.parse_args(argv)
    t0 = time.time()

    def log(msg):
        print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)

    from . import bp
    import numba
    log(f'{a.fwd} -> {a.out} (BP down to {bp.BLOCK} documents, {numba.get_num_threads()} threads)')
    build(a.fwd, a.out, block_max=not a.no_block_max, log=log)
    log(f'done in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
