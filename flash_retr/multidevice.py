"""Multi-GPU retrieval over one index.

The tiles are split into contiguous ranges with about equal postings, one per device. Each range gets an ordinary
``FlashRetriever(tiles=(t0, t1), device=d)``, which uploads only those tiles' postings and run lookup. A batch is queued
on every device before waiting for any (one host thread, asynchronous launches), and the ranges' top k are merged on the
host (one row sort of packed (score, doc id) keys per query). That is exact: the global top k is in the union of the
ranges' top k. Every range bins its score histograms with the index-wide per-token maxima, as a single-device retriever
does, so the ranges' bins line up.

bm's phase 1 on a range past tile 0 reads the block-max index at the range's offset (cuda/kernels.cu BND_C0 /
BND_SHIFT).
"""
import ctypes

import numpy as np

from . import _pt as pt
from . import tiled as tl
from .index import FlashRetriever, prefix_tiles


_LITTLE = np.little_endian


def _desc_bits(u):
    """In place: float32 bit patterns (uint32) <-> keys whose ascending order is the floats' descending order (its own
    inverse): the low 31 bits flipped for floats without the sign bit; negative floats (sign bit set: after every
    non-negative one, more negative = later) keep their bits."""
    np.bitwise_xor(u, np.uint32(0x7FFFFFFF), out=u)
    neg = u >> np.uint32(31)
    if neg.any():
        np.bitwise_xor(u, neg * np.uint32(0x7FFFFFFF), out=u)


def tile_ranges(index_path, parts, tiles=None):
    """``parts`` contiguous tile ranges [(t0, t1), ...] of a tiled index (or of its tiles [tiles[0], tiles[1])) with
    about equal postings each."""
    meta, a = tl.load_tiled(index_path)
    lo, hi = (0, len(a['tile_ptr']) - 1) if tiles is None else (int(tiles[0]), int(tiles[1]))
    tile_ptr = a['tile_ptr'][lo:hi + 1].astype(np.int64)
    tile_ptr -= tile_ptr[0]
    ntile = len(tile_ptr) - 1
    parts = max(1, min(int(parts), ntile))
    cuts = [0]
    for i in range(1, parts):
        c = int(np.searchsorted(tile_ptr, tile_ptr[-1] * i / parts))
        cuts.append(min(max(c, cuts[-1] + 1), ntile - (parts - i)))
    cuts.append(ntile)
    return [(lo + a0, lo + a1) for a0, a1 in zip(cuts[:-1], cuts[1:])]


class MultiDeviceRetriever(pt.Transformer):
    """One FlashRetriever per device over its share of the tiles, results merged exactly; the same interface as
    FlashRetriever (transform, search, search_ids_batch). ``devices``: device indexes (default: every visible GPU); a
    device may appear more than once. ``num_docs`` (the first num_docs documents, a multiple of the tile size) or
    ``tiles=(t0, t1)`` split only those tiles. Other keyword arguments go to every FlashRetriever (algorithm,
    implementation, toks_inmem)."""

    def __init__(self, index, devices=None, *, num_results=10, max_batch=8, tiles=None, num_docs=None, **kwargs):
        if devices is None:
            from . import gpu
            devices = list(range(gpu.device_count()))
        devices = list(devices)
        assert devices, 'no devices'
        self.index = index
        self.num_results = num_results
        self.max_batch = max_batch
        if num_docs is not None:   # the first num_docs documents only (FlashRetriever's num_docs)
            assert tiles is None, 'pass num_docs or tiles, not both'
            tiles = prefix_tiles(tl.read_meta(index.path), num_docs)
        self.ranges = tile_ranges(index.path, len(devices), tiles)
        self.parts = [FlashRetriever(index, num_results=num_results, max_batch=max_batch, device=d, tiles=r, **kwargs)
                      for d, r in zip(devices, self.ranges)]
        p0 = self.parts[0]
        self.tok2id, self.doc_id_lookup, self.skip_nt1 = p0.tok2id, p0.doc_id_lookup, p0.skip_nt1

    # the query / frame handling is FlashRetriever's, on top of this class's search_ids_batch
    transform = FlashRetriever.transform
    search = FlashRetriever.search
    _docnos = FlashRetriever._docnos
    _encode_query = FlashRetriever._encode_query
    _search_many = FlashRetriever._search_many

    def search_ids(self, query_token_ids, query_token_weights):
        return self.search_ids_batch([(query_token_ids, query_token_weights)])[0]

    def search_ids_batch(self, queries):
        out = []
        for i in range(0, len(queries), self.max_batch):
            out.extend(self._run_batch(queries[i:i + self.max_batch]))
        return out

    def _run_batch(self, queries):
        if self.parts[0]._engine is not None or self.parts[0].exhaustive:
            return self._merge([r._run_batch(queries) for r in self.parts], len(queries))
        # each part's CUDA context is made current with cuCtxSetCurrent (well under a microsecond; entering and
        # leaving a device context manager took 15-40 us per part and batch with numba's), and the caller's put back after
        drv = self.parts[0]._cuda.drv
        saved = ctypes.c_void_p()
        drv.cuCtxGetCurrent(ctypes.byref(saved))
        try:
            Bs, padded = [], []
            for r in self.parts:                       # queue on every device first ...
                drv.cuCtxSetCurrent(r._cuda.ctx)
                Bs.append(r._launch(queries))
            for r, B in zip(self.parts, Bs):           # ... then wait for each
                drv.cuCtxSetCurrent(r._cuda.ctx)
                padded.append(r._wait_collect(B))
        finally:
            drv.cuCtxSetCurrent(saved)
        return self._merge_padded(padded, len(queries))

    def _merge_padded(self, padded, B):
        """Top k of every query over the parts' padded, sorted top k (FlashRetriever._collect_padded). Each result is
        packed into one uint64 key, (descending-order score bits << 32) | doc id, so that a plain ascending sort of a
        query's row orders by score descending, then doc id; empty slots get the largest key. The keys are filled
        through a view of their two u32 halves (little-endian hosts: doc id low, score high), with one pass over the
        score halves, so a merge is a dozen numpy calls whatever the number of parts."""
        k = self.num_results
        P = len(padded)
        keys = np.empty((B, P * k), dtype=np.uint64)
        kv = keys.view(np.uint32).reshape(B, P * k, 2)
        lo, hi = (0, 1) if _LITTLE else (1, 0)
        total, full = 0, True
        for i, (D, S, cnt) in enumerate(padded):
            kv[:, i * k:(i + 1) * k, lo] = D
            kv[:, i * k:(i + 1) * k, hi] = S.view(np.uint32)
            total = total + cnt
            full = full and int(cnt.min()) == k
        _desc_bits(kv[:, :, hi])
        if not full:
            col = np.arange(k)
            for i, (_, _, cnt) in enumerate(padded):
                keys[:, i * k:(i + 1) * k][col[None, :] >= cnt[:, None]] = np.uint64(0xFFFFFFFFFFFFFFFF)
        keys.sort(axis=1, kind='stable')     # timsort: a linear merge of the parts' sorted runs
        n = np.minimum(total, k).tolist()
        D = np.ascontiguousarray(kv[:, :k, lo])
        u = np.ascontiguousarray(kv[:, :k, hi])
        _desc_bits(u)                        # the map is its own inverse
        S = u.view(np.float32)
        return [(D[q, :c], S[q, :c]) for q, c in enumerate(n)]

    def _merge(self, per_part, B):
        """Top k of every query over the parts' (sorted) results lists: one lexsort of the whole batch by (query,
        score descending, doc id). For results of varying length (exhaustive scan, OpenCL)."""
        k = self.num_results
        lens = np.array([[len(p[q][0]) for p in per_part] for q in range(B)], dtype=np.int64)
        d = np.concatenate([p[q][0] for q in range(B) for p in per_part]).astype(np.uint32) if lens.sum() else np.zeros(0, np.uint32)
        s = np.concatenate([p[q][1] for q in range(B) for p in per_part]).astype(np.float32) if lens.sum() else np.zeros(0, np.float32)
        qi = np.repeat(np.arange(B), lens.sum(axis=1))
        order = np.lexsort((d, -s, qi))
        d, s, qi = d[order], s[order], qi[order]
        starts = np.concatenate([[0], np.cumsum(lens.sum(axis=1))])
        out = []
        for q in range(B):
            a, e = int(starts[q]), int(starts[q + 1])
            if k > 0:
                e = min(e, a + k)
            out.append((d[a:e], s[a:e]))
        return out

    @property
    def stats(self):
        tot = {}
        for r in self.parts:
            for key, v in r.stats.items():
                tot[key] = max(tot.get(key, 0), v) if key.startswith('max_') else tot.get(key, 0) + v
        return tot

    def close(self):
        pass
