"""Per-tile recursive graph bisection (BP, log-gap cost as PISA's reorder-docids --bp), applied to every full tile
when a tiled index is written (flash_retr/tiled.py): documents are reordered within their tile, never across tiles, and
tile.perm maps them back.

The kernel runs on all of numba's threads (``NUMBA_NUM_THREADS``, default: every core). Gains are summed as fixed-point
integers, so a tile's order is the same on any number of threads. A ClueWeb22 tile of 65,536 documents (16-19M
postings) takes 5.5-9 s on one thread and 1.1-1.6 s on eight (BLOCK 64 or 128; 2026-11-21)."""
import math

import numba as nb
import numpy as np

BLOCK = 64            # recursion stops at ranges of this many documents (bm's block size: tighter block bounds)
ITERS = 20            # swap iterations per level at most
MIN_SWAP_FRAC = 0.01  # a level stops once fewer swaps than this share of the tile's documents
GAIN_SCALE = float(1 << 24)   # gains are summed as integers in units of 2^-24 bits
CHUNKS_PER_THREAD = 16        # terms are split into this many chunks of about equal postings per thread


def tile_order(tok, doc, tile_size):
    """BP order of one full tile from its postings (``tok`` ascending, ``doc`` the in-tile doc ids, ascending within
    a token): -> int64 [tile_size], the new in-tile offset of each old one. Terms in a single document are left out
    (they cannot gain)."""
    T = int(tile_size)
    tok = np.asarray(tok)
    doc = np.asarray(doc)
    if T <= BLOCK or not len(tok):
        return np.arange(T, dtype=np.int64)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(tok)) + 1])
    cnt = np.diff(np.append(starts, len(tok)))
    keep = np.repeat(cnt >= 2, cnt)
    c2 = cnt[cnt >= 2]
    tptr = np.zeros(len(c2) + 1, np.int64)
    np.cumsum(c2, out=tptr[1:])
    nth = nb.get_num_threads()
    perm, _ = bp_tile(tptr, doc[keep].astype(np.uint16), T, BLOCK, ITERS, MIN_SWAP_FRAC, CHUNKS_PER_THREAD * nth, nth)
    return np.asarray(perm, np.int64)


@nb.njit(cache=True, fastmath=True, nogil=True, parallel=True)
def bp_tile(tptr, tdoc, N, B, iters, min_swap_frac, nchunk, nthreads):
    """BP of a power-of-two tile (N = B * 2^k; N <= 65536). Postings are tile-local doc ids (u16) grouped by term
    (``tptr``); pos[doc] gives the doc's slot, so its half at level l is pos >> s with s = log2(N) - l - 1. A swap
    iteration (1) splits the terms into ``nchunk`` chunks of about equal postings and, in parallel, counts each term's
    postings per half of each range it touches (a histogram over the 2^(l+1) halves) and adds each posting's gain (the
    change in its term's log-gap cost if the doc moved to the other half, from a log2 table) to its document's sum in
    the running thread's own array, as an integer (GAIN_SCALE), so the sums do not depend on which thread added what;
    (2) adds the threads' arrays; (3) swaps, in parallel over ranges, the documents of the two halves pairwise by
    falling gain while a pair's gains sum above zero. A level stops after ``iters`` iterations or once fewer than
    ``min_swap_frac`` of the documents swapped."""
    logN = 0
    while (1 << logN) < N:
        logN += 1
    nlev = 0
    while (B << nlev) < N:
        nlev += 1
    NT = len(tptr) - 1
    P = len(tdoc)
    cb = np.zeros(nchunk + 1, np.int64)   # chunk c: terms [cb[c], cb[c + 1])
    t = 0
    for c in range(1, nchunk):
        target = (P * c) // nchunk
        while t < NT and tptr[t] < target:
            t += 1
        cb[c] = t
    cb[nchunk] = NT
    pos = np.arange(N).astype(np.uint16)
    doc_at = np.arange(N).astype(np.int64)
    lgt = np.empty(N + 2)
    for i in range(N + 2):
        lgt[i] = math.log2(i + 1.0)
    F = np.empty(N + 2)
    gth = np.zeros((nthreads, N), np.int64)   # each thread's gain sums per document
    gdoc = np.zeros(N, np.int64)
    total_iters = 0
    for l in range(nlev):
        s = logN - l - 1            # log2 of the half size
        ln = float(s)
        R = 1 << l
        half = 1 << s
        for i in range(N + 2):      # F[d] = d (log2 half - log2(d + 1)): a term's log-gap cost in one half
            F[i] = i * (ln - lgt[i])
        for it in range(iters):
            total_iters += 1
            gth[:] = 0
            for c in nb.prange(nchunk):
                g = gth[nb.get_thread_id()]
                hist = np.zeros(2 * R, np.int32)
                for t in range(cb[c], cb[c + 1]):
                    p0, p1 = tptr[t], tptr[t + 1]
                    if R == 1:
                        d1 = 0
                        for p in range(p0, p1):
                            d1 += pos[tdoc[p]] >> s
                        d0 = (p1 - p0) - d1
                        base = F[d0] + F[d1]
                        g0 = np.int64((base - F[d0 - 1] - F[d1 + 1]) * GAIN_SCALE) if d0 > 0 else 0
                        g1 = np.int64((base - F[d1 - 1] - F[d0 + 1]) * GAIN_SCALE) if d1 > 0 else 0
                        for p in range(p0, p1):
                            d = tdoc[p]
                            g[d] += g1 if (pos[d] >> s) else g0
                        continue
                    for p in range(p0, p1):
                        hist[pos[tdoc[p]] >> s] += 1
                    for p in range(p0, p1):
                        d = tdoc[p]
                        q = pos[d] >> s
                        qq = q & ~1
                        d0 = hist[qq]
                        d1 = hist[qq + 1]
                        base = F[d0] + F[d1]
                        if q & 1:
                            g[d] += np.int64((base - F[d1 - 1] - F[d0 + 1]) * GAIN_SCALE)
                        else:
                            g[d] += np.int64((base - F[d0 - 1] - F[d1 + 1]) * GAIN_SCALE)
                    for p in range(p0, p1):
                        hist[pos[tdoc[p]] >> s] = 0
            for d in nb.prange(N):
                a = np.int64(0)
                for k in range(nthreads):
                    a += gth[k, d]
                gdoc[d] = a
            nsw = 0
            for r in nb.prange(R):
                lo = r * 2 * half
                L = doc_at[lo:lo + half].copy()
                Rr = doc_at[lo + half:lo + 2 * half].copy()
                L = L[np.argsort(-gdoc[L])]
                Rr = Rr[np.argsort(-gdoc[Rr])]
                n = 0
                for i in range(half):
                    if gdoc[L[i]] + gdoc[Rr[i]] <= 0:
                        break
                    x = L[i]
                    y = Rr[i]
                    px = pos[x]
                    pos[x] = pos[y]
                    pos[y] = px
                    doc_at[pos[x]] = x
                    doc_at[pos[y]] = y
                    n += 1
                nsw += n
            if nsw < min_swap_frac * N or nsw == 0:
                break
        # canonical order for the next level: each half sorted by doc id
        for h in nb.prange(2 * R):
            seg = np.sort(doc_at[h * half:(h + 1) * half])
            for i in range(half):
                doc_at[h * half + i] = seg[i]
                pos[seg[i]] = h * half + i
    perm = np.empty(N, np.int64)
    for i in range(N):
        perm[doc_at[i]] = i
    return perm, total_iters
