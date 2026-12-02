// OpenCL implementation of flash-retr (retriever(implementation='opencl')): both retrieval algorithms of
// flash_retr/cuda/kernels.cu in core OpenCL C 1.2, for any OpenCL device. Compiled at first use by
// flash_retr/opencl/__init__.py with -DBLOCK_SIZE=<retriever block size> -DNUM_THREADS=<work-group size>
// -DFR_TILE=<documents per tile> -DSKIP_G -DSKIP_NT1 (bm: -DBM_DOCS -DBM_UNIT).
//
// The index is a tiled one (flash_retr/tiled.py): postings stored tile by tile, by token within a tile, as u32
// (float16 impact bits << 16) | doc id within the tile; a (token, tile) run of FR_TILE / 2 words is dense (FR_TILE
// float16 impacts in doc order, two per word). Runs are skip-encoded (flash_retr/skip.py): tiled_run() finds a
// block's postings through the run's skiplist (see below), kept apart from the postings in the document index. bm's bounds come from the index's
// block-max index (block.*: the same format over blocks), read by a second program compiled with -DFR_BOUNDS_PASS.
//
// algorithm='scan': fr_scan_traverse, one work-group per (block, query) in index order: the block's score bound;
// skip if it cannot beat the query's live threshold, else accumulate its postings in local memory, add the competitive
// scores to the global histogram, raise the threshold (lower edge of the bin holding the k-th best score), compact
// candidates. num_results <= 0 (exhaustive): no histogram, threshold 0, every scored document is a candidate, sorted
// on the device by fr_rs_*.
// algorithm='bm' (block-max ordering with early termination, in unit order as the CUDA kernels): fr_bm_p1 writes
// every 64-document block's bound as an entry of its unit of BM_UNIT consecutive blocks, each unit's groups of 32
// blocks ordered by their largest bound; fr_bm_usort orders a query's units by their largest bound; fr_bm_traverse,
// one work-group per (query, unit), best units first, claims the unit's entries that can still beat the query's
// threshold and scores those blocks exactly, until a claim finds none.
// Both end with fr_select_topk.
//
// Only core OpenCL C 1.2 is used (32-bit global / local atomics, local memory, barriers, vload_half), so the same source
// runs on every OpenCL device. Consequences (compared with the CUDA kernels):
//  * no subgroup operations: sums, prefix sums, ballots and shuffles become work-group operations on local memory
//    (fixed-order tree sums, so bounds are identical in every work-group of a query; Hillis-Steele scans; the threshold
//    search copies the 64 coarse and 32 fine bins it needs to local memory and one work-item scans them). "Warps"
//    remain only as the unit of work distribution of posting chunks (32 consecutive work-items).
//  * no float atomics: score accumulation is a compare-and-swap loop on the float's bit pattern.
//  * no cross-work-group forward-progress guarantee is needed or assumed: the live threshold is read and published
//    with atomics and is only an optimisation (a stale value never changes the result), and no work-group waits for
//    another.

#define NUM_FINE 2048
#define NUM_COARSE 64
#define FINE_PER_COARSE 32
#define HIST_SIZE (NUM_FINE + NUM_COARSE)
#define SORT_CAPACITY 4096
#define EDGE_SLACK 0.999999f
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 4096
#endif
#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#if NUM_THREADS < 32 || NUM_THREADS > 1024 || (NUM_THREADS & (NUM_THREADS - 1))
#error "NUM_THREADS must be a power of two in [32, 1024]"
#endif
#define NUM_WARPS (NUM_THREADS / 32)
// scan: the work-group size is at most BLOCK_SIZE (the reductions and the scan use the score array as scratch)
#define SCAN_OK (NUM_THREADS <= BLOCK_SIZE)
#define THREAD_SIZE (BLOCK_SIZE / NUM_THREADS)
// local-memory layout (bytes) of fr_scan_traverse; SMEM_BYTES must match smem_bytes() in flash_retr/opencl/__init__.py
#define SMEM_SB (4 * BLOCK_SIZE)
#define SMEM_PPTR (SMEM_SB)                // 1024 u64 posting pointers
#define SMEM_PREM (SMEM_SB + 8192)         // 1024 i16 remaining postings
#define SMEM_W (SMEM_SB + 10240)           // 1024 f32 query weights; phase 2: threshold-search scratch
#define SMEM_T (SMEM_SB + 14336)           // threshold, ub_block, ub_range, scalar
#define SMEM_HIST (SMEM_SB + 1024)         // phase 2, overlays the dead posting pointers
#define SMEM_CDIDS (SMEM_SB)               // phase 3, u16 candidate positions (may run over SMEM_T once it is dead)
#define SMEM_BYTES (SMEM_SB + 14464 > SMEM_SB + 2 * BLOCK_SIZE ? SMEM_SB + 14464 : SMEM_SB + 2 * BLOCK_SIZE)
// local-memory layout of fr_select_topk (passed as an argument); must match SELECT_SMEM_BYTES in __init__.py
#define SEL_KEYS 0                                   // SORT_CAPACITY f32 sort keys
#define SEL_POS (4 * SORT_CAPACITY)                  // SORT_CAPACITY u16 positions
#define SEL_SCALAR (6 * SORT_CAPACITY)               // 2 u32 counters
#define SEL_TSCR (6 * SORT_CAPACITY + 8)             // NUM_COARSE + 2 ints of threshold-search scratch
#define SEL_SMEM_BYTES (6 * SORT_CAPACITY + 8 + 4 * (NUM_COARSE + 2))
// bm
#ifndef BM_DOCS
#define BM_DOCS 4096           // documents scored per claim (local accumulator)
#endif
#define BM_GROUP (BM_DOCS / BLOCK_SIZE)   // blocks per claim
#define BM_MAXT 256            // query terms per query (host checks)
#define BM_SLACK 1.0001f
#ifndef BM_UNIT
#define BM_UNIT 512            // blocks per unit (the host passes it: BM_UNIT in flash_retr/consts.py)
#endif
#define BM_USORT_BINS 1024     // fr_bm_usort: a counting sort of the units over this many bound bins


typedef ushort u16;
typedef uint u32;
typedef ulong u64;

#ifndef FR_TILE
#error "compile with -DFR_TILE=<documents per tile>"
#endif
#define TILE_BLOCKS (FR_TILE / BLOCK_SIZE)      // blocks per tile (BLOCK_SIZE <= FR_TILE, both powers of two)
#define BMASK ((u32)BLOCK_SIZE - 1u)              // doc id within the tile -> position in its block

// float16 bits -> float
inline float h2f(u32 bits) {
    const u16 b = (u16)bits;
    return vload_half(0, (const __private half*)&b);
}

// the index's arrays, passed to every kernel that reads postings: tile_ptr [tiles + 1] first word of each tile,
// tok_off [tiles x (tokens + 1)] each token's run start in its tile (skip.tok_offsets), the runs (+ skip.PAD words);
// the document index's skiplists too (not fr_bm_p1's block-max index, which keeps them inline): skip_ptr [tiles + 1]
// first skip word of each tile, skip_off [tiles x (tokens + 1)] each token's skiplist start in its tile
// (skip.skip_offsets), the skiplists (a header word: the run's start in its tile, then the u16 entries)
#ifdef FR_BOUNDS_PASS
#define TILED_PARAMS __global const u64* t_tile_ptr, __global const u32* t_tok_off, __global const u32* t_post, \
    const int t_num_tiles
#define TILED_ARGS t_tile_ptr, t_tok_off, t_post, t_num_tiles
#else
#define TILED_PARAMS __global const u64* t_tile_ptr, __global const u32* t_tok_off, __global const u32* t_post, \
    __global const u64* t_skip_ptr, __global const u32* t_skip_off, __global const u32* t_skip, const int t_num_tiles
#define TILED_ARGS t_tile_ptr, t_tok_off, t_post, t_skip_ptr, t_skip_off, t_skip, t_num_tiles
#endif

// Skip-encoded runs (flash_retr/skip.py; -DSKIP_G=<postings per group> -DSKIP_NT1=<tokens + 1>), as in
// flash_retr/cuda/kernels.cu: no run headers. A (token, tile) run's type and skip interval follow from its word
// count w, read from the tile-major t_tok_off (its start and the next entry: the end): w == FR_TILE / 2 dense;
// otherwise w postings, and when w > SK_SHORT a skiplist of SK_NB / k - 1 u16 group starts (group j >= 1, k buckets of
// 64 docs each): in the document index at t_skip_off's place in t_skip, behind a header word (the run's start in its
// tile); in fr_bm_p1's block-max index at the head of the run, padded to a word (decoded from w, sk_decode). No block maxima: scan bounds a block by the query
// terms' maxima (tok_max) of the terms present in it, bm's bounds come from the block-max index (fr_bm_p1).
// A block's postings are found exactly: two skiplist entries, then a binary search within the groups at its edges
// (bare runs: within the run). BLOCK_SIZE >= 64 (whole buckets; the host checks).
#ifndef SKIP_G
#error "the kernels need -DSKIP_G=<postings per group> and -DSKIP_NT1=<tokens + 1>"
#endif
#define SK_NB (FR_TILE / 64)
#define SK_PART (FR_TILE < 16384 ? FR_TILE : 16384)
#define SK_KMAX (SK_NB / 2 < SK_PART / 64 ? SK_NB / 2 : SK_PART / 64)
#define SK_SHORT 64u                       // a document run of more postings has a skiplist (skip.SHORT)
#define SK_INLINE_SHORT 64u                // likewise, inline, in phase 1's block-max index (skip.INLINE_SHORT)
#ifdef FR_BOUNDS_PASS
// fr_bm_p1's program reads the block-max index (tiled.block_max_index): a dense run is its scale (one float32 word:
// the run's largest block maximum), then one u8 code per block, FR_TILE / 4 + 1 words; the block's bound is its code x
// the scale / 255 (rounded up by the writer)
#define SK_DENSEW (FR_TILE / 4 + 1)
#define SK_DENSE0 1u                       // words before a dense run's first block
#define P1_EPW 4u                          // dense elements (blocks) per word
#define P1_U8_SCALE (1.00000381469726562f / 255.f)   // tiled.U8_SLACK / 255
#else
#define SK_DENSEW (FR_TILE / 2)
#define SK_DENSE0 0u
#define P1_EPW 2u
#endif
#define SK_BARE 0xffu
#define SK_X ((u32)SKIP_G * (u32)SK_NB)
// log2 of the blocks per group for n > 0 postings: clamp(pow2floor(SKIP_G x SK_NB / n), 1, SK_KMAX)
inline u32 sk_kl(u32 n) {
    const u32 x = SK_X / n;
    const u32 e = x ? 31u - clz(x) : 0u;
    const u32 km = 31u - clz((u32)(SK_KMAX > 0 ? SK_KMAX : 1));
    return e < km ? e : km;
}
inline u32 sk_sw(u32 kl) { return ((u32)SK_NB >> kl) >> 1; }   // skiplist words: ceil((NB / k - 1) / 2)
// an inline sparse run of w words (fr_bm_p1's block-max index): log2 k (SK_BARE: no skiplist) and the skiplist's words
inline void sk_decode(u32 w, u32* kl, u32* s) {
    *kl = SK_BARE; *s = 0u;
#if SK_KMAX >= 1
    if (w <= SK_INLINE_SHORT) return;
    const u32 km = 31u - clz((u32)SK_KMAX);
    const u32 e1 = sk_kl(w), e2 = e1 < km ? e1 + 1u : km;   // n = w - s is a little below w: k is e1's or the next
    const u32 e = sk_kl(w - sk_sw(e2)) == e2 ? e2 : e1;
    *kl = e; *s = sk_sw(e);
#endif
}
// the run of token tok in tile `tile` (of the retriever's range): its first word (absolute) and word count
inline u32 sk_run(__global const u64* tile_ptr, __global const u32* tok_off, u64 tok, u32 tile, u64* p) {
    const u64 r = (u64)tile * (u64)SKIP_NT1 + tok;
    const u32 a = tok_off[r], z = tok_off[r + 1];
    *p = tile_ptr[tile] + a;
    return z - a;
}
// a document run of w words: log2 k, or SK_BARE when it has no skiplist (dense, or at most SK_SHORT postings)
inline u32 sk_klog(u32 w) {
#if SK_KMAX >= 1
    return (w > SK_SHORT && w != (u32)(FR_TILE / 2)) ? sk_kl(w) : SK_BARE;
#else
    return SK_BARE;
#endif
}
// group j's first posting ordinal (e: the skiplist's entries; j in [0, NB >> kl]; the last: the run's end n)
inline u32 sk_entry(__global const u16* e, u32 j, u32 kl, u32 n) {
    if (j == 0u) return 0u;
    if (j >= ((u32)SK_NB >> kl)) return n;
    return (u32)e[j - 1u];
}
// first ordinal in [a, b) of postings x whose doc in tile is >= d (b if none)
inline u32 sk_lower(__global const u32* x, u32 a, u32 b, u32 d) {
    while (a < b) {
        const u32 m = (a + b) >> 1;
        if ((x[m] & (u32)(FR_TILE - 1)) < d) a = m + 1u; else b = m;
    }
    return a;
}
// postings of the run (first word run, w words; e: a document run's skiplist entries, when it has one) in buckets
// [lo, hi) of 64 docs: first word offset in the run, count
inline int sk_range(__global const u32* run, u32 w, __global const u16* e, u32 lo, u32 hi, u32* off, int* dense) {
    *dense = 0; *off = 0u;
    if (w == 0u) return 0;
    if (w == (u32)SK_DENSEW) {
        *dense = 1; *off = SK_DENSE0 + lo * (64u / P1_EPW);
        return (int)((hi - lo) * (64u / P1_EPW));
    }
    u32 kl, s;
#ifdef FR_BOUNDS_PASS
    sk_decode(w, &kl, &s);   // the skiplist heads the run
    e = (__global const u16*)run;
#else
    kl = sk_klog(w); s = 0u;
#endif
    __global const u32* x = run + s;
    u32 a, b;
    if (kl != SK_BARE) {
        const u32 np = w - s, km = (1u << kl) - 1u;
        const u32 ja = lo >> kl, jb = hi >> kl;
        const u32 ea = sk_entry(e, ja, kl, np), eb = (jb == ja) ? ea : sk_entry(e, jb, kl, np);
        a = (lo & km) ? sk_lower(x, ea, sk_entry(e, ja + 1u, kl, np), lo * 64u) : ea;
        b = (hi & km) ? sk_lower(x, eb, sk_entry(e, jb + 1u, kl, np), hi * 64u) : eb;
    } else {
        a = lo ? sk_lower(x, 0u, w, lo * 64u) : 0u;
        b = hi < (u32)SK_NB ? sk_lower(x, a, w, hi * 64u) : w;
    }
    *off = s + a;
    return (int)(b - a);
}

// the words of token tok in block `block`: first word *p, *dense (BLOCK_SIZE / 2 words of float16 pairs) or not
// (postings); -> the word count (0: absent). No maxima (*mx = 0). fr_bm_p1: a chunk of BLOCK_SIZE blocks of the
// block-max index (its "documents" are blocks)
inline int tiled_run(TILED_PARAMS, u64 tok, u32 block, u64* p, float* mx, int* dense) {
    const u32 tile = block / TILE_BLOCKS, lb = block - tile * TILE_BLOCKS;
    u64 base;
    const u32 w = sk_run(t_tile_ptr, t_tok_off, tok, tile, &base);
    const u32 R = BLOCK_SIZE / 64;   // buckets per block
    u32 off;
    __global const u16* e = 0;
#ifndef FR_BOUNDS_PASS
    if (sk_klog(w) != SK_BARE)
        e = (__global const u16*)(t_skip + t_skip_ptr[tile] + t_skip_off[(u64)tile * (u64)SKIP_NT1 + tok] + 1u);
#endif
    const int n = sk_range(t_post + base, w, e, lb * R, lb * R + R, &off, dense);
    *p = base + off;
    *mx = 0.f;
    return n;
}


// Coherent read of a word other work-groups update with atomics.
inline u32 load_atomic(volatile __global u32* p) { return atomic_or(p, 0u); }

// Whole work-group: fixed-order tree sum of one value per work-item; scr holds NUM_THREADS floats.
inline float wg_sum(float v, uint tid, __local float* scr) {
    scr[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = NUM_THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) scr[tid] += scr[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float r = scr[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

// Whole work-group: inclusive prefix sum of one value per work-item, and the total; scr holds NUM_THREADS ints.
inline int wg_scan_incl(int v, uint tid, __local int* scr, int* total) {
    scr[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint o = 1; o < NUM_THREADS; o <<= 1) {
        const int a = tid >= o ? scr[tid - o] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        scr[tid] += a;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int r = scr[tid];
    *total = scr[NUM_THREADS - 1];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

// Whole work-group: lower edge (with slack) of the fine bin holding the k-th largest score counted in the global
// histogram; 0 if fewer than k scores were counted. scr holds NUM_COARSE + 2 ints.
inline float hist_threshold(volatile __global u32* hist, float ub_max, int k, uint tid, __local int* scr) {
    for (uint i = tid; i < NUM_COARSE; i += NUM_THREADS)
        scr[i] = (int)load_atomic(hist + NUM_FINE + (NUM_COARSE - 1 - i));   // highest coarse bin first
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        int carry = 0, hit = -1;
        for (int i = 0; i < NUM_COARSE; ++i) {
            const int v = scr[i];
            if (carry + v >= k) { hit = NUM_COARSE - 1 - i; break; }
            carry += v;
        }
        scr[NUM_COARSE] = hit;
        scr[NUM_COARSE + 1] = carry;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int coarse_hit = scr[NUM_COARSE];
    int carry = scr[NUM_COARSE + 1];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (coarse_hit < 0) return 0.0f;
    for (uint i = tid; i < FINE_PER_COARSE; i += NUM_THREADS)
        scr[i] = (int)load_atomic(hist + coarse_hit * FINE_PER_COARSE + (FINE_PER_COARSE - 1 - i));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        int fine_hit = -1;  // stays -1 if coarse / fine counts disagree (only transiently): be conservative
        for (int i = 0; i < FINE_PER_COARSE; ++i) {
            const int v = scr[i];
            if (carry + v >= k) { fine_hit = coarse_hit * FINE_PER_COARSE + (FINE_PER_COARSE - 1 - i); break; }
            carry += v;
        }
        scr[NUM_COARSE] = fine_hit;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int fine_hit = scr[NUM_COARSE];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (fine_hit < 0) return 0.0f;
    return (float)fine_hit * (ub_max / (float)NUM_FINE) * EDGE_SLACK;
}

inline void atomic_add_float(volatile __local u32* p, float v) {
    u32 o = *p;
    for (;;) {
        const u32 prev = atomic_cmpxchg(p, o, as_uint(as_float(o) + v));
        if (prev == o) break;
        o = prev;
    }
}


#define ADD_SCORE(dst, s) atomic_add_float((dst), (s))

// Whole work-group: add weight * impact of the query terms' words in one block into a local score array (dst[position
// in the block]). Term t has ln[t] words from global offset lp[t]: postings (ln > 0) or, ln < 0, a dense run's -ln
// words of float16 pairs. Dense terms first, each work-item owning its words' documents (every dense term in query
// order, plain adds); then the postings' 32-entry chunks of all terms dealt round-robin to the warps, two chunks in
// flight per work-item (atomics).
inline void accumulate(int nlists, __local const u64* lp, __local const short* ln, __local const float* lw,
                       __global const u32* post, volatile __local u32* dst, float fx_scale, uint tid)
{
    int any_dense = 0;
    for (int t = 0; t < nlists; ++t) any_dense |= ln[t] < 0;
    if (any_dense) {
#ifdef FR_BOUNDS_PASS
        // the block-max index's dense runs: word i holds the u8 codes of blocks 4i .. 4i + 3; lw = weight x scale / 255
        for (int i = (int)tid; i < BLOCK_SIZE / 4; i += NUM_THREADS) {
            float a0 = as_float(dst[4 * i]), a1 = as_float(dst[4 * i + 1]);
            float a2 = as_float(dst[4 * i + 2]), a3 = as_float(dst[4 * i + 3]);
            for (int t = 0; t < nlists; ++t) {
                if (ln[t] >= 0) continue;
                const u32 x = post[lp[t] + (u64)i];
                const float w = lw[t];
                a0 += (float)(x & 0xffu) * w; a1 += (float)((x >> 8) & 0xffu) * w;
                a2 += (float)((x >> 16) & 0xffu) * w; a3 += (float)(x >> 24) * w;
            }
            dst[4 * i] = as_uint(a0); dst[4 * i + 1] = as_uint(a1);
            dst[4 * i + 2] = as_uint(a2); dst[4 * i + 3] = as_uint(a3);
        }
#else
        for (int i = (int)tid; i < BLOCK_SIZE / 2; i += NUM_THREADS) {
            float a0 = as_float(dst[2 * i]), a1 = as_float(dst[2 * i + 1]);
            for (int t = 0; t < nlists; ++t) {
                if (ln[t] >= 0) continue;
                const u32 x = post[lp[t] + (u64)i];
                const float w = lw[t];
                if (x & 0xffffu) a0 += h2f(x) * w;
                if (x >> 16) a1 += h2f(x >> 16) * w;
            }
            dst[2 * i] = as_uint(a0); dst[2 * i + 1] = as_uint(a1);
        }
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    int chunk_base = 0;
    for (int t = 0; t < nlists; ++t) {
        const int n = ln[t];
        if (n <= 0) continue;
        const u64 p = lp[t];
        const float w = lw[t];
        // each work-item loads two adjacent postings as one 8-byte pair, from the even word at or before the run's
        // first; a pair's word before the run's first or past its last is dropped
        const int off = (int)(p & 1ul), np = (off + n + 1) >> 1;
        const size_t pp = (size_t)(p >> 1);
        const int nchunks = (np + 31) >> 5;
        int c = ((int)warp - (chunk_base & (NUM_WARPS - 1)) + NUM_WARPS) & (NUM_WARPS - 1);
        while (c < nchunks) {
            const int idx0 = c * 32 + (int)lane;
            const int idx1 = idx0 + NUM_WARPS * 32;
            if (idx0 < np) {
                const uint2 x0 = vload2(pp + (size_t)idx0, post);
                const int i0 = 2 * idx0 - off;
                if (i0 >= 0) ADD_SCORE(dst + (x0.x & BMASK), h2f(x0.x >> 16) * w);
                if (i0 + 1 < n) ADD_SCORE(dst + (x0.y & BMASK), h2f(x0.y >> 16) * w);
                if (idx1 < np) {
                    const uint2 x1 = vload2(pp + (size_t)idx1, post);
                    const int i1 = 2 * idx1 - off;
                    if (i1 >= 0) ADD_SCORE(dst + (x1.x & BMASK), h2f(x1.x >> 16) * w);
                    if (i1 + 1 < n) ADD_SCORE(dst + (x1.y & BMASK), h2f(x1.y >> 16) * w);
                }
            }
            c += 2 * NUM_WARPS;
        }
        chunk_base += nchunks;
    }
}

// Token ids in the packed query batch are u32 bit patterns in the float array (exact past 2^24), read back with QTOK
#define QTOK(x) ((u64)as_uint(x))

// Query q of the packed batch [B+1 offsets][N token ids][N weights].
inline void bm_query(__global const float* glb_query, int batch_size, int q,
                     __global const float** ids, __global const float** ws, int* nqt) {
    const int q_start = (int)glb_query[q];
    *nqt = (int)glb_query[q + 1] - q_start;
    const int ntot = (int)glb_query[batch_size];
    *ids = glb_query + batch_size + 1 + q_start;
    *ws = glb_query + batch_size + 1 + ntot + q_start;
}

// Serial sum of tok_max * w over the query's terms: the same float in every work-group (it defines the bins).
inline float query_range(__global const float* ids, __global const float* ws, int nqt, __global const float* tok_max) {
    float r = 0.f;
    for (int i = 0; i < nqt; ++i) r += tok_max[QTOK(ids[i])] * ws[i];
    return r;
}

#if SCAN_OK && !defined(FR_BOUNDS_PASS)
__kernel __attribute__((reqd_work_group_size(NUM_THREADS, 1, 1))) void fr_scan_traverse(
    __global const float* glb_query,          // packed: [B+1 offsets][N token ids][N weights]
    const int batch_size,
    const int num_results,
    const int num_blocks,
    const int cand_stride,
    __global const float* glb_tok_max,
    __global const u32* glb_post,             // the tiled postings
    TILED_PARAMS,
    volatile __global u32* glb_threshold,     // float bits, per query
    __global float* glb_ub_range,
    volatile __global u32* glb_hist,
    __global float* glb_cand_scores,
    __global u32* glb_cand_dids,
    volatile __global u32* glb_cand_count,
    volatile __global u32* glb_skipped,
    __global const u32* glb_deleted,          // soft deletes: bit d set = document d deleted (scores 0) ...
    const int has_deleted,                    //   ... if has_deleted (OpenCL 1.2 has no null buffer arguments)
    __local ulong* smem_aligned)   // ulong: 8-byte aligned (NVIDIA faults on u32 / u64 accesses through a uchar argument)
{
    __local uchar* smem = (__local uchar*)smem_aligned;
    __local float* shr_scores = (__local float*)smem;
    volatile __local u32* shr_scores_a = (volatile __local u32*)smem;
    __local int* shr_scan = (__local int*)smem;
    __local u64* shr_pptr = (__local u64*)(smem + SMEM_PPTR);
    __local short* shr_prem = (__local short*)(smem + SMEM_PREM);
    __local float* shr_w = (__local float*)(smem + SMEM_W);
    __local int* shr_tscr = (__local int*)(smem + SMEM_W);
    __local float* shr_threshold = (__local float*)(smem + SMEM_T);
    __local u32* shr_scalar = (__local u32*)(smem + SMEM_T + 12);
    volatile __local u32* shr_hist = (volatile __local u32*)(smem + SMEM_HIST);
    __local u16* shr_cdids = (__local u16*)(smem + SMEM_CDIDS);

    const uint tid = get_local_id(0);
    const int block_idx = (int)get_group_id(0);
    const int q = (int)get_group_id(1);
    const int q_start = (int)glb_query[q];
    const int nqt = (int)glb_query[q + 1] - q_start;
    const int ntot = (int)glb_query[batch_size];
    __global const float* q_ids = glb_query + batch_size + 1 + q_start;
    __global const float* q_ws = glb_query + batch_size + 1 + ntot + q_start;
    volatile __global u32* hist = glb_hist + (u64)q * HIST_SIZE;
    __global float* cand_scores = glb_cand_scores + (u64)q * cand_stride;
    __global u32* cand_dids = glb_cand_dids + (u64)q * cand_stride;

    // PHASE 1: per-term state and the block's upper bound
    if (tid == 0) *shr_threshold = as_float(load_atomic(glb_threshold + q));
    float ub_block = 0.f, ub_range = 0.f;
    if ((int)tid < nqt) {
        const u64 tok = QTOK(q_ids[tid]);
        const float w = q_ws[tid];
        u64 p; float bmax; int dense;
        const int n = tiled_run(TILED_ARGS, tok, (u32)block_idx, &p, &bmax, &dense);
        if (n > 0) bmax = glb_tok_max[tok];   // no block maxima: the token's max bounds the block
        shr_pptr[tid] = p;
        shr_prem[tid] = (short)(dense ? -n : n);   // dense runs: minus their word count
        shr_w[tid] = w;
        ub_block = bmax * w;
        ub_range = glb_tok_max[tok] * w;
    }
    ub_block = wg_sum(ub_block, tid, shr_scores);   // the score array is still free: use it as scratch
    ub_range = wg_sum(ub_range, tid, shr_scores);
    if (tid == 0 && block_idx == 0) glb_ub_range[q] = ub_range;
    const float t0 = *shr_threshold;
    if (ub_block <= t0) {
        if (tid == 0 && ub_block > 0.f) atomic_inc(glb_skipped + q);
        return;
    }
    for (int i = 0; i < THREAD_SIZE; ++i) shr_scores[tid * THREAD_SIZE + i] = 0.f;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float fx_scale = 0.f;
    accumulate(nqt, shr_pptr, shr_prem, shr_w, glb_post, shr_scores_a, fx_scale, tid);
    barrier(CLK_LOCAL_MEM_FENCE);

    // PHASE 2: scores -> registers, local then global histogram of the competitive scores, live threshold
    float sc[THREAD_SIZE];
    for (int i = 0; i < THREAD_SIZE; ++i) {
        sc[i] = shr_scores[tid * THREAD_SIZE + i];
    }
    if (has_deleted) {   // soft deletes: a deleted document never enters the histogram or the candidates
        const u32 d0 = (u32)block_idx * BLOCK_SIZE + tid * THREAD_SIZE;
        for (int i = 0; i < THREAD_SIZE; ++i)
            if (sc[i] > 0.f && ((glb_deleted[(d0 + i) >> 5] >> ((d0 + i) & 31u)) & 1u)) sc[i] = 0.f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) shr_hist[i] = 0u;
    if (tid == 0) *shr_threshold = as_float(load_atomic(glb_threshold + q));
    barrier(CLK_LOCAL_MEM_FENCE);
    float t = *shr_threshold;
    if (num_results > 0) {  // top-k; num_results <= 0 keeps every scored document (exhaustive, threshold stays 0)
        const float inv_width = (float)NUM_FINE / ub_range;
        for (int i = 0; i < THREAD_SIZE; ++i) {
            const float s = sc[i];
            if (s > 0.f && s >= t) {
                const int f = min((int)(s * inv_width), NUM_FINE - 1);
                atomic_inc(shr_hist + f);
                atomic_inc(shr_hist + NUM_FINE + (f / FINE_PER_COARSE));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) {
            const u32 v = shr_hist[i];
            if (v != 0u) atomic_add(hist + i, v);
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        const float t_new = hist_threshold(hist, ub_range, num_results, tid, shr_tscr);
        if (tid == 0 && t_new > t) {
            // thresholds are >= 0, so the unsigned ordering of the bit patterns matches the float ordering
            atomic_max(glb_threshold + q, as_uint(t_new));
            *shr_threshold = t_new;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        t = *shr_threshold;
    }

    // PHASE 3: compact the competitive scores and append them to the query's candidate buffer
    int compet = 0;
    for (int i = 0; i < THREAD_SIZE; ++i) compet += (sc[i] > 0.f && sc[i] >= t) ? 1 : 0;
    int total;
    int prefix = wg_scan_incl(compet, tid, shr_scan, &total) - compet;
    if (total == 0) return;
    if (tid == 0) *shr_scalar = atomic_add(glb_cand_count + q, (u32)total);
    barrier(CLK_LOCAL_MEM_FENCE);
    const u32 base = *shr_scalar;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (compet > 0) {
        const int ptr = (int)tid * THREAD_SIZE;
        for (int i = 0; i < THREAD_SIZE; ++i) {
            if (sc[i] > 0.f && sc[i] >= t) {
                shr_scores[prefix] = sc[i];
                shr_cdids[prefix] = (u16)(ptr + i);
                ++prefix;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const u32 did_offset = (u32)block_idx * BLOCK_SIZE;
    for (u32 i = tid; i < (u32)total; i += NUM_THREADS) {
        cand_scores[base + i] = shr_scores[i];
        cand_dids[base + i] = (u32)shr_cdids[i] + did_offset;
    }
}
#endif  // SCAN_OK

// =====================================================================================================================
// algorithm='bm' (unit order, as flash_retr/cuda/kernels.cu)
#ifdef FR_BOUNDS_PASS
// bm phase 1 over the block-max index (a second program, compiled with that index's tile, chunk size and skip groups:
// BLOCK_SIZE = the chunk, FR_TILE = its tile, SKIP_G its skip_g; its tiles holding this retriever's blocks, tile
// offsets and run lookup rebased to them): one work-group per (chunk, query) accumulates the chunk's blocks' bounds
// like scan accumulates scores (the "documents" are bm's blocks), then writes them as their units' entries in group
// order: groups of 32 consecutive blocks, each group's largest bound moved to its first slot, a unit's groups ranked
// by that largest, descending (ties by group index), and written one after another. Every window of 32 entries then
// holds a group's start, so the traversal may stop a unit at the first window with no entry above the threshold.
// Work-group x reads chunk x + p1_c0 of the tiles; this retriever's block of its position i is x * BLOCK_SIZE + i -
// p1_shift (p1_c0 / p1_shift: the retriever's first block, tile ranges; else 0 / 0). Blocks outside the retriever's
// range are not written: those before it fill whole units (the host keeps units that divide p1_shift), a group across
// its end is short.
#if BLOCK_SIZE % BM_UNIT || BM_UNIT % 32
#error "bm phase 1 needs chunks of whole units and units of whole 32-block groups"
#endif
#define P1_NG (BLOCK_SIZE / 32)   // groups per chunk
#define P1_G (BM_UNIT / 32)       // groups per unit
__kernel __attribute__((reqd_work_group_size(NUM_THREADS, 1, 1))) void fr_bm_p1(
    __global const float* glb_query, const int batch_size, __global const float* glb_tok_max, TILED_PARAMS,
    __global float* glb_ub_range, __global u64* glb_ent, const int num_blocks, const int p1_c0, const int p1_shift)
{
    __local float shr_scores[BLOCK_SIZE];
    __local u64 shr_pptr[BM_MAXT];
    __local short shr_prem[BM_MAXT];
    __local float shr_w[BM_MAXT];
    __local float shr_red[NUM_THREADS];
    __local float shr_gk[P1_NG];    // each group's largest bound
    __local int shr_gl[P1_NG];      //   its position in the group
    __local int shr_gpos[P1_NG];    //   and the group's first entry in its unit
    const uint tid = get_local_id(0);
    const int q = (int)get_group_id(1);
    const u32 chunk = (u32)get_group_id(0) + (u32)p1_c0;
    __global const float* ids; __global const float* ws; int nqt;
    bm_query(glb_query, batch_size, q, &ids, &ws, &nqt);
    if (tid == 0 && get_group_id(0) == 0) glb_ub_range[q] = query_range(ids, ws, nqt, glb_tok_max);
    float any = 0.f;
    for (int t = (int)tid; t < nqt; t += NUM_THREADS) {
        u64 p; float mx; int dense;
        const int n = tiled_run(TILED_ARGS, QTOK(ids[t]), chunk, &p, &mx, &dense);
        shr_pptr[t] = p;
        shr_prem[t] = (short)(dense ? -n : n);
        // a dense run's codes are in units of its scale / 255; the scale is the run's first word (p is the chunk's
        // first word of it: SK_DENSE0 + the chunk's offset past the run's start)
        shr_w[t] = dense ? ws[t] * as_float(t_post[p - (u64)SK_DENSE0 - (u64)(chunk % (u32)TILE_BLOCKS) * (u64)(BLOCK_SIZE / (int)P1_EPW)]) * P1_U8_SCALE : ws[t];
        any += n > 0 ? 1.f : 0.f;
    }
    any = wg_sum(any, tid, shr_red);
    __global u64* ent = glb_ent + (u64)q * num_blocks;
    const int b0 = (int)get_group_id(0) * BLOCK_SIZE - p1_shift;   // this retriever's block of the chunk's first
    if (any <= 0.f) {   // no query term in this chunk: its blocks' bounds are 0, in any order
        for (int i = (int)tid; i < BLOCK_SIZE; i += NUM_THREADS) {
            const int b = b0 + i;
            if (b >= 0 && b < num_blocks) ent[b] = (u64)(u32)b;
        }
        return;
    }
    for (int i = (int)tid; i < BLOCK_SIZE; i += NUM_THREADS) shr_scores[i] = 0.f;
    barrier(CLK_LOCAL_MEM_FENCE);
    accumulate(nqt, shr_pptr, shr_prem, shr_w, t_post, (volatile __local u32*)shr_scores, 0.f, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int g = (int)tid; g < P1_NG; g += NUM_THREADS) {
        float mx = 0.f;
        int L = 0;
        for (int l = 0; l < 32; ++l) {
            const int b = b0 + 32 * g + l;
            const float v = (b >= 0 && b < num_blocks) ? shr_scores[32 * g + l] : 0.f;
            if (v > mx) { mx = v; L = l; }
        }
        shr_gk[g] = mx; shr_gl[g] = L;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int g = (int)tid; g < P1_NG; g += NUM_THREADS) {
        const int base = g & ~(P1_G - 1);
        const float x = shr_gk[g];
        int off = 0;
        for (int h = base; h < base + P1_G; ++h) {
            const float y = shr_gk[h];
            if ((y > x || (y == x && h < g)) && b0 + 32 * h >= 0) off += max(0, min(32, num_blocks - (b0 + 32 * h)));
        }
        shr_gpos[g] = off;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = (int)tid; i < BLOCK_SIZE; i += NUM_THREADS) {
        if (b0 + i < 0 || b0 + i >= num_blocks) continue;
        const int g = i >> 5, l = i & 31, L = shr_gl[g];
        const int src = (i & ~31) + (l == 0 ? L : (l == L ? 0 : l));   // the group's largest and its first trade places
        ent[b0 + (g & ~(P1_G - 1)) * 32 + shr_gpos[g] + l] = ((u64)as_uint(shr_scores[src]) << 32) | (u64)(u32)(b0 + src);
    }
}

#elif BLOCK_SIZE == 64   // bm's blocks are the skip encoding's 64-document buckets (the host checks)
#if BM_UNIT > 1024 || BM_UNIT % BM_GROUP || TILE_BLOCKS % BM_UNIT || BM_GROUP > 255 || NUM_THREADS > BM_USORT_BINS
#error "bm needs units of whole claims that divide a tile, at most 1024 blocks, and claims of at most 255 blocks"
#endif

// grid (B): the query's units with a bound > 0 by their largest block bound (the first of the unit's entries in phase
// 1's group order), descending: a counting sort over BM_USORT_BINS bins of the bound relative to the query's largest,
// any order within a bin. The order is only the traversal's schedule (each of its work-groups checks its own unit's
// bound against the live threshold), so bins are enough. glb_order[q][r] = (bound bits << 32) | unit, glb_nranks[q]
// = the units ranked.
__kernel __attribute__((reqd_work_group_size(NUM_THREADS, 1, 1))) void fr_bm_usort(
    __global const u64* glb_ent, const int num_blocks, const int nunits, __global u64* glb_order, __global u32* glb_nranks)
{
    __local u32 shr_hist[BM_USORT_BINS];
    __local int shr_scan[NUM_THREADS];
    __local u32 shr_max;
    const uint tid = get_local_id(0);
    const int q = (int)get_group_id(0);
    __global const u64* ent = glb_ent + (u64)q * num_blocks;
    for (uint i = tid; i < BM_USORT_BINS; i += NUM_THREADS) shr_hist[i] = 0u;
    if (tid == 0) shr_max = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    u32 mx = 0u;   // non-negative floats order as their bits
    for (int i = (int)tid; i < nunits; i += NUM_THREADS) mx = max(mx, (u32)(ent[(u64)i * BM_UNIT] >> 32));
    if (mx) atomic_max((volatile __local u32*)&shr_max, mx);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float smax = as_float(shr_max);
    const float sc = smax > 0.f ? (float)BM_USORT_BINS / smax : 0.f;
    for (int i = (int)tid; i < nunits; i += NUM_THREADS) {
        const float v = as_float((u32)(ent[(u64)i * BM_UNIT] >> 32));
        if (v > 0.f)   // the largest in bin 0
            atomic_inc((volatile __local u32*)shr_hist + (BM_USORT_BINS - 1 - min((int)(v * sc), BM_USORT_BINS - 1)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#define US_PER (BM_USORT_BINS / NUM_THREADS)
    u32 c[US_PER];
    int s = 0;
    for (int j = 0; j < US_PER; ++j) { c[j] = shr_hist[tid * US_PER + j]; s += (int)c[j]; }
    int total;
    u32 base = (u32)(wg_scan_incl(s, tid, shr_scan, &total) - s);
    for (int j = 0; j < US_PER; ++j) { shr_hist[tid * US_PER + j] = base; base += c[j]; }
    if (tid == 0) glb_nranks[q] = (u32)total;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = (int)tid; i < nunits; i += NUM_THREADS) {
        const u32 bits = (u32)(ent[(u64)i * BM_UNIT] >> 32);
        const float v = as_float(bits);
        if (v > 0.f) {
            const int d = BM_USORT_BINS - 1 - min((int)(v * sc), BM_USORT_BINS - 1);
            glb_order[(u64)q * nunits + atomic_inc((volatile __local u32*)shr_hist + d)] = ((u64)bits << 32) | (u64)(u32)i;
        }
    }
}

// any claimed block at unit positions [a, b)? (bits: the claim's blocks, one bit per block of the unit)
inline int bm_claimed(__local const u32* bits, u32 a, u32 b) {
    while (a < b) {
        const u32 wi = a >> 5, hi = min(b, (wi + 1u) << 5);
        u32 m = bits[wi] >> (a & 31u);
        if (hi - a < 32u) m &= (1u << (hi - a)) - 1u;
        if (m) return 1;
        a = hi;
    }
    return 0;
}

// grid (B, units): one work-group per (query, rank of the query's units), best units first. A work-group whose unit
// cannot beat the query's live threshold exits at once; otherwise it walks the unit's entries (in phase 1's group
// order) with a cursor, claiming the next BM_GROUP entries whose bound can beat the threshold, until a window of 32
// entries holds none (it holds a group's start, the largest of everything left). A claim's blocks are scored exactly:
// one item per (block, query term), a dense run's block, or the whole skip group when no claimed block before this one
// shares it (a bare run: its tile), whose postings are routed to their blocks' slots; the competitive documents go to
// the global score histogram, the threshold is raised and the candidates are compacted.
__kernel __attribute__((reqd_work_group_size(NUM_THREADS, 1, 1))) void fr_bm_traverse(
    __global const float* glb_query, const int batch_size, TILED_PARAMS, const int num_blocks,
    __global const u64* glb_ent, __global const u64* glb_order, const int nunits, __global const u32* glb_nranks,
    volatile __global u32* glb_threshold, __global const float* glb_ub_range,
    volatile __global u32* glb_hist, __global float* glb_cand_scores, __global u32* glb_cand_dids,
    volatile __global u32* glb_cand_count, const int num_results, const int cand_stride, volatile __global u32* glb_visited,
    __global const u32* glb_deleted, const int has_deleted)   // soft deletes (as fr_scan_traverse)
{
    __local u32 shr_sc[BM_DOCS];
    __local u32 shr_blk[BM_GROUP];
    __local u32 shr_oh[HIST_SIZE];
    __local u32 shr_ta[BM_MAXT];      // each query term's run in the unit's tile: its first word in the tile (a run with
                                      //   a skiplist: the skiplist's, in the tile's skip words; its header holds the run's)
    __local u16 shr_tw[BM_MAXT];      //   and its words (at most FR_TILE / 2)
    __local float shr_w[BM_MAXT];
    __local uchar shr_map[BM_UNIT];   // the claim's slot + 1 of each block of the unit (0: not claimed)
    __local u32 shr_bits[BM_UNIT / 32];
    __local int shr_scan[NUM_THREADS];
    __local int shr_tscr[NUM_COARSE + 2];
    __local int shr_u, shr_cur, shr_ncur, shr_any;
    __local u32 shr_nb, shr_cbase, shr_wmask;
    __local float shr_t;
    const uint tid = get_local_id(0);
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const int q = (int)get_group_id(0);
    if (tid == 0) {
        const u32 r = (u32)get_group_id(1);
        int cu = -1;
        if (r < glb_nranks[q]) {
            const u64 o = glb_order[(u64)q * nunits + r];
            if (as_float((u32)(o >> 32)) * BM_SLACK > as_float(load_atomic(glb_threshold + q))) cu = (int)(u32)o;
        }
        shr_u = cu; shr_cur = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (shr_u < 0) return;
    // the unit lies in one tile, so the query's runs in it (start in the tile, words) are found once
    const u32 ub0 = (u32)shr_u * (u32)BM_UNIT;
    const int un = min((int)BM_UNIT, num_blocks - (int)ub0);
    const u32 tile = ub0 / TILE_BLOCKS, tb0 = tile * TILE_BLOCKS;
    const u64 tbase = t_tile_ptr[tile];
    __global const u32* sbase = t_skip + t_skip_ptr[tile];
    __global const float* ids; __global const float* ws; int nqt;
    bm_query(glb_query, batch_size, q, &ids, &ws, &nqt);
    for (int i = (int)tid; i < nqt; i += NUM_THREADS) {
        const u64 r = (u64)tile * (u64)SKIP_NT1 + QTOK(ids[i]);
        const u32 a = t_tok_off[r], wd = t_tok_off[r + 1] - a, so = t_skip_off[r];   // (loaded together)
        shr_ta[i] = sk_klog(wd) != SK_BARE ? so : a; shr_tw[i] = (u16)wd; shr_w[i] = ws[i];
    }
    const float range = glb_ub_range[q];
    __global const u64* ent = glb_ent + (u64)q * num_blocks + ub0;
    volatile __global u32* hist = glb_hist + (u64)q * HIST_SIZE;
    barrier(CLK_LOCAL_MEM_FENCE);
    while (true) {
        // ---- one claim: the next (up to) BM_GROUP entries from the cursor whose bound can beat the live threshold,
        // read NUM_THREADS at once (one per work-item, a window of 32 per warp), in order; nothing at or past the
        // first window with none is taken
        if (tid == 0) { shr_t = as_float(load_atomic(glb_threshold + q)); shr_nb = 0u; shr_wmask = 0u; shr_any = 0; }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float t0 = shr_t;
        const int cur = shr_cur;
        if (cur >= un) break;
        const int pos = cur + (int)tid;
        u32 blk = 0u;
        int ok = 0;
        if (pos < un) {
            const u64 x = ent[pos];
            ok = as_float((u32)(x >> 32)) * BM_SLACK > t0 ? 1 : 0;
            blk = (u32)x;
        }
        if (ok) atomic_or((volatile __local u32*)&shr_wmask, 1u << warp);
        int total;
        const int rank = wg_scan_incl(ok, tid, shr_scan, &total) - ok;
        const int nw = min((int)NUM_WARPS, (un - cur + 31) >> 5);            // windows with entries
        const u32 none = (nw >= 32 ? 0xffffffffu : (1u << nw) - 1u) & ~shr_wmask;
        const int z = none ? 31 - (int)clz(none & (0u - none)) : 32;         // first window with none (32: none)
        if (tid == 0) shr_ncur = (z < 32 || cur + NUM_THREADS >= un) ? un : cur + NUM_THREADS;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ok && (int)warp < z && rank < BM_GROUP) {
            shr_blk[rank] = blk;
            atomic_inc((volatile __local u32*)&shr_nb);
            if (rank == BM_GROUP - 1) shr_ncur = pos + 1;   // a full claim: the next one starts after its last
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nb = (int)shr_nb;
        if (nb == 0) break;   // the unit is spent
        if (tid == 0) { shr_cur = shr_ncur; atomic_add(glb_visited + q, (u32)nb); }
        const int ndocs = nb * BLOCK_SIZE;
        for (int i = (int)tid; i < ndocs; i += NUM_THREADS) shr_sc[i] = 0u;
        for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) shr_oh[i] = 0u;
        for (uint i = tid; i < BM_UNIT; i += NUM_THREADS) shr_map[i] = (uchar)0;
        for (uint i = tid; i < BM_UNIT / 32; i += NUM_THREADS) shr_bits[i] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int sl = (int)tid; sl < nb; sl += NUM_THREADS) {
            const u32 x = shr_blk[sl] - ub0;
            shr_map[x] = (uchar)(sl + 1);
            atomic_or((volatile __local u32*)shr_bits + (x >> 5), 1u << (x & 31u));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // ---- score: one item per (block, term), its words over the 32 lanes of a warp
        const int items = nb * nqt;
        for (int it = (int)warp; it < items; it += NUM_WARPS) {
            const int slot = it / nqt, ti = it - slot * nqt;
            const u32 gb = shr_blk[slot], lb = gb - tb0, wd = (u32)shr_tw[ti];
            const u64 base = tbase + (u64)shr_ta[ti];
            u64 p = 0;
            int n = 0, dense = 0;
            if (wd == (u32)SK_DENSEW) {
                dense = 1; p = base + (u64)lb * 32u; n = 32;
            } else if (wd) {
                const u32 kl = sk_klog(wd);
                const u32 g_lo = kl == SK_BARE ? tb0 : tb0 + ((lb >> kl) << kl);   // the group's first block
                if (!bm_claimed(shr_bits, g_lo > ub0 ? g_lo - ub0 : 0u, gb - ub0)) {
                    if (kl == SK_BARE) {
                        p = base; n = (int)wd;
                    } else {
                        // the skiplist: its header (the run's start in the tile) and the group's two entries
                        __global const u32* hs = sbase + shr_ta[ti];
                        __global const u16* e = (__global const u16*)(hs + 1);
                        const u32 jg = lb >> kl;
                        const u32 e0 = sk_entry(e, jg, kl, wd), e1 = sk_entry(e, jg + 1u, kl, wd);
                        p = tbase + (u64)hs[0] + e0; n = (int)(e1 - e0);
                    }
                }
            }
            const float w = shr_w[ti];
            volatile __local u32* sc = (volatile __local u32*)shr_sc + slot * BLOCK_SIZE;
            // each work-item loads two adjacent words as one 8-byte pair, from the even word at or before the item's
            // first; a pair's word before the item's first or past its last is dropped
            const int off = (int)(p & 1ul), np = n > 0 ? (off + n + 1) >> 1 : 0;
            const size_t pp = (size_t)(p >> 1);
            for (int j = (int)lane; j < np; j += 32) {
                const uint2 x2 = vload2(pp + (size_t)j, t_post);
                for (int h = 0; h < 2; ++h) {
                    const int i = 2 * j - off + h;
                    const u32 x = h ? x2.y : x2.x;
                    if (i < 0 || i >= n) continue;
                    if (dense) {
                        if (x & 0xffffu) ADD_SCORE(sc + 2 * i, h2f(x) * w);
                        if (x >> 16) ADD_SCORE(sc + 2 * i + 1, h2f(x >> 16) * w);
                    } else {
                        // a group's posting: to its block's slot, if that block is in the claim
                        const u32 doc = x & (u32)(FR_TILE - 1), gi = tb0 + (doc >> 6) - ub0;
                        if (gi < (u32)BM_UNIT) {
                            const u32 sl = (u32)shr_map[gi];
                            if (sl) ADD_SCORE((volatile __local u32*)shr_sc + (sl - 1u) * BLOCK_SIZE + (doc & 63u), h2f(x >> 16) * w);
                        }
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (has_deleted) {   // soft deletes: a deleted document never enters the histogram or the candidates
            for (int i = (int)tid; i < ndocs; i += NUM_THREADS) {
                const u32 d = shr_blk[i / BLOCK_SIZE] * BLOCK_SIZE + (u32)(i % BLOCK_SIZE);
                if ((glb_deleted[d >> 5] >> (d & 31u)) & 1u) shr_sc[i] = 0u;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        // ---- local histogram of the competitive scores -> global histogram -> threshold
#define BM_SCORE(i) as_float(shr_sc[i])
        const float inv_width = (float)NUM_FINE / range;
        int compet = 0;
        for (int i = (int)tid; i < ndocs; i += NUM_THREADS) {
            const float s = BM_SCORE(i);
            if (s > 0.f && s >= t0) {
                const int f = min((int)(s * inv_width), NUM_FINE - 1);
                atomic_inc((volatile __local u32*)shr_oh + f);
                atomic_inc((volatile __local u32*)shr_oh + NUM_FINE + (f / FINE_PER_COARSE));
                ++compet;
            }
        }
        if (compet) shr_any = 1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!shr_any) { barrier(CLK_LOCAL_MEM_FENCE); continue; }
        for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) {
            const u32 v = shr_oh[i];
            if (v) atomic_add(hist + i, v);
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        const float t_new = hist_threshold(hist, range, num_results, tid, shr_tscr);
        if (tid == 0) {
            if (t_new > t0) atomic_max(glb_threshold + q, as_uint(t_new));   // non-negative floats order as uints
            shr_t = fmax(t_new, t0);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float t = shr_t;
        // ---- compact the competitive scores into the query's candidate buffer
        compet = 0;
        for (int i = (int)tid; i < ndocs; i += NUM_THREADS) {
            const float s = BM_SCORE(i);
            compet += (s > 0.f && s >= t) ? 1 : 0;
        }
        int prefix = wg_scan_incl(compet, tid, shr_scan, &total) - compet;
        if (total > 0) {
            if (tid == 0) shr_cbase = atomic_add(glb_cand_count + q, (u32)total);
            barrier(CLK_LOCAL_MEM_FENCE);
            const u32 base = shr_cbase;
            __global float* cs = glb_cand_scores + (u64)q * cand_stride;
            __global u32* cd = glb_cand_dids + (u64)q * cand_stride;
            for (int i = (int)tid; i < ndocs; i += NUM_THREADS) {
                const float s = BM_SCORE(i);
                if (s > 0.f && s >= t) {
                    cs[base + prefix] = s;
                    cd[base + prefix] = shr_blk[i / BLOCK_SIZE] * BLOCK_SIZE + (u32)(i % BLOCK_SIZE);
                    ++prefix;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
#endif  // algorithm='bm'

// =====================================================================================================================
// Exhaustive results (scan, num_results=-1): LSD radix sort of (score desc, doc id asc) per query on the device, 4-bit
// digits of the key (0x7FFFFFFF - score bits) << 32 | doc id; each pass a counting sort (per-tile digit
// histograms -> exclusive prefix -> scatter) with a stable scatter. Same kernels as in flash_retr/cuda/kernels.cu, with
// work-groups of RS_NT work-items (the scatter's (digit, work-item) table must fit the local memory).
#define RS_DIGITS 16
#define RS_TILE 4096
#define RS_NT (NUM_THREADS < 256 ? NUM_THREADS : 256)
#define RS_PER (RS_TILE / RS_NT)

// Whole work-group (RS_NT work-items): exclusive prefix sum and total; scr holds RS_NT values.
inline u32 rs_scan_excl(u32 v, uint tid, __local u32* scr, u32* total) {
    scr[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint o = 1; o < RS_NT; o <<= 1) {
        const u32 a = tid >= o ? scr[tid - o] : 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        scr[tid] += a;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const u32 r = scr[tid] - v;
    *total = scr[RS_NT - 1];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

__kernel __attribute__((reqd_work_group_size(RS_NT, 1, 1))) void fr_rs_keys(
    __global const float* glb_cand_scores, __global const u32* glb_cand_dids, __global const u32* glb_cand_count,
    const int cand_stride, __global u64* glb_keys)
{
    const int q = (int)get_group_id(1);
    const u32 n = glb_cand_count[q];
    const u64 base = (u64)q * cand_stride;
    for (u32 i = (u32)get_global_id(0); i < n; i += (u32)get_global_size(0))
        glb_keys[base + i] = ((u64)(0x7FFFFFFFu - as_uint(glb_cand_scores[base + i])) << 32) | (u64)glb_cand_dids[base + i];
}

__kernel __attribute__((reqd_work_group_size(RS_NT, 1, 1))) void fr_rs_hist(
    __global const u64* glb_keys, __global const u32* glb_cand_count, const int cand_stride, const int ntiles,
    const int shift, __global u32* glb_tile_hist)
{
    __local u32 h[RS_DIGITS];
    const uint tid = get_local_id(0);
    const int tile = (int)get_group_id(0), q = (int)get_group_id(1);
    const u32 n = glb_cand_count[q];
    if (tid < RS_DIGITS) h[tid] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    __global const u64* keys = glb_keys + (u64)q * cand_stride;
    const u32 t0 = (u32)tile * RS_TILE;
    for (int j = 0; j < RS_PER; ++j) {
        const u32 i = t0 + tid + (u32)(j * RS_NT);
        if (i < n) atomic_inc((volatile __local u32*)h + (u32)((keys[i] >> shift) & (RS_DIGITS - 1)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < RS_DIGITS) glb_tile_hist[((u64)q * RS_DIGITS + tid) * ntiles + tile] = h[tid];
}

__kernel __attribute__((reqd_work_group_size(RS_NT, 1, 1))) void fr_rs_scan(__global u32* glb_tile_hist, const int ntiles)
{
    __local u32 scr[RS_NT];
    const uint tid = get_local_id(0);
    const int q = (int)get_group_id(0);
    const int total = RS_DIGITS * ntiles;
    const int per = (total + RS_NT - 1) / RS_NT;
    __global u32* h = glb_tile_hist + (u64)q * total;
    const int lo = (int)tid * per, hi = min(total, lo + per);
    u32 s = 0;
    for (int i = lo; i < hi; ++i) s += h[i];
    u32 all;
    u32 run = rs_scan_excl(s, tid, scr, &all);
    for (int i = lo; i < hi; ++i) { const u32 v = h[i]; h[i] = run; run += v; }
}

__kernel __attribute__((reqd_work_group_size(RS_NT, 1, 1))) void fr_rs_scatter(
    __global const u64* glb_in, __global u64* glb_out, __global const u32* glb_cand_count, const int cand_stride,
    const int ntiles, const int shift, __global const u32* glb_tile_off)
{
    __local u32 c[RS_DIGITS * RS_NT];   // (digit, work-item) counts -> exclusive prefix -> next write position
    __local u32 scr[RS_NT];
    __local u32 shr_dstart[RS_DIGITS];
    const uint tid = get_local_id(0);
    const int tile = (int)get_group_id(0), q = (int)get_group_id(1);
    const u32 n = glb_cand_count[q];
    __global const u64* in = glb_in + (u64)q * cand_stride;
    __global u64* out = glb_out + (u64)q * cand_stride;
    const u32 i0 = (u32)tile * RS_TILE + tid * RS_PER;   // work-item t owns RS_PER consecutive keys
    for (int d = 0; d < RS_DIGITS; ++d) c[d * RS_NT + tid] = 0u;
    for (int j = 0; j < RS_PER; ++j)
        if (i0 + j < n) ++c[(u32)((in[i0 + j] >> shift) & (RS_DIGITS - 1)) * RS_NT + tid];
    barrier(CLK_LOCAL_MEM_FENCE);
    u32 v[RS_DIGITS];
    u32 s = 0;
    for (int j = 0; j < RS_DIGITS; ++j) { v[j] = c[tid * RS_DIGITS + j]; s += v[j]; }
    u32 all;
    u32 run = rs_scan_excl(s, tid, scr, &all);
    for (int j = 0; j < RS_DIGITS; ++j) { c[tid * RS_DIGITS + j] = run; run += v[j]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < RS_DIGITS) shr_dstart[tid] = c[tid * RS_NT];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = 0; d < RS_DIGITS; ++d)
        c[d * RS_NT + tid] += glb_tile_off[((u64)q * RS_DIGITS + d) * ntiles + tile] - shr_dstart[d];
    for (int j = 0; j < RS_PER; ++j) {
        if (i0 + j < n) {
            const u64 k = in[i0 + j];
            out[c[(u32)((k >> shift) & (RS_DIGITS - 1)) * RS_NT + tid]++] = k;
        }
    }
}

__kernel __attribute__((reqd_work_group_size(RS_NT, 1, 1))) void fr_rs_unpack(
    __global const u64* glb_keys, __global const u32* glb_cand_count, const int cand_stride, __global float* glb_cand_scores,
    __global u32* glb_cand_dids)
{
    const int q = (int)get_group_id(1);
    const u32 n = glb_cand_count[q];
    const u64 base = (u64)q * cand_stride;
    for (u32 i = (u32)get_global_id(0); i < n; i += (u32)get_global_size(0)) {
        const u64 key = glb_keys[base + i];
        glb_cand_scores[base + i] = as_float(0x7FFFFFFFu - (u32)(key >> 32));
        glb_cand_dids[base + i] = (u32)key;
    }
}

// Work-group-wide bitonic sort of keys[:n] descending (u16 positions permuted alongside); n a power of two.
inline void bitonic_sort_desc(__local float* keys, __local u16* vals, int n, uint tid) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j >= 1; j >>= 1) {
            for (int i = (int)tid; i < n; i += NUM_THREADS) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = (i & k) == 0;
                    const float a = keys[i], b = keys[ixj];
                    if ((desc && a < b) || (!desc && a > b)) {
                        keys[i] = b; keys[ixj] = a;
                        const u16 tv = vals[i]; vals[i] = vals[ixj]; vals[ixj] = tv;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}

__kernel __attribute__((reqd_work_group_size(NUM_THREADS, 1, 1))) void fr_select_topk(
    __global const float* glb_cand_scores,
    __global const u32* glb_cand_dids,
    __global u32* glb_cand_count,
    volatile __global u32* glb_hist,
    __global u32* glb_threshold,
    __global const float* glb_ub_range,
    __global u32* glb_out,
    __global u32* glb_sel_dids,                // [B][SORT_CAPACITY] scratch for the surviving candidates' doc ids
    const int num_results,
    const int cand_stride,
    __local ulong* smem_aligned)   // ulong: 8-byte aligned (NVIDIA faults on u32 / u64 accesses through a uchar argument)
{
    __local uchar* smem = (__local uchar*)smem_aligned;
    __local float* shr_keys = (__local float*)(smem + SEL_KEYS);
    __local u16* shr_pos = (__local u16*)(smem + SEL_POS);
    volatile __local u32* shr_scalar = (volatile __local u32*)(smem + SEL_SCALAR);
    __local int* shr_tscr = (__local int*)(smem + SEL_TSCR);
    const uint tid = get_local_id(0);
    const int q = (int)get_group_id(0);
    const int k = num_results;
    __global const float* cand_scores = glb_cand_scores + (u64)q * cand_stride;
    __global const u32* cand_dids = glb_cand_dids + (u64)q * cand_stride;
    volatile __global u32* hist = glb_hist + (u64)q * HIST_SIZE;
    __global u32* sel = glb_sel_dids + (u64)q * SORT_CAPACITY;
    const u64 out_base = (u64)q * (2 * k + 1);
    const int n = (int)glb_cand_count[q];
    const float ub_range = glb_ub_range[q];
    if (tid == 0) { shr_scalar[0] = 0u; shr_scalar[1] = 0u; }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float t = hist_threshold(hist, ub_range, k, tid, shr_tscr);
    int m = 0;
    for (int i = (int)tid; i < n; i += NUM_THREADS) if (cand_scores[i] >= t) ++m;
    if (m) atomic_add(shr_scalar, (u32)m);
    barrier(CLK_LOCAL_MEM_FENCE);
    const int m_total = (int)shr_scalar[0];
    if (m_total <= SORT_CAPACITY) {
        for (int i = (int)tid; i < n; i += NUM_THREADS) {
            const float s = cand_scores[i];
            if (s >= t) {
                const u32 j = atomic_inc(shr_scalar + 1);
                shr_keys[j] = s;
                shr_pos[j] = (u16)j;
                sel[j] = cand_dids[i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        int npow = 1;
        while (npow < m_total) npow <<= 1;
        for (int i = (int)tid + m_total; i < npow; i += NUM_THREADS) {
            shr_keys[i] = -INFINITY;
            shr_pos[i] = 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m_total > 1) bitonic_sort_desc(shr_keys, shr_pos, npow, tid);
        const int out_n = min(m_total, k);
        for (int i = (int)tid; i < out_n; i += NUM_THREADS) {
            glb_out[out_base + i] = as_uint(shr_keys[i]);
            glb_out[out_base + k + i] = sel[shr_pos[i]];
        }
        if (tid == 0) glb_out[out_base + 2 * k] = (u32)out_n;
    } else if (tid == 0) {
        glb_out[out_base + 2 * k] = (u32)(-n);
    }
    // reset the per-query state for the next launch
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) hist[i] = 0u;
    if (tid == 0) {
        glb_threshold[q] = 0u;
        glb_cand_count[q] = 0u;
    }
}
