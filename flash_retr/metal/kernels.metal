// Metal implementation of flash-retr (retriever(implementation='metal')): a port of flash_retr/opencl/kernels.cl to the Metal
// Shading Language for Apple GPUs, the same algorithms on the same skip-encoded index (see kernels.cl for the
// algorithms and flash_retr/tiled.py, flash_retr/skip.py for the index). Compiled at first use by flash_retr/metal/__init__.py from source
// with the preprocessor macros BLOCK_SIZE, NUM_THREADS, FR_TILE, SKIP_G, SKIP_NT1 (bm: BM_DOCS, BM_UNIT), fast
// math off; bm's phase 1 (fr_bm_p1) as a second library over the block-max index (FR_BOUNDS_PASS; tiled.block_max_index:
// block.*, the document format over blocks, read like the document index).
//
// Differences from the OpenCL source:
//  * every kernel takes its buffers at fixed slots (BUF_* below, shared by all kernels so that one binding per batch
//    serves every dispatch of the batch's command buffer) and its scalars in one Params struct at slot 0;
//  * local memory is declared statically in the kernels (the sizes are compile-time constants);
//  * atomics are MSL's relaxed atomics on reinterpreted u32 words; threadgroup float adds stay compare-and-swap loops
//    (Apple GPUs have float atomics on device memory only), device float adds use atomic_float;
//  * work-group sums and scans use SIMD-group reductions (simd_sum / simd_prefix_inclusive_sum, 32 lanes on Apple
//    GPUs) combined over the SIMD groups in fixed order: still the same float in every work-group of a query.

#include <metal_stdlib>
using namespace metal;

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
#define SCAN_OK (NUM_THREADS <= BLOCK_SIZE)
#define THREAD_SIZE (BLOCK_SIZE / NUM_THREADS)
// threadgroup-memory layout (bytes) of fr_scan_traverse; SMEM_BYTES must match smem_bytes() in flash_retr/metal/__init__.py
#define SMEM_SB (4 * BLOCK_SIZE)
#define SMEM_PPTR (SMEM_SB)                // 1024 u64 posting pointers
#define SMEM_PREM (SMEM_SB + 8192)         // 1024 i16 remaining postings
#define SMEM_W (SMEM_SB + 10240)           // 1024 f32 query weights; phase 2: threshold-search scratch
#define SMEM_T (SMEM_SB + 14336)           // threshold, ub_block, ub_range, scalar
#define SMEM_HIST (SMEM_SB + 1024)         // phase 2, overlays the dead posting pointers
#define SMEM_CDIDS (SMEM_SB)               // phase 3, u16 candidate positions
#define SMEM_BYTES (SMEM_SB + 14464 > SMEM_SB + 2 * BLOCK_SIZE ? SMEM_SB + 14464 : SMEM_SB + 2 * BLOCK_SIZE)
#define SEL_KEYS 0
#define SEL_POS (4 * SORT_CAPACITY)
#define SEL_SCALAR (6 * SORT_CAPACITY)
#define SEL_TSCR (6 * SORT_CAPACITY + 8)
#define SEL_SMEM_BYTES (6 * SORT_CAPACITY + 8 + 4 * (NUM_COARSE + 2))
#ifndef BM_DOCS
#define BM_DOCS 4096
#endif
#define BM_GROUP (BM_DOCS / BLOCK_SIZE)   // blocks per claim
#define BM_MAXT 256
#define BM_SLACK 1.0001f
#ifndef BM_UNIT
#define BM_UNIT 512              // blocks per unit (the host passes it: BM_UNIT in flash_retr/consts.py)
#endif
#define BM_USORT_BINS 1024       // fr_bm_usort: a counting sort of the units over this many bound bins

typedef ushort u16;
typedef uint u32;
typedef ulong u64;

#ifndef FR_TILE
#error "compile with FR_TILE=<documents per tile>"
#endif
#define TILE_BLOCKS (FR_TILE / BLOCK_SIZE)
#define BMASK ((u32)BLOCK_SIZE - 1u)

// ---- argument slots (must match SLOTS in flash_retr/metal/__init__.py) ----------------------------------------------------
struct Params {
    int batch_size;
    int num_results;
    int num_blocks;
    int cand_stride;
    int num_tiles;
    int has_deleted;
    int nunits;        // bm: units per query
    int ntiles;        // radix sort: tiles per query
    int shift;         // radix sort: digit shift of this pass
    int p1_c0;         // bm phase 1 (FR_BOUNDS_PASS): this retriever's first chunk of the block-max index's tiles bound
    int p1_tiles;      //   those tiles' count
    int p1_shift;      //   this retriever's first block within its first chunk (tile ranges)
};
#define BUF_PARAMS 0
#define BUF_QUERY 1
#define BUF_TILE_PTR 2
#define BUF_TOK_OFF 3
#define BUF_TB 4
#define BUF_SKIP_PTR 5     // the document index's skiplists: each tile's first skip word,
#define BUF_SKIP_OFF 6     //   each (tile, token)'s skiplist start in its tile (skip.skip_offsets),
#define BUF_SKIP 7         //   the skiplists (a header word: the run's start in its tile, then the u16 entries)
// slots 8-9: unused
#define BUF_POST 10
#define BUF_TOK_MAX 11
#define BUF_THRESHOLD 12
#define BUF_UB_RANGE 13
#define BUF_HIST 14
#define BUF_CAND_SCORES 15
#define BUF_CAND_DIDS 16
#define BUF_CAND_COUNT 17
#define BUF_BLOCKS 18
#define BUF_DELETED 19
#define BUF_OUT 20
#define BUF_SEL 21
#define BUF_ENT 22         // bm: block entries per unit   radix sort: keys in
#define BUF_RS_OUT 23      //                              radix sort: keys out
#define BUF_NRANKS 24      // bm: ranked units per query   radix sort: per-tile digit histograms
#define BUF_ORDER 25       // bm: the units' order
#define BUF_RS_IN BUF_ENT
#define BUF_RS_HIST BUF_NRANKS

#define P_PARAMS constant Params& prm [[buffer(BUF_PARAMS)]]
// the index's arrays: tile_ptr, tok_off (skip.tok_offsets) and t_tb (the runs, bound at BUF_POST too), and the
// document index's skiplists (skip_ptr, skip_off, skip); fr_bm_p1 gets the block-max index's at the first three slots
// (it keeps its skiplists inline)
#ifdef FR_BOUNDS_PASS
#define TILED_PARAMS device const u64* t_tile_ptr [[buffer(BUF_TILE_PTR)]], device const u32* t_tok_off [[buffer(BUF_TOK_OFF)]], \
    device const u32* t_tb [[buffer(BUF_TB)]]
#define TILED_FN_PARAMS device const u64* t_tile_ptr, device const u32* t_tok_off, device const u32* t_tb, \
    const int t_num_tiles
#define TILED_ARGS t_tile_ptr, t_tok_off, t_tb, prm.num_tiles
#else
#define TILED_PARAMS device const u64* t_tile_ptr [[buffer(BUF_TILE_PTR)]], device const u32* t_tok_off [[buffer(BUF_TOK_OFF)]], \
    device const u32* t_tb [[buffer(BUF_TB)]], device const u64* t_skip_ptr [[buffer(BUF_SKIP_PTR)]], \
    device const u32* t_skip_off [[buffer(BUF_SKIP_OFF)]], device const u32* t_skip [[buffer(BUF_SKIP)]]
#define TILED_FN_PARAMS device const u64* t_tile_ptr, device const u32* t_tok_off, device const u32* t_tb, \
    device const u64* t_skip_ptr, device const u32* t_skip_off, device const u32* t_skip, const int t_num_tiles
#define TILED_ARGS t_tile_ptr, t_tok_off, t_tb, t_skip_ptr, t_skip_off, t_skip, prm.num_tiles
#endif
#define TG_IDS uint3 tid3 [[thread_position_in_threadgroup]], uint3 grp [[threadgroup_position_in_grid]], \
    uint3 ngrp [[threadgroups_per_grid]], uint3 gid3 [[thread_position_in_grid]], uint3 gsz3 [[threads_per_grid]], \
    uint simd_lane [[thread_index_in_simdgroup]], uint simd_id [[simdgroup_index_in_threadgroup]]

#define TG_BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)
#define ALL_BARRIER threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)

// ---- atomics -----------------------------------------------------------------------------------------------------
#define RLX memory_order_relaxed
inline u32 g_add(device u32* p, u32 v) { return atomic_fetch_add_explicit((device atomic_uint*)p, v, RLX); }
inline u32 g_load(device u32* p) { return atomic_load_explicit((device atomic_uint*)p, RLX); }
inline void g_max(device u32* p, u32 v) { atomic_fetch_max_explicit((device atomic_uint*)p, v, RLX); }
inline void g_store(device u32* p, u32 v) { atomic_store_explicit((device atomic_uint*)p, v, RLX); }
inline u32 l_add(threadgroup u32* p, u32 v) { return atomic_fetch_add_explicit((threadgroup atomic_uint*)p, v, RLX); }
inline void l_max(threadgroup u32* p, u32 v) { atomic_fetch_max_explicit((threadgroup atomic_uint*)p, v, RLX); }
inline void l_or(threadgroup u32* p, u32 v) { atomic_fetch_or_explicit((threadgroup atomic_uint*)p, v, RLX); }

inline void l_add_float(threadgroup u32* p, float v) {
    threadgroup atomic_uint* a = (threadgroup atomic_uint*)p;
    u32 o = atomic_load_explicit(a, RLX);
    while (!atomic_compare_exchange_weak_explicit(a, &o, as_type<u32>(as_type<float>(o) + v), RLX, RLX)) {}
}

#define ADD_SCORE(dst, s) l_add_float((dst), (s))

inline float h2f(u32 bits) { return (float)as_type<half>((u16)bits); }

// Skip-encoded runs (flash_retr/skip.py; the MSL port of the skip section of flash_retr/cuda/kernels.cu): no run
// headers. A (token, tile) run's type and skip interval follow from its word count w, read from the tile-major tok_off
// (its start and the next entry: the end; SKIP_NT1 = tokens + 1 entries per tile): w == FR_TILE / 2 dense; otherwise w
// postings (u32 impact << 16 | doc in tile), and when w > SK_SHORT a skiplist of SK_NB / k - 1 u16 group starts (group
// j >= 1, k blocks of 64 docs each): in the document index at t_skip_off's place in t_skip, behind a header word (the
// run's start in its tile); in fr_bm_p1's block-max index at the head of the run, padded to a word (sk_decode). The runs are read through t_tb
// (the host binds the postings there too). Scan's and phase 1's ranges are exact (their blocks of <= 4096 never span a
// whole 16K scan part); bm reads whole skip groups and routes their postings to the claimed blocks.
#if !defined(SKIP_G) || !defined(SKIP_NT1)
#error "the kernels need SKIP_G=<postings per group> and SKIP_NT1=<tokens + 1>"
#endif
#define SK_NB (FR_TILE / 64)
#define SK_PART (FR_TILE < 16384 ? FR_TILE : 16384)
#define SK_KMAX (SK_NB / 2 < SK_PART / 64 ? SK_NB / 2 : SK_PART / 64)
#define SK_SHORT 64u                       // a document run of more postings has a skiplist (skip.SHORT)
#define SK_INLINE_SHORT 64u                // likewise, inline, in phase 1's block-max index (skip.INLINE_SHORT)
#ifdef FR_BOUNDS_PASS
// fr_bm_p1's library reads the block-max index (tiled.block_max_index): a dense run is its scale (one float32
// word: the run's largest block maximum), then one u8 code per block, FR_TILE / 4 + 1 words; the block's bound is
// its code x the scale / 255 (rounded up by the writer)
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
// log2 of the blocks per group for n postings: clamp(pow2floor(SKIP_G x SK_NB / n), 1, SK_KMAX), without dividing
inline u32 sk_kl(u32 n) {
    const int CX = (int)clz(SK_X);
    const int KL = 31 - (int)clz((u32)(SK_KMAX > 0 ? SK_KMAX : 1));
    int e = (int)clz(n) - CX;
    if (e < 0) return 0u;
    if ((n << e) > SK_X) --e;
    if (e < 0) e = 0;
    return (u32)(e < KL ? e : KL);
}
inline u32 sk_sw(u32 kl) { return ((u32)SK_NB >> kl) >> 1; }   // skiplist words: ceil((NB / k - 1) / 2)
// an inline sparse run of w words (fr_bm_p1's block-max index): log2 k (SK_BARE: no skiplist) and the skiplist's words
inline void sk_decode(u32 w, thread u32* kl, thread u32* s) {
    *kl = SK_BARE; *s = 0u;
#if SK_KMAX >= 1
    if (w <= SK_INLINE_SHORT) return;
    const u32 KL = 31u - clz((u32)SK_KMAX);
    const u32 e1 = sk_kl(w), e2 = e1 < KL ? e1 + 1u : KL;   // n = w - s is a little below w: k is e1's or the next
    const u32 e = sk_kl(w - sk_sw(e2)) == e2 ? e2 : e1;
    *kl = e; *s = sk_sw(e);
#endif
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
inline u32 sk_entry(device const u16* e, u32 j, u32 kl, u32 n) {
    if (j == 0u) return 0u;
    if (j >= ((u32)SK_NB >> kl)) return n;
    return (u32)e[j - 1u];
}
// first ordinal in [a, b) of postings x whose doc in tile is >= d (b if none)
inline u32 sk_lower(device const u32* x, u32 a, u32 b, u32 d) {
    while (a < b) {
        const u32 m = (a + b) >> 1;
        if ((x[m] & (u32)(FR_TILE - 1)) < d) a = m + 1u; else b = m;
    }
    return a;
}
// postings of the run (first word run, w words; e: a document run's skiplist entries, when it has one) in buckets
// [lo, hi) of 64 docs: first word offset in the run, count
inline void sk_range(device const u32* run, u32 w, device const u16* e, u32 lo, u32 hi, thread u32* off, thread int* n,
                     thread int* dense) {
    *dense = 0; *off = 0u; *n = 0;
    if (w == 0u) return;
    if (w == (u32)SK_DENSEW) {
        *dense = 1; *off = SK_DENSE0 + lo * (64u / P1_EPW); *n = (int)((hi - lo) * (64u / P1_EPW));
        return;
    }
    u32 kl, s;
#ifdef FR_BOUNDS_PASS
    sk_decode(w, &kl, &s);   // the skiplist heads the run
    e = (device const u16*)run;
#else
    kl = sk_klog(w); s = 0u;
#endif
    device const u32* x = run + s;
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
    *off = s + a; *n = (int)(b - a);
}

inline int tiled_run(TILED_FN_PARAMS, u64 tok, u32 block, thread u64* p, thread float* mx, thread int* dense) {
    // the postings of token tok in block `block` from the run's skiplist; no maxima (mx = 0). fr_bm_p1: a chunk of
    // BLOCK_SIZE blocks of the block-max index (its "documents" are blocks)
    const u32 tile = block / TILE_BLOCKS, lb = block - tile * TILE_BLOCKS;
    const u64 r = (u64)tile * (u64)SKIP_NT1 + tok;
    const u32 a = t_tok_off[r], z = t_tok_off[r + 1];
    const u64 base = t_tile_ptr[tile] + (u64)a;
    u32 off; int n;
    device const u16* e = nullptr;
#ifndef FR_BOUNDS_PASS
    if (sk_klog(z - a) != SK_BARE) e = (device const u16*)(t_skip + t_skip_ptr[tile] + t_skip_off[r] + 1u);
#endif
    sk_range(t_tb + base, z - a, e, lb * (BLOCK_SIZE / 64), (lb + 1) * (BLOCK_SIZE / 64), &off, &n, dense);
    *p = base + off;
    *mx = 0.f;
    return n;
}


// Whole work-group: sum of one value per work-item, SIMD sums combined in SIMD-group order (fixed order, so the same
// float in every work-group); scr holds NUM_WARPS floats.
inline float wg_sum(float v, uint tid, threadgroup float* scr) {
    const float s = simd_sum(v);
    if ((tid & 31u) == 0u) scr[tid >> 5] = s;
    TG_BARRIER;
    float r = 0.f;
    for (int w = 0; w < NUM_WARPS; ++w) r += scr[w];
    TG_BARRIER;
    return r;
}

// Whole work-group: inclusive prefix sum of one value per work-item, and the total; scr holds NUM_WARPS + 1 ints.
inline int wg_scan_incl(int v, uint tid, threadgroup int* scr, thread int* total) {
    const int inc = simd_prefix_inclusive_sum(v);
    if ((tid & 31u) == 31u) scr[tid >> 5] = inc;
    TG_BARRIER;
    if (tid == 0) {
        int run = 0;
        for (int w = 0; w < NUM_WARPS; ++w) { const int x = scr[w]; scr[w] = run; run += x; }
        scr[NUM_WARPS] = run;
    }
    TG_BARRIER;
    const int r = inc + scr[tid >> 5];
    *total = scr[NUM_WARPS];
    TG_BARRIER;
    return r;
}

// Whole work-group: lower edge (with slack) of the fine bin holding the k-th largest score counted in the global
// histogram; 0 if fewer than k scores were counted. scr holds NUM_COARSE + 2 ints.
inline float hist_threshold(device u32* hist, float ub_max, int k, uint tid, threadgroup int* scr) {
    for (uint i = tid; i < NUM_COARSE; i += NUM_THREADS)
        scr[i] = (int)g_load(hist + NUM_FINE + (NUM_COARSE - 1 - i));
    TG_BARRIER;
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
    TG_BARRIER;
    const int coarse_hit = scr[NUM_COARSE];
    int carry = scr[NUM_COARSE + 1];
    TG_BARRIER;
    if (coarse_hit < 0) return 0.0f;
    for (uint i = tid; i < FINE_PER_COARSE; i += NUM_THREADS)
        scr[i] = (int)g_load(hist + coarse_hit * FINE_PER_COARSE + (FINE_PER_COARSE - 1 - i));
    TG_BARRIER;
    if (tid == 0) {
        int fine_hit = -1;
        for (int i = 0; i < FINE_PER_COARSE; ++i) {
            const int v = scr[i];
            if (carry + v >= k) { fine_hit = coarse_hit * FINE_PER_COARSE + (FINE_PER_COARSE - 1 - i); break; }
            carry += v;
        }
        scr[NUM_COARSE] = fine_hit;
    }
    TG_BARRIER;
    const int fine_hit = scr[NUM_COARSE];
    TG_BARRIER;
    if (fine_hit < 0) return 0.0f;
    return (float)fine_hit * (ub_max / (float)NUM_FINE) * EDGE_SLACK;
}

// Whole work-group: add weight * impact of the query terms' words in one block into a threadgroup score array (see
// accumulate() in kernels.cl).
inline void accumulate(int nlists, threadgroup const u64* lp, threadgroup const short* ln, threadgroup const float* lw,
                       device const u32* post, threadgroup u32* dst, float fx_scale, uint tid)
{
    int any_dense = 0;
    for (int t = 0; t < nlists; ++t) any_dense |= ln[t] < 0;
    if (any_dense) {
#ifdef FR_BOUNDS_PASS
        // the block-max index's dense runs: word i holds the u8 codes of blocks 4i .. 4i + 3; lw = weight x scale / 255
        for (int i = (int)tid; i < BLOCK_SIZE / 4; i += NUM_THREADS) {
            float a0 = as_type<float>(dst[4 * i]), a1 = as_type<float>(dst[4 * i + 1]);
            float a2 = as_type<float>(dst[4 * i + 2]), a3 = as_type<float>(dst[4 * i + 3]);
            for (int t = 0; t < nlists; ++t) {
                if (ln[t] >= 0) continue;
                const u32 x = post[lp[t] + (u64)i];
                const float w = lw[t];
                a0 += (float)(x & 0xffu) * w; a1 += (float)((x >> 8) & 0xffu) * w;
                a2 += (float)((x >> 16) & 0xffu) * w; a3 += (float)(x >> 24) * w;
            }
            dst[4 * i] = as_type<u32>(a0); dst[4 * i + 1] = as_type<u32>(a1);
            dst[4 * i + 2] = as_type<u32>(a2); dst[4 * i + 3] = as_type<u32>(a3);
        }
#else
        for (int i = (int)tid; i < BLOCK_SIZE / 2; i += NUM_THREADS) {
            float a0 = as_type<float>(dst[2 * i]), a1 = as_type<float>(dst[2 * i + 1]);
            for (int t = 0; t < nlists; ++t) {
                if (ln[t] >= 0) continue;
                const u32 x = post[lp[t] + (u64)i];
                const float w = lw[t];
                if (x & 0xffffu) a0 += h2f(x) * w;
                if (x >> 16) a1 += h2f(x >> 16) * w;
            }
            dst[2 * i] = as_type<u32>(a0); dst[2 * i + 1] = as_type<u32>(a1);
        }
#endif
        TG_BARRIER;
    }
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    device const uint2* post2 = (device const uint2*)post;
    int chunk_base = 0;
    for (int t = 0; t < nlists; ++t) {
        const int n = ln[t];
        if (n <= 0) continue;
        const u64 p = lp[t];
        const float w = lw[t];
        const int off = (int)(p & 1ul), np = (off + n + 1) >> 1;
        const u64 pp = p >> 1;
        const int nchunks = (np + 31) >> 5;
        int c = ((int)warp - (chunk_base & (NUM_WARPS - 1)) + NUM_WARPS) & (NUM_WARPS - 1);
        while (c < nchunks) {
            const int idx0 = c * 32 + (int)lane;
            const int idx1 = idx0 + NUM_WARPS * 32;
            if (idx0 < np) {
                const uint2 x0 = post2[pp + (u64)idx0];
                const int i0 = 2 * idx0 - off;
                if (i0 >= 0) ADD_SCORE(dst + (x0.x & BMASK), h2f(x0.x >> 16) * w);
                if (i0 + 1 < n) ADD_SCORE(dst + (x0.y & BMASK), h2f(x0.y >> 16) * w);
                if (idx1 < np) {
                    const uint2 x1 = post2[pp + (u64)idx1];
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

#define QTOK(x) ((u64)as_type<u32>(x))

inline void bm_query(device const float* glb_query, int batch_size, int q,
                     thread device const float** ids, thread device const float** ws, thread int* nqt) {
    const int q_start = (int)glb_query[q];
    *nqt = (int)glb_query[q + 1] - q_start;
    const int ntot = (int)glb_query[batch_size];
    *ids = glb_query + batch_size + 1 + q_start;
    *ws = glb_query + batch_size + 1 + ntot + q_start;
}

inline float query_range(device const float* ids, device const float* ws, int nqt, device const float* tok_max) {
    float r = 0.f;
    for (int i = 0; i < nqt; ++i) r += tok_max[QTOK(ids[i])] * ws[i];
    return r;
}

// =====================================================================================================================
// algorithm='scan'
#if SCAN_OK && !defined(FR_BOUNDS_PASS)
[[max_total_threads_per_threadgroup(NUM_THREADS)]] kernel void fr_scan_traverse(
    P_PARAMS,
    device const float* glb_query [[buffer(BUF_QUERY)]],
    device const float* glb_tok_max [[buffer(BUF_TOK_MAX)]],
    device const u32* glb_post [[buffer(BUF_POST)]],
    TILED_PARAMS,
    device u32* glb_threshold [[buffer(BUF_THRESHOLD)]],
    device float* glb_ub_range [[buffer(BUF_UB_RANGE)]],
    device u32* glb_hist [[buffer(BUF_HIST)]],
    device float* glb_cand_scores [[buffer(BUF_CAND_SCORES)]],
    device u32* glb_cand_dids [[buffer(BUF_CAND_DIDS)]],
    device u32* glb_cand_count [[buffer(BUF_CAND_COUNT)]],
    device u32* glb_skipped [[buffer(BUF_BLOCKS)]],
    device const u32* glb_deleted [[buffer(BUF_DELETED)]],
    TG_IDS)
{
    threadgroup ulong smem_aligned[(SMEM_BYTES + 7) / 8];
    threadgroup uchar* smem = (threadgroup uchar*)smem_aligned;
    threadgroup float* shr_scores = (threadgroup float*)smem;
    threadgroup u32* shr_scores_a = (threadgroup u32*)smem;
    threadgroup int* shr_scan = (threadgroup int*)smem;
    threadgroup u64* shr_pptr = (threadgroup u64*)(smem + SMEM_PPTR);
    threadgroup short* shr_prem = (threadgroup short*)(smem + SMEM_PREM);
    threadgroup float* shr_w = (threadgroup float*)(smem + SMEM_W);
    threadgroup int* shr_tscr = (threadgroup int*)(smem + SMEM_W);
    threadgroup float* shr_threshold = (threadgroup float*)(smem + SMEM_T);
    threadgroup u32* shr_scalar = (threadgroup u32*)(smem + SMEM_T + 12);
    threadgroup u32* shr_hist = (threadgroup u32*)(smem + SMEM_HIST);
    threadgroup u16* shr_cdids = (threadgroup u16*)(smem + SMEM_CDIDS);

    const int batch_size = prm.batch_size, num_results = prm.num_results, cand_stride = prm.cand_stride;
    const uint tid = tid3.x;
    const int block_idx = (int)grp.x;
    const int q = (int)grp.y;
    const int q_start = (int)glb_query[q];
    const int nqt = (int)glb_query[q + 1] - q_start;
    const int ntot = (int)glb_query[batch_size];
    device const float* q_ids = glb_query + batch_size + 1 + q_start;
    device const float* q_ws = glb_query + batch_size + 1 + ntot + q_start;
    device u32* hist = glb_hist + (u64)q * HIST_SIZE;
    device float* cand_scores = glb_cand_scores + (u64)q * cand_stride;
    device u32* cand_dids = glb_cand_dids + (u64)q * cand_stride;

    // PHASE 1: per-term state and the block's upper bound
    if (tid == 0) *shr_threshold = as_type<float>(g_load(glb_threshold + q));
    float ub_block = 0.f, ub_range = 0.f;
    if ((int)tid < nqt) {
        const u64 tok = QTOK(q_ids[tid]);
        const float w = q_ws[tid];
        u64 p; float bmax; int dense;
        const int n = tiled_run(TILED_ARGS, tok, (u32)block_idx, &p, &bmax, &dense);
        if (n > 0) bmax = glb_tok_max[tok];   // no block maxima: the token's max bounds the block
        shr_pptr[tid] = p;
        shr_prem[tid] = (short)(dense ? -n : n);
        shr_w[tid] = w;
        ub_block = bmax * w;
        ub_range = glb_tok_max[tok] * w;
    }
    ub_block = wg_sum(ub_block, tid, shr_scores);
    ub_range = wg_sum(ub_range, tid, shr_scores);
    if (tid == 0 && block_idx == 0) glb_ub_range[q] = ub_range;
    const float t0 = *shr_threshold;
    if (ub_block <= t0) {
        if (tid == 0 && ub_block > 0.f) g_add(glb_skipped + q, 1u);
        return;
    }
    for (int i = 0; i < THREAD_SIZE; ++i) shr_scores[tid * THREAD_SIZE + i] = 0.f;
    TG_BARRIER;
    const float fx_scale = 0.f;
    accumulate(nqt, shr_pptr, shr_prem, shr_w, glb_post, shr_scores_a, fx_scale, tid);
    TG_BARRIER;

    // PHASE 2: scores -> registers, local then global histogram of the competitive scores, live threshold
    float sc[THREAD_SIZE];
    for (int i = 0; i < THREAD_SIZE; ++i) {
        sc[i] = shr_scores[tid * THREAD_SIZE + i];
    }
    if (prm.has_deleted) {
        const u32 d0 = (u32)block_idx * BLOCK_SIZE + tid * THREAD_SIZE;
        for (int i = 0; i < THREAD_SIZE; ++i)
            if (sc[i] > 0.f && ((glb_deleted[(d0 + i) >> 5] >> ((d0 + i) & 31u)) & 1u)) sc[i] = 0.f;
    }
    TG_BARRIER;
    for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) shr_hist[i] = 0u;
    if (tid == 0) *shr_threshold = as_type<float>(g_load(glb_threshold + q));
    TG_BARRIER;
    float t = *shr_threshold;
    if (num_results > 0) {
        const float inv_width = (float)NUM_FINE / ub_range;
        for (int i = 0; i < THREAD_SIZE; ++i) {
            const float s = sc[i];
            if (s > 0.f && s >= t) {
                const int f = min((int)(s * inv_width), NUM_FINE - 1);
                l_add(shr_hist + f, 1u);
                l_add(shr_hist + NUM_FINE + (f / FINE_PER_COARSE), 1u);
            }
        }
        TG_BARRIER;
        for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) {
            const u32 v = shr_hist[i];
            if (v != 0u) g_add(hist + i, v);
        }
        ALL_BARRIER;
        const float t_new = hist_threshold(hist, ub_range, num_results, tid, shr_tscr);
        if (tid == 0 && t_new > t) {
            g_max(glb_threshold + q, as_type<u32>(t_new));
            *shr_threshold = t_new;
        }
        TG_BARRIER;
        t = *shr_threshold;
    }

    // PHASE 3: compact the competitive scores and append them to the query's candidate buffer
    int compet = 0;
    for (int i = 0; i < THREAD_SIZE; ++i) compet += (sc[i] > 0.f && sc[i] >= t) ? 1 : 0;
    int total;
    int prefix = wg_scan_incl(compet, tid, shr_scan, &total) - compet;
    if (total == 0) return;
    if (tid == 0) *shr_scalar = g_add(glb_cand_count + q, (u32)total);
    TG_BARRIER;
    const u32 base = *shr_scalar;
    TG_BARRIER;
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
    TG_BARRIER;
    const u32 did_offset = (u32)block_idx * BLOCK_SIZE;
    for (u32 i = tid; i < (u32)total; i += NUM_THREADS) {
        cand_scores[base + i] = shr_scores[i];
        cand_dids[base + i] = (u32)shr_cdids[i] + did_offset;
    }
}
#endif  // SCAN_OK

// =====================================================================================================================
// algorithm='bm' (unit order, as flash_retr/cuda/kernels.cu): fr_bm_p1 writes every block's bound as an entry
// (bound bits << 32 | block) of its unit of BM_UNIT consecutive blocks, fr_bm_usort orders the units by their largest
// bound, fr_bm_traverse scores one unit per threadgroup.
#ifdef FR_BOUNDS_PASS
// bm phase 1 over the block-max index (compiled with that index's tile, chunk size and skip groups: BLOCK_SIZE = the
// chunk, FR_TILE = its tile, SKIP_G its skip_g; its tiles holding this retriever's blocks bound at the document
// index's slots, tile offsets and run lookup rebased to them): one threadgroup per (chunk, query) accumulates the
// chunk's blocks' bounds like scan accumulates scores (the "documents" are bm's blocks), then writes them as their
// units' entries in group order: groups of 32 consecutive blocks, each group's largest bound moved to its first slot,
// a unit's groups ranked by that largest, descending (ties by group index), and written one after another. Every
// window of 32 entries then holds a group's start, so the traversal may stop a unit at the first window with no entry
// above the threshold. Threadgroup x reads chunk grp.x + p1_c0 of the bound tiles; this retriever's block of its
// position i is grp.x x BLOCK_SIZE + i - p1_shift (p1_c0 / p1_shift: the retriever's first block, tile ranges; else
// 0 / 0). Blocks outside the retriever's range are not written: those before it fill whole units (the host keeps
// units that divide p1_shift), a group across its end is short.
#if BLOCK_SIZE % BM_UNIT || BM_UNIT % 32
#error "bm phase 1 needs chunks of whole units and units of whole 32-block groups"
#endif
#define P1_NG (BLOCK_SIZE / 32)   // groups per chunk
#define P1_G (BM_UNIT / 32)       // groups per unit
[[max_total_threads_per_threadgroup(NUM_THREADS)]] kernel void fr_bm_p1(
    P_PARAMS, device const float* glb_query [[buffer(BUF_QUERY)]], device const float* glb_tok_max [[buffer(BUF_TOK_MAX)]],
    device const u32* glb_post [[buffer(BUF_POST)]], TILED_PARAMS, device float* glb_ub_range [[buffer(BUF_UB_RANGE)]],
    device u64* glb_ent [[buffer(BUF_ENT)]], TG_IDS)
{
    threadgroup float shr_scores[BLOCK_SIZE];
    threadgroup u64 shr_pptr[BM_MAXT];
    threadgroup short shr_prem[BM_MAXT];
    threadgroup float shr_w[BM_MAXT];
    threadgroup float shr_red[NUM_WARPS];
    threadgroup float shr_gk[P1_NG];    // each group's largest bound
    threadgroup int shr_gl[P1_NG];      //   its position in the group
    threadgroup int shr_gpos[P1_NG];    //   and the group's first entry in its unit
    const uint tid = tid3.x;
    const int q = (int)grp.y;
    const u32 chunk = grp.x + (u32)prm.p1_c0;
    const int num_blocks = prm.num_blocks;
    device const float* ids; device const float* ws; int nqt;
    bm_query(glb_query, prm.batch_size, q, &ids, &ws, &nqt);
    if (tid == 0 && grp.x == 0) glb_ub_range[q] = query_range(ids, ws, nqt, glb_tok_max);
    float any = 0.f;
    for (int t = (int)tid; t < nqt; t += NUM_THREADS) {
        u64 p; float mx; int dense;
        const int n = tiled_run(t_tile_ptr, t_tok_off, t_tb, prm.p1_tiles,
                                QTOK(ids[t]), chunk, &p, &mx, &dense);
        shr_pptr[t] = p;
        shr_prem[t] = (short)(dense ? -n : n);
        // a dense run's codes are in units of its scale / 255; the scale is the run's first word (p is the chunk's
        // first word of it: SK_DENSE0 + the chunk's offset past the run's start)
        shr_w[t] = dense ? ws[t] * as_type<float>(glb_post[p - (u64)SK_DENSE0 - (u64)(chunk % (u32)TILE_BLOCKS) * (u64)(BLOCK_SIZE / (int)P1_EPW)]) * P1_U8_SCALE : ws[t];
        any += n > 0 ? 1.f : 0.f;
    }
    any = wg_sum(any, tid, shr_red);
    device u64* ent = glb_ent + (u64)q * num_blocks;
    const int b0 = (int)grp.x * BLOCK_SIZE - prm.p1_shift;   // this retriever's block of the chunk's first
    if (any <= 0.f) {   // no query term in this chunk: its blocks' bounds are 0, in any order
        for (int i = (int)tid; i < BLOCK_SIZE; i += NUM_THREADS) {
            const int b = b0 + i;
            if (b >= 0 && b < num_blocks) ent[b] = (u64)(u32)b;
        }
        return;
    }
    for (int i = (int)tid; i < BLOCK_SIZE; i += NUM_THREADS) shr_scores[i] = 0.f;
    TG_BARRIER;
    accumulate(nqt, shr_pptr, shr_prem, shr_w, glb_post, (threadgroup u32*)shr_scores, 0.f, tid);
    TG_BARRIER;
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
    TG_BARRIER;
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
    TG_BARRIER;
    for (int i = (int)tid; i < BLOCK_SIZE; i += NUM_THREADS) {
        if (b0 + i < 0 || b0 + i >= num_blocks) continue;
        const int g = i >> 5, l = i & 31, L = shr_gl[g];
        const int src = (i & ~31) + (l == 0 ? L : (l == L ? 0 : l));   // the group's largest and its first trade places
        ent[b0 + (g & ~(P1_G - 1)) * 32 + shr_gpos[g] + l] = ((u64)as_type<u32>(shr_scores[src]) << 32) | (u64)(u32)(b0 + src);
    }
}

#elif BLOCK_SIZE == 64   // bm's blocks are the skip encoding's 64-document buckets (the host checks)
#if BM_UNIT > 1024 || BM_UNIT % BM_GROUP || TILE_BLOCKS % BM_UNIT || BM_GROUP > 255 || NUM_THREADS > BM_USORT_BINS
#error "bm needs units of whole claims that divide a tile, at most 1024 blocks, and claims of at most 255 blocks"
#endif

// grid (B): the query's units with a bound > 0 by their largest block bound (the first of the unit's entries in phase
// 1's group order), descending: a counting sort over BM_USORT_BINS bins of the bound relative to the query's largest,
// any order within a bin. The order is only the traversal's schedule (each of its threadgroups checks its own unit's
// bound against the live threshold), so bins are enough. glb_order[q][r] = (bound bits << 32) | unit, glb_nranks[q]
// = the units ranked.
[[max_total_threads_per_threadgroup(NUM_THREADS)]] kernel void fr_bm_usort(
    P_PARAMS, device const u64* glb_ent [[buffer(BUF_ENT)]], device u64* glb_order [[buffer(BUF_ORDER)]],
    device u32* glb_nranks [[buffer(BUF_NRANKS)]], TG_IDS)
{
    threadgroup u32 shr_hist[BM_USORT_BINS];
    threadgroup int shr_scan[NUM_WARPS + 1];
    threadgroup u32 shr_max;
    const uint tid = tid3.x;
    const int q = (int)grp.x;
    const int nunits = prm.nunits;
    device const u64* ent = glb_ent + (u64)q * prm.num_blocks;
    for (uint i = tid; i < BM_USORT_BINS; i += NUM_THREADS) shr_hist[i] = 0u;
    if (tid == 0) shr_max = 0u;
    TG_BARRIER;
    u32 mx = 0u;   // non-negative floats order as their bits
    for (int i = (int)tid; i < nunits; i += NUM_THREADS) mx = max(mx, (u32)(ent[(u64)i * BM_UNIT] >> 32));
    if (mx) l_max(&shr_max, mx);
    TG_BARRIER;
    const float smax = as_type<float>(shr_max);
    const float sc = smax > 0.f ? (float)BM_USORT_BINS / smax : 0.f;
    for (int i = (int)tid; i < nunits; i += NUM_THREADS) {
        const float v = as_type<float>((u32)(ent[(u64)i * BM_UNIT] >> 32));
        if (v > 0.f) l_add(shr_hist + (BM_USORT_BINS - 1 - min((int)(v * sc), BM_USORT_BINS - 1)), 1u);   // the largest in bin 0
    }
    TG_BARRIER;
#define US_PER (BM_USORT_BINS / NUM_THREADS)
    u32 c[US_PER];
    int s = 0;
    for (int j = 0; j < US_PER; ++j) { c[j] = shr_hist[tid * US_PER + j]; s += (int)c[j]; }
    int total;
    u32 base = (u32)(wg_scan_incl(s, tid, shr_scan, &total) - s);
    for (int j = 0; j < US_PER; ++j) { shr_hist[tid * US_PER + j] = base; base += c[j]; }
    if (tid == 0) glb_nranks[q] = (u32)total;
    TG_BARRIER;
    for (int i = (int)tid; i < nunits; i += NUM_THREADS) {
        const u32 bits = (u32)(ent[(u64)i * BM_UNIT] >> 32);
        const float v = as_type<float>(bits);
        if (v > 0.f) {
            const int d = BM_USORT_BINS - 1 - min((int)(v * sc), BM_USORT_BINS - 1);
            glb_order[(u64)q * nunits + l_add(shr_hist + d, 1u)] = ((u64)bits << 32) | (u64)(u32)i;
        }
    }
}

// any claimed block at unit positions [a, b)? (bits: the claim's blocks, one bit per block of the unit)
inline bool bm_claimed(threadgroup const u32* bits, u32 a, u32 b) {
    while (a < b) {
        const u32 wi = a >> 5, hi = min(b, (wi + 1u) << 5);
        u32 m = bits[wi] >> (a & 31u);
        if (hi - a < 32u) m &= (1u << (hi - a)) - 1u;
        if (m) return true;
        a = hi;
    }
    return false;
}

// grid (B, units): one threadgroup per (query, rank of the query's units), best units first. A threadgroup whose unit
// cannot beat the query's live threshold exits at once; otherwise it walks the unit's entries (in phase 1's group
// order) with a cursor, claiming the next BM_GROUP entries whose bound can beat the threshold, until a window of 32
// entries holds none (it holds a group's start, the largest of everything left). A claim's blocks are scored exactly:
// one item per (block, query term), a dense run's block, or the whole skip group when no claimed block before this one
// shares it (a bare run: its tile), whose postings are routed to their blocks' slots; the competitive documents go to
// the global score histogram, the threshold is raised and the candidates are compacted.
[[max_total_threads_per_threadgroup(NUM_THREADS)]] kernel void fr_bm_traverse(
    P_PARAMS, device const float* glb_query [[buffer(BUF_QUERY)]], TILED_PARAMS,
    device const u32* glb_post [[buffer(BUF_POST)]], device const u64* glb_ent [[buffer(BUF_ENT)]],
    device const u64* glb_order [[buffer(BUF_ORDER)]], device const u32* glb_nranks [[buffer(BUF_NRANKS)]],
    device u32* glb_threshold [[buffer(BUF_THRESHOLD)]],
    device const float* glb_ub_range [[buffer(BUF_UB_RANGE)]], device u32* glb_hist [[buffer(BUF_HIST)]],
    device float* glb_cand_scores [[buffer(BUF_CAND_SCORES)]], device u32* glb_cand_dids [[buffer(BUF_CAND_DIDS)]],
    device u32* glb_cand_count [[buffer(BUF_CAND_COUNT)]], device u32* glb_visited [[buffer(BUF_BLOCKS)]],
    device const u32* glb_deleted [[buffer(BUF_DELETED)]], TG_IDS)
{
    threadgroup u32 shr_sc[BM_DOCS];
    threadgroup u32 shr_blk[BM_GROUP];
    threadgroup u32 shr_oh[HIST_SIZE];
    threadgroup u32 shr_ta[BM_MAXT];     // each query term's run in the unit's tile: its first word in the tile (a run
                                         //   with a skiplist: the skiplist's, in the tile's skip words; its header
                                         //   holds the run's)
    threadgroup u32 shr_tw[BM_MAXT];     //   and its words
    threadgroup float shr_w[BM_MAXT];
    threadgroup uchar shr_map[BM_UNIT];  // the claim's slot + 1 of each block of the unit (0: not claimed)
    threadgroup u32 shr_bits[BM_UNIT / 32];
    threadgroup int shr_scan[NUM_WARPS + 1];
    threadgroup int shr_tscr[NUM_COARSE + 2];
    threadgroup int shr_u, shr_cur, shr_ncur, shr_any;
    threadgroup u32 shr_nb, shr_cbase, shr_wmask;
    threadgroup float shr_t;
    const int batch_size = prm.batch_size, num_blocks = prm.num_blocks, num_results = prm.num_results;
    const int cand_stride = prm.cand_stride;
    const uint tid = tid3.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    device const uint2* post2 = (device const uint2*)glb_post;
    const int q = (int)grp.x;
    if (tid == 0) {
        int cu = -1;
        if (grp.y < glb_nranks[q]) {
            const u64 o = glb_order[(u64)q * prm.nunits + grp.y];
            if (as_type<float>((u32)(o >> 32)) * BM_SLACK > as_type<float>(g_load(glb_threshold + q))) cu = (int)(u32)o;
        }
        shr_u = cu; shr_cur = 0;
    }
    TG_BARRIER;
    if (shr_u < 0) return;
    // the unit lies in one tile, so the query's runs in it (start in the tile, words) are found once
    const u32 ub0 = (u32)shr_u * (u32)BM_UNIT;
    const int un = min((int)BM_UNIT, num_blocks - (int)ub0);
    const u32 tile = ub0 / TILE_BLOCKS, tb0 = tile * TILE_BLOCKS;
    const u64 tbase = t_tile_ptr[tile];
    device const u32* sbase = t_skip + t_skip_ptr[tile];
    device const float* ids; device const float* ws; int nqt;
    bm_query(glb_query, batch_size, q, &ids, &ws, &nqt);
    for (int i = (int)tid; i < nqt; i += NUM_THREADS) {
        const u64 r = (u64)tile * (u64)SKIP_NT1 + QTOK(ids[i]);
        const u32 a = t_tok_off[r], wd = t_tok_off[r + 1] - a, so = t_skip_off[r];   // (loaded together)
        shr_ta[i] = sk_klog(wd) != SK_BARE ? so : a; shr_tw[i] = wd; shr_w[i] = ws[i];
    }
    const float range = glb_ub_range[q];
    device const u64* ent = glb_ent + (u64)q * num_blocks + ub0;
    device u32* hist = glb_hist + (u64)q * HIST_SIZE;
    TG_BARRIER;
    while (true) {
        // ---- one claim: the next (up to) BM_GROUP entries from the cursor whose bound can beat the live threshold,
        // read NUM_THREADS at once (one per work-item, a window of 32 per SIMD group), in order; nothing at or past
        // the first window with none is taken
        if (tid == 0) { shr_t = as_type<float>(g_load(glb_threshold + q)); shr_nb = 0u; shr_wmask = 0u; shr_any = 0; }
        TG_BARRIER;
        const float t0 = shr_t;
        const int cur = shr_cur;
        if (cur >= un) break;
        const int pos = cur + (int)tid;
        u32 blk = 0u;
        int ok = 0;
        if (pos < un) {
            const u64 x = ent[pos];
            ok = as_type<float>((u32)(x >> 32)) * BM_SLACK > t0 ? 1 : 0;
            blk = (u32)x;
        }
        if (ok) l_or(&shr_wmask, 1u << warp);
        int total;
        const int rank = wg_scan_incl(ok, tid, shr_scan, &total) - ok;
        const int nw = min((int)NUM_WARPS, (un - cur + 31) >> 5);            // windows with entries
        const u32 none = (nw >= 32 ? 0xffffffffu : (1u << nw) - 1u) & ~shr_wmask;
        const int z = none ? (int)ctz(none) : 32;                            // first window with none (32: none)
        if (tid == 0) shr_ncur = (z < 32 || cur + NUM_THREADS >= un) ? un : cur + NUM_THREADS;
        TG_BARRIER;
        if (ok && (int)warp < z && rank < BM_GROUP) {
            shr_blk[rank] = blk;
            l_add(&shr_nb, 1u);
            if (rank == BM_GROUP - 1) shr_ncur = pos + 1;   // a full claim: the next one starts after its last
        }
        TG_BARRIER;
        const int nb = (int)shr_nb;
        if (nb == 0) break;   // the unit is spent
        if (tid == 0) { shr_cur = shr_ncur; g_add(glb_visited + q, (u32)nb); }
        const int ndocs = nb * BLOCK_SIZE;
        for (int i = (int)tid; i < ndocs; i += NUM_THREADS) shr_sc[i] = 0u;
        for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) shr_oh[i] = 0u;
        for (uint i = tid; i < BM_UNIT; i += NUM_THREADS) shr_map[i] = (uchar)0;
        for (uint i = tid; i < BM_UNIT / 32; i += NUM_THREADS) shr_bits[i] = 0u;
        TG_BARRIER;
        for (int sl = (int)tid; sl < nb; sl += NUM_THREADS) {
            const u32 x = shr_blk[sl] - ub0;
            shr_map[x] = (uchar)(sl + 1);
            l_or(shr_bits + (x >> 5), 1u << (x & 31u));
        }
        TG_BARRIER;
        // ---- score: one item per (block, term), its words over the 32 lanes of a SIMD group
        const int items = nb * nqt;
        for (int it = (int)warp; it < items; it += NUM_WARPS) {
            const int slot = it / nqt, ti = it - slot * nqt;
            const u32 gb = shr_blk[slot], lb = gb - tb0, wd = shr_tw[ti];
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
                        device const u32* hs = sbase + shr_ta[ti];
                        device const u16* e = (device const u16*)(hs + 1);
                        const u32 jg = lb >> kl;
                        const u32 e0 = sk_entry(e, jg, kl, wd), e1 = sk_entry(e, jg + 1u, kl, wd);
                        p = tbase + (u64)hs[0] + e0; n = (int)(e1 - e0);
                    }
                }
            }
            const float w = shr_w[ti];
            threadgroup u32* sc = shr_sc + slot * BLOCK_SIZE;
            const int off = (int)(p & 1ul), np = n > 0 ? (off + n + 1) >> 1 : 0;
            const u64 pp = p >> 1;
            for (int j = (int)lane; j < np; j += 32) {
                const uint2 x2 = post2[pp + (u64)j];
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
                            if (sl) ADD_SCORE(shr_sc + (sl - 1u) * BLOCK_SIZE + (doc & 63u), h2f(x >> 16) * w);
                        }
                    }
                }
            }
        }
        TG_BARRIER;
        if (prm.has_deleted) {
            for (int i = (int)tid; i < ndocs; i += NUM_THREADS) {
                const u32 d = shr_blk[i / BLOCK_SIZE] * BLOCK_SIZE + (u32)(i % BLOCK_SIZE);
                if ((glb_deleted[d >> 5] >> (d & 31u)) & 1u) shr_sc[i] = 0u;
            }
            TG_BARRIER;
        }
        // ---- local histogram of the competitive scores -> global histogram -> threshold
#define BM_SCORE(i) as_type<float>(shr_sc[i])
        const float inv_width = (float)NUM_FINE / range;
        int compet = 0;
        for (int i = (int)tid; i < ndocs; i += NUM_THREADS) {
            const float s = BM_SCORE(i);
            if (s > 0.f && s >= t0) {
                const int f = min((int)(s * inv_width), NUM_FINE - 1);
                l_add(shr_oh + f, 1u);
                l_add(shr_oh + NUM_FINE + (f / FINE_PER_COARSE), 1u);
                ++compet;
            }
        }
        if (compet) shr_any = 1;
        TG_BARRIER;
        if (!shr_any) { TG_BARRIER; continue; }
        for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) {
            const u32 v = shr_oh[i];
            if (v) g_add(hist + i, v);
        }
        ALL_BARRIER;
        const float t_new = hist_threshold(hist, range, num_results, tid, shr_tscr);
        if (tid == 0) {
            if (t_new > t0) g_max(glb_threshold + q, as_type<u32>(t_new));
            shr_t = fmax(t_new, t0);
        }
        TG_BARRIER;
        const float t = shr_t;
        // ---- compact the competitive scores into the query's candidate buffer
        compet = 0;
        for (int i = (int)tid; i < ndocs; i += NUM_THREADS) {
            const float s = BM_SCORE(i);
            compet += (s > 0.f && s >= t) ? 1 : 0;
        }
        int prefix = wg_scan_incl(compet, tid, shr_scan, &total) - compet;
        if (total > 0) {
            if (tid == 0) shr_cbase = g_add(glb_cand_count + q, (u32)total);
            TG_BARRIER;
            const u32 base = shr_cbase;
            device float* cs = glb_cand_scores + (u64)q * cand_stride;
            device u32* cd = glb_cand_dids + (u64)q * cand_stride;
            for (int i = (int)tid; i < ndocs; i += NUM_THREADS) {
                const float s = BM_SCORE(i);
                if (s > 0.f && s >= t) {
                    cs[base + prefix] = s;
                    cd[base + prefix] = shr_blk[i / BLOCK_SIZE] * BLOCK_SIZE + (u32)(i % BLOCK_SIZE);
                    ++prefix;
                }
            }
        }
        TG_BARRIER;
    }
}
#endif  // algorithm='bm'

// =====================================================================================================================
// Exhaustive results (scan, num_results=-1): LSD radix sort, as in kernels.cl
#define RS_DIGITS 16
#define RS_TILE 4096
#define RS_NT (NUM_THREADS < 256 ? NUM_THREADS : 256)
#define RS_PER (RS_TILE / RS_NT)

inline u32 rs_scan_excl(u32 v, uint tid, threadgroup u32* scr, thread u32* total) {
    scr[tid] = v;
    TG_BARRIER;
    for (uint o = 1; o < RS_NT; o <<= 1) {
        const u32 a = tid >= o ? scr[tid - o] : 0u;
        TG_BARRIER;
        scr[tid] += a;
        TG_BARRIER;
    }
    const u32 r = scr[tid] - v;
    *total = scr[RS_NT - 1];
    TG_BARRIER;
    return r;
}

[[max_total_threads_per_threadgroup(RS_NT)]] kernel void fr_rs_keys(
    P_PARAMS, device const float* glb_cand_scores [[buffer(BUF_CAND_SCORES)]],
    device const u32* glb_cand_dids [[buffer(BUF_CAND_DIDS)]], device const u32* glb_cand_count [[buffer(BUF_CAND_COUNT)]],
    device u64* glb_keys [[buffer(BUF_RS_IN)]], TG_IDS)
{
    const int q = (int)grp.y;
    const u32 n = glb_cand_count[q];
    const u64 base = (u64)q * prm.cand_stride;
    for (u32 i = gid3.x; i < n; i += gsz3.x)
        glb_keys[base + i] = ((u64)(0x7FFFFFFFu - as_type<u32>(glb_cand_scores[base + i])) << 32) | (u64)glb_cand_dids[base + i];
}

[[max_total_threads_per_threadgroup(RS_NT)]] kernel void fr_rs_hist(
    P_PARAMS, device const u64* glb_keys [[buffer(BUF_RS_IN)]], device const u32* glb_cand_count [[buffer(BUF_CAND_COUNT)]],
    device u32* glb_tile_hist [[buffer(BUF_RS_HIST)]], TG_IDS)
{
    threadgroup u32 h[RS_DIGITS];
    const uint tid = tid3.x;
    const int tile = (int)grp.x, q = (int)grp.y;
    const int ntiles = prm.ntiles, shift = prm.shift;
    const u32 n = glb_cand_count[q];
    if (tid < RS_DIGITS) h[tid] = 0u;
    TG_BARRIER;
    device const u64* keys = glb_keys + (u64)q * prm.cand_stride;
    const u32 t0 = (u32)tile * RS_TILE;
    for (int j = 0; j < RS_PER; ++j) {
        const u32 i = t0 + tid + (u32)(j * RS_NT);
        if (i < n) l_add(h + (u32)((keys[i] >> shift) & (RS_DIGITS - 1)), 1u);
    }
    TG_BARRIER;
    if (tid < RS_DIGITS) glb_tile_hist[((u64)q * RS_DIGITS + tid) * ntiles + tile] = h[tid];
}

[[max_total_threads_per_threadgroup(RS_NT)]] kernel void fr_rs_scan(
    P_PARAMS, device u32* glb_tile_hist [[buffer(BUF_RS_HIST)]], TG_IDS)
{
    threadgroup u32 scr[RS_NT];
    const uint tid = tid3.x;
    const int q = (int)grp.x;
    const int total = RS_DIGITS * prm.ntiles;
    const int per = (total + RS_NT - 1) / RS_NT;
    device u32* h = glb_tile_hist + (u64)q * total;
    const int lo = (int)tid * per, hi = min(total, lo + per);
    u32 s = 0;
    for (int i = lo; i < hi; ++i) s += h[i];
    u32 all;
    u32 run = rs_scan_excl(s, tid, scr, &all);
    for (int i = lo; i < hi; ++i) { const u32 v = h[i]; h[i] = run; run += v; }
}

[[max_total_threads_per_threadgroup(RS_NT)]] kernel void fr_rs_scatter(
    P_PARAMS, device const u64* glb_in [[buffer(BUF_RS_IN)]], device u64* glb_out [[buffer(BUF_RS_OUT)]],
    device const u32* glb_cand_count [[buffer(BUF_CAND_COUNT)]], device const u32* glb_tile_off [[buffer(BUF_RS_HIST)]],
    TG_IDS)
{
    threadgroup u32 c[RS_DIGITS * RS_NT];
    threadgroup u32 scr[RS_NT];
    threadgroup u32 shr_dstart[RS_DIGITS];
    const uint tid = tid3.x;
    const int tile = (int)grp.x, q = (int)grp.y;
    const int ntiles = prm.ntiles, shift = prm.shift;
    const u32 n = glb_cand_count[q];
    device const u64* in = glb_in + (u64)q * prm.cand_stride;
    device u64* out = glb_out + (u64)q * prm.cand_stride;
    const u32 i0 = (u32)tile * RS_TILE + tid * RS_PER;
    for (int d = 0; d < RS_DIGITS; ++d) c[d * RS_NT + tid] = 0u;
    for (int j = 0; j < RS_PER; ++j)
        if (i0 + j < n) ++c[(u32)((in[i0 + j] >> shift) & (RS_DIGITS - 1)) * RS_NT + tid];
    TG_BARRIER;
    u32 v[RS_DIGITS];
    u32 s = 0;
    for (int j = 0; j < RS_DIGITS; ++j) { v[j] = c[tid * RS_DIGITS + j]; s += v[j]; }
    u32 all;
    u32 run = rs_scan_excl(s, tid, scr, &all);
    for (int j = 0; j < RS_DIGITS; ++j) { c[tid * RS_DIGITS + j] = run; run += v[j]; }
    TG_BARRIER;
    if (tid < RS_DIGITS) shr_dstart[tid] = c[tid * RS_NT];
    TG_BARRIER;
    for (int d = 0; d < RS_DIGITS; ++d)
        c[d * RS_NT + tid] += glb_tile_off[((u64)q * RS_DIGITS + d) * ntiles + tile] - shr_dstart[d];
    for (int j = 0; j < RS_PER; ++j) {
        if (i0 + j < n) {
            const u64 k = in[i0 + j];
            out[c[(u32)((k >> shift) & (RS_DIGITS - 1)) * RS_NT + tid]++] = k;
        }
    }
}

[[max_total_threads_per_threadgroup(RS_NT)]] kernel void fr_rs_unpack(
    P_PARAMS, device const u64* glb_keys [[buffer(BUF_RS_IN)]], device const u32* glb_cand_count [[buffer(BUF_CAND_COUNT)]],
    device float* glb_cand_scores [[buffer(BUF_CAND_SCORES)]], device u32* glb_cand_dids [[buffer(BUF_CAND_DIDS)]], TG_IDS)
{
    const int q = (int)grp.y;
    const u32 n = glb_cand_count[q];
    const u64 base = (u64)q * prm.cand_stride;
    for (u32 i = gid3.x; i < n; i += gsz3.x) {
        const u64 key = glb_keys[base + i];
        glb_cand_scores[base + i] = as_type<float>(0x7FFFFFFFu - (u32)(key >> 32));
        glb_cand_dids[base + i] = (u32)key;
    }
}

// =====================================================================================================================
inline void bitonic_sort_desc(threadgroup float* keys, threadgroup u16* vals, int n, uint tid) {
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
            TG_BARRIER;
        }
    }
}

[[max_total_threads_per_threadgroup(NUM_THREADS)]] kernel void fr_select_topk(
    P_PARAMS,
    device const float* glb_cand_scores [[buffer(BUF_CAND_SCORES)]],
    device const u32* glb_cand_dids [[buffer(BUF_CAND_DIDS)]],
    device u32* glb_cand_count [[buffer(BUF_CAND_COUNT)]],
    device u32* glb_hist [[buffer(BUF_HIST)]],
    device u32* glb_threshold [[buffer(BUF_THRESHOLD)]],
    device const float* glb_ub_range [[buffer(BUF_UB_RANGE)]],
    device u32* glb_out [[buffer(BUF_OUT)]],
    device u32* glb_sel_dids [[buffer(BUF_SEL)]],
    TG_IDS)
{
    threadgroup ulong smem_aligned[(SEL_SMEM_BYTES + 7) / 8];
    threadgroup uchar* smem = (threadgroup uchar*)smem_aligned;
    threadgroup float* shr_keys = (threadgroup float*)(smem + SEL_KEYS);
    threadgroup u16* shr_pos = (threadgroup u16*)(smem + SEL_POS);
    threadgroup u32* shr_scalar = (threadgroup u32*)(smem + SEL_SCALAR);
    threadgroup int* shr_tscr = (threadgroup int*)(smem + SEL_TSCR);
    const uint tid = tid3.x;
    const int q = (int)grp.x;
    const int k = prm.num_results;
    const int cand_stride = prm.cand_stride;
    device const float* cand_scores = glb_cand_scores + (u64)q * cand_stride;
    device const u32* cand_dids = glb_cand_dids + (u64)q * cand_stride;
    device u32* hist = glb_hist + (u64)q * HIST_SIZE;
    device u32* sel = glb_sel_dids + (u64)q * SORT_CAPACITY;
    const u64 out_base = (u64)q * (2 * k + 1);
    const int n = (int)glb_cand_count[q];
    const float ub_range = glb_ub_range[q];
    if (tid == 0) { shr_scalar[0] = 0u; shr_scalar[1] = 0u; }
    TG_BARRIER;
    const float t = hist_threshold(hist, ub_range, k, tid, shr_tscr);
    int m = 0;
    for (int i = (int)tid; i < n; i += NUM_THREADS) if (cand_scores[i] >= t) ++m;
    if (m) l_add(shr_scalar, (u32)m);
    TG_BARRIER;
    const int m_total = (int)shr_scalar[0];
    if (m_total <= SORT_CAPACITY) {
        for (int i = (int)tid; i < n; i += NUM_THREADS) {
            const float s = cand_scores[i];
            if (s >= t) {
                const u32 j = l_add(shr_scalar + 1, 1u);
                shr_keys[j] = s;
                shr_pos[j] = (u16)j;
                sel[j] = cand_dids[i];
            }
        }
        ALL_BARRIER;
        int npow = 1;
        while (npow < m_total) npow <<= 1;
        for (int i = (int)tid + m_total; i < npow; i += NUM_THREADS) {
            shr_keys[i] = -INFINITY;
            shr_pos[i] = 0;
        }
        TG_BARRIER;
        if (m_total > 1) bitonic_sort_desc(shr_keys, shr_pos, npow, tid);
        const int out_n = min(m_total, k);
        for (int i = (int)tid; i < out_n; i += NUM_THREADS) {
            glb_out[out_base + i] = as_type<u32>(shr_keys[i]);
            glb_out[out_base + k + i] = sel[shr_pos[i]];
        }
        if (tid == 0) glb_out[out_base + 2 * k] = (u32)out_n;
    } else if (tid == 0) {
        glb_out[out_base + 2 * k] = (u32)(-n);
    }
    ALL_BARRIER;
    for (uint i = tid; i < HIST_SIZE; i += NUM_THREADS) hist[i] = 0u;
    if (tid == 0) {
        glb_threshold[q] = 0u;
        glb_cand_count[q] = 0u;
    }
}
