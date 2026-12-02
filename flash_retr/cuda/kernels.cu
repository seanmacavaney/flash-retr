// Native kernels of flash-retr (NVIDIA GPUs; compiled for AMD GPUs with hipcc / hiprtc, flash_retr/cuda/hip_compat.h is
// force-included there). Two retrieval algorithms over blocks of BLOCK_SIZE documents (flash_retr/cuda/__init__.py):
//
// algorithm='scan': every block in index order, one CUDA block (1024 threads) per (index block, query).
//   fr_scan_traverse grid num_blocks * B (query fastest), 1024 threads, scan_shared_bytes() of dynamic shared memory: the block's
//                     score bound (the query terms' maxima of the terms with postings in the block, found through the
//                     runs' skiplists, flash_retr/skip.py); if it cannot beat the query's live threshold the block is skipped, otherwise its
//                     postings are accumulated in shared memory, the competitive scores added to a global score
//                     histogram, the threshold raised (lower edge of the bin holding the k-th best score) and the
//                     candidates compacted. num_results <= 0 (exhaustive): no histogram, the threshold stays 0 and
//                     every document with a non-zero score becomes a candidate (sorted on the host).
//
// algorithm='bm' (block-max ordering with early termination, as in BMP, but blocks are scored from the tiled
// inverted lists; no forward index). One batch of B queries is one launch sequence, captured into a CUDA graph per B:
//   fr_bm_reset     grid (B): pulls the packed batch from pinned host memory
//   fr_scan_traverse -DFR_BOUNDS_PASS (phase 1, a second module over the block-max index: the same format as
//                     the document index, over blocks, read through the same run lookup): the bound of every block,
//                     written as (bound << 32 | block) entries per unit of consecutive blocks, each unit's groups of
//                     32 blocks ordered by their largest bound
//   fr_bm_usort     grid (B): the units by their largest bound (their first entry), descending
//   fr_bm_traverse  grid (units x B): one CUDA block (BM_THREADS threads) per (unit, query), best units first: it
//                     claims the unit's entries that can still beat the query's threshold, scores those blocks
//                     exactly (dense shared accumulation), adds their competitive documents to the global score
//                     histogram, raises the threshold and compacts the candidates; it stops at the first claim with
//                     no entry above the threshold
//
// Soft deletes: both traversals take a bitmap of deleted documents (glb_deleted, one bit per document of the
// retriever's range in internal order; null when the index has none): a deleted document scores 0, so it never enters
// the histogram or the candidates, and the top k stays exact over the live documents. Bounds ignore deletes (they only
// get looser).
//
// Both append competitive documents to a per-query candidate buffer, filtered in place to the k best when it fills
// (cand_begin). Both end with fr_select_topk (grid (B), 1024 threads): candidates above the final threshold (or,
// with more of them than the sort holds, the exact k best), bitonic sort, top k out; it resets the per-query state
// for the next launch.
//
// The file is header-free so that it compiles with nvcc or with nvrtc (no include paths needed): float16 values
// are passed as their 16-bit patterns and converted with cvt.f32.f16.

#define NUM_FINE 2048
#define NUM_COARSE 64
#define FINE_PER_COARSE 32
#define HIST_SIZE (NUM_FINE + NUM_COARSE)
#define SORT_CAPACITY 4096
#define EDGE_SLACK 0.999999f
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 512           // documents per block; set with -DBLOCK_SIZE=... from the retriever's block_size
#endif
#if BLOCK_SIZE >= 1024
#define THREAD_SIZE (BLOCK_SIZE / 1024)   // scan: documents each of the 1024 threads owns in phase 2 (registers)
#define ACTIVE_THREADS 1024
#else
#define THREAD_SIZE 1                     // small blocks: one document for the first BLOCK_SIZE threads
#define ACTIVE_THREADS BLOCK_SIZE
#endif
// scan: shared-memory layout (bytes), scan_shared_bytes() in flash_retr/cuda/__init__.py
#define SMEM_SB (4 * BLOCK_SIZE)
#define SMEM_PPTR (SMEM_SB)
#define SMEM_PREM (SMEM_SB + 8192)
#define SMEM_W (SMEM_SB + 10240)
#define SMEM_T (SMEM_SB + 14336)
#define SMEM_PREFIX (SMEM_SB + 14464)
#define SMEM_HIST (SMEM_SB + 1024)
#define SMEM_CDIDS (SMEM_SB)
// -DP1_PIPE (several query terms' loads in flight): the term lists past the kernel's own layout, live only during the
// accumulation: dense / sparse term indices (u16, NUM_THREADS each) and the sparse terms' chunk prefix (i32,
// NUM_THREADS + 1); flash_retr/cuda scan_shared_bytes adds PIPE_BYTES
#ifdef FR_BOUNDS_PASS
#define SMEM_PIPE (SMEM_SB + 4 * BM_BINS)   // past 4 x BM_BINS bytes of scratch (scan's own is 14592)
#else
#define SMEM_PIPE (SMEM_SB + 14592)
#endif
#define PIPE_BYTES (4 * NUM_THREADS + 4 * NUM_THREADS + 16)
// -DFR_SKIP scan by tile: per query term (SK_MAXT) its run's first posting word, weight, max and part starts, past
// the kernel's own layout (flash_retr/cuda scan_shared_bytes adds SK_SCAN_BYTES)
#define SMEM_SK (SMEM_SB + 14592)
#ifdef FR_BOUNDS_PASS
// pass1 of a retriever over a tile range (tiles=(t0, t1), multi-GPU): its blocks start at global block b0 of the
// block-max index, BND_C0 = b0 / BLOCK_SIZE chunks and BND_SHIFT = b0 % BLOCK_SIZE blocks in. CUDA block j scans the
// index's chunk j + BND_C0; its i-th block is the retriever's block j x BLOCK_SIZE + i - BND_SHIFT (blocks before 0
// or past bnd_num_blocks belong to other ranges: not written). Unit order needs units that divide BND_SHIFT (host).
#ifndef BND_C0
#define BND_C0 0
#endif
#ifndef BND_SHIFT
#define BND_SHIFT 0
#endif
#endif
#ifndef SCAN_RECOMPUTE
#define SCAN_RECOMPUTE 4          // scan: re-derive the live threshold on every SCAN_RECOMPUTE-th block of a query ...
#endif
#ifndef SCAN_RECOMPUTE_MIN
#define SCAN_RECOMPUTE_MIN 64     // ... and on blocks where at least this many threads hold a competitive doc
#endif
#define NUM_WARPS 32
#ifndef BM_DOCS
#define BM_DOCS 4096            // documents scored per claim (shared accumulator); set with -DBM_DOCS
#endif
#ifndef BM_THREADS
#define BM_THREADS 512          // threads per traversal block; set with -DBM_THREADS
#endif
#define BM_WARPS (BM_THREADS / 32)
#define BM_GROUP (BM_DOCS / BLOCK_SIZE)
// scoring of a claim: (block, term) items in chunks of BM_ITEM_CAP (pointers, posting-count prefix and item ids in
// shared memory), postings dealt evenly to all threads, BM_UNROLL of them in flight per thread
#ifndef BM_ITEM_CAP
#if BM_DOCS >= 16384
#define BM_ITEM_CAP 512          // keeps the traversal block's dynamic shared memory under the A6000's 99 KB per block
#else
#define BM_ITEM_CAP 1024
#endif
#endif
#define BM_IPT ((BM_ITEM_CAP + BM_THREADS - 1) / BM_THREADS)
#ifndef BM_UNROLL
#define BM_UNROLL 4
#endif
// bm traversal: a posting finds its (block, term) item through an owner map (u16 per posting) built per window of
// BM_WIN postings, one shared read, instead of a binary search over the items' prefix.
#define BM_WIN (BM_UNROLL * BM_THREADS)
// fr_bm_traverse's dynamic shared memory (bytes; the host reads c_bm_smem and opts in above 48 KB, as for scan):
// scores [BM_DOCS] f32 | histogram / cand_begin scratch [HIST_SIZE] u32 | item pointers [BM_ITEM_CAP] u64 |
// item prefix [BM_ITEM_CAP + 2] u32 | item ids [BM_ITEM_CAP] u32 | owner map [BM_WIN] u16
#define BM_SM_SC 0
#define BM_SM_OH (BM_SM_SC + 4 * BM_DOCS)
#define BM_SM_IP (BM_SM_OH + 4 * HIST_SIZE)
#define BM_SM_IPRE (BM_SM_IP + 8 * BM_ITEM_CAP)
#define BM_SM_IM (BM_SM_IPRE + 4 * (BM_ITEM_CAP + 2))
#define BM_SM_OWN (BM_SM_IM + 4 * BM_ITEM_CAP)
// -DBM_UNITS (unit order, fr_bm_usort): limits of the units of consecutive blocks
#define BM_UNIT_MAX 1024         // blocks per unit at most (the host picks a power of two)
#define BM_UNITS_MAX 4096        // units per query at most (fr_bm_usort sorts them in shared memory)
#define BM_USORT_BINS 1024       // fr_bm_usort: a counting sort of the units over this many bound bins
#define BM_SM_BYTES (BM_SM_OWN + 2 * BM_WIN)
#define BM_MAXT 256              // query terms per query (host checks)
#define BM_BINS 4096
#define BM_SLACK 1.0001f
#define NUM_THREADS 1024
#define FULL_MASK 0xFFFFFFFFu

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef FR_HIP  // hip_compat.h (force-included for AMD GPUs) defines h2f without PTX
__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
#endif

// warp-cooperative lower bound: the first i in [lo, hi) with key(i) >= target (hi if none), key ascending; all 32
// lanes call it with the same arguments and get the same result. Each round probes 32 evenly spaced keys, so a range
// of n keys takes about log32(n) dependent loads instead of log2(n).
template <typename K>
__device__ __forceinline__ u64 warp_lower_bound(u64 lo, u64 hi, u32 target, K key) {
    const int lane = threadIdx.x & 31;
    while (hi - lo > 32) {
        const u64 step = (hi - lo + 31) / 32;
        const u64 pos = lo + (u64)(lane + 1) * step - 1;           // the last key of the lane's part
        const bool less = pos < hi && key(pos) < target;
        const int c = __popc(__ballot_sync(FULL_MASK, less));       // parts entirely below target
        lo = min(lo + (u64)c * step, hi);
        hi = min(hi, lo + step);
    }
    const u64 pos = lo + lane;
    const u32 ge = __ballot_sync(FULL_MASK, pos < hi && key(pos) >= target);
    return ge ? lo + (__ffs(ge) - 1) : hi;
}

// Tiled index layout (flash_retr/tiled.py): postings stored tile by tile (FR_TILE docs each), by token within a tile, as
// u32 (float16 impact bits << 16) | doc id within the tile, in skip-encoded runs (below). The arrays reach the kernels
// through this constant descriptor (set once per module by the engine). bm's phase 1 (-DFR_BOUNDS_PASS) is given
// the block-max index's arrays: the same format, its "documents" bm's blocks and its impacts their maxima
// (tiled.block_max_index).
#ifndef FR_TILE
#error "the native kernels read tiled indexes: compile with -DFR_TILE=<docs per tile>"
#endif
#define TILE_BLOCKS (FR_TILE / BLOCK_SIZE)      // blocks per tile (BLOCK_SIZE <= FR_TILE, both powers of two)

// The packed query batch is float32: [B + 1 offsets][N token ids][N weights]. Token ids are stored as their u32 bit
// patterns (a float holds integers exactly only below 2^24; CW22-A BM25 has 41M tokens), read back with QTOK
#define QTOK(x) ((long long)__float_as_uint(x))

struct TiledIndex {
    const u64* tile_ptr;    // [tiles + 1] first word of each tile
    const u32* tok_off;     // [tiles x (tokens + 1)] each token's run start in its tile (skip.tok_offsets); the document
                            //   index's: [tiles x (tokens + 1)] pairs (run start, skiplist start: skip.skip_offsets),
                            //   the skiplist lookup folded into the run lookup; -DSKIP_PAIRS: the pairs lookup's
                            //   directory [tiles x (SKIP_DIRN + 1)]
    const u32* tb;          // the runs (the document index: their postings; phase 1's block-max index: skiplists inline)
    const u64* p_ptr;       // -DSKIP_PAIRS (else null): [tiles + 1] each tile's first pair (relative to the range's)
    const u32* p_tok;       //   the pairs' tokens (ascending per tile)
    const u32* p_off;       //   the pairs' run starts (words, relative to the tile)
    const u32* hot_map;     // -DSKIP_HOT: [tokens] each token's hot row, 0xFFFFFFFF: none
    const u64* hot_tab;     //   [tiles x SKIP_HOT] each hot (tile, token)'s run start | words << 32 (0 words: absent)
    // the document index's skiplists (null in phase 1's module: the block-max index keeps them inline)
    const u32* skip;        // the skiplists: per run with one, a header word (the run's start in its tile), then u16 entries
    const u64* skip_ptr;    // [tiles + 1] first skip word of each tile
    const u32* s_off;       // -DSKIP_PAIRS: the skiplist-bearing runs' starts, tile by tile (skip.skip_pairs)
    const u64* s_ptr;       // -DSKIP_PAIRS: [tiles + 1] each tile's first entry of s_tok / s_off
    const u32* s_tok;       //   their tokens (ascending per tile)
    const u32* hot_skip;    // -DSKIP_HOT: [tiles x SKIP_HOT] each hot run's skiplist start in its tile
    long long num_tiles;
};
__constant__ TiledIndex c_tiled;

// Host postings (-DHOST_SPLIT, FlashRetriever max_gpu_mem_gb / enable_host_postings): the document postings' words
// [0, c_split.words) are on the device (the array the kernels are given), the rest in page-locked host memory mapped
// into the device's address space; c_split.host is that buffer's device address less 4 x c_split.words, so one word
// offset indexes either side. The split is at a tile's first word: a run, and every load of one, is on one side.
// POSTB(dev, x): the base pointer for word offset x of ``dev`` (the document postings); POSTP: the word itself.
#ifdef HOST_SPLIT
struct HostSplit { u64 words; const u32* host; };
__constant__ HostSplit c_split;
#define POSTB(dev, x) ((u64)(x) < c_split.words ? reinterpret_cast<const u32*>(dev) : c_split.host)
#else
#define POSTB(dev, x) (reinterpret_cast<const u32*>(dev))
#endif
#define POSTP(dev, x) (POSTB(dev, x) + (x))

// Hybrid runs (every tiled index): a (token, tile) run of FR_TILE / 2 u32 words is dense, FR_TILE
// float16 impacts in doc order (word i: doc 2i low, 2i + 1 high; 0 = absent): a dense run's block is BLOCK_SIZE / 2
// words from word lb x BLOCK_SIZE / 2.


// Skip-encoded runs (flash_retr/skip.py): no run headers. A (token, tile) run's type and skip interval follow from
// its word count w, read from the run lookup (sk_lookup): w == FR_TILE / 2 dense; otherwise w postings (u32 impact << 16
// | doc in tile), and when w > SK_SHORT a skiplist of SK_NB / k - 1 u16 group starts (group j >= 1, k = 2^sk_kl(w)
// blocks of 64 docs each). The document index keeps the skiplists apart (c_tiled.skip, found through the skiplist
// lookup, sk_skip: a header word, the run's start in its tile, then the entries); phase 1's block-max index
// (-DFR_BOUNDS_PASS) keeps each at the head of its run, padded to a word, and decodes (k, n) from w (sk_decode).
// Nothing is searched: scan reads a part's range off two skiplist entries (bare runs: the whole run, filtered by
// part); bm reads each group holding a claimed block once and routes its postings by block (bm_score_claim).
#ifndef SKIP_G
#error "the document modules need -DSKIP_G=<postings per group> and -DSKIP_NT1=<tokens + 1>"
#endif
#define SK_NB (FR_TILE / 64)
#define SK_PART (FR_TILE < 16384 ? FR_TILE : 16384)
#define SK_Q (FR_TILE / SK_PART)
#define SK_KMAX (SK_NB / 2 < SK_PART / 64 ? SK_NB / 2 : SK_PART / 64)
#define SK_SHORT 64u                       // a document run of more postings has a skiplist (skip.SHORT)
#define SK_INLINE_SHORT 64u                // likewise, inline, in phase 1's block-max index (skip.INLINE_SHORT)
#ifdef P1_U8
// -DP1_U8 (bm's phase-1 module: the block-max index, tiled.block_max_index): a dense run is its scale (one float32
// word: the run's largest block maximum), then one u8 code per block, FR_TILE / 4 + 1 words; the block's bound is
// its code x the scale / 255 (rounded up by the writer)
#define SK_DENSEW (FR_TILE / 4 + 1)
#define SK_DENSE0 1u                       // words before a dense run's first block
#define P1_EPW 4                           // dense elements (blocks) per word
#define P1_U8_SCALE (1.00000381469726562f / 255.f)   // tiled.U8_SLACK / 255
#else
#define SK_DENSEW (FR_TILE / 2)
#define SK_DENSE0 0u
#define P1_EPW 2
#endif
#define SK_BARE 0xffu
#define SK_SPAN 1024                       // bm: a claim's blocks span at most this many (BM_UNIT_MAX)
#ifndef SKIP_SCAN_TILE
#define SKIP_SCAN_TILE 1   // scan: one CUDA block per (tile, query), the tile's parts one after another (the host's grid)
#endif
#if SKIP_SCAN_TILE && SK_Q > 1 && BLOCK_SIZE == SK_PART && !defined(FR_BOUNDS_PASS)
#define SK_SCAN_TILE 1
#else
#define SK_SCAN_TILE 0
#endif
#define SK_MAXT 256        // scan by tile: query terms per query (host checks)
// log2 of the blocks per group for n postings: clamp(pow2floor(SKIP_G x SK_NB / n), 1, SK_KMAX), without dividing
__device__ __forceinline__ u32 sk_kl(u32 n) {
    constexpr u32 X = (u32)SKIP_G * (u32)SK_NB;
    constexpr int CX = __builtin_clz(X);
    constexpr int KL = 31 - __builtin_clz((u32)(SK_KMAX > 0 ? SK_KMAX : 1));
    int e = __clz((int)n) - CX;
    if (e < 0) return 0u;
    if ((n << e) > X) --e;
    if (e < 0) e = 0;
    return (u32)(e < KL ? e : KL);
}
__device__ __forceinline__ u32 sk_sw(u32 kl) { return ((u32)SK_NB >> kl) >> 1; }   // skiplist words: ceil((NB / k - 1) / 2)
// an inline sparse run of w words (phase 1's block-max index): log2 k (SK_BARE: no skiplist) and the skiplist's words
__device__ __forceinline__ void sk_decode(u32 w, u32* kl, u32* s) {
    *kl = SK_BARE; *s = 0u;
#if SK_KMAX >= 1
    if (w <= SK_INLINE_SHORT) return;
    constexpr u32 KL = 31 - __builtin_clz((u32)SK_KMAX);
    const u32 e1 = sk_kl(w), e2 = e1 < KL ? e1 + 1u : KL;   // n = w - s is a little below w: k is e1's or the next
    const u32 e = sk_kl(w - sk_sw(e2)) == e2 ? e2 : e1;
    *kl = e; *s = sk_sw(e);
#endif
}
#ifdef SKIP_PAIRS
// -DSKIP_PAIRS (large vocabularies, skip.tok_off_auto): no tile-major tok_off. A tile's runs are found in its sorted
// pair list (c_tiled.p_ptr / p_tok / p_off), and c_tiled.tok_off is a directory [tiles x (SKIP_DIRN + 1)]: per bucket
// of 2^SKIP_DIR_SHIFT token ids, its first pair in the tile (relative to the tile's first). A lookup is the directory's
// two entries, then a binary search over the bucket's pairs. -DSKIP_HOT=<H>: tokens present in most tiles skip the
// search through a dense [tiles x H] table of their runs (c_tiled.hot_map / hot_tab)
#ifndef SKIP_DIR_SHIFT
#error "SKIP_PAIRS needs -DSKIP_DIR_SHIFT=<log2 token ids per directory bucket> and -DSKIP_DIRN=<buckets>"
#endif
#endif
// the run of token tok in tile `tile`: its first word relative to the tile (*a) and its word count (0: absent)
__device__ __forceinline__ u32 sk_lookup(long long tok, u32 tile, u32* a) {
#ifdef SKIP_PAIRS
#ifdef SKIP_HOT
    {
        const u32 h = __ldg(c_tiled.hot_map + tok);
        if (h != 0xFFFFFFFFu) {
            const unsigned long long c = __ldg(reinterpret_cast<const unsigned long long*>(c_tiled.hot_tab) +
                                               (u64)tile * (u64)SKIP_HOT + h);
            *a = (u32)c;
            return (u32)(c >> 32);
        }
    }
#endif
    const u64 p0 = __ldg(c_tiled.p_ptr + tile);
    const u32* d = c_tiled.tok_off + (u64)tile * (u64)(SKIP_DIRN + 1) + ((u64)tok >> SKIP_DIR_SHIFT);
    u32 lo = __ldg(d);
    const u32 end = __ldg(d + 1);
    u32 hi = end;
    const u32* tk = c_tiled.p_tok + p0;
    while (lo < hi) {
        const u32 m = (lo + hi) >> 1;
        if (__ldg(tk + m) < (u32)tok) lo = m + 1u; else hi = m;
    }
    if (lo >= end || __ldg(tk + lo) != (u32)tok) { *a = 0u; return 0u; }
    const u32 np = (u32)(__ldg(c_tiled.p_ptr + tile + 1) - p0);
    const u32 s = __ldg(c_tiled.p_off + p0 + lo);
    const u32 z = lo + 1u < np ? __ldg(c_tiled.p_off + p0 + lo + 1u)
                               : (u32)(__ldg(c_tiled.tile_ptr + tile + 1) - __ldg(c_tiled.tile_ptr + tile));
    *a = s;
    return z - s;
#elif defined(FR_BOUNDS_PASS)
    const u64 r = (u64)tile * (u64)SKIP_NT1 + (u64)tok;
    const u32 s = __ldg(c_tiled.tok_off + r), z = __ldg(c_tiled.tok_off + r + 1);
    *a = s;
    return z - s;
#else
    // the document index's table holds (run start, skiplist start) pairs (TS_OFF)
    const u64 r = (u64)tile * (u64)SKIP_NT1 + (u64)tok;
    const u32 s = __ldg(c_tiled.tok_off + 2u * r), z = __ldg(c_tiled.tok_off + 2u * r + 2u);
    *a = s;
    return z - s;
#endif
}
// the run of token tok in tile `tile`: its first word (absolute) and word count
__device__ __forceinline__ u32 sk_run(long long tok, u32 tile, u64* p) {
    u32 a;
    const u32 w = sk_lookup(tok, tile, &a);
    *p = __ldg(c_tiled.tile_ptr + tile) + a;
    return w;
}
// a document run of w words: log2 k, or SK_BARE when it has no skiplist (dense, or at most SK_SHORT postings)
__device__ __forceinline__ u32 sk_klog(u32 w) {
#if SK_KMAX >= 1
    return (w > SK_SHORT && w != (u32)(FR_TILE / 2)) ? sk_kl(w) : SK_BARE;
#else
    return SK_BARE;
#endif
}
// the skiplist of token tok's run in tile `tile` (a document run with one): its first word in the tile's skip words.
// The table (skip.skip_offsets) is one load; -DSKIP_PAIRS: the hot row's entry, else a binary search in the tile's
// list of skiplist-bearing runs
__device__ __forceinline__ u32 sk_skip(long long tok, u32 tile) {
#ifdef SKIP_PAIRS
#ifdef SKIP_HOT
    {
        const u32 h = __ldg(c_tiled.hot_map + tok);
        if (h != 0xFFFFFFFFu) return __ldg(c_tiled.hot_skip + (u64)tile * (u64)SKIP_HOT + h);
    }
#endif
    const u64 s0 = __ldg(c_tiled.s_ptr + tile);
    const u32* tk = c_tiled.s_tok + s0;
    u32 lo = 0u, hi = (u32)(__ldg(c_tiled.s_ptr + tile + 1) - s0);
    while (lo < hi) {
        const u32 m = (lo + hi) >> 1;
        if (__ldg(tk + m) < (u32)tok) lo = m + 1u; else hi = m;
    }
    return __ldg(c_tiled.s_off + s0 + lo);
#else
    return __ldg(c_tiled.tok_off + 2u * ((u64)tile * (u64)SKIP_NT1 + (u64)tok) + 1u);
#endif
}
// sk_lookup, and the run's skiplist start in the tile's skip words (*s, meaningful when the run has one: sk_klog). The
// table's (and a hot row's) skiplist entry is loaded beside the run's, not after its length is known; -DSKIP_PAIRS
// searches the tile's skiplist list only for a run that has one
__device__ __forceinline__ u32 sk_lookup_s(long long tok, u32 tile, u32* a, u32* s) {
#ifdef SKIP_PAIRS
#ifdef SKIP_HOT
    {
        const u32 h = __ldg(c_tiled.hot_map + tok);
        if (h != 0xFFFFFFFFu) {
            const u64 i = (u64)tile * (u64)SKIP_HOT + h;
            const unsigned long long c = __ldg(reinterpret_cast<const unsigned long long*>(c_tiled.hot_tab) + i);
            *s = __ldg(c_tiled.hot_skip + i);
            *a = (u32)c;
            return (u32)(c >> 32);
        }
    }
#endif
    const u32 w = sk_lookup(tok, tile, a);
    *s = sk_klog(w) != SK_BARE ? sk_skip(tok, tile) : 0u;
    return w;
#else
    // one 8-byte entry (the run's start and its skiplist's) and the next run's start, mostly one sector
    const u64 r = (u64)tile * (u64)SKIP_NT1 + (u64)tok;
    const uint2 x = __ldg(reinterpret_cast<const uint2*>(c_tiled.tok_off) + r);
    const u32 z = __ldg(c_tiled.tok_off + 2u * r + 2u);
    *s = x.y;
    *a = x.x;
    return z - x.x;
#endif
}
// group j's first posting ordinal (e: the skiplist's entries; j in [0, NB >> kl]; the last: the run's end n)
__device__ __forceinline__ u32 sk_entry(const u16* e, u32 j, u32 kl, u32 n) {
    if (j == 0u) return 0u;
    if (j >= ((u32)SK_NB >> kl)) return n;
    return __ldg(e + (j - 1u));
}
// first ordinal in [a, b) of postings x whose doc in tile is >= d (b if none)
__device__ __forceinline__ u32 sk_lower(const u32* __restrict__ x, u32 a, u32 b, u32 d) {
    while (a < b) {
        const u32 m = (a + b) >> 1;
        if ((__ldg(x + m) & (u32)(FR_TILE - 1)) < d) a = m + 1u; else b = m;
    }
    return a;
}
// postings of the run (first word run, w words; e: a document run's skiplist entries, when it has one) in buckets
// [lo, hi) of 64 docs: first word offset in the run, count. exact = false: nothing is searched; a bare run is returned
// whole and a skiplist run from the group holding lo to the end of the group holding hi - 1 (lo and hi on SK_PART
// boundaries: on group boundaries), and the caller keeps the postings of its buckets
__device__ __forceinline__ void sk_range(const u32* __restrict__ run, u32 w, const u16* e, u32 lo, u32 hi, bool exact,
                                         u32* off, int* n, bool* dense) {
    *dense = false; *off = 0u; *n = 0;
    if (w == 0u) return;
    if (w == (u32)SK_DENSEW) {
        *dense = true; *off = SK_DENSE0 + lo * (64u / P1_EPW); *n = (int)((hi - lo) * (64u / P1_EPW));
        return;
    }
    u32 kl, s;
#ifdef FR_BOUNDS_PASS
    sk_decode(w, &kl, &s);   // the skiplist heads the run
    e = reinterpret_cast<const u16*>(run);
#else
    kl = sk_klog(w); s = 0u;
#endif
    const u32* x = run + s;
    u32 a, b;
    if (kl != SK_BARE) {
        const u32 np = w - s, km = (1u << kl) - 1u;
        const u32 ja = lo >> kl, jb = hi >> kl;
        const u32 ea = sk_entry(e, ja, kl, np), eb = (jb == ja) ? ea : sk_entry(e, jb, kl, np);
        if (exact) {
            a = (lo & km) ? sk_lower(x, ea, sk_entry(e, ja + 1u, kl, np), lo * 64u) : ea;
            b = (hi & km) ? sk_lower(x, eb, sk_entry(e, jb + 1u, kl, np), hi * 64u) : eb;
        } else {
            a = ea;
            b = (hi & km) ? sk_entry(e, jb + 1u, kl, np) : eb;
        }
    } else if (!exact) {
        a = 0u; b = w;
    } else {
        a = lo ? sk_lower(x, 0u, w, lo * 64u) : 0u;
        b = hi < (u32)SK_NB ? sk_lower(x, a, w, hi * 64u) : w;
    }
    *off = s + a; *n = (int)(b - a);
}

// bm phase 1 (-DFR_BOUNDS_PASS): threads per CUDA block (-DP1_THREADS: 512 fit three CUDA blocks per SM where 1024 fit
// one) and the words per dense-run load (P1_V: 1, 2 or 4, a thread's share of the chunk's BLOCK_SIZE / 2 words at most)
#if defined(FR_BOUNDS_PASS) && defined(P1_THREADS)
#define ST P1_THREADS
#else
#define ST NUM_THREADS
#endif
#ifndef P1_V
#if BLOCK_SIZE / P1_EPW >= 4 * ST
#define P1_V 4
#elif BLOCK_SIZE / P1_EPW >= 2 * ST
#define P1_V 2
#else
#define P1_V 1
#endif
#endif
// P1_V words from an address aligned to 4 x P1_V bytes, one load
__device__ __forceinline__ void p1_ldv(const u32* __restrict__ a, u32* o) {
#if P1_V == 4
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(a)); o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
#elif P1_V == 2
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(a)); o[0] = v.x; o[1] = v.y;
#else
    o[0] = __ldg(a);
#endif
}

// the postings of token tok in block `block` from the run's skiplist (c_tiled.tb: the runs; no maxima: mx = 0).
// Scan's parts and phase 1's chunks (-DFR_BOUNDS_PASS) take a superset without searching and filter it (SK_IN);
// a scan of one block per tile reads whole runs
#ifdef FR_BOUNDS_PASS
#define SK_EXACT false
#else
#define SK_EXACT (BLOCK_SIZE != SK_PART || SK_Q == 1)
#endif
__device__ __forceinline__ bool tiled_run(long long tok, u32 block, u64* p, int* n, float* mx, bool* dense) {
    const u32 tile = block / TILE_BLOCKS, lb = block - tile * TILE_BLOCKS;
    u64 base;
    constexpr u32 R = BLOCK_SIZE / 64;   // buckets per block (bm: 1, scan: the part's, phase 1: the chunk's)
    u32 off;
    const u16* e = nullptr;
#ifdef FR_BOUNDS_PASS
    const u32 w = sk_run(tok, tile, &base);
#else
    u32 a, so;
    const u32 w = sk_lookup_s(tok, tile, &a, &so);
    base = __ldg(c_tiled.tile_ptr + tile) + a;
    if (sk_klog(w) != SK_BARE) e = reinterpret_cast<const u16*>(c_tiled.skip + __ldg(c_tiled.skip_ptr + tile) + so + 1u);
#endif
    sk_range(POSTP(c_tiled.tb, base), w, e, lb * R, lb * R + R, SK_EXACT, &off, n, dense);
    *p = base + off;
    *mx = 0.f;
#ifdef P1_U8
    // a dense run's scale: its first word (one more load, for the dense terms only)
    if (*dense) *mx = __uint_as_float(__ldg(POSTP(c_tiled.tb, base)));
#endif
    return *n > 0;
}

__device__ __forceinline__ int warp_prefix_sum(int v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int t = __shfl_up_sync(FULL_MASK, v, o);
        if (lane >= o) v += t;
    }
    return v;
}

// Warp 0 calls this with all 32 lanes: lower edge (with slack) of the fine bin holding the k-th largest score in
// the global histogram; 0 if fewer than k scores were counted. Reads bypass L1 (the bins are updated by atomics).
__device__ __forceinline__ float hist_threshold(const u32* __restrict__ hist, float ub_max, int k) {
    const int lane = threadIdx.x & 31;
    int carry = 0, coarse_hit = -1;
    for (int rnd = 0; rnd < 2 && coarse_hit < 0; ++rnd) {
        int c = NUM_COARSE - 1 - rnd * 32 - lane;
        int v = (int)__ldcg(hist + NUM_FINE + c);
        int incl = warp_prefix_sum(v) + carry;
        bool hit = (incl >= k) && (incl - v < k);
        u32 mask = __ballot_sync(FULL_MASK, hit);
        if (mask) {
            int hl = __ffs(mask) - 1;
            coarse_hit = NUM_COARSE - 1 - rnd * 32 - hl;
            carry = __shfl_sync(FULL_MASK, incl - v, hl);
        } else {
            carry = __shfl_sync(FULL_MASK, incl, 31);
        }
    }
    if (coarse_hit < 0) return 0.0f;
    int f = coarse_hit * FINE_PER_COARSE + (FINE_PER_COARSE - 1 - lane);
    int v = (int)__ldcg(hist + f);
    int incl = warp_prefix_sum(v) + carry;
    bool hit = (incl >= k) && (incl - v < k);
    u32 mask = __ballot_sync(FULL_MASK, hit);
    if (!mask) return 0.0f;  // coarse / fine counts disagree only transiently: be conservative
    int fine_hit = coarse_hit * FINE_PER_COARSE + (FINE_PER_COARSE - 1 - (__ffs(mask) - 1));
    return (float)fine_hit * (ub_max / (float)NUM_FINE) * EDGE_SLACK;
}

__device__ __forceinline__ void atomic_max_float_nonneg(float* p, float v) {
    // thresholds are >= 0, so the int ordering of the bit patterns matches the float ordering
    atomicMax((int*)p, __float_as_int(v));
}

// =====================================================================================================================
// Candidate buffers: cand_stride entries per query (64K by default, flash_retr/index.py), appended to by CUDA blocks with
// one reservation each. An append that does not fit filters the buffer in place to the query's k best entries (the
// scores above the k-th best, then ties with it up to k; which tied documents stay is arbitrary) and is retried.
// Those k entries are real documents, so their k-th best score also becomes the query's threshold.
// glb_cand_lock, one u64 per query: bits 0..30 count the CUDA blocks inside an append, bit 31 is set while one of
// them filters, bits 32.. count the filters (they only grow; the host reads them for stats['filters']). Writers
// that see bit 31 wait for it to clear; the filtering block waits for the appends in flight to finish. Everything
// waited on is a resident CUDA block, so this cannot deadlock. Exhaustive mode never filters (its buffer holds
// every document).
#define CAND_FILTERING 0x80000000ull
#define CAND_WRITERS 0x7FFFFFFFull
#define CAND_INVALID (-1.0f)        // a slot of an append that did not fit; below any threshold
#define CAND_SCRATCH 264            // u32 of shared scratch for cand_kth / cand_filter / cand_begin

// The k-th largest of the positive scores in s[0, n) (other entries are ignored), by a block of T threads: a radix
// select over the float bits, four passes of 8 bits. Returns the number of positive scores; when that is > k, *v
// is the k-th largest and *krem the number of entries equal to *v among the k best (k - *krem are above *v).
template <int T>
__device__ u32 cand_kth(const float* s, u32 n, u32 k, u32* sh, float* v, u32* krem) {
    const int tid = threadIdx.x, lane = tid & 31;
    u32 prefix = 0u, mask = 0u, kr = k, total = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = tid; i < 256; i += T) sh[i] = 0u;
        __syncthreads();
        for (u32 i = tid; i < n; i += T) {
            const float x = __ldcg(s + i);
            if (x > 0.f) {
                const u32 u = __float_as_uint(x);
                if ((u & mask) == prefix) atomicAdd(sh + ((u >> shift) & 255u), 1u);
            }
        }
        __syncthreads();
        if (tid < 32) {
            // lane l owns digits 255 - 8l down to 248 - 8l, so the lanes' inclusive prefix runs from the top digit
            u32 c[8];
            int sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { c[j] = sh[255 - 8 * lane - j]; sum += (int)c[j]; }
            const int incl = warp_prefix_sum(sum);
            const int excl = incl - sum;
            if (lane == 31) sh[258] = (u32)incl;
            if ((u32)excl < kr && kr <= (u32)incl) {
                u32 run = (u32)excl;
                int d = -1;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (d < 0 && run + c[j] >= kr) d = j;
                    else if (d < 0) run += c[j];
                }
                sh[256] = 255u - 8u * (u32)lane - (u32)d;
                sh[257] = run;
            }
        }
        __syncthreads();
        if (pass == 0) {
            total = sh[258];
            if (total <= k) { __syncthreads(); return total; }
        }
        prefix |= sh[256] << shift;
        mask |= 255u << shift;
        kr -= sh[257];
        __syncthreads();
    }
    *v = __uint_as_float(prefix);
    *krem = kr;
    return total;
}

// Filters a candidate buffer (n entries) in place to its k best (cand_kth), chunk by chunk: a chunk is read into
// registers before any of it is overwritten, and every entry moves to a lower or equal slot. Returns the number
// kept; when that is k, *cut is the k-th best score. Ends with the block synchronized.
template <int T>
__device__ u32 cand_filter(float* s, u32* d, u32 n, u32 k, u32* sh, float* cut) {
    float v = 0.f;
    u32 krem = 0u;
    const bool all = cand_kth<T>(s, n, k, sh, &v, &krem) <= k;   // k or fewer: keep every positive score
    if (threadIdx.x == 0) { sh[259] = 0u; sh[260] = 0u; }
    __syncthreads();
    for (u32 c = 0; c < n; c += T) {
        const u32 i = c + threadIdx.x;
        float x = CAND_INVALID;
        u32 y = 0u;
        if (i < n) { x = __ldcg(s + i); y = __ldcg(d + i); }
        const bool keep = all ? x > 0.f : (x > v || (x == v && atomicAdd(sh + 260, 1u) < krem));
        __syncthreads();
        if (keep) {
            const u32 j = atomicAdd(sh + 259, 1u);
            s[j] = x;
            d[j] = y;
        }
        __syncthreads();
    }
    const u32 kept = sh[259];
    __syncthreads();
    *cut = all ? 0.f : v;
    return kept;
}

// Reserves `total` (> 0, the same in every thread) slots of a query's candidate buffer for a CUDA block of T
// threads; filters the buffer first whenever the append does not fit. Returns the first slot; finish the append
// with cand_end(). cnt / lock / t: the query's candidate count, lock word and threshold.
template <int T>
__device__ u32 cand_begin(u32 total, u32* cnt, u64* lock, float* cs, u32* cd, u32 cap, int k, float* t, u32* sh) {
    const int tid = threadIdx.x;
    while (true) {
        // sh[261]: 0 reserved, 1 does not fit, 2 retry; sh[262]: first slot
        if (tid == 0) {
            const u64 old = atomicAdd(lock, 1ull);
            if (old & CAND_FILTERING) {
                atomicAdd(lock, ~0ull);                                   // leave, and wait for the filter
                while (*(volatile u64*)lock & CAND_FILTERING) {}
                sh[261] = 2u;
            } else {
                const u32 base = atomicAdd(cnt, total);
                sh[262] = base;
                sh[261] = base + total <= cap ? 0u : 1u;
            }
        }
        __syncthreads();
        const u32 role = sh[261], base = sh[262];
        __syncthreads();
        if (role == 0u) return base;
        if (role == 2u) continue;
        // does not fit: mark the reserved slots inside the buffer invalid, leave, then filter (one block) or wait
        for (u32 i = base + tid; i < min(base + total, cap); i += T) cs[i] = CAND_INVALID;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            atomicAdd(lock, ~0ull);
            if (atomicOr(lock, CAND_FILTERING) & CAND_FILTERING) {
                while (*(volatile u64*)lock & CAND_FILTERING) {}
                sh[261] = 2u;
            } else {
                while (*(volatile u64*)lock & CAND_WRITERS) {}             // the appends in flight finish
                __threadfence();
                sh[261] = 3u;
                sh[262] = min(*(volatile u32*)cnt, cap);
            }
        }
        __syncthreads();
        const u32 filter = sh[261] == 3u, n = sh[262];
        __syncthreads();
        if (filter) {
            float cut;
            const u32 kept = cand_filter<T>(cs, cd, n, (u32)k, sh, &cut);
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                atomicExch(cnt, kept);
                if (cut > 0.f) atomic_max_float_nonneg(t, cut * EDGE_SLACK);
                __threadfence();
                atomicAdd(lock, 1ull << 32);
                atomicAnd(lock, ~CAND_FILTERING);
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void cand_end(u64* lock) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(lock, ~0ull);
}

// =====================================================================================================================
// algorithm='scan'

extern "C" __global__ void __launch_bounds__(1024) fr_scan_traverse(
    const float* __restrict__ glb_query,     // packed float32: [B+1 offsets][N token ids][N weights]
    int batch_size,
    const float* __restrict__ glb_tok_max,   // per token
    const u16* __restrict__ glb_did,         // the tiled postings (u32 words, read as such)
    float* glb_threshold,                    // per query
    float* glb_ub_range,                     // per query
    u32* glb_hist,                           // per query HIST_SIZE bins
    float* glb_cand_scores,                  // per query cand_stride entries
    u32* glb_cand_dids,
    u32* glb_cand_count,                     // per query
    int num_results,
    int num_blocks,
    int cand_stride,
    u32* glb_skipped,                        // per query: skipped blocks
    u64* glb_cand_lock,                      // per query, see cand_begin
    const u32* __restrict__ glb_deleted,     // soft deletes: bit d set = document d deleted (scores 0), else null
    int bnd_num_blocks,                      // -DFR_BOUNDS_PASS (bm phase 1 over the block-max index), else unused:
    u64* glb_bnd_ent,                        //   the retriever's blocks, and per query every block's entry
    int bnd_unit)                            //   (bound bits << 32 | block id), each unit's (bnd_unit >= 32
                                             //   consecutive blocks) in group order, so its first is its largest
{
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ u32 shr_cand[CAND_SCRATCH];   // cand_begin's scratch (the dynamic buffers hold the block's append)
    // PHASE 1 layout (bytes)
    float* shr_scores = (float*)smem;                                 // [0, SB)                BLOCK_SIZE f32
    u64* shr_pptr = (u64*)(smem + SMEM_PPTR);                         // [SB, SB+8192)          1024 u64
    short* shr_prem = (short*)(smem + SMEM_PREM);                     // [SB+8192, SB+10240)    1024 i16
    float* shr_w = (float*)(smem + SMEM_W);                           // [SB+10240, SB+14336)   1024 f32
    float* shr_threshold = (float*)(smem + SMEM_T);
    float* shr_ub_block = (float*)(smem + SMEM_T + 4);
    float* shr_ub_range = (float*)(smem + SMEM_T + 8);
    u32* shr_scalar = (u32*)(smem + SMEM_T + 12);
    u32* shr_prefix = (u32*)(smem + SMEM_PREFIX);                     // 32 u32
    // PHASE 2 layout
    u32* shr_hist = (u32*)(smem + SMEM_HIST);                         // [SB+1024, SB+9472)     2112 u32 (dead pptr region)
    u16* shr_cdids = (u16*)(smem + SMEM_CDIDS);                       // [SB, SB+2*BLOCK_SIZE)  BLOCK_SIZE u16

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    // 1-D grid over (block, query) with the query fastest: blocks are scheduled in launch order, so each query's
    // blocks run nearly one after another and its threshold is up after a few of them (with the block fastest, a
    // query's first wave of ~SM-count blocks would all start at threshold 0)
    const int q = (int)(blockIdx.x % (unsigned)batch_size);
#if SK_SCAN_TILE
    const int sk_tile = (int)(blockIdx.x / (unsigned)batch_size);
#else
    const int block_idx = (int)(blockIdx.x / (unsigned)batch_size);
#endif
    const int q_start = (int)glb_query[q];
    const int nqt = (int)glb_query[q + 1] - q_start;
    const int ntot = (int)glb_query[batch_size];
    const float* q_ids = glb_query + batch_size + 1 + q_start;
    const float* q_ws = glb_query + batch_size + 1 + ntot + q_start;
    u32* hist = glb_hist + (u64)q * HIST_SIZE;
    float* cand_scores = glb_cand_scores + (u64)q * cand_stride;
    u32* cand_dids = glb_cand_dids + (u64)q * cand_stride;

#if SK_SCAN_TILE
#define SCAN_NEXT continue
    // skip indexes: this CUDA block scans a whole tile, part by part. Each query term's run is found once: its
    // postings' first word, the ordinal where each part starts (skiplist entries on part boundaries; a bare run is
    // read once and counted), its weight and its max. The parts then start with no global load but the threshold
    u64* sk_sb = (u64*)(smem + SMEM_SK);                    // [SK_MAXT] first posting word (dense: first word)
    float* sk_swt = (float*)(smem + SMEM_SK + 8 * SK_MAXT);
    float* sk_stm = (float*)(smem + SMEM_SK + 12 * SK_MAXT);
    u16* sk_se = (u16*)(smem + SMEM_SK + 16 * SK_MAXT);     // [SK_MAXT x (SK_Q + 1)] part starts; [0] = 0xFFFF: dense
    if (nqt > SK_MAXT) __trap();
    if (tid < nqt) {
        const long long tok = QTOK(q_ids[tid]);
        u32 ra, so;
        const u32 w = sk_lookup_s(tok, (u32)sk_tile, &ra, &so);
        u64 base = __ldg(c_tiled.tile_ptr + sk_tile) + ra;
        u32 e[SK_Q + 1];
#pragma unroll
        for (int i = 0; i <= SK_Q; ++i) e[i] = 0u;
        if (w == (u32)SK_DENSEW) {
            e[0] = 0xFFFFu;
        } else if (w) {
            const u32 kl = sk_klog(w);
            const u32* run = POSTP(glb_did, base);
            e[SK_Q] = w;
            if (kl != SK_BARE) {
                const u16* se = reinterpret_cast<const u16*>(c_tiled.skip + __ldg(c_tiled.skip_ptr + sk_tile) + so + 1u);
#pragma unroll
                for (int i = 1; i < SK_Q; ++i) e[i] = sk_entry(se, ((u32)i * (SK_PART / 64)) >> kl, kl, w);
            } else {
                for (u32 o = 0; o < w; o += 16u) {
                    u32 v[16];
#pragma unroll
                    for (int u = 0; u < 16; ++u) v[u] = o + u < w ? (__ldg(run + o + u) & (u32)(FR_TILE - 1)) : 0xFFFFFFFFu;
#pragma unroll
                    for (int u = 0; u < 16; ++u) {
#pragma unroll
                        for (int i = 1; i < SK_Q; ++i) e[i] += v[u] < (u32)i * SK_PART;
                    }
                }
            }
        }
        sk_sb[tid] = base;
        sk_swt[tid] = q_ws[tid];
        sk_stm[tid] = glb_tok_max[tok];
#pragma unroll
        for (int i = 0; i <= SK_Q; ++i) sk_se[tid * (SK_Q + 1) + i] = (u16)e[i];
    }
    __syncthreads();
    for (int sk_part = 0; sk_part < SK_Q; ++sk_part) {
    const int block_idx = sk_tile * SK_Q + sk_part;
    if (block_idx >= num_blocks) break;
#else
#define SCAN_NEXT return
#endif
    // global loads first, so that their latency overlaps the zeroing of the accumulator below: the query's threshold
    // (thread 0) and each query term's posting range and block / range maxima (threads < nqt)
    float th0 = 0.f;
    if (tid == 0) th0 = __ldcg(glb_threshold + q);
    u64 t_p = 0;
    int t_n = 0;
    bool t_dense = false;
    float t_w = 0.f, t_bmax = 0.f, t_tmax = 0.f, t_scale = 0.f;
    if (tid < nqt) {
#if SK_SCAN_TILE
        const float w = sk_swt[tid];
        u64 p = sk_sb[tid]; int n = 0; float bmax = 0.f;
        {
            const u16* e = sk_se + tid * (SK_Q + 1);
            if (e[0] == 0xFFFFu) { t_dense = true; p += (u64)sk_part * (BLOCK_SIZE / 2); n = BLOCK_SIZE / 2; }
            else { p += e[sk_part]; n = (int)e[sk_part + 1] - (int)e[sk_part]; }
            if (n > 0) bmax = sk_stm[tid];
        }
        t_tmax = sk_stm[tid];
#else
        const long long tok = QTOK(q_ids[tid]);
        const float w = q_ws[tid];
        u64 p = 0; int n = 0; float bmax = 0.f;
#ifdef FR_BOUNDS_PASS
        tiled_run(tok, (u32)(block_idx + BND_C0), &p, &n, &bmax, &t_dense);   // the block-max index's chunk
        t_scale = bmax;   // -DP1_U8: a dense run's scale
#else
        tiled_run(tok, (u32)block_idx, &p, &n, &bmax, &t_dense);
#endif
        if (n > 0) bmax = glb_tok_max[tok];   // no part maxima in skip indexes: the token's max bounds the part
        t_tmax = glb_tok_max[tok];
#endif
        t_p = p;
        t_n = n;
        t_w = w;
        t_bmax = bmax;
    }
#if defined(FR_BOUNDS_PASS) && BLOCK_SIZE % 4 == 0
    {
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        float4* s4 = (float4*)shr_scores;
        for (int i = tid; i < BLOCK_SIZE / 4; i += ST) s4[i] = z;
    }
#elif THREAD_SIZE % 4 == 0
    {
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        float4* s4 = (float4*)shr_scores;
#pragma unroll
        for (int i = 0; i < THREAD_SIZE / 4; ++i) s4[(THREAD_SIZE / 4) * tid + i] = z;
    }
#else
    if (tid < ACTIVE_THREADS) {
#pragma unroll
        for (int i = 0; i < THREAD_SIZE; ++i) shr_scores[tid * THREAD_SIZE + i] = 0.f;
    }
#endif
    if (tid == 0) {
        *shr_threshold = th0;
        *shr_ub_block = 0.f;
        *shr_ub_range = 0.f;
    }
    if (tid < nqt) {
        shr_pptr[tid] = t_p;
        shr_prem[tid] = (short)(t_dense && t_n > 0 ? -t_n : t_n);   // dense runs: minus their word count
#ifdef P1_U8
        shr_w[tid] = t_dense ? t_w * t_scale * P1_U8_SCALE : t_w;   // a dense run's codes are in units of its scale / 255
#else
        shr_w[tid] = t_w;
#endif
#ifdef FR_BOUNDS_PASS
        ((float*)(smem + SMEM_PIPE + 4 * NUM_THREADS))[tid] = t_tmax * t_w;   // for the bound range below (shr_cp, not built yet)
#endif
    }
#ifdef FR_BOUNDS_PASS
#ifndef P1_PIPE
#error "bm phase 1 (-DFR_BOUNDS_PASS) needs -DP1_PIPE"
#endif
    // phase 1: one barrier, then warp 0 alone sums the bound range and lists the terms (the other warps only wait)
    unsigned short* shr_dl = (unsigned short*)(smem + SMEM_PIPE);                // dense terms, query order
    unsigned short* shr_st = (unsigned short*)(smem + SMEM_PIPE + 2 * NUM_THREADS);   // sparse terms, query order
    int* shr_cp = (int*)(smem + SMEM_PIPE + 4 * NUM_THREADS);   // exclusive prefix of the sparse terms' chunk counts
    __shared__ int shr_nd, shr_ns;
    float ub_range = 0.f;   // (scan's phase 2 below, never reached here)
    __syncthreads();
    if (warp == 0) {
        // the query's bound range (the score histogram's), in a fixed order, from the setup's tok.max x weight
        // products
        float rr = 0.f;
        const float* tw = (const float*)shr_cp;   // (read here, before the chunk prefix is built over it)
        for (int i = lane; i < nqt; i += 32) rr += tw[i];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) rr += __shfl_xor_sync(FULL_MASK, rr, o);
        if (lane == 0 && block_idx == 0) glb_ub_range[q] = rr;
        // the dense and the sparse terms of this chunk, each in query order, and the sparse terms' 64-entry chunks
        int nd = 0, ns = 0, cp = 0;
        const unsigned lt = (1u << lane) - 1u;
        for (int b = 0; b < nqt; b += 32) {
            const int t = b + lane;
            const int n = t < nqt ? shr_prem[t] : 0;
            const unsigned md = __ballot_sync(FULL_MASK, n < 0), ms = __ballot_sync(FULL_MASK, n > 0);
            const int c = n > 0 ? (n + 63) >> 6 : 0;
            int inc = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(FULL_MASK, inc, o); if (lane >= o) inc += y; }
            if (n < 0) shr_dl[nd + __popc(md & lt)] = t;
            if (n > 0) { const int k = ns + __popc(ms & lt); shr_st[k] = t; shr_cp[k] = cp + inc - c; }
            nd += __popc(md); ns += __popc(ms); cp += __shfl_sync(FULL_MASK, inc, 31);
        }
        if (lane == 0) { shr_nd = nd; shr_ns = ns; shr_cp[ns] = cp; }
    }
    __syncthreads();
#else
    const int any_dense = __syncthreads_or(t_dense && t_n > 0);
    float ub_block = t_bmax * t_w, ub_range = t_tmax * t_w;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        ub_block += __shfl_down_sync(FULL_MASK, ub_block, o);
        ub_range += __shfl_down_sync(FULL_MASK, ub_range, o);
    }
    if (lane == 0 && ub_range > 0.f) {
        atomicAdd(shr_ub_block, ub_block);
        atomicAdd(shr_ub_range, ub_range);
    }
    __syncthreads();
    if (tid == 0 && block_idx == 0) glb_ub_range[q] = *shr_ub_range;
#endif
#ifdef FR_BOUNDS_PASS
    if (shr_nd + shr_ns == 0) {   // no query term in this chunk: its blocks' bounds are 0, in any order
        for (int i = tid; i < BLOCK_SIZE; i += ST) {
            const int b = block_idx * BLOCK_SIZE + i - BND_SHIFT;   // this retriever's block
            if (b >= 0 && b < bnd_num_blocks) glb_bnd_ent[(u64)q * bnd_num_blocks + b] = (u64)b;
        }
        return;
    }
#else
    if (*shr_ub_block <= *shr_threshold) {
        if (tid == 0 && *shr_ub_block > 0.f) atomicAdd(glb_skipped + q, 1u);
        SCAN_NEXT;
    }
#endif

#if defined(P1_PIPE)
    {
        // pass1 with P1_PIPE terms' loads in flight (the serial loops below wait for one term's loads at a time, ~0.75
        // us per term): dense terms are owner-computed in registers, each thread's words, every dense term in query
        // order (the same adds as the serial loop, so the bounds are bit-identical); the sparse terms' 64-entry chunks
        // are flattened over all terms and dealt to the warps, P1_PIPE chunks in flight per lane (shared atomics)
        const int nd = shr_nd, ns = shr_ns;
        constexpr int U = P1_PIPE;
        if (nd > 0) {
            // Dense runs: vectors of P1_V words (one load of 4 x P1_V bytes: 4 x P1_V blocks' u8 codes), vector
            // vi = pass x ST + tid of the chunk's NV owned by one thread, which adds every dense term's in query
            // order in registers. Runs start on any word, loads of 8 / 16 bytes must be aligned: a term's loads are
            // taken from the aligned address r = (run start mod P1_V) words before its vector, and the thread's last r
            // words come from the next vector, which lane + 1 loaded (shuffles; lane 31 loads it itself)
            constexpr int V = P1_V;
            constexpr int NV = BLOCK_SIZE / P1_EPW / V;
            for (int vi = tid; vi < NV; vi += ST) {
                float acc[P1_EPW * V];
#pragma unroll
                for (int j = 0; j < P1_EPW * V; ++j) acc[j] = 0.f;
                for (int d0 = 0; d0 < nd; d0 += U) {
                    u32 x[U][V], y[U][V];
                    u32 rr[U];
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        const int t = d0 + u < nd ? shr_dl[d0 + u] : -1;
                        const u64 p = t >= 0 ? shr_pptr[t] : 0ull;
                        const u32 r = (u32)p & (u32)(V - 1);
                        const u32* __restrict__ a = POSTB(glb_did, p) + (p - r) + (u64)vi * V;
                        rr[u] = r;
#pragma unroll
                        for (int j = 0; j < V; ++j) { x[u][j] = 0u; y[u][j] = 0u; }
                        if (t >= 0) {
                            p1_ldv(a, x[u]);
                            if (V > 1 && r && lane == 31) p1_ldv(a + V, y[u]);
                        }
                    }
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        if (d0 + u < nd) {
                            const float w = shr_w[shr_dl[d0 + u]];
                            const u32 r = rr[u];
                            u32 z[2 * V];
#pragma unroll
                            for (int j = 0; j < V; ++j) z[j] = x[u][j];
#pragma unroll
                            for (int j = 0; j < V; ++j) z[V + j] = 0u;
                            if (V > 1 && r) {   // (the same r in the whole CUDA block)
#pragma unroll
                                for (int j = 0; j + 1 < V; ++j) {
                                    const u32 nx = __shfl_down_sync(FULL_MASK, x[u][j], 1);
                                    z[V + j] = lane == 31 ? y[u][j] : nx;
                                }
                            }
#pragma unroll
                            for (int j = 0; j < V; ++j) {
                                u32 xx = z[j];
#pragma unroll
                                for (int k = 1; k < V; ++k) xx = r == (u32)k ? z[j + k] : xx;
#ifdef P1_U8
#pragma unroll
                                for (int b = 0; b < 4; ++b) acc[4 * j + b] += (float)((xx >> (8 * b)) & 0xffu) * w;
#else
                                const float c0 = h2f((u16)(xx & 0xffffu)) * w, c1 = h2f((u16)(xx >> 16)) * w;
                                if (xx & 0xffffu) acc[2 * j] += c0;
                                if (xx >> 16) acc[2 * j + 1] += c1;
#endif
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < P1_EPW * V; ++j) shr_scores[P1_EPW * V * vi + j] = acc[j];
            }
            __syncthreads();
        }
        if (ns > 0) {
            const int C = shr_cp[ns];
            constexpr u32 BMASK = BLOCK_SIZE - 1;
            // a sparse run's postings may come as a superset of this chunk's (whole bare runs and skip groups,
            // sk_range): keep those of the chunk
#if defined(FR_BOUNDS_PASS) && FR_TILE > BLOCK_SIZE
            const u32 p1_pb = ((u32)(block_idx + BND_C0) % (u32)TILE_BLOCKS) * (u32)BLOCK_SIZE;
#define P1_IN(x) ((((x) ^ p1_pb) & (u32)(FR_TILE - 1) & ~BMASK) == 0u)
#else
#define P1_IN(x) true
#endif
            for (int g0 = warp; g0 < C; g0 += (ST / 32) * U) {
                u32 xa[U], xb[U];
                float wu[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int g = g0 + u * (ST / 32);
                    xa[u] = 0u; xb[u] = 0u; wu[u] = 0.f;
                    if (g < C) {
                        int lo = 0, hi = ns - 1;   // the sparse term holding chunk g
                        while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (shr_cp[mid] <= g) lo = mid; else hi = mid - 1; }
                        const int t = shr_st[lo];
                        const int n = shr_prem[t];
                        const int i0 = (g - shr_cp[lo]) * 64 + 2 * lane;
                        const u64 p = shr_pptr[t];
                        const u32* __restrict__ post = POSTP(glb_did, p);
                        wu[u] = shr_w[t];
                        if ((p & 1ull) == 0 && i0 + 1 < n) {
                            const uint2 v = __ldg(reinterpret_cast<const uint2*>(post + i0)); xa[u] = v.x; xb[u] = v.y;
                        } else {
                            if (i0 < n) xa[u] = __ldg(post + i0);
                            if (i0 + 1 < n) xb[u] = __ldg(post + i0 + 1);
                        }
                    }
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    if (xa[u] && P1_IN(xa[u])) atomicAdd(shr_scores + (xa[u] & BMASK), h2f((u16)(xa[u] >> 16)) * wu[u]);
                    if (xb[u] && P1_IN(xb[u])) atomicAdd(shr_scores + (xb[u] & BMASK), h2f((u16)(xb[u] >> 16)) * wu[u]);
                }
            }
#undef P1_IN
        }
        __syncthreads();
    }
#else
    // dense runs first: each thread owns the documents of its words and adds every dense term in query order, so no
    // two threads add to the same document and no atomics are needed (the sparse runs below then use atomics)
    if (any_dense) {
        for (int t = 0; t < nqt; ++t) {
            const int n = shr_prem[t];
            if (n >= 0) continue;
            const u32* __restrict__ post = POSTP(glb_did, shr_pptr[t]);
            const float w = shr_w[t];
            for (int i = tid; i < -n; i += ST) {
                const u32 x = __ldg(post + i);
                const float c0 = h2f((u16)(x & 0xffffu)) * w, c1 = h2f((u16)(x >> 16)) * w;
                if (x & 0xffffu) shr_scores[2 * i] += c0;
                if (x >> 16) shr_scores[2 * i + 1] += c1;
            }
        }
        __syncthreads();
    }
    // accumulate: 64-posting chunks of all terms dealt round-robin to the 32 warps, two chunks in flight per lane. The
    // postings are interleaved u32s, (float16 impact bits << 16) | doc id (in-block in the docid layout, tile-local in
    // the tiled one: masked to the block); each lane loads two adjacent postings as one 8-byte uint2 when aligned
    int chunk_base = 0;
    for (int t = 0; t < nqt; ++t) {
        const int n = shr_prem[t];
        if (n > 0) {
            const u32* __restrict__ post = POSTP(glb_did, shr_pptr[t]);
            const float w = shr_w[t];
            const int nchunks = (n + 63) >> 6;
            const bool aligned = (shr_pptr[t] & 1ull) == 0;
            int c = (warp - (chunk_base & 31) + 32) & 31;
            while (c < nchunks) {
                const int i0 = c * 64 + 2 * lane;
                const int i1 = i0 + (ST / 32) * 64;
                u32 a0 = 0, b0 = 0, a1 = 0, b1 = 0;
                const bool v0 = i0 < n, v1 = i1 < n;
                if (aligned && i0 + 1 < n) {
                    const uint2 x = __ldg(reinterpret_cast<const uint2*>(post + i0)); a0 = x.x; b0 = x.y;
                } else if (v0) {
                    a0 = __ldg(post + i0);
                    if (i0 + 1 < n) b0 = __ldg(post + i0 + 1);
                }
                if (aligned && i1 + 1 < n) {
                    const uint2 x = __ldg(reinterpret_cast<const uint2*>(post + i1)); a1 = x.x; b1 = x.y;
                } else if (v1) {
                    a1 = __ldg(post + i1);
                    if (i1 + 1 < n) b1 = __ldg(post + i1 + 1);
                }
                constexpr u32 BMASK = BLOCK_SIZE - 1;   // tile-local doc id -> position in this block
#if FR_TILE > BLOCK_SIZE && !SK_SCAN_TILE
                // a bare run comes whole (no search for the part's range): keep the postings of this part
                const u32 sk_pb = ((u32)block_idx % (u32)SK_Q) * (u32)BLOCK_SIZE;
#define SK_IN(x) ((((x) ^ sk_pb) & (u32)(FR_TILE - 1) & ~BMASK) == 0u)
#else
#define SK_IN(x) true
#endif
                if (v0) {
                    const float c = h2f((u16)(a0 >> 16)) * w;
                    if (SK_IN(a0)) atomicAdd(shr_scores + (a0 & BMASK), c);
                    if (i0 + 1 < n && SK_IN(b0)) atomicAdd(shr_scores + (b0 & BMASK), h2f((u16)(b0 >> 16)) * w);
                }
                if (v1) {
                    const float c = h2f((u16)(a1 >> 16)) * w;
                    if (SK_IN(a1)) atomicAdd(shr_scores + (a1 & BMASK), c);
                    if (i1 + 1 < n && SK_IN(b1)) atomicAdd(shr_scores + (b1 & BMASK), h2f((u16)(b1 >> 16)) * w);
                }
#undef SK_IN
                c += 2 * (ST / 32);
            }
            chunk_base += nchunks;
        }
    }
    __syncthreads();
#endif  // P1_PIPE

#ifdef FR_BOUNDS_PASS
    {
        // bm phase 1: the "documents" are bm's blocks and their scores are the blocks' bounds. All of them are kept,
        // as the units' entries
        {
            // group order: groups of 32 consecutive blocks (one warp's keys for a given m), each group's largest entry
            // moved to its first slot; a unit's groups ranked by that largest, descending (ties by group index), and
            // written one after another, only their entries inside the index (a group past num_blocks is empty, the one
            // across it is short). Every window of 32 entries then holds a group start, so the traversal may stop a unit
            // at the first claim with no entry above the threshold. The keys are (bound bits << 32 | block), KPT per
            // thread (key i = tid + 1024 m)
            constexpr int KPT = BLOCK_SIZE >= ST ? BLOCK_SIZE / ST : 1;
            constexpr int NG = BLOCK_SIZE / 32;   // the host uses group order only with units >= 32 blocks
            const int G = bnd_unit >> 5;                              // groups per unit
            const int b0 = (int)block_idx * BLOCK_SIZE - BND_SHIFT;   // this retriever's block of the chunk's first
            u32* gk = (u32*)(smem + SMEM_SB);                         // group maxima (bound bits) [NG]
            int* gpos = (int*)(smem + SMEM_SB + 4 * NG);              // group write offsets in its unit [NG]
            // a key is the bound's bits (non-negative floats: their order), 0 for blocks outside this retriever's range
            // (tile ranges: the block-max index goes on; they sort last and are not written; blocks before the range
            // fill whole units: the host keeps units that divide BND_SHIFT). A group is one warp's keys for a given m:
            // its largest goes to lane 0 (the first of several: lane L), which takes L's place
            u32 kb[KPT];
            int sl[KPT];   // the lane whose block this thread's entry carries
#pragma unroll
            for (int m = 0; m < KPT; ++m) {
                const int i = tid + m * ST, b = b0 + i;
                kb[m] = (i < BLOCK_SIZE && b >= 0 && b < bnd_num_blocks) ? __float_as_uint(shr_scores[i]) : 0u;
                u32 mx = kb[m];
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) mx = max(mx, __shfl_xor_sync(FULL_MASK, mx, o));
                const int L = __ffs(__ballot_sync(FULL_MASK, kb[m] == mx)) - 1;
                const u32 k0 = __shfl_sync(FULL_MASK, kb[m], 0);
                sl[m] = lane;
                if (lane == 0) { kb[m] = mx; sl[m] = L; }
                else if (lane == L) { kb[m] = k0; sl[m] = 0; }
                if (lane == 0 && i < BLOCK_SIZE) gk[i >> 5] = mx;
            }
            __syncthreads();
            // a unit's groups ranked by their largest, descending (ties by group index), written one after another,
            // only their entries inside the index (a group past num_blocks is empty, the one across it is short)
            for (int g = tid; g < NG; g += ST) {
                const int base = g & ~(G - 1);
                const u32 x = gk[g];
                int off = 0;
                for (int h = base; h < base + G; ++h) {
                    const u32 y = gk[h];
                    if ((y > x || (y == x && h < g)) && b0 + 32 * h >= 0) off += max(0, min(32, bnd_num_blocks - (b0 + 32 * h)));
                }
                gpos[g] = off;
            }
            __syncthreads();
            u64* ent = glb_bnd_ent + (u64)q * bnd_num_blocks;
#pragma unroll
            for (int m = 0; m < KPT; ++m) {
                const int i = tid + m * ST;
                if (i < BLOCK_SIZE && b0 + i >= 0 && b0 + i < bnd_num_blocks) {
                    const int g = i >> 5;
                    ent[b0 + (g & ~(G - 1)) * 32 + gpos[g] + (i & 31)] = ((u64)kb[m] << 32) | (u32)(b0 + (i & ~31) + sl[m]);
                }
            }
        }
        return;
    }
#endif
    // PHASE 2: scores -> registers (the fresh threshold load is issued first, so that it overlaps the copy)
    float th1 = 0.f;
    if (tid == 0) th1 = __ldcg(glb_threshold + q);
    float sc[THREAD_SIZE];
#if THREAD_SIZE % 4 == 0
    {
        const float4* s4 = (const float4*)(shr_scores + tid * THREAD_SIZE);
#pragma unroll
        for (int i = 0; i < THREAD_SIZE / 4; ++i) {
            const float4 a = s4[i];
            sc[4 * i] = a.x; sc[4 * i + 1] = a.y; sc[4 * i + 2] = a.z; sc[4 * i + 3] = a.w;
        }
    }
#else
#pragma unroll
    for (int i = 0; i < THREAD_SIZE; ++i) sc[i] = (tid < ACTIVE_THREADS) ? shr_scores[tid * THREAD_SIZE + i] : 0.f;
#endif
    if (glb_deleted) {   // soft deletes: a deleted document never enters the histogram or the candidates
        const u32 d0 = (u32)block_idx * BLOCK_SIZE + (u32)tid * THREAD_SIZE;
#pragma unroll
        for (int i = 0; i < THREAD_SIZE; ++i)
            if (sc[i] > 0.f && ((__ldg(glb_deleted + ((d0 + i) >> 5)) >> ((d0 + i) & 31u)) & 1u)) sc[i] = 0.f;
    }
    ub_range = *shr_ub_range;
    __syncthreads();
    for (int i = tid; i < HIST_SIZE; i += NUM_THREADS) shr_hist[i] = 0u;
    if (tid == 0) *shr_threshold = th1;
    __syncthreads();
    float t = *shr_threshold;
    if (num_results > 0) {  // top-k; num_results <= 0 keeps every scored document (exhaustive, threshold stays 0)
        const float inv_width = (float)NUM_FINE / ub_range;
        int cl = 0;
#pragma unroll
        for (int i = 0; i < THREAD_SIZE; ++i) {
            const float s = sc[i];
            if (s > 0.f && s >= t) {
                int f = min((int)(s * inv_width), NUM_FINE - 1);
                atomicAdd(shr_hist + f, 1u);
                atomicAdd(shr_hist + NUM_FINE + (f / FINE_PER_COARSE), 1u);
                ++cl;
            }
        }
        const int cthreads = __syncthreads_count(cl);   // threads holding a competitive doc
        for (int i = tid; i < HIST_SIZE; i += NUM_THREADS) {
            const u32 v = shr_hist[i];
            if (v != 0u) atomicAdd(hist + i, v);
        }
        // The flush always happens (fr_select_topk needs the complete histogram after the launch), but the
        // threshold is re-derived from the global histogram only on every SCAN_RECOMPUTE-th block and on blocks
        // with many competitive docs, and without a fence. Both only leave the live threshold lower than it could
        // be, never wrong: a threshold derived from any subset of the scored docs is a lower bound on the k-th score.
        if ((block_idx % SCAN_RECOMPUTE) == 0 || cthreads >= SCAN_RECOMPUTE_MIN) {
            if (warp == 0) {
                const float t_new = hist_threshold(hist, ub_range, num_results);
                if (lane == 0 && t_new > t) {
                    atomic_max_float_nonneg(glb_threshold + q, t_new);
                    *shr_threshold = t_new;
                }
            }
            __syncthreads();
            t = *shr_threshold;
        }
    }

    // PHASE 3: compact the competitive scores and append them to the query's candidate buffer
    int compet = 0;
#pragma unroll
    for (int i = 0; i < THREAD_SIZE; ++i) compet += (sc[i] > 0.f && sc[i] >= t) ? 1 : 0;
    int prefix = warp_prefix_sum(compet);
    if (lane == 31) shr_prefix[warp] = (u32)prefix;
    __syncthreads();
    if (warp == 0) shr_prefix[lane] = (u32)warp_prefix_sum((int)shr_prefix[lane]);
    __syncthreads();
    const u32 total = shr_prefix[NUM_WARPS - 1];
    if (total == 0u) SCAN_NEXT;
    if (warp > 0) prefix += (int)shr_prefix[warp - 1];
    prefix -= compet;
    // the compacted doc ids (u16 from SMEM_CDIDS) reach shr_prefix (SMEM_PREFIX) past (SMEM_PREFIX - SMEM_CDIDS) / 2
    // of them: every warp has read its offset first
    if (total > (u32)(SMEM_PREFIX - SMEM_CDIDS) / 2u) __syncthreads();
#if SK_SCAN_TILE
    // scan by tile: they would also run into the tile's run table (SMEM_SK), which the tile's next parts still read,
    // past SK_CDIDS of them: a larger append is written straight from the registers instead
    constexpr u32 SK_CDIDS = (SMEM_SK - SMEM_CDIDS) / 2;
    const bool direct = total > SK_CDIDS;
#else
    constexpr bool direct = false;
#endif
    if (compet > 0 && !direct) {
        const int ptr = tid * THREAD_SIZE;
#pragma unroll
        for (int i = 0; i < THREAD_SIZE; ++i) {
            if (sc[i] > 0.f && sc[i] >= t) {
                shr_scores[prefix] = sc[i];
                shr_cdids[prefix] = (u16)(ptr + i);
                ++prefix;
            }
        }
    }
    __syncthreads();
    const u32 base = cand_begin<NUM_THREADS>(total, glb_cand_count + q, glb_cand_lock + q, cand_scores, cand_dids,
                                             (u32)cand_stride, num_results, glb_threshold + q, shr_cand);
    const u32 did_offset = (u32)block_idx * BLOCK_SIZE;
    if (direct) {
        u32 j = base + (u32)prefix;
        const u32 d0 = did_offset + (u32)(tid * THREAD_SIZE);
#pragma unroll
        for (int i = 0; i < THREAD_SIZE; ++i) {
            if (sc[i] > 0.f && sc[i] >= t) {
                cand_scores[j] = sc[i];
                cand_dids[j] = d0 + (u32)i;
                ++j;
            }
        }
    } else {
        for (u32 i = tid; i < total; i += NUM_THREADS) {
            cand_scores[base + i] = shr_scores[i];
            cand_dids[base + i] = (u32)shr_cdids[i] + did_offset;
        }
    }
    cand_end(glb_cand_lock + q);
#if SK_SCAN_TILE
    }   // the tile's next part
#endif
#undef SCAN_NEXT
}

// =====================================================================================================================
// algorithm='bm' (compiled only when a claim holds at least one block)
#if BLOCK_SIZE <= BM_DOCS

__device__ __forceinline__ void bm_query(const float* glb_query, int batch_size, int q,
                                          const float** ids, const float** ws, int* nqt) {
    const int q_start = (int)glb_query[q];
    *nqt = (int)glb_query[q + 1] - q_start;
    const int ntot = (int)glb_query[batch_size];
    *ids = glb_query + batch_size + 1 + q_start;
    *ws = glb_query + batch_size + 1 + ntot + q_start;
}


// unit-ordered traversal: grid (B), 1024 threads. Orders the query's units by their largest block bound (the first of
// the unit's entries in phase 1's group order), descending: glb_order[q][r] = (bound bits << 32) | unit, glb_nranks[q]
// = units with a bound > 0
extern "C" __global__ void __launch_bounds__(1024) fr_bm_usort(
    const u64* __restrict__ glb_ent, int num_blocks, int unit, int nunits, u64* glb_order, u32* glb_nranks)
{
    {
        // counting sort over BM_USORT_BINS bins of the bound relative to the query's largest (one bin per thread): the
        // units with a bound > 0, by descending bin, any order within a bin. The order is only the traversal's
        // schedule (each of its CUDA blocks checks its own unit's bound against the live threshold), so bins are
        // enough
        constexpr int NB_ = BM_USORT_BINS, KPT = BM_UNITS_MAX / 1024;
        __shared__ u32 hist[NB_], wsum[32];
        __shared__ float wmax[32], smax;
        const int q = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        u64 k[KPT];
        float mx = 0.f;
#pragma unroll
        for (int m = 0; m < KPT; ++m) {
            const int i = tid + m * 1024;
            k[m] = i < nunits ? ((glb_ent[(u64)q * num_blocks + (u64)i * unit] >> 32) << 32) | (u32)i : 0ull;
            mx = fmaxf(mx, __uint_as_float((u32)(k[m] >> 32)));
        }
        hist[tid] = 0u;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL_MASK, mx, o));
        if (lane == 0) wmax[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            float m2 = wmax[lane];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(FULL_MASK, m2, o));
            if (lane == 0) smax = m2;
        }
        __syncthreads();
        const float sc = smax > 0.f ? (float)NB_ / smax : 0.f;
        int d[KPT];
#pragma unroll
        for (int m = 0; m < KPT; ++m) {
            const float v = __uint_as_float((u32)(k[m] >> 32));
            d[m] = v > 0.f ? NB_ - 1 - min((int)(v * sc), NB_ - 1) : -1;   // descending: the largest bound in bin 0
            if (d[m] >= 0) atomicAdd(hist + d[m], 1u);
        }
        __syncthreads();
        const u32 c = hist[tid];
        const int incl = warp_prefix_sum((int)c);
        if (lane == 31) wsum[warp] = (u32)incl;
        __syncthreads();
        if (warp == 0) wsum[lane] = (u32)warp_prefix_sum((int)wsum[lane]);
        __syncthreads();
        hist[tid] = (u32)(incl - (int)c) + (warp > 0 ? wsum[warp - 1] : 0u);
        if (tid == 0) glb_nranks[q] = wsum[31];
        __syncthreads();
#pragma unroll
        for (int m = 0; m < KPT; ++m)
            if (d[m] >= 0) glb_order[(u64)q * nunits + atomicAdd(hist + d[m], 1u)] = k[m];
    }
}

// grid (B): the packed batch [B+1 offsets][N ids][N weights] (N at [B]) pulled from pinned host memory (device-mapped)
// into glb_query: replaces a host-to-device copy node, one PCIe round trip less
extern "C" __global__ void __launch_bounds__(1024) fr_bm_reset(const float* hst_query, float* glb_query)
{
    const int q = blockIdx.x;
    __shared__ int shr_n;
    if (threadIdx.x == 0) shr_n = (int)hst_query[gridDim.x];
    __syncthreads();
    const int words = (int)gridDim.x + 1 + 2 * shr_n;
    for (int i = q * 1024 + (int)threadIdx.x; i < words; i += (int)gridDim.x * 1024) glb_query[i] = hst_query[i];
}

#define BM_PMASK ((1ull << 44) - 1ull)     // bm items: first word (44 bits) | words << 44
// posting range of token t in block b
__device__ __forceinline__ bool bm_lookup(long long t, u32 b, u64* p, int* n, bool* dense)
{
    *dense = false;
    float mx;
    return tiled_run(t, b, p, n, &mx, dense);
}

// the runs of a query's nqt terms (token ids in toks, or from the packed query q_ids) in tile `tile`, for a claim or a
// unit within it: each run's place in ha (its start in the tile, or a skiplist run's skiplist start in the tile's skip
// words: its header word holds the run's start), its words in hw, the tile's first post and skip words in base[0..1]
__device__ __forceinline__ void bm_hoist(int nqt, const int* toks, const float* q_ids, u32 tile, u32* ha,
                                         unsigned short* hw, u64* base) {
    for (int i = threadIdx.x; i < nqt; i += BM_THREADS) {
        const long long tok = toks ? (long long)toks[i] : QTOK(q_ids[i]);
        u32 a, so;
        const u32 w = sk_lookup_s(tok, tile, &a, &so);
        ha[i] = sk_klog(w) != SK_BARE ? so : a; hw[i] = (unsigned short)w;
    }
    if (threadIdx.x == 0) { base[0] = __ldg(c_tiled.tile_ptr + tile); base[1] = __ldg(c_tiled.skip_ptr + tile); }
}

// ---- scoring of one claim: the claim's (block, term) items in chunks of BM_ITEM_CAP. All
// pointer lookups of a chunk run in parallel (BM_IPT items per thread), then a block-wide exclusive prefix of their
// posting counts, then the chunk's postings are dealt to all threads in order (consecutive threads read consecutive
// postings), BM_UNROLL loads in flight per thread, each posting's item read from the window's owner map. Scores
// accumulate in shr_sc (slot x BLOCK_SIZE + position in block), zeroed by the caller.
__device__ __forceinline__ void bm_score_claim(
    const int nb, const int nqt, const int* shr_tok, const u32* shr_blk, const float* shr_w, float* shr_sc,
    u64* shr_ip, u32* shr_ipre, u32* shr_im, unsigned short* shr_own, u32* shr_prefix,
    const u16* __restrict__ glb_did,
    unsigned short* sk_hw = nullptr, u64* sk_basep = nullptr, bool sk_hoist = false)   // skip: the runs' words, the tile's
                                                                                          // first post and skip words
                                                                                          // ([2]), loaded (sk_hoist)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if BLOCK_SIZE != 64   // skip bm blocks are the 64-doc buckets (the host checks); other modules never call this
    __trap();
#endif
    // the claim's blocks (all in one unit of <= BM_UNIT_MAX blocks) over [their first, their last]: slot + 1 per
    // block (postings are routed by it) and a bitmap (which claimed block owns a skip group). With the claim in one
    // tile, every term's run is loaded once (bm_hoist: here, or by the traversal once for its whole unit: sk_hoist):
    // shr_tok is overwritten with each run's place (its start in the tile, or its skiplist's start in the tile's skip
    // words: the skiplist's header word holds the run's start) and sk_hw with its words
    static_assert(BM_GROUP <= 255, "skip items route postings through a u8 slot map");
    __shared__ unsigned char sk_map[SK_SPAN];
    __shared__ u32 sk_bits[SK_SPAN / 32];
    __shared__ u32 sk_bmin, sk_bmax;
    u32* sk_ha = reinterpret_cast<u32*>(const_cast<int*>(shr_tok));
    if (tid == 0) { sk_bmin = 0xFFFFFFFFu; sk_bmax = 0u; }
    for (int j = tid; j < SK_SPAN; j += BM_THREADS) sk_map[j] = 0;
    for (int j = tid; j < SK_SPAN / 32; j += BM_THREADS) sk_bits[j] = 0u;
    __syncthreads();
    for (int sl = tid; sl < nb; sl += BM_THREADS) { atomicMin(&sk_bmin, shr_blk[sl]); atomicMax(&sk_bmax, shr_blk[sl]); }
    __syncthreads();
    if (sk_bmax - sk_bmin >= SK_SPAN) __trap();
    const u32 sk_t0 = sk_bmin / TILE_BLOCKS;
    const bool sk_one = sk_bmax / TILE_BLOCKS == sk_t0;
    for (int sl = tid; sl < nb; sl += BM_THREADS) {
        const u32 x = shr_blk[sl] - sk_bmin;
        sk_map[x] = (unsigned char)(sl + 1);
        atomicOr(sk_bits + (x >> 5), 1u << (x & 31u));
    }
    if (sk_one && !sk_hoist) bm_hoist(nqt, shr_tok, nullptr, sk_t0, sk_ha, sk_hw, sk_basep);
    __syncthreads();
    const u32 sk_b0 = sk_bmin, sk_bspan = sk_bmax - sk_bmin;
    const u64 sk_tbase = sk_basep[0];   // (the tile's first skip word, sk_basep[1], is read where it is used: one register
                                        // pair less across the claim, which keeps the traversal at 64 registers unspilled)
    // any claimed block in [lo, gb) (global block ids, lo <= gb, gb claimed)?
    auto sk_before = [&](u32 lo, u32 gb) -> bool {
        if (lo <= sk_b0) return gb != sk_b0;
        u32 a = lo - sk_b0;
        const u32 b = gb - sk_b0;
        while (a < b) {
            const u32 wi = a >> 5, hi = min(b, (wi + 1u) << 5);
            u32 m = sk_bits[wi] >> (a & 31u);
            if (hi - a < 32u) m &= (1u << (hi - a)) - 1u;
            if (m) return true;
            a = hi;
        }
        return false;
    };
        const int items = nb * nqt;
        for (int c0 = 0; c0 < items; c0 += BM_ITEM_CAP) {
            const int cnt = min(BM_ITEM_CAP, items - c0);
            int nloc[BM_IPT];
            int local = 0;
            // an item (block, term) is: a dense run's block; or, when no claimed block before it shares its skip
            // group (a bare run: its tile), the whole group, whose postings are routed by block while scoring. Only
            // those owners load the group's two skiplist entries; nothing is searched
#pragma unroll
            for (int j = 0; j < BM_IPT; ++j) {
                const int i = tid * BM_IPT + j;
                int n = 0;
                if (i < cnt) {
                    const int ig = c0 + i, slot = ig / nqt, ti = ig - slot * nqt;
                    const u32 gb = shr_blk[slot], tile = gb / TILE_BLOCKS, lb = gb - tile * TILE_BLOCKS;
                    // the run's place (bm_hoist: its start in the tile, or its skiplist's in the tile's skip words) and
                    // words: hoisted (sk_one), else looked up for this item
                    u32 w, ha;
                    if (sk_one) { w = sk_hw[ti]; ha = sk_ha[ti]; }
                    else {
                        u32 so;
                        w = sk_lookup_s(shr_tok[ti], tile, &ha, &so);
                        if (sk_klog(w) != SK_BARE) ha = so;
                    }
                    u64 base = (sk_one ? sk_tbase : __ldg(c_tiled.tile_ptr + tile)) + ha;
                    u64 p = 0;
                    u32 im = 0x40000000u | ((tile - sk_t0) << 8) | (u32)ti;
                    if (w == (u32)SK_DENSEW) {
                        p = base + (u64)lb * 32u; n = 32;
                        im = 0x80000000u | ((u32)slot << 8) | (u32)ti;
                    } else if (w) {
                        const u32 kl = sk_klog(w);
                        if (kl == SK_BARE) {   // the whole run, owned by its tile's first claimed block
                            if (!sk_before(tile * TILE_BLOCKS, gb)) { p = base; n = (int)w; }
                        } else {
                            const u32 jg = lb >> kl;
                            if (!sk_before(tile * TILE_BLOCKS + (jg << kl), gb)) {
                                // its skiplist, at ha in the tile's skip words: the header (the run's start in the tile)
                                // and the group's two entries, loaded together
                                const u32* hs = c_tiled.skip + (sk_one ? sk_basep[1] : __ldg(c_tiled.skip_ptr + tile)) + ha;
                                const u16* e = reinterpret_cast<const u16*>(hs + 1);
                                const u32 g0 = jg ? __ldg(e + jg - 1u) : 0u;
                                const u32 g1 = jg + 1u < ((u32)SK_NB >> kl) ? __ldg(e + jg) : w;
                                p = base - ha + __ldg(hs) + g0; n = (int)(g1 - g0);
                            }
                        }
                    }
                    // the item's words -> its 8-byte pairs, from the even word at or before its first
                    shr_ip[i] = p | ((u64)n << 44);
                    if (n > 0) n = (int)(((u32)(p & 1ull) + (u32)n + 1u) >> 1);
                    shr_im[i] = im;
                }
                nloc[j] = n;
                local += n;
            }
            const int incl = warp_prefix_sum(local);
            if (lane == 31) shr_prefix[warp] = (u32)incl;
            __syncthreads();
            if (warp == 0) {
                const int wi = warp_prefix_sum(lane < BM_WARPS ? (int)shr_prefix[lane] : 0);
                if (lane < BM_WARPS) shr_prefix[lane] = (u32)wi;
            }
            __syncthreads();
            int base = incl - local + (warp > 0 ? (int)shr_prefix[warp - 1] : 0);
#pragma unroll
            for (int j = 0; j < BM_IPT; ++j) {
                const int i = tid * BM_IPT + j;
                if (i < cnt) shr_ipre[i] = (u32)base;
                base += nloc[j];
            }
            const int total = (int)shr_prefix[BM_WARPS - 1];
            __syncthreads();
            // every thread runs every window (the owner map needs the whole CUDA block at its barriers)
            for (int w0 = 0; w0 < total; w0 += BM_UNROLL * BM_THREADS) {
                const int g0 = w0 + tid;
                int own[BM_UNROLL];
                {
                    // owner map of the window [w0, w0 + BM_WIN): each non-empty item marks its first posting (the
                    // item straddling w0 marks slot 0), then a block-wide max-scan fills the gaps: item indices grow
                    // with their first posting, so the largest index marked at or before a slot owns it
                    unsigned short* own_map = shr_own;
                    for (int j = tid; j < BM_WIN; j += BM_THREADS) own_map[j] = 0;
                    __syncthreads();
#pragma unroll
                    for (int j = 0; j < BM_IPT; ++j) {
                        const int i = tid * BM_IPT + j;
                        if (i < cnt && nloc[j] > 0) {
                            const int s0 = (int)shr_ipre[i], e0 = s0 + nloc[j];
                            if (s0 >= w0 && s0 < w0 + BM_WIN) own_map[s0 - w0] = (unsigned short)i;
                            else if (s0 < w0 && e0 > w0) own_map[0] = (unsigned short)i;
                        }
                    }
                    __syncthreads();
                    constexpr int PER = BM_WIN / BM_THREADS;   // = BM_UNROLL
                    u32 v[PER], m = 0u;
#pragma unroll
                    for (int e = 0; e < PER; ++e) { m = max(m, (u32)own_map[tid * PER + e]); v[e] = m; }
                    u32 incl = m;
#pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        const u32 o = __shfl_up_sync(FULL_MASK, incl, d);
                        if (lane >= d) incl = max(incl, o);
                    }
                    if (lane == 31) shr_prefix[warp] = incl;
                    __syncthreads();
                    if (warp == 0) {
                        u32 x = lane < BM_WARPS ? shr_prefix[lane] : 0u;
#pragma unroll
                        for (int d = 1; d < 32; d <<= 1) {
                            const u32 o = __shfl_up_sync(FULL_MASK, x, d);
                            if (lane >= d) x = max(x, o);
                        }
                        if (lane < BM_WARPS) shr_prefix[lane] = x;
                    }
                    __syncthreads();
                    u32 carry = __shfl_up_sync(FULL_MASK, incl, 1);
                    if (lane == 0) carry = 0u;
                    if (warp > 0) carry = max(carry, shr_prefix[warp - 1]);
#pragma unroll
                    for (int e = 0; e < PER; ++e) own_map[tid * PER + e] = (unsigned short)max(v[e], carry);
                    __syncthreads();
                }
                // each lane loads two adjacent postings as one 8-byte uint2: (float16 impact bits << 16) | doc id (in-block
                // for the docid layout, tile-local for the tiled one: masked to the block); in a dense run, word i holds
                // the impacts of the block's documents 2 i (low half) and 2 i + 1 (high half). A pair's word before the
                // item's first or past its last is dropped
                uint2 x2[BM_UNROLL];
                int pw[BM_UNROLL], pn[BM_UNROLL];
#pragma unroll
                for (int u = 0; u < BM_UNROLL; ++u) {
                    const int g = g0 + u * BM_THREADS;
                    own[u] = -1; pw[u] = 0; pn[u] = 0; x2[u] = make_uint2(0u, 0u);
                    if (g < total) {
                        const int lo = (int)shr_own[g - w0];
                        const int j = g - (int)shr_ipre[lo];
                        const u64 ip = shr_ip[lo], p = ip & BM_PMASK;
                        x2[u] = __ldg(reinterpret_cast<const uint2*>(POSTB(glb_did, p) + (p & ~1ull)) + j);   // (the side of p itself)
                        pw[u] = 2 * j - (int)(p & 1ull);   // the pair's first word in the item
                        pn[u] = (int)(ip >> 44);
                        own[u] = lo;
                    }
                }
#pragma unroll
                for (int u = 0; u < BM_UNROLL; ++u) {
                    if (own[u] < 0) continue;
                    const u32 m = shr_im[own[u]];
                    const float w = shr_w[m & 255u];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int i = pw[u] + h;
                        const u32 x = h ? x2[u].y : x2[u].x;
                        if (i < 0 || i >= pn[u]) continue;
                        float* sc = shr_sc + ((m >> 8) & 0x7fffffu) * BLOCK_SIZE;
                        if (m & 0x80000000u) {
                            if (x & 0xffffu) atomicAdd(sc + 2 * i, w * h2f((u16)(x & 0xffffu)));
                            if (x >> 16) atomicAdd(sc + 2 * i + 1, w * h2f((u16)(x >> 16)));
                            continue;
                        }
                        {   // a skip group's posting: to its block's slot, if the block is in the claim
                            const u32 doc = x & (u32)(FR_TILE - 1);
                            const u32 gi = (((m >> 8) & 0x3fffffu) + sk_t0) * TILE_BLOCKS + (doc >> 6) - sk_b0;
                            if (gi <= sk_bspan) {
                                const u32 sl = sk_map[gi];
                                if (sl) atomicAdd(shr_sc + (sl - 1u) * BLOCK_SIZE + (doc & 63u), w * h2f((u16)(x >> 16)));
                            }
                            continue;
                        }
                        atomicAdd(sc + (x & (u32)(BLOCK_SIZE - 1)), w * h2f((u16)(x >> 16)));
                    }
                }
            }
            __syncthreads();
        }
}

extern "C" __global__ void __launch_bounds__(BM_THREADS) fr_bm_traverse(
    const float* __restrict__ glb_query, int batch_size, const u16* __restrict__ glb_did,   // the tiled postings
    int num_blocks, const u64* __restrict__ glb_sorted,   // the units' order (fr_bm_usort)
    const u32* __restrict__ glb_nranks,
    float* glb_threshold, const float* __restrict__ glb_ub_range, u32* glb_hist, float* glb_cand_scores, u32* glb_cand_dids,
    u32* glb_cand_count, int num_results, int cand_stride, u32* glb_visited, u64* glb_cand_lock,
    const u32* __restrict__ glb_deleted,         // soft deletes (as fr_scan_traverse), else null
    const u64* __restrict__ glb_ent, int unit)   // every block's entry [B x num_blocks] (bound bits << 32 | block id,
                                                 //   each unit in group order by phase 1), blocks per unit
{
    extern __shared__ __align__(16) unsigned char bm_smem[];
    float* shr_sc = reinterpret_cast<float*>(bm_smem + BM_SM_SC);
    __shared__ u32 shr_blk[BM_GROUP];
    u64* shr_ip = reinterpret_cast<u64*>(bm_smem + BM_SM_IP);      // first posting of each item of the current chunk
    u32* shr_ipre = reinterpret_cast<u32*>(bm_smem + BM_SM_IPRE);  // exclusive prefix of the items' posting counts
    u32* shr_im = reinterpret_cast<u32*>(bm_smem + BM_SM_IM);      // dense run << 31 | slot << 8 | query term index
    u32* shr_oh = reinterpret_cast<u32*>(bm_smem + BM_SM_OH);      // claim histogram, then cand_begin's scratch
    unsigned short* shr_own = reinterpret_cast<unsigned short*>(bm_smem + BM_SM_OWN);   // owner map of a window
    __shared__ int shr_tok[BM_MAXT];
    __shared__ float shr_w[BM_MAXT];
    bool sk_hoist = false;
    __shared__ unsigned short sk_hw[BM_MAXT];   // skip: each query term's run words in the current tile
    __shared__ u64 sk_base[2];                  //   and the tile's first post and skip words

    __shared__ int shr_q, shr_nb;
    __shared__ float shr_t;
    __shared__ u32 shr_prefix[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // Unit order: grid (units x B, query fastest, as scan), CUDA block i takes rank
    // i / B of its query's units (descending largest block bound, fr_bm_usort), so the hardware schedules the most
    // promising units first. A CUDA block whose unit cannot beat the live threshold exits at once; otherwise it walks
    // the unit's entries (in phase 1's group order) with a cursor, BM_GROUP per claim, until a claim finds none
    __shared__ int shr_u, shr_un, shr_cur;   // the current unit, its block count, the cursor in its entries
    __shared__ unsigned shr_wbal[32];         // the claim fill: survivors per window of 32 entries,
    __shared__ int shr_wpre[32], shr_ncur;    //   their prefix, the next cursor
    if (tid == 0) {
        const int qq = (int)(blockIdx.x % (unsigned)batch_size);
        const u32 r = blockIdx.x / (unsigned)batch_size;
        const int nu = (num_blocks + unit - 1) / unit;
        int cu = -1;
        if (r < glb_nranks[qq]) {
            const u64 o = glb_sorted[(u64)qq * nu + r];
            if (__uint_as_float((u32)(o >> 32)) * BM_SLACK > __ldcg(glb_threshold + qq)) cu = (int)(u32)o;
        }
        shr_q = qq; shr_u = cu;
        if (cu >= 0) { shr_un = min(unit, num_blocks - cu * unit); shr_cur = 0; }
    }
    __syncthreads();
    if (shr_u < 0) return;
    {
        // skip: the unit lies in one tile (and this CUDA block has one query), so the query's terms, weights and runs
        // (start in the tile, words: shr_tok is the starts from here on) are loaded once, not per claim
        const u32 b0 = (u32)shr_u * (u32)unit, b1 = b0 + (u32)shr_un - 1u;
        sk_hoist = b0 / TILE_BLOCKS == b1 / TILE_BLOCKS;
        if (sk_hoist) {
            const int qq = shr_q;
            const int q_start = (int)glb_query[qq];
            const int nqt = (int)glb_query[qq + 1] - q_start;
            const int ntot = (int)glb_query[batch_size];
            const u32 tile = b0 / TILE_BLOCKS;
            bm_hoist(nqt, nullptr, glb_query + batch_size + 1 + q_start, tile, reinterpret_cast<u32*>(shr_tok), sk_hw, sk_base);
            for (int i = tid; i < nqt; i += BM_THREADS) shr_w[i] = glb_query[batch_size + 1 + ntot + q_start + i];
            __syncthreads();
        }
    }
    while (true) {
        if (shr_u < 0) break;
        // ---- one claim from the unit: its next (up to) BM_GROUP entries whose bound can beat the live threshold
        const int q = *(volatile int*)&shr_q;   // re-read per claim: q-derived pointers are not kept live
        if (tid == 0) { shr_t = __ldcg(glb_threshold + q); shr_nb = 0; }
        __syncthreads();
        const float tq = shr_t;
        const int cur = shr_cur;
        int e = 0;
        // phase 1 wrote each unit in group order: the entries that beat the threshold are anywhere in a window of 32,
        // so they are compacted; every window holds a group's start (its largest), so only a window with none ends
        // the unit
        if (BM_GROUP == 32 && unit <= 2 * BM_GROUP) {
            // group order, 32-block claims in small units (one or two windows): one window per claim, its entries above the threshold
            // compacted by warp 0; a window with none ends the unit (it holds a group's start, its largest)
            if (warp == 0) {
                u64 x = 0;
                if (cur + lane < shr_un) {
                    x = __ldg(glb_ent + (u64)q * num_blocks + (u64)shr_u * unit + cur + lane);
                    e = __uint_as_float((u32)(x >> 32)) * BM_SLACK > tq ? 1 : 0;
                }
                const unsigned bal = __ballot_sync(FULL_MASK, e);
                if (e) shr_blk[__popc(bal & ((1u << lane) - 1u))] = (u32)x;
                if (lane == 0) shr_ncur = cur + BM_GROUP < shr_un ? cur + BM_GROUP : shr_un;
            }
        } else {
            // the claim is filled with the next BM_GROUP (32) entries that beat the threshold, read
            // BM_THREADS at once (one per thread, a window of 32 per warp), in order. Every window of 32 entries holds a group's start
            // (its largest), so the first window with none ends the unit: nothing at or past it is taken
            const int pos = cur + tid;
            u64 x = 0;
            int ok = 0;
            if (pos < shr_un) {
                x = __ldg(glb_ent + (u64)q * num_blocks + (u64)shr_u * unit + pos);
                ok = __uint_as_float((u32)(x >> 32)) * BM_SLACK > tq ? 1 : 0;
            }
            const unsigned bal = __ballot_sync(FULL_MASK, ok);
            if (lane == 0) shr_wbal[warp] = bal;
            __syncthreads();
            if (warp == 0) {
                const bool live = lane < BM_THREADS / 32 && cur + 32 * lane < shr_un;   // this window has entries
                const int c = live ? __popc(shr_wbal[lane]) : 0;
                const unsigned zb = __ballot_sync(FULL_MASK, live && c == 0);
                const int z = zb ? __ffs(zb) - 1 : 32;                       // first window with none (32: none)
                const int cz = lane < z ? c : 0;
                int inc = cz;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(FULL_MASK, inc, o); if (lane >= o) inc += y; }
                shr_wpre[lane] = lane < z ? inc - cz : 1 << 30;              // windows at or past z take nothing
                // next cursor unless the 32nd survivor sets it below: past every window read, or the unit's end
                if (lane == 0) shr_ncur = (z < 32 || cur + BM_THREADS >= shr_un) ? shr_un : cur + BM_THREADS;
            }
            __syncthreads();
            if (ok) {
                const int rank = shr_wpre[warp] + __popc(bal & ((1u << lane) - 1u));
                if (rank < BM_GROUP) { shr_blk[rank] = (u32)x; e = 1; }
                if (rank == BM_GROUP - 1) shr_ncur = pos + 1;   // a full claim: the next one starts after its last
            }
        }
        const int ne = __syncthreads_count(e);
        if (tid == 0) {
            shr_nb = ne;
            shr_cur = ne > 0 ? shr_ncur : shr_un;
        }
        if (ne == 0) {   // the unit is spent
            if (tid == 0) shr_u = -1;
            __syncthreads();
            continue;
        }
        __syncthreads();
        const float t0 = shr_t;
        (void)glb_ub_range;
        const int q_start = (int)glb_query[q];
        const int nqt = (int)glb_query[q + 1] - q_start;
        const int ntot = (int)glb_query[batch_size];
        if (!sk_hoist) {
            for (int i = tid; i < nqt; i += BM_THREADS) {
                shr_tok[i] = (int)QTOK(glb_query[batch_size + 1 + q_start + i]);
                shr_w[i] = glb_query[batch_size + 1 + ntot + q_start + i];
            }
        }
        __syncthreads();
        const int nb = shr_nb;
        if (nb == 0) { __syncthreads(); continue; }
        if (tid == 0) atomicAdd(glb_visited + q, (u32)nb);
        for (int i = tid; i < nb * BLOCK_SIZE; i += BM_THREADS) shr_sc[i] = 0.f;
        for (int i = tid; i < HIST_SIZE; i += BM_THREADS) shr_oh[i] = 0u;
        __syncthreads();
        // ---- score the claim (bm_score_claim)
        bm_score_claim(nb, nqt, shr_tok, shr_blk, shr_w, shr_sc, shr_ip, shr_ipre, shr_im, shr_own, shr_prefix,
                          glb_did
                          , sk_hw, sk_base, sk_hoist
                          );
        // ---- histogram (shared, flushed once) -> threshold -> candidates
        u32* hist = glb_hist + (u64)q * HIST_SIZE;
        const float range = glb_ub_range[q];
        const float inv_width = (float)NUM_FINE / range;
        float t = t0;
        const int ndocs = nb * BLOCK_SIZE;
        if (glb_deleted) {   // soft deletes: a deleted document never enters the histogram or the candidates
            for (int i = tid; i < ndocs; i += BM_THREADS) {
                const u32 d = shr_blk[i / BLOCK_SIZE] * BLOCK_SIZE + (u32)(i % BLOCK_SIZE);
                if (shr_sc[i] > 0.f && ((__ldg(glb_deleted + (d >> 5)) >> (d & 31u)) & 1u)) shr_sc[i] = 0.f;
            }
            __syncthreads();
        }
        int any = 0;
        for (int i = tid; i < ndocs; i += BM_THREADS) {
            const float s = shr_sc[i];
            if (s > 0.f && s >= t) {
                const int f = min((int)(s * inv_width), NUM_FINE - 1);
                atomicAdd(shr_oh + f, 1u);
                atomicAdd(shr_oh + NUM_FINE + (f / FINE_PER_COARSE), 1u);
                any = 1;
            }
        }
        any = __syncthreads_or(any);
        if (!any) continue;
        for (int i = tid; i < HIST_SIZE; i += BM_THREADS) {
            const u32 v = shr_oh[i];
            if (v) atomicAdd(hist + i, v);
        }
        __threadfence();
        __syncthreads();
        if (warp == 0) {
            const float t_new = hist_threshold(hist, range, num_results);
            if (lane == 0) {
                if (t_new > t) atomic_max_float_nonneg(glb_threshold + q, t_new);
                shr_t = fmaxf(t_new, t);
            }
        }
        __syncthreads();
        t = shr_t;
        int compet = 0;
        for (int i = tid; i < ndocs; i += BM_THREADS) {
            const float s = shr_sc[i];
            compet += (s > 0.f && s >= t) ? 1 : 0;
        }
        int prefix = warp_prefix_sum(compet);
        if (lane == 31) shr_prefix[warp] = (u32)prefix;
        __syncthreads();
        if (warp == 0) {
            const int incl = warp_prefix_sum(lane < BM_WARPS ? (int)shr_prefix[lane] : 0);
            if (lane < BM_WARPS) shr_prefix[lane] = (u32)incl;
        }
        __syncthreads();
        const u32 total = shr_prefix[BM_WARPS - 1];
        if (total) {
            if (warp > 0) prefix += (int)shr_prefix[warp - 1];
            prefix -= compet;
            float* cs = glb_cand_scores + (u64)q * cand_stride;
            u32* cd = glb_cand_dids + (u64)q * cand_stride;
            // the claim's histogram (shr_oh) is merged and dead: it is cand_begin's scratch
            const u32 base = cand_begin<BM_THREADS>(total, glb_cand_count + q, glb_cand_lock + q, cs, cd, (u32)cand_stride,
                                                    num_results, glb_threshold + q, shr_oh);
            for (int i = tid; i < ndocs; i += BM_THREADS) {
                const float s = shr_sc[i];
                if (s > 0.f && s >= t) {
                    cs[base + prefix] = s;
                    cd[base + prefix] = shr_blk[i / BLOCK_SIZE] * BLOCK_SIZE + (u32)(i % BLOCK_SIZE);
                    ++prefix;
                }
            }
            cand_end(glb_cand_lock + q);
        }
        __syncthreads();
    }
}

// the traversal's dynamic shared memory, read by the host (flash_retr/cuda: CudaEngine._init_bm)
__device__ unsigned int c_bm_smem = BM_SM_BYTES;
#endif  // algorithm='bm'

// =====================================================================================================================
// Exhaustive results (scan, num_results=-1): every candidate of every query sorted on the device by (score desc, doc id
// asc) with an LSD radix sort over 4-bit digits of the key (0x7FFFFFFF - score bits) << 32 | doc id. Every pass is the
// counting sort (per-tile digit histograms -> exclusive prefix -> scatter) with a stable
// scatter so that the passes compose: fr_rs_keys builds the keys, then per digit fr_rs_hist / fr_rs_scan /
// fr_rs_scatter (ping-pong buffers), and fr_rs_unpack writes the sorted scores / doc ids back to the candidate
// buffers. Only the digits that can be non-zero are sorted (doc id bits, and the 31 score bits).
#define RS_DIGITS 16
#define RS_TILE 4096
#define RS_THREADS 256
#define RS_PER (RS_TILE / RS_THREADS)

extern "C" __global__ void __launch_bounds__(RS_THREADS) fr_rs_keys(
    const float* __restrict__ glb_cand_scores, const u32* __restrict__ glb_cand_dids, const u32* __restrict__ glb_cand_count,
    int cand_stride, u64* glb_keys)
{
    const int q = blockIdx.y;
    const u32 n = glb_cand_count[q];
    const u64 base = (u64)q * cand_stride;
    for (u32 i = blockIdx.x * RS_THREADS + threadIdx.x; i < n; i += gridDim.x * RS_THREADS)
        glb_keys[base + i] = ((u64)(0x7FFFFFFFu - __float_as_uint(glb_cand_scores[base + i])) << 32) | glb_cand_dids[base + i];
}

// grid (tiles, B): digit counts of one tile -> tile_hist[q][digit][tile]
extern "C" __global__ void __launch_bounds__(RS_THREADS) fr_rs_hist(
    const u64* __restrict__ glb_keys, const u32* __restrict__ glb_cand_count, int cand_stride, int ntiles, int shift,
    u32* glb_tile_hist)
{
    __shared__ u32 h[RS_DIGITS];
    const int q = blockIdx.y, tile = blockIdx.x, tid = threadIdx.x;
    const u32 n = glb_cand_count[q];
    if (tid < RS_DIGITS) h[tid] = 0u;
    __syncthreads();
    const u64* keys = glb_keys + (u64)q * cand_stride;
    const u32 t0 = (u32)tile * RS_TILE;
#pragma unroll
    for (int j = 0; j < RS_PER; ++j) {
        const u32 i = t0 + (u32)(tid + j * RS_THREADS);
        if (i < n) atomicAdd(h + ((keys[i] >> shift) & (RS_DIGITS - 1)), 1u);
    }
    __syncthreads();
    if (tid < RS_DIGITS) glb_tile_hist[((u64)q * RS_DIGITS + tid) * ntiles + tile] = h[tid];
}

// grid (B), 1024 threads: exclusive prefix over the query's RS_DIGITS * ntiles counts in (digit, tile) order
extern "C" __global__ void __launch_bounds__(1024) fr_rs_scan(u32* glb_tile_hist, int ntiles)
{
    __shared__ u32 shr_wsum[32];
    const int q = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int total = RS_DIGITS * ntiles;
    const int per = (total + 1023) / 1024;
    u32* h = glb_tile_hist + (u64)q * total;
    const int lo = tid * per, hi = min(total, lo + per);
    u32 s = 0;
    for (int i = lo; i < hi; ++i) s += h[i];
    const int incl = warp_prefix_sum((int)s);
    if (lane == 31) shr_wsum[warp] = (u32)incl;
    __syncthreads();
    if (warp == 0) shr_wsum[lane] = (u32)warp_prefix_sum((int)shr_wsum[lane]);
    __syncthreads();
    u32 run = (u32)incl - s + (warp > 0 ? shr_wsum[warp - 1] : 0u);
    for (int i = lo; i < hi; ++i) { const u32 v = h[i]; h[i] = run; run += v; }
}

// grid (tiles, B): stable scatter. Work-item t owns the RS_PER consecutive keys t*RS_PER.. of the tile; its rank among
// the tile's keys of the same digit is (keys of that digit in work-items < t) + (earlier ones in its own run).
extern "C" __global__ void __launch_bounds__(RS_THREADS) fr_rs_scatter(
    const u64* __restrict__ glb_in, u64* glb_out, const u32* __restrict__ glb_cand_count, int cand_stride, int ntiles,
    int shift, const u32* __restrict__ glb_tile_off)
{
    // c[digit * RS_THREADS + t]: work-item t's count of the digit -> exclusive prefix -> its next write position.
    // Each work-item only touches its own column (no atomics), so the scatter keeps the input order of equal digits.
    __shared__ u32 c[RS_DIGITS * RS_THREADS];
    __shared__ u32 shr_wsum[RS_THREADS / 32];
    __shared__ u32 shr_dstart[RS_DIGITS];
    const int q = blockIdx.y, tile = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32 n = glb_cand_count[q];
    const u64* in = glb_in + (u64)q * cand_stride;
    u64* out = glb_out + (u64)q * cand_stride;
    const u32 i0 = (u32)tile * RS_TILE + (u32)tid * RS_PER;   // work-item t owns RS_PER consecutive keys
#pragma unroll
    for (int d = 0; d < RS_DIGITS; ++d) c[d * RS_THREADS + tid] = 0u;
    u64 k[RS_PER];
#pragma unroll
    for (int j = 0; j < RS_PER; ++j) {
        k[j] = (i0 + j < n) ? in[i0 + j] : 0ull;
        if (i0 + j < n) ++c[((k[j] >> shift) & (RS_DIGITS - 1)) * RS_THREADS + tid];
    }
    __syncthreads();
    // block-wide exclusive scan of c in index (digit, work-item) order: work-item t scans the 16 entries from 16 * t
    u32 v[RS_DIGITS];
    u32 s = 0;
#pragma unroll
    for (int j = 0; j < RS_DIGITS; ++j) { v[j] = c[tid * RS_DIGITS + j]; s += v[j]; }
    const int incl = warp_prefix_sum((int)s);
    if (lane == 31) shr_wsum[warp] = (u32)incl;
    __syncthreads();
    if (warp == 0) {
        const int w = lane < RS_THREADS / 32 ? (int)shr_wsum[lane] : 0;
        const int wi = warp_prefix_sum(w);
        if (lane < RS_THREADS / 32) shr_wsum[lane] = (u32)wi;
    }
    __syncthreads();
    u32 run = (u32)incl - s + (warp > 0 ? shr_wsum[warp - 1] : 0u);
#pragma unroll
    for (int j = 0; j < RS_DIGITS; ++j) { c[tid * RS_DIGITS + j] = run; run += v[j]; }
    __syncthreads();
    if (tid < RS_DIGITS) shr_dstart[tid] = c[tid * RS_THREADS];   // the digit's first entry: keys of smaller digits
    __syncthreads();
    // write position: global start of (digit, tile) + keys of the digit in earlier work-items of the tile
#pragma unroll
    for (int d = 0; d < RS_DIGITS; ++d)
        c[d * RS_THREADS + tid] += glb_tile_off[((u64)q * RS_DIGITS + d) * ntiles + tile] - shr_dstart[d];
#pragma unroll
    for (int j = 0; j < RS_PER; ++j) {
        if (i0 + j < n) out[c[((k[j] >> shift) & (RS_DIGITS - 1)) * RS_THREADS + tid]++] = k[j];
    }
}

extern "C" __global__ void __launch_bounds__(RS_THREADS) fr_rs_unpack(
    const u64* __restrict__ glb_keys, const u32* __restrict__ glb_cand_count, int cand_stride, float* glb_cand_scores,
    u32* glb_cand_dids)
{
    const int q = blockIdx.y;
    const u32 n = glb_cand_count[q];
    const u64 base = (u64)q * cand_stride;
    for (u32 i = blockIdx.x * RS_THREADS + threadIdx.x; i < n; i += gridDim.x * RS_THREADS) {
        const u64 key = glb_keys[base + i];
        glb_cand_scores[base + i] = __uint_as_float(0x7FFFFFFFu - (u32)(key >> 32));
        glb_cand_dids[base + i] = (u32)key;
    }
}

// Bitonic sort of keys / vals [0, n) descending, n a power of two <= SORT_CAPACITY, by the whole block (every thread
// calls; only the first max(1, n / (32 E)) warps work). One CUDA block on one SM sorts, so all 1024 threads with one
// entry each and a barrier per stage (as before 2026-11-19) cost ~38K cycles for 1024 entries, ~20 us of a batch-1
// k=1000 search, mostly instructions issued by warps with little to do. Here each working thread holds E consecutive
// entries in registers: a compare-exchange with partner distance j < E is within the thread, E <= j < 32 E a register
// shuffle (same slot, lane ^ j / E), and only j >= 32 E goes through shared memory with a barrier. A6000, MS MARCO
// BM25 bm, batch 1 (cycles of the sort): k=10 E=1 2.6K; k=1000 E=1 21.9K, E=2 18.8K, E=4 17.4K, E=8 18.3K, E=16 43K
// (spills: select is capped at 64 registers). Equal keys never swap, so no entry is lost or doubled.
template <int SORT_E>
__device__ __forceinline__ void bitonic_sort_e(float* keys, u32* vals, int n) {
    constexpr int SORT_WARP_ENTRIES = 32 * SORT_E;
    const int tid = threadIdx.x;
    const int nw = n > SORT_WARP_ENTRIES ? n / SORT_WARP_ENTRIES : 1;   // working warps
    const bool act = (tid >> 5) < nw;                                    // warp-uniform
    const int base = tid * SORT_E;                                       // this thread's first entry (act)
    float k[SORT_E];
    u32 v[SORT_E];
#pragma unroll
    for (int e = 0; e < SORT_E; ++e) {
        const int i = base + e;
        const bool in = act && i < n;
        k[e] = in ? keys[i] : __int_as_float(0xff800000);   // past n: -inf, never compared with an entry below n
        v[e] = in ? vals[i] : 0u;
    }
    for (int kk = 2; kk <= n; kk <<= 1) {
        if ((kk >> 1) >= SORT_WARP_ENTRIES) {
            // j >= 32 E: across warps, in shared memory (the working warps then hold exactly [0, n))
            __syncthreads();   // every thread's earlier reads of keys / vals are done
            if (act) {
#pragma unroll
                for (int e = 0; e < SORT_E; ++e) { keys[base + e] = k[e]; vals[base + e] = v[e]; }
            }
            __syncthreads();
            for (int j = kk >> 1; j >= SORT_WARP_ENTRIES; j >>= 1) {
                for (int i = tid; i < n; i += NUM_THREADS) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const bool desc = (i & kk) == 0;
                        const float a = keys[i], b = keys[ixj];
                        if ((desc && a < b) || (!desc && a > b)) {
                            keys[i] = b; keys[ixj] = a;
                            const u32 tv = vals[i]; vals[i] = vals[ixj]; vals[ixj] = tv;
                        }
                    }
                }
                __syncthreads();
            }
            if (act) {
#pragma unroll
                for (int e = 0; e < SORT_E; ++e) { k[e] = keys[base + e]; v[e] = vals[base + e]; }
            }
        }
        if (act) {
            // E <= j < 32 E: across the lanes of a warp
            for (int j = min(kk >> 1, SORT_WARP_ENTRIES >> 1); j >= SORT_E && j >= 1; j >>= 1) {
                const int lj = j / SORT_E;
                const bool lower = (threadIdx.x & lj) == 0;
#pragma unroll
                for (int e = 0; e < SORT_E; ++e) {
                    const float pk = __shfl_xor_sync(FULL_MASK, k[e], lj);
                    const u32 pv = __shfl_xor_sync(FULL_MASK, v[e], lj);
                    const bool desc = ((base + e) & kk) == 0;
                    // the lower entry of a descending pair keeps the larger key, the upper one the smaller (reversed if
                    // ascending)
                    const bool take = (lower == desc) ? pk > k[e] : pk < k[e];
                    if (take) { k[e] = pk; v[e] = pv; }
                }
            }
            // j < E: within the thread
#pragma unroll
            for (int j = SORT_E / 2; j >= 1; j >>= 1) {
                if (j < kk) {
#pragma unroll
                    for (int e = 0; e < SORT_E; ++e) {
                        if ((e & j) == 0) {
                            const bool desc = ((base + e) & kk) == 0;
                            const float a = k[e], b = k[e ^ j];
                            if (desc ? a < b : a > b) {
                                k[e] = b; k[e ^ j] = a;
                                const u32 tv = v[e]; v[e] = v[e ^ j]; v[e ^ j] = tv;
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    if (act) {
#pragma unroll
        for (int e = 0; e < SORT_E; ++e) {
            if (base + e < n) { keys[base + e] = k[e]; vals[base + e] = v[e]; }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void bitonic_sort_desc(float* keys, u32* vals, int n) {
    if (n <= 32) bitonic_sort_e<1>(keys, vals, n);   // one warp, one entry per lane: shuffles only
    else bitonic_sort_e<4>(keys, vals, n);
}

extern "C" __global__ void __launch_bounds__(1024) fr_select_topk(
    const float* __restrict__ glb_cand_scores, const u32* __restrict__ glb_cand_dids, u32* glb_cand_count,
    u32* glb_hist, float* glb_threshold, const float* __restrict__ glb_ub_range, u32* glb_out,
    int num_results, int cand_stride,
    u64* glb_cand_total,   // per query: candidates over all launches (stats), or null
    u32* glb_cand_max,     //   and the most one launch held
    const unsigned short* __restrict__ glb_tile_perm,   // per-tile reordering map (tiled indexes), else null:
    u32 tile_mask,                                      //   result id -> (id & ~tile_mask) | tile_perm[id]
    const u64* __restrict__ glb_cand_lock,   // zero-copy (bm): the counters ...
    const u32* __restrict__ glb_blocks,
    u32* hst_ctr,                            //   ... copied to pinned host memory (7 B u32 words, index.py ctr layout)
    u32* hst_out)                            //   and the results written there instead of glb_out (else both null)
{
    __shared__ float shr_keys[SORT_CAPACITY];
    __shared__ u32 shr_vals[SORT_CAPACITY];
    __shared__ int shr_scalar[2];
    __shared__ float shr_t;
    __shared__ u32 shr_cand[CAND_SCRATCH];
    const int tid = threadIdx.x;
    const int q = blockIdx.x;
    const float* cand_scores = glb_cand_scores + (u64)q * cand_stride;
    const u32* cand_dids = glb_cand_dids + (u64)q * cand_stride;
    u32* hist = glb_hist + (u64)q * HIST_SIZE;
    const u64 out_base = (u64)q * (2 * num_results + 1);
    const int n = (int)glb_cand_count[q];
    const float ub_range = glb_ub_range[q];
    if (tid == 0) { shr_t = 0.f; shr_scalar[0] = 0; shr_scalar[1] = 0; }
    __syncthreads();
    if (tid < 32) {
        const float t = hist_threshold(hist, ub_range, num_results);
        if (tid == 0) shr_t = t;
    }
    __syncthreads();
    const float t = shr_t;
    int m = 0;
    for (int i = tid; i < n; i += NUM_THREADS) if (cand_scores[i] >= t) ++m;
    atomicAdd(shr_scalar, m);
    __syncthreads();
    int m_total = shr_scalar[0];
    if (m_total <= SORT_CAPACITY) {
        for (int i = tid; i < n; i += NUM_THREADS) {
            const float s = cand_scores[i];
            if (s >= t) {
                const int j = atomicAdd(shr_scalar + 1, 1);
                shr_keys[j] = s;
                shr_vals[j] = cand_dids[i];
            }
        }
    } else {
        // more candidates above the threshold's bin edge than the sort holds (ties): the exact k-th best score,
        // then the k best (num_results <= SORT_CAPACITY); which documents tied at the k-th score stay is arbitrary
        float v = 0.f;
        u32 krem = 0u;
        cand_kth<NUM_THREADS>(cand_scores, (u32)n, (u32)num_results, shr_cand, &v, &krem);
        if (tid == 0) shr_cand[259] = 0u;
        __syncthreads();
        for (int i = tid; i < n; i += NUM_THREADS) {
            const float s = cand_scores[i];
            if (s > v || (s == v && atomicAdd(shr_cand + 259, 1u) < krem)) {
                const int j = atomicAdd(shr_scalar + 1, 1);
                shr_keys[j] = s;
                shr_vals[j] = cand_dids[i];
            }
        }
        m_total = num_results;
    }
    __syncthreads();
    int npow = 1;
    while (npow < m_total) npow <<= 1;
    for (int i = tid + m_total; i < npow; i += NUM_THREADS) {
        shr_keys[i] = __int_as_float(0xff800000);  // -inf
        shr_vals[i] = 0u;
    }
    __syncthreads();
    if (m_total > 1) bitonic_sort_desc(shr_keys, shr_vals, npow);
    const int out_n = min(m_total, num_results);
    u32* out = hst_out ? hst_out : glb_out;
    for (int i = tid; i < out_n; i += NUM_THREADS) {
        out[out_base + i] = __float_as_uint(shr_keys[i]);
        u32 d = shr_vals[i];
        if (glb_tile_perm) d = (d & ~tile_mask) | (u32)glb_tile_perm[d];   // back to the original doc id
        out[out_base + num_results + i] = d;
    }
    if (tid == 0) out[out_base + 2 * num_results] = (u32)out_n;
    // reset the per-query state for the next launch
    __syncthreads();
    for (int i = tid; i < HIST_SIZE; i += NUM_THREADS) hist[i] = 0u;
    if (tid == 0) {
        if (glb_cand_total) {
            glb_cand_total[q] += (u64)n;
            glb_cand_max[q] = max(glb_cand_max[q], (u32)n);
        }
        if (hst_ctr) {
            // the host's view of this launch's counters (index.py ctr layout, B = gridDim.x)
            const u32 B = gridDim.x;
            reinterpret_cast<u64*>(hst_ctr)[q] = glb_cand_lock[q];
            if (glb_cand_total) reinterpret_cast<u64*>(hst_ctr + 2 * B)[q] = glb_cand_total[q];
            hst_ctr[4 * B + q] = glb_blocks[q];
            hst_ctr[5 * B + q] = (u32)n;
            if (glb_cand_max) hst_ctr[6 * B + q] = glb_cand_max[q];
        }
        glb_threshold[q] = 0.f;
        glb_cand_count[q] = 0u;
    }
}
