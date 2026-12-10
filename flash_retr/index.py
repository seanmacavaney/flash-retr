import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
from npids import Lookup

from . import _pt as pt

from .consts import BM_UNIT, BM_UNIT_MAX, BM_UNITS_MAX, HIST_SIZE, SORT_CAPACITY
from .vocab import open_vocab

# the GPU layer (flash_retr/gpu.py) is imported lazily (only by implementation='cuda' / 'hip'), so that
# `import flash_retr` and the OpenCL and Metal implementations work on machines without CUDA

ALGORITHMS = ('bm', 'scan')
IMPLEMENTATIONS = ('cuda', 'hip', 'opencl', 'metal')
PORTABLE = ('opencl', 'metal')
PORTABLE_SCAN_BLOCK = 4096      # scan's block size with OpenCL / Metal (fits the 32 KB local-memory minimum)
MAX_QUERY_TERMS = 256
DEFAULT_CAND_CAPACITY = 1 << 16  # candidate buffer entries per query (filtered to the k best when full)
BM_THREADS = 512                # bm phase 2: threads per traversal block
BM_DOCS = 4096                  # bm phase 2: documents scored per claim (64 blocks)


def default_implementation():
    """'hip' on AMD GPUs (numba-hip, see flash_retr/_backend.py), else 'cuda' if a CUDA GPU is visible, else
    'opencl'."""
    try:
        from . import gpu
        from ._backend import IS_HIP
        if gpu.is_available():
            return 'hip' if IS_HIP else 'cuda'
    except Exception:
        pass
    return 'opencl'


class FlashIndex(pt.Artifact, pt.Transformer):
    """An impact index in the tiled layout (flash_retr/tiled.py). The block size is chosen per retriever."""
    ARTIFACT_TYPE = 'sparse_index'
    ARTIFACT_FORMAT = 'flash'

    def __init__(self, path, num_docs=None):
        """num_docs (tiled indexes): act as an index of only the first ``num_docs`` documents, a multiple of the
        index's tile size (or all of them), so one index directory serves every smaller setting. Its retrievers
        search only those tiles (results keep their doc ids). Impacts are the full index's: a BM25 prefix keeps the
        whole collection's statistics."""
        super().__init__(path)
        self.num_docs = num_docs

    def prefix(self, num_docs):
        """This index as if it held only its first ``num_docs`` documents (see ``num_docs``)."""
        return FlashIndex(self.path, num_docs=num_docs)

    def index(self, inp):
        return self.indexer().index(inp)

    def indexer(self, mode='create'):
        """mode: 'create' (the index must not exist), 'overwrite' (replace an existing index) or 'append' (add
        documents after the existing ones). Tiled indexes have tiles of tiled.TILE documents, each full
        one reordered by per-tile BP, with hybrid runs."""
        return FlashIndexer(self, mode=mode)

    def retriever(self, *, num_results=10, **kwargs):
        """A FlashRetriever (one GPU) over this index; keyword arguments as FlashRetriever's."""
        if self.num_docs is not None:
            kwargs.setdefault('num_docs', self.num_docs)
        return FlashRetriever(self, num_results=num_results, **kwargs)

    def multi_retriever(self, devices=None, *, num_results=10, **kwargs):
        """A retriever over several GPUs (tiled indexes): the tiles split into one contiguous range per device, top k
        merged on the host (flash_retr/multidevice.py). ``devices`` defaults to every visible GPU."""
        from .multidevice import MultiDeviceRetriever
        if self.num_docs is not None:
            kwargs.setdefault('num_docs', self.num_docs)
        return MultiDeviceRetriever(self, devices, num_results=num_results, **kwargs)

    def transform(self, inp):
        pt.require('FlashIndex.transform')
        return self.retriever()(inp)

    def delete(self, docnos=None, *, doc_ids=None):
        """Soft-delete documents by docno and / or by doc id (the docnos.npids position; see flash_retr.tiled.soft_delete):
        retrievers opened afterwards never return them (a retriever's own delete() also updates it in place). The
        first deletion creates the index's deleted-documents bitmap (deleted); an index without deletions has
        none. -> the number of documents newly deleted."""
        from . import tiled as tl
        return tl.soft_delete(self.path, self._doc_ids(docnos, doc_ids))

    def _doc_ids(self, docnos, doc_ids):
        ids = [] if doc_ids is None else list(np.asarray(doc_ids, dtype=np.int64).ravel())
        if docnos is not None:
            want = {docnos} if isinstance(docnos, str) else set(docnos)
            lk = Lookup(str(Path(self.path) / 'docnos.npids'))
            from . import tiled as tl
            n = tl.read_meta(self.path)['num_docs']
            for s0 in range(0, n, 1 << 20):
                d = np.arange(s0, min(n, s0 + (1 << 20)))
                names = np.asarray(lk.fwd[d], dtype=object)
                ids.extend(d[np.fromiter((x in want for x in names), bool, len(d))].tolist())
        return np.asarray(ids, dtype=np.int64)

    def built(self):
        return self.path.exists()

    @classmethod
    def build(cls, docs, *, path=None):
        """Build an index from an iterable of ``{"docno": str, "toks": {token: impact}}`` records and return it.

        Token keys are stored as ``str(token)``, so integer and string token ids behave the same. When ``path`` is
        omitted the index is written to a fresh temporary directory.
        """
        if path is None:
            path = Path(tempfile.mkdtemp(prefix='flash_retr.')) / 'index'  # the builder needs a path that does not exist yet
        index = cls(path)
        index.indexer().index(docs)
        return index

    def search(self, query_embeddings, *, num_results=10):
        """Retrieve for ``(qid, tokens, values)`` triples (the ``lsr_benchmark`` query embedding format).

        Returns one list per query, in input order, of ``(qid, doc_index, score)`` tuples sorted by descending score,
        where ``doc_index`` is the position of the document in the order it was indexed.
        """
        return self.retriever(num_results=num_results).search(query_embeddings)


def prefix_tiles(meta, num_docs):
    """tiles=(0, t1) for the first ``num_docs`` documents of an index (``meta``: tiled.read_meta)."""
    total, T = int(meta['num_docs']), int(meta['tile_size'])
    num_docs = int(num_docs)
    assert 0 < num_docs <= total, f'num_docs must be in [1, {total}], got {num_docs}'
    assert num_docs % T == 0 or num_docs == total, f'num_docs must be a multiple of the tile size ({T}) or {total}, got {num_docs}'
    return (0, -(-num_docs // T))


def _free_device_memory():
    """Free memory of the current device (flash_retr.gpu frees device memory as soon as it is dropped, so this is
    what a new retriever can use)."""
    from . import gpu
    return gpu.mem_info()[0]


class FlashIndexer(pt.Indexer):
    """Indexes ``{"docno": str, "toks": {token: impact}}`` records into the tiled layout, tile by tile (flash_retr/tiled.py;
    modes 'create', 'overwrite', 'append')."""

    def __init__(self, index, mode='create'):
        self._index = index
        self.mode = getattr(mode, 'value', mode)
        assert self.mode in ('create', 'overwrite', 'append'), f"mode must be 'create', 'overwrite' or 'append', not {mode!r}"

    def index(self, inp):
        from .tiled import TiledWriter
        if self.mode == 'append' and not self._index.built():
            raise FileNotFoundError(f'{self._index.path} does not exist: nothing to append to')
        with TiledWriter(self._index.path, mode=self.mode) as w:
            for doc in inp:
                toks = doc['toks']
                w.add(doc['docno'], list(toks.keys()), list(toks.values()))
        return self._index

    def index_forward(self, fwd):
        """Index every document of a forward index (per-document sparse vectors in CSR batches, gass's
        ``forward_index``; see flash_retr/forward.py), read in bulk from its arrays."""
        from .forward import index_forward
        from .tiled import TiledWriter
        if self.mode == 'append' and not self._index.built():
            raise FileNotFoundError(f'{self._index.path} does not exist: nothing to append to')
        with TiledWriter(self._index.path, mode=self.mode) as w:
            index_forward(w, fwd)
        return self._index


class FlashRetriever(pt.Transformer):
    """Exact top-k retrieval over a FlashIndex on one GPU (see FlashIndex.retriever)."""

    def __init__(self, index, *, num_results=10, algorithm='bm', implementation=None, device=None, max_batch=8,
                 num_docs=None, tiles=None, toks_inmem=None, max_gpu_mem_gb=None, enable_host_postings=True):
        """num_results: k (default 10, at most 4096), or -1 with algorithm='scan' for every document with a non-zero score, sorted
        by score (descending; ties by doc id).
        algorithm: 'bm' (default): block-max ordering with early termination. Phase 1 computes an upper bound for every
        64-document block from the block-max index (block.*, built beside the index on first use), phase 2 visits the
        blocks best first and stops once no remaining block can beat the query's threshold. At most 256 query terms.
        'scan': every block in index order, skipped when its bound cannot beat the live threshold.
        implementation: 'cuda' (NVIDIA; nvcc or libnvrtc at first use), 'hip' (AMD through numba-hip; hipcc or
        libhiprtc), 'opencl' (pyopencl), 'metal' (Apple GPUs; pyobjc-framework-Metal), or None: 'hip' / 'cuda' when
        such a GPU is visible, else 'opencl'. 'cuda' vs 'hip' is fixed at import (FLASH_RETR_BACKEND,
        flash_retr/_backend.py).
        device: the GPU to run on: a device index for 'cuda' / 'hip'; for 'opencl' an index into
        flash_retr.opencl.devices() or a pyopencl.Device; for 'metal' an index into flash_retr.metal.devices()
        or an MTLDevice. None: the current CUDA device / PYOPENCL_CTX or the first GPU / the system default Metal device.
        max_batch: queries per launch (transform / search batch queries up to this).
        num_docs: search only the first ``num_docs`` documents, a multiple of the index's tile size (or all of them),
        to act as a smaller collection (results keep their doc ids; impacts are the full index's).
        tiles: (t0, t1) to search only tiles [t0, t1) (MultiDeviceRetriever's ranges); only those tiles go to the device.
        toks_inmem: how the vocabulary (tok.npids) is read: True = into a dict (fastest per query), False =
        memory-mapped (opens at once, pages shared across processes), None (default) = a dict up to
        flash_retr.vocab.dict_max() tokens, else memory-mapped.
        max_gpu_mem_gb / enable_host_postings ('cuda'): an index larger than the GPU is still searched, with part of it
        in host memory. The run and skiplist lookups, the skiplists, the block-max index (bm phase 1) and the query
        state always go to the GPU; the document postings (the bulk: ~80% of bm's GPU memory) go there tile by tile
        from the first, as many tiles as fit, and the rest stay in page-locked host memory mapped into the GPU's
        address space, which the kernels read over the bus (a warning says how much). Results are the same; searches
        are slower by what they read from the host (bm reads only the blocks it scores, scan every posting of the
        query's terms). The host memory must hold what the GPU does not, and stays locked while the retriever lives.
        max_gpu_mem_gb: the most GPU memory (GB, on each GPU of a MultiDeviceRetriever) this retriever may take; None
        (default): what is free on the GPU less a reserve (env FLASH_RETR_GPU_RESERVE_GB, default 1); 0: every
        posting in host memory.
        enable_host_postings: False = the whole index on the GPU, or a MemoryError."""
        assert algorithm in ALGORITHMS, f'algorithm must be one of {ALGORITHMS}, not {algorithm!r}'
        implementation = implementation or default_implementation()
        assert implementation in IMPLEMENTATIONS, f'implementation must be one of {IMPLEMENTATIONS}, not {implementation!r}'
        if implementation not in PORTABLE:
            from ._backend import IS_HIP
            want = 'hip' if IS_HIP else 'cuda'
            assert implementation == want, (f"implementation={implementation!r}, but flash_retr was imported with the "
                                            f"{want} backend (set FLASH_RETR_BACKEND={implementation} before importing it)")
        assert num_results == -1 or 0 < num_results <= SORT_CAPACITY, f'num_results must be in [1, {SORT_CAPACITY}] or -1 (all)'
        assert num_results != -1 or algorithm == 'scan', "num_results=-1 (every document, sorted) needs algorithm='scan'"
        assert max_gpu_mem_gb is None or max_gpu_mem_gb >= 0, 'max_gpu_mem_gb must be None or >= 0'
        self.max_gpu_mem_gb = max_gpu_mem_gb
        self.enable_host_postings = bool(enable_host_postings) and implementation == 'cuda'
        self.host_post = self.post_split = None   # postings in host memory (_place_postings)
        self._index = index
        self.algorithm = algorithm
        self.implementation = implementation
        self.device = device
        self.num_results = num_results
        self.exhaustive = num_results == -1
        self.max_batch = max_batch
        from . import tiled as tl
        from . import skip as _sk
        meta = tl.read_meta(index.path)
        # tiled layout (flash_retr/tiled.py): postings stored tile by tile, skip-encoded runs (flash_retr/skip.py)
        self.tiled = True
        self.index_tile = int(meta['tile_size'])
        portable = implementation in PORTABLE
        # documents per block: bm 64 (the skip encoding's buckets); scan one skip part, min(tile, 16384), natively, and
        # PORTABLE_SCAN_BLOCK with OpenCL / Metal (their local memory)
        if algorithm == 'bm':
            bs = 64
        elif portable:
            bs = min(self.index_tile, PORTABLE_SCAN_BLOCK)
        else:
            bs = min(self.index_tile, _sk.PART)
            fit = self._fit_scan_block(self.index_tile, device)
            assert fit >= bs, (f'scan needs shared memory for {bs} documents per block, this device fits {fit} '
                               '(Ampere or newer is needed)')
        self.block_size = bs
        self.bm_threads = BM_THREADS
        self.bm_docs = BM_DOCS
        self.num_docs = meta['num_docs']
        self.doc_offset = 0
        self.tiles = None
        self.tile_perm = self.h_tile_perm = None   # per-tile reordering map (tile.perm)
        self.tile_perm_mask = 0
        self.deleted = None   # soft deletes: device bitmap of this range's deleted documents (internal order), else None
        if num_docs is not None:
            assert tiles is None, 'pass num_docs or tiles, not both'
            tiles = prefix_tiles(meta, num_docs)
        if tiles is not None:
            t0, t1 = int(tiles[0]), int(tiles[1])
            assert 0 <= t0 < t1 <= int(meta['num_tiles']), f'tiles must be within [0, {meta["num_tiles"]}), got {tiles}'
            self.tiles = (t0, t1)
            self.doc_offset = t0 * self.index_tile
            self.num_docs = min(int(meta['num_docs']), t1 * self.index_tile) - self.doc_offset
        self.cand_stride = self.num_docs + bs                  # every document: exhaustive mode, OpenCL
        if not self.exhaustive and not portable:
            # the k best plus one append (a scan block, or a bm claim) must fit, or filtering could not make room
            need = num_results + (bs if algorithm == 'scan' else self.bm_docs)
            self.cand_stride = min(self.cand_stride, max(DEFAULT_CAND_CAPACITY, need))
        self._cuda = None
        self.stats = {'fallbacks': 0, 'visited_blocks': 0, 'skipped_blocks': 0, 'queries': 0, 'candidates': 0, 'max_candidates': 0,
                      'filters': 0}
        self.tok2id = open_vocab(index.path, toks_inmem)
        assert self.tok2id is not None, f'{index.path} has no vocabulary (tok.npids)'
        self.doc_id_lookup = Lookup(str(Path(index.path) / 'docnos.npids'))

        # skip runs (flash_retr/skip.py): a run's type and skip interval follow from its length; bm's bounds come from
        # its block-max index
        self.skip_g = int(meta['skip_g'])
        self.skip_nt1 = int(meta['num_tokens']) + 1
        # how the kernels find a (tile, token) run: the dense tile-major tok_off table (skip.tok_offsets, cached under
        # <index>/blocks/), or natively, when that table would be more than twice the pair lists (large vocabularies,
        # e.g. BM25 on ClueWeb22), a binary search in the tile's sorted pair list narrowed by a per-tile directory
        self.skip_pairs = not portable and not _sk.tok_off_auto(meta)
        self.skip_dir = None   # skip_pairs: (log2 token ids per directory bucket, buckets)
        self.skip_hot = 0      # skip_pairs: tokens with a dense row (skip.hot_rows)
        self.hybrid = True
        # bm's phase 1 scans the block-max index, block.*
        self.bound_pass1 = algorithm == 'bm'
        self.bound_chunk = None    # bm phase 1: blocks per CUDA block / work-group (tiled.DEFAULT_BOUND_CHUNK)
        # pass1 over a tile range: the range's first block in the block-max index (its blocks are global, like the doc
        # index's tiles); the kernel maps chunks and blocks with it (BND_C0 / BND_SHIFT in cuda/kernels.cu)
        self.bound_b0 = (self.tiles[0] if self.tiles else 0) * (self.index_tile // bs)
        self.num_blocks = (self.num_docs + bs - 1) // bs
        self.num_tiles = (self.tiles[1] - self.tiles[0]) if self.tiles else int(meta['num_tiles'])

        # _engine: the OpenCL or Metal engine (also as _opencl / _metal), None for the native implementations
        self._engine = self._opencl = self._metal = self._cuda = None
        if portable:
            self._init_portable()
        else:
            with self._device_context():
                self._init_native()

    @staticmethod
    def _shared_limit(device):
        """Shared memory one CUDA block may use on ``device`` (None: the current one), with the opt-in."""
        from . import gpu
        return gpu.device_attr('MAX_SHARED_MEMORY_PER_BLOCK_OPTIN', device) or gpu.device_attr('MAX_SHARED_MEMORY_PER_BLOCK', device)

    @classmethod
    def _fit_scan_block(cls, cap, device, bounds=False):
        """The largest power of two <= min(cap, 16384) (and >= 1024) whose scan shared memory (flash_retr/cuda
        scan_shared_bytes, plus the kernel's static scratch) fits the device: 16384 (98 KB) on Ampere / Ada / Hopper /
        Blackwell, 8192 on Turing / AMD (64 KB), 4096 on Pascal (48 KB). Capped at 16384 even where more fits (Hopper's
        227 KB would allow 32768), since skip scan requires block_size == min(tile, 16384)."""
        from .cuda import scan_shared_bytes
        limit = cls._shared_limit(device) - 2048   # static shared (candidate scratch, ~1.1 KB) and slack
        bs = min(int(cap), 16384)
        while bs > 1024 and scan_shared_bytes(bs, bounds=bounds) > limit:
            bs //= 2
        return bs

    def _device_context(self):
        """self.device's context current, for the native implementations (the current one for device=None)."""
        import contextlib
        if self.device is None:
            return contextlib.nullcontext()
        from . import gpu
        return gpu.use_device(int(self.device))

    def _init_portable(self):
        """implementation='opencl' / 'metal': the index's arrays uploaded, and the engine."""
        if self.implementation == 'metal':
            from .metal import MetalEngine as Engine, MetalIndexBuffers as Buffers, default_device
        else:
            from .opencl import OpenCLEngine as Engine, OpenCLIndexBuffers as Buffers, default_device
        self._engine = Engine(self, Buffers(default_device(self.device), self._host_arrays()))
        if self.implementation == 'metal':
            self._metal = self._engine
        else:
            self._opencl = self._engine

    def _host_arrays(self):
        """The host arrays of this retriever's tiles (OpenCL / Metal): the postings and skiplists as stored (+ skip.PAD
        zero words each), tile offsets, per-token maxima, the run and skiplist lookups (skip.tok_offsets /
        skip_offsets) and bm's block-max index (_p1_host_arrays); sets h_tile_perm and h_deleted."""
        from . import tiled as tl
        from . import skip as sk
        meta, a = tl.load_tiled(self._index.path)
        ntile_all, T, NT = int(meta['num_tiles']), self.index_tile, int(meta['num_tokens'])
        t0, t1 = self.tiles or (0, ntile_all)
        tile_ptr = a['tile_ptr'].astype(np.int64)
        post = np.zeros(int(tile_ptr[t1] - tile_ptr[t0]) + sk.PAD, np.uint32)
        post[:len(post) - sk.PAD] = a['post'][tile_ptr[t0]:tile_ptr[t1]]
        skip_ptr = a['skip_ptr'].astype(np.int64)
        skip = np.zeros(int(skip_ptr[t1] - skip_ptr[t0]) + sk.PAD, np.uint32)
        skip[:len(skip) - sk.PAD] = a['skip'][skip_ptr[t0]:skip_ptr[t1]]
        out = {'post': post, 'tile_ptr': (tile_ptr[t0:t1 + 1] - tile_ptr[t0]).astype(np.uint64),
               'tok_max': np.asarray(a['tok_max'], np.float32),
               'tok_off': np.asarray(sk.tok_offsets(self._index.path)[t0 * (NT + 1):t1 * (NT + 1)]),
               'skip': skip, 'skip_ptr': (skip_ptr[t0:t1 + 1] - skip_ptr[t0]).astype(np.uint64),
               'skip_off': np.asarray(sk.skip_offsets(self._index.path)[t0 * (NT + 1):t1 * (NT + 1)])}
        if self.bound_pass1:
            out.update(self._p1_host_arrays())
        if a['tile_perm'] is not None:
            self.h_tile_perm = np.asarray(a['tile_perm'][t0 * T:min(int(meta['num_docs']), t1 * T)])
            self.tile_perm_mask = T - 1
        self.h_deleted = self._deleted_words(meta, a['tile_perm'])   # the engine uploads it
        return out

    def _p1_host_arrays(self):
        """bm with OpenCL / Metal: the block-max index phase 1 reads (p1_*: tiled.block_max_index, block.*, read like
        the document index: its postings + skip.PAD words, tile offsets and run lookup (skip.tok_offsets), only the
        tiles holding the retriever's blocks, rebased to them). Sets bm_unit (blocks per unit: BM_UNIT, more when the
        range has over BM_UNITS_MAX of them), bound_chunk, p1_tile, p1_skip_g, p1_num_tiles, p1_c0, p1_shift."""
        from . import tiled as tl
        from . import skip as sk
        path = self._index.path
        bm, ba = tl.block_max_index(path, self.block_size)
        bt = self.p1_tile = int(bm['tile_size'])
        self.p1_skip_g = int(bm['skip_g'])
        # phase 1's chunk: the block-max index's "documents" per work-group (4096 bounds fill the local memory)
        S = self.bound_chunk = int(min(bt, tl.DEFAULT_BOUND_CHUNK, 4096))
        # this range's blocks [b0, b0 + num_blocks) lie in block-max tiles [bt0, bt1): the kernel's chunk j is chunk
        # j + p1_c0 of those tiles, its blocks p1_shift blocks before the retriever's
        b0 = self.bound_b0
        bt0, bt1 = b0 // bt, (b0 + self.num_blocks + bt - 1) // bt
        self.p1_num_tiles, self.p1_c0, self.p1_shift = bt1 - bt0, (b0 - bt0 * bt) // S, b0 % S
        # units: whole ones in a chunk, in a document tile and before the range's first block
        u = BM_UNIT
        while -(-self.num_blocks // u) > BM_UNITS_MAX:
            u *= 2
        if u > BM_UNIT_MAX or S % u or (self.index_tile // self.block_size) % u or self.p1_shift % u:
            raise ValueError(f'bm supports at most {BM_UNITS_MAX * BM_UNIT_MAX * self.block_size} documents per device '
                             f'on tiles of {BM_UNIT_MAX * self.block_size} documents (this range: {self.num_docs} '
                             f"documents, tiles of {self.index_tile}); use algorithm='scan'")
        self.bm_unit = u
        btp = ba['tile_ptr'].astype(np.int64)
        n = int(btp[bt1] - btp[bt0])
        post = np.zeros(n + sk.PAD + ((n + sk.PAD) & 1), np.uint32)   # even: the kernels load 8-byte pairs
        post[:n] = ba['post'][btp[bt0]:btp[bt1]]
        NT = int(bm['num_tokens'])
        tok_off = sk.tok_offsets(path, prefix=tl.block_prefix(self.block_size))[bt0 * (NT + 1):bt1 * (NT + 1)]
        return dict(p1_post=post, p1_tile_ptr=(btp[bt0:bt1 + 1] - btp[bt0]).astype(np.uint64),
                    p1_tok_off=np.asarray(tok_off, np.uint32))

    def _deleted_words(self, meta=None, perm=None):
        """This range's slice of the index's deleted-documents bitmap (u32 words, bit d of the range = its local doc d),
        or None when the index has no deletes (then the retriever carries no bitmap at all)."""
        from . import tiled as tl
        w = tl.read_deleted(self._index.path, meta, perm)
        if w is None:
            return None
        w0 = self.doc_offset // 32   # tiles start at multiples of the tile size, a multiple of 32
        return np.ascontiguousarray(w[w0:w0 + (self.num_docs + 31) // 32])

    def _init_tiled_device(self):
        """Upload a document index: its postings and skiplists as stored (+ skip.PAD zero words each: the kernels read
        a little past a run's end), the tile offsets, the run and skiplist lookups (skip.tok_offsets / skip_offsets,
        or the pairs lookup) and, for bm, the block-max index (block.*: postings with inline skiplists, tile offsets
        and run lookup). skip_bytes: the GPU bytes of the skiplists and their lookup."""
        from . import gpu
        from . import tiled as tl
        from . import skip as sk
        meta, a = tl.load_tiled(self._index.path)
        ntile_all = int(meta['num_tiles'])
        t0, t1 = self.tiles or (0, ntile_all)
        tile_ptr = a['tile_ptr'].astype(np.int64)
        post = a['post'][tile_ptr[t0]:tile_ptr[t1]]
        free0 = _free_device_memory()
        self.tok_max = gpu.to_device(a['tok_max'])
        self.t_tile_ptr = gpu.to_device((tile_ptr[t0:t1 + 1] - tile_ptr[t0]).astype(np.uint64))
        if a['tile_perm'] is not None:
            # documents were reordered within their tiles: select_topk maps result ids back (2 bytes per document)
            T = self.index_tile
            self.h_tile_perm = np.asarray(a['tile_perm'][t0 * T:min(int(meta['num_docs']), t1 * T)])
            self.tile_perm = gpu.to_device(self.h_tile_perm)
            self.tile_perm_mask = T - 1
        w = self._deleted_words(meta, a['tile_perm'])
        self.deleted = gpu.to_device(w) if w is not None else None

        def upload(src, dtype):
            out = gpu.device_array(max(len(src), 1), dtype)
            for s0 in range(0, len(src), tl.CHUNK):
                s1 = min(len(src), s0 + tl.CHUNK)
                out[s0:s1].copy_to_device(np.asarray(src[s0:s1]))
            return out

        # the skiplists (+ skip.PAD words) and each tile's first skip word; their lookup comes with the run lookup's
        skip_ptr = a['skip_ptr'].astype(np.int64)
        self.t_skip = self._upload_post(a['skip'][skip_ptr[t0]:skip_ptr[t1]], self._index.path / 'skip', 4 * int(skip_ptr[t0]))
        self.t_skip_ptr = gpu.to_device((skip_ptr[t0:t1 + 1] - skip_ptr[t0]).astype(np.uint64))
        self.skip_dir, self.skip_hot = self._upload_run_lookup('t_', meta, a, t0, t1, upload)
        # GPU bytes of the skiplists and their lookup (kept beside the postings)
        self.skip_bytes = sum(int(x.nbytes) for x in (self.t_skip, self.t_skip_ptr, self.t_s_off, self.t_s_ptr,
                                                      self.t_s_tok, self.t_hot_skip) if x is not None)
        if not self.skip_pairs:   # the skiplist starts' half of the run lookup's pairs
            self.skip_bytes += int(self.t_tok_off.nbytes) // 2
        if self.bound_pass1:
            # the block-max index (tiled.block_max_index: block.* beside the document index, the same format over
            # blocks, tiled like it): only its tiles that hold this retriever's blocks, through the same loader, run
            # lookup and upload as the document index above
            bm, ba = tl.block_max_index(self._index.path, self.block_size)
            prefix = tl.block_prefix(self.block_size)
            bt = self.bt_tile = int(bm['tile_size'])
            self.bt_skip_g = int(bm['skip_g'])
            # 4096 blocks: best or within noise at every size and batch measured (A6000, BP SPLADE-v3 / doc-v2-mini)
            cap = self._fit_scan_block(bt, self.device, bounds=True)
            S = self.bound_chunk = int(min(cap, bt, tl.DEFAULT_BOUND_CHUNK))
            lim = min(bt, sk.PART)
            assert S & (S - 1) == 0 and 64 <= S <= lim, f'bound_chunk must be a power of two in [64, {lim}]'
            # this range's blocks [b0, b0 + num_blocks) lie in block-max tiles [bt0, bt1): the kernel's chunk j is
            # chunk j + bound_c0 of those tiles, its blocks bound_shift blocks before the retriever's
            b0 = self.bound_b0
            bt0, bt1 = b0 // bt, (b0 + self.num_blocks + bt - 1) // bt
            self.bound_c0, self.bound_shift = (b0 - bt0 * bt) // S, b0 % S
            btp = ba['tile_ptr'].astype(np.int64)
            bpost = ba['post'][btp[bt0]:btp[bt1]]
            self.b_post = self._upload_post(bpost)
            self.bt_tile_ptr = gpu.to_device((btp[bt0:bt1 + 1] - btp[bt0]).astype(np.uint64))
            self.bt_skip_dir, self.bt_skip_hot = self._upload_run_lookup('bt_', bm, ba, bt0, bt1, upload, prefix)
            self.bt_tb = self.b_post
            self.bt_num_tiles = bt1 - bt0
        # the document postings last, into what the GPU has left (+ PAD words; an even number of words: bm loads
        # postings as 8-byte pairs, the word past an odd end unused)
        self._place_postings(post, tile_ptr[t0:t1 + 1] - tile_ptr[t0], self._index.path / 'post', 4 * int(tile_ptr[t0]), free0)
        self.t_tb = self.did   # the kernels read the runs through c_tiled.tb

    def _state_bytes(self):
        """GPU bytes of this retriever's per-batch state (its candidate buffers, bm's block order, the exhaustive
        sort), about: what _init_native and the engine allocate after the index."""
        B, k = self.max_batch, max(self.num_results, 0)
        n = B * self.cand_stride * 8 + B * (2 * k + 1) * 4 + 3 * (B + 1 + 2 * B * 1024) * 4 + 2 * B * HIST_SIZE * 4
        if self.algorithm == 'bm':
            n += B * self.num_blocks * 12 + B * 4096 * 12
        if self.exhaustive:
            n += 2 * B * self.cand_stride * 8
        return n + (64 << 20)   # + the modules, graphs and slack

    def _post_budget(self, free0):
        """Bytes of GPU memory the document postings may take: what is free now less this retriever's state and the
        reserve, and no more than max_gpu_mem_gb leaves after what was uploaded since ``free0`` bytes were free."""
        free = _free_device_memory()
        reserve = float(os.environ.get('FLASH_RETR_GPU_RESERVE_GB', 1.0)) * 2 ** 30
        budget = free - self._state_bytes() - reserve
        if self.max_gpu_mem_gb is not None:
            budget = min(budget, self.max_gpu_mem_gb * 2 ** 30 - (free0 - free) - self._state_bytes())
        return int(budget)

    def _place_postings(self, post, rel_ptr, file, byte0, free0):
        """The document postings (``post``: the range's words; rel_ptr: its tiles' first words) on the device, or, when
        they do not fit _post_budget, the first tiles that do on the device (self.did) and the rest in mapped host
        memory (self.host_post; self.post_split: the first word there; kernels.cu HOST_SPLIT)."""
        from . import skip as sk
        n = len(post)
        budget = self._post_budget(free0)
        if 4 * (n + sk.PAD + 2) <= budget:
            self.did = self._upload_post(post, file, byte0)
            return
        need = f'{self._index.path}: {4 * n / 2 ** 30:.2f} GiB of postings, {max(budget, 0) / 2 ** 30:.2f} GiB of GPU memory for them'
        if not self.enable_host_postings:
            raise MemoryError(need + (' (enable_host_postings=True keeps the rest in host memory)'
                                      if self.implementation == 'cuda' else ''))
        # the most tiles whose words (+ padding) fit
        ts = max(0, int(np.searchsorted(4 * (np.asarray(rel_ptr, np.int64) + sk.PAD + 2), budget, side='right')) - 1)
        split = int(rel_ptr[ts])
        self.did = self._upload_post(post[:split], file, byte0)
        self.host_post = self._host_post(post[split:], file, byte0 + 4 * split, split)
        self.post_split = split
        warnings.warn(need + f': tiles {ts} to {len(rel_ptr) - 1} of {len(rel_ptr) - 1} ({4 * (n - split) / 2 ** 30:.2f} GiB) '
                      'stay in host memory (page-locked) and are read over the bus: slower searches', stacklevel=6)

    @staticmethod
    def _host_post(post, file, byte0, split):
        """``post`` in page-locked host memory mapped into the device's address space (gpu.HostArray), after a few
        zero words (loads that start before a run, aligned down) and before skip.PAD more; the lead keeps word offsets
        in the same 64-byte alignment on both sides of the split."""
        from . import tiled as tl
        from . import skip as sk
        from .gpu import HostArray
        n = len(post) + sk.PAD
        out = HostArray(n + (n & 1), lead=16 + (split & 15))
        for s0 in range(0, len(post), tl.CHUNK):
            s1 = min(len(post), s0 + tl.CHUNK)
            out.array[s0:s1] = post[s0:s1]
            tl.drop_cache(file, byte0 + 4 * s0, 4 * (s1 - s0))
        out.array[len(post):] = 0
        return out

    @staticmethod
    def _upload_post(post, file=None, byte0=0):
        """``post`` (a memmap slice of postings words) on the device, followed by skip.PAD zero words (and one more
        to an even length). Only the padding is zeroed: the rest of the device array is written once, chunk by chunk
        (zeros of the whole index were uploaded first before: a second pass over the device array, and host memory the
        size of the index). ``file`` / ``byte0``: the file and offset ``post`` maps, dropped from the page cache as it
        is uploaded (in a container the page cache can count against its memory limit)."""
        from . import gpu
        from . import tiled as tl
        from . import skip as sk
        n = len(post) + sk.PAD
        n += n & 1
        out = gpu.device_array(n, np.uint32)
        for s0 in range(0, len(post), tl.CHUNK):
            s1 = min(len(post), s0 + tl.CHUNK)
            out[s0:s1].copy_to_device(np.asarray(post[s0:s1]))
            if file is not None:
                tl.drop_cache(file, byte0 + 4 * s0, 4 * (s1 - s0))
        out[len(post):].copy_to_device(np.zeros(n - len(post), dtype=np.uint32))
        return out

    def _upload_run_lookup(self, pre, meta, a, t0, t1, upload, prefix=''):
        """Upload the run lookup of tiles [t0, t1) of the document index (pre 't_') or its block-max index ('bt_',
        file prefix ``prefix``) as c_tiled's fields: the tile-major tok_off rows (skip.tok_offsets), or with
        skip_pairs (-DSKIP_PAIRS) the tiles' sorted pair lists, a per-tile directory over token buckets (in tok_off)
        and the hot tokens' dense rows; for the document index also its skiplists' lookup (s_off: skip.skip_offsets,
        or with skip_pairs the tiles' lists of skiplist-bearing runs, skip.skip_pairs, and the hot rows' skiplist
        starts). -> (directory shift, buckets) or None, hot tokens."""
        from . import gpu
        from . import skip as sk
        from . import tiled as tl
        NT = int(meta['num_tokens'])
        doc = not prefix   # the document index: its skiplists' lookup too (the block-max index keeps them inline)
        for f in ('p_ptr', 'p_tok', 'p_off', 'hot_map', 'hot_tab', 's_off', 's_ptr', 's_tok', 'hot_skip'):
            setattr(self, pre + f, None)
        if not self.skip_pairs:
            # each (token, tile) run's start in the tile-major tok_off (a run ends at the next entry), and its
            # skiplist's start in the same shape (skip_off)
            tok_off = sk.tok_offsets(self._index.path, prefix=prefix)
            if not doc:
                setattr(self, pre + 'tok_off', upload(tok_off[t0 * (NT + 1):t1 * (NT + 1)], np.uint32))
                return None, 0
            # the document index: (run start, skiplist start) pairs in one table, so that a run's lookup also
            # finds its skiplist (kernels.cu sk_lookup_s: one 8-byte entry and the next run's start)
            skip_off = sk.skip_offsets(self._index.path)
            n = (t1 - t0) * (NT + 1)
            out = gpu.device_array(2 * max(n, 1), np.uint32)
            step = tl.CHUNK // 2
            for s0 in range(0, n, step):
                s1 = min(n, s0 + step)
                x = np.empty(2 * (s1 - s0), np.uint32)
                x[0::2] = tok_off[t0 * (NT + 1) + s0:t0 * (NT + 1) + s1]
                x[1::2] = skip_off[t0 * (NT + 1) + s0:t0 * (NT + 1) + s1]
                out[2 * s0:2 * s1].copy_to_device(x)
            setattr(self, pre + 'tok_off', out)
            return None, 0
        pptr = a['pair_ptr'].astype(np.int64)
        shift = sk.dir_shift(meta, np.median(np.diff(pptr[t0:t1 + 1])))
        d = sk.pair_directory(a['pair_tok'], pptr, NT, shift, t0, t1)
        setattr(self, pre + 'tok_off', upload(d.ravel(), np.uint32))
        setattr(self, pre + 'p_ptr', gpu.to_device((pptr[t0:t1 + 1] - pptr[t0]).astype(np.uint64)))
        setattr(self, pre + 'p_tok', upload(a['pair_tok'][pptr[t0]:pptr[t1]], np.uint32))
        setattr(self, pre + 'p_off', upload(a['pair_off'][pptr[t0]:pptr[t1]], np.uint32))
        # the tokens in most tiles: a dense row each (hot_map: token -> row, hot_tab: the rows; hot_skip: their skiplists'
        # starts), and every tile's skiplist-bearing runs (s_ptr / s_tok / s_off), for the other tokens
        T, g = int(meta['tile_size']), int(meta['skip_g'])
        tile_words = np.diff(a['tile_ptr'][t0:t1 + 1].astype(np.int64))
        if doc:
            sp, st, so = sk.skip_pairs(a['pair_tok'], a['pair_off'], pptr, tile_words, T, g, t0, t1)
            setattr(self, pre + 's_ptr', gpu.to_device(sp))
            setattr(self, pre + 's_tok', upload(st, np.uint32))
            setattr(self, pre + 's_off', upload(so, np.uint32))
        hot = sk.hot_rows(a['pair_tok'], a['pair_off'], pptr, tile_words, NT, t0, t1, **(dict(T=T, g=g) if doc else {}))
        if hot is None:
            return (shift, d.shape[1] - 1), 0
        setattr(self, pre + 'hot_map', upload(hot[0], np.uint32))
        setattr(self, pre + 'hot_tab', upload(hot[1].ravel(), np.uint64))
        if doc:
            setattr(self, pre + 'hot_skip', upload(hot[2].ravel(), np.uint32))
        return (shift, d.shape[1] - 1), int(hot[1].shape[1])

    def _init_native(self):
        from . import gpu
        B = self.max_batch
        try:
            self._init_tiled_device()
        except Exception as e:
            if 'OUT_OF_MEMORY' not in str(e):
                raise
            # (the postings themselves never run out: what does not fit stays in host memory)
            raise MemoryError(f'{self._index.path}: the run and skiplist lookups, the skiplists and the block-max index '
                              'do not fit this GPU; they always stay in GPU memory (only the document postings can stay '
                              'in host memory). Use more GPUs (multi_retriever) or a smaller num_docs') from e
        # per-batch state (select_topk resets it after every launch; the host in exhaustive mode)
        k = max(self.num_results, 0)
        self.stream = gpu.stream()
        self.ub_range = gpu.device_array(B, np.float32)
        self.threshold = gpu.zeros(B, np.float32)
        self.hist = gpu.zeros(B * HIST_SIZE, np.uint32)
        # the per-query counters in one buffer, copied back in one transfer per launch (u32 words): candidate lock (u64:
        # appends in flight / filters so far), candidates over all launches (u64), blocks visited (bm) / skipped (scan),
        # candidates of this launch (select_topk resets them), most candidates one launch held
        self.ctr = gpu.zeros(7 * B, np.uint32)
        self.h_ctr = gpu.pinned_array(7 * B, np.uint32)
        self.h_ctr[:] = 0
        self.cand_lock, self.h_cand_lock = self.ctr[0:2 * B].view(np.uint64), self.h_ctr[0:2 * B].view(np.uint64)
        self.cand_total, self.h_cand_total = self.ctr[2 * B:4 * B].view(np.uint64), self.h_ctr[2 * B:4 * B].view(np.uint64)
        self.blocks, self.h_blocks = self.ctr[4 * B:5 * B], self.h_ctr[4 * B:5 * B]
        self.cand_count, self.h_cand_count = self.ctr[5 * B:6 * B], self.h_ctr[5 * B:6 * B]
        self.cand_max, self.h_cand_max = self.ctr[6 * B:7 * B], self.h_ctr[6 * B:7 * B]
        self.cand_scores = gpu.device_array(B * self.cand_stride, np.float32)
        self.cand_dids = gpu.device_array(B * self.cand_stride, np.uint32)
        self.out = gpu.device_array(B * (2 * k + 1), np.uint32)
        self.h_out = gpu.pinned_array(B * (2 * k + 1), np.uint32)
        self.h_q = gpu.pinned_array(B + 1 + 2 * B * 1024, np.float32)
        # u32 / f32 views of the query buffer for _pack
        self._hq_f = np.asarray(self.h_q)
        self._hq_u = self._hq_f.view(np.uint32)
        self.d_q = gpu.device_array(B + 1 + 2 * B * 1024, np.float32)
        gpu.synchronize()
        from .cuda import CudaEngine
        self._cuda = CudaEngine(self)

    def delete(self, docnos=None, *, doc_ids=None):
        """FlashIndex.delete (persisted with the index), and this retriever's own bitmap updated in place: it never
        returns the deleted documents from its next search on (its first deletion allocates the bitmap).
        -> the number of documents newly deleted."""
        n = self._index.delete(docnos, doc_ids=doc_ids)
        self.reload_deleted()
        return n

    def reload_deleted(self):
        """Re-read the index's deleted-documents bitmap into this retriever (after FlashIndex.delete)."""
        w = self._deleted_words()
        if w is None:
            return
        if self._engine is not None:
            self._engine.set_deleted(w)
            return
        from . import gpu
        with self._device_context():
            if self.deleted is None:
                self.deleted = gpu.to_device(w)
                self._cuda.set_deleted()
            else:
                self.deleted.copy_to_device(w)
            gpu.synchronize()

    # -- pyterrier / lsr_benchmark entry points ----------------------------------------------------------------------

    def transform(self, inp):
        pt.require('FlashRetriever.transform')
        import pandas as pd
        import pyterrier_alpha as pta
        qids, counts, all_dids, all_scores = [], [], [], []
        pta.validate.query_frame(inp, ['query_toks'])
        recs = list(inp.itertuples())
        for i in range(0, len(recs), self.max_batch):
            chunk = recs[i:i + self.max_batch]
            queries = [self._encode_query(rec.query_toks.keys(), rec.query_toks.values()) for rec in chunk]
            for rec, (dids, scores) in zip(chunk, self._search_many(queries)):
                qids.append(rec.qid)
                counts.append(len(dids))
                all_dids.append(dids)
                all_scores.append(scores)
        # one bulk docno lookup and column-wise frame construction (a per-row Python loop with per-doc lookups cost
        # ~7 ms/query at k=1000 on MS MARCO v1 and ~45 ms on v2, many times the search itself)
        dids = np.concatenate(all_dids).astype(np.int64) if all_dids else np.empty(0, dtype=np.int64)
        return pd.DataFrame({
            'qid': np.repeat(np.array(qids, dtype=object), counts) if qids else np.empty(0, dtype=object),
            'docno': self._docnos(dids),
            'score': np.concatenate(all_scores) if all_scores else np.empty(0, dtype=np.float32),
        })

    def _docnos(self, dids):
        """Docnos of internal doc indices as a pyarrow-backed string array, decoded in one batch as raw (offsets, data)
        buffers."""
        import pandas as pd
        import pyarrow as pa
        n = len(dids)
        if n == 0:
            return pd.array(np.empty(0, dtype=object), dtype='string[pyarrow]')
        off, data = self.doc_id_lookup._reader.get_many_raw(np.ascontiguousarray(dids, dtype=np.int64))
        off = np.asarray(off, dtype=np.int64)
        assert off[-1] < 2**31, 'docno batch too large for 32-bit arrow offsets'
        if not isinstance(data, (bytes, bytearray, memoryview)):
            data = np.ascontiguousarray(data, dtype=np.uint8)
        arr = pa.StringArray.from_buffers(n, pa.py_buffer(off.astype(np.int32)), pa.py_buffer(data))
        return pd.arrays.ArrowStringArray(pa.chunked_array([arr]))

    def search(self, query_embeddings):
        """Retrieve for an iterable of ``(qid, tokens, values)`` triples; see :meth:`FlashIndex.search`."""
        out = []
        items = list(query_embeddings)
        for i in range(0, len(items), self.max_batch):
            chunk = items[i:i + self.max_batch]
            queries = [self._encode_query(tokens, values) for _, tokens, values in chunk]
            for (qid, _, _), (dids, scores) in zip(chunk, self._search_many(queries)):
                out.append([(qid, int(doc_id), float(score)) for doc_id, score in zip(dids, scores)])
        return out

    def _encode_query(self, tokens, weights):
        """Map (token, weight) pairs to (token id, weight) arrays, dropping tokens not in the index."""
        ids = self.tok2id.ids([str(t) for t in tokens])
        keep = (ids >= 0) & (ids < self.skip_nt1 - 1)   # (ids past num_tokens: left by an interrupted append)
        return ids[keep].astype(np.uint32), np.asarray(list(weights), dtype=np.float32)[keep]

    def _search_many(self, queries):
        """search_ids_batch with zero scores dropped."""
        out = []
        for dids, scores in self.search_ids_batch(queries):
            keep = scores > 0
            out.append((dids[keep], scores[keep]))
        return out

    # -- token-id level API ------------------------------------------------------------------------------------------

    def search_ids(self, query_token_ids, query_token_weights):
        """Run one query (token ids + weights); returns (doc_ids, scores) of up to num_results docs, best first."""
        return self._run_batch([(query_token_ids, query_token_weights)])[0]

    def search_ids_batch(self, queries):
        """Run several queries [(token_ids, weights), ...] (max_batch per launch); returns [(doc_ids, scores), ...]."""
        out = []
        for i in range(0, len(queries), self.max_batch):
            out.extend(self._run_batch(queries[i:i + self.max_batch]))
        return out

    def _run_batch(self, queries):
        if self._engine is not None:
            out = self._engine.run(queries)
            if self.h_tile_perm is not None:
                # per-tile reordering map: original doc ids, and ties ordered by them again
                m = np.uint32(self.tile_perm_mask)
                mapped = []
                for cd, cs in out:
                    cd = (cd & ~m) | self.h_tile_perm[cd].astype(np.uint32)
                    o = np.lexsort((cd, -cs))
                    mapped.append((cd[o], cs[o]))
                out = mapped
        else:
            with self._device_context():
                out = self._run_native(queries)
        if self.doc_offset:
            out = [(d.astype(np.uint32) + np.uint32(self.doc_offset), s) for d, s in out]
        return out

    def _collect_all(self, B):
        """Exhaustive mode: every query's candidates, already sorted on the device by (score desc, doc id), to the host;
        then the candidate counters are reset for the next launch."""
        out = []
        for q in range(B):
            n = int(self.h_cand_count[q])
            s0 = q * self.cand_stride
            cs = self.cand_scores[s0:s0 + n].copy_to_host(stream=self.stream)
            cd = self.cand_dids[s0:s0 + n].copy_to_host(stream=self.stream)
            out.append((cd, cs))
        self.stream.synchronize()
        if self.h_tile_perm is not None:
            # per-tile reordering map: original doc ids, and ties ordered by them again
            m = np.uint32(self.tile_perm_mask)
            mapped = []
            for cd, cs in out:
                cd = (cd & ~m) | self.h_tile_perm[cd].astype(np.uint32)
                o = np.lexsort((cd, -cs))
                mapped.append((cd[o], cs[o]))
            out = mapped
        self.cand_count[:B].copy_to_device(np.zeros(B, dtype=np.uint32), stream=self.stream)
        self.stream.synchronize()
        return out

    def _run_native(self, queries):
        B, N = self._pack(queries)
        self._cuda.search(B, N)
        return self._collect(B)

    def _pack(self, queries):
        """Pack the batch into the pinned query buffer: [B+1 offsets][N token ids][N weights], float32 but for the
        token ids, which are their u32 bit patterns (the kernels' QTOK: a float holds integers exactly only below
        2**24). Returns (B, N)."""
        B = len(queries)
        assert 0 < B <= self.max_batch
        max_terms = MAX_QUERY_TERMS if self.algorithm == 'bm' else 256   # scan: SK_MAXT (kernels.cu)
        h, hu = self._hq_f, self._hq_u
        if B == 1:
            ids, ws = queries[0]
            N = len(ids)
            assert N <= max_terms, f'at most {max_terms} query terms are supported'
            h[0], h[1] = 0, N
            hu[2:2 + N] = ids
            h[2 + N:2 + 2 * N] = ws
            return 1, N
        # one concatenate per array, straight into the buffer, instead of three slice assignments per query (~1.5 us
        # each); the offsets in plain Python (B small ints: faster than numpy's fromiter / cumsum)
        lens = [len(q[0]) for q in queries]
        assert max(lens) <= max_terms, f'at most {max_terms} query terms are supported'
        off = 0
        for i, n in enumerate(lens):
            h[i] = off
            off += n
        N = off
        h[B] = N
        if N:
            np.concatenate([q[0] for q in queries], out=hu[B + 1:B + 1 + N], casting='unsafe')
            np.concatenate([q[1] for q in queries], out=h[B + 1 + N:B + 1 + 2 * N], casting='unsafe')
        return B, N

    def _launch(self, queries):
        """Pack and queue a batch on the device without waiting (multi-device retrieval); then _wait_collect()."""
        B, N = self._pack(queries)
        self._cuda.launch(B, N)
        return B

    def _wait_collect(self, B):
        """Wait for a batch queued by _launch(); its top k as padded arrays (see _collect_padded), doc ids global."""
        self._cuda.drv.cuStreamSynchronize(self._cuda.stream)
        D, S, cnt = self._collect_padded(B)
        if self.doc_offset:
            D += np.uint32(self.doc_offset)
        return D, S, cnt

    @property
    def stats(self):
        """Counters since this retriever was made: queries, blocks visited (bm) or skipped (scan), candidates written
        (top k), the most one query held, candidate-buffer filters (native implementations: summed from the device
        counters when read, so a launch costs no host work for them)."""
        st = self._stats
        if self._cuda is not None:
            st['visited_blocks' if self.algorithm == 'bm' else 'skipped_blocks'] = int(self.h_blocks.astype(np.int64).sum())
            st['candidates'] = int(self.h_cand_total.sum())
            st['max_candidates'] = int(self.h_cand_max.max())
            st['filters'] = int((self.h_cand_lock >> np.uint64(32)).sum())
        return st

    @stats.setter
    def stats(self, value):
        self._stats = value

    def _collect(self, B):
        self._stats['queries'] += B
        if self.exhaustive:
            return self._collect_all(B)
        k = self.num_results
        if B == 1:     # one query: no padded arrays
            rec = self.h_out
            c = int(rec[2 * k])
            return [(rec[k:k + c].copy(), rec[:c].view(np.float32).copy())]
        D, S, cnt = self._padded(B)
        return [(D[q, :c], S[q, :c]) for q, c in enumerate(cnt.tolist())]

    def _collect_padded(self, B):
        """The batch's top k as padded arrays: doc ids [B, k] uint32 (index-local), scores [B, k] float32, counts [B];
        each row sorted by score descending, entries at and after its count undefined."""
        self._stats['queries'] += B
        return self._padded(B)

    def _padded(self, B):
        k = self.num_results
        H = self.h_out[:B * (2 * k + 1)].reshape(B, 2 * k + 1)
        cnt = H[:, 2 * k].astype(np.int64)
        S = H[:, :k].view(np.float32).copy()
        D = H[:, k:2 * k].copy()
        return D, S, cnt
