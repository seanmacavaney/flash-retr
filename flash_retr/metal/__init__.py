"""Metal implementation of both algorithms (``retriever(implementation='metal')``) for Apple GPUs, through pyobjc's
Metal binding (``pip install pyobjc-framework-Metal``; no Xcode needed: the kernels are compiled from source at first
use by the OS's Metal compiler, which caches the binaries).

``kernels.metal`` is a port of ``flash_retr/opencl/kernels.cl`` to the Metal Shading Language: the same algorithms on the same
skip-encoded index (flash_retr/skip.py), so this module mirrors ``flash_retr/opencl/__init__.py``. What differs on the host:

* Every buffer lives in shared (unified) memory: queries are packed straight into the query buffer and results read
  straight out of the output buffer, with no copies or staging buffers.
* All kernels take their buffers at fixed argument slots (``SLOTS``, the ``BUF_*`` of kernels.metal), so one binding per
  batch serves every dispatch of the batch's command buffer; scalars go in one ``Params`` struct (``setBytes``).
* A batch is one command buffer with one serial compute encoder (dispatches see each other's writes in order).

``device=``: an index into :func:`devices` (``MTLCopyAllDevices``), an ``MTLDevice``, or None (the system default).
``engine.gpu_ms`` holds the GPU time of the last batch's command buffer.

Limits are those of the OpenCL kernels (32 KB of threadgroup memory on Apple GPUs): at most 256 query terms for 'bm'
and the threadgroup size for 'scan'; k <= 4096.
"""
from pathlib import Path

import numpy as np

from ..consts import HIST_SIZE, SORT_CAPACITY

SRC_PATH = Path(__file__).with_name('kernels.metal')
MAX_BLOCK_SIZE = 16384
_SMEM_FIXED = 14464
RS_TILE = 4096
RS_NT = 256
# argument slots of kernels.metal (BUF_*); bm and the exhaustive radix sort share 22-24
SLOTS = {'params': 0, 'q': 1, 'tile_ptr': 2, 'tok_off': 3, 'tb': 4, 'skip_ptr': 5, 'skip_off': 6, 'skip': 7,
         'post': 10, 'tok_max': 11, 'threshold': 12, 'ub_range': 13, 'hist': 14, 'cand_scores': 15, 'cand_dids': 16,
         'cand_count': 17, 'blocks': 18, 'deleted': 19, 'out': 20, 'sel': 21, 'ent': 22, 'nranks': 24, 'order': 25,
         'rs_in': 22, 'rs_out': 23, 'rs_hist': 24}
# bm phase 1 (fr_bm_p1): the block-max index's arrays, bound at the doc index's slots for that dispatch (its runs at
# both BUF_TB and BUF_POST, as the document kernels read them)
P1_BIND = (('p1_tile_ptr', 2), ('p1_tok_off', 3), ('p1_post', 4), ('p1_post', 10))
P1_SLOTS = {slot for _, slot in P1_BIND}
# Params struct of kernels.metal (12 x i32)
P_BATCH, P_K, P_NB, P_STRIDE, P_TILES, P_DEL, P_NUNITS, P_NTILES, P_SHIFT, P_P1_C0, P_P1_TILES, P_P1_SHIFT = range(12)


class MetalError(RuntimeError):
    pass


def smem_bytes(block_size):
    """Threadgroup memory of fr_scan_traverse for a block size (SMEM_BYTES in kernels.metal)."""
    return 4 * block_size + max(_SMEM_FIXED, 2 * block_size)


def _mtl():
    try:
        import Metal
    except ImportError as e:  # pragma: no cover
        raise MetalError("implementation='metal' needs macOS and pyobjc's Metal binding (pip install pyobjc-framework-Metal)") from e
    return Metal


def devices():
    """Every Metal device (the indices ``device=`` refers to)."""
    Metal = _mtl()
    return list(Metal.MTLCopyAllDevices() or [])


def default_device(device=None):
    """The Metal device to run on: an index into devices(), an MTLDevice, or None (the system default)."""
    Metal = _mtl()
    if device is not None and not isinstance(device, (int, np.integer)):
        return device
    if device is not None:
        devs = devices()
        if not 0 <= int(device) < len(devs):
            raise MetalError(f'device={device}: there are {len(devs)} Metal devices ({[d.name() for d in devs]})')
        return devs[int(device)]
    dev = Metal.MTLCreateSystemDefaultDevice()
    if dev is None:
        raise MetalError('no Metal device found')
    return dev


def new_buffer(device, nbytes):
    """A shared-storage buffer of at least nbytes (16-byte multiple)."""
    Metal = _mtl()
    n = (max(int(nbytes), 16) + 15) // 16 * 16
    if n > device.maxBufferLength():
        raise MetalError(f'a buffer of {n / 2**30:.1f} GB exceeds the device limit of {device.maxBufferLength() / 2**30:.1f} GB')
    b = device.newBufferWithLength_options_(n, Metal.MTLResourceStorageModeShared)
    if b is None:
        raise MetalError(f'could not allocate {n / 2**30:.2f} GB')
    return b


def view(buf, dtype):
    """A writable numpy view of a shared buffer's whole contents."""
    return np.frombuffer(buf.contents().as_buffer(buf.length()), dtype=dtype)


class MetalIndexBuffers:
    """Read-only shared buffers of named host arrays (the index tables of one block size), on one device."""

    def __init__(self, device, arrays):
        self.device = device
        self.bufs = {}
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr)
            # postings: an even number of words (the kernels load them as 8-byte pairs; the word past an odd end is
            # unused)
            b = new_buffer(device, arr.nbytes + (4 if name == 'post' else 0))
            if arr.nbytes:
                view(b, np.uint8)[:arr.nbytes] = arr.reshape(-1).view(np.uint8)
            self.bufs[name] = b

    def __getitem__(self, name):
        return self.bufs[name]


_LIBS = {}   # (device registry id, source, macros) -> MTLLibrary: retrievers with the same settings share kernels


class MetalEngine:
    """Runs algorithm 'scan' or 'bm' with the Metal kernels for a ``FlashRetriever`` (see index.py)."""

    def __init__(self, retr, index_buffers):
        Metal = self.Metal = _mtl()
        import objc
        self.objc = objc
        self.retr = r = retr
        self.algorithm = r.algorithm
        self.index = ix = index_buffers
        self.device = dev = ix.device
        self.block_size = bs = r.block_size
        self.pass1 = self.algorithm == 'bm'                 # bm phase 1 over the block-max index (fr_bm_p1)
        limit = int(dev.maxThreadgroupMemoryLength())
        if self.algorithm == 'scan':
            if bs & (bs - 1) or not 64 <= bs <= MAX_BLOCK_SIZE:
                raise MetalError(f"algorithm='scan' needs a power-of-two block_size in [64, {MAX_BLOCK_SIZE}], got {bs}")
            if smem_bytes(bs) > limit:
                raise MetalError(f'block_size {bs} needs {smem_bytes(bs)} B of threadgroup memory; {dev.name()} allows '
                                 f'{limit}. Use a smaller retriever(block_size=...).')
        else:
            assert bs == 64, bs   # bm's blocks are the skip encoding's 64-document buckets
        self.num_threads, self.k = self._build({})
        if self.pass1:
            self.p1_threads, self.p1_k = self._build_p1()
        self.queue = dev.newCommandQueue()
        B, k, NB = r.max_batch, max(r.num_results, 0), r.num_blocks
        self.B, self.stride = B, 2 * k + 1
        self.bufs = dict(ix.bufs)

        def buf(name, nbytes, dtype=np.uint32, zero=True):
            b = new_buffer(dev, nbytes)
            self.bufs[name] = b
            v = view(b, dtype)
            if zero:
                v[:] = 0
            return v
        self.h_q = buf('q', (B + 1 + 2 * B * 1024) * 4, np.float32)
        buf('threshold', B * 4)
        buf('ub_range', B * 4)
        buf('hist', B * HIST_SIZE * 4)
        self.h_cand_scores = buf('cand_scores', B * r.cand_stride * 4, np.float32, zero=False)
        self.h_cand_dids = buf('cand_dids', B * r.cand_stride * 4, zero=False)
        self.h_count = buf('cand_count', B * 4)
        self.h_blocks = buf('blocks', B * 4)
        self.h_out = buf('out', B * self.stride * 4)
        buf('sel', B * SORT_CAPACITY * 4, zero=False)
        w = getattr(r, 'h_deleted', None)
        self.has_deleted = w is not None
        if w is not None:
            buf('deleted', w.nbytes)[:len(w)] = w
        else:
            buf('deleted', 16)
        if r.exhaustive:
            buf('rs_in', B * r.cand_stride * 8, zero=False)
            buf('rs_out', B * r.cand_stride * 8, zero=False)
            buf('rs_hist', B * 16 * ((r.cand_stride + RS_TILE - 1) // RS_TILE) * 4)
            self.rs_bufs = (self.bufs['rs_in'], self.bufs['rs_out'])
            docbits = max(1, int(r.num_docs - 1).bit_length())
            self.rs_shifts = list(range(0, docbits, 4)) + list(range(32, 63, 4))
        if self.algorithm == 'bm':
            self.nunits = -(-NB // r.bm_unit)
            buf('ent', B * NB * 8, zero=False)               # phase 1: (bound bits << 32) | block, per unit
            buf('order', B * self.nunits * 8, zero=False)    # the units by their largest bound
            buf('nranks', B * 4)                             #   and how many have a bound > 0
        self.params = np.zeros(12, np.int32)
        self.params[[P_K, P_NB, P_STRIDE, P_TILES, P_DEL, P_NUNITS]] = (
            r.num_results, NB, r.cand_stride, r.num_tiles, int(self.has_deleted), getattr(self, 'nunits', 0))
        if self.pass1:
            self.params[[P_P1_C0, P_P1_TILES, P_P1_SHIFT]] = (r.p1_c0, r.p1_num_tiles, r.p1_shift)
            S = r.bound_chunk
            self.p1_chunks = (r.p1_shift + NB + S - 1) // S
        # every slot this engine binds, in slot order (the radix sort's ping-pong slots are rebound per pass)
        names = {}
        for name in self.bufs:
            if not name.startswith('p1_'):
                names[SLOTS[name]] = name
        names[SLOTS['tb']] = 'post'   # the document kernels read the runs through t_tb (BUF_TB)
        self.bound = sorted(names.items())
        self._blocks_prev = np.zeros(B, dtype=np.int64)
        self.gpu_ms = None
        self.stats = r.stats

    def set_deleted(self, words):
        """A new bitmap of deleted documents for this retriever's range (u32 words)."""
        words = np.ascontiguousarray(words, dtype=np.uint32)
        b = self.bufs['deleted']
        if b.length() < words.nbytes:
            b = self.bufs['deleted'] = new_buffer(self.device, words.nbytes)   # bound by name at each batch
        view(b, np.uint32)[:len(words)] = words
        self.has_deleted = True
        self.params[P_DEL] = 1

    # -- compilation ------------------------------------------------------------------------------------------------
    def _macros(self, num_threads, extra):
        r = self.retr
        m = {'BLOCK_SIZE': str(self.block_size), 'NUM_THREADS': str(num_threads), 'FR_TILE': str(r.index_tile)}
        if self.algorithm == 'bm':
            m.update(BM_DOCS=str(r.bm_docs), BM_UNIT=str(r.bm_unit))
        m.update(SKIP_G=str(int(r.skip_g)), SKIP_NT1=str(int(r.skip_nt1)))
        m.update({k: str(v) for k, v in extra.items()})
        return m

    def _build_p1(self):
        """fr_bm_p1, compiled for the block-max index: its chunk as BLOCK_SIZE, its tile and skip groups."""
        r, dev = self.retr, self.device
        limit = int(dev.maxThreadgroupMemoryLength())
        for nt in (1024, 512, 256):
            m = {'BLOCK_SIZE': str(r.bound_chunk), 'NUM_THREADS': str(nt), 'FR_TILE': str(r.p1_tile),
                 'SKIP_G': str(r.p1_skip_g), 'SKIP_NT1': str(int(r.skip_nt1)), 'FR_BOUNDS_PASS': '1',
                 'BM_UNIT': str(r.bm_unit)}
            fn = self._compile(m).newFunctionWithName_('fr_bm_p1')
            pso, err = dev.newComputePipelineStateWithFunction_error_(fn, None)
            if pso is None:
                raise MetalError(f'pipeline fr_bm_p1: {err}')
            if pso.maxTotalThreadsPerThreadgroup() >= nt and pso.staticThreadgroupMemoryLength() <= limit:
                return nt, pso
        raise MetalError(f'fr_bm_p1 does not fit on {dev.name()} (bound_chunk={r.bound_chunk})')

    def _compile(self, macros):
        Metal, dev = self.Metal, self.device
        src = SRC_PATH.read_text()
        key = (int(dev.registryID()), src, tuple(sorted(macros.items())))
        if key not in _LIBS:
            opts = Metal.MTLCompileOptions.new()
            opts.setPreprocessorMacros_(macros)
            opts.setFastMathEnabled_(False)   # IEEE float semantics: exact sums and comparisons as in the other kernels
            opts.setLanguageVersion_(Metal.MTLLanguageVersion3_0)   # device atomic_float
            lib, err = dev.newLibraryWithSource_options_error_(src, opts, None)
            if lib is None:
                raise MetalError(f'Metal build failed for {dev.name()}:\n{err}')
            _LIBS[key] = lib
        return _LIBS[key]

    def _kernel_names(self):
        if self.algorithm == 'scan':
            rs = ['fr_rs_keys', 'fr_rs_hist', 'fr_rs_scan', 'fr_rs_scatter', 'fr_rs_unpack'] if self.retr.exhaustive else []
            return ['fr_scan_traverse', 'fr_select_topk'] + rs
        return ['fr_bm_usort', 'fr_bm_traverse', 'fr_select_topk']

    def _build(self, extra):
        dev = self.device
        limit = int(dev.maxThreadgroupMemoryLength())
        top = min(1024, self.block_size if self.algorithm == 'scan' else self.retr.bm_threads)
        errors = []
        for nt in (1024, 512, 256, 128, 64, 32):
            if nt > top:
                continue
            lib = self._compile(self._macros(nt, extra))
            psos = {}
            for n in self._kernel_names():
                fn = lib.newFunctionWithName_(n)
                if fn is None:
                    raise MetalError(f'kernel {n} missing from the Metal library (block_size={self.block_size})')
                pso, err = dev.newComputePipelineStateWithFunction_error_(fn, None)
                if pso is None:
                    raise MetalError(f'pipeline {n}: {err}')
                psos[n] = pso
            ok = all(pso.maxTotalThreadsPerThreadgroup() >= (min(nt, RS_NT) if n.startswith('fr_rs_') else nt) and
                     pso.staticThreadgroupMemoryLength() <= limit for n, pso in psos.items())
            if ok:
                return nt, psos
            errors.append(nt)
        raise MetalError(f'the kernels do not fit on {dev.name()} with 32 or more threads per threadgroup '
                         f'(block_size={self.block_size}' + (f', bm_docs={self.retr.bm_docs})' if self.algorithm == 'bm' else ')'))

    def attrs(self):
        return {n: {'max_threads': int(p.maxTotalThreadsPerThreadgroup()), 'local_mem': int(p.staticThreadgroupMemoryLength()),
                    'simd_width': int(p.threadExecutionWidth())} for n, p in self.k.items()}

    # -- search -----------------------------------------------------------------------------------------------------
    def _encoder(self):
        cb = self.queue.commandBufferWithUnretainedReferences()
        enc = cb.computeCommandEncoder()
        # one setBuffers call per run of consecutive slots (~0.4 us per buffer saved over setBuffer)
        run = []
        for slot, name in self.bound + [(None, None)]:
            if run and slot != run[0][0] + len(run):
                enc.setBuffers_offsets_withRange_([self.bufs[n] for _, n in run], [0] * len(run), (run[0][0], len(run)))
                run = []
            if slot is not None:
                run.append((slot, name))
        return cb, enc

    def _params(self, enc):
        p = self.params.tobytes()
        enc.setBytes_length_atIndex_(p, len(p), 0)

    def _dispatch(self, enc, name, groups, threads):
        enc.setComputePipelineState_(self.k[name])
        gx, gy = groups if isinstance(groups, tuple) else (groups, 1)
        enc.dispatchThreadgroups_threadsPerThreadgroup_(self.Metal.MTLSizeMake(int(gx), int(gy), 1),
                                                        self.Metal.MTLSizeMake(int(threads), 1, 1))

    def _finish(self, cb, enc):
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if cb.error() is not None:
            raise MetalError(f'Metal command buffer failed: {cb.error()}')
        self.gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3

    def _account(self, B):
        cur = self.h_blocks[:B].astype(np.int64)
        self.stats['visited_blocks' if self.algorithm == 'bm' else 'skipped_blocks'] += int((cur - self._blocks_prev[:B]).sum())
        self._blocks_prev[:B] = cur
        self.stats['queries'] += B

    def _sort_all(self, B, max_n):
        """Sort every query's candidates by (score desc, doc id) on the device, in place in the candidate buffers."""
        r = self.retr
        nt = min(self.num_threads, RS_NT)
        ntiles = (max_n + RS_TILE - 1) // RS_TILE
        gx = min(4096, (max_n + nt - 1) // nt)
        self.params[P_NTILES] = ntiles
        cb, enc = self._encoder()
        src, dst = self.rs_bufs
        enc.setBuffer_offset_atIndex_(src, 0, SLOTS['rs_in'])
        self._params(enc)
        self._dispatch(enc, 'fr_rs_keys', (gx, B), nt)
        for shift in self.rs_shifts:
            self.params[P_SHIFT] = shift
            self._params(enc)
            enc.setBuffer_offset_atIndex_(src, 0, SLOTS['rs_in'])
            enc.setBuffer_offset_atIndex_(dst, 0, SLOTS['rs_out'])
            self._dispatch(enc, 'fr_rs_hist', (ntiles, B), nt)
            self._dispatch(enc, 'fr_rs_scan', B, nt)
            self._dispatch(enc, 'fr_rs_scatter', (ntiles, B), nt)
            src, dst = dst, src
        enc.setBuffer_offset_atIndex_(src, 0, SLOTS['rs_in'])
        self._dispatch(enc, 'fr_rs_unpack', (gx, B), nt)
        self._finish(cb, enc)

    def _collect_all(self, B):
        """Exhaustive mode (num_results=-1): every query's candidates sorted by (score desc, doc id); the candidate
        counters are reset for the next launch."""
        r = self.retr
        max_n = int(self.h_count[:B].max())
        ms = self.gpu_ms
        if max_n > 0:
            self._sort_all(B, max_n)
            self.gpu_ms += ms
        self._account(B)
        out = []
        for q in range(B):
            n = int(self.h_count[q])
            base = q * r.cand_stride
            out.append((self.h_cand_dids[base:base + n].copy(), self.h_cand_scores[base:base + n].copy()))
        self.h_count[:B] = 0
        return out

    def run(self, queries):
        """Run up to max_batch queries [(token_ids, weights), ...]; returns [(doc_ids, scores), ...] best first."""
        # the command buffers and encoders pyobjc hands back are autoreleased: drain them per batch (outside a Cocoa
        # run loop nothing else would, and a queue blocks once 64 command buffers are alive)
        with self.objc.autorelease_pool():
            return self._run(queries)

    def _run(self, queries):
        r = self.retr
        k, B, nt = max(r.num_results, 0), len(queries), self.num_threads
        assert 0 < B <= self.B
        max_terms = 256 if self.algorithm == 'bm' else nt
        assert all(len(ids) <= max_terms for ids, _ in queries), f'at most {max_terms} query terms are supported'
        h_q = self.h_q
        if B == 1:
            ids, ws = queries[0]
            N = len(ids)
            h_q[0], h_q[1] = 0, N
            h_q.view(np.uint32)[2:2 + N] = ids
            h_q[2 + N:2 + 2 * N] = ws
        else:
            lens = np.fromiter((len(ids) for ids, _ in queries), dtype=np.int64, count=B)
            N = int(lens.sum())
            h_q[:B] = np.cumsum(lens) - lens
            h_q[B] = N
            if N:
                h_q.view(np.uint32)[B + 1:B + 1 + N] = np.concatenate([ids for ids, _ in queries])
                h_q[B + 1 + N:B + 1 + 2 * N] = np.concatenate([ws for _, ws in queries])
        NB = r.num_blocks
        self.params[P_BATCH] = B
        cb, enc = self._encoder()
        self._params(enc)
        if self.algorithm == 'scan':
            self._dispatch(enc, 'fr_scan_traverse', (NB, B), nt)
        else:
            # phase 1: the block-max index at the doc index's slots for this one dispatch, then the doc index again
            for name, slot in P1_BIND:
                enc.setBuffer_offset_atIndex_(self.bufs[name], 0, slot)
            enc.setComputePipelineState_(self.p1_k)
            enc.dispatchThreadgroups_threadsPerThreadgroup_(self.Metal.MTLSizeMake(int(self.p1_chunks), B, 1),
                                                            self.Metal.MTLSizeMake(int(self.p1_threads), 1, 1))
            for slot, name in self.bound:
                if slot in P1_SLOTS:
                    enc.setBuffer_offset_atIndex_(self.bufs[name], 0, slot)
            self._dispatch(enc, 'fr_bm_usort', B, nt)
            # one threadgroup per (query, rank of its units): the best units of every query first
            self._dispatch(enc, 'fr_bm_traverse', (B, self.nunits), nt)
        if r.exhaustive:
            self._finish(cb, enc)
            return self._collect_all(B)
        self._dispatch(enc, 'fr_select_topk', B, nt)
        self._finish(cb, enc)
        self._account(B)
        stride = self.stride
        out = []
        for q in range(B):
            rec = self.h_out[q * stride:(q + 1) * stride]
            count = int(rec[2 * k].view(np.int32))
            if count < 0:
                # more candidates tied around the threshold than the on-device sort holds: finish on the host
                self.stats['fallbacks'] += 1
                n = -count
                base = q * r.cand_stride
                cs = self.h_cand_scores[base:base + n]
                cd = self.h_cand_dids[base:base + n]
                top = np.argpartition(-cs, min(k, n) - 1)[:k] if n > k else np.arange(n)
                top = top[np.argsort(-cs[top], kind='stable')]
                out.append((cd[top].copy(), cs[top].copy()))
            else:
                out.append((rec[k:k + count].copy(), rec[:count].view(np.float32).copy()))
        return out
