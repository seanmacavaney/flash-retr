"""OpenCL implementation of both algorithms (``retriever(implementation='opencl')``), for GPUs and CPUs without CUDA or
HIP: Intel, Apple and mobile GPUs, CPU runtimes such as PoCL, and any other OpenCL 1.2+ device.

``kernels.cl`` holds the kernels (core OpenCL C 1.2 only); this module builds them for the chosen device at first use
(pyopencl caches the binaries), uploads the index's skip-encoded postings and skiplists (flash_retr/skip.py), the run lookup (tile-major
run starts, skip.tok_offsets, and skiplist starts, skip.skip_offsets) and for 'bm' the index's block-max index (read by fr_bm_p1, a second program built for
it), and enqueues one launch sequence per batch of queries. Queries and results go through pinned (``ALLOC_HOST_PTR``, mapped once) staging
buffers.

Device selection (``device=``): an index into :func:`devices` (every device of every platform, in platform order), a
``pyopencl.Device``, or None: ``PYOPENCL_CTX`` (pyopencl's own variable, e.g. ``PYOPENCL_CTX=0:1``) if set, else the
first GPU, else the first device of any type.

Limits: 'scan' (blocks of 4096 documents) needs about 31 KB of local memory, 'bm' about 30 KB; at most 256 query
terms for 'bm' and the work-group size for 'scan'; k <= 4096.
"""
import os
from pathlib import Path

import numpy as np

from ..consts import HIST_SIZE, SORT_CAPACITY

SRC_PATH = Path(__file__).with_name('kernels.cl')
MAX_BLOCK_SIZE = 16384    # scan: posting counts per (token, block) are held as i16 in local memory
_SMEM_FIXED = 14464       # scan: per-term state and scalars (SMEM_* in kernels.cl)
SELECT_SMEM_BYTES = 6 * SORT_CAPACITY + 8 + 4 * (64 + 2)   # fr_select_topk (SEL_* in kernels.cl)
RS_TILE = 4096            # exhaustive radix sort (RS_* in kernels.cl)
RS_NT = 256


class OpenCLError(RuntimeError):
    pass


def smem_bytes(block_size):
    """Local memory of fr_scan_traverse for a block size (mirrors SMEM_BYTES in kernels.cl)."""
    return 4 * block_size + max(_SMEM_FIXED, 2 * block_size)


def _cl():
    try:
        import pyopencl as cl
    except ImportError as e:  # pragma: no cover
        raise OpenCLError("implementation='opencl' needs pyopencl (pip install pyopencl) and an OpenCL runtime") from e
    return cl


def devices():
    """Every OpenCL device, platform by platform (the indices ``device=`` refers to)."""
    cl = _cl()
    return [d for p in cl.get_platforms() for d in p.get_devices()]


def default_device(device=None):
    """The OpenCL device to run on (see the module docstring for the selection rule)."""
    cl = _cl()
    if isinstance(device, cl.Device):
        return device
    if device is not None:
        devs = devices()
        if not 0 <= int(device) < len(devs):
            raise OpenCLError(f'device={device}: there are {len(devs)} OpenCL devices ({[d.name.strip() for d in devs]})')
        return devs[int(device)]
    if os.environ.get('PYOPENCL_CTX'):
        return cl.create_some_context(interactive=False).devices[0]
    devs = devices()
    if not devs:
        raise OpenCLError('no OpenCL device found')
    gpus = [d for d in devs if d.type & cl.device_type.GPU]
    return (gpus or devs)[0]


class OpenCLIndexBuffers:
    """Read-only device buffers of named host arrays (the index's arrays for one retriever), on one device."""

    def __init__(self, device, arrays):
        cl = _cl()
        self.device = device
        self.ctx = cl.Context([device])
        limit = device.max_mem_alloc_size
        self.bufs = {}
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr)
            if arr.nbytes > limit:
                raise OpenCLError(f'{name} needs {arr.nbytes / 2**30:.1f} GB; the device allows buffers of {limit / 2**30:.1f} GB')
            host = arr if arr.nbytes else np.zeros(16, np.uint8)
            if name in ('post', 'p1_post') and (host.nbytes // 4) & 1:
                # an even number of words: the kernels load postings as 8-byte pairs (the word past an odd end is unused)
                b = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY, size=host.nbytes + 4)
                cl.enqueue_copy(cl.CommandQueue(self.ctx), b, host).wait()
                self.bufs[name] = b
                continue
            self.bufs[name] = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=host)

    def __getitem__(self, name):
        return self.bufs[name]


class OpenCLEngine:
    """Runs algorithm 'scan' or 'bm' with the OpenCL kernels for a ``FlashRetriever`` (see index.py)."""

    def __init__(self, retr, index_buffers):
        cl = _cl()
        self.cl = cl
        self.retr = r = retr
        self.algorithm = r.algorithm
        self.index = ix = index_buffers
        self.ctx = ix.ctx
        self.device = dev = ix.device
        self.block_size = bs = r.block_size
        limit = int(dev.local_mem_size)
        if bs < 64:
            raise OpenCLError(f'block_size must be >= 64 (whole 64-document skip buckets), got {bs}')
        if self.algorithm == 'scan':
            if bs & (bs - 1) or not 64 <= bs <= MAX_BLOCK_SIZE:
                raise OpenCLError(f"algorithm='scan' needs a power-of-two block_size in [64, {MAX_BLOCK_SIZE}], got {bs}")
            if smem_bytes(bs) > limit:
                raise OpenCLError(f'block_size {bs} needs {smem_bytes(bs)} B of local memory; {dev.name.strip()} allows {limit}. '
                                  f'Use a smaller retriever(block_size=...).')
        else:
            assert bs == 64, bs   # bm's blocks are the skip encoding's 64-document buckets
        self.num_threads, self.program, self.k = self._build(())
        self.profile = False
        self.queue = cl.CommandQueue(self.ctx, dev, properties=cl.command_queue_properties.PROFILING_ENABLE if self.profile else 0)
        B, k, NB = r.max_batch, max(r.num_results, 0), r.num_blocks
        self.B, self.stride = B, 2 * k + 1
        mf = cl.mem_flags

        def buf(nbytes):
            b = cl.Buffer(self.ctx, mf.READ_WRITE, size=max(int(nbytes), 16))
            cl.enqueue_fill_buffer(self.queue, b, np.uint32(0), 0, max(int(nbytes), 16) // 4 * 4)
            return b
        self.b_q = buf((B + 1 + 2 * B * 1024) * 4)
        self.b_threshold = buf(B * 4)
        self.b_ub_range = buf(B * 4)
        self.b_hist = buf(B * HIST_SIZE * 4)
        self.b_cand_scores = buf(B * r.cand_stride * 4)
        self.b_cand_dids = buf(B * r.cand_stride * 4)
        self.b_cand_count = buf(B * 4)
        self.b_blocks = buf(B * 4)
        self.b_out = buf(B * self.stride * 4)
        self.b_sel = buf(B * SORT_CAPACITY * 4)
        # soft deletes: the range's bitmap of deleted documents (a 16-byte placeholder and has_deleted=0 without)
        w = getattr(r, 'h_deleted', None)
        self.has_deleted = w is not None
        self.b_deleted = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=w) if w is not None else buf(16)
        if r.exhaustive:
            self.b_keys = [buf(B * r.cand_stride * 8) for _ in range(2)]
            self.b_rs_hist = buf(B * 16 * ((r.cand_stride + RS_TILE - 1) // RS_TILE) * 4)
            docbits = max(1, int(r.num_docs - 1).bit_length())
            self.rs_shifts = list(range(0, docbits, 4)) + list(range(32, 63, 4))
        if self.algorithm == 'bm':
            self.nunits = -(-NB // r.bm_unit)
            self.b_ent = buf(B * NB * 8)               # phase 1: (bound bits << 32) | block, per unit
            self.b_order = buf(B * self.nunits * 8)    # the units by their largest bound
            self.b_nranks = buf(B * 4)                 #   and how many have a bound > 0
        self.queue.finish()

        # pinned host staging buffers, mapped once for the engine's lifetime (DMA without a driver-side bounce copy)
        self._pinned = []

        def pinned(n, dtype):
            b = cl.Buffer(self.ctx, mf.READ_WRITE | mf.ALLOC_HOST_PTR, size=max(n * np.dtype(dtype).itemsize, 16))
            arr, _ = cl.enqueue_map_buffer(self.queue, b, cl.map_flags.READ | cl.map_flags.WRITE, 0, (n,), dtype)
            arr[:] = 0
            self._pinned.append((b, arr))
            return arr
        self.h_q = pinned(B + 1 + 2 * B * 1024, np.float32)
        self.h_out = pinned(B * self.stride, np.uint32)
        self.h_blocks = pinned(B, np.uint32)
        self.h_count = pinned(B, np.uint32)
        self._blocks_prev = np.zeros(B, dtype=np.int64)  # the device counters only grow: account the difference
        self.k['fr_select_topk'].set_args(self.b_cand_scores, self.b_cand_dids, self.b_cand_count, self.b_hist, self.b_threshold,
                                            self.b_ub_range, self.b_out, self.b_sel, np.int32(k), np.int32(r.cand_stride),
                                            cl.LocalMemory(SELECT_SMEM_BYTES))
        # kernels.cl TILED_PARAMS: the document index's runs, their lookup and their skiplists
        self.tiled_args = (ix['tile_ptr'], ix['tok_off'], ix['post'], ix['skip_ptr'], ix['skip_off'], ix['skip'],
                           np.int32(r.num_tiles))
        if self.algorithm == 'scan':
            self.k['fr_scan_traverse'].set_args(
                self.b_q, np.int32(B), np.int32(r.num_results), np.int32(NB), np.int32(r.cand_stride), ix['tok_max'],
                ix['post'], *self.tiled_args, self.b_threshold, self.b_ub_range, self.b_hist, self.b_cand_scores,
                self.b_cand_dids, self.b_cand_count, self.b_blocks, self.b_deleted, np.int32(self.has_deleted),
                cl.LocalMemory(smem_bytes(bs)))
        else:
            self._init_bm()
        self.gpu_ms = None
        self.stats = r.stats

    def _init_bm(self):
        r, ix, k = self.retr, self.index, self.k
        B, NB = self.B, r.num_blocks
        # phase 1: fr_bm_p1 from a second program, compiled for the block-max index (its chunk as BLOCK_SIZE, its tile
        # and skip groups), one work-group per (chunk, query)
        self.p1_threads, self.k_p1 = self._build_p1()
        self.p1_chunks = -(-(r.p1_shift + NB) // r.bound_chunk)
        self.k_p1.set_args(self.b_q, np.int32(B), ix['tok_max'], ix['p1_tile_ptr'], ix['p1_tok_off'], ix['p1_post'],
                           np.int32(r.p1_num_tiles), self.b_ub_range, self.b_ent, np.int32(NB), np.int32(r.p1_c0),
                           np.int32(r.p1_shift))
        k['fr_bm_usort'].set_args(self.b_ent, np.int32(NB), np.int32(self.nunits), self.b_order, self.b_nranks)
        k['fr_bm_traverse'].set_args(self.b_q, np.int32(B), *self.tiled_args, np.int32(NB), self.b_ent, self.b_order,
                                     np.int32(self.nunits), self.b_nranks, self.b_threshold, self.b_ub_range, self.b_hist,
                                     self.b_cand_scores, self.b_cand_dids, self.b_cand_count, np.int32(r.num_results),
                                     np.int32(r.cand_stride), self.b_blocks, self.b_deleted, np.int32(self.has_deleted))

    def set_deleted(self, words):
        """A new bitmap of deleted documents for this retriever's range (u32 words): uploaded, and the traversal
        kernel pointed at it."""
        cl = self.cl
        words = np.ascontiguousarray(words, dtype=np.uint32)
        if self.has_deleted:
            cl.enqueue_copy(self.queue, self.b_deleted, words)
        else:
            self.b_deleted = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=words)
            self.has_deleted = True
        name = 'fr_scan_traverse' if self.algorithm == 'scan' else 'fr_bm_traverse'
        n = self.k[name].get_info(cl.kernel_info.NUM_ARGS)
        last = n - 2 if self.algorithm == 'scan' else n - 1   # scan's local-memory argument comes last
        self.k[name].set_arg(last - 1, self.b_deleted)
        self.k[name].set_arg(last, np.int32(1))
        self.queue.finish()

    # -- compilation ------------------------------------------------------------------------------------------------
    def _compile(self, num_threads, extra, p1=False):
        cl, r = self.cl, self.retr
        if p1:   # fr_bm_p1: the block-max index
            opts = [f'-DBLOCK_SIZE={r.bound_chunk}', f'-DFR_TILE={r.p1_tile}', f'-DSKIP_G={int(r.p1_skip_g)}', '-DFR_BOUNDS_PASS']
        else:
            opts = [f'-DBLOCK_SIZE={self.block_size}', f'-DFR_TILE={r.index_tile}', f'-DSKIP_G={int(r.skip_g)}']
        opts += [f'-DNUM_THREADS={num_threads}', f'-DSKIP_NT1={int(r.skip_nt1)}']
        if self.algorithm == 'bm':
            opts += [f'-DBM_DOCS={r.bm_docs}', f'-DBM_UNIT={r.bm_unit}']
        opts += list(extra)
        if 'Portable Computing Language' in self.device.platform.name:
            # PoCL 5.0's default "loops" work-group method intermittently drops the candidates of a whole block from
            # the scan kernel (seen on x86; the GPU drivers tested are exact on the same source), while the
            # continuation-based method is exact. PoCL reads the variable when it compiles the kernel; the extra define
            # keys pyopencl's binary cache on it.
            method = os.environ.setdefault('POCL_WORK_GROUP_METHOD', 'cbs')
            opts.append(f'-DFR_POCL_WG_METHOD_{method}')
        try:
            return cl.Program(self.ctx, SRC_PATH.read_text()).build(options=opts, devices=[self.device])
        except cl.RuntimeError as e:
            raise OpenCLError(f'OpenCL build failed for {self.device.name.strip()}:\n{e}') from e

    def _kernel_names(self):
        if self.algorithm == 'scan':
            rs = ['fr_rs_keys', 'fr_rs_hist', 'fr_rs_scan', 'fr_rs_scatter', 'fr_rs_unpack'] if self.retr.exhaustive else []
            return ['fr_scan_traverse', 'fr_select_topk'] + rs
        return ['fr_bm_usort', 'fr_bm_traverse', 'fr_select_topk']

    def _build(self, extra):
        cl, dev = self.cl, self.device
        wg = cl.kernel_work_group_info
        top = min(1024, int(dev.max_work_group_size))
        top = min(top, self.block_size if self.algorithm == 'scan' else self.retr.bm_threads)
        dyn = {'fr_scan_traverse': smem_bytes(self.block_size), 'fr_select_topk': SELECT_SMEM_BYTES}
        for nt in (1024, 512, 256, 128, 64, 32):
            if nt > top:
                continue
            prog = self._compile(nt, extra)
            kernels = {n: cl.Kernel(prog, n) for n in self._kernel_names()}
            if all(kern.get_work_group_info(wg.WORK_GROUP_SIZE, dev) >= (min(nt, RS_NT) if n.startswith('fr_rs_') else nt) and
                   kern.get_work_group_info(wg.LOCAL_MEM_SIZE, dev) + dyn.get(n, 0) <= dev.local_mem_size
                   for n, kern in kernels.items()):
                return nt, prog, kernels
        raise OpenCLError(f'the kernels do not fit on {dev.name.strip()} with 32 or more work-items per work-group '
                          f'(block_size={self.block_size}' + (f', bm_docs={self.retr.bm_docs})' if self.algorithm == 'bm' else ')'))

    def _build_p1(self):
        """fr_bm_p1 with the largest work-group that fits the device. -> (work-group size, kernel)"""
        cl, dev, r = self.cl, self.device, self.retr
        wg = cl.kernel_work_group_info
        for nt in (1024, 512, 256):
            if nt > min(int(dev.max_work_group_size), r.bound_chunk):
                continue
            kern = cl.Kernel(self._compile(nt, (), p1=True), 'fr_bm_p1')
            if (kern.get_work_group_info(wg.WORK_GROUP_SIZE, dev) >= nt and
                    kern.get_work_group_info(wg.LOCAL_MEM_SIZE, dev) <= dev.local_mem_size):
                return nt, kern
        raise OpenCLError(f'fr_bm_p1 does not fit on {dev.name.strip()} (bound_chunk={r.bound_chunk})')

    def attrs(self):
        wg = self.cl.kernel_work_group_info
        return {name: {'max_threads': int(kern.get_work_group_info(wg.WORK_GROUP_SIZE, self.device)),
                       'local_mem': int(kern.get_work_group_info(wg.LOCAL_MEM_SIZE, self.device)),
                       'private_mem': int(kern.get_work_group_info(wg.PRIVATE_MEM_SIZE, self.device))}
                for name, kern in self.k.items()}

    # -- search -----------------------------------------------------------------------------------------------------
    def _account(self, B):
        cur = self.h_blocks[:B].astype(np.int64)
        self.stats['visited_blocks' if self.algorithm == 'bm' else 'skipped_blocks'] += int((cur - self._blocks_prev[:B]).sum())
        self._blocks_prev[:B] = cur
        self.stats['queries'] += B

    def _sort_all(self, B, max_n):
        """Sort every query's candidates by (score desc, doc id) on the device, in place in the candidate buffers."""
        cl, r, qu, k = self.cl, self.retr, self.queue, self.k
        nt = min(self.num_threads, RS_NT)
        ntiles = (max_n + RS_TILE - 1) // RS_TILE
        gx = min(4096, (max_n + nt - 1) // nt) * nt
        src, dst = self.b_keys
        stride = np.int32(r.cand_stride)
        k['fr_rs_keys'].set_args(self.b_cand_scores, self.b_cand_dids, self.b_cand_count, stride, src)
        cl.enqueue_nd_range_kernel(qu, k['fr_rs_keys'], (gx, B), (nt, 1))
        for shift in self.rs_shifts:
            k['fr_rs_hist'].set_args(src, self.b_cand_count, stride, np.int32(ntiles), np.int32(shift), self.b_rs_hist)
            cl.enqueue_nd_range_kernel(qu, k['fr_rs_hist'], (ntiles * nt, B), (nt, 1))
            k['fr_rs_scan'].set_args(self.b_rs_hist, np.int32(ntiles))
            cl.enqueue_nd_range_kernel(qu, k['fr_rs_scan'], (B * nt,), (nt,))
            k['fr_rs_scatter'].set_args(src, dst, self.b_cand_count, stride, np.int32(ntiles), np.int32(shift), self.b_rs_hist)
            cl.enqueue_nd_range_kernel(qu, k['fr_rs_scatter'], (ntiles * nt, B), (nt, 1))
            src, dst = dst, src
        k['fr_rs_unpack'].set_args(src, self.b_cand_count, stride, self.b_cand_scores, self.b_cand_dids)
        return cl.enqueue_nd_range_kernel(qu, k['fr_rs_unpack'], (gx, B), (nt, 1))

    def _collect_all(self, B, e0):
        """Exhaustive mode (num_results=-1): every query's candidates, sorted on the device by (score desc, doc id), to
        the host; the candidate counters are reset for the next launch."""
        cl, r, qu = self.cl, self.retr, self.queue
        cl.enqueue_copy(qu, self.h_blocks[:B], self.b_blocks, is_blocking=False)
        ev = cl.enqueue_copy(qu, self.h_count[:B], self.b_cand_count, is_blocking=True)
        max_n = int(self.h_count[:B].max())
        if max_n > 0:
            ev = self._sort_all(B, max_n)
        if self.profile:
            ev.wait()
            self.gpu_ms = (ev.profile.end - e0.profile.start) * 1e-6
        self._account(B)
        out = []
        for q in range(B):
            n = int(self.h_count[q])
            cs = np.empty(n, np.float32)
            cd = np.empty(n, np.uint32)
            if n:
                base = q * r.cand_stride * 4
                cl.enqueue_copy(qu, cs, self.b_cand_scores, src_offset=base, is_blocking=False)
                cl.enqueue_copy(qu, cd, self.b_cand_dids, src_offset=base, is_blocking=True)
            out.append((cd, cs))
        cl.enqueue_fill_buffer(qu, self.b_cand_count, np.uint32(0), 0, B * 4)
        qu.finish()
        return out

    def run(self, queries):
        """Run up to max_batch queries [(token_ids, weights), ...]; returns [(doc_ids, scores), ...] best first."""
        cl, r = self.cl, self.retr
        k, B, nt = max(r.num_results, 0), len(queries), self.num_threads
        assert 0 < B <= self.B
        max_terms = 256 if self.algorithm == 'bm' else nt
        assert all(len(ids) <= max_terms for ids, _ in queries), f'at most {max_terms} query terms are supported'
        N = sum(len(ids) for ids, _ in queries)
        h_q = self.h_q
        off = 0
        for i, (ids, ws) in enumerate(queries):
            n = len(ids)
            h_q[i] = off
            h_q.view(np.uint32)[B + 1 + off:B + 1 + off + n] = ids   # u32 bit patterns (kernels.cl QTOK)
            h_q[B + 1 + N + off:B + 1 + N + off + n] = ws
            off += n
        h_q[B] = N
        qu, kk, NB = self.queue, self.k, r.num_blocks
        cl.enqueue_copy(qu, self.b_q, h_q[:B + 1 + 2 * N], is_blocking=False)
        if self.algorithm == 'scan':
            kk['fr_scan_traverse'].set_arg(1, np.int32(B))
            e0 = cl.enqueue_nd_range_kernel(qu, kk['fr_scan_traverse'], (NB * nt, B), (nt, 1))
        else:
            self.k_p1.set_arg(1, np.int32(B))
            e0 = cl.enqueue_nd_range_kernel(qu, self.k_p1, (self.p1_chunks * self.p1_threads, B), (self.p1_threads, 1))
            cl.enqueue_nd_range_kernel(qu, kk['fr_bm_usort'], (B * nt,), (nt,))
            # one work-group per (query, rank of its units): the best units of every query first
            kk['fr_bm_traverse'].set_arg(1, np.int32(B))
            cl.enqueue_nd_range_kernel(qu, kk['fr_bm_traverse'], (B * nt, self.nunits), (nt, 1))
        if r.exhaustive:
            return self._collect_all(B, e0)
        e1 = cl.enqueue_nd_range_kernel(qu, kk['fr_select_topk'], (B * nt,), (nt,))
        cl.enqueue_copy(qu, self.h_blocks[:B], self.b_blocks, is_blocking=False)
        cl.enqueue_copy(qu, self.h_out[:B * self.stride], self.b_out, is_blocking=True)
        if self.profile:
            self.gpu_ms = (e1.profile.end - e0.profile.start) * 1e-6
        self._account(B)
        stride = self.stride
        out = []
        for q in range(B):
            rec = self.h_out[q * stride:(q + 1) * stride]
            count = int(rec[2 * k].view(np.int32))
            if count < 0:
                # more candidates tied around the threshold than the on-device sort holds: finish on the host
                # (select_topk has already reset the per-query state; the candidate buffer is still intact)
                self.stats['fallbacks'] += 1
                n = -count
                base = q * r.cand_stride * 4
                cs = np.empty(n, np.float32)
                cd = np.empty(n, np.uint32)
                cl.enqueue_copy(qu, cs, self.b_cand_scores, src_offset=base, is_blocking=False)
                cl.enqueue_copy(qu, cd, self.b_cand_dids, src_offset=base, is_blocking=True)
                top = np.argpartition(-cs, min(k, n) - 1)[:k] if n > k else np.arange(n)
                top = top[np.argsort(-cs[top], kind='stable')]
                out.append((cd[top], cs[top]))
            else:
                out.append((rec[k:k + count].copy(), rec[:count].view(np.float32).copy()))
        return out
