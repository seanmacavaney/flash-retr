"""Native implementation of both algorithms (``retriever(implementation='cuda' | 'hip')``): NVIDIA GPUs and, through
HIP, AMD GPUs.

``kernels.cu`` holds the kernels; this module compiles them for the current device (``nvcc`` if one can be found,
else ``libnvrtc``), caches the cubin under ``~/.cache/flash-retr-cuda`` and launches them through the CUDA driver API via
ctypes. Device memory is ``flash_retr.gpu``'s (the index, the per-query state and the pinned staging buffers of
``FlashRetriever`` are reused); only their pointers are passed here, so no numba, torch, cupy or cuda-python is needed.

Build requirements: a CUDA toolkit whose ``nvcc`` supports the device (``$FLASH_RETR_NVCC``, ``$CUDA_HOME/bin/nvcc``,
``nvcc`` on PATH or ``/usr/local/cuda*/bin/nvcc``), or failing that a ``libnvrtc.so.12`` (``$CUDA_HOME/lib64``,
``/usr/local/cuda*/lib64`` or the ``nvidia-cuda-nvrtc-cu12`` wheel). ``FLASH_RETR_CUDA_CACHE`` overrides the cache dir.

On ROCm (``flash_retr._backend.IS_HIP``) the same kernels.cu, with ``hip_compat.h``
force-included (lane-mask widths, ``__ldcg``, the float16 conversion), is compiled for the device's
``gfx*`` target with ``hipcc --genco`` (``$FLASH_RETR_HIPCC``, ``$ROCM_PATH/bin/hipcc``, ``hipcc`` on PATH or
``/opt/rocm*/bin/hipcc``; else ``libhiprtc``) and launched through the HIP module API of the ``libamdhip64`` numba-hip
has loaded, whose entry points mirror the driver API used here one to one (``cuX`` -> ``hipX``, see gpu._HIP_NAMES).
"""
import ctypes
import weakref
import glob
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .._backend import IS_HIP
from .. import gpu
from ..gpu import (CudaError, HostArray, _loaded_library, device_arch, driver, stream_handle)  # noqa: F401 (HostArray: re-export)
from ..consts import BM_UNIT, BM_UNIT_MAX, BM_UNITS_MAX   # also BM_UNIT_MAX / BM_UNITS_MAX in kernels.cu

SRC_PATH = Path(__file__).with_name('kernels.cu')
HIP_COMPAT_PATH = Path(__file__).with_name('hip_compat.h')  # force-included for AMD GPUs
NUM_THREADS = 1024
ZERO_COPY_OUT_WORDS = 8192   # results of at most this many u32 words are written straight to host memory
PORTABLE_SHARED_BYTES = 48 * 1024
_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8


# ---------------------------------------------------------------------------------------------------------------------
# compilation


def _find_nvcc():
    cands = [os.environ.get('FLASH_RETR_NVCC'), os.path.join(os.environ.get('CUDA_HOME', ''), 'bin', 'nvcc'), shutil.which('nvcc')]
    cands += sorted(glob.glob('/usr/local/cuda*/bin/nvcc'), reverse=True)
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def _find_nvrtc():
    cands = []
    if os.environ.get('CUDA_HOME'):
        cands += glob.glob(os.path.join(os.environ['CUDA_HOME'], 'lib64', 'libnvrtc.so*'))
    cands += sorted(glob.glob('/usr/local/cuda*/lib64/libnvrtc.so.1[2-9]'), reverse=True)
    try:
        import nvidia.cuda_nvrtc as _w
        cands += glob.glob(os.path.join(os.path.dirname(_w.__file__), 'lib', 'libnvrtc.so*'))
    except ImportError:
        pass
    cands += ['libnvrtc.so.12', 'libnvrtc.so']
    for c in cands:
        try:
            return ctypes.CDLL(c)
        except OSError:
            continue
    return None


def _rocm_roots():
    return [r for r in [os.environ.get('ROCM_PATH')] + sorted(glob.glob('/opt/rocm*'), reverse=True)
            + sorted(glob.glob('/opt/rocm/core-*'), reverse=True) if r]


def _find_hipcc():
    cands = [os.environ.get('FLASH_RETR_HIPCC'), shutil.which('hipcc')] + [os.path.join(r, 'bin', 'hipcc') for r in _rocm_roots()]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def _find_hiprtc():
    cands = [_loaded_library('libhiprtc'), 'libhiprtc.so']
    for r in _rocm_roots():
        cands += sorted(glob.glob(os.path.join(r, 'lib', 'libhiprtc.so*')))
    for c in cands:
        if not c:
            continue
        try:
            return ctypes.CDLL(c)
        except OSError:
            continue
    return None


def _compile_nvcc(nvcc, src, arch, out, extra):
    cmd = [nvcc, '-cubin', '-O3', f'-arch=sm_{arch}', '-Xptxas', '-v', '-o', str(out), str(src)] + list(extra)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise CudaError(f'nvcc failed: {" ".join(cmd)}\n{res.stderr}')
    return res.stderr  # ptxas resource usage


def _compile_hipcc(hipcc, src, arch, out, extra):
    # --genco: a device-only code object (clang offload bundle) that hipModuleLoadData accepts
    cmd = [hipcc, '--genco', f'--offload-arch={arch}', '-O3', '-Rpass-analysis=kernel-resource-usage', '-include', str(HIP_COMPAT_PATH),
           '-o', str(out), str(src)] + list(extra)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise CudaError(f'hipcc failed: {" ".join(cmd)}\n{res.stderr}')
    return res.stderr  # per-kernel resource usage remarks


def _compile_rtc(lib, source, arch, out, extra):
    """Runtime compilation with libnvrtc (CUDA) or libhiprtc (HIP), whose APIs differ only in the prefix and in the
    name of the code getters."""
    pre, code, arch_opt = ('hiprtc', 'Code', f'--gpu-architecture={arch}') if IS_HIP else ('nvrtc', 'CUBIN', f'--gpu-architecture=sm_{arch}')
    fn = lambda name: getattr(lib, pre + name)
    fn('GetErrorString').restype = ctypes.c_char_p

    def check(rc):
        if rc != 0:
            raise CudaError(f'{pre} error {rc}: {fn("GetErrorString")(rc).decode()}')

    prog = ctypes.c_void_p()
    check(fn('CreateProgram')(ctypes.byref(prog), source.encode(), b'kernels.cu', 0, None, None))
    opts = [arch_opt, '-O3'] + list(extra)
    c_opts = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    rc = fn('CompileProgram')(prog, len(opts), c_opts)
    log_size = ctypes.c_size_t()
    fn('GetProgramLogSize')(prog, ctypes.byref(log_size))
    log = ctypes.create_string_buffer(max(1, log_size.value))
    fn('GetProgramLog')(prog, log)
    if rc != 0:
        raise CudaError(f'{pre} failed ({fn("GetErrorString")(rc).decode()}):\n{log.value.decode()}')
    size = ctypes.c_size_t()
    check(fn(f'Get{code}Size')(prog, ctypes.byref(size)))
    buf = ctypes.create_string_buffer(size.value)
    check(fn(f'Get{code}')(prog, buf))
    fn('DestroyProgram')(ctypes.byref(prog))
    Path(out).write_bytes(buf.raw)
    return log.value.decode()


def build_cubin(arch=None, extra_flags=(), force=False):
    """Compile kernels.cu for ``sm_<arch>`` / ``gfx*`` (default: the current device) and return (code object path,
    compiler log)."""
    if arch is None:
        arch = device_arch()
    source = SRC_PATH.read_text()
    if IS_HIP:
        source = HIP_COMPAT_PATH.read_text() + '\n#line 1 "kernels.cu"\n' + source  # what hipcc -include compiles
    compiler = _find_hipcc() if IS_HIP else _find_nvcc()
    tool = compiler or ('hiprtc' if IS_HIP else 'nvrtc')
    key = hashlib.sha1((source + str(arch) + str(tuple(extra_flags)) + tool).encode()).hexdigest()[:16]
    cache = Path(os.environ.get('FLASH_RETR_CUDA_CACHE', Path.home() / '.cache' / 'flash-retr-cuda'))
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / (f'kernels.{arch}.{key}.hsaco' if IS_HIP else f'kernels.sm_{arch}.{key}.cubin')
    log_path = out.with_suffix('.log')
    if out.exists() and not force:
        return out, (log_path.read_text() if log_path.exists() else '')
    if compiler:
        log = (_compile_hipcc if IS_HIP else _compile_nvcc)(compiler, SRC_PATH, arch, out, extra_flags)
    else:
        lib = _find_hiprtc() if IS_HIP else _find_nvrtc()
        if lib is None:
            raise CudaError('neither hipcc nor libhiprtc found; set ROCM_PATH or FLASH_RETR_HIPCC' if IS_HIP
                            else 'neither nvcc nor libnvrtc found; set CUDA_HOME or FLASH_RETR_NVCC')
        log = _compile_rtc(lib, source, arch, out, extra_flags)
    log_path.write_text(f'# {tool}\n{log}')
    return out, log


# ---------------------------------------------------------------------------------------------------------------------
# module / launches

_FUNC_ATTR_NUM_REGS = 4
_FUNC_ATTR_LOCAL_SIZE_BYTES = 3
_FUNC_ATTR_SHARED_SIZE_BYTES = 1


class Module:
    """A loaded cubin with its kernels. ``kernel.attrs`` reports registers / local / static shared bytes."""

    def __init__(self, cubin_path):
        self.drv = driver()
        gpu.current_context()  # a context current on this thread (device 0's primary one if none is)
        data = Path(cubin_path).read_bytes()
        self._image = ctypes.create_string_buffer(data, len(data))
        self.handle = ctypes.c_void_p()
        self.drv.cuModuleLoadData(ctypes.byref(self.handle), ctypes.cast(self._image, ctypes.c_void_p))
        self.funcs = {}

    def get(self, name):
        if name not in self.funcs:
            f = ctypes.c_void_p()
            self.drv.cuModuleGetFunction(ctypes.byref(f), self.handle, name.encode())
            self.funcs[name] = f
        return self.funcs[name]

    def attrs(self, name):
        f = self.get(name)
        out = {}
        for label, attr in (('regs', _FUNC_ATTR_NUM_REGS), ('local_bytes', _FUNC_ATTR_LOCAL_SIZE_BYTES), ('static_shared', _FUNC_ATTR_SHARED_SIZE_BYTES)):
            v = ctypes.c_int()
            self.drv.cuFuncGetAttribute(ctypes.byref(v), attr, f)
            out[label] = v.value
        return out


# kernels.cu TiledIndex (+ num_tiles); the pairs lookup's arrays are null unless the retriever has them (skip_pairs)
# kernels.cu TiledIndex, in order (then num_tiles); the document index's skiplist fields are null in phase 1's module
TILED_FIELDS = ('t_tile_ptr', 't_tok_off', 't_tb', 't_p_ptr', 't_p_tok', 't_p_off', 't_hot_map', 't_hot_tab',
                't_skip', 't_skip_ptr', 't_s_off', 't_s_ptr', 't_s_tok', 't_hot_skip')


def pairs_flags(r, skip_dir, skip_hot):
    """-DSKIP_PAIRS (runs found in the tiles' pair lists, kernels.cu sk_lookup) for an index's module, or ()."""
    if not r.skip_pairs:
        return ()
    out = ('-DSKIP_PAIRS', f'-DSKIP_DIR_SHIFT={int(skip_dir[0])}', f'-DSKIP_DIRN={int(skip_dir[1])}')
    return out + ((f'-DSKIP_HOT={int(skip_hot)}',) if skip_hot else ())


def dev_ptr(arr):
    """Device pointer of a device array (anything with __cuda_array_interface__)."""
    return arr.__cuda_array_interface__['data'][0]


class KernelArgs:
    """Builds the ``void**`` kernelParams array for cuLaunchKernel from python values with explicit ctypes types."""

    def __init__(self, spec):
        # spec: list of ctypes types in parameter order
        self.vals = [t() for t in spec]
        self.ptrs = (ctypes.c_void_p * len(spec))(*[ctypes.addressof(v) for v in self.vals])

    def set(self, i, value):
        self.vals[i].value = value


_P = ctypes.c_uint64  # device pointers
_I = ctypes.c_int32
SELECT_SPEC = [_P, _P, _P, _P, _P, _P, _P, _I, _I, _P, _P, _P, _I, _P, _P, _P, _P]
# fr_scan_traverse: ..., glb_deleted, bnd_num_blocks, glb_bnd_ent, bnd_unit (the last three: bm phase 1)
SCAN_SPEC = [_P, _I, _P, _P, _P, _P, _P, _P, _P, _P, _I, _I, _I, _P, _P, _P, _I, _P, _I]
BM_BINS = 4096       # kernels.cu: scratch words of the scan kernel's shared-memory layout
BM_RESET_SPEC = [_P, _P]
RS_TILE = 4096
RS_THREADS = 256
RS_KEYS_SPEC = [_P, _P, _P, _I, _P]
RS_HIST_SPEC = [_P, _P, _I, _I, _I, _P]
RS_SCAN_SPEC = [_P, _I]
RS_SCATTER_SPEC = [_P, _P, _P, _I, _I, _I, _P]
RS_UNPACK_SPEC = [_P, _P, _I, _P, _P]
BM_TRAVERSE_SPEC = [_P, _I, _P, _I, _P, _P, _P, _P, _P, _P, _P, _P, _I, _I, _P, _P, _P, _P, _I]
BM_USORT_SPEC = [_P, _I, _I, _I, _P, _P]


def _unit_cap(r):
    """The largest bm unit (blocks) that divides a tile range's pass1 shift (bound_b0 % bound chunk): the shift's
    lowest set bit (at most the chunk and BM_UNIT_MAX)."""
    S = int(r.bound_chunk)   # set by the retriever before its engine
    shift = int(getattr(r, 'bound_shift', 0))
    return min(BM_UNIT_MAX, S, shift & -shift if shift else S)


def scan_shared_bytes(block_size, bounds=False, pipe=True, skip=False):
    """Dynamic shared memory of fr_scan_traverse (SMEM_* in kernels.cu); bounds: bm phase 1 (-DFR_BOUNDS_PASS) bins
    BM_BINS u32 past the scores; pipe: -DP1_PIPE's term lists (PIPE_BYTES) past the layout."""
    sb = 4 * block_size
    # bounds: BM_BINS u32 bins past the scores
    base = max(sb + 14592, sb + 2 * block_size, sb + 4 * BM_BINS if bounds else 0)
    if pipe:
        at = sb + 4 * BM_BINS if bounds else sb + 14592   # SMEM_PIPE
        base = max(base, at + 8 * 1024 + 16 + (4 * 1024 if bounds else 0))               # + PIPE_BYTES (+ q8 scales)
    if skip:   # -DFR_SKIP scan by tile (SMEM_SK): per term (SK_MAXT 256) u64 + 2 f32 + (SK_Q + 1 <= 5) u16
        base = max(base, sb + 14592 + 256 * (8 + 4 + 4 + 2 * 5))
    return base


def skip_scan_q(r):
    """Skip indexes, scan: parts per CUDA block. One CUDA block scans a whole tile, its 16K-doc parts one after another
    (the tile's runs are found once), when that still leaves at least 16 CUDA blocks per SM at max_batch: with fewer,
    the 4x coarser blocks leave SMs idle at the end of the grid (batch 1 at 2^24 on an A6000: 20% slower than one CUDA
    block per part)."""
    if r.algorithm != 'scan' or r.block_size != min(r.index_tile, 16384):
        return 1
    q = max(1, r.index_tile // r.block_size)
    sms = gpu.device_attr('MULTIPROCESSOR_COUNT')
    return q if -(-r.num_blocks // q) * r.max_batch >= 16 * sms else 1


P1_PIPE = 4   # query terms' loads in flight in bm's pass1 (-DP1_PIPE; scan keeps one term at a time)
P1_THREADS = 1024   # threads per CUDA block of bm's pass1 (-DP1_THREADS; see _init_bm)


def _deleted_ptr(r):
    """The traversal kernels' glb_deleted: the retriever's device bitmap of deleted documents, or 0 (no deletes)."""
    return dev_ptr(r.deleted) if getattr(r, 'deleted', None) is not None else 0


def _args(spec, values):
    a = KernelArgs(spec)
    for i, v in enumerate(values):
        a.set(i, v)
    return a


class CudaEngine:
    """Runs algorithm 'scan' or 'bm' with the native kernels on a ``FlashRetriever``'s buffers (see index.py)."""

    def __init__(self, retr):
        r = retr
        self._retr = weakref.ref(retr)   # the retriever owns the engine: no reference cycle, so GPU memory frees on del
        self.algorithm = r.algorithm
        self.block_size = bs = r.block_size
        assert r.tiled, "the native kernels read tiled indexes only (docid-layout indexes: implementation='opencl')"
        flags = (f'-DBLOCK_SIZE={bs}',)
        if self.algorithm == 'bm':
            assert bs & (bs - 1) == 0 and 1 <= bs <= r.bm_docs, f"block_size must be a power of two <= bm_docs ({r.bm_docs}), got {bs}"
            assert r.bm_docs in (1024, 2048, 4096, 8192, 16384) and r.bm_threads in (64, 128, 256, 512, 1024), (r.bm_docs, r.bm_threads)
            flags += (f'-DBM_THREADS={r.bm_threads}', f'-DBM_DOCS={r.bm_docs}')
        else:
            assert bs & (bs - 1) == 0 and 1 <= bs <= r.index_tile, f"block_size must be a power of two <= the tile size, got {bs}"
        self.tiled = True
        # skip-encoded runs (flash_retr/skip.py)
        flags += (f'-DFR_TILE={r.index_tile}', f'-DSKIP_G={int(r.skip_g)}', f'-DSKIP_NT1={int(r.skip_nt1)}',
                  f'-DSKIP_SCAN_TILE={int(skip_scan_q(r) > 1)}')
        flags += pairs_flags(r, r.skip_dir, r.skip_hot)
        self.split = getattr(r, 'post_split', None) is not None   # some postings in host memory (index.py)
        if self.split:
            flags += ('-DHOST_SPLIT',)
        if self.algorithm == 'bm':
            # bm runs in unit order: phase 1 orders each unit of consecutive blocks by bound, fr_bm_usort orders the
            # units by their largest, one traversal CUDA block per (unit, query). A tile range's phase 1 starts
            # bound_shift blocks into a block-max chunk and units must divide that shift (whole units before the
            # range), so the largest unit is its lowest set bit
            self.unit_cap = _unit_cap(r)
            if self.unit_cap < r.bm_docs // r.block_size or -(-r.num_blocks // self.unit_cap) > BM_UNITS_MAX:
                raise CudaError(f'bm supports at most {BM_UNITS_MAX * BM_UNIT_MAX * r.block_size} documents per GPU on '
                                f'tiles of {BM_UNIT_MAX * r.block_size} documents (this range: {r.num_docs} documents, '
                                f'tiles of {r.index_tile}); use more GPUs or algorithm=\'scan\'')
        cubin, self.compile_log = build_cubin(extra_flags=flags)
        self.module = m = Module(cubin)
        self.drv = m.drv
        self._set_tiled_descriptor()
        if self.split:   # the host buffer's device address less the split: one word offset indexes both sides
            self._set_global('c_split', (ctypes.c_uint64 * 2)(int(r.post_split),
                                                              (r.host_post.dev_ptr - 4 * int(r.post_split)) % 2 ** 64))
        self.stream = ctypes.c_void_p(stream_handle(r.stream))
        self.f_select = m.get('fr_select_topk')
        P = dev_ptr
        # zero-copy (bm, top k): the reset kernel pulls the packed batch from pinned host memory and select writes the
        # results and counters there, so a launch has no copy nodes (2026-11-13: ~10 us of a batch-1 query); pinned
        # memory is device-mapped under UVA.
        self.zero_copy = self.algorithm == 'bm' and not r.exhaustive
        # results out (top k): select writes the results and the counters straight to pinned host memory, so a launch
        # has no copies back (2026-11-17, A6000: scan 18 -> 6 us of host time per launch with its kernels as a
        # graph). A large result set (k = 1000 at batch 32: 64K words) keeps the copies, inside the graph: writing that
        # much through the mapping was 1-2% slower than copying it for scan, and for bm (which wrote every result set
        # through the mapping until 2026-11-19) it made select ~2x slower at k=1000 batch 32 (A6000)
        self.zero_copy_out = not r.exhaustive and r.max_batch * (2 * max(r.num_results, 0) + 1) <= ZERO_COPY_OUT_WORDS
        hp = lambda a: self._host_dev_ptr(a.ctypes.data) if self.zero_copy_out else 0
        self.a_sel = _args(SELECT_SPEC, [P(r.cand_scores), P(r.cand_dids), P(r.cand_count), P(r.hist), P(r.threshold),
                                         P(r.ub_range), P(r.out), r.num_results, r.cand_stride, P(r.cand_total), P(r.cand_max),
                                         P(r.tile_perm) if getattr(r, 'tile_perm', None) is not None else 0,
                                         int(r.tile_perm_mask), P(r.cand_lock), P(r.blocks), hp(r.h_ctr), hp(r.h_out)])
        self._h_q_dev = self._host_dev_ptr(r.h_q.ctypes.data) if self.zero_copy else 0   # (whatever zero_copy_out is)
        # this engine's context (the one current now): MultiDeviceRetriever switches to it with cuCtxSetCurrent
        self.ctx = ctypes.c_void_p()
        self.drv.cuCtxGetCurrent(ctypes.byref(self.ctx))
        self._d_q, self._h_q = P(r.d_q), r.h_q.ctypes.data
        self._d_out, self._h_out = P(r.out), r.h_out.ctypes.data
        self._d_ctr, self._h_ctr, self._ctr_bytes = P(r.ctr), r.h_ctr.ctypes.data, r.h_ctr.nbytes   # all counters, one copy
        self.exhaustive = r.exhaustive
        if self.algorithm == 'bm':
            self._init_bm()
        else:
            self._init_scan()
        if self.exhaustive:
            self._init_sort()
        self._graphs = {}
        # the launch sequence as one graph per batch size (scan: its two kernels; the query copy stays outside, at
        # its real size)
        self.use_graph = not r.exhaustive


    def _set_tiled_descriptor(self, prefix='t_', module=None):
        """Fill a module's c_tiled constant (kernels.cu) with the tiled index's device arrays; with prefix='bt_' and
        the phase-1 module: the block-max index's (bm phase 1 as scan)."""
        r = self.retr
        module = module or self.module
        fields = [prefix + f[2:] for f in TILED_FIELDS]
        ntiles = r.num_tiles if prefix == 't_' else r.bt_num_tiles
        vals = (ctypes.c_uint64 * (len(TILED_FIELDS) + 1))(
            *[dev_ptr(x) if (x := getattr(r, f, None)) is not None else 0 for f in fields], int(ntiles))
        self._set_global('c_tiled', vals, module)

    def _set_global(self, name, vals, module=None):
        """Fill a module's __constant__ global with a ctypes value of its size."""
        dptr, size = ctypes.c_uint64(), ctypes.c_size_t()
        self.drv.cuModuleGetGlobal(ctypes.byref(dptr), ctypes.byref(size), (module or self.module).handle, name.encode())
        assert size.value == ctypes.sizeof(vals), (name, size.value, ctypes.sizeof(vals))
        self.drv.cuMemcpyHtoD(dptr.value, ctypes.c_void_p(ctypes.addressof(vals)), ctypes.sizeof(vals))
    def _init_scan(self):
        r, P = self.retr, dev_ptr
        self.f_traverse = self.module.get('fr_scan_traverse')
        # one query term at a time: terms in flight (-DP1_PIPE, as bm's pass1) were 0.99-1.08x for scan (A6000, 2026-11-14)
        self.scan_q = skip_scan_q(r)
        self.shared_bytes = scan_shared_bytes(self.block_size, pipe=False, skip=self.scan_q > 1)
        total = self.shared_bytes + self.module.attrs('fr_scan_traverse')['static_shared']   # + cand_begin scratch
        if IS_HIP:
            # no opt-in on AMD GPUs: a workgroup may use all of the device's LDS (64 KB on RDNA / CDNA)
            limit = gpu.device_attr('MAX_SHARED_MEMORY_PER_BLOCK')
            if total > limit:
                raise CudaError(f'block_size {self.block_size} needs {total} B of shared memory; the device allows {limit}')
        elif total > PORTABLE_SHARED_BYTES:
            # opt in to the larger dynamic shared memory (Volta+: up to ~96-227 KB depending on the device)
            limit = gpu.device_attr('MAX_SHARED_MEMORY_PER_BLOCK_OPTIN')
            if limit and total > limit:
                raise CudaError(f'block_size {self.block_size} needs {total} B of shared memory; the device allows {limit}')
            self.drv.cuFuncSetAttribute(self.f_traverse, _FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(self.shared_bytes))
        self.a_tr = _args(SCAN_SPEC, [P(r.d_q), 0, P(r.tok_max), P(r.did), P(r.threshold),
                                      P(r.ub_range), P(r.hist), P(r.cand_scores), P(r.cand_dids), P(r.cand_count),
                                      r.num_results, r.num_blocks, r.cand_stride, P(r.blocks), P(r.cand_lock),
                                      _deleted_ptr(r), 0, 0, 0])
        self._deleted_arg = 15   # SCAN_SPEC: glb_deleted

    def _init_sort(self):
        """Buffers and kernels of the on-device radix sort of exhaustive results (fr_rs_* in kernels.cu)."""
        r, m = self.retr, self.module
        B = r.max_batch
        self.rs_keys = [gpu.device_array(B * r.cand_stride, np.uint64) for _ in range(2)]
        self.rs_ntiles_max = (r.cand_stride + RS_TILE - 1) // RS_TILE
        self.rs_hist = gpu.device_array(B * 16 * self.rs_ntiles_max, np.uint32)
        self.f_rs = {n: m.get('fr_rs_' + n) for n in ('keys', 'hist', 'scan', 'scatter', 'unpack')}
        docbits = max(1, int(r.num_docs - 1).bit_length())
        # digits that can be non-zero: the doc id bits, then the 31 bits of (0x7FFFFFFF - score bits)
        self.rs_shifts = list(range(0, docbits, 4)) + list(range(32, 63, 4))

    def _sort_all(self, B, max_n):
        """Sort every query's candidates by (score desc, doc id) on the device, in place in the candidate buffers."""
        r, drv, st, P, f = self.retr, self.drv, self.stream, dev_ptr, self.f_rs
        ntiles = (max_n + RS_TILE - 1) // RS_TILE
        gx = min(65535, (max_n + RS_THREADS - 1) // RS_THREADS)
        src, dst = self.rs_keys
        a = _args(RS_KEYS_SPEC, [P(r.cand_scores), P(r.cand_dids), P(r.cand_count), r.cand_stride, P(src)])
        drv.cuLaunchKernel(f['keys'], gx, B, 1, RS_THREADS, 1, 1, 0, st, a.ptrs, None)
        for shift in self.rs_shifts:
            ah = _args(RS_HIST_SPEC, [P(src), P(r.cand_count), r.cand_stride, ntiles, shift, P(self.rs_hist)])
            drv.cuLaunchKernel(f['hist'], ntiles, B, 1, RS_THREADS, 1, 1, 0, st, ah.ptrs, None)
            asc = _args(RS_SCAN_SPEC, [P(self.rs_hist), ntiles])
            drv.cuLaunchKernel(f['scan'], B, 1, 1, 1024, 1, 1, 0, st, asc.ptrs, None)
            asx = _args(RS_SCATTER_SPEC, [P(src), P(dst), P(r.cand_count), r.cand_stride, ntiles, shift, P(self.rs_hist)])
            drv.cuLaunchKernel(f['scatter'], ntiles, B, 1, RS_THREADS, 1, 1, 0, st, asx.ptrs, None)
            src, dst = dst, src   # (cuLaunchKernel copies the argument values, so the KernelArgs may be dropped)
        au = _args(RS_UNPACK_SPEC, [P(src), P(r.cand_count), r.cand_stride, P(r.cand_scores), P(r.cand_dids)])
        drv.cuLaunchKernel(f['unpack'], gx, B, 1, RS_THREADS, 1, 1, 0, st, au.ptrs, None)
        drv.cuStreamSynchronize(st)

    def _init_bm(self):
        r, P, m = self.retr, dev_ptr, self.module
        B, NB = r.max_batch, r.num_blocks
        # units: BM_UNIT blocks (more when the index has over BM_UNITS_MAX of them; at most the range's unit_cap). The
        # top k is the same for any unit
        u = BM_UNIT
        while -(-NB // u) > BM_UNITS_MAX:
            u *= 2
        self.unit = u = int(min(u, self.unit_cap))
        assert u & (u - 1) == 0 and u % (r.bm_docs // r.block_size) == 0 and -(-NB // u) <= BM_UNITS_MAX, u
        self.nunits = -(-NB // u)
        self.o_ent = gpu.device_array(B * NB, np.uint64)      # phase 1: (bound bits << 32) | block id per unit
        self.o_uorder = gpu.device_array(B * self.nunits, np.uint64)   # the units by their largest bound
        self.o_nranks = gpu.device_array(B, np.uint32)       #   and how many have a bound > 0
        self.f = {n: m.get(n) for n in ('fr_bm_reset', 'fr_bm_usort', 'fr_bm_traverse')}
        self.f_traverse = self.f['fr_bm_traverse']
        self.a_reset = _args(BM_RESET_SPEC, [self._h_q_dev, P(r.d_q)])
        self.a_usort = _args(BM_USORT_SPEC, [P(self.o_ent), NB, self.unit, self.nunits, P(self.o_uorder), P(self.o_nranks)])
        self.a_tr = _args(BM_TRAVERSE_SPEC, [P(r.d_q), 0, P(r.did), NB, P(self.o_uorder), P(self.o_nranks),
                                             P(r.threshold), P(r.ub_range), P(r.hist), P(r.cand_scores), P(r.cand_dids),
                                             P(r.cand_count), r.num_results, r.cand_stride, P(r.blocks), P(r.cand_lock),
                                             _deleted_ptr(r), P(self.o_ent), self.unit])
        self._deleted_arg = 16   # BM_TRAVERSE_SPEC: glb_deleted
        # the traversal's shared memory is dynamic (kernels.cu BM_SM_*): opt in above 48 KB, as scan does
        self.bm_smem = self._module_u32('c_bm_smem')
        limit = gpu.device_attr('MAX_SHARED_MEMORY_PER_BLOCK_OPTIN') or gpu.device_attr('MAX_SHARED_MEMORY_PER_BLOCK')
        static = self.module.attrs('fr_bm_traverse')['static_shared']
        if self.bm_smem + static > limit:
            raise CudaError(f'bm_docs {r.bm_docs} / bm_threads {r.bm_threads} need {self.bm_smem + static} B of shared '
                            f'memory per block; the device allows {limit}')
        if self.bm_smem + static > PORTABLE_SHARED_BYTES and not IS_HIP:   # the opt-in covers static + dynamic
            self.drv.cuFuncSetAttribute(self.f_traverse, _FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(self.bm_smem))
        # bm phase 1 as scan over the block-max index (scan's kernel compiled for its chunks, -DFR_BOUNDS_PASS):
        # one CUDA block per (chunk of bound_chunk blocks, query), every bound written as its unit's entry
        S = int(r.bound_chunk)
        # the block-max index is an index of the document index's format over blocks: the same run lookup
        flags2 = (f'-DBLOCK_SIZE={S}', f'-DFR_TILE={r.bt_tile}', '-DFR_BOUNDS_PASS', '-DP1_U8', f'-DP1_PIPE={P1_PIPE}',
                  f'-DSKIP_G={int(r.bt_skip_g)}', f'-DSKIP_NT1={int(r.skip_nt1)}', '-DSKIP_SCAN_TILE=0') + \
            pairs_flags(r, r.bt_skip_dir, r.bt_skip_hot)
        # a tile range: its first block is c0 chunks and shift blocks into the block-max tiles uploaded
        c0, shift = int(r.bound_c0), int(r.bound_shift)
        flags2 += (f'-DBND_C0={c0}', f'-DBND_SHIFT={shift}') if (c0 or shift) else ()
        # threads per CUDA block: 1024, or 512 once the grid fills the SMs twice over at max_batch (two or three
        # 512-thread blocks share an SM and overlap their setup / output stages with the others' loads: phase 1
        # 3-5% faster at batch >= 8, 4% slower at batch 1, A6000 SPLADE-v3 2^24)
        self.p1_chunks = -(-(NB + shift) // S)
        auto = 512 if (S >= 2048 and self.p1_chunks * B >= 2 * gpu.device_attr('MULTIPROCESSOR_COUNT')) else P1_THREADS
        self.p1_threads = auto
        assert self.p1_threads in (256, 512, 1024), self.p1_threads   # >= BM_MAXT query terms, whole warps
        flags2 += (f'-DP1_THREADS={self.p1_threads}',)
        cubin2, self.compile_log_p1 = build_cubin(extra_flags=flags2)
        self.module_p1 = Module(cubin2)
        self._set_tiled_descriptor('bt_', self.module_p1)
        self.f_p1 = self.module_p1.get('fr_scan_traverse')
        self.p1_smem = scan_shared_bytes(S, bounds=True, pipe=True)
        if self.p1_smem + self.module_p1.attrs('fr_scan_traverse')['static_shared'] > PORTABLE_SHARED_BYTES and not IS_HIP:
            self.drv.cuFuncSetAttribute(self.f_p1, _FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(self.p1_smem))
        self.p1_chunks = -(-(NB + shift) // S)
        self.a_p1 = _args(SCAN_SPEC, [P(r.d_q), 0, P(r.tok_max), P(r.b_post),
                                      P(r.threshold), P(r.ub_range), P(r.hist), P(r.cand_scores), P(r.cand_dids),
                                      P(r.cand_count), 0, self.p1_chunks, r.cand_stride, P(r.blocks), P(r.cand_lock),
                                      0, NB, P(self.o_ent), self.unit])

    def set_deleted(self):
        """The retriever's deleted-documents bitmap (re)allocated: point the traversal at it. Captured graphs hold the
        old arguments, so they are dropped."""
        self.a_tr.set(self._deleted_arg, _deleted_ptr(self.retr))
        self._graphs.clear()

    def _host_dev_ptr(self, host_ptr):
        """Device address of pinned host memory (mapped under UVA)."""
        return gpu.host_device_ptr(host_ptr)

    def _occupancy(self, name, threads, smem=0):
        occ = ctypes.c_int()
        self.drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(occ), self.module.get(name), threads, int(smem))
        return max(1, occ.value)

    def _module_u32(self, name):
        """A u32 __device__ global of the module (sizes the kernels export)."""
        dptr, size = ctypes.c_uint64(), ctypes.c_size_t()
        self.drv.cuModuleGetGlobal(ctypes.byref(dptr), ctypes.byref(size), self.module.handle, name.encode())
        v = ctypes.c_uint32()
        self.drv.cuMemcpyDtoH(ctypes.byref(v), dptr.value, 4)
        return int(v.value)

    def _enqueue(self, B, nbytes_q=0):
        """Queue a batch's kernels (and, in exhaustive mode, its copies); nbytes_q: the packed queries copied to the
        device first (exhaustive scan; launch() copies them for top-k scan, bm's reset kernel pulls them)."""
        r, drv, st = self.retr, self.drv, self.stream
        k, NB = r.num_results, r.num_blocks
        if nbytes_q:
            drv.cuMemcpyHtoDAsync(self._d_q, self._h_q, nbytes_q, st)
        self.a_tr.set(1, B)
        if self.algorithm == 'scan':
            drv.cuLaunchKernel(self.f_traverse, -(-NB // self.scan_q) * B, 1, 1, NUM_THREADS, 1, 1, self.shared_bytes, st, self.a_tr.ptrs, None)
        else:
            f = self.f
            drv.cuLaunchKernel(f['fr_bm_reset'], B, 1, 1, 1024, 1, 1, 0, st, self.a_reset.ptrs, None)
            self.a_p1.set(1, B)
            drv.cuLaunchKernel(self.f_p1, self.p1_chunks * B, 1, 1, self.p1_threads, 1, 1, self.p1_smem, st, self.a_p1.ptrs, None)
            drv.cuLaunchKernel(f['fr_bm_usort'], B, 1, 1, 1024, 1, 1, 0, st, self.a_usort.ptrs, None)
            drv.cuLaunchKernel(self.f_traverse, self.nunits * B, 1, 1, r.bm_threads, 1, 1, self.bm_smem, st, self.a_tr.ptrs, None)
        if self.exhaustive:
            # every candidate is a result: the counters (with the candidate counts) back, then the host sorts them
            # (index.py _collect_all)
            drv.cuMemcpyDtoHAsync(self._h_ctr, self._d_ctr, self._ctr_bytes, st)
            return
        drv.cuLaunchKernel(self.f_select, B, 1, 1, NUM_THREADS, 1, 1, 0, st, self.a_sel.ptrs, None)
        if self.zero_copy_out:      # select wrote the results and counters to the host
            return
        drv.cuMemcpyDtoHAsync(self._h_ctr, self._d_ctr, self._ctr_bytes, st)     # counters (stats), one transfer
        drv.cuMemcpyDtoHAsync(self._h_out, self._d_out, B * (2 * k + 1) * 4, st)

    @property
    def retr(self):
        return self._retr()

    def wait(self):
        self.drv.cuStreamSynchronize(self.stream)

    def search(self, B, N):
        """The packed query batch is in retr.h_q[:B+1+2N]; on return retr.h_out / retr.h_blocks (exhaustive mode:
        retr.h_cand_count and the candidate buffers) hold the results."""
        self.launch(B, N)
        self.drv.cuStreamSynchronize(self.stream)

    def launch(self, B, N):
        """Queue a batch on this engine's stream without waiting (the exhaustive mode, which sorts in a second step,
        completes it); wait with cuStreamSynchronize(stream) before reading the results."""
        drv, st = self.drv, self.stream
        if self.exhaustive:
            self._enqueue(B, (B + 1 + 2 * N) * 4)
            drv.cuStreamSynchronize(st)
            max_n = int(self.retr.h_cand_count[:B].max())
            if max_n > 0:
                self._sort_all(B, max_n)
            return
        if not self.zero_copy:   # scan: the packed queries to the device (bm's reset kernel pulls them)
            drv.cuMemcpyHtoDAsync(self._d_q, self._h_q, (B + 1 + 2 * N) * 4, st)
        if not self.use_graph:
            self._enqueue(B)
        else:
            g = self._graphs.get(B)
            if g is None:
                # capture the launch sequence once per batch size
                drv.cuStreamBeginCapture(st, 2)  # CU_STREAM_CAPTURE_MODE_RELAXED
                self._enqueue(B)
                graph = ctypes.c_void_p()
                drv.cuStreamEndCapture(st, ctypes.byref(graph))
                g = ctypes.c_void_p()
                drv.cuGraphInstantiateWithFlags(ctypes.byref(g), graph, 0)
                self._graphs[B] = g
            drv.cuGraphLaunch(g, st)

    def attrs(self):
        names = ('fr_bm_traverse' if self.algorithm == 'bm' else 'fr_scan_traverse', 'fr_select_topk')
        return {n: self.module.attrs(n) for n in names}
