"""Device memory, pinned host memory, streams and device queries for the native implementations, over the CUDA driver
API through ctypes (``libcuda``: no numba, cupy, torch or cuda-python).

Every device allocation is freed as soon as its ``DeviceArray`` (and every view of it) is dropped, with ``cuMemFree``:
nothing is deferred, so the free memory the driver reports (``mem_info``) is what a new retriever can use.

Contexts are the devices' primary contexts (what the CUDA runtime, numba, torch and cupy use, so arrays from them can
be mixed with ours). ``use_device(i)`` makes device ``i``'s current for a ``with`` block; anything that allocates or
launches without one makes device 0's current first.

On ROCm (``flash_retr._backend.IS_HIP``) device memory, pinned buffers and streams stay numba-hip's (posing as
``numba.cuda``), behind the same functions: numba-hip's arrays have the methods ``DeviceArray`` has.
"""
import contextlib
import ctypes
import os

import numpy as np

from ._backend import IS_HIP


class CudaError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# the driver library

# HIP entry points whose names are not just the CUDA driver name with cu -> hip (and no _v2 suffix)
_HIP_NAMES = {
    'cuGetErrorString': 'hipDrvGetErrorString',
    'cuLaunchKernel': 'hipModuleLaunchKernel',
    'cuOccupancyMaxActiveBlocksPerMultiprocessor': 'hipModuleOccupancyMaxActiveBlocksPerMultiprocessor',
    'cuMemHostGetDevicePointer': 'hipHostGetDevicePointer',
}


def _hip_symbol(name):
    name = name.replace('_v2', '')
    return _HIP_NAMES.get(name, 'hip' + name[2:])


def _loaded_library(stem):
    """Path of an already loaded shared library (so we bind to the runtime numba-hip uses, not a second copy)."""
    try:
        with open('/proc/self/maps') as f:
            for line in f:
                path = line.split()[-1]
                if os.path.basename(path).startswith(stem + '.so'):
                    return path
    except OSError:
        pass
    return None


def _open_driver_library():
    if IS_HIP:
        from numba import cuda
        cuda.current_context()  # makes numba-hip load and initialise the HIP runtime
        names = [_loaded_library('libamdhip64'), 'libamdhip64.so', 'libamdhip64.so.7']
    else:
        names = ['libcuda.so.1', 'libcuda.so', 'nvcuda.dll', 'libcuda.dylib']
    for name in names:
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise CudaError('libamdhip64 not found' if IS_HIP else 'libcuda not found')


class _Driver:
    """The libcuda (or, on ROCm, libamdhip64) entry points flash-retr uses."""

    def __init__(self):
        self.lib = lib = _open_driver_library()
        vp, u64, u32, sz, i32 = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint, ctypes.c_size_t, ctypes.c_int
        pi = ctypes.POINTER(i32)
        proto = {
            'cuGetErrorString': [i32, ctypes.POINTER(ctypes.c_char_p)],
            'cuModuleLoadData': [ctypes.POINTER(vp), vp],
            'cuModuleGetFunction': [ctypes.POINTER(vp), vp, ctypes.c_char_p],
            'cuFuncGetAttribute': [pi, i32, vp],
            'cuFuncSetAttribute': [vp, i32, i32],
            'cuLaunchKernel': [vp, u32, u32, u32, u32, u32, u32, u32, vp, ctypes.POINTER(vp), ctypes.POINTER(vp)],
            'cuMemcpyHtoDAsync_v2': [u64, vp, sz, vp],
            'cuMemcpyHtoD_v2': [u64, vp, sz],
            'cuMemsetD32Async': [u64, u32, sz, vp],
            'cuModuleGetGlobal_v2': [ctypes.POINTER(u64), ctypes.POINTER(sz), vp, ctypes.c_char_p],
            'cuMemcpyDtoHAsync_v2': [vp, u64, sz, vp],
            'cuMemcpyDtoH_v2': [vp, u64, sz],
            'cuStreamSynchronize': [vp],
            'cuOccupancyMaxActiveBlocksPerMultiprocessor': [pi, vp, i32, sz],
            'cuStreamBeginCapture_v2': [vp, i32],
            'cuStreamEndCapture': [vp, ctypes.POINTER(vp)],
            'cuGraphInstantiateWithFlags': [ctypes.POINTER(vp), vp, ctypes.c_ulonglong],
            'cuGraphLaunch': [vp, vp],
            'cuMemHostGetDevicePointer_v2': [ctypes.POINTER(u64), vp, u32],
            'cuCtxGetCurrent': [ctypes.POINTER(vp)],
            'cuCtxSetCurrent': [vp],
        }
        if not IS_HIP:   # device memory, pinned memory, streams and device queries (numba-hip's on ROCm)
            proto.update({
                'cuInit': [u32],
                'cuDeviceGetCount': [pi],
                'cuDeviceGet': [pi, i32],
                'cuDeviceGetAttribute': [pi, i32, i32],
                'cuDeviceGetName': [ctypes.c_char_p, i32, i32],
                'cuDevicePrimaryCtxRetain': [ctypes.POINTER(vp), i32],
                'cuCtxGetDevice': [pi],
                'cuCtxSynchronize': [],
                'cuMemAlloc_v2': [ctypes.POINTER(u64), sz],
                'cuMemFree_v2': [u64],
                'cuMemGetInfo_v2': [ctypes.POINTER(sz), ctypes.POINTER(sz)],
                'cuMemsetD32_v2': [u64, u32, sz],
                'cuMemHostAlloc': [ctypes.POINTER(vp), sz, u32],
                'cuMemFreeHost': [vp],
                'cuStreamCreate': [ctypes.POINTER(vp), u32],
                'cuStreamDestroy_v2': [vp],
            })
        for name, argtypes in proto.items():
            sym = _hip_symbol(name) if IS_HIP else name
            fn = getattr(lib, sym)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int
            setattr(self, name.replace('_v2', ''), self._wrap(fn, sym))

    def _wrap(self, fn, name):
        def call(*args):
            res = fn(*args)
            if res != 0:
                msg = ctypes.c_char_p()
                getattr(self.lib, _hip_symbol('cuGetErrorString') if IS_HIP else 'cuGetErrorString')(res, ctypes.byref(msg))
                text = (msg.value or b'?').decode()
                if res == 2 and not IS_HIP:   # CUDA_ERROR_OUT_OF_MEMORY
                    raise CudaError(f'{name} failed: {res} (CUDA_ERROR_OUT_OF_MEMORY: {text})')
                raise CudaError(f'{name} failed: {res} ({text})')
        return call


_driver = None


def driver():
    """The driver library's entry points (initialised: cuInit) on first use."""
    global _driver
    if _driver is None:
        d = _Driver()
        if not IS_HIP:
            d.cuInit(0)
        _driver = d
    return _driver


# ---------------------------------------------------------------------------------------------------------------------
# devices and contexts

_ctxs = {}   # device index -> its primary context (retained for the life of the process)


def _numba():
    from numba import cuda   # numba-hip, posing as numba.cuda (ROCm only)
    return cuda


def is_available():
    """Whether a GPU of this backend is visible (no exception without a driver)."""
    try:
        return device_count() > 0
    except Exception:
        return False


def device_count():
    if IS_HIP:
        return len(_numba().gpus)
    n = ctypes.c_int()
    driver().cuDeviceGetCount(ctypes.byref(n))
    return n.value


def _primary_ctx(i):
    c = _ctxs.get(i)
    if c is None:
        drv = driver()
        dev = ctypes.c_int()
        drv.cuDeviceGet(ctypes.byref(dev), int(i))
        c = ctypes.c_void_p()
        drv.cuDevicePrimaryCtxRetain(ctypes.byref(c), dev.value)
        _ctxs[i] = c
    return c


def current_context():
    """The current context (device 0's primary context made current if there is none): its handle."""
    if IS_HIP:
        _numba().current_context()
    drv = driver()
    cur = ctypes.c_void_p()
    drv.cuCtxGetCurrent(ctypes.byref(cur))
    if not cur.value:
        cur = _primary_ctx(0)
        drv.cuCtxSetCurrent(cur)
    return cur


def current_device():
    """Index of the current context's device."""
    if IS_HIP:
        return int(_numba().get_current_device().id)
    current_context()
    d = ctypes.c_int()
    driver().cuCtxGetDevice(ctypes.byref(d))
    return d.value


@contextlib.contextmanager
def use_device(i):
    """Device ``i``'s primary context current for the block (the previous one current again after)."""
    if IS_HIP:
        with _numba().gpus[int(i)]:
            yield
        return
    drv = driver()
    saved = ctypes.c_void_p()
    drv.cuCtxGetCurrent(ctypes.byref(saved))
    drv.cuCtxSetCurrent(_primary_ctx(int(i)))
    try:
        yield
    finally:
        drv.cuCtxSetCurrent(saved)


# CUdevice_attribute
_ATTRS = {'MAX_SHARED_MEMORY_PER_BLOCK': 8, 'MULTIPROCESSOR_COUNT': 16, 'COMPUTE_CAPABILITY_MAJOR': 75,
          'COMPUTE_CAPABILITY_MINOR': 76, 'MAX_SHARED_MEMORY_PER_BLOCK_OPTIN': 97}


def device_attr(name, device=None):
    """A device attribute (``_ATTRS``) of ``device`` (default: the current one); 0 if the backend lacks it."""
    if IS_HIP:
        cuda = _numba()
        if device is None:
            return int(getattr(cuda.get_current_device(), name, 0) or 0)
        with cuda.gpus[int(device)]:
            return int(getattr(cuda.get_current_device(), name, 0) or 0)
    v = ctypes.c_int()
    driver().cuDeviceGetAttribute(ctypes.byref(v), _ATTRS[name], current_device() if device is None else int(device))
    return v.value


def device_name(device=None):
    if IS_HIP:
        n = _numba().get_current_device().name
        return n.decode() if isinstance(n, bytes) else str(n)
    buf = ctypes.create_string_buffer(256)
    driver().cuDeviceGetName(buf, 256, current_device() if device is None else int(device))
    return buf.value.decode()


def device_arch():
    """Compilation target of the current device: '86' style compute capability (CUDA) or 'gfx1150' style (HIP)."""
    if IS_HIP:
        return _numba().get_current_device().amdgpu_arch
    return f"{device_attr('COMPUTE_CAPABILITY_MAJOR')}{device_attr('COMPUTE_CAPABILITY_MINOR')}"


def mem_info():
    """(free, total) bytes of the current device."""
    if IS_HIP:
        ctx = _numba().current_context()
        # numba-hip defers frees (to its memory manager's queue): free them now, so that free is what can be used
        for q in {id(q): q for q in (getattr(getattr(ctx, 'memory_manager', None), 'deallocations', None),
                                      getattr(ctx, 'deallocations', None)) if q is not None}.values():
            q.clear()
        return tuple(int(x) for x in ctx.get_memory_info())
    current_context()
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    driver().cuMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    return free.value, total.value


def synchronize():
    """Wait for all work on the current device."""
    if IS_HIP:
        _numba().synchronize()
        return
    current_context()
    driver().cuCtxSynchronize()


# ---------------------------------------------------------------------------------------------------------------------
# device memory


class _Allocation:
    """``nbytes`` of device memory in context ``ctx``, freed (cuMemFree, that context made current for it) when the
    last array over it is dropped."""
    __slots__ = ('ptr', 'nbytes', 'ctx', 'drv')

    def __init__(self, nbytes):
        self.drv = drv = driver()
        self.ctx = current_context()
        self.nbytes = int(nbytes)
        p = ctypes.c_uint64()
        drv.cuMemAlloc(ctypes.byref(p), max(self.nbytes, 1))
        self.ptr = p.value

    def __del__(self):
        ptr, self.ptr = getattr(self, 'ptr', None), None
        if not ptr or ctypes is None:   # (None: interpreter shutdown)
            return
        try:
            drv, saved = self.drv, ctypes.c_void_p()
            drv.cuCtxGetCurrent(ctypes.byref(saved))
            drv.cuCtxSetCurrent(self.ctx)
            try:
                drv.cuMemFree(ptr)
            finally:
                drv.cuCtxSetCurrent(saved)
        except Exception:
            pass   # interpreter shutdown / context already destroyed


def _stream_arg(stream):
    return ctypes.c_void_p(0 if stream is None else stream_handle(stream))


class DeviceArray:
    """A 1-d array in device memory: ``shape`` / ``dtype`` / ``nbytes`` / ``len()``, contiguous slices (``a[i:j]``,
    views of the same memory) and ``view(dtype)``, copies to and from host arrays, and ``__cuda_array_interface__``
    (``ptr``: its device address). The memory is freed when the array and all its views are dropped."""

    def __init__(self, n, dtype, _alloc=None, _offset=0):
        self.dtype = np.dtype(dtype)
        self.size = int(n)
        self.shape = (self.size,)
        self.nbytes = self.size * self.dtype.itemsize
        self._alloc = _alloc if _alloc is not None else _Allocation(self.nbytes)
        self._offset = int(_offset)
        self.ptr = self._alloc.ptr + self._offset

    def __len__(self):
        return self.size

    @property
    def __cuda_array_interface__(self):
        return {'data': (self.ptr, False), 'shape': self.shape, 'typestr': self.dtype.str, 'version': 2}

    def __getitem__(self, s):
        assert isinstance(s, slice), 'DeviceArray: only slices'
        i, j, step = s.indices(self.size)
        assert step == 1, 'DeviceArray: only contiguous slices'
        j = max(i, j)
        return DeviceArray(j - i, self.dtype, self._alloc, self._offset + i * self.dtype.itemsize)

    def view(self, dtype):
        dtype = np.dtype(dtype)
        assert self.nbytes % dtype.itemsize == 0, (self.nbytes, dtype)
        return DeviceArray(self.nbytes // dtype.itemsize, dtype, self._alloc, self._offset)

    def copy_to_device(self, ary, stream=None):
        """Host array ``ary`` (as many bytes as this array) into this array; with ``stream``, queued on it (``ary``
        must then live until the stream has run the copy)."""
        ary = np.ascontiguousarray(ary)
        assert ary.nbytes == self.nbytes, (ary.nbytes, self.nbytes)
        if not self.nbytes:
            return
        drv = driver()
        if stream is None:
            drv.cuMemcpyHtoD(self.ptr, ctypes.c_void_p(ary.ctypes.data), self.nbytes)
        else:
            drv.cuMemcpyHtoDAsync(self.ptr, ctypes.c_void_p(ary.ctypes.data), self.nbytes, _stream_arg(stream))

    def copy_to_host(self, ary=None, stream=None):
        """This array into a host array (a new one unless ``ary`` is given); with ``stream``, queued on it (read the
        result after the stream is synchronised)."""
        if ary is None:
            ary = np.empty(self.shape, self.dtype)
        assert ary.nbytes == self.nbytes and ary.flags.c_contiguous
        if self.nbytes:
            drv = driver()
            if stream is None:
                drv.cuMemcpyDtoH(ctypes.c_void_p(ary.ctypes.data), self.ptr, self.nbytes)
            else:
                drv.cuMemcpyDtoHAsync(ctypes.c_void_p(ary.ctypes.data), self.ptr, self.nbytes, _stream_arg(stream))
        return ary

    def fill_u32(self, value=0, stream=None):
        """Every 32-bit word set to ``value`` (nbytes a multiple of 4)."""
        assert self.nbytes % 4 == 0
        if not self.nbytes:
            return
        drv = driver()
        if stream is None:
            drv.cuMemsetD32(self.ptr, int(value), self.nbytes // 4)
        else:
            drv.cuMemsetD32Async(self.ptr, int(value), self.nbytes // 4, _stream_arg(stream))


def device_array(n, dtype):
    """An uninitialised device array of ``n`` elements on the current device."""
    if IS_HIP:
        return _numba().device_array((int(n),), dtype=dtype)
    current_context()
    return DeviceArray(n, dtype)


def to_device(ary):
    """A host array copied into a new device array (1-d)."""
    ary = np.ascontiguousarray(ary).reshape(-1)
    if IS_HIP:
        return _numba().to_device(ary)
    out = device_array(len(ary), ary.dtype)
    out.copy_to_device(ary)
    return out


def zeros(n, dtype):
    """A device array of ``n`` zero elements (4-byte multiple)."""
    if IS_HIP:
        return _numba().to_device(np.zeros(int(n), dtype=dtype))
    out = device_array(n, dtype)
    out.fill_u32(0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# host memory

_HOST_PORTABLE, _HOST_DEVICEMAP = 1, 2   # CU_MEMHOSTALLOC_*


class _HostBuffer:
    """``nbytes`` of page-locked host memory, mapped into every context's address space (portable, device-mapped),
    freed with the last array over it."""
    __slots__ = ('ptr', 'nbytes', 'drv', '__weakref__')

    def __init__(self, nbytes):
        current_context()
        self.drv = drv = driver()
        self.nbytes = max(int(nbytes), 1)
        p = ctypes.c_void_p()
        drv.cuMemHostAlloc(ctypes.byref(p), self.nbytes, _HOST_PORTABLE | _HOST_DEVICEMAP)
        self.ptr = p.value

    def __del__(self):
        ptr, self.ptr = getattr(self, 'ptr', None), None
        if not ptr or ctypes is None:
            return
        try:
            self.drv.cuMemFreeHost(ctypes.c_void_p(ptr))
        except Exception:
            pass


def pinned_array(n, dtype):
    """A numpy array of ``n`` elements in page-locked, device-mapped host memory (a plain ndarray: it keeps the memory
    alive through its base)."""
    if IS_HIP:
        return np.asarray(_numba().pinned_array((int(n),), dtype=dtype))
    dtype = np.dtype(dtype)
    buf = _HostBuffer(int(n) * dtype.itemsize)
    raw = (ctypes.c_uint8 * buf.nbytes).from_address(buf.ptr)
    raw._owner = buf   # the ndarray keeps raw, raw keeps the buffer
    return np.frombuffer(raw, dtype=dtype, count=int(n))


def host_device_ptr(host_ptr):
    """Device address of page-locked host memory (device-mapped)."""
    d = ctypes.c_uint64()
    driver().cuMemHostGetDevicePointer(ctypes.byref(d), ctypes.c_void_p(host_ptr), 0)
    return d.value


class HostArray:
    """``n`` u32 words of page-locked host memory mapped into the device's address space (the postings a
    FlashRetriever keeps in host memory), after ``lead`` zero words: ``array`` is the host view to fill, and the kernels
    read it through its device address (``dev_ptr``; ``__cuda_array_interface__`` reports it). Portable: every context
    of the process may map it. Freed with the object (``free()`` frees it at once)."""

    def __init__(self, n, lead=0):
        assert not IS_HIP, 'host postings are implemented for CUDA only'
        self.n, self.lead = int(n), int(lead)
        total = self.n + self.lead
        self._buf = _HostBuffer(4 * max(total, 1))
        self.nbytes = self._buf.nbytes
        self.dev_ptr = host_device_ptr(self._buf.ptr) + 4 * self.lead
        whole = np.ctypeslib.as_array((ctypes.c_uint32 * max(total, 1)).from_address(self._buf.ptr))
        whole[:self.lead] = 0
        self.array = whole[self.lead:total]
        self.shape, self.dtype = (self.n,), np.dtype(np.uint32)

    @property
    def __cuda_array_interface__(self):
        return {'data': (self.dev_ptr, True), 'shape': (self.n,), 'typestr': '<u4', 'version': 2}

    def __len__(self):
        return self.n

    def free(self):
        self.array = None
        self._buf = None


# ---------------------------------------------------------------------------------------------------------------------
# streams


def stream_handle(stream):
    """Raw stream handle (an int) of a ``Stream`` or a numba(-hip) stream."""
    h = stream.handle
    return h.value if hasattr(h, 'value') else int(h)


class Stream:
    """A stream of the current context, destroyed with the object."""

    def __init__(self):
        current_context()
        self.drv = driver()
        self.ctx = current_context()
        self.handle = ctypes.c_void_p()
        self.drv.cuStreamCreate(ctypes.byref(self.handle), 0)

    def synchronize(self):
        self.drv.cuStreamSynchronize(self.handle)

    def __del__(self):
        h, self.handle = getattr(self, 'handle', None), None
        if not h or not h.value or ctypes is None:
            return
        try:
            drv, saved = self.drv, ctypes.c_void_p()
            drv.cuCtxGetCurrent(ctypes.byref(saved))
            drv.cuCtxSetCurrent(self.ctx)
            try:
                drv.cuStreamDestroy(h)
            finally:
                drv.cuCtxSetCurrent(saved)
        except Exception:
            pass


def stream():
    if IS_HIP:
        return _numba().stream()
    return Stream()
