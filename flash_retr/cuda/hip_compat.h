// HIP (ROCm) shims for kernels.cu: force-included by flash_retr/cuda/__init__.py when the kernels are compiled for an AMD
// GPU (hipcc -include, or prepended to the source for hiprtc), so kernels.cu stays the CUDA source. gfx10+ / gfx11
// compile wave32 by default, so kernels.cu's 32-lane warp arithmetic holds unchanged; wave64-only GPUs (gfx9: MI200 /
// MI300, GCN) are not supported by these kernels.
#ifndef __HIPCC_RTC__  // hiprtc provides the HIP device API itself and has no hip_runtime.h
#include <hip/hip_runtime.h>
#endif

#define FR_HIP 1

// HIP's *_sync builtins take a 64-bit lane mask (and static_assert that); kernels.cu passes the 32-bit CUDA FULL_MASK.
// A function-like macro does not expand recursively, so these forward to the HIP builtins with a widened mask.
#define __shfl_sync(mask, ...) __shfl_sync((unsigned long long)(mask), __VA_ARGS__)
#define __shfl_up_sync(mask, ...) __shfl_up_sync((unsigned long long)(mask), __VA_ARGS__)
#define __shfl_down_sync(mask, ...) __shfl_down_sync((unsigned long long)(mask), __VA_ARGS__)
#define __shfl_xor_sync(mask, ...) __shfl_xor_sync((unsigned long long)(mask), __VA_ARGS__)
#define __ballot_sync(mask, ...) ((unsigned)__ballot_sync((unsigned long long)(mask), __VA_ARGS__))

// __ldcg (CUDA: a load cached in L2 only) reads values that other blocks update with atomics; HIP has no general
// equivalent and the L0 / L1 caches of RDNA are not coherent, so it becomes a relaxed device-scope atomic load.
template <typename T>
__device__ __forceinline__ T fr_ldcg(const T* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#define __ldcg(p) fr_ldcg(p)

// multi-GPU mirrored histograms (mapped host memory, see hist_bin in kernels.cu): system-scope relaxed atomics
template <typename T>
__device__ __forceinline__ T fr_ldcv(const T* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
template <typename T>
__device__ __forceinline__ void fr_stwt(T* p, T v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
#define __ldcv(p) fr_ldcv(p)
#define __stwt(p, v) fr_stwt(p, v)

// float16 bits -> float without kernels.cu's PTX cvt.f32.f16
__device__ __forceinline__ float h2f(unsigned short h) { return (float)__builtin_bit_cast(_Float16, h); }
