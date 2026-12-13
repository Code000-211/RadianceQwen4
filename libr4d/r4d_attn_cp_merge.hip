// r4d_attn_cp_merge.hip -- 2-rank context-parallel FlashDecoding online-softmax merge.
//
// Combines (o0, lse0) and (o1, lse1) in f32 and stores into out (bf16/f16/f32).
// Handles -inf LSE cleanly when one CP rank had zero causal/selected blocks for a query.

#include "r4d_plugin.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ float load_f32(const T* p, int64_t idx);
template <>
__device__ __forceinline__ float load_f32<float>(const float* p, int64_t idx) { return p[idx]; }
template <>
__device__ __forceinline__ float load_f32<__hip_bfloat16>(const __hip_bfloat16* p, int64_t idx) {
    return __bfloat162float(p[idx]);
}
template <>
__device__ __forceinline__ float load_f32<__half>(const __half* p, int64_t idx) {
    return __half2float(p[idx]);
}

template <typename T>
__device__ __forceinline__ void store_f32(T* p, int64_t idx, float v);
template <>
__device__ __forceinline__ void store_f32<float>(float* p, int64_t idx, float v) { p[idx] = v; }
template <>
__device__ __forceinline__ void store_f32<__hip_bfloat16>(__hip_bfloat16* p, int64_t idx, float v) {
    p[idx] = __float2bfloat16(v);
}
template <>
__device__ __forceinline__ void store_f32<__half>(__half* p, int64_t idx, float v) {
    p[idx] = __float2half(v);
}

// Grid: (H, T, 1), Block: (256, 1, 1) -- one workgroup per (token, head) row.
template <typename T>
__global__ __launch_bounds__(256)
void r4d_attn_cp_merge_kernel(
    const T* __restrict__ o0,
    const float* __restrict__ lse0,
    const T* __restrict__ o1,
    const float* __restrict__ lse1,
    T* __restrict__ out,
    int64_t H, int64_t D) {
    const int64_t h = (int64_t)blockIdx.x;
    const int64_t t = (int64_t)blockIdx.y;
    const int64_t th = t * H + h;
    const float a0 = lse0[th];
    const float a1 = lse1[th];

    float w0 = 0.0f, w1 = 0.0f;
    const bool f0 = isfinite(a0);
    const bool f1 = isfinite(a1);
    if (f0 && f1) {
        const float m = a0 > a1 ? a0 : a1;
        const float e0 = __expf(a0 - m);
        const float e1 = __expf(a1 - m);
        const float inv = 1.0f / (e0 + e1);
        w0 = e0 * inv;
        w1 = e1 * inv;
    } else if (f0) {
        w0 = 1.0f;
    } else if (f1) {
        w1 = 1.0f;
    }

    const int64_t base = th * D;
    for (int64_t d = (int64_t)threadIdx.x; d < D; d += (int64_t)blockDim.x) {
        const float v = w0 * load_f32(o0, base + d) + w1 * load_f32(o1, base + d);
        store_f32(out, base + d, v);
    }
}

} // namespace

extern "C" int r4d_rad_attn_cp_merge(const RadArgs* a, RadStream s) {
    const RadTensor* o0   = r4d_opt(a, 0);
    const RadTensor* lse0 = r4d_opt(a, 1);
    const RadTensor* o1   = r4d_opt(a, 2);
    const RadTensor* lse1 = r4d_opt(a, 3);
    const RadTensor* out  = r4d_opt(a, 4);
    if (!o0 || !lse0 || !o1 || !lse1 || !out) return R4D_NO(RAD_E_INVAL);
    const int64_t T = o0->shape[0];
    const int64_t H = o0->rank >= 3 ? o0->shape[1] : r4d_geti(a, "heads", 1);
    const int64_t D = o0->rank >= 3 ? o0->shape[2] : r4d_geti(a, "head_dim", o0->shape[1] / H);
    if (T <= 0 || H <= 0 || D <= 0) return RAD_OK;

    dim3 grid((unsigned)H, (unsigned)T, 1u);
    dim3 blk(256u, 1u, 1u);
    if (o0->dtype == RAD_BF16) {
        hipLaunchKernelGGL(r4d_attn_cp_merge_kernel<__hip_bfloat16>, grid, blk, 0, (hipStream_t)s,
                           (const __hip_bfloat16*)o0->data, (const float*)lse0->data,
                           (const __hip_bfloat16*)o1->data, (const float*)lse1->data,
                           (__hip_bfloat16*)out->data, H, D);
    } else if (o0->dtype == RAD_F16) {
        hipLaunchKernelGGL(r4d_attn_cp_merge_kernel<__half>, grid, blk, 0, (hipStream_t)s,
                           (const __half*)o0->data, (const float*)lse0->data,
                           (const __half*)o1->data, (const float*)lse1->data,
                           (__half*)out->data, H, D);
    } else if (o0->dtype == RAD_F32) {
        hipLaunchKernelGGL(r4d_attn_cp_merge_kernel<float>, grid, blk, 0, (hipStream_t)s,
                           (const float*)o0->data, (const float*)lse0->data,
                           (const float*)o1->data, (const float*)lse1->data,
                           (float*)out->data, H, D);
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    return R4D_RAW(hipGetLastError() == hipSuccess ? 0 : -1);
}
