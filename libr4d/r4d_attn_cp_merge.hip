// r4d_attn_cp_merge.hip -- 2-rank context-parallel FlashDecoding online-softmax merge.
//
// Combines (o0, lse0) and (o1, lse1) in f32 and stores into out (bf16/f16/f32).
// Skips loading an empty CP rank (non-finite LSE) so NaN in an empty partial never contaminates out.
// Respects tensor strides for all five operands.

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

struct Stride3 { int64_t s0, s1, s2; };
struct Stride2 { int64_t s0, s1; };

static inline Stride3 stride3_of(const RadTensor* t, int64_t D) {
    if (t->rank >= 3) return { t->stride[0], t->stride[1], t->stride[2] };
    return { t->stride[0], D * t->stride[1], t->stride[1] };
}
static inline Stride2 stride2_of(const RadTensor* t) {
    if (t->rank >= 2) return { t->stride[0], t->stride[1] };
    return { t->stride[0], 1 };
}

// Grid: (H, T, 1), Block: (256, 1, 1) -- one workgroup per (token, head) row.
template <typename T>
__global__ __launch_bounds__(256)
void r4d_attn_cp_merge_kernel(
    const T* __restrict__ o0, Stride3 so0,
    const float* __restrict__ lse0, Stride2 sl0,
    const T* __restrict__ o1, Stride3 so1,
    const float* __restrict__ lse1, Stride2 sl1,
    T* __restrict__ out, Stride3 sout,
    int64_t D) {
    const int64_t h = (int64_t)blockIdx.x;
    const int64_t t = (int64_t)blockIdx.y;
    const float a0 = lse0[t * sl0.s0 + h * sl0.s1];
    const float a1 = lse1[t * sl1.s0 + h * sl1.s1];

    const bool f0 = std::isfinite(a0);
    const bool f1 = std::isfinite(a1);
    const int64_t b0 = t * so0.s0 + h * so0.s1;
    const int64_t b1 = t * so1.s0 + h * so1.s1;
    const int64_t bo = t * sout.s0 + h * sout.s1;

    if (!f0 && !f1) {
        for (int64_t d = (int64_t)threadIdx.x; d < D; d += (int64_t)blockDim.x)
            store_f32(out, bo + d * sout.s2, 0.0f);
        return;
    }
    if (f0 && !f1) {
        for (int64_t d = (int64_t)threadIdx.x; d < D; d += (int64_t)blockDim.x)
            store_f32(out, bo + d * sout.s2, load_f32(o0, b0 + d * so0.s2));
        return;
    }
    if (!f0 && f1) {
        for (int64_t d = (int64_t)threadIdx.x; d < D; d += (int64_t)blockDim.x)
            store_f32(out, bo + d * sout.s2, load_f32(o1, b1 + d * so1.s2));
        return;
    }

    const float m = a0 > a1 ? a0 : a1;
    const float e0 = __expf(a0 - m);
    const float e1 = __expf(a1 - m);
    const float inv = 1.0f / (e0 + e1);
    const float w0 = e0 * inv;
    const float w1 = e1 * inv;
    for (int64_t d = (int64_t)threadIdx.x; d < D; d += (int64_t)blockDim.x) {
        const float v = w0 * load_f32(o0, b0 + d * so0.s2) + w1 * load_f32(o1, b1 + d * so1.s2);
        store_f32(out, bo + d * sout.s2, v);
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
    if (o0->rank < 2 || o1->rank < 2 || out->rank < 2) return R4D_NO(RAD_E_SHAPE);
    if (o0->dtype != o1->dtype || o0->dtype != out->dtype) return R4D_NO(RAD_E_DTYPE);
    if (lse0->dtype != RAD_F32 || lse1->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);

    const int64_t T = o0->shape[0];
    const int64_t H = o0->rank >= 3 ? o0->shape[1] : r4d_geti_or(a, "heads", 1);
    if (H <= 0) return R4D_NO(RAD_E_SHAPE);
    const int64_t D = o0->rank >= 3 ? o0->shape[2] : r4d_geti_or(a, "head_dim", o0->shape[1] / H);
    if (T <= 0 || D <= 0) return RAD_OK;

    const Stride3 so0 = stride3_of(o0, D), so1 = stride3_of(o1, D), sout = stride3_of(out, D);
    const Stride2 sl0 = stride2_of(lse0), sl1 = stride2_of(lse1);

    dim3 grid((unsigned)H, (unsigned)T, 1u);
    dim3 blk(256u, 1u, 1u);
    if (o0->dtype == RAD_BF16) {
        hipLaunchKernelGGL(r4d_attn_cp_merge_kernel<__hip_bfloat16>, grid, blk, 0, (hipStream_t)s,
                           (const __hip_bfloat16*)o0->data, so0, (const float*)lse0->data, sl0,
                           (const __hip_bfloat16*)o1->data, so1, (const float*)lse1->data, sl1,
                           (__hip_bfloat16*)out->data, sout, D);
    } else if (o0->dtype == RAD_F16) {
        hipLaunchKernelGGL(r4d_attn_cp_merge_kernel<__half>, grid, blk, 0, (hipStream_t)s,
                           (const __half*)o0->data, so0, (const float*)lse0->data, sl0,
                           (const __half*)o1->data, so1, (const float*)lse1->data, sl1,
                           (__half*)out->data, sout, D);
    } else if (o0->dtype == RAD_F32) {
        hipLaunchKernelGGL(r4d_attn_cp_merge_kernel<float>, grid, blk, 0, (hipStream_t)s,
                           (const float*)o0->data, so0, (const float*)lse0->data, sl0,
                           (const float*)o1->data, so1, (const float*)lse1->data, sl1,
                           (float*)out->data, sout, D);
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
