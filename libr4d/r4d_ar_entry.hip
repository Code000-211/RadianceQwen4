/* r4d_ar_entry.hip -- libr4d all-reduce host shims, init/fini, and single-rank fused
 * ar_gather_hc_write_1rank (moe_gather + hc_write in one 16-byte vectorized kernel).
 * Shared multi-rank host implementation lives in kernelcommon/rad_ar_entry.h. */

#include "r4d_args.h"
#include "r4d_ar_gather_admit.h"
#include "r4d.h"
#include "r4d_ar_shards.h"
#include "r4d_ar_links.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_ar_hc.h"

#define RAD_AR_PFX      r4d
#define RAD_AR_UPFX     R4D
#define RAD_AR_TAG      "r4d"
#define RAD_AR_LINK_T   R4DArLink
#define RAD_AR_AR8SET_T R4DAr8Settings
#define RAD_AR_CFG_T    R4dArCfg
#define RAD_AR_EXTENDED 1

#include "rad_ar_entry.h"

namespace {

constexpr uint32_t kWave         = 32;
constexpr uint32_t kAg1Slots     = 64;
constexpr uint32_t kAg1SelfT     = 512;
constexpr uint32_t kAg1Cols      = 8;
constexpr uint32_t kAg1WideSlots = 16;

__global__ __launch_bounds__(256) void ag1_inv_clear_kernel(int32_t* __restrict__ inv, uint32_t T) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < T) inv[i] = -1;
}

__global__ __launch_bounds__(256) void ag1_inv_scatter_kernel(const int32_t* __restrict__ sorted,
                                                              int32_t* __restrict__ inv, uint32_t T) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= T) return;
    const int32_t f = sorted[i];
    if (f >= 0 && (uint32_t)f < T) inv[f] = (int32_t)i;
}

template <bool F32>
__device__ __forceinline__ float ag1_weight(const void* ew, size_t idx) {
    if constexpr (F32) return ((const float*)ew)[idx];
    else return bf16_to_f32(((const uint16_t*)ew)[idx]);
}

template <bool F32>
__device__ __forceinline__ float ag1_mac(float wj, float x, float acc) {
    if constexpr (F32) return fmaf(wj, x, acc);
    else return acc + wj * x;
}

__device__ __forceinline__ uint4 ag1_hc_update_u4(uint4 hv, float gc, const float (&vf)[8]) {
    const uint32_t hu[4] = { hv.x, hv.y, hv.z, hv.w };
    uint32_t ou[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float h0 = bf2f((unsigned short)(hu[q] & 0xFFFFu)) + gc * vf[2 * q];
        const float h1 = bf2f((unsigned short)(hu[q] >> 16))     + gc * vf[2 * q + 1];
        ou[q] = f2bf2(h0, h1);
    }
    return make_uint4(ou[0], ou[1], ou[2], ou[3]);
}

template <uint32_t NTHR, bool F32, uint32_t TOPK, bool HC4, bool WRITE_Y = true>
__device__ __forceinline__ void ag1_gather_hc_write_body(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ inv, uint16_t* __restrict__ y,
    const uint16_t* __restrict__ inj, uint16_t* __restrict__ h,
    uint32_t M, uint32_t n, uint32_t hc, uint32_t top_k,
    uint32_t ye_ld, uint32_t ew_ld, uint32_t irow, uint32_t hrow,
    const int32_t* __restrict__ sorted, uint32_t T,
    const uint16_t* __restrict__ sh, const uint16_t* __restrict__ sg,
    uint32_t sh_ld, uint32_t sg_ld, int sig,
    int32_t* s_i, float* s_w, float* s_g, float* s_gate) {
    const uint32_t t = blockIdx.x;
    if (t >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t k = TOPK ? TOPK : top_k;

    /* Fast zero-LDS, zero-barrier path when `inv` is precomputed and TOPK is known at compile time:
     * all routing indices, weights, and HC gains for token `t` are wave-uniform (served from K$). */
    if constexpr (TOPK != 0) {
        if (!sorted) {
            int32_t r_i[TOPK];
            float   r_w[TOPK];
#pragma unroll
            for (uint32_t j = 0; j < TOPK; ++j) {
                r_i[j] = inv[t * TOPK + j];
                r_w[j] = ag1_weight<F32>(ew, (size_t)t * ew_ld + j);
            }
            float r_g[8];
            if constexpr (HC4) {
#pragma unroll
                for (int s = 0; s < 4; ++s) r_g[s] = bf2f(inj[(size_t)t * irow + (size_t)s]);
            } else {
                for (uint32_t s = 0; s < hc; ++s) r_g[s] = bf2f(inj[(size_t)t * irow + s]);
            }
            float gate = 0.0f;
            if (sh) {
                const float v0 = bf16_to_f32(sg[(size_t)t * sg_ld]);
                gate = sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
            }
            const uint32_t ng = n / kAg1Cols;
            for (uint32_t g = blockIdx.y * NTHR + tid; g < ng; g += NTHR * gridDim.y) {
                const uint32_t c = g * kAg1Cols;
                float acc[kAg1Cols];
#pragma unroll
                for (uint32_t q = 0; q < kAg1Cols; ++q) acc[q] = 0.0f;
                uint4 hv4[4];
                if constexpr (HC4) {
#pragma unroll
                    for (int s = 0; s < 4; ++s)
                        hv4[s] = *(const uint4*)(h + (size_t)t * hrow + (size_t)s * n + c);
                }
                uint4 yv[TOPK];
#pragma unroll
                for (uint32_t j = 0; j < TOPK; ++j) {
                    yv[j] = make_uint4(0, 0, 0, 0);
                    if (r_i[j] >= 0) yv[j] = *(const uint4*)(ye + (size_t)r_i[j] * ye_ld + c);
                }
                const uint4 shv = sh ? *(const uint4*)(sh + (size_t)t * sh_ld + c) : make_uint4(0, 0, 0, 0);
#pragma unroll
                for (uint32_t j = 0; j < TOPK; ++j) {
                    if (r_i[j] >= 0) {
                        const uint32_t d[4] = { yv[j].x, yv[j].y, yv[j].z, yv[j].w };
#pragma unroll
                        for (uint32_t q = 0; q < 4; ++q) {
                            acc[2 * q]     = ag1_mac<F32>(r_w[j], bf16_to_f32((uint16_t)(d[q] & 0xFFFFu)), acc[2 * q]);
                            acc[2 * q + 1] = ag1_mac<F32>(r_w[j], bf16_to_f32((uint16_t)(d[q] >> 16)),     acc[2 * q + 1]);
                        }
                    }
                }
                const uint32_t sv[4] = { shv.x, shv.y, shv.z, shv.w };
                uint32_t o[4];
                float vf[8];
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q) {
                    uint16_t lo = f32_to_bf16(acc[2 * q]), hi = f32_to_bf16(acc[2 * q + 1]);
                    if (sh) {
                        const uint16_t plo = f32_to_bf16(bf16_to_f32((uint16_t)(sv[q] & 0xFFFFu)) * gate);
                        const uint16_t phi = f32_to_bf16(bf16_to_f32((uint16_t)(sv[q] >> 16))     * gate);
                        lo = f32_to_bf16(bf16_to_f32(plo) + bf16_to_f32(lo));
                        hi = f32_to_bf16(bf16_to_f32(phi) + bf16_to_f32(hi));
                    }
                    o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
                    vf[2 * q]     = bf2f(lo);
                    vf[2 * q + 1] = bf2f(hi);
                }
                if constexpr (WRITE_Y)
                    *(uint4*)(y + (size_t)t * n + c) = make_uint4(o[0], o[1], o[2], o[3]);
                if constexpr (HC4) {
#pragma unroll
                    for (int s = 0; s < 4; ++s)
                        *(uint4*)(h + (size_t)t * hrow + (size_t)s * n + c) = ag1_hc_update_u4(hv4[s], r_g[s], vf);
                } else {
                    for (uint32_t s = 0; s < hc; ++s) {
                        uint4* hp = (uint4*)(h + (size_t)t * hrow + (size_t)s * n + c);
                        *hp = ag1_hc_update_u4(*hp, r_g[s], vf);
                    }
                }
            }
            return;
        }
    }

    if (tid < hc) s_g[tid] = bf2f(inj[(size_t)t * irow + tid]);
    if (tid == 0) {
        float g0 = 0.0f;
        if (sh) {
            const float v0 = bf16_to_f32(sg[(size_t)t * sg_ld]);
            g0 = sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
        }
        *s_gate = g0;
    }
    if (sorted) {
        for (uint32_t j = tid; j < k; j += NTHR) s_i[j] = -1;
        __syncthreads();
        const int32_t lo = (int32_t)(t * k), hi = lo + (int32_t)k;
        for (uint32_t i = tid; i < T; i += NTHR) {
            const int32_t f = sorted[i];
            if (f >= lo && f < hi) s_i[f - lo] = (int32_t)i;
        }
        for (uint32_t j = tid; j < k; j += NTHR)
            s_w[j] = ag1_weight<F32>(ew, (size_t)t * ew_ld + j);
        __syncthreads();
    } else {
        for (uint32_t j = tid; j < k; j += NTHR) {
            s_i[j] = inv[t * k + j];
            s_w[j] = ag1_weight<F32>(ew, (size_t)t * ew_ld + j);
        }
        __syncthreads();
    }

    const float gate = *s_gate;
    const uint32_t ng = n / kAg1Cols;
    for (uint32_t g = blockIdx.y * NTHR + tid; g < ng; g += NTHR * gridDim.y) {
        const uint32_t c = g * kAg1Cols;
        float acc[kAg1Cols];
#pragma unroll
        for (uint32_t q = 0; q < kAg1Cols; ++q) acc[q] = 0.0f;

        uint4 hv4[4];
        if constexpr (HC4) {
#pragma unroll
            for (int s = 0; s < 4; ++s)
                hv4[s] = *(const uint4*)(h + (size_t)t * hrow + (size_t)s * n + c);
        }

        if constexpr (TOPK != 0) {
            bool  lv[TOPK];
            float wj[TOPK];
            uint4 yv[TOPK];
#pragma unroll
            for (uint32_t j = 0; j < TOPK; ++j) {
                const int32_t i = s_i[j];
                lv[j] = i >= 0;
                wj[j] = s_w[j];
                yv[j] = make_uint4(0, 0, 0, 0);
                if (lv[j]) yv[j] = *(const uint4*)(ye + (size_t)i * ye_ld + c);
            }
            const uint4 shv = sh ? *(const uint4*)(sh + (size_t)t * sh_ld + c) : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (uint32_t j = 0; j < TOPK; ++j) {
                if (!lv[j]) continue;
                const uint32_t d[4] = { yv[j].x, yv[j].y, yv[j].z, yv[j].w };
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q) {
                    acc[2 * q]     = ag1_mac<F32>(wj[j], bf16_to_f32((uint16_t)(d[q] & 0xFFFFu)), acc[2 * q]);
                    acc[2 * q + 1] = ag1_mac<F32>(wj[j], bf16_to_f32((uint16_t)(d[q] >> 16)),     acc[2 * q + 1]);
                }
            }
            const uint32_t sv[4] = { shv.x, shv.y, shv.z, shv.w };
            uint32_t o[4];
            float vf[8];
#pragma unroll
            for (uint32_t q = 0; q < 4; ++q) {
                uint16_t lo = f32_to_bf16(acc[2 * q]), hi = f32_to_bf16(acc[2 * q + 1]);
                if (sh) {
                    const uint16_t plo = f32_to_bf16(bf16_to_f32((uint16_t)(sv[q] & 0xFFFFu)) * gate);
                    const uint16_t phi = f32_to_bf16(bf16_to_f32((uint16_t)(sv[q] >> 16))     * gate);
                    lo = f32_to_bf16(bf16_to_f32(plo) + bf16_to_f32(lo));
                    hi = f32_to_bf16(bf16_to_f32(phi) + bf16_to_f32(hi));
                }
                o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
                vf[2 * q]     = bf2f(lo);
                vf[2 * q + 1] = bf2f(hi);
            }
            if constexpr (WRITE_Y)
                *(uint4*)(y + (size_t)t * n + c) = make_uint4(o[0], o[1], o[2], o[3]);
            if constexpr (HC4) {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    *(uint4*)(h + (size_t)t * hrow + (size_t)s * n + c) = ag1_hc_update_u4(hv4[s], s_g[s], vf);
            } else {
                for (uint32_t s = 0; s < hc; ++s) {
                    uint4* hp = (uint4*)(h + (size_t)t * hrow + (size_t)s * n + c);
                    *hp = ag1_hc_update_u4(*hp, s_g[s], vf);
                }
            }
        } else {
            for (uint32_t j = 0; j < k; ++j) {
                const int32_t i = s_i[j];
                if (i < 0) continue;
                const float wj = s_w[j];
                const uint4 yv = *(const uint4*)(ye + (size_t)i * ye_ld + c);
                const uint32_t d[4] = { yv.x, yv.y, yv.z, yv.w };
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q) {
                    acc[2 * q]     = ag1_mac<F32>(wj, bf16_to_f32((uint16_t)(d[q] & 0xFFFFu)), acc[2 * q]);
                    acc[2 * q + 1] = ag1_mac<F32>(wj, bf16_to_f32((uint16_t)(d[q] >> 16)),     acc[2 * q + 1]);
                }
            }
            const uint4 shv = sh ? *(const uint4*)(sh + (size_t)t * sh_ld + c) : make_uint4(0, 0, 0, 0);
            const uint32_t sv[4] = { shv.x, shv.y, shv.z, shv.w };
            uint32_t o[4];
            float vf[8];
#pragma unroll
            for (uint32_t q = 0; q < 4; ++q) {
                uint16_t lo = f32_to_bf16(acc[2 * q]), hi = f32_to_bf16(acc[2 * q + 1]);
                if (sh) {
                    const uint16_t plo = f32_to_bf16(bf16_to_f32((uint16_t)(sv[q] & 0xFFFFu)) * gate);
                    const uint16_t phi = f32_to_bf16(bf16_to_f32((uint16_t)(sv[q] >> 16))     * gate);
                    lo = f32_to_bf16(bf16_to_f32(plo) + bf16_to_f32(lo));
                    hi = f32_to_bf16(bf16_to_f32(phi) + bf16_to_f32(hi));
                }
                o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
                vf[2 * q]     = bf2f(lo);
                vf[2 * q + 1] = bf2f(hi);
            }
            if constexpr (WRITE_Y)
                *(uint4*)(y + (size_t)t * n + c) = make_uint4(o[0], o[1], o[2], o[3]);
            for (uint32_t s = 0; s < hc; ++s) {
                uint4* hp = (uint4*)(h + (size_t)t * hrow + (size_t)s * n + c);
                *hp = ag1_hc_update_u4(*hp, s_g[s], vf);
            }
        }
    }
}

template <uint32_t NTHR, bool F32, uint32_t TOPK, bool HC4, bool WRITE_Y, class CH>
__global__ __launch_bounds__(NTHR) void ag1_gather_hc_write_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ inv, uint16_t* __restrict__ y,
    const uint16_t* __restrict__ inj, uint16_t* __restrict__ h,
    uint32_t M, uint32_t n, uint32_t hc, uint32_t top_k,
    uint32_t ye_ld, uint32_t ew_ld, uint32_t irow, uint32_t hrow,
    const int32_t* __restrict__ sorted, uint32_t T,
    const uint16_t* __restrict__ sh, const uint16_t* __restrict__ sg,
    uint32_t sh_ld, uint32_t sg_ld, int sig) {
    __shared__ int32_t s_i[kAg1Slots];
    __shared__ float   s_w[kAg1Slots];
    __shared__ float   s_g[8];
    __shared__ float   s_gate;
    if (CH::on) r4d_chain_wait();
    ag1_gather_hc_write_body<NTHR, F32, TOPK, HC4, WRITE_Y>(
        ye, ew, inv, y, inj, h, M, n, hc, top_k, ye_ld, ew_ld, irow, hrow,
        sorted, T, sh, sg, sh_ld, sg_ld, sig, s_i, s_w, s_g, &s_gate);
    if (CH::on) r4d_chain_done();
}

/* Prefill form: 1 wave per token, 16 bytes (8 bf16 columns) per lane, no LDS required. */
template <uint32_t NW, bool F32, bool HC4, bool WRITE_Y = true>
__global__ __launch_bounds__(NW * kWave) void ag1_wide_gather_hc_write_kernel(
    const uint16_t* __restrict__ ye, const void* __restrict__ ew,
    const int32_t* __restrict__ inv, uint16_t* __restrict__ y,
    const uint16_t* __restrict__ inj, uint16_t* __restrict__ h,
    uint32_t M, uint32_t n, uint32_t hc, uint32_t top_k,
    uint32_t ye_ld, uint32_t ew_ld, uint32_t irow, uint32_t hrow,
    const uint16_t* __restrict__ sh, const uint16_t* __restrict__ sg,
    uint32_t sh_ld, uint32_t sg_ld, int sig) {
    const uint32_t lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
    const uint32_t t = blockIdx.x * NW + wave;
    const uint32_t c = (blockIdx.y * kWave + lane) * kAg1Cols;
    if (t >= M) return;

    int32_t il = -1, wl = 0, gl_raw = 0;
    if (lane < top_k) {
        il = inv[t * top_k + lane];
        if constexpr (F32) wl = __float_as_int(((const float*)ew)[(size_t)t * ew_ld + lane]);
        else               wl = (int32_t)((const uint16_t*)ew)[(size_t)t * ew_ld + lane];
    }
    if (lane < hc) gl_raw = (int32_t)inj[(size_t)t * irow + lane];

    int32_t si[kAg1WideSlots];
    float   sw[kAg1WideSlots];
#pragma unroll
    for (uint32_t j = 0; j < kAg1WideSlots; ++j) {
        si[j] = __builtin_amdgcn_readlane(il, (int)j);
        const int32_t wj_raw = __builtin_amdgcn_readlane(wl, (int)j);
        sw[j] = F32 ? __int_as_float(wj_raw) : bf16_to_f32((uint16_t)wj_raw);
    }
    float gc[8];
#pragma unroll
    for (int s = 0; s < 8; ++s)
        gc[s] = bf2f((unsigned short)__builtin_amdgcn_readlane(gl_raw, s));

    if (c >= n) return;

    uint4 hv4[4];
    if constexpr (HC4) {
#pragma unroll
        for (int s = 0; s < 4; ++s)
            hv4[s] = *(const uint4*)(h + (size_t)t * hrow + (size_t)s * n + c);
    }

    bool  lv[kAg1WideSlots];
    uint4 yv[kAg1WideSlots];
#pragma unroll
    for (uint32_t j = 0; j < kAg1WideSlots; ++j) {
        lv[j] = j < top_k && si[j] >= 0;
        yv[j] = make_uint4(0, 0, 0, 0);
        if (lv[j]) yv[j] = *(const uint4*)(ye + (size_t)si[j] * ye_ld + c);
    }

    float gate = 0.0f;
    uint4 shv  = make_uint4(0, 0, 0, 0);
    if (sh) {
        const float v0 = bf16_to_f32(sg[(size_t)t * sg_ld]);
        gate = sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
        shv  = *(const uint4*)(sh + (size_t)t * sh_ld + c);
    }

    float acc[kAg1Cols];
#pragma unroll
    for (uint32_t q = 0; q < kAg1Cols; ++q) acc[q] = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kAg1WideSlots; ++j) {
        if (lv[j]) {
            const float    wj   = sw[j];
            const uint32_t d[4] = { yv[j].x, yv[j].y, yv[j].z, yv[j].w };
#pragma unroll
            for (uint32_t q = 0; q < 4; ++q) {
                acc[2 * q]     = ag1_mac<F32>(wj, bf16_to_f32((uint16_t)(d[q] & 0xFFFFu)), acc[2 * q]);
                acc[2 * q + 1] = ag1_mac<F32>(wj, bf16_to_f32((uint16_t)(d[q] >> 16)),     acc[2 * q + 1]);
            }
        }
    }

    const uint32_t sv[4] = { shv.x, shv.y, shv.z, shv.w };
    uint32_t o[4];
    float vf[8];
#pragma unroll
    for (uint32_t q = 0; q < 4; ++q) {
        uint16_t lo = f32_to_bf16(acc[2 * q]), hi = f32_to_bf16(acc[2 * q + 1]);
        if (sh) {
            const uint16_t plo = f32_to_bf16(bf16_to_f32((uint16_t)(sv[q] & 0xFFFFu)) * gate);
            const uint16_t phi = f32_to_bf16(bf16_to_f32((uint16_t)(sv[q] >> 16))     * gate);
            lo = f32_to_bf16(bf16_to_f32(plo) + bf16_to_f32(lo));
            hi = f32_to_bf16(bf16_to_f32(phi) + bf16_to_f32(hi));
        }
        o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
        vf[2 * q]     = bf2f(lo);
        vf[2 * q + 1] = bf2f(hi);
    }
    if constexpr (WRITE_Y)
        *(uint4*)(y + (size_t)t * n + c) = make_uint4(o[0], o[1], o[2], o[3]);
    if constexpr (HC4) {
#pragma unroll
        for (int s = 0; s < 4; ++s)
            *(uint4*)(h + (size_t)t * hrow + (size_t)s * n + c) = ag1_hc_update_u4(hv4[s], gc[s], vf);
    } else {
        for (uint32_t s = 0; s < hc; ++s) {
            uint4* hp = (uint4*)(h + (size_t)t * hrow + (size_t)s * n + c);
            *hp = ag1_hc_update_u4(*hp, gc[s], vf);
        }
    }
}

}  // namespace

extern "C" int r4d_rad_ar_gather_hc_write_1rank(const RadArgs* a, RadStream s) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    if (r4d_geti_or(a, "world_size", 1) != 1) return R4D_NO(RAD_E_SHAPE);
    if (r4d_geti_or(a, "wire", 0) != 0) return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* ye  = r4d_opt(a, AG_YE);
    const RadTensor* ew  = r4d_opt(a, AG_EW);
    const RadTensor* so  = r4d_opt(a, AG_SORTED);
    const RadTensor* sh  = r4d_opt(a, AG_SH);
    const RadTensor* sg  = r4d_opt(a, AG_SG);
    const RadTensor* y   = r4d_opt(a, AG_Y);
    const RadTensor* inj = r4d_opt(a, AG_INJ);
    const RadTensor* h   = r4d_opt(a, AG_H);
    if (!ye || !ew || !so || !y || !inj || !h) return R4D_NO(RAD_E_INVAL);
    if ((sh != nullptr) != (sg != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (y->rank != 2 || inj->rank != 2 || h->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (ye->dtype != RAD_BF16 || y->dtype != RAD_BF16 || inj->dtype != RAD_BF16 || h->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (so->dtype != RAD_I32 || !r4d_contig(so)) return R4D_NO(RAD_E_STRIDE);

    const long long M = y->shape[0], n = y->shape[1];
    const long long hc = r4d_geti_or(a, "hc", 0);
    const long long top_k = r4d_geti_or(a, "top_k", 0);
    if (M < 1 || n < 1 || (n % 8) != 0 || hc < 2 || hc > 8 || top_k < 1 || top_k > (long long)kAg1Slots)
        return R4D_NO(RAD_E_SHAPE);
    if (inj->shape[0] < M || inj->shape[1] != hc) return R4D_NO(RAD_E_SHAPE);
    if (h->shape[0] < M || h->shape[1] != hc * n) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(y)) return R4D_NO(RAD_E_STRIDE);
    const long long irow = r4d_row_pitch(inj), hrow = r4d_row_pitch(h);
    if (irow < 0 || hrow < 0) return R4D_NO(RAD_E_STRIDE);
    if ((hrow % 8) != 0 || !r4d_aligned(y->data, 16) || !r4d_aligned(h->data, 16))
        return R4D_NO(RAD_E_ALIGN);

    const long long T = M * top_k;
    long long Te = 0, Mw = 0;
    const long long ye_ld = r4d_rows_pitch(ye, n, &Te);
    const long long ew_ld = r4d_rows_pitch(ew, top_k, &Mw);
    if (ye_ld < 0 || ew_ld < 0 || Te < T || Mw < M) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(so) < T) return R4D_NO(RAD_E_SHAPE);
    if ((ye_ld % 8) != 0 || !r4d_aligned(ye->data, 16)) return R4D_NO(RAD_E_ALIGN);

    long long sh_ld = 0, sg_ld = 0, shrows = 0, sgrows = 0;
    int sig = 0;
    if (sh) {
        if (sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
        sh_ld = r4d_rows_pitch(sh, n, &shrows);
        sg_ld = r4d_rows_pitch(sg, 1, &sgrows);
        if (sh_ld < 0 || sg_ld < 0 || shrows < M || sgrows < M) return R4D_NO(RAD_E_STRIDE);
        if ((sh_ld % 8) != 0 || !r4d_aligned(sh->data, 16)) return R4D_NO(RAD_E_ALIGN);
        const char* const act = r4d_gets(a, "act");
        if (act && !std::strcmp(act, "sigmoid"))  sig = 1;
        else if (act && std::strcmp(act, "none")) return R4D_NO(RAD_E_UNSUPPORTED);
    }

    const bool inv_in  = r4d_geti_or(a, "inv", 0) != 0;
    const bool write_y = r4d_geti_or(a, "write_y", 1) != 0;
    const bool small   = T <= (long long)kAg1SelfT;
    const int32_t* inv = inv_in ? (const int32_t*)so->data : nullptr;
    if (!small) {
        if (!inv_in) {
            const int64_t need = T * (int64_t)sizeof(int32_t);
            if (!a->scratch || a->scratch_bytes < need) return R4D_NO(RAD_E_SCRATCH);
            int32_t* inv_s = (int32_t*)a->scratch;
            const unsigned blocks = (unsigned)((T + 255) / 256);
            int rc_i = R4D_EMIT(s, ag1_inv_clear_kernel, dim3(blocks), dim3(256), 0, inv_s, (uint32_t)T);
            if (rc_i != RAD_OK) return rc_i;
            rc_i = R4D_EMIT(s, ag1_inv_scatter_kernel, dim3(blocks), dim3(256), 0,
                            (const int32_t*)so->data, inv_s, (uint32_t)T);
            if (rc_i != RAD_OK) return rc_i;
            inv = inv_s;
        }

        if (!inv_in && top_k <= (long long)kAg1WideSlots) {
            constexpr uint32_t NW = 8;
            const unsigned gw = (unsigned)((n + kWave * kAg1Cols - 1) / (kWave * kAg1Cols));
            const dim3 grid((unsigned)((M + NW - 1) / NW), gw), blk(NW * kWave);
#define R4D_AG1W(F32_, HC4_, WY_)                                                                \
            R4D_EMIT(s, (ag1_wide_gather_hc_write_kernel<NW, F32_, HC4_, WY_>), grid, blk, 0,    \
                     (const uint16_t*)ye->data, (const void*)ew->data, inv,                      \
                     (uint16_t*)y->data, (const uint16_t*)inj->data, (uint16_t*)h->data,         \
                     (uint32_t)M, (uint32_t)n, (uint32_t)hc, (uint32_t)top_k,                    \
                     (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)irow, (uint32_t)hrow,           \
                     sh ? (const uint16_t*)sh->data : nullptr,                                   \
                     sh ? (const uint16_t*)sg->data : nullptr,                                   \
                     (uint32_t)sh_ld, (uint32_t)sg_ld, sig)
#define R4D_AG1W_WY(F32_, HC4_) (write_y ? R4D_AG1W(F32_, HC4_, true) : R4D_AG1W(F32_, HC4_, false))
            if (ew->dtype == RAD_F32) return hc == 4 ? R4D_AG1W_WY(true, true)  : R4D_AG1W_WY(true, false);
            else                      return hc == 4 ? R4D_AG1W_WY(false, true) : R4D_AG1W_WY(false, false);
#undef R4D_AG1W_WY
#undef R4D_AG1W
        }
    }

    /* Split columns across 2 WGs/token (NTHR=128) only at tiny M<=2 (or NTHR=64 unchained M<=2);
     * for M>=3 under AQL chaining, 1 WG/token (NTHR=256, 8 waves, 4 KiB burst) avoids 4x
     * r4d_chain_done() atomic release contention across 16..32 WGs (3.1 us vs 6.5 us/call). */
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && (small || inv_in) && M <= 64;
    const uint32_t nthr = (!chain && M <= 2 && n >= 512) ? 64u : (M <= 2 && n >= 512) ? 128u : 256u;
    const unsigned gy = (unsigned)((n + nthr * kAg1Cols - 1) / (nthr * kAg1Cols));
#define R4D_AG1_NT(NT_, F32_, TK_, HC4_, WY_, CH_)                                               \
    R4D_EMIT(s, (ag1_gather_hc_write_kernel<NT_, F32_, TK_, HC4_, WY_, CH_>),                    \
             dim3((unsigned)M, gy), dim3(NT_), 0,                                                \
             (const uint16_t*)ye->data, (const void*)ew->data, inv,                              \
             (uint16_t*)y->data, (const uint16_t*)inj->data, (uint16_t*)h->data,                 \
             (uint32_t)M, (uint32_t)n, (uint32_t)hc, (uint32_t)top_k,                            \
             (uint32_t)ye_ld, (uint32_t)ew_ld, (uint32_t)irow, (uint32_t)hrow,                   \
             (!inv_in && small) ? (const int32_t*)so->data : nullptr, (uint32_t)T,               \
             sh ? (const uint16_t*)sh->data : nullptr,                                           \
             sh ? (const uint16_t*)sg->data : nullptr,                                           \
             (uint32_t)sh_ld, (uint32_t)sg_ld, sig)
#define R4D_AG1(F32_, TK_, HC4_, WY_, CH_)                                                       \
    (nthr == 64u  ? R4D_AG1_NT(64,  F32_, TK_, HC4_, WY_, CH_) :                                 \
     nthr == 128u ? R4D_AG1_NT(128, F32_, TK_, HC4_, WY_, CH_) :                                 \
                    R4D_AG1_NT(256, F32_, TK_, HC4_, WY_, CH_))
#define R4D_AG1_WY(F32_, TK_, HC4_, CH_) \
    (write_y ? R4D_AG1(F32_, TK_, HC4_, true, CH_) : R4D_AG1(F32_, TK_, HC4_, false, CH_))
#define R4D_AG1_HC(F32_, TK_, CH_) \
    (hc == 4 ? R4D_AG1_WY(F32_, TK_, true, CH_) : R4D_AG1_WY(F32_, TK_, false, CH_))
#define R4D_AG1_TK(F32_, CH_)                                                                    \
    (top_k == 8  ? R4D_AG1_HC(F32_, 8,  CH_) :                                                   \
     top_k == 10 ? R4D_AG1_HC(F32_, 10, CH_) :                                                   \
     top_k == 16 ? R4D_AG1_HC(F32_, 16, CH_) :                                                   \
                   R4D_AG1_HC(F32_, 0,  CH_))
    if (ew->dtype == RAD_F32) return chain ? R4D_AG1_TK(true,  r4dchain) : R4D_AG1_TK(true,  R4dUnchained);
    else                      return chain ? R4D_AG1_TK(false, r4dchain) : R4D_AG1_TK(false, R4dUnchained);
#undef R4D_AG1_TK
#undef R4D_AG1_HC
#undef R4D_AG1_WY
#undef R4D_AG1
#undef R4D_AG1_NT
}
