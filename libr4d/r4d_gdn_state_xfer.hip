// r4d_gdn_state_xfer.hip -- pack/unpack/slice copy between replicated and TP-sharded GDN state/conv caches.
//
// Operands:
//   0: full     [n_slots_full, dim_full, ...]  (F32, F16, or BF16)
//   1: tp       [n_slots_tp,   dim_tp,   ...]  (optional in mode 2)
//   2: scratch  [S, dim_scratch, ...]          (optional in mode 0)
//   3: idx_full [S] or [S, pitch]  i32         (optional in mode 1)
//   4: idx_tp   [S] or [S, pitch]  i32         (optional in mode 2)
//   5: ctx_lens [S]                i32         (optional; mode 0 skips ctx_lens[s] <= 0)
//
// Params:
//   mode : 0 = full -> tp (local rank slice)
//          1 = tp   -> scratch (pack contiguous for all_gather)
//          2 = scratch -> full (unpack all_gather output into full slots)
//   kind : 0 = linear state (1 contiguous slice [v_off, v_off + v_cnt))
//          1 = conv state   (3-part slice [q | k | v])
//   world, k_off, k_cnt, k_all, v_off, v_cnt, v_all

#include "r4d_plugin.h"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

static __device__ __forceinline__ void copy_bytes_block(uint8_t* __restrict__ dst,
                                                        const uint8_t* __restrict__ src,
                                                        size_t nbytes,
                                                        int tid, int nthr) {
    // 16-byte vectorised path when aligned, fallback to 2-byte / 1-byte.
    if (((uintptr_t)dst & 15u) == 0 && ((uintptr_t)src & 15u) == 0 && (nbytes & 15u) == 0) {
        const size_t n16 = nbytes >> 4;
        uint4* __restrict__ d16 = (uint4*)dst;
        const uint4* __restrict__ s16 = (const uint4*)src;
        for (size_t i = (size_t)tid; i < n16; i += (size_t)nthr) d16[i] = s16[i];
    } else if (((uintptr_t)dst & 3u) == 0 && ((uintptr_t)src & 3u) == 0 && (nbytes & 3u) == 0) {
        const size_t n4 = nbytes >> 2;
        uint32_t* __restrict__ d4 = (uint32_t*)dst;
        const uint32_t* __restrict__ s4 = (const uint32_t*)src;
        for (size_t i = (size_t)tid; i < n4; i += (size_t)nthr) d4[i] = s4[i];
    } else {
        for (size_t i = (size_t)tid; i < nbytes; i += (size_t)nthr) dst[i] = src[i];
    }
}

static __device__ __forceinline__ void zero_bytes_block(uint8_t* __restrict__ dst,
                                                        size_t nbytes,
                                                        int tid, int nthr) {
    if (((uintptr_t)dst & 15u) == 0 && (nbytes & 15u) == 0) {
        const size_t n16 = nbytes >> 4;
        uint4* __restrict__ d16 = (uint4*)dst;
        const uint4 z = {0u, 0u, 0u, 0u};
        for (size_t i = (size_t)tid; i < n16; i += (size_t)nthr) d16[i] = z;
    } else {
        for (size_t i = (size_t)tid; i < nbytes; i += (size_t)nthr) dst[i] = 0;
    }
}

// Grid: (dim_work, S, 1), Block: (256, 1, 1).
// Each workgroup handles one channel/head row for one sequence s.
__global__ __launch_bounds__(256)
void r4d_gdn_state_xfer_kernel(
    uint8_t* __restrict__ full_p,
    uint8_t* __restrict__ tp_p,
    uint8_t* __restrict__ scratch_p,
    const int32_t* __restrict__ idx_f,
    const int32_t* __restrict__ idx_t,
    const int32_t* __restrict__ ctx_p,
    int64_t pitch_f, int64_t pitch_t,
    int64_t f_slot_bytes, int64_t t_slot_bytes,
    size_t row_bytes,
    int mode, int kind, int world,
    int64_t k_off, int64_t k_cnt, int64_t k_all,
    int64_t v_off, int64_t v_cnt, int64_t v_all) {
    const int64_t row = (int64_t)blockIdx.x;
    const int64_t s   = (int64_t)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;

    const int64_t dim_tp   = (kind == 0) ? v_cnt : (2 * k_cnt + v_cnt);
    const int64_t dim_full = (kind == 0) ? v_all : (2 * k_all + v_all);

    if (mode == 0) {
        // full -> tp (local rank slice)
        if (ctx_p && ctx_p[s] <= 0) return;
        const int64_t sf = idx_f[s * pitch_f];
        const int64_t st = idx_t[s * pitch_t];
        if (sf < 0 || st < 0) return;
        int64_t src_row = 0;
        if (kind == 0) {
            src_row = v_off + row;
        } else if (row < k_cnt) {
            src_row = k_off + row;
        } else if (row < 2 * k_cnt) {
            src_row = k_all + k_off + (row - k_cnt);
        } else {
            src_row = 2 * k_all + v_off + (row - 2 * k_cnt);
        }
        const uint8_t* src = full_p + (size_t)sf * (size_t)f_slot_bytes + (size_t)src_row * row_bytes;
        uint8_t*       dst = tp_p   + (size_t)st * (size_t)t_slot_bytes + (size_t)row * row_bytes;
        copy_bytes_block(dst, src, row_bytes, tid, nthr);
    } else if (mode == 1) {
        // tp -> scratch (pack contiguous for all_gather)
        const int64_t st = idx_t[s * pitch_t];
        uint8_t* dst = scratch_p + (size_t)(s * dim_tp + row) * row_bytes;
        if (st < 0) {
            zero_bytes_block(dst, row_bytes, tid, nthr);
            return;
        }
        const uint8_t* src = tp_p + (size_t)st * (size_t)t_slot_bytes + (size_t)row * row_bytes;
        copy_bytes_block(dst, src, row_bytes, tid, nthr);
    } else {
        // mode == 2: scratch -> full (unpack all_gather output)
        const int64_t sf = idx_f[s * pitch_f];
        if (sf < 0) return;
        int64_t dst_row = row;
        if (kind == 1) {
            // scratch holds [rank0(q0,k0,v0), rank1(q1,k1,v1), ...]
            const int64_t rk_k = k_all / world;
            const int64_t rk_v = v_all / world;
            const int64_t rk_dim = 2 * rk_k + rk_v;
            const int64_t r = row / rk_dim;
            const int64_t local = row - r * rk_dim;
            if (local < rk_k) {
                dst_row = r * rk_k + local;
            } else if (local < 2 * rk_k) {
                dst_row = k_all + r * rk_k + (local - rk_k);
            } else {
                dst_row = 2 * k_all + r * rk_v + (local - 2 * rk_k);
            }
        }
        const uint8_t* src = scratch_p + (size_t)(s * dim_full + row) * row_bytes;
        uint8_t*       dst = full_p    + (size_t)sf * (size_t)f_slot_bytes + (size_t)dst_row * row_bytes;
        copy_bytes_block(dst, src, row_bytes, tid, nthr);
    }
}

} // namespace

extern "C" int r4d_rad_gdn_state_xfer(const RadArgs* a, RadStream s) {
    const int mode  = (int)r4d_geti(a, "mode", -1);
    const int kind  = (int)r4d_geti(a, "kind", 0);
    const int world = (int)r4d_geti(a, "world", 1);
    const int64_t k_off = r4d_geti(a, "k_off", 0);
    const int64_t k_cnt = r4d_geti(a, "k_cnt", 0);
    const int64_t k_all = r4d_geti(a, "k_all", 0);
    const int64_t v_off = r4d_geti(a, "v_off", 0);
    const int64_t v_cnt = r4d_geti(a, "v_cnt", 0);
    const int64_t v_all = r4d_geti(a, "v_all", 0);
    if (mode < 0 || mode > 2 || (kind != 0 && kind != 1) || world < 1) return R4D_NO(RAD_E_INVAL);

    const RadTensor* full    = r4d_opt(a, 0);
    const RadTensor* tp      = r4d_opt(a, 1);
    const RadTensor* scratch = r4d_opt(a, 2);
    const RadTensor* idx_f   = r4d_opt(a, 3);
    const RadTensor* idx_t   = r4d_opt(a, 4);
    const RadTensor* ctx     = r4d_opt(a, 5);

    const RadTensor* idx_ref = (mode == 1) ? idx_t : idx_f;
    if (!idx_ref || idx_ref->rank < 1) return R4D_NO(RAD_E_INVAL);
    const int64_t S = idx_ref->shape[0];
    if (S <= 0) return RAD_OK;

    const RadTensor* dt_ref = (mode == 1) ? tp : full;
    if (!dt_ref || dt_ref->rank < 2) return R4D_NO(RAD_E_INVAL);
    const size_t eb = (dt_ref->dtype == RAD_F32) ? 4 : 2;
    const size_t row_bytes = (size_t)dt_ref->stride[1] * eb;

    const int64_t f_slot_bytes = full ? (int64_t)((size_t)full->stride[0] * eb) : 0;
    const int64_t t_slot_bytes = tp   ? (int64_t)((size_t)tp->stride[0] * eb)   : 0;
    const int64_t pitch_f = (idx_f && idx_f->rank >= 2) ? idx_f->stride[0] : 1;
    const int64_t pitch_t = (idx_t && idx_t->rank >= 2) ? idx_t->stride[0] : 1;

    const int64_t dim_tp   = (kind == 0) ? v_cnt : (2 * k_cnt + v_cnt);
    const int64_t dim_full = (kind == 0) ? v_all : (2 * k_all + v_all);
    const int64_t dim_work = (mode == 2) ? dim_full : dim_tp;
    if (dim_work <= 0) return RAD_OK;

    dim3 grid((unsigned)dim_work, (unsigned)S, 1u);
    dim3 blk(256u, 1u, 1u);
    hipLaunchKernelGGL(
        r4d_gdn_state_xfer_kernel, grid, blk, 0, (hipStream_t)s,
        full ? (uint8_t*)full->data : nullptr,
        tp ? (uint8_t*)tp->data : nullptr,
        scratch ? (uint8_t*)scratch->data : nullptr,
        idx_f ? (const int32_t*)idx_f->data : nullptr,
        idx_t ? (const int32_t*)idx_t->data : nullptr,
        ctx ? (const int32_t*)ctx->data : nullptr,
        pitch_f, pitch_t, f_slot_bytes, t_slot_bytes, row_bytes,
        mode, kind, world, k_off, k_cnt, k_all, v_off, v_cnt, v_all);
    return R4D_RAW(hipGetLastError() == hipSuccess ? 0 : -1);
}
