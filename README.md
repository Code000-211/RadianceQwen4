# RadianceQwen4 (RDNA4 `gfx1201` Superoptimized Fork)

Optimized fork of [Radiance 2.9.0](https://codeberg.org/StillDeadcode/radiance) (`acd9098`) for serving **Qwen4-35B-A3B (`qwen4-35b-a3b-iq4r-v4-df2.rad`, 40.5 GiB: hybrid Gated DeltaNet / GQA8 + 4-stream BF16 HyperConnections + 512 IQR-V4 routed experts + bundled DFlash2 block-diffusion drafter)** at **`TP=1` (`1× R9700`)** and **`TP=2` (`2× R9700`)** on **AMD RDNA4 (`gfx1201`, 32 GiB)**.

Synthesized, formally verified (`23/23` Z3 proofs in `radmath audit-libr4d`, `0` new `radisa` errors with `-383` Stock ISA errors eliminated, `0 ULP` byte-identity in `r4d_selftest`), and silicon-benchmarked with [`radmath`](https://github.com/Code000-211/radiance-rdna4-isa-suite).

---

## Measured Performance on `1×` & `2×` AMD Radeon AI PRO R9700 (`gfx1201`, `32k` Context, `all_vram`)

All benchmarks measured in isolated solo runs (`6×1024`-token Production sampling at `temperature=1.0, top_p=0.95, top_k=20`; `4×512`-token Deterministic greedy at `temperature=0`; `2k / 4k / 8k` Prefill):

| Metric | `TP=1` Stock | `TP=1` Code-Only | **`TP=1` Optimal (`BF16` KV)** | `TP=1` Opt (`i8` KV) | `TP=2` Stock | `TP=2` Code-Only | **`TP=2` Optimal (`i8` KV)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prefill `2,048`** (`tok/s`) | 8,532.5 | 8,383.8 | 8,294.9 | — | 11,763.8 | 11,641.0 | **11,812.2** (`+0.4%`) |
| **Prefill `4,096`** (`tok/s`) | 8,374.6 | 8,128.4 | 8,287.8 | **8,936.5** (`+6.7%`) | 12,018.4 | 11,751.8 | **12,727.0** (`+5.9%`) |
| **Prefill `8,192`** (`tok/s`) | 7,998.1 | 7,737.5 | 7,745.2 | — | 11,605.0 | 11,261.1 | **12,323.4** (`+6.2%`) |
| **Det Decode Median** (`temp=0`, `tok/s`) | 170.68 | **203.55** (`+19.3%`) | **200.76** (`+17.6%`) | **244.10** (`+43.0%`) | 289.53 | **298.27** (`+3.0%`) | 283.44 |
| **Det Decode Weighted** (`temp=0`, `tok/s`) | 193.65 | **229.71** (`+18.6%`) | **226.38** (`+16.9%`) | — | 288.42 | **337.88** (`+17.2%`) | **319.06** (`+10.6%`) |
| **Prod Decode Median** (`temp=1.0`, `tok/s`) | 157.79 | **187.59** (`+18.9%`) | **208.77** (`+32.3%`) | 203.26 (`+28.8%`) | 212.81 | **251.37** (`+18.1%`) | **308.82** (`+45.1%`) |
| **Prod Decode Weighted** (`temp=1.0`, `tok/s`) | 174.21 | **195.98** (`+12.5%`) | **226.75** (`+30.2%`) | 223.95 (`+28.6%`) | 229.60 | **273.62** (`+19.2%`) | **327.18** (`+42.5%`) |
| **DFlash2 Draft Acceptance** | 0.232 | 0.224 | **0.378** | 0.370 | 0.215 | 0.214 | **0.384** |

---

## Kernel, AQL `PassTape` & Runtime Optimizations

1. **Lossless `0-ULP` BF16 WMMA HyperConnections (`libr4d/r4d_hc_bf16.hip`, `-1,571 to -1,606 µs/pass` on `TP=2`):**
   - Upstream Radiance 2.9.0 gated `Form G` (`hc_read_g_down_kernel` + `hc_up_w_kernel`), `Form S`, and `Kernel B3` on `f8 == true` (FP8 weights). Because Qwen4 stores HyperConn projections (`W_down`, `W_up`) in **BF16**, multi-row verify steps fell back to `8×` redundant per-row scalar VALU weight streaming (`2,921.2 µs/pass` on `TP=2` = `32.4%` of trunk time; `3,476.0 µs/pass` on `TP=1`).
   - Generalized `Form G` (`M=2..8` on `TP=1`, `M=1..8` on `TP=2`), `Form S` (`M=9..16`), and `Kernel B3` (`M=1..16`, `kLr=256/320`) to `template <..., bool F8>` using RDNA4 `v_wmma_f32_16x16x16_bf16` with `0 ULP` difference, cutting `80× hc_read_g_down` to `597.3 µs` (`7.47 µs/call`) and `80× hc_up_w` to `497.4 µs` (`6.22 µs/call`).
2. **DFlash2 Block-Diffusion Drafter AQL Chaining (`59.29% -> 99.12%` chained, `-223.9 µs/draft-step` = `-22.5%`):**
   - Added scalar-cache-safe `r4dchain` templates (`r4d_chain_flush_scalar()` at instruction 0) to `libr4d/r4d_gemm_mxfp4a8_gemv.hip` (`30× r4d_gemm_mxfp4a8_gemvw_kernel`: `305.5 -> 239.8 µs` + `-77.1 µs` barrier stalls eliminated) and registered `head_dim=128` attention/norm kernels in `kChained[]` (`-30.9 µs` barrier stalls eliminated), dropping Drafter wall-span from `996.2 -> 772.3 µs`.
3. **Unbroken `99.88%` Chained Trunk `PassTape` (`0` Tape Cuts, `7.55 ms` Wall-Span):**
   - Replaced `hipMemcpy2DAsync` (`aql_copy2d16`) in `gen_rad_cast` (`libgeneric/gen_model_bf16.hip`) with vectorized `uint4` `copy2d_vec16_kernel<r4dchain>`, chained `pool_kernel` (`libgeneric/gen_encoder_bf16.hip`) and `embed_lookup_q_kernel`, added `KW=8` K-parallel int8 GEMM + scalar-cache-safe `r4d_chain_wait()` (`libr4d/r4d_gemm_i8a8.hip`), and ported lock-free SIMD `avx_ngram`, batched async KV checkpoint copy, per-device `aql` `host_epoch`, and coalesced `PassTape` replay.
4. **Formal `23/23` Z3 & `radisa` Hardware Safety:**
   - Normalized explicit struct padding (`InX`, `HcaAttnMeta`, `MlaSparseMeta`), `__builtin_clear_padding` in `R4D_EMIT`/`GEN_EMIT`, `s_dcache_inv + s_wait_kmcnt(0)` before `karg+992` chain reads, and `s_wait_dscnt(0)` before `s_barrier` (`23/23` `radmath audit-libr4d` PROVED; `-383` Stock `radisa` errors eliminated).

---

## Optimal Configurations

- **`1× R9700` (`TP=1`, `32 GiB` VRAM, BF16 KV — `208.8 tok/s` Prod Median / `226.8 tok/s` Weighted):** [`configs/qwen4_35b_a3b_tp1_r9700.yaml`](configs/qwen4_35b_a3b_tp1_r9700.yaml)
- **`1× R9700` (`TP=1`, `32 GiB` VRAM, `i8` KV — `244.1 tok/s` Det Median / `8,936.5 tok/s` `4k` Prefill):** [`configs/qwen4_35b_a3b_tp1_r9700_i8kv.yaml`](configs/qwen4_35b_a3b_tp1_r9700_i8kv.yaml)
- **`2× R9700` (`TP=2`, `64 GiB` VRAM, `i8` KV + `ngram-placement: ram` — `308.8 tok/s` Prod Median / `327.2 tok/s` Weighted / `12,727 tok/s` `4k` Prefill):** [`configs/qwen4_35b_a3b_tp2_2x_r9700.yaml`](configs/qwen4_35b_a3b_tp2_2x_r9700.yaml)

> **Why `weight-prefetch: off` matters on Qwen4:** Because Qwen4 fits 100% in VRAM (`20.6 GiB` on `TP=1`, `11.3 GiB/card` on `TP=2` with `ngram-placement: ram`), turning off `weight-prefetch` eliminates `80× r4dchain_prefetch` launches per pass (`-513.9 µs/pass` = `6.87%` of trunk time saved!).

---

## `4× R9700` (`TP=4`): Hybrid-GDN & QSA Context Parallelism (Opt-In)

On `4× R9700` over PCIe 5.0 (no xGMI), standard `TP=4` issues `80` PCIe AllReduces per decode token (`2` per layer × `40` layers), which bottlenecks single-session decode relative to `TP=2`.

1. **Phase 1 — Hybrid TP-Prefill / Replicated-Decode GDN (`RADIANCE_GDN_REP_DECODE=<max_tok>`):**
   - **How it works:** All `30` Gated DeltaNet layers keep `TP=4` sharding during `RAD_PHASE_PREFILL` / `RAD_PHASE_MIXED` (preserving full `4×` prefill FLOPs) and switch dynamically to a **replicated decode path** (`RAD_SHARD_NONE`, `0` attention AllReduces) for `RAD_PHASE_DECODE` steps with `T <= max_tok` (covering single-token decode as well as MTP/DFlash2 verify steps).
   - **Automatic `hc_write_read` Fusion:** Eliminating the `30` GDN AllReduces automatically unlocks `HyperConn::write` + `HyperConn::read` fusion (`hc_write_read`) between `hc_mix` and `hc_ffn` on every GDN layer.
   - **Container-Compatible Dual Declaration & Eager State Sync:** Uses existing `.rad`/GGUF containers with no re-conversion. After any `TP=4` prefill/mixed step, active sequence slots in `kv_gdn_state` and `kv_gdn_conv` are synchronized across all ranks via `gdn_state_xfer` (`libref` + `libr4d/r4d_gdn_state_xfer.hip`) and `ar_gather_4rank`.
   - **Usage:**
     ```sh
     # Baseline TP=4:
     RADIANCE_GDN_REP_DECODE=0 build_gfx1201/bin/radiance ...
     # Hybrid-GDN (TP=4 prefill, replicated GDN decode for T <= 32):
     RADIANCE_GDN_REP_DECODE=32 build_gfx1201/bin/radiance ...
     ```
2. **Phase 2 — QSA Context Parallelism Foundation (`attn_cp_merge`):**
   - At `world=4` with `n_head_kv=2`, Radiance pairs ranks `(0, 1)` on KV head `0` and `(2, 3)` on KV head `1` (`arch/common/rad_arch.h`), duplicating `50%` of the KV cache.
   - Added the `attn_cp_merge` online-softmax FlashDecoding merge op (`libref/ref_attn.cpp`, `libr4d/r4d_attn_cp_merge.hip`, `abi/rad_op_schemas.h`) as the foundation for `TP=2 (Head) × CP=2 (Page)` QSA sharding to double effective KV-cache capacity on `4× R9700`.

---

## Build & Run (`gfx1201`)

```sh
cmake -S . -B build_gfx1201 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS='gfx1201'
ninja -C build_gfx1201

export RADIANCE_HOME=$PWD/build_gfx1201/radiance_home
# TP=2 (2x R9700):
build_gfx1201/bin/radiance --config configs/qwen4_35b_a3b_tp2_2x_r9700.yaml
# TP=1 (1x R9700):
build_gfx1201/bin/radiance --config configs/qwen4_35b_a3b_tp1_r9700.yaml
```
