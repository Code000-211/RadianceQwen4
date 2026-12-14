# RadianceQwen4 (RDNA4 `gfx1201` Superoptimized Fork)

Optimized fork of [Radiance 2.9.0](https://codeberg.org/StillDeadcode/radiance) (`acd9098`) for serving **Qwen4-35B-A3B (`qwen4-35b-a3b-iq4r-v4-df2.rad`, 40.5 GiB: hybrid Gated DeltaNet / GQA8 + 4-stream BF16 HyperConnections + 512 IQR-V4 routed experts + bundled DFlash2 block-diffusion drafter)** at **`TP=1` (`1× R9700`)** and **`TP=2` (`2× R9700`)** on **AMD RDNA4 (`gfx1201`, 32 GiB)**.

Synthesized, formally verified (`23/23` Z3 proofs in `radmath audit-libr4d`, `0` new `radisa` errors with `-383` Stock ISA errors eliminated, `0 ULP` byte-identity in `r4d_selftest`), and silicon-benchmarked with [`radmath`](https://github.com/Code000-211/radiance-rdna4-isa-suite).

---

## Measured Performance on `1×` & `2×` AMD Radeon AI PRO R9700 (`gfx1201`, `32k` Context, `all_vram`)

All benchmarks measured in isolated solo runs (`6×1024`-token Production sampling at `temperature=1.0, top_p=0.95, top_k=20`; `4×512`-token Deterministic greedy at `temperature=0`; `2k / 4k / 8k` Prefill):

| Metric | `TP=1` Stock | `TP=1` Code-Only | **`TP=1` Optimal (`BF16` KV)** | **`TP=1` Max (`i8` KV + Prism)** | `TP=2` Stock | `TP=2` Code-Only | **`TP=2` Optimal (`i8` KV)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prefill `2,048`** (`tok/s`) | 8,532.5 | 8,383.8 | 8,294.9 | **10,085.3** (`+18.2%`) | 11,763.8 | 11,641.0 | **11,812.2** (`+0.4%`) |
| **Prefill `4,096`** (`tok/s`) | 8,374.6 | 8,128.4 | 8,287.8 | **10,044.4** (`+19.9%`) | 12,018.4 | 11,751.8 | **12,727.0** (`+5.9%`) |
| **Prefill `8,192`** (`tok/s`) | 7,998.1 | 7,737.5 | 7,745.2 | **9,887.5** (`+23.6%`) | 11,605.0 | 11,261.1 | **12,323.4** (`+6.2%`) |
| **Det Decode Median** (`temp=0`, `tok/s`) | 170.68 | **203.55** (`+19.3%`) | **200.76** (`+17.6%`) | **244.10** (Peak **249.02**) | 289.53 | **298.27** (`+3.0%`) | 283.44 |
| **Det Decode Weighted** (`temp=0`, `tok/s`) | 193.65 | **229.71** (`+18.6%`) | **226.38** (`+16.9%`) | **225.58** (`+16.5%`) | 288.42 | **337.88** (`+17.2%`) | **319.06** (`+10.6%`) |
| **Prod Decode Median** (`temp=1.0`, `tok/s`) | 157.79 | **187.59** (`+18.9%`) | **208.77** (`+32.3%`) | **223.80** (Peak **303.50**) | 212.81 | **251.37** (`+18.1%`) | **308.82** (`+45.1%`) |
| **Prod Decode Weighted** (`temp=1.0`, `tok/s`) | 174.21 | **195.98** (`+12.5%`) | **226.75** (`+30.2%`) | **224.24** (`+28.7%`) | 229.60 | **273.62** (`+19.2%`) | **327.18** (`+42.5%`) |
| **DFlash2 Draft Acceptance** | 0.232 | 0.224 | **0.378** | **0.415** | 0.215 | 0.214 | **0.384** |

---

## Kernel, AQL `PassTape` & Runtime Optimizations

1. **Lossless `0-ULP` BF16 WMMA HyperConnections (`libr4d/r4d_hc_bf16.hip`, `-1,571 to -1,606 µs/pass` on `TP=2`):**
   - Upstream Radiance 2.9.0 gated `Form G` (`hc_read_g_down_kernel` + `hc_up_w_kernel`), `Form S`, and `Kernel B3` on `f8 == true` (FP8 weights). Because Qwen4 stores HyperConn projections (`W_down`, `W_up`) in **BF16**, multi-row verify steps fell back to `8×` redundant per-row scalar VALU weight streaming (`2,921.2 µs/pass` on `TP=2` = `32.4%` of trunk time; `3,476.0 µs/pass` on `TP=1`).
   - Generalized `Form G` (`M=2..8` on `TP=1`, `M=1..8` on `TP=2`), `Form S` (`M=9..16`), and `Kernel B3` (`M=1..16`, `kLr=256/320`) to `template <..., bool F8>` using RDNA4 `v_wmma_f32_16x16x16_bf16` with `0 ULP` difference, cutting `80× hc_read_g_down` to `597.3 µs` (`7.47 µs/call`) and `80× hc_up_w` to `497.4 µs` (`6.22 µs/call`).
2. **DFlash2 Block-Diffusion Drafter AQL Chaining (`59.29% -> 99.12%` chained, `-223.9 µs/draft-step` = `-22.5%`):**
   - Added scalar-cache-safe `r4dchain` templates (`r4d_chain_flush_scalar()` at instruction 0) to `libr4d/r4d_gemm_mxfp4a8_gemv.hip` (`30× r4d_gemm_mxfp4a8_gemvw_kernel`: `305.5 -> 239.8 µs` + `-77.1 µs` barrier stalls eliminated) and registered `head_dim=128` attention/norm kernels in `kChained[]` (`-30.9 µs` barrier stalls eliminated), dropping Drafter wall-span from `996.2 -> 772.3 µs`.
3. **Unbroken `100.0%` Chained Trunk `PassTape` (`740/740` Chained Dispatches, `0` Tape Cuts) & Fused `TP=1` `ar_gather_hc_write_1rank`:**
   - Added single-rank `ar_gather_hc_write_1rank` (`libr4d/r4d_ar_entry.hip`, `0` spills, `86` VGPRs) folding `moe_gather` (`TOPK=8` `uint4`) and 4-stream `hc_write` into one chained kernel at `M <= 64`, cutting `40` dispatches/pass (`3.50 µs/call` vs. `7.21 µs/call` unfused = `2.06×` faster) while keeping wide prefill chunks L0-cache-friendly (`>10,085 tok/s`).
   - Replaced `hipMemcpy2DAsync` (`aql_copy2d16`) in `gen_rad_cast` (`libgeneric/gen_model_bf16.hip`) with vectorized `uint4` `copy2d_vec16_kernel<r4dchain>`, gated PLE `embed_lookup_q_kernel` chaining on `grid.x <= 64` (eliminating the final unchained barrier break at `M = T * heads = 128` for **`100.0%` AQL chaining**), and integrated zero-spill IQR/MoE, h256 GQA6, GDN, QSA, `uint4` `hc_enter`/`hc_write`/`moe_gather8`, and `kGroupM=4` prefill tiles together with [`Prism`](https://github.com/Code000-211/Prism) (`>655k` VOPD dual-issue pairs + OR-Tools CP-SAT `mod-4` VGPR bank recoloring + `egglog` EqSat + Z3 partial FIFO waits).
4. **Formal `23/23` Z3 & `radisa` Hardware Safety:**
   - Normalized explicit struct padding (`InX`, `HcaAttnMeta`, `MlaSparseMeta`), `__builtin_clear_padding` in `R4D_EMIT`/`GEN_EMIT`, `s_dcache_inv + s_wait_kmcnt(0)` before `karg+992` chain reads, and `s_wait_dscnt(0)` before `s_barrier` (`23/23` `radmath audit-libr4d` PROVED; `-383` Stock `radisa` errors eliminated).

---

## Optimal Configurations

- **`1× R9700` (`TP=1`, `32 GiB` VRAM, BF16 KV — `208.8 tok/s` Prod Median / `226.8 tok/s` Weighted):** [`configs/qwen4_35b_a3b_tp1_r9700.yaml`](configs/qwen4_35b_a3b_tp1_r9700.yaml)
- **`1× R9700` (`TP=1`, `32 GiB` VRAM, `i8` KV + `ngram-placement: ram` — `10,085 tok/s` `2k` & `10,044 tok/s` `4k` Prefill / `223.8 tok/s` Prod Median / `303.5 tok/s` Peak):** [`configs/qwen4_35b_a3b_tp1_r9700_i8kv.yaml`](configs/qwen4_35b_a3b_tp1_r9700_i8kv.yaml)
- **`2× R9700` (`TP=2`, `64 GiB` VRAM, `i8` KV + `ngram-placement: ram` — `308.8 tok/s` Prod Median / `327.2 tok/s` Weighted / `12,727 tok/s` `4k` Prefill):** [`configs/qwen4_35b_a3b_tp2_2x_r9700.yaml`](configs/qwen4_35b_a3b_tp2_2x_r9700.yaml)

> **Why `weight-prefetch: off` matters on Qwen4:** Because Qwen4 fits 100% in VRAM (`20.6 GiB` on `TP=1`, `11.3 GiB/card` on `TP=2` with `ngram-placement: ram`), turning off `weight-prefetch` eliminates `80× r4dchain_prefetch` launches per pass (`-513.9 µs/pass` = `6.87%` of trunk time saved!).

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
