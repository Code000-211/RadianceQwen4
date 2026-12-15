# RadianceQwen4 (RDNA4 `gfx1201` Superoptimized Fork)

Optimized fork of [Radiance 2.9.0](https://codeberg.org/StillDeadcode/radiance) (`acd9098`) for serving **Qwen4-35B-A3B (`qwen4-35b-a3b-iq4r-v4-df2.rad` / `qwen4-35b-a3b-iq4r-v4-incoai-df2.rad`, 40.5 GiB: hybrid Gated DeltaNet / GQA8 + 4-stream BF16 HyperConnections + 512 IQR-V4 routed experts + bundled DFlash2 block-diffusion drafter with 2-bit `u2` `draft_head`)** at **`TP=1` (`1× R9700`)** and **`TP=2` (`2× R9700`)** on **AMD RDNA4 (`gfx1201`, 32 GiB, `210 W` cap)**.

Synthesized, formally verified (`23/23` Z3 proofs in `radmath audit-libr4d`, `0` new `radisa` errors with `-383` Stock ISA errors eliminated, `0 ULP` byte-identity in `r4d_selftest`), and silicon-benchmarked with [`radmath`](https://github.com/Code000-211/radiance-rdna4-isa-suite).

---

## Measured Performance on `1×` & `2×` AMD Radeon AI PRO R9700 (`gfx1201`, `210 W`, `32k` Context)

All standalone benchmarks measured in isolated solo runs (`6×1024`-token Production sampling at `temperature=1.0, top_p=0.95, top_k=20`; `4×512`-token Deterministic greedy at `temperature=0`; `2k / 4k / 8k` Prefill):

| Metric | `TP=1` Stock | `TP=1` Optimal (`BF16` KV) | **`TP=1` Max (`i8` KV + RadixArk DF2)** | **`TP=1` Ultra (`i8` KV + `incoai` DF2)** | `TP=2` Stock | **`TP=2` Optimal (`i8` KV)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prefill `2,048`** (`tok/s`) | 8,532.5 | 8,294.9 | **10,322.6** (`+21.0%`) | **10,227.6** (Peak **10,418.6**) | 11,763.8 | **11,812.2** (`+0.4%`) |
| **Prefill `4,096`** (`tok/s`) | 8,374.6 | 8,287.8 | **10,134.2** (QSA **10,345.7**) | **10,092.8** (`+20.5%`) | 12,018.4 | **12,727.0** (`+5.9%`) |
| **Prefill `8,192`** (`tok/s`) | 7,998.1 | 7,745.2 | **10,116.1** (`+26.5%`) | **9,941.5** (`+24.3%`) | 11,605.0 | **12,323.4** (`+6.2%`) |
| **Det Decode Median** (`temp=0`, `tok/s`) | 170.68 | 200.76 | **252.61** (`+48.0%`) | **247.28** (`+44.9%`) | 289.53 | 283.44 |
| **Det Decode Weighted** (`temp=0`, `tok/s`) | 193.65 | 226.38 | **260.66** (`+34.6%`) | **247.22** (`+27.7%`) | 288.42 | **319.06** (`+10.6%`) |
| **Prod Decode Median** (`temp=1.0`, `tok/s`) | 157.79 | 208.77 | **233.84** (`+48.2%`) | **260.02** (`+64.8%`) | 212.81 | **308.82** (`+45.1%`) |
| **Prod Decode Weighted** (`temp=1.0`, `tok/s`) | 174.21 | 226.75 | **231.69** (`+33.0%`) | **250.67** (`+43.9%`) | 229.60 | **327.18** (`+42.5%`) |
| **DFlash2 Draft Acceptance** | 0.232 | 0.378 | **0.469** (`0.546` greedy) | **0.423** (`0.511` greedy) | 0.215 | **0.384** |

---

## BetterBench (`26.12.1.1`) on `1×` R9700 (`TP=1`, `210 W`, `i8` KV + `incoai` DFlash2, `73.7k` Context)

End-to-end [BetterBench](https://github.com/GGZ14/BetterBench) (`--quick`, `temperature=0.7, top_p=0.95, top_k=20`, cold prefix cache on prefill `2k..64k`, `48` requests/level on concurrency `1..8`):

### 1. Single-Stream Decode (`batch = 1`, `40` runs across `8` categories)
- **BetterBench Weighted Combined Median:** **`324.67 tok/s`** (`+7.7%` vs. `301.35 tok/s` pre-MoE/incoai baseline; Weighted Mean **`314.17 tok/s`**, TTFT p50 **`36.7 ms`**)

| Category | Decode Median (`tok/s`) | Decode Mean (`tok/s`) | Tokens / Update | vs. Previous `TP=1` Prism Baseline |
| :--- | ---: | ---: | ---: | ---: |
| **math** | **430.65** | **447.17** | 5.26 | `+14.3%` |
| **json** | **397.85** | **405.47** | 4.69 | `+4.6%` |
| **code** | **381.94** | **352.67** | 4.11 | `+17.5%` |
| **file_edit** | **331.14** | **320.13** | 3.69 | `+5.6%` |
| **summarization** | **308.40** | **306.74** | 3.43 | `-0.5%` |
| **reasoning** | **272.31** | **267.51** | 2.98 | `+1.6%` (`+6.0%` mean) |
| **chat** | **260.16** | **243.58** | 2.64 | `+24.2%` |
| **prose** | **213.32** | **209.08** | 2.24 | `+3.8%` |
| **All 40 Runs (Unweighted)** | **318.87** | **319.04** | **3.63** | **`+7.1%`** |

### 2. Prefill Scaling (`2k .. 64k`, Cold Prefix Cache) & Concurrency (`c = 1 .. 8`, `48` req/level)

| Prefill Target | Avg Prompt Tokens | Prefill Median (`tok/s`) | Prefill Peak (`tok/s`) | TTFT Median (`ms`) | | Concurrency | Aggregate (`tok/s`) | Per-Req Decode Median (`tok/s`) | TTFT Median (`ms`) |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **2,000** | 1,526 | **10,227.6** | **10,418.6** | 149.6 | | **`c = 1`** | **282.93** | **300.30** | 36.7 |
| **8,000** | 5,944 | **9,605.0** | **9,746.9** | 617.0 | | **`c = 2`** | **427.19** | **250.20** | 51.7 |
| **16,000** | 11,792 | **9,575.8** | **9,710.1** | 1,230.4 | | **`c = 4`** | **561.14** | **167.66** | 63.2 |
| **32,000** | 23,597 | **9,608.7** | **9,650.5** | 2,457.9 | | **`c = 8`** | **725.54** | **117.12** | 106.9 |
| **64,000** | 47,067 | **9,562.3** | **9,581.0** | 4,924.9 | | | | | |

---

## Kernel, AQL `PassTape` & Runtime Optimizations

1. **Lossless `0-ULP` BF16 WMMA HyperConnections (`libr4d/r4d_hc_bf16.hip`, `-1,571 to -1,606 µs/pass` on `TP=2`):**
   - Upstream Radiance 2.9.0 gated `Form G` (`hc_read_g_down_kernel` + `hc_up_w_kernel`), `Form S`, and `Kernel B3` on `f8 == true` (FP8 weights). Because Qwen4 stores HyperConn projections (`W_down`, `W_up`) in **BF16**, multi-row verify steps fell back to `8×` redundant per-row scalar VALU weight streaming (`2,921.2 µs/pass` on `TP=2` = `32.4%` of trunk time; `3,476.0 µs/pass` on `TP=1`).
   - Generalized `Form G` (`M=2..8` on `TP=1`, `M=1..8` on `TP=2`), `Form S` (`M=9..16`), and `Kernel B3` (`M=1..16`, `kLr=256/320`) to `template <..., bool F8>` using RDNA4 `v_wmma_f32_16x16x16_bf16` with `0 ULP` difference, and eliminated unused `.plain.q8/.plain.s8` allocations/quantization on rotated HC reads (`plain=0`), cutting `80× hc_read_g_down` to `597.3 µs` (`7.47 µs/call`) and `80× hc_up_w` to `497.4 µs` (`6.22 µs/call`).
2. **Specialized `TP=1` MoE, Inverse-Router & Fused `ar_gather_hc_write_1rank` (`-1,757.7 µs/pass` = `-16.2%` at `M=4`, `10,862.2 -> 9,104.5 µs`):**
   - **Precomputed Router Inverse Map (`inv`):** Extended `router_gemm_topk_scatter_bf16` (`libr4d/r4d_moe.hip`, `libr4d/r4d_moe_sort.h`) and `router_topk_scatter_bf16` (`libgeneric/gen_router.hip`, zero-spill `#pragma unroll` `sort_place`) to emit `inv[tok * K + slot] = sorted_pos` directly during top-K routing.
   - **Fused Single-Rank Gather + 4-Stream HC Write (`libr4d/r4d_ar_entry.hip`):** Specialized `ar_gather_hc_write_1rank` for `inv=1` (eliminating per-WG `sorted[]` scans) and `write_y=0` (skipping dead `y` stores when the next HC read consumes the 4-stream state), with AQL-chain-aware block sizing (`NTHR=128` for `M <= 2`, `NTHR=256` for `M >= 3` to avoid `r4d_chain_done()` atomic contention).
   - **Cold-Cache-Tuned `TP=1` IQR/W4NL Dispatch & Tight Prefill Grid (`libr4d/r4d_moe_iqr.hip`):** Tuned `TP=1` `launch_form` via `256 MiB`-flushed silicon sweeps (`down 2048×512` switched to `(KW=1, RTB=4, TPW=1)` across `M=1..8`, saving `-6.1 to -7.4 µs/layer` = `-244 to -296 µs/pass`; `gate_up 1024×2048` set to `(1,4,1)` for `M=1..6` and `(4,2,1)` for `M=7..8`; `YFAST=2` run-map enabled across decode widths) and tightened `pack_grid_cap` on prefill (`-35% to -44%` empty Gate/Up workgroups eliminated).
3. **QSA Exact Remainder Windows, Causal Score Bounds & `64k+` `PassTape` Pointer Invariance (`arch/qwen4exp_fp8/`):**
   - Eliminated overlapping QSA tail windows in `rad_qsa.h` (sizing the final prefill window to exact `rem` rows instead of re-scoring up to `2,047` already-processed queries) and added causal column bounds to `qsa_score` + `PassTape`-invariant pre-populated pinned window tables (`m.pipe_cu_h`) in `qwen4exp_fp8.cpp` for multi-chunk `64k+` prefills.
4. **DFlash2 Block-Diffusion Drafter Chaining (`99.12%` chained), Sliding-Window Prefill Cap, Greedy Host-Wait Bypass & `--replace-draft`:**
   - Added scalar-cache-safe `r4dchain` templates (`r4d_chain_flush_scalar()` at instruction 0) to `libr4d/r4d_gemm_mxfp4a8_gemv.hip` and `head_dim=128` kernels (`996.2 -> 772.3 µs/draft-step`), capped DFlash2 prefill context building to its `512`-token sliding window (`arch/common/rad_block_dflash2.h`), and bypassed `rad_event_sync(depth_ev_)` host stalls on greedy/uncoupled verify batches (`core/engine_draft.cpp`, `lawless=3`).
   - Added `rad-convert --replace-draft` (`tools/rad_add_vision.cpp`, `tools/rad_convert.cpp`) to hot-swap upgraded DFlash2 safetensors drafters (such as [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) quantized with `fwht128` INT8) into an existing `.rad` container while **preserving the target container's 2-bit `u2` `dflash.draft_head.weight` verbatim**.
5. **Unbroken `100.0%` Chained Trunk `PassTape` (`740/740` Chained Dispatches) & Formal `23/23` Z3 / `radisa` Hardware Safety:**
   - Vectorized `copy2d_vec16_kernel<r4dchain>` in `gen_rad_cast`, gated PLE `embed_lookup_q_kernel` chaining on `grid.x <= 64`, normalized explicit struct padding + `__builtin_clear_padding` in `R4D_EMIT`/`GEN_EMIT`, and compiled hot RDNA4 kernels with [`Prism`](https://github.com/Code000-211/Prism) VOPD dual-issue + [`radisa`](https://github.com/Code000-211/radiance-rdna4-isa-suite) (`23/23` `radmath audit-libr4d` PROVED; `0` new ISA hazards).

---

## Optimal Configurations

- **`1× R9700` (`TP=1`, `32 GiB` VRAM, BF16 KV — `208.8 tok/s` Prod Median / `226.8 tok/s` Weighted):** [`configs/qwen4_35b_a3b_tp1_r9700.yaml`](configs/qwen4_35b_a3b_tp1_r9700.yaml)
- **`1× R9700` (`TP=1`, `32 GiB` VRAM, `i8` KV + `ngram-placement: ram` — `324.7 tok/s` BetterBench Weighted Median / `260.0 tok/s` Standalone Prod Median / `10,228 tok/s` Prefill):** [`configs/qwen4_35b_a3b_tp1_r9700_i8kv.yaml`](configs/qwen4_35b_a3b_tp1_r9700_i8kv.yaml)
- **`2× R9700` (`TP=2`, `64 GiB` VRAM, `i8` KV + `ngram-placement: ram` — `308.8 tok/s` Prod Median / `327.2 tok/s` Weighted / `12,727 tok/s` `4k` Prefill):** [`configs/qwen4_35b_a3b_tp2_2x_r9700.yaml`](configs/qwen4_35b_a3b_tp2_2x_r9700.yaml)

### Best `TP=1` Config (`1×` R9700 `32 GiB`, `i8` KV + `incoai` DFlash2)

```yaml
server:
  host: 127.0.0.1
  port: 8000
  kernels: libr4d,libavx,libgeneric,spechub
cards: all
memory:
  gpu-headroom-mib: 512
models:
  qwen4-35b-a3b-iq4r:
    # Built via `rad-convert --replace-draft` (or use `qwen4-35b-a3b-iq4r-v4-df2.rad`).
    model: /path/to/qwen4-35b-a3b-iq4r-v4-incoai-df2.rad
    tp: 1
    max-model-len: 73728          # 32768 for minimal RAM; 73728 fits easily on 32 GiB with i8 KV
    max-num-seqs: 8               # 1 for dedicated solo stream; 8 for concurrent serving (up to 725 tok/s agg)
    mm-max-patches: 0
    embedding-placement: vram
    ngram-placement: ram
    max-num-batched-tokens: 8192
    checkpoint-interval: 2048
    prefill-span: 4
    prefill-span-pass: step
    prefill-span-first: on
    prefill-tail-snapshot: off
    kv-cache-dtype: i8
    weight-prefetch: off
    draft-coupling: on
    draft-verify: traversal
    draft-depth: adaptive
    draft-depth-stop: 0.55
    draft-hybrid: on
```

> **Why `weight-prefetch: off` matters on Qwen4:** Because Qwen4 fits 100% in VRAM (`20.6 GiB` on `TP=1`, `11.3 GiB/card` on `TP=2` with `ngram-placement: ram`), turning off `weight-prefetch` eliminates `80× r4dchain_prefetch` launches per pass (`-513.9 µs/pass` = `6.87%` of trunk time saved!).

---

## Build, Upgrade Drafter & Run (`gfx1201`)

```sh
cmake -S . -B build_gfx1201 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS='gfx1201'
ninja -C build_gfx1201

export RADIANCE_HOME=$PWD/build_gfx1201/radiance_home

# Optional: Swap incoai/Qwen4-35B-A3B-DFlash2 into base .rad while preserving the 2-bit u2 draft_head:
build_gfx1201/bin/rad-convert --replace-draft \
  --base /path/to/qwen4-35b-a3b-iq4r-v4-df2.rad \
  --draft /path/to/Qwen4-35B-A3B-DFlash2 \
  --quant i8 --hadamard-block 128 \
  -o /path/to/qwen4-35b-a3b-iq4r-v4-incoai-df2.rad

# TP=1 (1x R9700, INT8 KV):
build_gfx1201/bin/radiance --config configs/qwen4_35b_a3b_tp1_r9700_i8kv.yaml
# TP=2 (2x R9700, INT8 KV):
build_gfx1201/bin/radiance --config configs/qwen4_35b_a3b_tp2_2x_r9700.yaml
```
