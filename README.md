# RadianceQwen4 (RDNA4 `gfx1201` Superoptimized Fork)

Optimized fork of [Radiance 2.9.0](https://codeberg.org/StillDeadcode/radiance) (`acd9098`) for serving **Qwen4-35B-A3B (`qwen4-35b-a3b-iq4r-v4-df2.rad` / `qwen4-35b-a3b-iq4r-v4-incoai-df2.rad`, 40.5 GiB: hybrid Gated DeltaNet / GQA8 + 4-stream BF16 HyperConnections + 512 IQR-V4 routed experts + bundled DFlash2 block-diffusion drafter with 2-bit `u2` `draft_head`)** at **`TP=1` (`1× R9700`)** and **`TP=2` (`2× R9700`)** on **AMD RDNA4 (`gfx1201`, 32 GiB, `210 W` cap)**.

Synthesized, formally verified (`23/23` Z3 proofs in `radmath audit-libr4d`, `0` new `radisa` errors with `-383` Stock ISA errors eliminated, `0 ULP` byte-identity in `r4d_selftest`), and silicon-benchmarked with [`radmath`](https://github.com/Code000-211/radiance-rdna4-isa-suite).

---

## Measured Performance on `1×` & `2×` AMD Radeon AI PRO R9700 (`gfx1201`, `210 W`, `32k` Context)

All standalone benchmarks measured in isolated solo runs (`6×1024`-token Production sampling at `temperature=1.0, top_p=0.95, top_k=20`; `4×512`-token Deterministic greedy at `temperature=0`; `2k / 4k / 8k` Prefill):

| Metric | `TP=1` Stock | `TP=1` Optimal (`BF16` KV) | **`TP=1` Max (`i8` KV + RadixArk DF2)** | **`TP=1` Ultra (`i8` KV + `incoai` DF2)** | `TP=2` Stock | **`TP=2` Optimal (`i8` KV)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prefill `2,048`** (`tok/s`) | 8,532.5 | 8,294.9 | **10,322.6** (`+21.0%`) | **10,130.5** (BB **10,298.6**) | 11,763.8 | **11,812.2** (`+0.4%`) |
| **Prefill `4,096`** (`tok/s`) | 8,374.6 | 8,287.8 | **10,134.2** (QSA **10,345.7**) | **10,322.3** (`+23.3%`) | 12,018.4 | **12,727.0** (`+5.9%`) |
| **Prefill `8,192`** (`tok/s`) | 7,998.1 | 7,745.2 | **10,116.1** (`+26.5%`) | **10,206.3** (`+27.6%`) | 11,605.0 | **12,323.4** (`+6.2%`) |
| **Det Decode Median** (`temp=0`, `tok/s`) | 170.68 | 200.76 | **252.61** (`+48.0%`) | **235.99** (Peak **291.78**) | 289.53 | 283.44 |
| **Det Decode Weighted** (`temp=0`, `tok/s`) | 193.65 | 226.38 | **260.66** (`+34.6%`) | **249.15** (`+28.7%`) | 288.42 | **319.06** (`+10.6%`) |
| **Prod Decode Median** (`temp=1.0`, `tok/s`) | 157.79 | 208.77 | **233.84** (`+48.2%`) | **260.51** (`+65.1%`, Peak **295.3**) | 212.81 | **308.82** (`+45.1%`) |
| **Prod Decode Weighted** (`temp=1.0`, `tok/s`) | 174.21 | 226.75 | **231.69** (`+33.0%`) | **251.00** (`+44.1%`) | 229.60 | **327.18** (`+42.5%`) |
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

### 2. Prefill Scaling (`2k .. 64k`, Cold Prefix Cache) & Concurrency (`c = 1 .. 8`, `48/48` req OK/level)

| Prefill Target | Avg Prompt Tokens | Prefill Median (`tok/s`) | Prefill Peak (`tok/s`) | TTFT Median (`ms`) | | Concurrency | Aggregate (`tok/s`) | Per-Req Decode Median (`tok/s`) | TTFT Median (`ms`) |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **2,000** | 1,518 | **10,298.6** | **10,359.0** | 147.0 | | **`c = 1`** | **279.2** | **320.8** | 36.5 |
| **8,000** | 5,938 | **9,714.9** | **9,915.7** | 610.1 | | **`c = 2`** | **425.9** | **247.9** | 52.0 |
| **16,000** | 11,790 | **9,629.8** | **9,757.9** | 1,222.9 | | **`c = 4`** | **566.2** | **165.4** | 63.5 |
| **32,000** | 23,576 | **9,574.2** | **9,699.1** | 2,460.7 | | **`c = 8`** | **712.8** | **111.9** | 108.0 |
| **64,000** | 47,062 | **9,623.5** | **9,658.6** | 4,888.0 | | | | | |

### 3. Single-Stream Decode at `temperature = 1.0`: `TP=1` vs. `TP=2` (Auto Per-Request DFlash2 `q_temp` + Router `m.b_emap`)

Measured with [BetterBench](https://github.com/GGZ14/BetterBench) `--quick --decode` (`temperature=1.0`, `40` runs across `8` categories, **no** `RADIANCE_DFLASH_Q_TEMP` env override — each request's sampling temperature is automatically packed into `RadMtpCoupleDraw::mode` bits `8..31` for DFlash2):

| Category | `TP=1` Fixed `q_temp=0.6` (`tok/s`) | **`TP=1` Auto `q_temp`** (`tok/s` · `upd p50`) | **`TP=2` Auto `q_temp` + `m.b_emap`** (`tok/s` · `upd p50`) | `TP=2` vs. `TP=1` |
| :--- | ---: | ---: | ---: | ---: |
| **math** | 391.9 | **452.3** (`11.6 ms`) | **603.2** (`8.7 ms`) | `+33.4%` |
| **json** | 345.3 | **442.9** (`11.5 ms`) | **522.8** (`8.3 ms`) | `+18.0%` |
| **code** | 291.4 | **325.0** (`10.5 ms`) | **468.0** (`7.9 ms`) | `+44.0%` |
| **file_edit** | 305.4 | **330.8** (`10.9 ms`) | **420.9** (`7.9 ms`) | `+27.2%` |
| **reasoning** | 293.2 | **287.5** (`10.3 ms`) | **400.8** (`7.6 ms`) | `+39.4%` |
| **summarization** | 280.5 | **290.9** (`11.1 ms`) | **398.1** (`8.1 ms`) | `+36.9%` |
| **chat** | 202.8 | **246.3** (`10.1 ms`) | **315.7** (`7.6 ms`) | `+28.2%` |
| **prose** | 217.9 | **213.5** (`10.0 ms`) | **301.5** (`7.5 ms`) | `+41.2%` |
| **Combined (weighted)** | **289.1** | **315.6** (`+9.2%`, TTFT `37 ms`, p99 `13.3 ms`) | **426.1** (TTFT `28 ms`, p99 `9.8 ms`) | **`+35.0%`** |

### 4. `TP=2` Prefill Scaling (`2k .. 64k`) & Concurrency (`c = 1 .. 8`, `temp = 1.0`, `48/48` req OK/level)

With **P0.2** (TP2 precomputed `b_einv` inverse routing map), **P0.3** (`0-ULP` GDN `VS2/4` parity & `VS=1` TP2 default), and **P1.3** (last-layer KV-only intermediate prefill):

| Prefill Target | Avg Prompt Tokens | `TP=2` Prefill Median (`tok/s`) | `TP=2` TTFT p50 (`ms`) | | Concurrency | `TP=2` Aggregate (`tok/s`) | Per-Req Decode Median (`tok/s`) | TTFT p50 (`ms`) |
| ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **2,000** | 1,500 | **14,250.7** | 105.4 | | **`c = 1`** | **381.9** | **430.4** | 27.9 |
| **8,000** | 5,922 | **14,239.3** | 415.3 | | **`c = 2`** | **585.7** | **339.5** | 37.8 |
| **16,000** | 11,838 | **14,242.8** | 831.2 | | **`c = 4`** | **818.3** | **241.3** | 44.0 |
| **32,000** | 23,665 | **14,289.0** | 1,656.2 | | **`c = 8`** | **1,022.9** | **170.4** | 72.4 |
| **64,000** | 46,994 | **14,201.6** | 3,306.9 | | | | | |

---

## Kernel, AQL `PassTape` & Runtime Optimizations

1. **Lossless `0-ULP` BF16 WMMA HyperConnections, Tile-0 Injection (`68 -> 64` WGs) & Non-Temporal Prefill Combine (`libr4d/r4d_hc_bf16.hip`):**
   - Upstream Radiance 2.9.0 gated `Form G` (`hc_read_g_down_kernel` + `hc_up_w_kernel`), `Form S`, and `Kernel B3` on `f8 == true` (FP8 weights). Generalized all three to `template <..., bool F8>` using RDNA4 `v_wmma_f32_16x16x16_bf16` with `0 ULP` difference, eliminated unused `.plain.q8/.plain.s8` buffers on rotated HC reads (`plain=0`), folded the 4-row `injw` projection into Tile 0 of `hc_read_g_down_kernel` (`68 -> 64` WGs = 1 wave on 64-CU R9700), added non-temporal `uint4` loads/stores on `h` for prefill combine (`hc_write_body` `rows >= 256` + `hc_up_mix_wide_kernel`), and implemented opt-in `hc_read_gw_fused_kernel` (`RADIANCE_HC_GW_FUSE=1`).
2. **Specialized `TP=1` MoE, Inverse-Router, GDN `VS=2/4` Anchor-Replay & Direct PLE VRAM Gather:**
   - **Precomputed Router Inverse Map (`inv`) & Run-Map (`w.emap`):** Extended `router_gemm_topk_scatter_bf16` (`libr4d/r4d_moe.hip`, `libr4d/r4d_moe_sort.h`) and `router_topk_scatter_bf16` (`libgeneric/gen_router.hip`) to emit `inv` (`TP=1` and `TP=2`) + compact run-map `w.emap` (`TP=1`, `TP=2`, `TP=4`) directly during top-K routing, eliminating LDS slot-table scans and `r4d_ar_gather_inv_kernel` launches in TP2 `ar_gather_hc_write` (`r4d_ar_oneshot_2rank_exact.hip`, `-0.1 ms` `update p50` across 7/8 categories, `100%` chained).
   - **Last-Layer KV-Only Intermediate Prefill (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp`):** Intermediate prefill chunks (`n_out <= 0`) execute only `qsa.store` + `attn.store_kv` on the final attention layer when no downstream consumer reads the final residual (`+2.5–2.9%` at `64k` on both `TP=1` `9,860 tok/s` and `TP=2` `14,202 tok/s`, bit-exact 10k greedy parity).
   - **Fused Single-Rank Gather + 4-Stream HC Write (`libr4d/r4d_ar_entry.hip`):** Specialized `ar_gather_hc_write_1rank` for `inv=1` and `write_y=0`, with AQL-chain-aware block sizing (`NTHR=128` for `M <= 2`, `NTHR=256` for `M >= 3`).
   - **Cold-Cache-Tuned `TP=1` IQR/W4NL Dispatch & Tight Prefill Grid (`libr4d/r4d_moe_iqr.hip`):** Tuned `TP=1` `launch_form` (`down` `(1,4,1)` across `M=1..8`, `gate_up` `(1,4,1)` for `M=1..6` and `(4,2,1)` for `M=7..8`, `YFAST=2`) and tightened `pack_grid_cap` (`-35% to -44%` empty Gate/Up WGs).
   - **Direct PLE VRAM Gather (`arch/qwen4exp_fp8/rad_block_ple.h`):** When `rad_op_domain(c_, op_gather) == RAD_DOMAIN_DEVICE` (`--ngram-placement ram`/`vram`), `embed_lookup_q` writes directly into VRAM (`b_embd`), eliminating `copy2d_vec16_kernel` (`740 -> 739` chained trunk dispatches, `-21 MiB` PCIe round-trip/chunk).
   - **GDN `VS=2/4` FP32 Anchor-Replay (`libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`):** Added race-free shift-marker & bit-identical `NORM=3` epilogue for `VS=2/4` (`0 ULP` verified; default `VS=2` at `N*H <= 16`, `VS=1` at `N*H >= 32`, overridable via `RADIANCE_GDN_VS`).
3. **QSA Exact Remainder Windows, Causal Score Tile Skip & `64k+` `PassTape` Pointer Invariance (`arch/qwen4exp_fp8/`, `libr4d/r4d_qsa_score_bf16.hip`):**
   - Eliminated overlapping QSA tail windows in `rad_qsa.h`, added causal early-exit tile skipping (`wb0 >= (max_pos + 1) / ratio`) before query loads in `qsa_score_mx_kernel`, and pre-populated `PassTape`-invariant pinned window tables (`m.pipe_cu_h`) in `qwen4exp_fp8.cpp` for multi-chunk `64k+` prefills (`10,299 -> 9,624 tok/s` across `2k..64k`).
4. **DFlash2 Block-Diffusion Drafter Chaining (`99.12%` chained), Sliding-Window Prefill Cap, Greedy Host-Wait Bypass & `--replace-draft`:**
   - Added scalar-cache-safe `r4dchain` templates (`r4d_chain_flush_scalar()` at instruction 0) to `libr4d/r4d_gemm_mxfp4a8_gemv.hip` and `head_dim=128` kernels (`996.2 -> 772.3 µs/draft-step`), capped DFlash2 prefill context building to its `512`-token sliding window (`arch/common/rad_block_dflash2.h`), and bypassed `rad_event_sync(depth_ev_)` host stalls on greedy/uncoupled verify batches (`core/engine_draft.cpp`, `lawless=3`).
   - **Automatic Per-Request DFlash2 `q_temp` Coupling (`abi/rad_spechub.h`, `core/sched/mtp_couple_plan.h`, `plugin/spechub/spechub.hip`):** Packs each sampled request's `sp.temp` (as milli-temperature) into bits `8..31` of `RadMtpCoupleDraw::mode` with zero ABI size change (`RADIANCE_DFLASH_Q_TEMP` remains available as an explicit global override), boosting `temperature=1.0` BetterBench decode by `+9.2%` (`289.1 -> 315.6 tok/s` on `TP=1`, `426.1 tok/s` on `TP=2`).
   - Added `rad-convert --replace-draft` (`tools/rad_add_vision.cpp`, `tools/rad_convert.cpp`) to hot-swap upgraded DFlash2 safetensors drafters (such as [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) quantized with `fwht128` INT8) into an existing `.rad` container while **preserving the target container's 2-bit `u2` `dflash.draft_head.weight` verbatim**.
5. **Unbroken `100.0%` Chained Trunk `PassTape` (`740/740` Chained Dispatches) & Formal `23/23` Z3 / `radisa` Hardware Safety:**
   - Vectorized `copy2d_vec16_kernel<r4dchain>` in `gen_rad_cast`, gated PLE `embed_lookup_q_kernel` chaining on `grid.x <= 64`, normalized explicit struct padding + `__builtin_clear_padding` in `R4D_EMIT`/`GEN_EMIT`, and compiled hot RDNA4 kernels with [`Prism`](https://github.com/Code000-211/Prism) VOPD dual-issue + [`radisa`](https://github.com/Code000-211/radiance-rdna4-isa-suite) (`23/23` `radmath audit-libr4d` PROVED; `0` new ISA hazards).

---

## Optimal Configurations

- **`1× R9700` (`TP=1`, `32 GiB` VRAM, BF16 KV — `208.8 tok/s` Prod Median / `226.8 tok/s` Weighted):** [`configs/qwen4_35b_a3b_tp1_r9700.yaml`](configs/qwen4_35b_a3b_tp1_r9700.yaml)
- **`1× R9700` (`TP=1`, `32 GiB` VRAM, `i8` KV + `ngram-placement: ram` — `324.7 tok/s` BetterBench Weighted Median / `260.0 tok/s` Standalone Prod Median / `10,228 tok/s` Prefill):** [`configs/qwen4_35b_a3b_tp1_r9700_i8kv.yaml`](configs/qwen4_35b_a3b_tp1_r9700_i8kv.yaml)
- **`2× R9700` (`TP=2`, `64 GiB` VRAM, `i8` KV + `ngram-placement: ram` — `426.1 tok/s` BetterBench `temp=1.0` Weighted Median / `603.2 tok/s` Math / `12,727 tok/s` `4k` Prefill):** [`configs/qwen4_35b_a3b_tp2_2x_r9700.yaml`](configs/qwen4_35b_a3b_tp2_2x_r9700.yaml)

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

### Best `TP=2` Config (`2×` R9700 `64 GiB`, `i8` KV + `incoai` DFlash2)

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
    tp: 2
    max-model-len: 73728          # 32768..131072+ fits easily on 2x 32 GiB with i8 KV
    max-num-seqs: 8               # 1 for dedicated solo stream; 8 for concurrent serving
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
