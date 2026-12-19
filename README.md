# RTX4090-INFRA-PATCH

Custom dual NVIDIA GeForce RTX 4090 (`sm_89` / Ada Lovelace) CUDA build, server scheduling, backend sampling, and host-tuning stack for `ggml-org/llama.cpp` — engineered for lossless, stock-clock (`OC 0`), 24/7 **200K-context** inference of `Qwen4-35B-A3B` (`UD-Q8_K_XL-OPT` + `DFlash2-Q8_0` speculative decoding + DDR5-resident Engram + `ffmpeg` WebP multimodal decoding).

> Sister / successor repository to [`LeXwDeX/7900XTX-INFRA-PATCH`](https://github.com/LeXwDeX/7900XTX-INFRA-PATCH) (`f5f5049`). It retains the exact 01–12 patch base (RDNA3-specific `#ifdef GGML_USE_HIP` / `GGML_CUDA_CC_IS_RDNA3_0` guards stay inactive on CUDA, while all backend-agnostic graph fusions, QSA sparse `kv_rows`, dual-scheduler graph reuse, and `DFlash2` hooks remain active on `sm_89`), adds the CUDA 13.0 `__shfl_up_sync` fix (`Patch 13`), unified-KV admission & two-tier anti-starvation (`Patch 14 / 14b`), dynamic GPU backend sampling under `--reasoning-budget` & lazy tool grammars (`Patch 15 / 15b`), a 4K/128K-aligned `O_DIRECT` NVMe L3 hierarchical prompt cache with E-core async spilling, dual-tier anti-pollution, hardware SSE4.2 `CRC32C`, and restart persistence (`Patch 16`), and the **Ada Lovelace (`sm_89`) native CUDA kernel + DFlash2 fusion stack (`Patches 17–26`)** — bringing full-precision (`Q8_0` target LM head, `q8_0` KV) single-stream decode step latency down to **`9.98–10.57 ms/step`** (sub-10 ms/step in production!) with bit-identical outputs across all 18 deterministic/seeded benchmark tiers, plus sanitized host-tuning, thermal-guard, `gpu-unlock`, `ffmpeg` WebP decoding, and `systemd` deployment templates.

On a no-P2P dual RTX 4090 host (`sm_89`, PCIe Gen4 `x16 + x4`, `NODE` topology, CUDA `13.0`, driver `620.73.04` open, `gpu-unlock 1.1.1`, **stock `450W / Core +0 / Mem +0`**, serial layer split `-sm layer -ts 48,52`, `n_ctx=204800`, `-np 3 --kv-unified`, `q8_0` KV, stacked `draft-dflash2,ngram-mod` with `--spec-draft-n-max 3` and `ngram-mod 24/4/7`, `--reasoning-budget 30720`, `-bs`), the full `01–26` stack + `dhead148k-q40` lossless speculative draft head reaches **`352.5–362.5 tok/s`** (`10.16–10.19 ms/step`) on `T0_CODE`, **`337.0–346.5 tok/s`** (`10.05–10.31 ms/step`) on `T1_TOOLS`, **`181.9–201.9 tok/s`** (**`9.98–10.04 ms/step`**) on `T1_PROSE`, **`218.5 tok/s`** across 24 real `20K`-context coding & Chinese chat turns (`+11.6%` over `01–16`), **`309.9–327.1 tok/s`** aggregate on `2WAY_MIX`, **`72K / 144K`** needle recall (`PASS`), with **`bs_warn = 0`**, **`719–845 / 1,097–1,247 MiB`** steady hot free VRAM headroom per card, `VmSwap = 0 kB`, and `0` Xid/OOM errors.

---

## Upstream Base

- Repository: `ggml-org/llama.cpp` (`1.1.1-dev`, `LLM_ARCH_QWEN4EXP`)
- Base commit: `a4e5552dbbb8128d5a3335b7dafba40a45a24eac` (shared with [`LeXwDeX/7900XTX-INFRA-PATCH`](https://github.com/LeXwDeX/7900XTX-INFRA-PATCH))
- Tested reference host & toolchain:
  - OS / Kernel: Ubuntu `24.04.5 LTS`, Linux `6.8.0-151-generic`
  - CPU: Intel Core Ultra 7 270K Plus (24 physical cores: `cpu0–7` P-cores pinned to `llama-server` & GPU IRQs, `cpu8–23` E-cores kept free for builds/tooling)
  - RAM: `2 × 32 GB` DDR5-6000 (non-ECC, `~62 GiB` usable), `8 GiB` swap (`vm.swappiness = 1`)
  - GPUs: `2 ×` NVIDIA GeForce RTX 4090 24 GiB (`AD102`, PCIe Gen4 `x16` + chipset Gen4 `x4`, `nvidia-smi topo -m` = `NODE`, no NVLink/P2P, `ECC Disabled`, `450W` cap per card on a `1200W` PSU)
  - Driver / CUDA: `nvidia-driver-620-open` `620.73.04`, `cuda-minimal-build-13-0` `13.0.3-1`, `libcublas-dev-13-0` `13.1.1.3-1`, `libnccl2/dev` `2.28.9-1+cuda13.0`, `gpu-unlock-dkms` / `gpu-unlock-firmware` `1.1.1`
  - Build tools: `ninja-build`, `ccache`, `mold`
  - Multimodal helper: `ffmpeg` `7:6.1.1-3ubuntu5` (for `mtmd` WebP decoding via `ffprobe`/`ffmpeg`)

---

## Performance Summary (Dual RTX 4090, `OC 0`, `200K` `-np 3 --kv-unified`, `q8_0` KV)

### 1. Live Production Steady State (1h42m, 283 Requests, `ev_tok >= 30`, Zero Synthetic Probes)

| Concurrency | Samples | Decode `p50` (`p90`) | Step Time `p50` | Delta vs Pre-Patch 15/15b |
|---|---:|---:|---:|---:|
| **`c=1`** | `241` | **`215.9 tok/s`** (`240.3`) | **`12.34 ms`** | **`+19.3%`** `tok/s` / **`-25.3%`** step time |
| **`c=2`** | `42` | **`168.2 tok/s`** (`196.3`) | **`16.88 ms`** | **`+37.0%`** `tok/s` / **`-32.7%`** step time |

- `bs_warn = 0 / 283` (100% of live requests kept GPU backend sampling active via Patch 15/15b).
- Pre-Patch 15/15b live baselines: `c=1` `181.0 tok/s` (`16.51 ms/step`), `c=2` `122.8 tok/s` (`25.10 ms/step`).

### 2. Full Stack Benchmarks: Patches `17`–`26` (`sm_89` Native Kernels + `DFlash2` Fusion + `dhead148k-q40`)

Measured on `qwen4-llama.service` (`OC 0` `450W/+0/+0`, `200K` `-np 3 --kv-unified`, `q8_0` KV, `-bs`, client pinned to E-cores `8–23` so it never contends with `llama-server` on P-cores `0–7`), comparing pre-`17–26` (`Patches 01–16`) vs `Patches 01–26`:

| Case (512 tok, 2 runs) | Pre-`17–26` `step_ms` (`dec t/s`) | **`Patches 01–26` `step_ms` (`dec t/s`)** | Step Delta | Output Verification |
|---|---:|---:|---:|---|
| **`T0_CODE`** (`temp=0`) | `11.75 / 11.96` (`314.3 / 373.8`) | **`10.16 / 10.19`** (`352.5 / 362.5`) | **`-1.59 / -1.77 ms`** | Bit-identical SHA vs `01–22` |
| **`T0_CODE_THINK`** (`temp=0`) | `11.51 / 11.88` (`295.7 / 292.4`) | **`10.03 / 10.25`** (`328.5 / 347.6`) | **`-1.48 / -1.63 ms`** | Bit-identical SHA |
| **`T1_CODE_NORB`** (`temp=1, seed=42`) | `11.55 / 11.55` | **`9.99 / 10.18`** (`289.8 / 329.4`) | **`-1.56 / -1.37 ms`** | Bit-identical SHA (`<10 ms`!) |
| **`T1_CODE_NT`** (`temp=1, seed=42`) | `11.61 / 11.67` | **`10.01 / 10.05`** (`327.1 / 316.8`) | **`-1.60 / -1.62 ms`** | Bit-identical SHA |
| **`T1_CODE_NT_NORB`** | `11.70 / 11.72` | **`10.03 / 10.16`** (`323.4 / 343.7`) | **`-1.67 / -1.56 ms`** | Bit-identical SHA |
| **`T1_TOOLS`** (`tool_choice=auto`) | `11.73 / 11.65` (`291.9 / 286.2`) | **`10.05 / 10.31`** (`346.5 / 337.0`) | **`-1.68 / -1.34 ms`** | Bit-identical SHA, `bs_warn=[]` |
| **`T1_EDIT_NT`** | `11.91 / 11.97` (`275.8 / 276.7`) | **`10.44 / 10.57`** (`310.7 / 317.2`) | **`-1.47 / -1.40 ms`** | Bit-identical SHA |
| **`T1_PROSE`** (CN prose, `temp=1`) | `11.32 / 11.49` (`171.0 / 166.8`) | **`10.04 / 9.98`** (`201.9 / 181.9`) | **`-1.28 / -1.51 ms`** | Bit-identical SHA (`<10 ms`!) |

Additional functional, concurrent, and long-context verification on `Patches 01–26`:

| Probe | Result | Notes |
|---|---|---|
| **`2WAY_MIX_WARM`** (`2 × 256` tok) | **`327.1 tok/s` agg** (`wall=1.565s`) | `s0=193.7`, `s1=228.9` (vs `275–284 tok/s` on `01–22`, **`+15–19%`** from Patches `24–26` `B=8` fusion + `Q8_1` cache) |
| **`3WAY_MIX_WARM`** (`3 × 256` tok) | **`314.7–319.1 tok/s` agg** (`wall=2.44s`) | Isolated/clean idle; `285.2 tok/s` under concurrent traffic |
| **`67K` Long Context Needle** (`57,263` tok) | **`PASS`** (`pp=12,083`, **`dec=206.4 tok/s`**) | Exact needle recall |
| **`130K` Long Context Needle** (`114,464` tok) | **`PASS`** (`pp=11,649`, **`dec=243.2 tok/s`**) | Exact needle recall |
| **Multimodal (`verify-webp.py`)** | **`PASS`** (`VP8 0.33s`, `VP8L 0.28s`) | Exact color recognition on lossy + lossless WebP |
| **Multi-Agent RAM Cache (`6 × 48K`)** | `0.62s` avg restore | `288K` total `> 204.8K` GPU pool; `6/6` cache hit (`48,067` tok), `0` evictions |
| **24-Turn `20K` Agent + ZH Chat (`temp=1.0`)** | **`218.5 tok/s`** (`10.97 ms/step`) | `dhead148k-q40` (`14/24 >= 210 tok/s`, ZH story `205.3 tok/s`) vs `01–16` `orig 248K Q8_0` `195.8 tok/s` (`12.42 ms/step`, **`+11.6%`**) |

### 3. Steady-State VRAM Telemetry (`200K`, `-ub 2048`, `433 MiB` driver reserved/card)

- **Cold startup idle**: `GPU 0` `23,106 / 24,564 MiB` (`1,027 MiB` free), `GPU 1` `22,550 / 24,564 MiB` (`1,583 MiB` free).
- **Hot steady state (`Patches 01–26` + `dhead148k-q40`, after CUDA Graph expansion & 130K–144K prefill)**: `GPU 0` `23,288–23,414 / 24,564 MiB` (**`719–845 MiB` free**), `GPU 1` `22,886–23,036 / 24,564 MiB` (**`1,097–1,247 MiB` free**), `VmSwap = 0 kB`, `0` Xid/OOM errors.
- Recommended 24/7 safety floor: keep `GPU 0` hot free VRAM `>= 500 MiB`.

---

## What's Inside

### Architecture Overview

```text
Clients (OpenAI / Responses / Anthropic)
  │ HTTP :8080 (bind 127.0.0.1 by default; use trusted LAN or auth proxy for 0.0.0.0)
  ▼
llama-server (P-cores 0-7, -t 8 -tb 8, -bs)
  ├── Text: -sm layer -ts 48,52
  │     ├── GPU 0 RTX 4090 (Gen4 x16, IRQ 0-3)
  │     ├── GPU 1 RTX 4090 (Gen4 x4,  IRQ 4-7, + DFlash2-Q8_0)
  │     ├── DDR5-6000 (token_embd default CPU + Engram Q8 ~20.27 GiB + L2 28 GiB --cache-ram [4 GiB small cap])
  │     └── NVMe L3 HiCache (64 GiB 4K/128K-aligned O_DIRECT ring arena, E-core 8-23 async spill, CRC32C)
  └── Vision: --mmproj mmproj-F16.gguf --no-mmproj-offload (CPU)
        └── mtmd_helper_bitmap_init_impl
              ├── stb_image v2.34 (JPEG/PNG/BMP/GIF/TGA/PSD/HDR/PIC/PNM)
              └── ffprobe + ffmpeg subprocess (RIFF/WEBP single-frame still decode)
```

### Patches (`patches/`, all verified `--fuzz=0` with 0 residual diff across 46 modified/added files)

Both the individual sequential series (`01`–`26`, 28 patch files) and the single combined `patches/rtx4090-sm89-full.patch` reproduce the exact patched tree against upstream `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`. Checksums are tracked in `CHECKSUMS.sha256`.

#### Shared Base (Patches `01`–`12`, from `7900XTX-INFRA-PATCH@f5f5049`)

- `01-deltanet-qsa-sparse-rdna3.patch` through `12-rdna3-dflash2-qwen4.patch` — identical to [`LeXwDeX/7900XTX-INFRA-PATCH`](https://github.com/LeXwDeX/7900XTX-INFRA-PATCH) (see that repo's README for full per-patch RDNA3/generic notes). RDNA3-only paths are guarded by `GGML_USE_HIP` / `GGML_CUDA_CC_IS_RDNA3_0`; on CUDA `sm_89`, the major active wins are mHC/DeltaNet/shared-expert graph fusions (`02`, `07`, `09`), dual-scheduler graph reuse & multi-shape CUDA Graph keying (`03`), QSA zero-copy `GET_ROWS + LIGHTNING_INDEXER` (`04`), hybrid `rs_replay` fix for `ngram-mod` (`08`), deferred `wait_event` async GPU handoff (`10`), QSA sparse `kv_rows` attention for native `Q8_0` `fattn-vec` (`11`), and `DFlash2` `attn_mix` tap + anchor-row skip (`~884 MiB` saved on GPU 1) + pure-SWA prefill tail-skip (`12`).

#### RTX 4090 / CUDA & Server Production Additions (Patches `13`–`26`)

- **`patches/13-cuda-shfl-up-sync.patch`** (`ggml/src/ggml-cuda/top-k.cu`):
  - Wraps two `__shfl_up(...)` calls introduced in Patch 05 with `#ifdef GGML_USE_HIP` / `#else __shfl_up_sync(0xffffffffu, ...)`, required for CUDA 13.0 compilation.
  - *(Note: experimental "Patch 13" SM89 micro-kernel tweaks were benchmarked and rejected as no-gain; they are not included.)*
- **`patches/14-kv-unified-admission.patch`** (`tools/server/server-context.cpp`, `tools/server/server-queue.cpp`):
  - Under `--kv-unified`, all `-np 3` slots **share one `204,800`-token KV pool** (a single slot can use up to `200K`, NOT `3 × 200K = 600K`). Without admission control, launching a concurrent request whose projected KV exceeds the pool causes `llama_decode()` to fail and abort **every** active slot with `Context size has been exceeded.`.
  - Adds dynamic admission budgeting against `llama_n_ctx(ctx_tgt)` (no hardcoded context limit; `kv_gen_reserve_default = 12288`, `kv_safety_margin = 4096`) and full wakeup on slot release, deferring conflicting tasks cleanly while keeping a deadlock-free invariant (never defers when idle).
- **`patches/14b-kv-unified-antistarve.patch`** (`tools/server/server-task.h`, `server-queue.{h,cpp}`, `server-context.cpp`):
  - Prevents large queued requests (e.g. `114K–147K`) from starving behind a steady stream of small/medium requests under Patch 14.
  - Tracks the oldest KV-deferred head-of-line task by `(t_kv_deferred_ms, id)` and applies two tiers: **Tier 1 (`mode = reserve`)** lets non-conflicting small requests backfill without blocking head-of-line start; **Tier 2 (`mode = drain`, after 30s)** pauses new queue-jumping until the head-of-line task enters a slot. Cancelling the head-of-line task immediately wakes remaining waiters in FIFO order.
- **`patches/15-dynamic-backend-sampling.patch`** (`include/llama.h`, `src/llama-sampler.cpp`, `common/sampling.{h,cpp}`, `tools/server/server-context.cpp`):
  - Upstream `common/sampling.cpp` permanently disables `-bs` (GPU backend sampling) whenever *either* `--reasoning-budget` or a `grammar` sampler is attached — which disabled `-bs` on **100%** of `/v1/chat/completions` traffic (`58%` reasoning budget, `42%` tool grammar).
  - Keeps GPU backend sampling enabled while `reasoning_budget` is not in `FORCING` and any grammar is lazy and still `awaiting_trigger` (exposes `llama_sampler_grammar_is_awaiting_trigger` + `common_sampler_backend_{enabled,safe}` + `common_sampler_disable_backend`). The instant a constraint activates, speculative draft tokens are rolled back and an equivalent CPU sampler chain is cloned seamlessly.
  - Cuts single-step latency by `~1.0–2.6 ms` with bit-identical greedy output (`+19.3%` `c=1` and `+37.0%` `c=2` on live traffic, only `+4 / +12 MiB` VRAM).
- **`patches/15b-qwen4-lazy-tool-grammar.patch`** (`common/parsers/qwen3-coder.cpp`):
  - For non-`Qwen3-Coder`, non-continuation requests with `tool_choice=auto` and no `response_format`, switches tool-call grammar generation to a lazy single-token `<tool_call>` word trigger (`data.grammar_lazy = true`), allowing the `~42%` of traffic carrying tool definitions to stay on Patch 15's GPU backend sampling path until the model actually emits `<tool_call>`. Forced `required` / `json_schema` / continuation requests keep eager grammar enforcement.
- **`patches/16-hicache-l3-nvme.patch`** (`tools/server/server-prompt-cache-disk.{h,cpp}`, `server-slot-sched.{h,cpp}`, `server-context.cpp`, `tools/server/CMakeLists.txt`, `common/common.h`, `common/arg.cpp`):
  - Extends `llama-server`'s L1 (VRAM) + L2 (`--cache-ram`) prompt cache into an **L3 4K/128K-aligned `O_DIRECT` NVMe ring arena** (`--cache-disk-path`, `--cache-disk-mib`, `--cache-disk-min-tokens`, `--cache-disk-io-cpus`, `--cache-disk-persist`) plus **L2 small-entry anti-pollution** (`--cache-ram-small-mib`).
  - **Storage layout & zero page-cache pollution**: preallocates a single contiguous `arena.bin` (`fallocate`) plus dual ping-pong superblocks (`super_a.bin` / `super_b.bin`). Every record starts on a `128 KiB` boundary (multiple of `4 KiB` and matching typical NVMe `max_hw_sectors_kb = 128 KiB`), streams forward in `4 MiB` `O_DIRECT` chunks (bypassing OS page cache so DDR5-resident Engram weights are never evicted), never splits across ring wraparound, and verifies every header/metadata/payload with runtime-dispatched hardware SSE4.2 `CRC32C` (`~9–11.5 GiB/s`).
  - **E-core async spilling & dual-tier anti-pollution**: L2 evictions `std::move` into a bounded `4 GiB` async queue drained by a writer thread pinned via `pthread_setaffinity_np` to `--cache-disk-io-cpus 8-23` (main inference threads stay locked on P-cores `0–7`). Entries below `--cache-disk-min-tokens` (e.g. `16384`) stay inside a `--cache-ram-small-mib 4096` sub-pool in L2 and never touch SSD; multimodal entries containing `LLAMA_TOKEN_NULL` media chunks and runtime LoRA entries stay L1/L2-only.
  - **Restart persistence**: hashes model/draft file metadata, layer/embedding/vocab dimensions, `n_ctx`, `-ctk/-ctv`, and `kv_unified` into a 128-bit fingerprint. On graceful shutdown (`SIGTERM`), hot idle slots and L2 entries flush to L3 and commit atomically; on restart with a matching fingerprint, persisted entries reload in milliseconds (model/KV changes auto-reset cleanly).
  - **Checkpoint-aware L3 hit guard (hybrid/recurrent & SWA safety)**: stores each entry's checkpoint ranges in RAM (reloaded via a single 4 KiB-aligned `pread` at startup with zero on-disk format change) and mirrors `server_prompt::get_reuse()` inside `find_better()` to score by actual reusable `eff_lcp` (skipping NVMe reads with `eff_lcp == 0` or `< 4096` tokens, tracking `skips_no_ckpt`). Eliminates wasted `~540 ms` NVMe+GPU restores when a cold session only shares a partial prefix before the first DeltaNet checkpoint while keeping valid hits (`eff_lcp >= 16384`) intact.
  - **Measured on Samsung 990 EVO Plus 2TB (`ext4`, `64 GiB` arena = 37 extents)**: `O_DIRECT` 4 MiB sequential raw write `5.46 GiB/s`, read+CRC `3.55 GiB/s`, page-cache delta `< 1 MiB`; live `23.6K` prompt (`645.1 MiB`, 3 checkpoints) graceful spill `243.6 ms` (`2,649 MiB/s`), low-LCP (`~10K`, no checkpoint) cleanly skipped (`0 ms` NVMe I/O), high-LCP (`lcp=23,592, eff_lcp=23,588`) cold-boot restore `452.4 ms` (`1,426 MiB/s`) -> `pp=4` tokens (`1.07s` total wall).
- **`patches/17-sm89-bf16-f32-mmvf-3c.patch`** (`ggml/src/ggml-cuda/{dsv4-hc.cu,fusion.cu,mmvf.cu}`):
  - Enables the 128-bit vectorized `BF16 × F32` `MMVF` kernel (`mul_mat_vec_bf16_rdna3_{coop,wave}`) and fused `3C` mHC pre-projection (`dsv4_mm_bf16_hc_pre`) on `GGML_CUDA_CC_ADA_LOVELACE` (`sm_89`). Replaces cuBLAS/generic fallback on `BF16` decode GEMVs (`B=1..8`), cutting `~0.35 ms/step`.
- **`patches/18-sm89-q8-mmvq-rpb1-nw8.patch`** (`ggml/src/ggml-cuda/mmvq.cu`):
  - Adds an Ada Lovelace (`sm_89`) `Q8_0` `MMVQ` launch-parameter path (`rows_per_block=1`, `nwarps=8` / `256` threads for `B=2..8` when `K >= 1024`), lifting RTX 4090 effective HBM/GDDR6X bandwidth utilization on `Q8_0` projections and saving `~0.25 ms/step`.
- **`patches/19-dflash2-d2t-prescatter.patch`** (`src/models/{models.h,dflash.cpp,dflash2.cpp}`):
  - Allows `DFlash2` draft models to ship their own quantized/pruned `output.weight` plus an optional `i32` `d2t` (draft-to-target token ID) table, pre-scattering `d2t` indices cleanly without touching the target model's lossless `Q8_0` 248K `output.weight`. Paired with `tools/make_dflash2_head.cpp` (`--mode 148k`: `148,480` leading + `276` special tokens = `148,756` rows in `Q4_0`, preserving 100% of Qwen4's English/code + Chinese vocabulary up to token `148,274`), cuts draft LM head compute by **`~68%`** (`-0.65 ms/step`) while preserving **100% lossless target rejection sampling**.
- **`patches/20-sm89-topk-fast11.patch`** (`ggml/src/ggml-cuda/top-k.cu`):
  - Enables the fast warp-level `top-k` path (`fast11`) on `GGML_CUDA_CC_ADA_LOVELACE` (`sm_89`) for QSA lightning-indexer & MoE routing selection.
- **`patches/21-sm89-mmvq-q40-nw4.patch`** (`ggml/src/ggml-cuda/mmvq.cu`):
  - Tunes `Q4_0` `MMVQ` on Ada (`sm_89`) to `nwarps=4`, `rows_per_block=1` for `B=1..8`, directly accelerating the `Q4_0` DFlash2 draft LM head (`148,756 × 2048`).
- **`patches/22-dflash2-fused-conv.patch`** (`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `src/models/dflash2.cpp`):
  - Introduces `GGML_OP_DFLASH2_CONV` (`dflash2_conv_f32_kernel` + CPU fallback), fusing the multi-step DFlash2 causal convolution & mixing graph (`~420` nodes collapsed -> `dflash2_lattice` graph drops from `699` nodes / `945 us` to `279` nodes / `759 us`, `-186 us/step`).
- **`patches/23-sm89-dflash2-fused-selector.patch`** (`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `src/models/dflash2.cpp`):
  - Introduces `GGML_OP_DFLASH2_SELECTOR` (`dflash2_selector_q8_0_kernel` + CPU fallback), fusing the entire DFlash2 pairwise candidate selector lattice (~56 ops -> 1 CUDA kernel; `dflash2_lattice` drops further to `223` nodes / `722 us`).
- **`patches/24-sm89-mmvq-mmvf-glu-b8.patch`** (`ggml/src/ggml-cuda/{fusion.cuh,fusion.cu,mmvf.cu,mmvq.cu}`):
  - Extends fused `gate + up + GLU` execution on `sm_89` to `Q8_0` `MMVQ` (`B=2..8`) and `BF16` `MMVF` (`B=5..8`), fusing DFlash2 `q8_0` FFN layers (`5×/step`) and 2-way concurrent / `ngram-mod` `B=8` `BF16` FFN layers (`+22/+26 MiB` VRAM freed, major `2WAY`/`3WAY` boost).
- **`patches/25-sm89-q81-quant-cache.patch`** (`ggml/src/ggml-cuda/{mmvq.cuh,mmvq.cu,ggml-cuda.cu}`):
  - Adds a per-`ggml_backend_cuda_context` `256 KiB` `Q8_1` activation quantization cache (mutex-safe, cleanly `cudaFree`'d in `~ggml_backend_cuda_context()`, invalidated on chunk cuts, overlapping tensor writes, or graph end). Eliminates redundant `quantize_row_q8_1_cuda` launches when consecutive `MUL_MAT` ops share the exact same `src1` (DeltaNet `qkvz+ba` `30×`, QSA `wq+wk+wv` `10×`, DFlash2 `draft`/`inject` `10×` per step; `-0.43 ~ -0.59 ms/step` on `2WAY`/`3WAY`).
- **`patches/26-sm89-mmvq-dsv4-scale-silu.patch`** (`ggml/src/ggml-cuda/{mmvq.cuh,mmvq.cu,fusion.cu}`):
  - Adds `3B+` epilogue fusion (`Q8_0 MUL_MAT -> SCALE -> VIEW -> UNARY(SILU)`) directly inside `mul_mat_vec_q` (`B=1..8`), eliminating `80` standalone `dsv4_scale_view_silu` kernel launches per step across both GPUs and pushing production single-stream step time below `10.0 ms`.
- **`patches/rtx4090-sm89-full.patch`**:
  - All `46` modified/added files combined (Patches `01`–`26`) in clean timestamp-stripped `-p1` unified diff format.

### Scripts, Configs, Systemd Units & Tools

| Path | Description |
|---|---|
| `scripts/apply-and-build.sh` | Applies `rtx4090-sm89-full.patch` (`--fuzz=0`) and builds CUDA `sm_89` with `Ninja`, `ccache`, `mold`, `GGML_CUDA_FA_QUANTS`, and `MTMD_VIDEO=ON` (supports `TASKSET_CPUS` and `ENABLE_OPENSSL=1`). |
| `scripts/rtx4090-host-tune.py` | Boot-time P-core `performance` governor, NVML persistence mode + per-GPU power limit / clock offsets (`/etc/rtx4090-oc.conf`), optional GPU MSI IRQ pinning, and 8 MiB sequential page-cache warmup. |
| `scripts/rtx4090-thermal-guard.py` | Resident NVML GPU + `coretemp` CPU watchdog with `systemd` `Type=notify` / `WatchdogSec`; writes atomic `tripped.json` latch and stops managed units on overtemp or sensor failure. |
| `scripts/bench-qwen4-tiers.py` | Reproducible Short (512-tok) + 67K + 196K needle-recall & throughput benchmark. |
| `scripts/verify-webp.py` | In-memory lossy (`VP8`) + lossless (`VP8L`) 128×128 WebP verification probe (no temp files). |
| `configs/rtx4090-oc.conf.example` | Stock `OC 0` (`450W / Core +0 / Mem +0`) template with non-ECC GDDR6X warning. |
| `configs/99-llama-swappiness.conf` | `vm.swappiness = 1` to keep Engram & `--cache-ram` out of swap. |
| `configs/42_gpu_unlock_default.example` | GRUB menuentry template for `gpu-unlock 1.1.1` (preserves stock Ubuntu entry as fallback). |
| `configs/qwen4.env.example` | `LD_LIBRARY_PATH`, `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, CUDA JIT cache, `QWEN4_DFLASH_ATTN_MIX=1`. |
| `systemd/*.service.example` | Hardened `systemd` unit templates (`ProtectSystem=strict`, `NoNewPrivileges=yes`, `PrivateTmp=yes`, `CPUAffinity=0-7`, `tripped.json` latch guard). |
| `tools/repack_bf16_to_q8_0.cpp` | Selective `BF16 → Q8_0` GGUF v3 repacker (160 winning tensors, `-1,200 MiB` VRAM, unlocks routed+shared MoE fusion; see `7900XTX-INFRA-PATCH` README for details). |
| `tools/make_dflash2_head.cpp` | Standalone GGUF builder for pruned/quantized `DFlash2` draft LM heads (`--mode 148k|147k|98k|full|custom`, `--qtype q4_0|q8_0|...`) with dynamic `output.weight` offset discovery, cosine audit, and atomic writes (used by Patches 19/21; target model stays untouched). |
| `tools/merge_lora_inplace_v2.cpp` | In-place GGUF v3 LoRA adapter merger with OpenMP parallelism and per-tensor roundtrip SNR audit (links `libggml-base.so`). |

---

## Multimodal & `ffmpeg` WebP Image Decoding

- `tools/server/server-common.cpp` accepts **any** `data:image/*;base64,...` (and raw base64) across OpenAI `image_url`, Responses `input_image`, and Anthropic `source.base64` endpoints; there is no strict MIME whitelist.
- All images funnel into `mtmd_helper_bitmap_init_impl()` (`tools/mtmd/mtmd-helper.cpp`):
  - **Built-in (`stb_image` v2.34)**: JPEG (baseline/progressive), PNG (1/2/4/8/16-bit), BMP (non-1bpp, non-RLE), GIF, TGA, PSD (composited), HDR, PIC, PNM.
  - **WebP (`RIFF/WEBP`)**: when built with `-DLLAMA_SUBPROCESS=ON -DMTMD_VIDEO=ON`, `mtmd` delegates WebP to `ffprobe` + `ffmpeg` as a single-frame still image via `cache:pipe:0`. Without `ffmpeg` installed, WebP requests fail with `probe: failed to launch ffprobe` / `failed to decode webp buffer`.
- **Zero-recompile / zero-restart installation on Ubuntu 24.04** (`NEEDRESTART_MODE=l` prevents unintended `needrestart` restarts of `llama-server`):

```bash
sudo DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l taskset -c 8-23 \
  apt-get install -y --no-install-recommends ffmpeg
```

*(Install footprint on Ubuntu 24.04: `99` new packages, `~63.4 MB` download, `~175 MB` disk. Because `llama-server` resolves `ffprobe`/`ffmpeg` dynamically via `PATH`, an already-running process with `/usr/bin` in `PATH` picks it up without restarting.)*

- **Known limitations of the minimal `ffmpeg` path**:
  - Non-WebP formats unsupported by `stb_image` (`AVIF`, `HEIC`/`HEIF`, `TIFF`, `JXL`, `SVG`, `ICO`, 1bpp/RLE BMP) fall through to `video_init()` rather than `decode_still_image()` and are **not** guaranteed as still images.
  - `stbi_load_from_memory(..., 3)` drops the alpha channel without white-background compositing and does not apply EXIF auto-rotation; animated WebP is untested.
  - `ffprobe`/`ffmpeg` subprocesses inherit `llama-server`'s `CPUAffinity=0-7`.
  - Remote **`https://` image URLs** fail with `HTTPS is not supported` unless `libssl-dev` is installed and you build with `ENABLE_OPENSSL=1` (base64 `data:image/...` works without OpenSSL). Keep `--media-allow-private-urls` disabled to retain the built-in SSRF guard.

---

## Quick Start

```bash
# 1. Clone llama.cpp at the tested base commit
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout a4e5552dbbb8128d5a3335b7dafba40a45a24eac

# 2. Verify patch checksums, apply (0-fuzz), and build for CUDA sm_89 on E-cores
cd /path/to/RTX4090-INFRA-PATCH
sha256sum -c CHECKSUMS.sha256
TASKSET_CPUS=8-23 JOBS=16 ./scripts/apply-and-build.sh /path/to/llama.cpp /opt/qwen4-llama/build-cuda

# 3. Install ffmpeg for WebP decoding (and optional vm.swappiness=1)
sudo DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l \
  apt-get install -y --no-install-recommends ffmpeg
sudo cp configs/99-llama-swappiness.conf /etc/sysctl.d/
sudo sysctl --system

# 4. (Optional, recommended) Selectively repack 160 BF16 tensors -> Q8_0 on Qwen4-35B-A3B UD-Q8_K_XL
g++ -O2 -std=c++17 -pthread tools/repack_bf16_to_q8_0.cpp \
  -I/path/to/llama.cpp/ggml/include -L/opt/qwen4-llama/build-cuda/bin \
  -Wl,-rpath,/opt/qwen4-llama/build-cuda/bin -lggml-base -o tools/repack_bf16_to_q8_0
./tools/repack_bf16_to_q8_0 \
  -i Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -o Qwen4-35B-A3B-UD-Q8_K_XL-OPT-00001-of-00002.gguf -t 4 \
  --include '^blk\.([0-9]|[1-3][0-9])\.(attn_qkv_gate|ssm_out|attn_q|attn_output|ffn_gate_shexp|ffn_up_shexp)\.weight$'
ln Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf Qwen4-35B-A3B-UD-Q8_K_XL-OPT-00002-of-00002.gguf

# 4b. (Optional, recommended for Patches 19/21) Build pruned Q4_0 DFlash2 draft LM head (target stays lossless Q8_0 248K)
g++ -O2 -std=c++17 -Wall -Wextra tools/make_dflash2_head.cpp \
  -I/path/to/llama.cpp/ggml/include -L/opt/qwen4-llama/build-cuda/bin \
  -Wl,-rpath,/opt/qwen4-llama/build-cuda/bin -lggml-base -lggml-cpu -o tools/make_dflash2_head
./tools/make_dflash2_head \
  --target Qwen4-35B-A3B-UD-Q8_K_XL-OPT-00001-of-00002.gguf \
  --draft  Qwen4-35B-A3B-DFlash2-Q8_0.gguf \
  --out    Qwen4-35B-A3B-DFlash2-Q8_0-dhead148k-q40.gguf \
  --mode 148k --qtype q4_0

# 5. (Optional) Merge a GGUF LoRA adapter in place onto a COPY of Shard 1
g++ -O2 -std=c++17 -fopenmp tools/merge_lora_inplace_v2.cpp \
  -I/path/to/llama.cpp/ggml/include -L/opt/qwen4-llama/build-cuda/bin \
  -Wl,-rpath,/opt/qwen4-llama/build-cuda/bin -lggml-base -o tools/merge_lora_inplace_v2
# ./tools/merge_lora_inplace_v2 <model_shard1_copy.gguf> <lora.gguf> <adapter_scale>

# 6. Install host-tuning, thermal guard, and systemd units (edit BDFs, user, and paths first)
sudo install -d -m 0755 /usr/local/lib/rtx4090-safeguard
sudo install -m 0755 scripts/rtx4090-host-tune.py scripts/rtx4090-thermal-guard.py /usr/local/lib/rtx4090-safeguard/
sudo install -m 0644 configs/rtx4090-oc.conf.example /etc/rtx4090-oc.conf
# Also review & copy configs/qwen4.env.example, configs/42_gpu_unlock_default.example, and systemd/*.service.example
```

### Reference `llama-server` Launch Flags

```bash
export LD_LIBRARY_PATH=/opt/qwen4-llama/build-cuda/bin:/usr/local/cuda-13.0/lib64
export CUDA_VISIBLE_DEVICES=0,1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export QWEN4_DFLASH_ATTN_MIX=1

taskset -c 0-7 /opt/qwen4-llama/build-cuda/bin/llama-server \
  -m /data/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL-OPT/Qwen4-35B-A3B-UD-Q8_K_XL-OPT-00001-of-00002.gguf \
  -md /data/models/Qwen4-35B-A3B-GGUF/DFlash2/Qwen4-35B-A3B-DFlash2-Q8_0-dhead148k-q40.gguf \
  -devd CUDA1 -ngld 99 -ctkd f16 -ctvd f16 --spec-draft-n-ubatch 1024 --spec-draft-n-max 3 \
  --spec-draft-sampling probabilistic \
  --spec-type draft-dflash2,ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 7 \
  --mmproj /data/models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf --no-mmproj-offload \
  -ot per_layer_token_embd=CPU \
  -sm layer -ts 48,52 -ngl 999 -fa on --jinja \
  -c 204800 -np 3 --kv-unified -b 4096 -ub 2048 \
  -ctk q8_0 -ctv q8_0 \
  --cache-ram 28672 --ctx-checkpoints 8 --checkpoint-min-step 16384 \
  --cache-ram-small-mib 4096 \
  --cache-disk-path /var/cache/llama-hicache --cache-disk-mib 65536 \
  --cache-disk-min-tokens 16384 --cache-disk-io-cpus 8-23 --cache-disk-persist \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --reasoning-budget 30720 \
  -t 8 -tb 8 -bs \
  --host 127.0.0.1 --port 8080 \
  --alias Qwen4-35B-A3B
```

- **Why `--spec-draft-n-max 3`?** On live traffic, `90.6%` of requests have `mean_len < 4.0`, and `n_max=3` keeps 2-way concurrent verification at `2 × 4 = 8` on the `MMVQ` fast path (`ngram-mod` remains `24/4/7`).
- **Security note**: `systemd/qwen4-llama.service.example` binds `127.0.0.1:8080` by default. Only switch to `0.0.0.0` on a strictly trusted LAN or behind an authenticating reverse proxy (or add `--api-key`).
- **Recommended client limits**: `context = 204800` (with compaction around `80%` = `163,840`) and `output = 32768` (`32K`, slightly above `--reasoning-budget 30720` so the model has room to finish its final answer after `</think>`).
- **Important**: If you use `RTX4090_WARMUP_FILES` with hardlinked `Shard 2` Engram files across model variants, keep the warmup path updated whenever removing an older variant directory.

### Verification

```bash
curl -sS --noproxy '*' http://127.0.0.1:8080/health && echo
curl -sS --noproxy '*' http://127.0.0.1:8080/slots | python3 -c "import sys,json; print([(s['id'],s['n_ctx'],s['is_processing']) for s in json.load(sys.stdin)])"
python3 scripts/verify-webp.py --url http://127.0.0.1:8080 --model Qwen4-35B-A3B
python3 scripts/bench-qwen4-tiers.py --url http://127.0.0.1:8080 --model Qwen4-35B-A3B
```

If `rtx4090-thermal-guard` trips, inspect `/var/lib/rtx4090-safeguard/tripped.json` and `dmesg`, resolve cooling first, then remove `tripped.json` before restarting the services.

---

## Pitfalls & Rejected Knobs (Do Not Enable Blindly)

| Knob / Attempt | Status | Observed Reason |
|---|---|---|
| GDDR6X / Core OC (`Mem +2800`, `Core +105/+60`) | **Reverted (`OC 0`)** | Caused silent runtime VRAM weight corruption and garbled outputs on non-ECC GDDR6X while on-disk GGUF SHA-256 stayed intact. |
| In-band ECC | **Unavailable at 200K** | Consumes `~1.5 GiB/GPU`, exceeding free VRAM headroom at `200K`. |
| `-sm tensor` on no-P2P motherboard | **Rejected** | Drops throughput to `29–35 tok/s` and OOMs with NCCL at `67K`. |
| Raising `-c` to `236K` / `232K` while keeping `-ub 2048` | **Unsafe (OOM)** | At `-ub 2048`, each `+1K` costs `~20.1 MiB/GPU` (`+36K` = `+724 MiB/GPU`). `236K` hit 10× `CUDA error: out of memory` restart loops in 19 min under real concurrency; `232K` (`+644 MiB/GPU`) also hits/exceeds GPU 0 hot headroom. |
| `-c 237568` (`232K`) + `-ub 1024` | **Untested candidate** | Actual `q8_0` KV + QSA indexer cache is only `6.64 MiB/K/GPU` (5 full-attn layers/GPU); the rest comes from `n_kv × n_ubatch` reserved compute/mask buffers. `qwen3vl_merger` returns `use_non_causal = false` so `-ub 1024` does not cap image tokens, but cold long-prompt prefill impact and exact VRAM savings remain **unverified** — benchmark before adopting. |
| `-ub 4096` | **Rejected** | Fails immediately at startup with `graph_reserve: failed to allocate compute buffers`. |
| `--ctx-checkpoints 64` | **Replaced** | Bloated single-session RAM checkpoints to `6.8–7.8 GiB` and triggered cache evictions; `--ctx-checkpoints 8 --checkpoint-min-step 16384` keeps evictions at `0`. |
| `-ot token_embd.weight=CPU` | **No-op** | `src/llama-model.cpp` already keeps `dev_input` (`token_embd.weight`, `515 MiB`) on CPU by default. |
| Installing `cuDNN` | **Unused** | `libggml-cuda.so` does not link or reference `libcudnn`. |
| `GGML_CUDA_GRAPH_OPT=1` / `GGML_CUDA_GRAPH_CHUNK_SIZE=0` | **Not enabled** | `GRAPH_OPT` conflicts with MoE routed+shared `MMVQ` fusion (requires empty `concurrent_events`) and risks raising VRAM peaks; `CHUNK_SIZE=0` only saves microseconds. |
| 4-lane sub-warp `3C` (`dsv4_mm_bf16_hc_pre`) on `sm_89` | **Rejected** | Standalone microbenchmark looked faster (`6.39 us` vs `8.59 us`), but full-model decode regressed `+0.57 ms/step` (`3WAY_MIX -10%`) due to runtime-stride register spills, uncoalesced 64B cache-line fetches, and reduction-order drift. |
| Dynamic adaptive `DFlash2` `n_max` (`3 ↔ 5` per request) | **Rejected** | Dynamically switching `n_tokens = 4 ↔ 6` mid-request triggers CUDA graph thrashing and lowers overall throughput vs fixed `--spec-draft-n-max 3` + independent `--spec-ngram-mod-n-max 7`. |
| Direct RDNA3 `Q8_0 × F32` `MMVQ` port on `sm_89` | **Rejected** | Loses to `dp4a` `Q8_0 × Q8_1` on Ada Lovelace for `M >= 260`; `Q4_0` small-`M` 2-byte scalar reads also regressed and were replaced by Patch 21 (`nw=4`). |
| Running benchmark/client tooling on P-cores `0–7` | **Avoid** | Contends with `llama-server` (`CPUAffinity=0-7`) and adds `+0.30–0.45 ms/step` host jitter; always pin benchmarks/builds/tooling to E-cores (`taskset -c 8-23`). |
| Pruning DFlash2 draft head at `147,456` (`147k`) | **Superseded by `148k`** | Qwen4's Chinese vocabulary ends at token `148,274`; `147,456` clipped 819 real Chinese words (`[147456..148274]`), hurting Chinese chat acceptance (`193.7 → 205.3 tok/s` once raised to `--mode 148k`, `148,480 + 276 = 148,756` rows, `+1.1 MiB` / `0.00 ms` overhead). |
| Unbounded thinking + `16K` client output limit | **Fixed** | `104/105` `finish=length` truncations hit `16,384` (`91.4%` inside `<think>`). Pair `--reasoning-budget 30720` with client `output = 32768`. |

---

## License

MIT (matching `llama.cpp`). See [`LICENSE`](LICENSE).
