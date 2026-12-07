# SnapMoE

[English](README.md) | [中文](README_CN.md)

> **NPU-first minimal MoE inference engine for Snapdragon phones — supporting MiniCPM5-15B-A2.5B (up to 875 tok/s prefill, 128K lazy KV, live Pi Agent & Claude Code API) and Qwen4-35B-A3B (fits 35B MoE in ≤ 4 GB RAM with 214 tok/s prefill & 15.6–25.6 tok/s speculative decode).**

SnapMoE is a lightweight, standalone C++17/C++20 inference engine built for running sparse Mixture-of-Experts LLMs directly on flagship Snapdragon Android phones (tested on **OnePlus 15 / SM8850**: Oryon Gen 3 CPU + Hexagon v81 HMX NPU + Adreno 840 GPU).

> **Real-World Usability & Thermal Reality**
> With **`Q4_ROW + RHT`** weights (`cos=0.9941`), **`Q8_0` KV cache**, and **static-first prompt normalization (`src/claude_prompt_norm.h`) + dynamic KV slot pooling (`95.7%–99.0%` prefix reuse)**, SnapMoE **genuinely runs end-to-end coding agent sessions (Pi Agent / OpenAI & Anthropic API)** on a Snapdragon phone — coherent answers, reliable tool calling, zero repetition loops, and `2.7s` auto-reload from zero-power standby (`~5–40 MB` RAM, `0 MB` DSP).
> - **What works well**: Real multi-turn **Pi Coding Agent** sessions, offline Q&A, quick code generation/edits, tool-calling demos, and burst on-demand usage with zero idle drain (`--idle-unload 180`).
> - **Thermal caveat on passively cooled phones**: Even with high KV prefix reuse, a smartphone's passive cooling budget (`~4–5W` sustained) is still far below peak NPU + LPDDR5X inference draw (`~10–14W`). Short-to-medium sessions work smoothly, but running long back-to-back agentic loops (especially `26K+` Claude Code sessions) on a bare daily-driver phone without active cooling (e.g., a semiconductor cooler) will still heat up the device and trigger Android thermal throttling / overheating protection. Treat it as a **working mobile/offline assistant and NPU engineering reference**, not an all-day bare-phone workstation replacement.

---

## Supported Models

| Model | Architecture | Engine Binary | Format | Physical RAM (`VmRSS + DSP`) | Max Context | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **[MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)** | 28L (1 Dense + 27 MoE), 160E / top-16 + 1 shared, GQA 16:1 | `mc5_hybrid` (NPU+CPU)<br>`mc5_engine` (Pure CPU) | MC5 v2 (`.mc5`) converted from GGUF | `3.7–7.6 GB` (configurable via `--ram-mb`) | **128K** (`q8`/`q8q4`/`q4` lazy KV) | **Daily-driver OpenAI/Anthropic HTTP server**, Pi Agent, Claude Code, zero-power standby |
| **[Qwen4-35B-A3B EXL3-16GB (2.67 bpw)](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB)** | 40L Hybrid MoE (30 GDN + 10 Full-Attn QSA + PLE), 256E / top-8, **Full 248K `Q8_0` LM Head**, `KL=0.0388 / Top-1=94.26%` | `qwen4_lamq` (NPU+CPU+HTTP) | Native lossless EXL3 (`mcg`) via `scripts/pack_exl3_to_lamq.py` + `O_DIRECT` PLE | **`~4.7–5.1 GB`** active / **`13 MB` (`0 MB` DSP)** idle standby | **64K–128K** (`q8q4`/`q4` lazy KV + QSA) | **Highest coding & bilingual quality** — zero secondary expert loss, live 3-turn Pi Agent `write`+`bash` verified, `--idle-unload-sec 300` |
| **[Qwen4-35B-A3B LookAtMyQuant 3.5–10.6 GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB)** | 40L Hybrid MoE (30 Gated DeltaNet + 10 Full-Attn w/ Native QSA Sparse Indexer + 160M-row PLE), 256E / top-8 | `qwen4_lamq` (NPU+CPU+HTTP) | LAMQ SafeTensors + O_DIRECT `ple_ngram.bin` + Cold Trellis | **≤ 4.0 GB** (`4,054–4,083 MB`, `Swap=0`) or **~5.4 GB** (6 GB fast tier) | **64K–128K** (`q8q4`/`q4` lazy KV + QSA 2,048 cap) | **Fastest 35B MoE** (`214 t/s` prefill, `15.6–25.6 t/s` spec decode) & strict `≤ 4 GB` RAM tier |
| **[Qwen4-35B-A3B Tarkh-Mobile 96E-Turbo](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)** | 40L Hybrid MoE pruned to 96E (`4.74 GiB` active + `5.36 GiB` Flash PLE) | `qwen4_hybrid` (NPU+CPU+HTTP) | Tarkh-Mobile GGUF + optional `qwen4-dflash2-q4.pack` | `~6–8 GB` | **32K–128K** | Direct GGUF Qwen4-35B-A3B with OpenAI/Anthropic HTTP server (`claude_prompt_norm.h`) |

> **64K / 128K Context Memory Note (`qwen4_lamq`)**: Both KV cache (`q8q4 = 8.125 KB/tok`, `q4 = 5.625 KB/tok`) and QSA pooled cache (`~0.35 KB/tok`) use lazy `mmap` (**0 MB startup overhead**), and 30/40 GDN layers use constant `O(1)` state. However, filling 64K / 128K tokens consumes `542 MB / 1,084 MB` (`q8q4`) or `382 MB / 764 MB` (`q4`) of physical RAM — so **≤ 4 GB strict mode** comfortably fits up to **32K** (or **64K** with `--kv-type q4` + reduced cold cache), while **full 64K–128K** requires the **6 GB tier**.

---

## Highlights

- **Hexagon v81 HMX NPU-First Pipelines**:
  - **MiniCPM5 (`mc5_hybrid`)**: Permanent Dense + `F16` Router + `Q4_0` QuaRot RHT (`666.6 MB`) + ping-pong MoE (`113.2 MB`) = **`779.9 MB / 3,180 MB` DSP vmem**; Mega-Fused 1-Graph Prefill Attention + cross-layer pipelined MoE.
  - **Qwen4-35B-A3B (`qwen4_lamq`)**: Supports **BOTH** LookAtMyQuant (`2,330 MB` DSP) and **Native Lossless EXL3 (`src/lamq_exl3.h`, `2,709 MB` DSP with Full 248K `Q8_0` LM Head)** — bit-exact ARM64 NEON `mcg` decoder (`vpaddq_f16`, 7 insns / 8 weights), **Zero-Weight-Hadamard** Decode GEMV & Prefill Ping-Pong MoE, zero-RAM `O_DIRECT` 6.88 GB N-gram PLE (`3.13 MB` RAM), 3-tier `O_DIRECT` async cold-expert prefetcher, **P0 Tiled `i8mm` FlashAttention + P1 Native QSA Sparse Indexer + P2 Key-Head-Shared GDN**, and **MiniCPM5-style Idle Auto-Standby (`--idle-unload-sec 300` → `13 MB` RSS / `0 MB` DSP in `274 ms`, transparent `3.3–5.0s` auto-wake)**.
- **Advanced Speculative Decoding**:
  - **MiniCPM5**: Adaptive N-gram (`--spec ngram -k 15`, up to **80.0 tok/s** CLI / **62.4 tok/s** HTTP SSE on code editing) and Self-Speculative pruning (`--spec self`).
  - **Qwen4-35B-A3B (`qwen4_lamq`)**: Cost-aware online-calibrated **`LamqDraftPolicy`** (`src/lamq_spec_policy.h`) arbitrating across **Single-Chain DFlash2**, **2-Branch Tree DFlash2** (exact tree-aware PLE / GDN `S_root` / RoPE & attention masking / KV compaction), and **4-bucket Suffix Lookup**, plus **Prompt + History Dynamic Vocab Injection** for rare Chinese/code tokens (up to **25.57 tok/s**, **3.03×** over non-spec decode).
- **Daily-Driver Friendly (手机日常无感常驻)**:
  - Mid-core pinning (`cpu0..5`, keeping Prime cores `cpu6..7` 100% free), **`0.0%` idle CPU & zero-power standby (`--idle-unload 180`)**, runaway repetition-loop breaker, SSE client-disconnect abort, and `0%` GPU contention (`--no-gpu` default).
- **Drop-In OpenAI & Anthropic HTTP/SSE Servers + Shared Claude Code Normalizer**:
  - Zero-dependency HTTP/1.1 + SSE servers (`src/mc5_server.h` for MiniCPM5, `src/lamq_http_server.h` for `qwen4_lamq`, and `src/qwen4_http_server.hpp` for `qwen4_hybrid`) all sharing **[`src/claude_prompt_norm.h`](src/claude_prompt_norm.h)**: strips rotating `x-anthropic-billing-header` (`cch=`) hashes, respects Anthropic `cache_control` static/dynamic splits, defers volatile timestamps/`<system-reminder>` lines to the latest user turn, parses native `<tool_call>` JSON/XML into OpenAI `tool_calls` & Anthropic `tool_use`, and preserves KV+GDN prefixes via lazy slot pooling (`mc5_hybrid`, **95.7%–99.0% reuse**) or 63 MB System-Prompt Checkpointing (`qwen4_lamq`, **83.6%+ reuse** across tool turns & new sessions).
- **Standalone Pure-CPU Reference Engine**:
  - `src/mc5_engine.cpp` (~380 KB single binary) runs on ARMv9 SME2 + I8MM + NEON without Hexagon NPU libraries.

---

## Real-Hardware Benchmarks (OnePlus 15 / SM8850)

### 1. MiniCPM5-15B-A2.5B (`mc5_hybrid`, Prime Cores `cpu6..7` 100% Free, DSP `779.9 MB`)

| Workload | Model / Config | Measured Speed | Memory (`VmRSS`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Q4 Prefill (`B=2048`, Full Pin / 4G / 2.8G)** | `q4` (Rec.), `kv=q8` | **601.7 / 493.1 / 413.9 tok/s** | 6.83 / 4.18 / 2.97 GB | `27L / 16L / 11L` pinned; full pin hits `0.57s` TTFT & `22.5 tok/s` decode |
| **Pi Agent Turn 1 (1.7K Sys + Tools)** | `q4`, `kv=q8`, `--ram-mb 2800` | **353–389 tok/s** prefill | 2.97 GB | Coherent response, zero hallucination |
| **Pi Agent Turn 2 (Tool Calling, HTTP)** | `q4`, `q8` KV, `--spec ngram` | **3.04 s** total (`pp=18`) | 2.97 GB | **99.0% KV prefix hit** (`1730/1748`), valid `bash` tool call |
| **Code Generation (1,023 tok, Quicksort)** | `q4`, `q8` KV, `--spec ngram` | **18.4 tok/s** | 2.97 GB base | 3 versions + complexity table, zero loops (+40% vs `q3`) |
| **Code Edit (HTTP, 130 tok, cold cache)** | `q4`, `q8` KV, `--spec ngram` | **23.3 tok/s** | 2.94 GB base | Auto-reloaded from idle standby in **2.69 s** |
| **Prefill Peak (Real 2.3K Code + CN)** | `q2_rht`, `--exp-mass 0.85` | **875.6 tok/s** | 3.68 GB | Peak throughput reference (`B=3072` top-16: **811.9 tok/s**) |
| **Speculative Decode Peak (Code Edit)** | `q2_rht` / `q25`, `-k 15` | **80.0 / 62.4 tok/s** | 3.52–3.74 GB | CLI (95.3% acc) / HTTP SSE peak throughput reference |
| **16.8K Needle-in-a-Haystack (`ctx=128K`)** | `q25`, `--kv-type q8q4` | **374.9 / 9.96 tok/s** | 2.78→3.52 GB | **100% exact recall** (`ORION-8492-DELTA`) |
| **Idle Persistent Daemon (`ctx=128K`)** | `q4`, `--idle-unload 180` | **0.0% CPU / 0% GPU** | **5–40 MB** (0 MB DSP) | `cpus=0-5`, `2.69 s` auto-reload on next chat |

### 2. Qwen4-35B-A3B LookAtMyQuant (`qwen4_lamq`, Cold Page Cache, `KV=q8q4`, DSP `2,330 MB`)

| Workload | RAM Tier (`--cold-cache-mb`) | Measured Speed | Acceptance / Step | Total Physical (`VmRSS + DSP`) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1K Prefill (`1,024 tok`)** | **Strict 4 GB** (`384–416 MB`) | **214.25 tok/s** | — | **`4,054 MB`** (`Swap=0`) | +43.6% vs pre-P0/P1/P2 baseline (`149.2 tok/s`) |
| **Math Decode (`--chat`, 256 tok)** | **Strict 4 GB** (`384 MB`) | **15.57 tok/s** | `71.4%` (`4.65 tok/step`) | **`4,083 MB`** (`Swap=0`) | Strictly `≤ 4,096 MB`, DFlash2 Policy + Tree + DynVocab |
| **4K Prefill (`4,096 tok`)** | 6 GB (`1792 MB`) | **166.0 tok/s** cold / **149–151** warm | — | `~5.3 GB` (`Swap=0`) | +41.0% vs baseline (`117.7 tok/s`), 4.5K NIAH exact recall |
| **8K Prefill (`8,192 tok`, QSA)** | 6 GB (`1792 MB`) | **135.44 tok/s** | — | `~5.4 GB` (`Swap=0`) | Native Qwen4 QSA Sparse Attention (2,048 cap) |
| **Python Code Decode (`quicksort`)** | 6 GB (`1792 MB`) | **25.57 tok/s** | `76.4%` (`5.79 tok/step`) | `5,378 MB` (`Swap=0`) | **+37.5%** vs static `0.50` (`18.59 t/s`), **3.03×** vs AR (`8.45 t/s`) |
| **Chinese Tech Q&A (`stock` router)** | 6 GB (`1792 MB`) | **10.46 tok/s** | `58.6%` (`2.97 tok/step`) | `5,389 MB` (`Swap=0`) | **+36.9%** vs static `0.50` (`7.64 t/s`), `dyn_vocab=35`, `tree=7 (b_wins=1)` |
| **Live Pi Agent (HTTP SSE, `ctx=64K`)** | 6 GB (`1792 MB`) | **105.9 t/s** pp / **16.6 t/s** dec | `79.5%` (`171/215`) | `5,487 MB` (`Swap=0`) | Native `write` tool call (`tools=1`), Turn 2 **83.6% KV+GDN prefix reuse** (`1335/1596`) via System Checkpoint |
| **Native EXL3-16GB (2.67 bpw, `stock`)** | **EXL3 (`1024 MB`)** | **125.7–133.8 t/s** 1K pp / **10.41 t/s** code | **`80.0%`** (`5.13 t/step`) | `5.07–5.23 GB` (`Swap=0`, **`13 MB` idle**) | 64 KB L1D LUT transcoder + ready-first Ping-Pong (`--io-threads 8`), Full 248K `Q8_0` LM Head, live 3-turn Pi Agent passed, `274 ms` idle standby |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete breakdown, A/B ablations, and telemetry.

---

## How to Get Compatible Models

> **Model weights are NOT stored in this repository.** Follow the instructions below for the model you want to run.

### Option 1: MiniCPM5-15B-A2.5B (for `mc5_hybrid` / `mc5_engine`)

SnapMoE packs standard **MiniCPM5-15B-A2.5B GGUF** files (`F16`/`F32`/`Q6_K`/`Q4_K_M`) into its zero-sub-scale **MC5 v2 (`.mc5`)** format with QuaRot RHT via `gguf_to_mc5`:

```bash
mkdir -p models

# 1. Download upstream GGUF (HuggingFace or ModelScope)
pip install -U huggingface_hub
hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir ./models
# Or ModelScope (Mainland China):
# modelscope download --model OpenBMB/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local_dir ./models

# 2. Build converter & pack into .mc5 (Recommended: q4 + RHT, ~7.4 GB, cos=0.9941)
make converter
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf ./models/minicpm5_v2_q4.mc5 --preset q4 --rht --threads 8
```

### Option 2: Qwen4-35B-A3B LookAtMyQuant 3.5–10.6 GB (for `qwen4_lamq`)

Download the LookAtMyQuant 3.5–10.6 GB checkpoint, a Qwen4 tokenizer GGUF, and the optional DFlash2 (`212 MiB`, recommended) or Eagle-3 (`51.9 MB`) drafter:

```bash
mkdir -p models/qwen4-lamq-3.5gb models/qwen4

# 1. Main LookAtMyQuant 3.5-10.6GB weights (ple_ngram.bin 6.88 GB + Trellis experts + steering)
hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \
    --local-dir ./models/qwen4-lamq-3.5gb

# 2. Tokenizer GGUF + DFlash2 4-bit drafter (212 MiB, recommended for 2-3x decode speedup)
hf download RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF \
    Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf \
    qwen4-dflash2-q4.pack \
    --local-dir ./models/qwen4

# 3. (Optional) 51.9 MB 4-bit Eagle-3 drafter instead of DFlash2
hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter \
    --local-dir ./models/qwen4-lamq-drafter
```

> **China mirror tip**: Set `HF_ENDPOINT=https://hf-mirror.com` before running `hf download` for fast resumable downloads in Mainland China.

### Option 3: Qwen4-35B-A3B Tarkh-Mobile 96E-Turbo GGUF (for `qwen4_hybrid`)

Uses the same two files from `RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF` (`Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf` + optional `qwen4-dflash2-q4.pack`) downloaded in Step 2 above — no extra conversion required.

Full details, quantization presets, and directory layouts are in [docs/MODELS.md](docs/MODELS.md).

---

## Quick Start

### 1. Build
```bash
# Host GGUF->MC5 converter (any Linux x86_64/ARM64 machine)
make converter

# Pure-CPU ARMv9 SME2+I8MM engine for MiniCPM5
make cpu

# Android Hexagon v81 NPU-First MiniCPM5 engine
make hybrid \
    NDK_LLVM=/path/to/android-ndk/toolchains/llvm/prebuilt/linux-x86_64 \
    GGML_INC=/path/to/ggml/include \
    GGML_LIB=/path/to/ggml-hexagon/lib

# Android Hexagon v81 Qwen4-35B-A3B engines (also needs Tarkh quanta_core headers)
git clone --depth 1 https://github.com/RubenTorney/tarkh.git third_party/tarkh
make qwen4_lamq qwen4_hybrid \
    NDK_LLVM=/path/to/android-ndk/toolchains/llvm/prebuilt/linux-x86_64 \
    GGML_INC=/path/to/ggml/include \
    GGML_LIB=/path/to/ggml-hexagon/lib \
    QWEN4_INC=third_party/tarkh/quanta_core
```
Full toolchain & Hexagon `.so` setup instructions are in [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md).

### 2. Run MiniCPM5 HTTP Server & Connect Claude Code / Pi Agent
```bash
MODEL_PATH=/data/local/tmp/snapmoe/models/minicpm5_v2_q4.mc5 ./scripts/serve_hybrid.sh

# Connect Claude Code (Anthropic Messages API)
export ANTHROPIC_BASE_URL=http://127.0.0.1:18080
export ANTHROPIC_API_KEY=local-snapmoe
claude --model minicpm5-15b-a2.5b

# Connect OpenAI-compatible clients / Pi Agent
export OPENAI_BASE_URL=http://127.0.0.1:18080/v1
export OPENAI_API_KEY=local-snapmoe
```

### 3. Run Qwen4-35B-A3B LAMQ (`qwen4_lamq`) — CLI or OpenAI/Anthropic HTTP Server
```bash
# Live OpenAI & Anthropic HTTP/SSE Server (64K QSA, System-Prompt Checkpoint, Pi Agent / Claude Code)
LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib ./bin/qwen4_lamq \
    --dir ./models/qwen4-lamq-3.5gb \
    --tok-gguf ./models/qwen4/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf \
    --dflash2 ./models/qwen4/qwen4-dflash2-q4.pack \
    --htp-lib ./lib --router-mode fast --kv-type q8q4 \
    --cold-cache-mb 1792 --mid-cores --threads 6 -c 65536 \
    --serve --host 127.0.0.1 --port 18081 --alias qwen4-35b-a3b

# Strict <= 4 GB CLI mode (--cold-cache-mb 384, TotalPhys <= 4,083 MB, Swap=0)
LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib ./bin/qwen4_lamq \
    --dir ./models/qwen4-lamq-3.5gb \
    --tok-gguf ./models/qwen4/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf \
    --dflash2 ./models/qwen4/qwen4-dflash2-q4.pack \
    --htp-lib ./lib --router-mode fast --kv-type q8q4 \
    --cold-cache-mb 384 --threads 6 --chat -n 256 \
    -p "Solve step by step: A train leaves station A at 8:00 AM at 60 km/h..."
```

### 4. Optional: Persistent Android Boot Daemon (Magisk `service.d`)
Copy `scripts/android/mc5_service.sh`, `scripts/android/mc5_supervisor.sh`, and `scripts/android/config.env.example` to `/data/adb/mc5/` and `/data/adb/service.d/` (see [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md)), then manage with:
```bash
./scripts/mc5ctl.sh status   # Check PID, VmRSS, CPU affinity (0-5), and /health
./scripts/mc5ctl.sh restart  # Reload after editing /data/adb/mc5/config.env
./scripts/mc5ctl.sh logs     # Tail service logs
./scripts/mc5ctl.sh stop     # Pause daemon & boot auto-start
```

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — NPU-first hybrid architecture, HTP0 graph fusion, 128K lazy `q8`/`q8q4` KV & dynamic slot pool, and daily-driver scheduling
- [docs/MODELS.md](docs/MODELS.md) — Complete list of supported models (MiniCPM5 & Qwen4-35B-A3B), download links, and `.mc5` conversion presets
- [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md) — Build instructions (`mc5_hybrid`, `qwen4_lamq`, `qwen4_hybrid`), Hexagon runtime setup, and Magisk daemon deployment
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Reproducible real-device benchmarks for MiniCPM5 & Qwen4-35B-A3B + thermal/memory telemetry
- [AGENTS.md](AGENTS.md) — Architecture invariants and development rules for AI agents & contributors

---

## License

[MIT](LICENSE)
