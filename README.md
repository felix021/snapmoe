# SnapMoE

[English](README.md) | [中文](README_CN.md)

> **NPU-first minimal MoE inference engine for Snapdragon phones — up to 875 tok/s prefill, 128K lazy quantized KV (`Q8_0/Q4_0`), 95–99% multi-turn KV prefix reuse, 0% prime-core CPU, OpenAI & Anthropic API verified with Pi Agent & Claude Code.**

SnapMoE is a lightweight, standalone C++17 inference engine built for running sparse Mixture-of-Experts LLMs (currently **MiniCPM5-15B-A2.5B**, 28L / 160 experts / top-16) directly on flagship Snapdragon Android phones (tested on **OnePlus 15 / SM8850**: Oryon Gen 3 CPU + Hexagon v81 HMX NPU + Adreno 840 GPU).

> **Real-World Usability & Thermal Reality**
> With **`Q4_ROW + RHT`** weights (`cos=0.9941`), **`Q8_0` KV cache**, and **static-first prompt normalization + dynamic KV slot pooling (`95.7%–99.0%` prefix reuse)**, SnapMoE **genuinely runs end-to-end coding agent sessions (Pi Agent / OpenAI & Anthropic API)** on a Snapdragon phone — coherent answers, reliable tool calling, zero repetition loops, and `2.7s` auto-reload from zero-power standby (`~5–40 MB` RAM, `0 MB` DSP).
> - **What works well**: Real multi-turn **Pi Coding Agent** sessions, offline Q&A, quick code generation/edits, tool-calling demos, and burst on-demand usage with zero idle drain (`--idle-unload 180`).
> - **Thermal caveat on passively cooled phones**: Even with high KV prefix reuse, a smartphone's passive cooling budget (`~4–5W` sustained) is still far below peak NPU + LPDDR5X inference draw (`~10–14W`). Short-to-medium sessions work smoothly, but running long back-to-back agentic loops (especially `26K+` Claude Code sessions) on a bare daily-driver phone without active cooling (e.g., a semiconductor cooler) will still heat up the device and trigger Android thermal throttling / overheating protection. Treat it as a **working mobile/offline assistant and NPU engineering reference**, not an all-day bare-phone workstation replacement.

---

## Highlights

- **Hexagon v81 HMX NPU-First Pipeline**:
  - Permanent Dense + `F16` Router + exact `Q4_0` QuaRot RHT arena (`666.6 MB`) + double-buffered ping-pong MoE (`113.2 MB`) = **`779.9 MB / 3,180 MB` DSP vmem** (zero watchdog risk).
  - **Mega-Fused 1-Graph Prefill Attention** (`RMSNorm+RHT → QKV+Gate → RoPE → F16 Cast → FlashAttn → Sigmoid → RHT_4096 → O`) for any prompt length `B ≥ 32`.
  - **Cross-layer pipelined MoE** (`ggml_get_rows` on HTP0, overlapping previous chunk scatter and next chunk tile-repack behind HMX compute).
- **Daily-Driver Friendly (手机日常无感常驻)**:
  - All worker threads strictly pinned to mid-cores **`cpu0..5`** — **Prime cores `cpu6..7` stay 100% FREE** for Android UI and foreground apps.
  - **`0.0%` Idle CPU & Zero-Power Standby (`--idle-unload 180`)**: `BurstGuard` enters `condvar` sleep immediately after each request; after 3 minutes of inactivity the daemon unloads weights and closes the Hexagon HTP0 `burst` session (`VmRSS ≈ 40 MB`, `VmSwap = 0 MB`, `DSP = 0 MB`) while keeping `/health`, `/models`, and `/v1/messages/count_tokens` instant (`< 5 ms`), transparently auto-reloading in ~4.5s on the next chat request.
  - **Runaway Thermal Protection**: Exact periodic repetition-loop breaker (`1–128` token cycles) and instant SSE client-disconnect abort prevent runaway 8,192-token generations from overheating the phone.
  - **`0%` GPU contention** (`--no-gpu` default keeps Adreno 840 idle at lowest clock; optional zero-dependency OpenCL backend included in `src/mc5_opencl.h`).
- **128K Context on Mobile RAM (`Q8_0` / `Q8_0+Q4_0` / `Q4_0` Lazy `mmap` KV)**:
  - `mmap(MAP_ANONYMOUS)` lazy allocation = **0 MB KV physical RAM at startup** even with `--ctx 131072`.
  - Default **`q8`** (`14.88 KB/tok`, 1.88× smaller than FP16) keeps both `K` and `V` at full INT8 precision — essential for MiniCPM5's 2-KV-head (16:1 GQA) attention; optional **`q8q4`** (`11.38 KB/tok`) and **`q4`** (`7.88 KB/tok`).
  - Automatically offloads `B=1` decode attention to HTP0 FlashAttention for `ctx ≥ 1024` (**8× faster** attention at 16.8K context).
  - Reclaims freed tail pages immediately on session reset via `madvise(MADV_DONTNEED)`.
- **Adaptive Speculative Decoding**:
  - Built-in adaptive N-gram (`--spec ngram --draft-k 15`, up to **80.0 tok/s** CLI / **62.4 tok/s** live HTTP SSE on code editing) and Self-Speculative layer/expert pruning (`--spec self`).
- **Drop-In OpenAI & Anthropic HTTP/SSE Server**:
  - Zero-dependency HTTP/1.1 + SSE server supporting `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/models`, `/health`, native XML→JSON `tool_use` / `tool_result`.
  - **Dynamic On-Demand KV Slot Pool (`--kv-slots 4`, `--kv-max-mb 1536`) + Static-First Prompt Normalization**: Strips rotating `x-anthropic-billing-header` (`cch=`) hashes, deterministically sorts `<tools>` first, defers volatile uncached system reminders to the latest user turn, and isolates auxiliary short requests (e.g., title/safety checks) into on-demand lazy slots — lifting multi-turn KV prefix reuse from `0.1%` to **`95.7%`** under Claude Code / Pi Agent workloads with automatic LRU eviction under the configured total MB cap.
- **Standalone Pure-CPU Reference Engine Included**:
  - `src/mc5_engine.cpp` (~380 KB single binary) runs on ARMv9 SME2 + I8MM + NEON without Hexagon NPU libraries.

---

## Real-Hardware Benchmarks (OnePlus 15 / SM8850)

All `mc5_hybrid` results measured on real hardware with **Prime cores `cpu6..7` 100% free**, DSP `779.9 MB`, and `0` major faults in steady state:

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

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete breakdown and telemetry.

---

## How to Get Compatible Models (获取可用模型文件)

> **Model weights are NOT stored in this repository.** SnapMoE uses the zero-sub-scale **MC5 v2 (`.mc5`)** binary format with **QuaRot Randomized Hadamard Rotation (RHT)**, converted directly from standard **MiniCPM5-15B-A2.5B GGUF** files via the included `gguf_to_mc5` converter.

### Step 1: Download MiniCPM5-15B-A2.5B Source Weights (GGUF)

Obtain an upstream **MiniCPM5-15B-A2.5B** GGUF containing `F16`, `F32`, `Q6_K`, or `Q4_K` (`Q4_K_M`) tensors:

- **Option A — Direct GGUF Download (Fastest)**:
  Download a `Q4_K_M` (~9.5 GB) or `Q6_K` / `F16` GGUF of `MiniCPM5-15B-A2.5B` from OpenBMB or community mirrors on HuggingFace / ModelScope:
  ```bash
  # Example using huggingface-cli (replace repo/filename with the latest OpenBMB release)
  hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir ./models
  ```
- **Option B — Convert from HuggingFace SafeTensors**:
  Download the official SafeTensors checkpoint (`MiniCPM5-15B-A2.5B`) and convert it to `F16` GGUF using `llama.cpp`:
  ```bash
  python3 /path/to/llama.cpp/convert_hf_to_gguf.py ./MiniCPM5-15B-A2.5B \
      --outfile ./models/minicpm5-15b-a2.5b-f16.gguf --outtype f16
  ```

### Step 2: Build the Converter and Pack into `.mc5`

```bash
make converter

# Recommended for real coding & agent quality (~7.4 GB): All Q4_ROW + RHT (cos=0.9941)
# Avoids Q2_ROW expert repetition loops & hallucinations while decoding 40% faster than q3
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf ./models/minicpm5_v2_q4.mc5 --preset q4 --rht --threads 8

# Smaller coherent preset (~5.7 GB): Q4 dense + Q3_ROW experts + RHT (cos=0.9797)
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf ./models/minicpm5_v2_q3.mc5 --preset q3 --rht --threads 8

# Peak-speed benchmark preset (~4.0 GB): Q4 dense + Q2 experts + RHT (may loop on coding prompts)
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf ./models/minicpm5_v2_q2_rht.mc5 --preset q2 --rht --threads 8
```

Available presets (`q4`, `q3`, `q25h`, `q25`, `q2`) and full conversion details are documented in [docs/MODELS.md](docs/MODELS.md).

---

## Quick Start

### 1. Build
```bash
# Host GGUF->MC5 converter (works on any Linux x86_64/ARM64 machine)
make converter

# Pure-CPU ARMv9 SME2+I8MM engine (runs directly on Linux ARMv9 / chroot)
make cpu

# Android Hexagon v81 NPU-First hybrid engine (requires Android NDK + ggml Hexagon SDK)
make hybrid \
    NDK_LLVM=/path/to/android-ndk/toolchains/llvm/prebuilt/linux-x86_64 \
    GGML_INC=/path/to/ggml/include \
    GGML_LIB=/path/to/ggml-hexagon/lib
```
Full toolchain & Hexagon `.so` setup instructions are in [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md).

### 2. Run NPU-First Server & Connect Claude Code / Pi Agent
```bash
# Launch foreground HTTP server on 127.0.0.1:18080 (128K lazy q8 KV, N-gram spec-decode)
MODEL_PATH=/data/local/tmp/snapmoe/models/minicpm5_v2_q4.mc5 ./scripts/serve_hybrid.sh

# Connect Claude Code (Anthropic Messages API)
export ANTHROPIC_BASE_URL=http://127.0.0.1:18080
export ANTHROPIC_API_KEY=local-snapmoe
claude --model minicpm5-15b-a2.5b

# Connect OpenAI-compatible clients / Pi Agent
export OPENAI_BASE_URL=http://127.0.0.1:18080/v1
export OPENAI_API_KEY=local-snapmoe
```

### 3. Optional: Persistent Android Boot Daemon (Magisk `service.d`)
Copy `scripts/android/mc5_service.sh`, `scripts/android/mc5_supervisor.sh`, and `scripts/android/config.env.example` to `/data/adb/mc5/` and `/data/adb/service.d/` (see [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md)), then manage with:
```bash
./scripts/mc5ctl.sh status   # Check PID, VmRSS, CPU affinity (0-5), and /health
./scripts/mc5ctl.sh restart  # Reload after editing /data/adb/mc5/config.env
./scripts/mc5ctl.sh logs     # Tail service logs
./scripts/mc5ctl.sh stop     # Pause daemon & boot auto-start
```

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — NPU-first hybrid architecture, HTP0 graph fusion, 128K lazy `q8` KV & dynamic slot pool, and daily-driver scheduling
- [docs/MODELS.md](docs/MODELS.md) — How to obtain MiniCPM5-15B-A2.5B GGUF weights, convert to `.mc5`, and choose quantization presets
- [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md) — Build instructions, Hexagon runtime setup, and Magisk persistent daemon deployment
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Reproducible real-device benchmarks & CPU/GPU/NPU/RAM/thermal telemetry
- [AGENTS.md](AGENTS.md) — Architecture invariants and development rules for AI agents & contributors

---

## License

[MIT](LICENSE)
