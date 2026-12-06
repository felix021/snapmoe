# Real-Hardware Benchmarks (OnePlus 15 / SM8850)

All numbers below are real measurements collected on a **OnePlus 15** (Snapdragon 8 Elite Gen 5 / SM8850: 6× Oryon mid-cores `cpu0..5` + 2× Oryon prime cores `cpu6..7`, Hexagon v81 HMX NPU, Adreno 840 GPU, 15.5 GB LPDDR5X RAM, ColorOS Android 15) running **MiniCPM5-15B-A2.5B** (`28L, 160E, top-16`).

---

## 1. Prefill Throughput (Pure Hexagon v81 NPU, Prime Cores `6..7` 100% Free)

| Engine & Model | Prompt Type | Length | `--exp-mass` | Prefill Speed | Breakdown (`dense / attn / moe`) | `VmRSS` | `majflt` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MC5 v5 Hybrid** (`q2_rht`) | Synthetic benchmark | `1,024 tok` | `1.0` (exact top-16) | **558.1 tok/s** (`1.835s`) | — | 3.65 GB | 0 |
| **MC5 v5 Hybrid** (`q2_rht`) | Synthetic benchmark | `2,048 tok` | `1.0` (exact top-16) | **795.6 tok/s** (`2.574s`) | `0.21s / 0.66s / 1.70s` | 3.65 GB | 0 |
| **MC5 v5 Hybrid** (`q2_rht`) | Synthetic benchmark | `3,072 tok` | `1.0` (exact top-16) | **811.9 tok/s** (`3.784s`) | `0.28s / 1.20s / 2.30s` | 3.65 GB | 0 |
| **MC5 v5 Hybrid** (`q2_rht`, warm) | Real C++ source + CN Q&A | `2,301 tok` | `0.85` | **875.6 tok/s** (`2.628s`) | `0.23s / 0.79s / 1.60s` | 3.68 GB | 0 |
| **MC5 v5 Hybrid** (`q2_rht`, warm) | Real C++ source + CN Q&A | `2,937 tok` | `0.85` | **827.8 tok/s** (`3.548s`) | `0.33s / 1.21s / 2.01s` | 3.71 GB | 0 |
| **MC5 v5 Hybrid** (`q25`, warm) | Real C++ source + CN Q&A | `2,301 tok` | `0.88` | **637.0 tok/s** (`3.612s`) | `0.51s / 0.96s / 2.14s` | 3.66 GB | 0 |
| *Baseline: MC5 v4 Pure-CPU (6T incl. Prime)* | Synthetic benchmark | `512 tok` | `1.0` | *285–307 tok/s* (throttled 42°C) | — | 3.1–4.4 GB | — |

---

## 2. Speculative Decode & Verify Throughput (Prime Cores `6..7` 100% Free)

### Verify Roofline (`ctx = 2,048`, `minicpm5_v2_q2_rht.mc5`, HTP0 FlashAttn `15.2 ms`)

| Batch `B` | Step Latency | Throughput (@100% acc) | Throughput (@75% acc) |
| :--- | :--- | :--- | :--- |
| `B = 1` (Pure AR) | `43.76 ms` | `22.9 tok/s` | — |
| `B = 4` | `80.82 ms` | `49.5 tok/s` | `37.1 tok/s` |
| `B = 8` | `102.83 ms` | **77.8 tok/s** | **58.4 tok/s** |
| `B = 12` | `128.56 ms` | **93.3 tok/s** | **70.0 tok/s** |
| `B = 16` | `141.42 ms` | **113.1 tok/s** | **84.9 tok/s** |

### End-to-End Speculative Decoding (Real Tasks)

| Task & Mode | Model | Acceptance / Tokens per Step | End-to-End Speed | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **C++ Code Edit (`--spec ngram -k 15`, CLI)** | `q2_rht` | `95.3%` (`12.68 tok/step`) | **80.04 tok/s** (`243 tok / 3.04s`) | 100% exact char-for-char |
| **C++ Code Edit (`--spec ngram -k 15`, HTTP SSE)** | `q25` | Live SSE streaming | **62.4 tok/s** (`243 tok`) | 100% exact char-for-char |
| **Open-Ended Chinese (`--spec self -k 4 --draft-topk 2 --draft-skip 2`)** | `q2_rht` | `51.6%` (`3.00 tok/step`) | Fluent Chinese | Verified 2/16 expert draft |

---

## 3. 128K Lazy Quantized KV Cache & 16.8K Needle-in-a-Haystack

Hidden target `SECRET_DEPLOY_TOKEN = "ORION-8492-DELTA"` placed at ~30% depth inside **16,868 tokens** of real C++ source code (`minicpm5_v2_q25.mc5`, `-c 131072`):

| KV Mode & Attention Path | Startup `VmRSS` (`128K`) | Post-16.8K `VmRSS` | Prefill (16.8K) | Pure AR `B=1` Decode @ 16.8K | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `q8q4` (CPU NEON `B=1` attn) | 3,486 MB | 3,094 MB | 397.8 tok/s | 2.37 tok/s (`attn=327 ms/tok`) | **Exact (`ORION-8492-DELTA`)** |
| `q4` (CPU NEON `B=1` attn) | 3,486 MB | 3,296 MB | 260.4 tok/s | 2.04 tok/s (`attn=391 ms/tok`) | **Exact (`ORION-8492-DELTA`)** |
| **`q8q4` + HTP0 FlashAttn `B=1` (`--ram-mb 2600`)** | **2,777 MB** | **3,524 MB** | 374.9 tok/s | **9.96 tok/s** (`attn=40.9 ms/tok`, **8× faster attn**) | **Exact (`ORION-8492-DELTA`)** |

---

## 4. Persistent HTTP Server & Daily-Driver Telemetry (`127.0.0.1:18080`)

| Metric | Idle State | Active Inference (HTTP SSE) |
| :--- | :--- | :--- |
| **API Verification Suite** | — | **8/8 Passed** (`/health`, `/v1/models`, `/v1/messages/count_tokens`, OpenAI non-stream & SSE, Anthropic `tool_use` XML→JSON, multi-turn `tool_result` SSE with **87.8% KV prefix cache reuse**) |
| **Prime CPU (`cpu6..7`)** | **0.0%** (unpinned, 100% free) | **0.0%** (15/15 threads locked to `Cpus_allowed_list: 0-5`) |
| **Mid-Core CPU (`cpu0..5`)** | **0.0%** (0 ticks / 2s) | ~477% / 600% during burst; drops back to **0.0%** immediately after reply |
| **Adreno 840 GPU** | **0%** (`gpubusy: 0/0`, `222 MHz`) | **0%** (`gpubusy: 0/0`, `222 MHz`) |
| **Hexagon v81 NPU** | `779.9 MB / 3,180 MB` DSP vmem | Burst HMX execution (`Dense + Router + FlashAttn + MoE`) |
| **Host RAM (`VmRSS`)** | `3,061 MB` (`5–40 MB`, `0 MB` Swap/DSP after `--idle-unload`) | `3,091 MB` (short chat) / `3,524 MB` (16.8K active context) |
| **Battery Thermal Delta** | `39.1°C` (fresh) / `42.2°C` (post-3×16.8K stress) | `+0.0°C` to `+0.2°C` on short API bursts; **hits thermal protection (`>43°C+`) under multi-minute 26K–28K Claude Code loops** |

---

## 5. Real-World Claude Code Stress Test & Thermal Limits (Honest Findings)

When connected to a real **Claude Code** session on a passively cooled OnePlus 15 (no external cooler):
```text
POST /v1/messages | in=26656 (reuse=21, pp=26635 @ 199.5 t/s) | out=27  @ 2.1 t/s | tools=1
POST /v1/messages | in=28488 (reuse=34, pp=28454 @ 104.3 t/s) | out=194 @ 4.7 t/s | tools=0 [REP-LOOP-STOP]
```
- Tool calling (`tools=1`), idle unload (`VmRSS=5 MB, DSP=0 MB`), transparent auto-reload (`4.17s`), and repetition-loop breaking (`[REP-LOOP-STOP]`) all functioned as designed.
- **Bottleneck**: Dynamic system headers in Claude Code invalidated KV prefix reuse (`reuse=34 / 28,488`), forcing back-to-back ~27K–28K prefills (~7 minutes of continuous ~10–14W NPU + LPDDR5X load), which exceeds a passively cooled phone's ~4–5W sustained thermal dissipation envelope and triggers Android thermal protection.
- **Takeaway**: SnapMoE is well-suited as an **engineering demo, NPU/MoE reference implementation, and short-burst offline assistant**, rather than a sustained bare-phone daily replacement for heavy cloud-scale coding agents.
