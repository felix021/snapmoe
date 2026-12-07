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

## 5. Recommended `Q4_ROW + Q8_0 KV` Quality & Real Coding-Agent Verification

### Quantization Quality A/B Test (Pure CPU Reference & NPU `mc5_hybrid`)

| Preset | File Size | `写个快排` (17-tok prompt) | Pi 1.7K Sys Prompt + Tools | 1023-tok Decode (`--ram-mb 2800`) |
| :--- | :--- | :--- | :--- | :--- |
| **`q4`** (Rec., `cos=0.9941`) | 7.45 GB | **3 clean Python versions + complexity table + Timsort Q&A** | **Coherent, valid `bash` tool call** | **18.44 tok/s** (zero loops) |
| `q3` (`cos=0.9797`) | 5.67 GB | Clean code, slightly verbose across languages | Coherent, valid `bash` tool call | 13.21 tok/s (`Q3_ROW` unpack slower) |
| `q25h` (`gu=Q2, dn=Q4`) | 5.40 GB | Hallucinates author + infinite repetition loop | Unstable | Loops |
| `q25` (`gu=Q2, dn=Q3`) | 4.80 GB | Infinite section repetition (`2.1 -> 2.2 -> ...`) | Hallucinated URL + loops | Loops |

### `--ram-mb` Anti-Eviction Pinning Sweep on `Q4_ROW + Q8_0 KV` (Cold Page Cache, `threads=6`, `cpus=0-5`)

| `--ram-mb` | Pinned MoE Layers | Cold Load | `B=2048` Prefill | Short Prompt TTFT (`17 tok`) | 256-tok Decode (`写个快排`) | `VmRSS` (Load → Decode) | Total Phys (+0.78 GB DSP) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`2800`** (Default) | `11/27` (`2.79 GB`) | `2.81 s` | `413.9 tok/s` (`4.95s`) | `1.57 s` | `17.58 tok/s` | `2.97 → 5.91 GB` | `~3.75 → 6.69 GB` |
| **`4000`** (Sweet Spot) | `16/27` (`4.06 GB`) | `3.56 s` | **`493.1 tok/s`** (`4.15s`, +19%) | `1.09 s` | **`20.66 tok/s`** (+18%) | `4.18 → 6.38 GB` | `~4.96 → 7.16 GB` |
| **`5000`** | `20/27` (`5.07 GB`) | `4.13 s` | `508.4 tok/s` (`4.03s`, +23%) | `0.93 s` | `21.35 tok/s` (+21%) | `5.14 → 6.66 GB` | `~5.92 → 7.44 GB` |
| **`7000`** (Full 27/27L) | `27/27` (`6.85 GB`) | `5.33 s` | **`601.7 tok/s`** (`3.40s`, **+45%**) | **`0.57 s`** (**2.8× faster**) | **`22.46 tok/s`** (+28%) | `6.83 → 6.73 GB` | `~7.61 GB` (touches ~200 MB zRAM on 16 GB phone) |

- **Takeaway**: `2800 MB` keeps standby/reload fast (`2.8s`) and avoids killing background Android apps; `4000 MB` delivers the largest jump per GB (`+19%` prefill / `+18%` decode, zero zRAM); `7000 MB` pins all 27/27 layers and hides 100% of CPU tile-repack behind HTP0 compute (`ovl=1.21s < htp=1.39s` → **`601.7 tok/s`** prefill, `0.57s` TTFT) at the cost of tighter RAM headroom on 16 GB devices.

### Live End-to-End Pi Agent & KV Prefix Reuse Telemetry (`q4`, `kv=q8`, `127.0.0.1:18080`)

```text
[mc5-idle] Auto-reloaded model + HTP0 in 2.69s (VmRSS=2937 MB)
[http] POST /v1/chat/completions | slot=0/1 kv=25.1/1536MB | in=1710 (reuse=0,    pp=1710 @ 352.8 t/s) | out=20  @  7.9 t/s | tools=0
[http] POST /v1/chat/completions | slot=0/1 kv=25.7/1536MB | in=1748 (reuse=1730, pp=18   @  21.3 t/s) | out=21  @  9.2 t/s | tools=1
[http] POST /v1/chat/completions | slot=0/1 kv= 4.3/1536MB | in=163  (reuse=0,    pp=163  @  54.2 t/s) | out=130 @ 23.3 t/s | tools=0
```

- **Prefix Reuse Upgrade**: Static-first prompt normalization + dynamic KV slot pooling lifted multi-turn KV prefix reuse from **`0.1%`** (`reuse=34 / 28,488` on raw Claude Code requests before normalization) to **`95.7%`** (Claude Code synthetic multi-turn with rotating `cch=`, shuffled tools, and interleaved title requests) and **`99.0%`** (`1730 / 1748` on live Pi Agent Turn 2).
- **Thermal Reality on Passively Cooled Phones**: While SnapMoE now genuinely runs end-to-end coding agent sessions cleanly (verified live in Pi Agent), smartphone thermal physics still apply — sustained multi-turn NPU + LPDDR5X inference draws `~10–14W` against a bare phone's `~4–5W` passive dissipation limit. Short-to-medium sessions and intermittent offline use run smoothly (with `--idle-unload 180` dropping idle power to zero), whereas continuous heavy agent loops without an external cooler will still heat up the device and trigger thermal throttling / protection.

---

## 6. Qwen4-35B-A3B LookAtMyQuant 3.5–10.6 GB (`qwen4_lamq`, Cold Page Cache)

All tests below ran on **OnePlus 15 (SM8850)** after `sync; echo 3 > /proc/sys/vm/drop_caches`, with `KV=q8q4` (`8.125 KB/tok`), `--threads 6`, `DSP = 2,330 MB`, and `Swap = 0 MB`:

### Prefill Optimization Progression (P0 Tiled `i8mm` FlashAttn + P1 Native QSA + P2 Key-Head-Shared GDN)

| Prompt Length | RAM Tier | Before (Baseline) | After (P0+P1+P2) | Gain | Physical Memory (`TotalPhys`) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1K (`1,024 tok`)** | **Strict 4 GB** (`cache=416M`) | `149.2 tok/s` | **`214.25 tok/s`** | **+43.6%** | **`4,054 MB`** (`Swap=0`) | Strictly `≤ 4,096 MB` |
| **4K (`4,096 tok`)** | 6 GB (`cache=1792M`) | `117.7 tok/s` | **`166.0 tok/s`** cold / **`149–151`** warm | **+41.0%** | `~5.3 GB` (`Swap=0`) | 4.5K NIAH (`4,482 tok`) exact recall (`DELTA-9472-OMEGA`) |
| **8K (`8,192 tok`)** | 6 GB (`cache=1792M`) | — | **`135.44 tok/s`** | — | `~5.4 GB` (`Swap=0`) | Native Qwen4 QSA Sparse Attention (`budget=2048`) |

### Speculative Decoding A/B: Static `--draft-conf 0.50` vs `LamqDraftPolicy` + 2-Branch Tree + Dynamic Vocab

| Workload | RAM Tier | Mode | Acceptance `acc` | `avg tok/step` | Decode Speed | Telemetry (`chain/tree/b_wins/lk/dyn`) | `TotalPhys` (`VmRSS + DSP`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Python `quicksort`** (`fast`, 96 tok) | 6 GB | No Spec (`--spec-k 0`) | — | `1.00` | `8.45 tok/s` | — | `5,164 MB` (`Swap=0`) |
| **Python `quicksort`** (`fast`, 192 tok) | 6 GB | Static `conf=0.50` | `56.1%` | `4.26` | `18.59 tok/s` | — | `5,389 MB` (`Swap=0`) |
| **Python `quicksort`** (`fast`, 192 tok) | 6 GB | **New Full Suite** | **`76.4%`** (+20.3 pp) | **`5.79`** | **`25.57 tok/s`** (**+37.5%**) | `27 / 2 (0) / 0 / dyn=3` | `5,378 MB` (`Swap=0`) |
| **Chinese Tech Q&A** (`stock`, 192 tok) | 6 GB | Static `conf=0.50` | `27.9%` | `1.91` | `7.64 tok/s` | — | `5,385 MB` (`Swap=0`) |
| **Chinese Tech Q&A** (`stock`, 192 tok) | 6 GB | **New Full Suite** | **`58.6%`** (+30.7 pp) | **`2.97`** | **`10.46 tok/s`** (**+36.9%**) | `47 / 7 (1) / 10 / dyn=35` | `5,389 MB` (`Swap=0`) |
| **Math `--chat`** (`fast`, 192 tok) | 4 GB (`416M`) | Static `conf=0.50` | `59.7%` | `4.15` | `14.44 tok/s` | — | `4,146 MB` (`Swap=0`) |
| **Math `--chat`** (`fast`, 192 tok) | 4 GB (`416M`) | **New Full Suite** | **`65.3%`** (+5.6 pp) | **`4.30`** | **`14.52 tok/s`** | `39 / 4 (1) / 1 / dyn=5` | `4,105 MB` (`Swap=0`) |
| **Math `--chat`** (`fast`, 256 tok) | **Strict 4 GB** (`384M`) | **New Full Suite** | **`71.4%`** | **`4.65`** | **`15.57 tok/s`** | `50 / 3 (0) / 1 / dyn=6` | **`4,083 MB`** (`Swap=0`, `≤ 4,096 MB`) |
| **English Prose** (`fast`, 192 tok) | 6 GB | Static `conf=0.50` | `48.8%` | `2.65` | `10.68 tok/s` | — | `5,395 MB` (`Swap=0`) |
| **English Prose** (`fast`, 192 tok) | 6 GB | **New Full Suite** | `37.1–42.8%` | `2.42–2.70` | `9.45–10.44 tok/s` | `64 / 12 (4) / 1 / dyn=13` (**33.3% B-win**) | `5,397 MB` (`Swap=0`) |

### Live Pi Agent HTTP/SSE Tool-Calling Telemetry (`qwen4_lamq --serve -c 65536`, `127.0.0.1:18081`)

```text
[lamq-http] Listening on http://127.0.0.1:18081 (alias=qwen4-35b-a3b ctx=65536 sys_ckpt=1 policy=1 tree=1)
[http] POST /v1/chat/completions | in=1356 (reuse=0, pp=1356 @ 105.9 t/s) | out=197 @ 12.7 t/s | spec=156/288 | tools=1 | finish=tool_calls | VmRSS=3440MB TotalPhys=5770MB
[http] POST /v1/chat/completions | in=1596 (reuse=1335, pp=261 @ 94.6 t/s) | out=212 @ 16.6 t/s | spec=171/215 | tools=0 | finish=stop | VmRSS=3157MB TotalPhys=5487MB
```

- Turn 1 invoked the Pi Agent `write` tool cleanly to create `qsort.py` (bug-free 3-way quicksort) and snapshotted the static 1,335-token system+tools GDN+PLE+QSA state (~63 MB).
- Turn 2 reused **83.6% (`1,335 / 1,596`)** of the prompt directly from the System-Prompt Checkpoint, hitting **`16.6 tok/s`** live SSE (`79.5%` DFlash2 acceptance) at **`5,487 MB` TotalPhys (`Swap=0`)**.

---

## 7. Qwen4-35B-A3B Native Lossless EXL3-16GB (`qwen4_lamq`, 2.67 bpw, `KL = 0.0388`, `Top-1 = 94.26%`)

All measurements below ran on **OnePlus 15 (SM8850)** with `--router-mode stock`, `--cold-cache-mb 1024`, **Full 248,320-vocab `Q8_0` LM Head on Hexagon v81 HMX (`Total DSP = 2,709 MB / 3,180 MB`)**, zero secondary quantization on all `40×256` EXL3 (`mcg`) routed experts, and `--idle-unload-sec 300`:

| Workload | Measured Speed | Acceptance / Hit Rate | Physical Memory (`VmRSS + DSP`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **1K Real Prefill (`1,024 tok`, `--mid-cores 6T`)** | **125.71–131.27 tok/s** (warm) / **97.43 tok/s** (cold) | `hot_lm = 100%` (`htp_lm = 8 ms`) | `5,229 MB` (`Swap=0`, `majflt=0`) | 64 KB L1D-resident fixed-scale (`d=0.42`, `cos=0.9948`) `W_hat → HTP0 Q4_0` LUT transcoder (`1.45–1.67 ms/expert` 1-core) + ready-first stealing + `--io-threads 8` (`htp_moe = 4.10–4.35 s`, **3.25×** over initial scalar transcoder's `40.44 tok/s`) |
| **1K Real Prefill (`1,024 tok`, All-Core `8T`)** | **133.81 tok/s** (warm) / **91.40 tok/s** (cold) | `hot_lm = 100%` (`htp_lm = 8 ms`) | `5,224 MB` (`Swap=0`, `majflt=0`) | `htp_moe = 3,975 ms`, `attn = 1,354 ms`, `cold_io = 7.64 GB` (`stall = 677 ms`) |
| **Python `quicksort` Decode (`--chat`, idle phone)** | **10.41 tok/s** (`1024 MB` cold, `6T mid`) | **`80.0%`** (`5.13 tok/step`), `hot_lm = 191/191` | **`5,070 MB`** (`Swap=0`) | Zero-Weight-Hadamard NEON `mcg` (`vpaddq_f16`), `2.29 ms/expert` 1-core `B=1` |
| **Chinese Train Math (`--chat`, idle phone)** | **6.97 tok/s** (`1024 MB` cold, `6T mid`) | `51.7%` (`2.70 tok/step`), **`hot_lm = 196/197 (99.5%)`** | `5,083 MB` (`Swap=0`) | 100% clean Chinese + LaTeX + exact math via Full 248K `Q8_0` LM Head |
| **Idle Auto-Standby (`--idle-unload-sec 300`)** | **0.0% CPU / 0 mW NPU** | Freed in **`274 ms`** | **`13 MB` VmRSS + `0 MB` DSP** | **99.7% memory released**; transparent auto-wake in **`3.27–5.04 s`** on next HTTP request |

### Live 3-Turn Pi Agent Coding + Execution Telemetry (`qwen4_lamq --serve -c 65536`, `127.0.0.1:18081`)

```text
[lamq-http] Idle standby after 300s (freed in 274ms) | VmRSS=13MB DSP=0MB
[lamq-http] Waking engine from idle standby...
[lamq-http] Awake in 5.04s | VmRSS=1067MB DSP=2709MB TotalPhys=3776MB
[http] POST /v1/chat/completions | in=1417 (reuse=0,    pp=1417 @ 26.6 t/s) | out=604 @ 7.9 t/s | spec=482/630 (76.5%) | tools=1 (write) | finish=tool_calls | VmRSS=1956MB TotalPhys=4665MB
[http] POST /v1/chat/completions | in=2131 (reuse=1335, pp=796  @ 30.3 t/s) | out=30  @ 6.1 t/s | spec=22/36   (61.1%) | tools=1 (bash)  | finish=tool_calls | VmRSS=2397MB TotalPhys=5106MB
[http] POST /v1/chat/completions | in=2182 (reuse=1335, pp=847  @ 32.9 t/s) | out=107 @ 4.9 t/s | spec=67/146  (45.9%) | tools=0         | finish=stop       | VmRSS=2341MB TotalPhys=5050MB
```

- Transparently woke from **`13 MB` / `0 MB DSP`** standby, wrote a bug-free Lomuto quicksort with 7 edge-case assertion groups via `write` (`76.5%` DFlash2 acceptance), executed `python3 /tmp/test_exl3_qs.py` via `bash` (`All quick sort tests passed!`), and delivered a concise Chinese summary.
