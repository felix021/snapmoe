# SnapMoE Architecture

SnapMoE is designed around one strict mobile engineering constraint: **run a 15B-A2.5B sparse MoE LLM fast enough for real agentic coding (Claude Code / Pi Agent) while leaving the phone's prime CPU cores and GPU completely free for everyday apps.**

---

## 1. Execution Pipeline (NPU-First Hybrid)

```mermaid
flowchart LR
    In["Prompt / Decode Tokens"] --> Tok["Standard cl100k/Llama-3 BPE<br/>(\p{N}{1,3} + Indent + Newlines)"]
    Tok --> Emb["Q8_ROW Embeddings<br/>(Demand-Paged mmap)"]
    Emb --> Attn["Hexagon v81 HMX NPU<br/>Mega-Fused 1-Graph Attention<br/>(QKV+Gate+RoPE+FlashAttn+RHT4096+O)"]
    Attn --> KV[("Dynamic Lazy mmap 128K KV Pool<br/>Q8_0 K + Q8_0 V (14.9 KB/tok)<br/>1..4 Slots, Cap MB + MADV_DONTNEED")]
    Attn --> ShR["Hexagon v81 HMX NPU<br/>Fused Shared Expert + F16 Router"]
    ShR --> Route["Mid-Cores cpu0..5<br/>NEON Sigmoid + Top-K + Parallel Bucketing"]
    Route --> MoE["Hexagon v81 HMX NPU (Prefill)<br/>Double-Buffered Ping-Pong MoE (2x32E)<br/>ggml_get_rows + Gate/Up/SiLU/RHT512/Down"]
    Route --> MoEDec["Mid-Cores cpu0..5 (Decode B=1..16)<br/>NEON SDOT / I8MM Active Experts"]
    MoE --> LM["Hexagon v81 HMX NPU<br/>LM Head (Q4_0)"]
    MoEDec --> LM
    LM --> Spec["Adaptive Speculative Controller<br/>N-gram (m>=2, dynamic K) / Self-Spec"]
```

---

## 2. Hexagon v81 HMX NPU Design (`src/mc5_htp.h`)

### Fixed DSP Memory Budget (`779.9 MB / 3,180 MB` CDSP Cap)
Staying under 25% of the CDSP virtual memory ceiling eliminates DSP watchdog resets and OOM kills:
- **Permanent Dense + Router + RHT Arena (`666.6 MB`)**:
  - 28L `Q/K/V/Gate/O` (`Q4_0`), `blk.0` dense FFN, 27L Shared Experts, `lm_head`.
  - 27L `F16` MoE Router weights (`~17 MB` total — executes 27L `B=1024` routing in **`8.7 ms`** vs `469 ms` on CPU, **54× faster**).
  - Exact `Q4_0` `RHT_512` (`cos = 0.9999909`) and `RHT_4096` matrices so QuaRot Hadamard rotations run natively on HMX without CPU round-trips.
- **Double-Buffered Ping-Pong MoE Arena (`113.2 MB`)**:
  - `2 × PP_CHUNK` (`PP_CHUNK = 32` experts per buffer -> 5 chunks = 160 experts).
  - `PP_CHUNK = 32` fits Hexagon v81's 8 MB VTCM better than larger chunks (saving 260 MB DSP RAM and running 205 ms faster across 27L).
  - Each chunk executes in **1 single HTP0 graph**: `ggml_get_rows(x_layer_htp, ik)` + `Gate` + `Up` + `SiLU` + `Mul` + `RHT_512` + `Down`.
  - Dual `allocr_pp[2]` + cross-layer prefill overlaps **both** `scatter(prev)` and `fill(next)` behind `htp(cur)` (`gather = 0.001s`, `fill0 = 0.000s`).

### Three-Tier Attention Dispatch
1. **Prefill `pos0 == 0, B ≥ 32` (`run_mega_attn_prefill`)**: Pads internally to `B_pad = (B+31)&~31` so **100% of arbitrary-length prompts** run in 1 HTP0 graph (eliminating 3.76 GB Q/Gate CPU copies), writing K/V directly to the quantized lazy `KvCache`.
2. **Multi-turn / Chunked Prefill `pos0 > 0, B ≥ 32` (`run_flash_attn_and_o`)**: Parallel NEON dequantizes only the active layer's `0..total_seq` KV into HTP0 scratch; `safe_prefill_chunk` caps `B` so `Mt <= 64 MB` up to `128K`.
3. **Speculative Verify (`4 ≤ B ≤ 16, seq ≥ 256`) & Long-Context Decode (`B = 1, seq ≥ 1024`) (`run_flash_attn_verify`)**: Lightweight HTP0 FlashAttention + `Sigmoid(Gate)*O` without `RHT_4096` — runs `28L @ ctx=2048 B=16` in **`15.2 ms`** (**10.4×** faster than CPU) and cuts `16.8K B=1` attention from `327 ms` → **`40.9 ms`** (**8.0×** faster). Short-context `B < 4` uses direct NEON `SDOT` quantized GQA (`src/mc5_kv.h`).

---

## 3. 128K Lazy Quantized KV Cache (`src/mc5_kv.h`)

MiniCPM5 uses GQA 16:1 (`Hkv = 2`, `HD = 128`) with `rope_freq_base = 5,000,000`, supporting **128K (131,072)** natively:

| KV Mode | Bytes / Token (28L) | 32K Full | 64K Full | 128K Full | Startup RSS (`mmap`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `f16` | 28.00 KB | 896 MB | 1,792 MB | 3,584 MB | **0 MB** |
| **`q8`** (Default) | **14.88 KB** (1.88× smaller) | **476 MB** | **952 MB** | **1,904 MB** | **0 MB** |
| `q8q4` | 11.38 KB (2.46× smaller) | 364 MB | 728 MB | 1,456 MB | **0 MB** |
| `q4` | 7.88 KB (3.56× smaller) | 252 MB | 504 MB | 1,008 MB | **0 MB** |

### Why `q8` (`Q8_0 K + Q8_0 V`) Is Default
- **Keys (`K`) feed into `softmax(Q·Kᵀ/√d)`**: Exponential amplification makes `K` sensitive to 4-bit quantization noise across long contexts. `Q8_0` (group-32, 256 levels) preserves attention weights accurately.
- **Values (`V`) on 2-KV-Head GQA (`Hkv = 2`)**: Because MiniCPM5 compresses all 32 attention heads onto just 2 KV heads, symmetric 4-bit `Q4_0 V` (only 15 levels) can degrade system-prompt recall on long coding-agent prompts. Keeping `V` at `Q8_0` matches `FP16` fidelity while still cutting KV memory and bandwidth by **1.88×**.
- **Dynamic On-Demand KV Slot Pool (`--kv-slots 4`, `--kv-max-mb 1536`)**: Starts with 1 lazy slot (`0 MB` physical RAM) and allocates extra slots only when an interleaved auxiliary request (e.g., title generation or health probe) would otherwise clobber the main conversation's cached prefix. When total live KV exceeds `--kv-max-mb`, the LRU inactive slot is reclaimed immediately via `madvise(MADV_DONTNEED)`.
- **Static-First Prompt Normalization (`src/mc5_server.h`)**: Strips per-turn rotating billing headers (`x-anthropic-billing-header: ... cch=`), deterministically sorts `<tools>` first, and defers volatile uncached system reminders (`<system-reminder>`, timestamps, `gitStatus`) to the latest `user` message — raising multi-turn KV prefix cache reuse from `0.1%` to **`95.7%–99.0%`**.

---

## 4. Android / ColorOS Memory, Idle Standby & Thermal Politeness

1. **Anti-ColorOS-Eviction Loader (`--ram-mb`)**: ColorOS's `memory.force_shrink_file` aggressively evicts `MAP_PRIVATE` file page cache down to ~1.8 GB even when RAM is available. SnapMoE parallel-`pread`s up to `--ram-mb` of MoE layers into anonymous RAM and calls `POSIX_FADV_DONTNEED` on the file cache, plus `MADV_DONTNEED` on the 640 MB host Dense page cache after `htp.init()`.
2. **Prime-Core Isolation**: All threads are pinned to `cpu0..5` (`Cpus_allowed_list: 0-5`); Prime cores `cpu6..7` remain 100% available for Android UI/apps.
3. **`BurstGuard` & Zero-Power Idle Unload (`--idle-unload 180`)**: Busy-waits briefly ONLY inside `forward()`, immediately sleeping on `condvar` (`0.00%` idle CPU). After 180s of inactivity, `unload()` frees pinned weights, unmaps the model, and shuts down the Hexagon HTP0 `burst` session (`VmRSS ≈ 5–40 MB`, `DSP = 0 MB`), transparently auto-reloading in **`~2.7s`** on the next chat request.
4. **Runaway Repetition Breaker & SSE Client-Abort**: `detect_rep_loop()` catches periodic `1–128` token loops early, and write errors on disconnected SSE sockets abort generation immediately.
5. **Adaptive Speculative Decoding**:
   - **N-gram (`--spec ngram --draft-k 15`)**: Requires `m ≥ 2` token suffix matches (avoiding noisy single-space false triggers), scales draft length dynamically (`cur_k` grows up to `draft_k` on hits, shrinks on misses).
   - **Self-Speculative (`--spec self`)**: Drafts with reduced active experts (`--draft-topk 2`) and middle-layer skipping (`--draft-skip 2`), verified in one exact `top-16` forward pass.
