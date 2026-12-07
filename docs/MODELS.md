# Obtaining & Converting Models for SnapMoE (获取与转换可用模型)

SnapMoE does **not** bundle model weights in this repository. It currently supports **four model tracks** across two MoE families:

1. **MiniCPM5-15B-A2.5B** (`mc5_hybrid` / `mc5_engine`) — converted from standard GGUF into SnapMoE's **MC5 v2 (`.mc5`)** format via `gguf_to_mc5`.
2. **Qwen4-35B-A3B EXL3-16GB (2.67 bpw, Recommended Quality)** (`qwen4_lamq`) — native lossless ExLlamaV3 (`mcg` codebook, `KL = 0.0388`, `Top-1 = 94.26%`) packed byte-for-byte via `scripts/pack_exl3_to_lamq.py`, reusing the zero-RAM `O_DIRECT` 6.3 GB Layer-1 PLE table + Full 248K `Q8_0` LM Head on Hexagon v81 HMX.
3. **Qwen4-35B-A3B LookAtMyQuant 3.5–10.6 GB** (`qwen4_lamq`) — ultra-low-RAM (`≤ 4 GB` or `6 GB` tier) Trellis + `O_DIRECT` 6.88 GB PLE format loaded directly from HuggingFace files.
4. **Qwen4-35B-A3B Tarkh-Mobile 96E-Turbo GGUF** (`qwen4_hybrid`) — pruned 96-expert mobile GGUF loaded directly with OpenAI/Anthropic HTTP server support.

---

## 1. Supported Model Architectures

| Model Track | Architecture | Engine Binary | Format |
| :--- | :--- | :--- | :--- |
| **MiniCPM5-15B-A2.5B** | 28L (`1` dense + `27` MoE), `d=2048`, `32` Q / `2` KV heads (GQA 16:1), `head_dim=128`, gated attention, `160` experts / `top-16` + `1` shared, vocab `130,560`, native **128K** context | `mc5_hybrid` / `mc5_engine` | `.mc5` (MC5 v2) |
| **Qwen4-35B-A3B (EXL3-16GB, 2.67 bpw)** | 40L Hybrid MoE (`30` GDN + `10` Full-Attn w/ Native QSA + Layer-1 `160M`-row PLE), `256` experts / `top-8`, **Full 248,320-vocab `Q8_0` LM Head on HTP0**, `KL=0.0388 / Top-1=94.26%` | `qwen4_lamq` | Native Lossless EXL3 (`mcg`) + `O_DIRECT` cold blobs & PLE |
| **Qwen4-35B-A3B (LookAtMyQuant 3.5–10.6 GB)** | 40L Hybrid MoE (`30` Gated DeltaNet + `10` Full Attention with Native QSA Sparse Indexer + Layer-1 `160M`-row N-gram PLE), `d=2048`, `HC=4`, `256` experts / `top-8` + `1` shared, vocab `248,320`, `q8q4`/`q4` lazy KV (**64K–128K**) | `qwen4_lamq` | LAMQ SafeTensors + `.bin` (`O_DIRECT`) |
| **Qwen4-35B-A3B (Tarkh-Mobile 96E-Turbo)** | 40L Hybrid MoE pruned to `96` experts (`4.74 GiB` active + `5.36 GiB` Flash PLE) | `qwen4_hybrid` | GGUF + optional `.pack` |

---

## 2. MiniCPM5-15B-A2.5B: Obtaining GGUF & Converting to `.mc5`

`gguf_to_mc5` reads standard GGUF v3 files containing **`F32`**, **`F16`**, **`Q4_K`**, or **`Q6_K`** tensors (e.g., `F16`, `Q6_K`, or `Q4_K_M` GGUF).

> **Tip**: Converting from `F16` or `Q6_K` GGUF avoids double-quantization error; converting from `Q4_K_M` GGUF (~8.5–9.5 GB) with `--preset q4 --rht` (`cos=0.9941`) preserves near-lossless coding & agent quality, whereas `--preset q25`/`q25h`/`q2` (`Q2_ROW` on expert `gate_proj/up_proj`) are speed/memory presets that can hallucinate or fall into repetition loops on real multi-turn coding prompts.

### Method A: Download a Pre-Converted GGUF (HuggingFace / ModelScope)

```bash
mkdir -p models

# HuggingFace (check OpenBMB's official MiniCPM5-15B-A2.5B GGUF repo for exact filename)
pip install -U huggingface_hub
hf download openbmb/MiniCPM5-15B-A2.5B-GGUF \
    MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
    --local-dir ./models

# Or ModelScope (faster in Mainland China)
pip install -U modelscope
modelscope download --model OpenBMB/MiniCPM5-15B-A2.5B-GGUF \
    MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
    --local_dir ./models
```

### Method B: Convert from Official HuggingFace SafeTensors

If you have the official SafeTensors checkpoint (`OpenBMB/MiniCPM5-15B-A2.5B`):

```bash
# Clone llama.cpp (only convert_hf_to_gguf.py is needed)
git clone --depth 1 https://github.com/ggerganov/llama.cpp.git
python3 llama.cpp/convert_hf_to_gguf.py ./MiniCPM5-15B-A2.5B \
    --outfile ./models/minicpm5-15b-a2.5b-f16.gguf \
    --outtype f16
```

---

## 3. Converting GGUF → MC5 v2 (`.mc5`)

Build the standalone multi-threaded converter (requires only `g++`, zero external dependencies):

```bash
make converter
```

Run conversion (applies deterministic **QuaRot Randomized Hadamard Rotation** + MSE-optimal clipping + zero-sub-scale 32-row strip packing):

```bash
# Recommended for real coding & agent quality: All Q4_ROW + RHT (~7.4 GB, cos=0.9941)
# Near-lossless vs Q4_K_M, zero repetition loops, AND 40% faster decode than q3!
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
    ./models/minicpm5_v2_q4.mc5 --preset q4 --rht --threads 8

# Smaller coherent preset: Uniform Q3_ROW + RHT (~5.7 GB, cos=0.9797)
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
    ./models/minicpm5_v2_q3.mc5 --preset q3 --rht --threads 8

# Speed-benchmark / ultra-low-RAM presets (~4.0–4.8 GB; Q2_ROW experts may loop on complex prompts)
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
    ./models/minicpm5_v2_q2_rht.mc5 --preset q2 --rht --threads 8
```

Conversion runs in **~20–40 seconds** on an 8-core host or directly on-device inside a Linux chroot, streaming layer-by-layer with `MADV_DONTNEED` so it stays well within mobile RAM.

---

## 4. Quantization Preset Comparison

All presets keep `token_embd` as demand-paged `Q8_ROW` (~0–5 MB RSS), all dense layers (`Q/K/V/Gate/O`, `blk.0`, shared experts, `lm_head`) as `Q4_ROW`, and FP32 norms/routers:

| Preset | Output Size | Expert Precision (`blk.1..27`) | Recommended `--ram-mb` | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **`q4`** (Recommended) | **~7.4 GB** | All `Q4_ROW` + RHT (`cos=0.9941`) | `2800` (safe) / `4000` (fast) / `7000` (full 27L) | **Real coding & agent tool calling** — zero loops, near-lossless vs `Q4_K_M`, up to **601.7 t/s** prefill & **22.5 t/s** decode when fully pinned |
| **`q3`** | **~5.7 GB** | All `Q3_ROW` + RHT (`cos=0.9797`) | `2800–3450` | Smaller disk/RAM footprint while avoiding 2-bit expert collapse |
| **`q25h`** | **~5.4 GB** | `blk.1..3`: `Q4` / `blk.4..27`: `gu=Q2, dn=Q4` | `2800–3450` | Experimental (`gu=Q2` can still hallucinate/loop) |
| **`q25`** | **~4.8 GB** | `blk.1..2`: `Q4` / `blk.3..27`: `gu=Q2, dn=Q3` | `2800–3450` | Legacy speed/RAM preset (`gu=Q2` prone to repetition loops on coding prompts) |
| **`q2`** | **~4.0 GB** | All `Q2_ROW` + RHT | `3450` (fits all 27L in RAM!) | **Peak throughput benchmark only** (875.6 t/s prefill, 80.0 t/s spec-decode) |

---

## 5. MC5 v2 Binary Layout Summary (`src/mc5_format.h`)

- **4096-byte aligned sections**: Header → Serialized BPE Tokenizer → `Q8_ROW` Embeddings → Dense + `lm_head` → Per-Layer 4096-aligned MoE Experts.
- **Zero-sub-scale 32-row strips**: A single weight layout serves **Hexagon HTP0 direct NEON tile-repack**, **ARMv9 SME2 `SMOPA`**, **ARMv8.6 I8MM `SMMLA`**, **NEON `SDOT`**, and **Adreno OpenCL DP4A** without storing multiple copies.
- **QuaRot RHT (`W' = H·D·W`)**: Compresses MiniCPM5's raw 9–10σ weight outliers down to ~4.5σ, enabling clean 2/3/4-bit per-row quantization without sub-block scales.

---

## 6. Qwen4-35B-A3B Models (`qwen4_lamq` & `qwen4_hybrid`)

No `.mc5` conversion is needed for Qwen4-35B-A3B; download the upstream checkpoints directly from HuggingFace (set `export HF_ENDPOINT=https://hf-mirror.com` in Mainland China):

### A. LookAtMyQuant 3.5–10.6 GB (`qwen4_lamq`, fits in ≤ 4 GB RAM)

| Component | HuggingFace Repository | Required? | Size | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Main Weights** | [`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB) | Required | ~10.6 GB | Dense steering, hot/cold Trellis experts, `ple_ngram.bin` (6.88 GB read via `O_DIRECT` with 0 MB mmap) |
| **Tokenizer GGUF** | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) (`Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf`) | Required | 10.1 GiB | BPE tokenizer (`--tok-gguf`) & DFlash2 draft head embeddings |
| **DFlash2 4-bit Drafter** | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) (`qwen4-dflash2-q4.pack`) | Strongly Recommended | 212 MiB | 2–3× speculative decode speedup with `LamqDraftPolicy` + 2-Branch Tree + Dynamic Vocab |
| **Eagle-3 4-bit Drafter** | [`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter) | Optional | 51.9 MB | Ultra-compact alternative drafter (`--drafter`) |

```bash
mkdir -p models/qwen4-lamq-3.5gb models/qwen4

hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \
    --local-dir ./models/qwen4-lamq-3.5gb

hf download RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF \
    Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf \
    qwen4-dflash2-q4.pack \
    --local-dir ./models/qwen4
```

> On first launch, `qwen4_lamq` builds a pre-decoded HTP0 Q4 dense + 400 NPU super-hot expert cache (`/data/local/tmp/npu-fast/lamq_dense_q4.bin`, ~2.24 GB on disk) so subsequent boots finish in **~2.5–3.8 seconds**.

### B. Native Lossless EXL3-16GB (`qwen4_lamq`, Highest Coding & Bilingual Quality — `KL=0.0388`, `Top-1=94.26%`)

Instead of re-quantizing experts (which causes double-quantization loss), SnapMoE natively decodes **ExLlamaV3 (`EXL3`, `mcg` codebook)** on ARM64 NEON with **Zero-Weight-Hadamard GEMV/Prefill** (`src/lamq_exl3.h`) and packs all `40×256` routed experts byte-for-byte while skipping the 41 GB BF16 `ngram_embedding` shards (`00001..00009`) by symlinking LookAtMyQuant's 6.3 GB `O_DIRECT` `ple_ngram.bin`:

```bash
# 1. Download ONLY shards 10..13 (~15.6 GB, skipping 41 GB BF16 PLE shards 01..09)
hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB \
    config.json generation_config.json model.safetensors.index.json \
    model-00010-of-00013.safetensors model-00011-of-00013.safetensors \
    model-00012-of-00013.safetensors model-00013-of-00013.safetensors \
    --local-dir ./models/qwen4-exl3-16gb

# 2. Build the OpenMP EXL3 dense reconstructor & pack losslessly (~34s on 4-core CPU!)
make exl3-so
python3 scripts/pack_exl3_to_lamq.py \
    --exl3-dir ./models/qwen4-exl3-16gb \
    --ref-lamq-dir ./models/qwen4-lamq-3.5gb \
    --out-dir ./models/qwen4-exl3-16gb-packed \
    --so-path ./build/libexl3_reconstruct.so
```

- All `40×256` routed MoE experts keep their **exact original EXL3 `(trellis, suh, svh, K, cb=mcg)` bytes** (zero secondary quantization).
- `embed_tokens` stays **100% untouched BF16** (top 16K hot tokens in RAM, cold 232K streamed zero-RAM from SSD).
- `lm_head` (6-bit EXL3 reconstructed) uploads **all 248,320 rows in `Q8_0`** directly onto Hexagon v81 HMX (`Total DSP = 2,709 MB / 3,180 MB`, **0 MB Host RAM, 100.0% full-vocab hit rate** across English, Chinese, code, and math symbols!).

### C. Tarkh-Mobile 96E-Turbo GGUF (`qwen4_hybrid`)

Uses `Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf` and optional `qwen4-dflash2-q4.pack` from [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF). Supports OpenAI & Anthropic HTTP/SSE serving with shared Claude Code dynamic-parameter normalization (`src/claude_prompt_norm.h`).
