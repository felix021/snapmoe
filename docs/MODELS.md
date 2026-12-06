# Obtaining & Converting Models for SnapMoE (获取与转换可用模型)

SnapMoE does **not** bundle model weights in this repository. Instead, you convert standard **MiniCPM5-15B-A2.5B GGUF** files into SnapMoE's **MC5 v2 (`.mc5`)** zero-sub-scale format using `gguf_to_mc5`.

---

## 1. Supported Model Architecture

Currently verified end-to-end on:
- **MiniCPM5-15B-A2.5B** (`28` layers: `1` dense + `27` MoE layers, `d=2048`, `32` Q heads / `2` KV heads [GQA 16:1], `head_dim=128`, gated attention, `160` experts / `top-16` active + `1` shared expert, vocab `130,560`, RoPE `theta = 5,000,000`, native **128K** context).

---

## 2. Obtaining the Upstream GGUF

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
