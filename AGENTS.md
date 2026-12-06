# AGENTS.md — Contributor & AI Agent Guide for SnapMoE

This file documents the repository layout, non-negotiable engineering invariants, build/verification commands, and known pitfalls for AI coding agents and human contributors working on **SnapMoE**.

---

## 1. Repository Layout

```text
src/
  mc5_format.h      # MC5 v2 binary header & zero-sub-scale Q4_ROW/Q3_ROW/Q2_ROW/Q8_ROW layout
  mc5_kernels.h     # ARMv9 SME2 SMOPA, NEON SDOT GEMV, 16-pt NEON QuaRot RHT, fast expf/SwiGLU
  mc5_attn_i8mm.h   # SME2 FMOPA prefill attention, FP16 GQA, 4x3 I8MM SMMLA
  mc5_kv.h          # Lazy mmap 128K KV cache + dynamic slot pool (q8 / q8q4 / q4 / f16) + NEON SDOT GQA kernel
  mc5_htp.h         # Hexagon v81 HMX NPU backend (Dense+Router+RHT, Mega-Attn, Verify FlashAttn, Ping-Pong MoE)
  mc5_opencl.h      # Optional zero-dependency dlopen Adreno 840 OpenCL backend (48MB staging + fused SwiGLU+RHT512)
  mc5_server.h      # Zero-dependency OpenAI + Anthropic HTTP/1.1 + SSE + XML tool_use + KV reuse + adaptive spec-decode
  mc5_hybrid.cpp    # Main NPU-first hybrid engine (CLI + HTTP server)
  mc5_engine.cpp    # Standalone pure-CPU ARMv9 SME2+I8MM reference engine
  gguf_to_mc5.cpp   # Multi-threaded GGUF -> MC5 v2 converter with QuaRot RHT
scripts/
  serve_hybrid.sh   # Foreground NPU-first server launcher
  serve_cpu.sh      # Foreground pure-CPU server launcher
  mc5ctl.sh         # Android Magisk persistent service manager
  android/          # Magisk service.d boot script, watchdog supervisor, config.env.example
docs/
  ARCHITECTURE.md   # Deep architecture reference
  MODELS.md         # Model acquisition & conversion guide
  BUILD_AND_DEPLOY.md
  BENCHMARKS.md
```

---

## 2. Hard Architectural Invariants (DO NOT BREAK)

1. **QuaRot RHT Bit-for-Bit Parity**:
   - The deterministic SplitMix64 sign mask seed (`0x9E3779B97F4A7C15ULL ^ K`) MUST remain identical across `src/gguf_to_mc5.cpp`, `src/mc5_kernels.h` (`RhtSignTables`), `src/mc5_htp.h` (`build_rht_q4_0`), and `src/mc5_opencl.h`. Any mismatch silently corrupts logits.
2. **Daily-Driver Phone Politeness**:
   - `mc5_hybrid.cpp` pins ALL threads to mid-cores `cpu0..5`. **Never** pin or schedule `mc5_hybrid` workers onto prime cores `cpu6..7` (reserved for Android UI/apps).
   - Keep `BurstGuard` (`begin_burst()`/`end_burst()`) around `forward()`: spinning while idle breaks 0.0% idle CPU; sleeping inside `forward()` introduces 5–8 ms Android scheduler wakeup stalls.
3. **Hexagon v81 DSP Memory Safety (`< 3.18 GiB` CDSP cap)**:
   - Keep permanent Dense + Ping-Pong MoE (`PP_CHUNK = 32`) around `~780 MB` DSP vmem.
   - Always chunk long-context prefills via `safe_prefill_chunk(off, rem)` so the HTP0 FP16 causal mask `Mt` stays `<= 64 MB` all the way to `128K` (`131,072`).
   - Keep `allocr_dec` separate from `allocr_dense`; route `total_seq > 8192` verify attention through `allocr_dense` so `allocr_dec` never pins large long-context scratch permanently.
4. **Lazy 128K KV Cache**:
   - Never replace `mmap(MAP_ANONYMOUS)` in `src/mc5_kv.h` with `std::vector::assign/resize` — eager zero-fill commits gigabytes of RAM at startup and triggers Android `lmkd`.
   - Call `eng.release_kv_from(common)` when a new session truncates a previous long session.
5. **Standard cl100k / Llama-3 / MiniCPM5 Pre-Tokenizer**:
   - `BpeTokenizer::pretokenize_and_encode` in both `mc5_hybrid.cpp` and `mc5_engine.cpp` MUST preserve `\p{N}{1,3}` 3-digit chunking, English contractions, multi-space indentation grouping, and newline grouping. Reverting to whitespace-only splitting breaks multi-digit numbers (`8080`, `1048576`) and collapses N-gram speculative decode acceptance.
6. **Zero-Artifact Git Hygiene**:
   - **Never** commit compiled binaries (`mc5_hybrid`, `mc5_engine`, `gguf_to_mc5`), shared libraries (`.so`), model files (`.mc5`, `.gguf`), or temporary benchmark files/logs.

---

## 3. Build & Verification Commands

```bash
# Build converter & pure-CPU engine
make converter cpu

# Cross-compile Android Hexagon hybrid binary (zero warnings required)
make hybrid NDK_LLVM=<ndk_llvm> GGML_INC=<ggml_inc> GGML_LIB=<ggml_lib>
```

### Required Verification After Engine / Kernel Changes
Never claim an optimization works based on synthetic tokens alone. Always verify on real prompts:
1. **Exact Code-Edit Speculative Decode Parity**: Verify numbers (`8080`, `5000`, `1048576`), formatting, and acceptance rate with `--spec ngram --draft-k 15`.
2. **Long-Context Recall**: Verify needle-in-a-haystack recall at `>= 16K` tokens with `-c 131072 --kv-type q8` (and `q8q4` / `q4`).
3. **HTTP API Smoke Test**: Verify `/health`, `/v1/models`, `/v1/messages/count_tokens`, OpenAI SSE, Anthropic `tool_use` + `tool_result` SSE (KV prefix reuse).
4. **Phone Health Check**: Confirm `Cpus_allowed_list: 0-5`, idle CPU `< 1%` (`0.0%`), `VmRSS`, and `majflt`.

---

## 4. Known Pitfalls & Dead Ends (Do Not Re-Introduce)

- **`CL_MEM_USE_HOST_PTR` over 27 mmap MoE layers**: Adreno OpenCL pins/copies all ~4.6 GB into DMA RAM (`VmRSS = 5.4 GB`). Always use the compact 48 MB `clEnqueueMapBuffer` staging path if enabling GPU.
- **`F16` cast on HTP0 MoE outputs + CPU gather**: Regressed prefill from `812 t/s` to `643 t/s` because `F32→F16` adds an extra HVX pass and CPU gather overloads overlap. Keep `ggml_get_rows(x_layer_htp, ik)` + `F32` `oD`.
- **`Q2_K` or `MXFP4 + ggml_mul(rs)` HTP0 ping-pong**: Both benchmarked slower than full-fused `Q4_0` (`PP_CHUNK = 32`) on Hexagon v81 HMX.
- **`MAP_PRIVATE` file mmap without anonymous RAM loader on ColorOS**: ColorOS `memory.force_shrink_file` shrinks file page cache to ~1.8 GB, causing thousands of major UFS faults per pass. Keep `--ram-mb` parallel `pread` + `POSIX_FADV_DONTNEED`.
- **`m >= 1` N-gram speculative matching**: Single-token matches on spaces/newlines cause ~17% acceptance thrashing. Always require `m >= 2` with adaptive `cur_k`.
- **`-march=armv9-a+sme` on Android NDK**: Illegal instruction under Android process execution where Hexagon HMX replaces SME; keep `-march=armv8.6-a+i8mm+dotprod+fp16` for `mc5_hybrid` and `-march=armv9-a+sme+...` only for Linux `mc5_engine`.
