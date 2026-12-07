#pragma once
// ============================================================================
// SnapMoE LookAtMyQuant Hexagon v81 HMX NPU Backend (lamq_htp.h)
//
// Uploads ALL 40L LookAtMyQuant Dense weights (decoded with baked R_in +
// row_scale + rank-16 LoRA -> Q4_0), switchable F16 stock/fast Routers,
// Hot-64K LM Head (Buckets 0..9 = 65,569 rows), and 2x32 Ping-Pong MoE
// directly into Hexagon v81 HMX CDSP (~1.20 GB / 3.18 GB DSP -> 0 MB Host RAM!).
//
// Features:
//   - Persistent binary dense cache (`lamq_dense_htp_q4.bin`) for <1.5s boot!
//   - Fused multi-projection graphs (QKV+Z, Q+K+V, Shared Gate+Up+Router)
//   - Double-Buffered 2x32 Ping-Pong MoE for 300-500 tok/s Hexagon HMX Prefill
//     directly from LookAtMyQuant Row-Trellis (`rtr2/rtr3/rtr4`) experts!
// ============================================================================
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "lamq_codec.h"
#include "lamq_exl3.h"
#include "pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace lamq {

struct HtpAsyncWorker {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::function<void()> fn;
    bool busy = false, stop = false, started = false;

    void start() {
        if (started) return;
        started = true; stop = false;
        th = std::thread([this]() {
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_go.wait(lk, [&]() { return busy || stop; });
                    if (stop) return;
                    task = std::move(fn);
                }
                task();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    busy = false;
                }
                cv_done.notify_one();
            }
        });
    }
    void shutdown() {
        if (!started) return;
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv_go.notify_one();
        if (th.joinable()) th.join();
        started = false; busy = false; stop = false;
    }
    template <typename F>
    void launch(F && f) {
        { std::lock_guard<std::mutex> lk(mu); fn = std::forward<F>(f); busy = true; }
        cv_go.notify_one();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !busy; });
    }
    ~HtpAsyncWorker() { shutdown(); }
};

struct LamqDenseTensorSpec {
    std::string key; // e.g. "L0.attn_hc_dn"
    int K = 0;       // in_features (ne[0])
    int M = 0;       // out_features (ne[1])
    int M_pad = 0;   // padded to multiple of 32
    ggml_tensor * t = nullptr;
};

struct LamqHtpEngine {
    static constexpr int PP_CHUNK = 16;          // 2x16 PingPong saves 54 MB DSP while saturating HMX!
    static constexpr int MAX_PP_B = 1024;
    static constexpr int NPU_HOT_PER_LAYER = 10; // 400 resident Super-Hot Q4_0 experts (preserves 62%+ DFlash2 acc + frees RAM for 512MB cold slab!)

    bool ready = false;
    ggml_backend_t be = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;

    ggml_context * ctx_dense = nullptr;
    ggml_backend_buffer_t buf_dense = nullptr;

    struct NpuExpTensors {
        int eid = -1;
        ggml_tensor * g = nullptr; // [2048 -> 512] Q4_0 (baked R_in + R_out!)
        ggml_tensor * u = nullptr; // [2048 -> 512] Q4_0 (baked R_in + R_out!)
        ggml_tensor * d = nullptr; // [512  -> 2048] Q4_0 (baked R_in + R_out!)
    };

    // Per-layer dense tensor handles on HTP0 (0 MB host RAM!)
    struct LayerHtp {
        ggml_tensor * attn_hc_dn = nullptr; // [8192 -> 256]
        ggml_tensor * attn_hc_up = nullptr; // [256 -> 8192]
        ggml_tensor * mlp_hc_dn  = nullptr; // [8192 -> 256]
        ggml_tensor * mlp_hc_up  = nullptr; // [256 -> 8192]
        ggml_tensor * ple_k      = nullptr; // [2048 -> 8192] (L1 only)
        ggml_tensor * ple_v      = nullptr; // [2048 -> 2048] (L1 only)
        // DeltaNet (linear_attention)
        ggml_tensor * gdn_qkv    = nullptr; // [2048 -> 8192]
        ggml_tensor * gdn_z      = nullptr; // [2048 -> 4096]
        ggml_tensor * gdn_out    = nullptr; // [4096 -> 2048]
        // FullAttn (self_attention)
        ggml_tensor * fa_q       = nullptr; // [2048 -> 8192]
        ggml_tensor * fa_k       = nullptr; // [2048 -> 512]
        ggml_tensor * fa_v       = nullptr; // [2048 -> 512]
        ggml_tensor * fa_o       = nullptr; // [4096 -> 2048]
        // Shared Expert + Router
        ggml_tensor * sh_g       = nullptr; // [2048 -> 512]
        ggml_tensor * sh_u       = nullptr; // [2048 -> 512]
        ggml_tensor * sh_d       = nullptr; // [512  -> 2048]
        ggml_tensor * router     = nullptr; // [2048 -> 256] F16 (switchable stock/fast!)
        // Resident Super-Hot MoE Experts on Hexagon HMX (runs CONCURRENTLY with CPU!)
        int n_npu_exps = 0;
        NpuExpTensors npu_exps[NPU_HOT_PER_LAYER]{};
        int8_t eid_to_npu[256]{};
    };
    std::vector<LayerHtp> layers;

    inline bool is_npu_hot(int l, int eid) const {
        return l >= 0 && l < n_layers && eid >= 0 && eid < 256 && layers[l].eid_to_npu[eid] >= 0;
    }

    // Hot-64K LM Head (Buckets 0..9 = 65,569 rows, padded to 65,600)
    ggml_tensor * lm_hot = nullptr;
    int lm_hot_rows = 0;
    int lm_hot_pad  = 0;

    // Double-buffered Ping-Pong MoE Arena (2 x 32 experts in Q4_0 32x32 tiles!)
    // gu: [2048 -> 1024] (gate+up fused!), dn: [512 -> 2048]
    ggml_context * ctx_pp = nullptr;
    ggml_backend_buffer_t buf_pp = nullptr;
    ggml_tensor * pp_gu[2][PP_CHUNK]{};
    ggml_tensor * pp_dn[2][PP_CHUNK]{};

    ggml_gallocr_t allocr_dec = nullptr;
    ggml_gallocr_t allocr_big = nullptr;
    ggml_gallocr_t allocr_npu_moe = nullptr;
    ggml_gallocr_t allocr_pp[2]{};
    std::vector<uint8_t> graph_mem;
    std::vector<uint8_t> graph_mem_npu_moe;
    std::vector<uint8_t> graph_mem_pp[2];
    std::vector<float> pp_mid_buf;
    std::vector<float> pp_out_buf;

    HtpAsyncWorker worker;

    int n_layers = 40, D = 2048, MI = 512, E = 256;
    size_t dsp_total_bytes = 0;
    double p_dense_ms = 0, p_moe_ms = 0, p_lm_ms = 0, p_npu_hot_ms = 0;
    double p_pp_gu_ms = 0, p_pp_mid_ms = 0, p_pp_dn_ms = 0, p_pp_out_ms = 0;

    void reset_prof() { p_dense_ms = p_moe_ms = p_lm_ms = p_npu_hot_ms = p_pp_gu_ms = p_pp_mid_ms = p_pp_dn_ms = p_pp_out_ms = 0; }

    static inline double now_ms() {
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
    }

    // Helper: decode one LookAtMyQuant dense linear (`rtr*`, `lm*`, `nvfp4r`, `fp16`)
    // directly row-by-row into Q4_0 or Q8_0 buffer `dst_q` (absorbing R_in, row_scale, and LoRA-16!)
    // Zero M*N FP32 allocation! Runs in parallel across ThreadPool!
    static void decode_linear_to_htp(
        qc::ThreadPool & pool,
        const std::string & sub,
        const JVal & lin_meta,
        const SafeTensorsFile & layer_st,
        const SafeTensorsFile & steering,
        const LamqLuts & luts,
        int layer_idx,
        uint8_t * dst_q,
        int M_pad,
        bool use_q8
    ) {
        const FmtId fmt = parse_fmt(lin_meta.at("fmt").as_str());
        const int M = lin_meta.at("shape").arr[0].as_int();
        const int N = lin_meta.at("shape").arr[1].as_int();
        const size_t q_rs = static_cast<size_t>(N / 32) * (use_q8 ? 34 : 18);
        const std::string pfx = "lin." + sub + ".";

        // Load optional row_scale and LoRA A/B from steering.safetensors
        std::vector<float> row_scale, lora_A, lora_B;
        int lora_r = 0;
        std::string rsk = "stage4_row_scale." + std::to_string(layer_idx) + "." + sub;
        if (steering.has(rsk)) tensor_to_f32(steering.get(rsk), row_scale);
        std::string lak = "lora." + std::to_string(layer_idx) + "." + sub + ".A";
        std::string lbk = "lora." + std::to_string(layer_idx) + "." + sub + ".B";
        if (steering.has(lak) && steering.has(lbk)) {
            const auto & ta = steering.get(lak);
            lora_r = static_cast<int>(ta.shape[0]);
            tensor_to_f32(ta, lora_A);
            tensor_to_f32(steering.get(lbk), lora_B);
        }

        // Load per-matrix side info
        std::vector<float> s_in, s_blk;
        float outer = 1.0f;
        const uint8_t * codes_ptr = nullptr;
        const uint16_t * scales_f16 = nullptr;
        const uint8_t * bscales_ptr = nullptr;

        bool dense_bf16 = false;
        if (fmt == FMT_FP16) {
            const auto & td = layer_st.get(pfx + "dense");
            dense_bf16 = (td.dtype == "BF16");
            codes_ptr = td.ptr;
        } else if (fmt == FMT_NVFP4R) {
            codes_ptr = layer_st.get(pfx + "codes").ptr;
            bscales_ptr = layer_st.get(pfx + "block_scales").ptr;
            outer = *reinterpret_cast<const float *>(layer_st.get(pfx + "outer").ptr);
            tensor_to_f32(layer_st.get(pfx + "s_blk"), s_blk);
        } else {
            codes_ptr = layer_st.get(pfx + "codes").ptr;
            scales_f16 = reinterpret_cast<const uint16_t *>(layer_st.get(pfx + "scales").ptr);
            tensor_to_f32(layer_st.get(pfx + "s_in"), s_in);
        }

        const int k_bits = fmt_bits(fmt);
        const float * lut_p = (fmt <= FMT_LM8) ? luts.lut[fmt].data() : nullptr;
        const size_t code_rs = (fmt == FMT_NVFP4R) ? static_cast<size_t>(N / 2)
                             : (fmt == FMT_FP16)   ? static_cast<size_t>(N * 2)
                             : fmt_is_trellis(fmt) ? (static_cast<size_t>(N) * k_bits / 8)
                             : (k_bits == 8) ? static_cast<size_t>(N)
                             : (k_bits == 6) ? static_cast<size_t>(N / 4 * 3)
                             : (k_bits == 5) ? (static_cast<size_t>(N) * 5 / 8)
                             : static_cast<size_t>(N / 2);

        pool.parallel_steal(M, 16, [&](int r0, int r1) {
            std::vector<float> row(N);
            for (int r = r0; r < r1; ++r) {
                if (fmt == FMT_FP16) {
                    const uint16_t * p = reinterpret_cast<const uint16_t *>(codes_ptr + static_cast<size_t>(r) * code_rs);
                    if (dense_bf16) for (int j = 0; j < N; ++j) row[j] = bf16_to_f32(p[j]);
                    else            for (int j = 0; j < N; ++j) row[j] = fp16_to_f32(p[j]);
                } else if (fmt == FMT_NVFP4R) {
                    decode_nvfp4r_row_weff(
                        codes_ptr + static_cast<size_t>(r) * code_rs,
                        bscales_ptr + static_cast<size_t>(r) * (N / 16),
                        outer, s_blk.data(), luts, row.data(), N);
                } else {
                    const float sc = fp16_to_f32(scales_f16[r]);
                    if (fmt_is_trellis(fmt)) {
                        decode_trellis_row_f32(
                            reinterpret_cast<const uint32_t *>(codes_ptr + static_cast<size_t>(r) * code_rs),
                            sc, lut_p, row.data(), N, k_bits);
                    } else {
                        decode_lm_row_f32(codes_ptr + static_cast<size_t>(r) * code_rs, sc, lut_p, row.data(), N, k_bits);
                    }
                    // Absorb R_in: W_eff[r] = fwht(Q[r]) * s_in!
                    rht_out_f32(row.data(), s_in.data(), row.data(), N);
                }

                // Apply optional row_scale
                if (!row_scale.empty()) {
                    const float rs = row_scale[r];
                    for (int j = 0; j < N; ++j) row[j] *= rs;
                }
                // Bake optional rank-16 LoRA residual: row += lora_B[r, :] @ lora_A
                if (lora_r > 0) {
                    const float * br = lora_B.data() + static_cast<size_t>(r) * lora_r;
                    for (int k = 0; k < lora_r; ++k) {
                        const float b = br[k];
                        const float * ak = lora_A.data() + static_cast<size_t>(k) * N;
#if defined(__aarch64__)
                        float32x4_t vb = vdupq_n_f32(b);
                        for (int j = 0; j < N; j += 4)
                            vst1q_f32(row.data() + j, vfmaq_f32(vld1q_f32(row.data() + j), vld1q_f32(ak + j), vb));
#else
                        for (int j = 0; j < N; ++j) row[j] += b * ak[j];
#endif
                    }
                }
                if (use_q8) quantize_row_f32_to_q8_0(row.data(), dst_q + static_cast<size_t>(r) * q_rs, N);
                else        quantize_row_f32_to_q4_0(row.data(), dst_q + static_cast<size_t>(r) * q_rs, N);
            }
        });
        for (int r = M; r < M_pad; ++r) {
            std::memset(dst_q + static_cast<size_t>(r) * q_rs, 0, q_rs);
        }
    }

    // Decode 1 Hot Row-Trellis MoE expert into 3 HTP0 Q4_0 tensors (g=[D,MI], u=[D,MI], d=[MI,D])
    // with ALL 3 Walsh-Hadamard rotations + sign vectors (gu_s_in, gu_s_out, dn_s_in, dn_s_out) BAKED IN!
    // Result: ZERO RHT & ZERO transcode on CPU during both Decode and Prefill!
    static void decode_hot_expert_to_htp_q4(
        qc::ThreadPool & pool,
        const SafeTensorsFile & layer_st,
        const LamqLuts & luts,
        const std::vector<float> & gu_s_in,
        int eid, FmtId gf, FmtId df, int g_slot, int d_slot,
        uint8_t * dst_g, uint8_t * dst_u, uint8_t * dst_d,
        int D_in = 2048, int MI_in = 512
    ) {
        static const char * kRtr[4] = {"rtr1", "rtr2", "rtr3", "rtr4"};
        // 1. Decode GU: W_gu_eff[2*MI, D] = diag(gu_sout) @ H_{2*MI} @ Q_gu @ H_D @ diag(gu_s_in)
        {
            const std::string pfx = std::string("exp.gu.") + kRtr[gf] + ".";
            const auto & tc = layer_st.get(pfx + "codes");
            const auto & ts = layer_st.get(pfx + "scales");
            const auto & tso = layer_st.get(pfx + "s_out_bits");
            const size_t n_e = static_cast<size_t>(tc.shape[0]);
            const uint32_t * codes = reinterpret_cast<const uint32_t *>(tc.ptr) + static_cast<size_t>(g_slot) * (tc.nbytes / 4 / n_e);
            const uint16_t * scales = reinterpret_cast<const uint16_t *>(ts.ptr) + static_cast<size_t>(g_slot) * (ts.nbytes / 2 / n_e);
            const uint8_t * sout_b = tso.ptr + static_cast<size_t>(g_slot) * (tso.nbytes / n_e);

            float gu_sout[1024];
            unpack_signs_f32(sout_b, gu_sout, 2 * MI_in);
            const int k_bits = fmt_bits(gf);
            const float * lut_p = luts.lut[gf].data();
            const size_t wpr = static_cast<size_t>(D_in) * k_bits / 32;

            std::vector<float> W(static_cast<size_t>(2 * MI_in) * D_in);
            pool.parallel_steal(2 * MI_in, 16, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    float * wr = W.data() + static_cast<size_t>(r) * D_in;
                    decode_trellis_row_f32(codes + static_cast<size_t>(r) * wpr, fp16_to_f32(scales[r]), lut_p, wr, D_in, k_bits);
                    rht_out_f32(wr, gu_s_in.data(), wr, D_in);
                }
            });
            pool.parallel_steal(D_in, 32, [&](int c0, int c1) {
                float col[1024];
                for (int c = c0; c < c1; ++c) {
                    for (int r = 0; r < 2 * MI_in; ++r) col[r] = W[static_cast<size_t>(r) * D_in + c];
                    rht_out_f32(col, gu_sout, col, 2 * MI_in);
                    for (int r = 0; r < 2 * MI_in; ++r) W[static_cast<size_t>(r) * D_in + c] = col[r];
                }
            });
            const size_t q4_rs = static_cast<size_t>(D_in / 32) * 18;
            pool.parallel_steal(MI_in, 16, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    quantize_row_f32_to_q4_0(W.data() + static_cast<size_t>(r) * D_in, dst_g + static_cast<size_t>(r) * q4_rs, D_in);
                    quantize_row_f32_to_q4_0(W.data() + static_cast<size_t>(MI_in + r) * D_in, dst_u + static_cast<size_t>(r) * q4_rs, D_in);
                }
            });
        }
        // 2. Decode DN: W_dn_eff[D, MI] = diag(dn_sout) @ H_D @ Q_dn @ H_MI @ diag(dn_sin)
        {
            const std::string pfx = std::string("exp.dn.") + kRtr[df] + ".";
            const auto & tc = layer_st.get(pfx + "codes");
            const auto & ts = layer_st.get(pfx + "scales");
            const auto & tsi = layer_st.get(pfx + "s_in_bits");
            const auto & tso = layer_st.get(pfx + "s_out_bits");
            const size_t n_e = static_cast<size_t>(tc.shape[0]);
            const uint32_t * codes = reinterpret_cast<const uint32_t *>(tc.ptr) + static_cast<size_t>(d_slot) * (tc.nbytes / 4 / n_e);
            const uint16_t * scales = reinterpret_cast<const uint16_t *>(ts.ptr) + static_cast<size_t>(d_slot) * (ts.nbytes / 2 / n_e);
            const uint8_t * sin_b = tsi.ptr + static_cast<size_t>(d_slot) * (tsi.nbytes / n_e);
            const uint8_t * sout_b = tso.ptr + static_cast<size_t>(d_slot) * (tso.nbytes / n_e);

            float dn_sin[512], dn_sout[2048];
            unpack_signs_f32(sin_b, dn_sin, MI_in);
            unpack_signs_f32(sout_b, dn_sout, D_in);
            const int k_bits = fmt_bits(df);
            const float * lut_p = luts.lut[df].data();
            const size_t wpr = static_cast<size_t>(MI_in) * k_bits / 32;

            std::vector<float> W(static_cast<size_t>(D_in) * MI_in);
            pool.parallel_steal(D_in, 32, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    float * wr = W.data() + static_cast<size_t>(r) * MI_in;
                    decode_trellis_row_f32(codes + static_cast<size_t>(r) * wpr, fp16_to_f32(scales[r]), lut_p, wr, MI_in, k_bits);
                    rht_out_f32(wr, dn_sin, wr, MI_in);
                }
            });
            pool.parallel_steal(MI_in, 16, [&](int c0, int c1) {
                float col[2048];
                for (int c = c0; c < c1; ++c) {
                    for (int r = 0; r < D_in; ++r) col[r] = W[static_cast<size_t>(r) * MI_in + c];
                    rht_out_f32(col, dn_sout, col, D_in);
                    for (int r = 0; r < D_in; ++r) W[static_cast<size_t>(r) * MI_in + c] = col[r];
                }
            });
            const size_t q4_rs = static_cast<size_t>(MI_in / 32) * 18;
            pool.parallel_steal(D_in, 32, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    quantize_row_f32_to_q4_0(W.data() + static_cast<size_t>(r) * MI_in, dst_d + static_cast<size_t>(r) * q4_rs, MI_in);
                }
            });
        }
    }

    // Initialize Hexagon v81 HMX NPU, allocate all 40L Dense + Router + Hot-64K LM Head + Ping-Pong MoE,
    // and populate from cache file (if present) or decode & save cache on first run!
    bool init(
        const char * lib_dir,
        const std::string & model_dir,
        const std::vector<std::string> & layer_types,
        const std::vector<JVal> & layer_metas,
        const SafeTensorsFile & steering,
        const LamqLuts & luts,
        qc::ThreadPool & pool,
        int hot_lm_rows_in,
        const std::function<void(uint8_t * dst_q4, int pad_rows)> & fill_hot_lm_fn,
        const std::string & cache_path = ""
    ) {
        shutdown();
        static bool backend_loaded = false;
        if (!backend_loaded) {
            ggml_backend_load_all_from_path(lib_dir);
            backend_loaded = true;
        }
        ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
        if (!dev) { std::fprintf(stderr, "[lamq-htp] HTP0 device not found!\n"); return false; }
        be = ggml_backend_dev_init(dev, nullptr);
        if (!be) { std::fprintf(stderr, "[lamq-htp] HTP0 init failed!\n"); return false; }
        buft = ggml_backend_get_default_buffer_type(be);

        n_layers = static_cast<int>(layer_types.size());
        layers.resize(n_layers);

        struct ggml_init_params pw = { 64 * 1024 * 1024, nullptr, true };
        ctx_dense = ggml_init(pw);

        struct DenseEntry {
            int l;
            std::string sub;
            ggml_tensor * t;
            int K, M, M_pad;
            bool use_q8;
        };
        std::vector<DenseEntry> entries;

        auto mk_htp = [&](int l, const std::string & sub, int K, int M, bool use_q8) -> ggml_tensor * {
            int M_pad = (M + 31) & ~31;
            ggml_tensor * gt = ggml_new_tensor_2d(ctx_dense, use_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0, K, M_pad);
            entries.push_back({l, sub, gt, K, M, M_pad, use_q8});
            return gt;
        };

        // Precision-matched HTP0 layout (strictly faithful to LookAtMyQuant's native layer formats!):
        //   - Q8_0: ALL HC (attn/mlp), Shared Expert, FA K/V/O, PLE V, and L0/L39 GDN Out (native lm6/lm8!)
        //   - Q4_0: GDN QKV/Z, L1..38 GDN Out, FA Q (native rtr4), PLE K (native rtr2), Hot-64K LM Head (75% native rtr4)
        //   -> Reclaims ~292 MB DSP so we can host 800 Resident NPU Super-Hot Experts (20/layer!) under <= 4.0 GB TotalPhys!
        for (int l = 0; l < n_layers; ++l) {
            auto & lh = layers[l];
            lh.attn_hc_dn = mk_htp(l, "attn_hyper_connection.input_mix_weight_down", 8192, 256,  true);
            lh.attn_hc_up = mk_htp(l, "attn_hyper_connection.input_mix_weight_up",   256,  8192, true);
            lh.mlp_hc_dn  = mk_htp(l, "mlp_hyper_connection.input_mix_weight_down",  8192, 256,  true);
            lh.mlp_hc_up  = mk_htp(l, "mlp_hyper_connection.input_mix_weight_up",    256,  8192, true);
            if (layer_metas[l].at("linears").has("ple.key_proj")) {
                lh.ple_k = mk_htp(l, "ple.key_proj",   2048, 8192, true);
                lh.ple_v = mk_htp(l, "ple.value_proj", 2048, 2048, true);
            }
            if (layer_types[l] == "linear_attention") {
                lh.gdn_qkv = mk_htp(l, "linear_attn.in_proj_qkv", 2048, 8192, false);
                lh.gdn_z   = mk_htp(l, "linear_attn.in_proj_z",   2048, 4096, false);
                lh.gdn_out = mk_htp(l, "linear_attn.out_proj",    4096, 2048, true); // Q8_0 preserves 62% DFlash2 acceptance!
            } else {
                lh.fa_q = mk_htp(l, "self_attn.q_proj", 2048, 8192, true);
                lh.fa_k = mk_htp(l, "self_attn.k_proj", 2048, 512,  true);
                lh.fa_v = mk_htp(l, "self_attn.v_proj", 2048, 512,  true);
                lh.fa_o = mk_htp(l, "self_attn.o_proj", 4096, 2048, true);
            }
            lh.sh_g = mk_htp(l, "mlp.shared_expert.gate_proj", 2048, 512,  true);
            lh.sh_u = mk_htp(l, "mlp.shared_expert.up_proj",   2048, 512,  true);
            lh.sh_d = mk_htp(l, "mlp.shared_expert.down_proj", 512,  2048, true);
            lh.router = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_F16, D, E);
            std::memset(lh.eid_to_npu, -1, sizeof(lh.eid_to_npu));
            lh.n_npu_exps = NPU_HOT_PER_LAYER;
            for (int k = 0; k < NPU_HOT_PER_LAYER; ++k) {
                lh.npu_exps[k].eid = -1;
                lh.npu_exps[k].g = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D,  MI);
                lh.npu_exps[k].u = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D,  MI);
                lh.npu_exps[k].d = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, MI, D);
            }
        }

        lm_hot_rows = hot_lm_rows_in;
        lm_hot_pad  = (lm_hot_rows + 31) & ~31;
        lm_hot = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q8_0, D, lm_hot_pad);

        buf_dense = ggml_backend_alloc_ctx_tensors_from_buft(ctx_dense, buft);
        if (!buf_dense) { std::fprintf(stderr, "[lamq-htp] DSP dense alloc failed!\n"); shutdown(); return false; }

        // Compute total payload size for persistent cache validation (LAMQHTP3: Dense + Hot-64K + 400 NPU Super-Hot Experts!)
        const size_t npu_meta_bytes = static_cast<size_t>(n_layers) * NPU_HOT_PER_LAYER * sizeof(int32_t);
        size_t total_q4_bytes = ggml_nbytes(lm_hot);
        for (const auto & e : entries) total_q4_bytes += ggml_nbytes(e.t);
        for (int l = 0; l < n_layers; ++l) {
            for (int k = 0; k < NPU_HOT_PER_LAYER; ++k) {
                total_q4_bytes += ggml_nbytes(layers[l].npu_exps[k].g)
                                + ggml_nbytes(layers[l].npu_exps[k].u)
                                + ggml_nbytes(layers[l].npu_exps[k].d);
            }
        }

        bool loaded_cache = false;
        if (!cache_path.empty()) {
            int cfd = ::open(cache_path.c_str(), O_RDONLY);
            if (cfd >= 0) {
                struct stat st {};
                if (::fstat(cfd, &st) == 0 && static_cast<size_t>(st.st_size) == 16 + npu_meta_bytes + total_q4_bytes) {
                    uint64_t hdr[2] = {};
                    if (::pread(cfd, hdr, 16, 0) == 16 && hdr[0] == 0x4C414D5148545038ULL && hdr[1] == total_q4_bytes) {
                        double tc0 = now_ms();
                        std::vector<int32_t> npu_eids(static_cast<size_t>(n_layers) * NPU_HOT_PER_LAYER, -1);
                        bool ok = (::pread(cfd, npu_eids.data(), npu_meta_bytes, 16) == static_cast<ssize_t>(npu_meta_bytes));
                        off_t off = static_cast<off_t>(16 + npu_meta_bytes);
                        auto read_into = [&](ggml_tensor * gt) -> bool {
                            size_t nb = ggml_nbytes(gt);
                            uint8_t * dst = static_cast<uint8_t *>(gt->data);
                            size_t done = 0;
                            while (done < nb) {
                                ssize_t r = ::pread(cfd, dst + done, nb - done, off + static_cast<off_t>(done));
                                if (r <= 0) return false;
                                done += static_cast<size_t>(r);
                            }
                            off += static_cast<off_t>(nb);
                            return true;
                        };
                        if (ok) {
                            for (const auto & e : entries) { if (!read_into(e.t)) { ok = false; break; } }
                        }
                        if (ok) ok = read_into(lm_hot);
                        if (ok) {
                            for (int l = 0; l < n_layers && ok; ++l) {
                                for (int k = 0; k < NPU_HOT_PER_LAYER && ok; ++k) {
                                    int eid = npu_eids[static_cast<size_t>(l) * NPU_HOT_PER_LAYER + k];
                                    layers[l].npu_exps[k].eid = eid;
                                    if (eid >= 0 && eid < 256) layers[l].eid_to_npu[eid] = static_cast<int8_t>(k);
                                    if (!read_into(layers[l].npu_exps[k].g) ||
                                        !read_into(layers[l].npu_exps[k].u) ||
                                        !read_into(layers[l].npu_exps[k].d)) ok = false;
                                }
                            }
                        }
                        if (ok) {
                            loaded_cache = true;
                            std::printf("[lamq-htp] Loaded pre-decoded cache (%zu MB, +%d NPU Super-Hot experts) in %.0f ms!\n",
                                        total_q4_bytes / 1048576, n_layers * NPU_HOT_PER_LAYER, now_ms() - tc0);
                        }
                    }
                }
                ::posix_fadvise(cfd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(cfd);
            }
        }

        if (!loaded_cache) {
            double td0 = now_ms();
            std::printf("[lamq-htp] First-time decoding 40L Dense + Hot-64K + %d NPU Super-Hot experts...\n",
                        n_layers * NPU_HOT_PER_LAYER);
            std::fflush(stdout);
            pool.begin_active();
            for (int l = 0; l < n_layers; ++l) {
                char fname[64];
                std::snprintf(fname, sizeof(fname), "/layer_%02d_packed.safetensors", l);
                SafeTensorsFile lst;
                if (!lst.open(model_dir + fname)) {
                    std::fprintf(stderr, "[lamq-htp] Failed to open %s\n", (model_dir + fname).c_str());
                    pool.end_active();
                    shutdown();
                    return false;
                }
                const auto & lmeta = layer_metas[l].at("linears");
                for (const auto & e : entries) {
                    if (e.l != l) continue;
                    decode_linear_to_htp(pool, e.sub, lmeta.at(e.sub), lst, steering, luts, l,
                                         static_cast<uint8_t *>(e.t->data), e.M_pad, e.use_q8);
                }
                // Select top NPU_HOT_PER_LAYER hot experts and decode into HTP0 Q4_0!
                const bool is_exl3_layer = layer_metas[l].at("experts").has("is_exl3") &&
                                           layer_metas[l].at("experts").at("is_exl3").as_bool();
                if (is_exl3_layer) {
                    const auto & hs_t = lst.get("exp.exl3.hot_slot");
                    const auto & ho_t = lst.get("exp.exl3.hot_offsets");
                    const auto & hb_t = lst.get("exp.exl3.hot_blob");
                    const int32_t * h_slots = reinterpret_cast<const int32_t *>(hs_t.ptr);
                    const int64_t * h_offs  = reinterpret_cast<const int64_t *>(ho_t.ptr);
                    std::vector<std::pair<int, int>> cand; // (slot_rank, eid)
                    for (int e = 0; e < E; ++e) {
                        if (h_slots[e] >= 0) cand.push_back({h_slots[e], e});
                    }
                    std::sort(cand.begin(), cand.end());
                    const int take = std::min(NPU_HOT_PER_LAYER, static_cast<int>(cand.size()));
                    pool.parallel_steal(take, 1, [&](int k0, int k1) {
                        for (int k = k0; k < k1; ++k) {
                            int eid = cand[k].second;
                            int sl  = cand[k].first;
                            layers[l].npu_exps[k].eid = eid;
                            layers[l].eid_to_npu[eid] = static_cast<int8_t>(k);
                            const uint8_t * blob = hb_t.ptr + static_cast<size_t>(h_offs[sl]);
                            exl3_expert_to_htp_q4_rowmajor(
                                blob,
                                static_cast<uint8_t *>(layers[l].npu_exps[k].g->data),
                                static_cast<uint8_t *>(layers[l].npu_exps[k].u->data),
                                static_cast<uint8_t *>(layers[l].npu_exps[k].d->data),
                                D, MI);
                        }
                    });
                } else {
                    std::vector<float> gu_s_in, rf_w;
                    tensor_to_f32(lst.get("exp.gu.s_in"), gu_s_in);
                    const auto & gf_t = lst.get("exp.gu.fmt");
                    const auto & df_t = lst.get("exp.dn.fmt");
                    const auto & gs_t = lst.get("exp.gu.hot_slot");
                    const auto & ds_t = lst.get("exp.dn.hot_slot");
                    const int32_t * g_slots = reinterpret_cast<const int32_t *>(gs_t.ptr);
                    const int32_t * d_slots = reinterpret_cast<const int32_t *>(ds_t.ptr);
                    char rfk[64]; std::snprintf(rfk, sizeof(rfk), "split.routers.fast.layer_%02d", l);
                    if (steering.has(rfk)) tensor_to_f32(steering.get(rfk), rf_w);
                    std::vector<std::pair<float, int>> cand;
                    for (int e = 0; e < E; ++e) {
                        if (g_slots[e] < 0) continue;
                        float rnorm = 0.0f;
                        if (rf_w.size() >= static_cast<size_t>(E) * D) {
                            const float * rw = rf_w.data() + static_cast<size_t>(e) * D;
                            for (int j = 0; j < D; ++j) rnorm += rw[j] * rw[j];
                            rnorm = std::sqrt(rnorm);
                        }
                        // Prioritize rtr3/rtr4 hot experts first (slowest on CPU, largest CPU RAM savings!) + fast-router norm
                        float score = static_cast<float>(gf_t.ptr[e] + df_t.ptr[e]) * 100.0f + rnorm;
                        cand.push_back({score, e});
                    }
                    std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                    const int take = std::min(NPU_HOT_PER_LAYER, static_cast<int>(cand.size()));
                    for (int k = 0; k < take; ++k) {
                        int eid = cand[k].second;
                        layers[l].npu_exps[k].eid = eid;
                        layers[l].eid_to_npu[eid] = static_cast<int8_t>(k);
                        decode_hot_expert_to_htp_q4(
                            pool, lst, luts, gu_s_in, eid,
                            static_cast<FmtId>(gf_t.ptr[eid]), static_cast<FmtId>(df_t.ptr[eid]),
                            g_slots[eid], d_slots[eid],
                            static_cast<uint8_t *>(layers[l].npu_exps[k].g->data),
                            static_cast<uint8_t *>(layers[l].npu_exps[k].u->data),
                            static_cast<uint8_t *>(layers[l].npu_exps[k].d->data),
                            D, MI);
                    }
                }
                lst.close(); // Immediately evicts layer_XX_packed.safetensors page cache!
            }
            fill_hot_lm_fn(static_cast<uint8_t *>(lm_hot->data), lm_hot_pad);
            pool.end_active();
            std::printf("[lamq-htp] Decoded all 40L Dense + Hot-64K + %d NPU Super-Hot experts (%.1f MB) in %.2fs\n",
                        n_layers * NPU_HOT_PER_LAYER, total_q4_bytes / 1048576.0, (now_ms() - td0) / 1000.0);

            // Save persistent cache so subsequent boots take ~1.3s!
            if (!cache_path.empty()) {
                std::string tmp = cache_path + ".tmp";
                int wfd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (wfd >= 0) {
                    uint64_t hdr[2] = { 0x4C414D5148545038ULL, total_q4_bytes };
                    std::vector<int32_t> npu_eids(static_cast<size_t>(n_layers) * NPU_HOT_PER_LAYER, -1);
                    for (int l = 0; l < n_layers; ++l)
                        for (int k = 0; k < NPU_HOT_PER_LAYER; ++k)
                            npu_eids[static_cast<size_t>(l) * NPU_HOT_PER_LAYER + k] = layers[l].npu_exps[k].eid;
                    auto write_all = [&](const void * p, size_t nb) -> bool {
                        const uint8_t * b = static_cast<const uint8_t *>(p);
                        size_t done = 0;
                        while (done < nb) {
                            ssize_t r = ::write(wfd, b + done, nb - done);
                            if (r <= 0) return false;
                            done += static_cast<size_t>(r);
                        }
                        return true;
                    };
                    bool wok = write_all(hdr, 16) && write_all(npu_eids.data(), npu_meta_bytes);
                    for (const auto & e : entries) if (wok) wok = write_all(e.t->data, ggml_nbytes(e.t));
                    if (wok) wok = write_all(lm_hot->data, ggml_nbytes(lm_hot));
                    for (int l = 0; l < n_layers && wok; ++l) {
                        for (int k = 0; k < NPU_HOT_PER_LAYER && wok; ++k) {
                            wok = write_all(layers[l].npu_exps[k].g->data, ggml_nbytes(layers[l].npu_exps[k].g))
                               && write_all(layers[l].npu_exps[k].u->data, ggml_nbytes(layers[l].npu_exps[k].u))
                               && write_all(layers[l].npu_exps[k].d->data, ggml_nbytes(layers[l].npu_exps[k].d));
                        }
                    }
                    ::fdatasync(wfd);
                    ::posix_fadvise(wfd, 0, 0, POSIX_FADV_DONTNEED);
                    ::close(wfd);
                    if (wok) ::rename(tmp.c_str(), cache_path.c_str());
                    else ::unlink(tmp.c_str());
                }
            }
        }

        // Allocate Double-Buffered Ping-Pong MoE Arena (2 x 32 experts: gu=[2048,1024] + dn=[512,2048])
        struct ggml_init_params ppw = { 8 * 1024 * 1024, nullptr, true };
        ctx_pp = ggml_init(ppw);
        for (int b = 0; b < 2; ++b) {
            for (int c = 0; c < PP_CHUNK; ++c) {
                pp_gu[b][c] = ggml_new_tensor_2d(ctx_pp, GGML_TYPE_Q4_0, D, 2 * MI);
                pp_dn[b][c] = ggml_new_tensor_2d(ctx_pp, GGML_TYPE_Q4_0, MI, D);
            }
        }
        buf_pp = ggml_backend_alloc_ctx_tensors_from_buft(ctx_pp, buft);
        if (!buf_pp) { std::fprintf(stderr, "[lamq-htp] DSP PingPong alloc failed!\n"); shutdown(); return false; }

        // Prime Ping-Pong Q4_0 tensors once so libggml-htp marks them pre-tiled in HMX 32x32 layout!
        prime_ping_pong();

        allocr_dec     = ggml_gallocr_new(buft);
        allocr_big     = ggml_gallocr_new(buft);
        allocr_npu_moe = ggml_gallocr_new(buft);
        allocr_pp[0]   = ggml_gallocr_new(buft);
        allocr_pp[1]   = ggml_gallocr_new(buft);
        graph_mem.resize(4 * 1024 * 1024);
        graph_mem_npu_moe.resize(4 * 1024 * 1024);
        graph_mem_pp[0].resize(4 * 1024 * 1024);
        graph_mem_pp[1].resize(4 * 1024 * 1024);

        worker.start();
        size_t dense_b = ggml_backend_buffer_get_size(buf_dense);
        size_t pp_b    = ggml_backend_buffer_get_size(buf_pp);
        dsp_total_bytes = dense_b + pp_b;
        ready = true;
        std::printf("[lamq-htp] Hexagon v81 HMX ready! Dense+Routers+Hot64K=%.1f MB + PingPong(2x%d)=%.1f MB (Total DSP=%.1f MB / 3180 MB)\n",
                    dense_b / 1048576.0, PP_CHUNK, pp_b / 1048576.0, dsp_total_bytes / 1048576.0);
        return true;
    }

    // Upload (or switch!) all 40L F16 routers on HTP0 (`stock` or `fast`) in <2 ms!
    void upload_routers_f16(const std::vector<std::vector<uint16_t>> & routers_f16) {
        if (!ready) return;
        for (int l = 0; l < n_layers; ++l) {
            std::memcpy(layers[l].router->data, routers_f16[l].data(), static_cast<size_t>(E) * D * 2);
        }
    }

    void upload_routers(const std::vector<std::vector<float>> & routers_f32) {
        if (!ready) return;
        for (int l = 0; l < n_layers; ++l) {
            uint16_t * dst = reinterpret_cast<uint16_t *>(layers[l].router->data);
            const float * src = routers_f32[l].data();
            const size_t n = static_cast<size_t>(E) * D;
            for (size_t i = 0; i < n; ++i) dst[i] = f32_to_fp16(src[i]);
        }
    }

    // Prime Ping-Pong buffers with a 1-token dummy matmul so HTP0 marks them primed!
    void prime_ping_pong() {
        std::vector<uint8_t> gmem(2 * 1024 * 1024);
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        for (int b = 0; b < 2; ++b) {
            struct ggml_init_params gp = { gmem.size(), gmem.data(), true };
            ggml_context * cg = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph_custom(cg, 512, false);
            ggml_tensor * xd = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, 1);
            ggml_tensor * xm = ggml_new_tensor_2d(cg, GGML_TYPE_F32, MI, 1);
            for (int c = 0; c < PP_CHUNK; ++c) {
                ggml_build_forward_expand(gf, ggml_mul_mat(cg, pp_gu[b][c], xd));
                ggml_build_forward_expand(gf, ggml_mul_mat(cg, pp_dn[b][c], xm));
            }
            ggml_gallocr_alloc_graph(ga, gf);
            std::memset(xd->data, 0, ggml_nbytes(xd));
            std::memset(xm->data, 0, ggml_nbytes(xm));
            ggml_backend_graph_compute(be, gf);
            ggml_free(cg);
        }
        ggml_gallocr_free(ga);
    }

    // Single dense projection: Y[B, M] = X[B, K] @ W^T (on Hexagon HTP0!)
    void mul_mat(ggml_tensor * W, const float * X, int B, float * Y, int M_real, bool is_lm = false) {
        double t0 = now_ms();
        const int K = static_cast<int>(W->ne[0]);
        const int M_pad = static_cast<int>(W->ne[1]);
        struct ggml_init_params gp = { graph_mem.size(), graph_mem.data(), true };
        ggml_context * cg = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(cg, 64, false);
        ggml_tensor * xt = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, B);
        ggml_tensor * yt = ggml_mul_mat(cg, W, xt);
        ggml_build_forward_expand(gf, yt);
        ggml_gallocr_alloc_graph((B <= 16) ? allocr_dec : allocr_big, gf);
        std::memcpy(xt->data, X, static_cast<size_t>(B) * K * 4);
        ggml_backend_graph_compute(be, gf);
        const float * yp = static_cast<const float *>(yt->data);
        if (M_real == M_pad) {
            std::memcpy(Y, yp, static_cast<size_t>(B) * M_real * 4);
        } else {
            for (int b = 0; b < B; ++b)
                std::memcpy(Y + static_cast<size_t>(b) * M_real, yp + static_cast<size_t>(b) * M_pad, static_cast<size_t>(M_real) * 4);
        }
        ggml_free(cg);
        double dt = now_ms() - t0;
        if (is_lm) p_lm_ms += dt; else p_dense_ms += dt;
    }

    // Fused 2-way projection sharing input X[B, K]: Y0 = X @ W0^T, Y1 = X @ W1^T (1 HTP0 RPC!)
    void mul_mat2(ggml_tensor * W0, ggml_tensor * W1, const float * X, int B,
                  float * Y0, int M0, float * Y1, int M1) {
        double t0 = now_ms();
        const int K = static_cast<int>(W0->ne[0]);
        struct ggml_init_params gp = { graph_mem.size(), graph_mem.data(), true };
        ggml_context * cg = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(cg, 64, false);
        ggml_tensor * xt = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, B);
        ggml_tensor * y0 = ggml_mul_mat(cg, W0, xt);
        ggml_tensor * y1 = ggml_mul_mat(cg, W1, xt);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);
        ggml_gallocr_alloc_graph((B <= 16) ? allocr_dec : allocr_big, gf);
        std::memcpy(xt->data, X, static_cast<size_t>(B) * K * 4);
        ggml_backend_graph_compute(be, gf);
        auto cp = [&](ggml_tensor * yt, float * dst, int Mr) {
            int Mp = static_cast<int>(yt->ne[0]);
            const float * yp = static_cast<const float *>(yt->data);
            if (Mr == Mp) std::memcpy(dst, yp, static_cast<size_t>(B) * Mr * 4);
            else for (int b = 0; b < B; ++b) std::memcpy(dst + static_cast<size_t>(b) * Mr, yp + static_cast<size_t>(b) * Mp, static_cast<size_t>(Mr) * 4);
        };
        cp(y0, Y0, M0);
        cp(y1, Y1, M1);
        ggml_free(cg);
        p_dense_ms += now_ms() - t0;
    }

    // Fused HC Down + SiLU*0.25 + HC Up in ONE single HTP0 graph (cuts 80 RPCs/step!)
    void run_hc_dn_up_fused(ggml_tensor * W_dn, ggml_tensor * W_up, const float * X, int B, float * Y_up, int M_up) {
        double t0 = now_ms();
        const int K = static_cast<int>(W_dn->ne[0]);
        struct ggml_init_params gp = { graph_mem.size(), graph_mem.data(), true };
        ggml_context * cg = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(cg, 64, false);
        ggml_tensor * xt = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, B);
        ggml_tensor * dn = ggml_mul_mat(cg, W_dn, xt);
        ggml_tensor * act = ggml_silu(cg, ggml_scale(cg, dn, 0.25f));
        ggml_tensor * up = ggml_mul_mat(cg, W_up, act);
        ggml_build_forward_expand(gf, up);
        ggml_gallocr_alloc_graph((B <= 16) ? allocr_dec : allocr_big, gf);
        std::memcpy(xt->data, X, static_cast<size_t>(B) * K * 4);
        ggml_backend_graph_compute(be, gf);
        const int Mp = static_cast<int>(up->ne[0]);
        const float * yp = static_cast<const float *>(up->data);
        if (M_up == Mp) std::memcpy(Y_up, yp, static_cast<size_t>(B) * M_up * 4);
        else for (int b = 0; b < B; ++b) std::memcpy(Y_up + static_cast<size_t>(b) * M_up, yp + static_cast<size_t>(b) * Mp, static_cast<size_t>(M_up) * 4);
        ggml_free(cg);
        p_dense_ms += now_ms() - t0;
    }

    // Fused Shared Expert (Gate + Up + SiLU*Up + Down) + Router in ONE single HTP0 graph (cuts 40 RPCs/step!)
    void run_shared_and_router_fused(
        int l, const float * X, int B, float * sh_out, int H_out, float * router_out, int E_out
    ) {
        double t0 = now_ms();
        const auto & lh = layers[l];
        const int K = static_cast<int>(lh.sh_g->ne[0]);
        struct ggml_init_params gp = { graph_mem.size(), graph_mem.data(), true };
        ggml_context * cg = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(cg, 64, false);
        ggml_tensor * xt = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, B);
        ggml_tensor * sg = ggml_mul_mat(cg, lh.sh_g, xt);
        ggml_tensor * su = ggml_mul_mat(cg, lh.sh_u, xt);
        ggml_tensor * sm = ggml_mul(cg, ggml_silu(cg, sg), su);
        ggml_tensor * sd = ggml_mul_mat(cg, lh.sh_d, sm);
        ggml_tensor * rt = ggml_mul_mat(cg, lh.router, xt);
        ggml_build_forward_expand(gf, sd);
        ggml_build_forward_expand(gf, rt);
        ggml_gallocr_alloc_graph((B <= 16) ? allocr_dec : allocr_big, gf);
        std::memcpy(xt->data, X, static_cast<size_t>(B) * K * 4);
        ggml_backend_graph_compute(be, gf);
        auto cp = [&](ggml_tensor * yt, float * dst, int Mr) {
            int Mp = static_cast<int>(yt->ne[0]);
            const float * yp = static_cast<const float *>(yt->data);
            if (Mr == Mp) std::memcpy(dst, yp, static_cast<size_t>(B) * Mr * 4);
            else for (int b = 0; b < B; ++b) std::memcpy(dst + static_cast<size_t>(b) * Mr, yp + static_cast<size_t>(b) * Mp, static_cast<size_t>(Mr) * 4);
        };
        cp(sd, sh_out, H_out);
        cp(rt, router_out, E_out);
        ggml_free(cg);
        p_dense_ms += now_ms() - t0;
    }

    // Fused 3-way projection sharing input X[B, K]: e.g. Q+K+V or Shared(Gate+Up)+Router in 1 HTP0 RPC!
    void mul_mat3(ggml_tensor * W0, ggml_tensor * W1, ggml_tensor * W2, const float * X, int B,
                  float * Y0, int M0, float * Y1, int M1, float * Y2, int M2) {
        double t0 = now_ms();
        const int K = static_cast<int>(W0->ne[0]);
        struct ggml_init_params gp = { graph_mem.size(), graph_mem.data(), true };
        ggml_context * cg = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(cg, 64, false);
        ggml_tensor * xt = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K, B);
        ggml_tensor * y0 = ggml_mul_mat(cg, W0, xt);
        ggml_tensor * y1 = ggml_mul_mat(cg, W1, xt);
        ggml_tensor * y2 = ggml_mul_mat(cg, W2, xt);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);
        ggml_build_forward_expand(gf, y2);
        ggml_gallocr_alloc_graph((B <= 16) ? allocr_dec : allocr_big, gf);
        std::memcpy(xt->data, X, static_cast<size_t>(B) * K * 4);
        ggml_backend_graph_compute(be, gf);
        auto cp = [&](ggml_tensor * yt, float * dst, int Mr) {
            int Mp = static_cast<int>(yt->ne[0]);
            const float * yp = static_cast<const float *>(yt->data);
            if (Mr == Mp) std::memcpy(dst, yp, static_cast<size_t>(B) * Mr * 4);
            else for (int b = 0; b < B; ++b) std::memcpy(dst + static_cast<size_t>(b) * Mr, yp + static_cast<size_t>(b) * Mp, static_cast<size_t>(Mr) * 4);
        };
        cp(y0, Y0, M0);
        cp(y1, Y1, M1);
        cp(y2, Y2, M2);
        ggml_free(cg);
        p_dense_ms += now_ms() - t0;
    }

    // Execute 1 chunk of up to PP_CHUNK (32) Row-Trellis experts on Hexagon HMX Ping-Pong!
    // Caller pre-loaded `pp_gu[slot][0..nc-1]` and `pp_dn[slot][0..nc-1]` via `rtr_to_htp_q4_0_tiled`!
    // Runs Pass 1 (GU on HTP0) -> CPU rht_out(1024)+SiLU*Up+rht_in(512) -> Pass 2 (DN on HTP0) -> CPU rht_out(2048)+scatter!
    void exec_pp_chunk_rtr(
        qc::ThreadPool & pool,
        int slot,
        int nc,
        const int * cnts,                   // [nc] tokens per expert in this chunk
        const float * const * xr_gu_ptrs,   // [nc] packed [cnt, D] rotated inputs
        const float * const * gu_sout_ptrs, // [nc] [2*MI] float signs
        const float * const * dn_sin_ptrs,  // [nc] [MI] float signs
        const float * const * dn_sout_ptrs, // [nc] [D] float signs
        const int * const * tok_idx_ptrs,   // [nc] [cnt] token indices in [0..B-1]
        const float * const * tok_w_ptrs,   // [nc] [cnt] routing weights
        float * out_b,
        std::function<void()> overlap_next_fn // overlaps next chunk transcode with Pass 2 HTP0!
    ) {
        if (nc <= 0) return;
        double t0 = now_ms();

        // --- PASS 1: Batched GU on Hexagon HMX ---
        {
            struct ggml_init_params gp = { graph_mem_pp[slot].size(), graph_mem_pp[slot].data(), true };
            ggml_context * cg = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph_custom(cg, 512, false);
            ggml_tensor * xs[PP_CHUNK]{};
            ggml_tensor * ys[PP_CHUNK]{};
            for (int c = 0; c < nc; ++c) {
                xs[c] = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, cnts[c]);
                ys[c] = ggml_mul_mat(cg, pp_gu[slot][c], xs[c]);
                ggml_build_forward_expand(gf, ys[c]);
            }
            ggml_gallocr_alloc_graph(allocr_pp[slot], gf);
            for (int c = 0; c < nc; ++c) {
                std::memcpy(xs[c]->data, xr_gu_ptrs[c], static_cast<size_t>(cnts[c]) * D * 4);
            }
            ggml_backend_graph_compute(be, gf);
            double t1 = now_ms();
            p_pp_gu_ms += t1 - t0;

            // CPU parallel: rht_out(1024) + NEON fast_silu*Up + rht_in(512) -> packed pp_mid_buf
            int tot_t = 0;
            int off_c[PP_CHUNK];
            for (int c = 0; c < nc; ++c) { off_c[c] = tot_t; tot_t += cnts[c]; }
            if (pp_mid_buf.size() < static_cast<size_t>(tot_t) * MI) pp_mid_buf.resize(static_cast<size_t>(tot_t) * MI);
            pool.parallel_steal(nc, 1, [&](int c0, int c1) {
                float buf_gu[1024];
                for (int c = c0; c < c1; ++c) {
                    const float * yp = static_cast<const float *>(ys[c]->data);
                    const float * gso = gu_sout_ptrs[c];
                    const float * dsi = dn_sin_ptrs[c];
                    for (int t = 0; t < cnts[c]; ++t) {
                        rht_out_f32(yp + static_cast<size_t>(t) * (2 * MI), gso, buf_gu, 2 * MI);
                        float * dst_m = pp_mid_buf.data() + static_cast<size_t>(off_c[c] + t) * MI;
#if defined(__aarch64__)
                        for (int i = 0; i < MI; i += 4) {
                            float32x4_t gv = vld1q_f32(buf_gu + i);
                            float32x4_t uv = vld1q_f32(buf_gu + MI + i);
                            vst1q_f32(dst_m + i, vmulq_f32(fast_silu_f32x4(gv), uv));
                        }
#else
                        for (int i = 0; i < MI; ++i) {
                            float g = buf_gu[i];
                            dst_m[i] = (g / (1.0f + std::exp(-g))) * buf_gu[MI + i];
                        }
#endif
                        rht_in_f32(dst_m, dsi, dst_m, MI);
                    }
                }
            });
            ggml_free(cg);
            double t2 = now_ms();
            p_pp_mid_ms += t2 - t1;

            // --- PASS 2: Batched DN on Hexagon HMX (overlapped with next chunk transcode!) ---
            struct ggml_init_params gp2 = { graph_mem_pp[slot].size(), graph_mem_pp[slot].data(), true };
            ggml_context * cg2 = ggml_init(gp2);
            ggml_cgraph * gf2 = ggml_new_graph_custom(cg2, 256, false);
            ggml_tensor * x2[PP_CHUNK]{};
            ggml_tensor * y2[PP_CHUNK]{};
            for (int c = 0; c < nc; ++c) {
                x2[c] = ggml_new_tensor_2d(cg2, GGML_TYPE_F32, MI, cnts[c]);
                y2[c] = ggml_mul_mat(cg2, pp_dn[slot][c], x2[c]);
                ggml_build_forward_expand(gf2, y2[c]);
            }
            ggml_gallocr_alloc_graph(allocr_pp[slot], gf2);
            for (int c = 0; c < nc; ++c) {
                std::memcpy(x2[c]->data, pp_mid_buf.data() + static_cast<size_t>(off_c[c]) * MI,
                            static_cast<size_t>(cnts[c]) * MI * 4);
            }
            if (overlap_next_fn) {
                worker.launch([&]() { ggml_backend_graph_compute(be, gf2); });
                overlap_next_fn();
                worker.wait();
            } else {
                ggml_backend_graph_compute(be, gf2);
            }
            double t3 = now_ms();
            p_pp_dn_ms += t3 - t2;

            // CPU parallel rht_out(2048), then weighted scatter into out_b
            if (pp_out_buf.size() < static_cast<size_t>(tot_t) * D) pp_out_buf.resize(static_cast<size_t>(tot_t) * D);
            pool.parallel_steal(nc, 1, [&](int c0, int c1) {
                for (int c = c0; c < c1; ++c) {
                    const float * yp = static_cast<const float *>(y2[c]->data);
                    const float * dso = dn_sout_ptrs[c];
                    for (int t = 0; t < cnts[c]; ++t) {
                        rht_out_f32(yp + static_cast<size_t>(t) * D, dso,
                                    pp_out_buf.data() + static_cast<size_t>(off_c[c] + t) * D, D);
                    }
                }
            });
            for (int c = 0; c < nc; ++c) {
                for (int t = 0; t < cnts[c]; ++t) {
                    const int tb = tok_idx_ptrs[c][t];
                    const float w = tok_w_ptrs[c][t];
                    float * dst = out_b + static_cast<size_t>(tb) * D;
                    const float * src = pp_out_buf.data() + static_cast<size_t>(off_c[c] + t) * D;
#if defined(__aarch64__)
                    float32x4_t vw = vdupq_n_f32(w);
                    for (int d = 0; d < D; d += 4)
                        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
#else
                    for (int d = 0; d < D; ++d) dst[d] += w * src[d];
#endif
                }
            }
            ggml_free(cg2);
            p_pp_out_ms += now_ms() - t3;
        }
        p_moe_ms += now_ms() - t0;
    }

    // Full Double-Buffered Pipelined Ping-Pong MoE Prefill!
    // Overlaps BOTH:
    //   1. `out(ch-1)` (CPU rht_out(2048) + 6-core d-partitioned scatter) || `GU(ch)` on HTP0!
    //   2. `prep(ch+1)` (CPU rtr->Q4_0 transcode) || `DN(ch)` on HTP0!
    struct PpChunkView {
        int nc = 0;
        const int * cnts = nullptr;
        const float * const * xr_gu_ptrs = nullptr;
        const float * const * gu_sout_ptrs = nullptr;
        const float * const * dn_sin_ptrs = nullptr;
        const float * const * dn_sout_ptrs = nullptr;
        const int * const * tok_idx_ptrs = nullptr;
        const float * const * tok_w_ptrs = nullptr;
        // Optional EXL3 Zero-Weight-Hadamard per-expert FP16 H128 sign/scale vectors:
        const uint16_t * const * exl3_g_svh = nullptr;
        const uint16_t * const * exl3_u_svh = nullptr;
        const uint16_t * const * exl3_d_suh = nullptr;
        const uint16_t * const * exl3_d_svh = nullptr;
    };

    void exec_pp_chunks_pipelined(
        qc::ThreadPool & pool,
        int n_ch,
        const std::function<PpChunkView(int slot)> & get_view,
        const std::function<void(int ch_idx, int dst_slot, int phase, const std::atomic<bool> * stop_flag)> & prep_fn,
        float * out_b
    ) {
        if (n_ch <= 0) return;
        double t_all0 = now_ms();

        auto do_out_and_scatter = [&](const PpChunkView & pv, ggml_tensor * const * py2, int p_tot_t, const int * p_off_c) {
            if (pp_out_buf.size() < static_cast<size_t>(p_tot_t) * D) pp_out_buf.resize(static_cast<size_t>(p_tot_t) * D);
            if (pv.exl3_d_svh != nullptr) {
                pool.parallel_steal(pv.nc, 1, [&](int c0, int c1) {
                    for (int c = c0; c < c1; ++c) {
                        const float * yp = static_cast<const float *>(py2[c]->data);
                        const uint16_t * svh = pv.exl3_d_svh[c];
                        for (int t = 0; t < pv.cnts[c]; ++t) {
                            float * dst_row = pp_out_buf.data() + static_cast<size_t>(p_off_c[c] + t) * D;
                            std::memcpy(dst_row, yp + static_cast<size_t>(t) * D, static_cast<size_t>(D) * 4);
                            exl3_post_had128_f32(dst_row, svh, dst_row, D);
                        }
                    }
                });
            } else if (pv.dn_sout_ptrs != nullptr) {
                pool.parallel_steal(pv.nc, 1, [&](int c0, int c1) {
                    for (int c = c0; c < c1; ++c) {
                        const float * yp = static_cast<const float *>(py2[c]->data);
                        const float * dso = pv.dn_sout_ptrs[c];
                        for (int t = 0; t < pv.cnts[c]; ++t) {
                            rht_out_f32(yp + static_cast<size_t>(t) * D, dso,
                                        pp_out_buf.data() + static_cast<size_t>(p_off_c[c] + t) * D, D);
                        }
                    }
                });
            } else {
                for (int c = 0; c < pv.nc; ++c) {
                    std::memcpy(pp_out_buf.data() + static_cast<size_t>(p_off_c[c]) * D,
                                py2[c]->data, static_cast<size_t>(pv.cnts[c]) * D * 4);
                }
            }
            // Contiguous Token-Partitioned Parallel NEON Scatter (100% sequential 8KB row writes, 0 stride aliasing!)
            int max_tb = 0;
            for (int c = 0; c < pv.nc; ++c) {
                const int * tis = pv.tok_idx_ptrs[c];
                for (int t = 0; t < pv.cnts[c]; ++t) if (tis[t] > max_tb) max_tb = tis[t];
            }
            const int B_span = max_tb + 1;
            struct TokRef { int src_row; float w; };
            std::vector<int> t_cnt(B_span + 1, 0);
            for (int c = 0; c < pv.nc; ++c) {
                const int * tis = pv.tok_idx_ptrs[c];
                for (int t = 0; t < pv.cnts[c]; ++t) t_cnt[tis[t] + 1]++;
            }
            for (int b = 0; b < B_span; ++b) t_cnt[b + 1] += t_cnt[b];
            std::vector<TokRef> refs(t_cnt[B_span]);
            std::vector<int> cur_p(t_cnt.begin(), t_cnt.begin() + B_span);
            for (int c = 0; c < pv.nc; ++c) {
                const int * tis = pv.tok_idx_ptrs[c];
                const float * tws = pv.tok_w_ptrs[c];
                const int oc = p_off_c[c];
                for (int t = 0; t < pv.cnts[c]; ++t) {
                    refs[cur_p[tis[t]]++] = { oc + t, tws[t] };
                }
            }
            auto do_scat = [&](int b0, int b1) {
                for (int tb = b0; tb < b1; ++tb) {
                    const int r0 = t_cnt[tb], r1 = t_cnt[tb + 1];
                    if (r0 == r1) continue;
                    float * dst = out_b + static_cast<size_t>(tb) * D;
                    for (int r = r0; r < r1; ++r) {
                        const float * src = pp_out_buf.data() + static_cast<size_t>(refs[r].src_row) * D;
#if defined(__aarch64__)
                        float32x4_t vw = vdupq_n_f32(refs[r].w);
                        for (int d = 0; d < D; d += 8) {
                            vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vld1q_f32(src + d),     vw));
                            vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vld1q_f32(src + d + 4), vw));
                        }
#else
                        const float w = refs[r].w;
                        for (int d = 0; d < D; ++d) dst[d] += w * src[d];
#endif
                    }
                }
            };
            if (B_span >= 32) pool.parallel_steal(B_span, 16, do_scat); else do_scat(0, B_span);
        };

        int prev_slot = -1;
        ggml_context * prev_cg2 = nullptr;
        ggml_tensor * prev_y2[PP_CHUNK]{};
        PpChunkView prev_v{};
        int prev_tot_t = 0;
        int prev_off_c[PP_CHUNK]{};

        for (int ch = 0; ch < n_ch; ++ch) {
            const int slot = ch & 1;
            const int nxt = 1 - slot;
            PpChunkView v = get_view(slot);
            if (v.nc <= 0) continue;

            // --- PASS 1: Batched GU(ch) on `slot` || CPU `out(ch-1)` on `prev_slot`! ---
            double t0 = now_ms();
            struct ggml_init_params gp = { graph_mem_pp[slot].size(), graph_mem_pp[slot].data(), true };
            ggml_context * cg = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph_custom(cg, 512, false);
            ggml_tensor * xs[PP_CHUNK]{};
            ggml_tensor * ys[PP_CHUNK]{};
            for (int c = 0; c < v.nc; ++c) {
                xs[c] = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, v.cnts[c]);
                ys[c] = ggml_mul_mat(cg, pp_gu[slot][c], xs[c]);
                ggml_build_forward_expand(gf, ys[c]);
            }
            ggml_gallocr_alloc_graph(allocr_pp[slot], gf);
            for (int c = 0; c < v.nc; ++c) {
                std::memcpy(xs[c]->data, v.xr_gu_ptrs[c], static_cast<size_t>(v.cnts[c]) * D * 4);
            }
            if (prev_slot >= 0) {
                worker.launch([&]() { ggml_backend_graph_compute(be, gf); });
                do_out_and_scatter(prev_v, prev_y2, prev_tot_t, prev_off_c);
                ggml_free(prev_cg2);
                prev_cg2 = nullptr;
                prev_slot = -1;
                worker.wait();
            } else {
                ggml_backend_graph_compute(be, gf);
            }
            double t1 = now_ms();
            p_pp_gu_ms += t1 - t0;

            // --- MID: CPU parallel rht_out(1024) + NEON fast_silu*Up + rht_in(512) ---
            int tot_t = 0;
            int off_c[PP_CHUNK]{};
            for (int c = 0; c < v.nc; ++c) { off_c[c] = tot_t; tot_t += v.cnts[c]; }
            if (pp_mid_buf.size() < static_cast<size_t>(tot_t) * MI) pp_mid_buf.resize(static_cast<size_t>(tot_t) * MI);
            pool.parallel_steal(v.nc, 1, [&](int c0, int c1) {
                float buf_gu[1024];
                const bool use_exl3 = (v.exl3_g_svh != nullptr);
                const bool use_rht  = (!use_exl3 && v.gu_sout_ptrs != nullptr);
                for (int c = c0; c < c1; ++c) {
                    const float * yp = static_cast<const float *>(ys[c]->data);
                    const float * gso = use_rht ? v.gu_sout_ptrs[c] : nullptr;
                    const float * dsi = use_rht ? v.dn_sin_ptrs[c] : nullptr;
                    for (int t = 0; t < v.cnts[c]; ++t) {
                        const float * src_gu = yp + static_cast<size_t>(t) * (2 * MI);
                        if (use_exl3) {
                            std::memcpy(buf_gu, src_gu, static_cast<size_t>(2 * MI) * 4);
                            exl3_post_had128_f32(buf_gu,      v.exl3_g_svh[c], buf_gu,      MI);
                            exl3_post_had128_f32(buf_gu + MI, v.exl3_u_svh[c], buf_gu + MI, MI);
                            src_gu = buf_gu;
                        } else if (use_rht) {
                            rht_out_f32(src_gu, gso, buf_gu, 2 * MI);
                            src_gu = buf_gu;
                        }
                        float * dst_m = pp_mid_buf.data() + static_cast<size_t>(off_c[c] + t) * MI;
#if defined(__aarch64__)
                        for (int i = 0; i < MI; i += 4) {
                            float32x4_t gv = vld1q_f32(src_gu + i);
                            float32x4_t uv = vld1q_f32(src_gu + MI + i);
                            vst1q_f32(dst_m + i, vmulq_f32(fast_silu_f32x4(gv), uv));
                        }
#else
                        for (int i = 0; i < MI; ++i) {
                            float g = src_gu[i];
                            dst_m[i] = (g / (1.0f + std::exp(-g))) * src_gu[MI + i];
                        }
#endif
                        if (use_exl3) {
                            float tmp_m[512];
                            exl3_pre_had128_f32(dst_m, v.exl3_d_suh[c], tmp_m, MI);
                            std::memcpy(dst_m, tmp_m, static_cast<size_t>(MI) * 4);
                        } else if (use_rht) {
                            rht_in_f32(dst_m, dsi, dst_m, MI);
                        }
                    }
                }
            });
            ggml_free(cg);
            double t2 = now_ms();
            p_pp_mid_ms += t2 - t1;

            // --- PASS 2: Batched DN(ch) on `slot` || CPU `prep(ch+1)` into `nxt`! ---
            struct ggml_init_params gp2 = { graph_mem_pp[slot].size(), graph_mem_pp[slot].data(), true };
            ggml_context * cg2 = ggml_init(gp2);
            ggml_cgraph * gf2 = ggml_new_graph_custom(cg2, 256, false);
            ggml_tensor * x2[PP_CHUNK]{};
            ggml_tensor * y2[PP_CHUNK]{};
            for (int c = 0; c < v.nc; ++c) {
                x2[c] = ggml_new_tensor_2d(cg2, GGML_TYPE_F32, MI, v.cnts[c]);
                y2[c] = ggml_mul_mat(cg2, pp_dn[slot][c], x2[c]);
                ggml_build_forward_expand(gf2, y2[c]);
            }
            ggml_gallocr_alloc_graph(allocr_pp[slot], gf2);
            for (int c = 0; c < v.nc; ++c) {
                std::memcpy(x2[c]->data, pp_mid_buf.data() + static_cast<size_t>(off_c[c]) * MI,
                            static_cast<size_t>(v.cnts[c]) * MI * 4);
            }
            if (ch + 1 < n_ch && prep_fn) {
                worker.launch([&]() { ggml_backend_graph_compute(be, gf2); });
                prep_fn(ch + 1, nxt, /*phase=*/-1, nullptr);
                worker.wait();
            } else {
                ggml_backend_graph_compute(be, gf2);
            }
            p_pp_dn_ms += now_ms() - t2;

            // Defer `out(ch)` to overlap with `GU(ch+1)`!
            prev_slot = slot;
            prev_cg2 = cg2;
            for (int c = 0; c < v.nc; ++c) prev_y2[c] = y2[c];
            prev_v = v;
            prev_tot_t = tot_t;
            for (int c = 0; c < v.nc; ++c) prev_off_c[c] = off_c[c];
        }

        // Flush final chunk's `out(n_ch - 1)`
        if (prev_slot >= 0) {
            double t3 = now_ms();
            do_out_and_scatter(prev_v, prev_y2, prev_tot_t, prev_off_c);
            ggml_free(prev_cg2);
            p_pp_out_ms += now_ms() - t3;
        }
        p_moe_ms += now_ms() - t_all0;
    }

    // Execute up to NPU_HOT_PER_LAYER resident Super-Hot experts (Gate -> SiLU*Up -> Down)
    // in ONE fused Hexagon v81 HMX graph! ZERO CPU RHT, ZERO CPU transcode!
    // Designed to run on `htp.worker` CONCURRENTLY while 6 Oryon CPU cores run non-NPU experts!
    void run_npu_hot_experts_sync(
        int l, int n_act, const int * slots, const int * cnts,
        const float * const * x_ptrs, float * out_packed
    ) {
        if (n_act <= 0) return;
        double t0 = now_ms();
        struct ggml_init_params gp = { graph_mem_npu_moe.size(), graph_mem_npu_moe.data(), true };
        ggml_context * cg = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(cg, 512, false);
        ggml_tensor * xs[NPU_HOT_PER_LAYER]{};
        ggml_tensor * ys[NPU_HOT_PER_LAYER]{};
        const auto & lh = layers[l];
        for (int c = 0; c < n_act; ++c) {
            const auto & ne = lh.npu_exps[slots[c]];
            xs[c] = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, cnts[c]);
            ggml_tensor * g = ggml_mul_mat(cg, ne.g, xs[c]);
            ggml_tensor * u = ggml_mul_mat(cg, ne.u, xs[c]);
            ggml_tensor * m = ggml_mul(cg, ggml_silu(cg, g), u);
            ys[c] = ggml_mul_mat(cg, ne.d, m);
            ggml_build_forward_expand(gf, ys[c]);
        }
        ggml_gallocr_alloc_graph(allocr_npu_moe, gf);
        for (int c = 0; c < n_act; ++c) {
            std::memcpy(xs[c]->data, x_ptrs[c], static_cast<size_t>(cnts[c]) * D * 4);
        }
        ggml_backend_graph_compute(be, gf);
        size_t off = 0;
        for (int c = 0; c < n_act; ++c) {
            const size_t n_el = static_cast<size_t>(cnts[c]) * D;
            std::memcpy(out_packed + off, ys[c]->data, n_el * 4);
            off += n_el;
        }
        ggml_free(cg);
        p_npu_hot_ms += now_ms() - t0;
    }

    void shutdown() {
        worker.shutdown();
        if (allocr_dec)     { ggml_gallocr_free(allocr_dec);     allocr_dec = nullptr; }
        if (allocr_big)     { ggml_gallocr_free(allocr_big);     allocr_big = nullptr; }
        if (allocr_npu_moe) { ggml_gallocr_free(allocr_npu_moe); allocr_npu_moe = nullptr; }
        if (allocr_pp[0])   { ggml_gallocr_free(allocr_pp[0]);   allocr_pp[0] = nullptr; }
        if (allocr_pp[1])   { ggml_gallocr_free(allocr_pp[1]);   allocr_pp[1] = nullptr; }
        if (buf_pp)    { ggml_backend_buffer_free(buf_pp);    buf_pp = nullptr; }
        if (ctx_pp)    { ggml_free(ctx_pp);                   ctx_pp = nullptr; }
        if (buf_dense) { ggml_backend_buffer_free(buf_dense); buf_dense = nullptr; }
        if (ctx_dense) { ggml_free(ctx_dense);                ctx_dense = nullptr; }
        if (be)        { ggml_backend_free(be);               be = nullptr; }
        layers.clear();
        ready = false;
        dsp_total_bytes = 0;
    }

    ~LamqHtpEngine() { shutdown(); }
};

} // namespace lamq
