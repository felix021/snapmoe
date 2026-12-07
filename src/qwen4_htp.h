#pragma once
// ============================================================================
// SnapMoE Qwen4-35B-A3B Hexagon v81 HMX NPU Backend (qwen4_htp.h)
//
// Zero-loss native Q4_0 Dense + F16 Router + Hot-64K LM Head + Bit-Exact
// BlockQ2_0 -> HTP Q4_0 32x32 Tile Double-Buffered Ping-Pong MoE!
//
// DSP vmem footprint on OnePlus 15 (SM8850, 3,180 MB CDSP cap):
//   - 40L Q4_0 Dense (HC + 30L DeltaNet + 10L FullAttn + 40L Shared) : ~967 MB
//   - 40L F16 Router + Hot-64K Q4_0 LM Head                          :  ~88 MB
//   - Double-Buffered Ping-Pong MoE (2 x 32 experts in Q4_0 tiles)   : ~113 MB
//   - Total DSP vmem : ~1,168 MB / 3,180 MB (36.7%, 0 watchdog risk!)
//   - Host dense page cache evicted immediately -> 0 MB host duplication!
// ============================================================================
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <unordered_map>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <algorithm>
#include <atomic>
#include <time.h>
#include <arm_neon.h>

namespace qwen4_htp {

static inline double now_s() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Precomputed 256-entry LUT mapping 1 byte of BlockQ2_0 (4 x 2-bit values in {0,1,2,3})
// to 4 unpacked Q4_0 nibbles in {7,8,9,10} (representing {-1, 0, +1, +2} + 8)!
// Byte i of uint32_t holds nibble for weight i (high 4 bits = 0).
struct Q2ToNibLut {
    uint32_t lut[256];
    Q2ToNibLut() {
        for (int b = 0; b < 256; b++) {
            uint32_t v0 = (uint32_t)((b >> 0) & 3) + 7u;
            uint32_t v1 = (uint32_t)((b >> 2) & 3) + 7u;
            uint32_t v2 = (uint32_t)((b >> 4) & 3) + 7u;
            uint32_t v3 = (uint32_t)((b >> 6) & 3) + 7u;
            lut[b] = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
        }
    }
};
static inline const uint32_t *q2_nib_lut() {
    static const Q2ToNibLut tbl;
    return tbl.lut;
}

// 100% BIT-EXACT BlockQ2_0 (64 weights/block, {-1,0,+1,+2}*d) -> Primed HTP0 HMX Q4_0 32x32 Tiles!
// Each 64-weight BlockQ2_0 expands into TWO adjacent 32x32 HTP0 Q4_0 tiles (kt0=2*b64, kt1=2*b64+1)
// sharing the exact same FP16 scale d. Zero quantization loss!
static inline void q2_0_to_htp_q4_0_tiled(
    const uint8_t *src_q2, int M, int K, uint8_t *htp_dst
) {
    const uint32_t *LUT = q2_nib_lut();
    const int nb64 = K / 64;
    const int n_ktiles = K / 32;
    const size_t row_bytes = (size_t)nb64 * sizeof(qc::BlockQ2_0);
    const int n_mt = M / 32;

    for (int mt = 0; mt < n_mt; mt++) {
        uint8_t *tile_row = htp_dst + (size_t)mt * n_ktiles * 576;
        const uint8_t *rbase = src_q2 + (size_t)(mt * 32) * row_bytes;

        for (int b64 = 0; b64 < nb64; b64++) {
            uint8_t *td0 = tile_row + (size_t)(2 * b64 + 0) * 576;
            uint8_t *td1 = tile_row + (size_t)(2 * b64 + 1) * 576;
            uint16_t *sc0 = (uint16_t *)(td0 + 512);
            uint16_t *sc1 = (uint16_t *)(td1 + 512);

            for (int r = 0; r < 32; r++) {
                const auto *blk = reinterpret_cast<const qc::BlockQ2_0 *>(
                    rbase + (size_t)r * row_bytes + (size_t)b64 * sizeof(qc::BlockQ2_0));
                sc0[r] = blk->d;
                sc1[r] = blk->d;
                const uint8_t *qs = blk->qs;
                const int half_off = (r >= 16) ? 64 : 0;
                const int mi_off = (r & 15) * 4;

                // First 32 weights -> tile td0 (qs[0..7])
                for (int p = 0; p < 4; p++) {
                    uint32_t w4 = LUT[qs[2 * p]] | (LUT[qs[2 * p + 1]] << 4);
                    memcpy(td0 + p * 128 + half_off + mi_off, &w4, 4);
                }
                // Next 32 weights -> tile td1 (qs[8..15])
                for (int p = 0; p < 4; p++) {
                    uint32_t w4 = LUT[qs[8 + 2 * p]] | (LUT[qs[8 + 2 * p + 1]] << 4);
                    memcpy(td1 + p * 128 + half_off + mi_off, &w4, 4);
                }
            }
        }
    }
}

// Copy standard GGUF Q4_0 rows (or unpack TileQ4_0_4r if pre-packed) into HTP0 Q4_0 tensor (zero-padding M -> M_pad)
static inline void upload_q4_0_to_htp(
    const qc::TensorInfo &src, bool is_prepacked_4r, ggml_tensor *dst, int row_start, int n_rows
) {
    const int K = (int)src.ne[0];
    const int M_pad = (int)dst->ne[1];
    const size_t src_rs = src.row_bytes();
    const size_t dst_rs = dst->nb[1];
    uint8_t *dp = (uint8_t *)dst->data;

    if (!is_prepacked_4r) {
        for (int r = 0; r < n_rows; r++) {
            memcpy(dp + (size_t)r * dst_rs, src.data + (size_t)(row_start + r) * src_rs, src_rs);
        }
    } else {
        // Unpack TileQ4_0_4r 4-row groups back to standard BlockQ4_0
        std::vector<uint8_t> tmp(4 * src_rs);
        std::vector<uint8_t> tmp_u;
        for (int r = 0; r < n_rows; r += 4) {
            int gr = row_start + r;
            memcpy(tmp.data(), src.data + (size_t)gr * src_rs, 4 * src_rs);
            qc::PackedQ4_0::unpack_4rows_inplace(tmp.data(), K, tmp_u);
            int cnt = std::min(4, n_rows - r);
            for (int j = 0; j < cnt; j++)
                memcpy(dp + (size_t)(r + j) * dst_rs, tmp.data() + (size_t)j * src_rs, src_rs);
        }
    }
    for (int r = n_rows; r < M_pad; r++) {
        memset(dp + (size_t)r * dst_rs, 0, dst_rs);
    }
}

// Upload F32 / F16 / Q4_0 / Q8_0 small matrix as F16 into HTP0 (zero-padding M -> M_pad)
static inline void upload_as_f16_to_htp(const qc::TensorInfo &src, ggml_tensor *dst) {
    const int K = (int)src.ne[0];
    const int M = (int)src.ne[1];
    const int M_pad = (int)dst->ne[1];
    __fp16 *dp = (__fp16 *)dst->data;
    std::vector<float> row(K);
    for (int r = 0; r < M; r++) {
        qc::dequant_row(src, r, row.data());
        __fp16 *dr = dp + (size_t)r * K;
        for (int c = 0; c < K; c++) dr[c] = (__fp16)row[c];
    }
    for (int r = M; r < M_pad; r++) {
        memset(dp + (size_t)r * K, 0, (size_t)K * 2);
    }
}

struct AsyncWorker {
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
                    std::unique_lock<std::mutex> lk(mu);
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
    void launch(F &&f) {
        { std::lock_guard<std::mutex> lk(mu); fn = std::forward<F>(f); busy = true; }
        cv_go.notify_one();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !busy; });
    }
    ~AsyncWorker() { shutdown(); }
};

struct HtpWeight {
    ggml_tensor *t = nullptr;
    int K = 0, M = 0, M_pad = 0;
};

struct PendingScatter {
    bool valid = false;
    ggml_context *cg = nullptr;
    int nc = 0;
    int slot_eids[64]{};
    int nraw[64]{};
    const float *od_ptrs[64]{};
};

struct Qwen4HtpEngine {
    static constexpr int PP_CHUNK = 32; // 96 experts = 3 chunks of 32!
    static constexpr int MAX_PP_B = 512;

    bool ready = false;
    ggml_backend_t be = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;

    ggml_context *ctx_dense = nullptr;
    ggml_backend_buffer_t buf_dense = nullptr;
    std::unordered_map<const qc::TensorInfo *, HtpWeight> wmap;

    // Hot-64K + special tokens LM head on HTP0 (72 MB vs 272 MB full!)
    ggml_tensor *lm_hot = nullptr;
    ggml_tensor *lm_sp  = nullptr;
    int lm_hot_n = 0, lm_sp_start = 0, lm_sp_n = 0;

    // 40L F16 routers + shared experts quick pointers
    ggml_tensor *routers[64]{};
    ggml_tensor *sh_g[64]{}, *sh_u[64]{}, *sh_d[64]{};

    // Double-buffered Ping-Pong MoE Arena (2 x 32 experts = 113 MB!)
    ggml_context *ctx_pp = nullptr;
    ggml_backend_buffer_t buf_pp = nullptr;
    ggml_tensor *pp_g[2][PP_CHUNK]{};
    ggml_tensor *pp_u[2][PP_CHUNK]{};
    ggml_tensor *pp_d[2][PP_CHUNK]{};

    // Persistent X_layer_htp for zero-copy ggml_get_rows MoE gather
    ggml_context *ctx_xlayer = nullptr;
    ggml_backend_buffer_t buf_xlayer = nullptr;
    ggml_tensor *x_layer_htp = nullptr;

    ggml_gallocr_t allocr_dense = nullptr;
    ggml_gallocr_t allocr_dec   = nullptr;
    ggml_gallocr_t allocr_pp[2]{};
    std::vector<uint8_t> graph_mem;
    std::vector<uint8_t> graph_mem_pp[2];

    AsyncWorker htp_worker;

    int D = 2048, F = 512, E = 96, n_layers = 40;
    size_t dsp_total_bytes = 0;
    double p_dense_ms = 0, p_moe_htp_ms = 0, p_moe_ovl_ms = 0, p_lm_ms = 0;

    void reset_prof() { p_dense_ms = p_moe_htp_ms = p_moe_ovl_ms = p_lm_ms = 0; }

    inline const HtpWeight *find(const qc::TensorInfo *ti) const {
        auto it = wmap.find(ti);
        return (it != wmap.end()) ? &it->second : nullptr;
    }

    inline ggml_gallocr_t pick_allocr(int B) const { return (B <= 16) ? allocr_dec : allocr_dense; }

    // Upload all Q4_0 Dense + F16 Router + Hot-64K LM Head to Hexagon v81 HMX and evict host page cache!
    bool init(const char *lib_dir, qc::GgufFile &gguf, qc::ThreadPool &pool,
              int n_layer_in, int n_embd_in, int n_ff_exp_in, int n_expert_in,
              const qc::TensorInfo *output_w, int hot_n = 65536) {
        shutdown();
        static bool loaded = false;
        if (!loaded) {
            ggml_backend_load_all_from_path(lib_dir);
            loaded = true;
        }
        ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
        if (!dev) { fprintf(stderr, "[qwen4-htp] HTP0 device not found!\n"); return false; }
        be = ggml_backend_dev_init(dev, nullptr);
        if (!be) { fprintf(stderr, "[qwen4-htp] HTP0 init failed!\n"); return false; }
        buft = ggml_backend_get_default_buffer_type(be);

        n_layers = n_layer_in; D = n_embd_in; F = n_ff_exp_in; E = n_expert_in;
        const bool is_prepacked = gguf.has_prepacked_q4_4r();

        // Collect all Dense Q4_0 / small F32 tensors we want resident on HTP0
        struct UploadJob {
            const qc::TensorInfo *src;
            ggml_tensor *dst;
            bool as_f16;
            bool prepacked;
            int row_start;
            int n_rows;
        };
        std::vector<UploadJob> jobs;

        struct ggml_init_params pw = { 64 * 1024 * 1024, nullptr, true };
        ctx_dense = ggml_init(pw);

        auto add_dense = [&](const qc::TensorInfo *ti, bool allow_f16_small = false) -> ggml_tensor * {
            if (!ti) return nullptr;
            if (wmap.count(ti)) return wmap[ti].t;
            int K = (int)ti->ne[0], M = (int)ti->ne[1];
            if ((K & 31) != 0) return nullptr;
            int M_pad = (M + 31) & ~31;
            if (ti->type == qc::TensorType::Q4_0) {
                ggml_tensor *gt = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, K, M_pad);
                wmap[ti] = { gt, K, M, M_pad };
                bool pp = is_prepacked && qc::GgufFile::is_prepack_q4_4r_target(ti->name, *ti);
                jobs.push_back({ ti, gt, false, pp, 0, M });
                return gt;
            } else if (allow_f16_small && M <= 512 && (ti->type == qc::TensorType::F32 || ti->type == qc::TensorType::F16 || ti->type == qc::TensorType::Q8_0)) {
                ggml_tensor *gt = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_F16, K, M_pad);
                wmap[ti] = { gt, K, M, M_pad };
                jobs.push_back({ ti, gt, true, false, 0, M });
                return gt;
            }
            return nullptr;
        };

        for (int l = 0; l < n_layers; l++) {
            std::string p = "blk." + std::to_string(l) + ".";
            add_dense(gguf.find(p + "hc_attn_down_inject.weight"));
            add_dense(gguf.find(p + "hc_attn_down.weight"));
            add_dense(gguf.find(p + "hc_attn_up.weight"));
            add_dense(gguf.find(p + "hc_ffn_down_inject.weight"));
            add_dense(gguf.find(p + "hc_ffn_down.weight"));
            add_dense(gguf.find(p + "hc_ffn_up.weight"));

            add_dense(gguf.find(p + "attn_qkv_gate.weight"));
            add_dense(gguf.find(p + "ssm_beta_alpha.weight"), true);
            add_dense(gguf.find(p + "ssm_out.weight"));

            add_dense(gguf.find(p + "attn_q.weight"));
            add_dense(gguf.find(p + "attn_k.weight"));
            add_dense(gguf.find(p + "attn_v.weight"));
            add_dense(gguf.find(p + "attn_output.weight"));

            sh_g[l] = add_dense(gguf.find(p + "ffn_gate_shexp.weight"));
            sh_u[l] = add_dense(gguf.find(p + "ffn_up_shexp.weight"));
            sh_d[l] = add_dense(gguf.find(p + "ffn_down_shexp.weight"));
            routers[l] = add_dense(gguf.find(p + "ffn_gate_inp.weight"), true);
        }
        add_dense(gguf.find("output_hc_down.weight"));
        add_dense(gguf.find("output_hc_up.weight"));

        // Hot-64K + special tokens LM head on HTP0 (~72 MB!)
        if (output_w && output_w->type == qc::TensorType::Q4_0) {
            int V = (int)output_w->ne[1];
            lm_hot_n = std::min(V, hot_n);
            int hot_pad = (lm_hot_n + 31) & ~31;
            lm_hot = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, hot_pad);
            jobs.push_back({ output_w, lm_hot, false, false, 0, lm_hot_n });
            if (V > 248040) {
                lm_sp_start = 248040;
                lm_sp_n = V - lm_sp_start;
                int sp_pad = (lm_sp_n + 31) & ~31;
                lm_sp = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, sp_pad);
                jobs.push_back({ output_w, lm_sp, false, false, lm_sp_start, lm_sp_n });
            }
        }

        buf_dense = ggml_backend_alloc_ctx_tensors(ctx_dense, be);
        if (!buf_dense) {
            fprintf(stderr, "[qwen4-htp] Dense HTP0 alloc failed!\n");
            shutdown();
            return false;
        }

        // Parallel upload + immediate host page-cache eviction (0 MB host duplication!)
        pool.begin_active();
        pool.parallel_steal((int)jobs.size(), 1, [&](int j0, int j1) {
            for (int j = j0; j < j1; j++) {
                const auto &jb = jobs[j];
                if (jb.as_f16) upload_as_f16_to_htp(*jb.src, jb.dst);
                else           upload_q4_0_to_htp(*jb.src, jb.prepacked, jb.dst, jb.row_start, jb.n_rows);
            }
        });
        pool.end_active();

        // Evict uploaded dense tensors from host page cache immediately!
        for (const auto &kv : wmap) gguf.drop_tensor_page_cache(*kv.first);
        if (output_w) gguf.drop_tensor_page_cache(*output_w);

        // 2. Allocate Double-Buffered Ping-Pong MoE Arena (2 x 32 experts = 113 MB!)
        ctx_pp = ggml_init(pw);
        for (int b = 0; b < 2; b++) {
            for (int e = 0; e < PP_CHUNK; e++) {
                pp_g[b][e] = ggml_new_tensor_2d(ctx_pp, GGML_TYPE_Q4_0, D, F);
                pp_u[b][e] = ggml_new_tensor_2d(ctx_pp, GGML_TYPE_Q4_0, D, F);
                pp_d[b][e] = ggml_new_tensor_2d(ctx_pp, GGML_TYPE_Q4_0, F, D);
            }
        }
        buf_pp = ggml_backend_alloc_ctx_tensors(ctx_pp, be);
        if (!buf_pp) { fprintf(stderr, "[qwen4-htp] Ping-Pong HTP0 alloc failed!\n"); shutdown(); return false; }

        // 3. Persistent X_layer_htp ([D, MAX_PP_B] = 4 MB) + allocators
        struct ggml_init_params px = { 1024 * 1024, nullptr, true };
        ctx_xlayer = ggml_init(px);
        x_layer_htp = ggml_new_tensor_2d(ctx_xlayer, GGML_TYPE_F32, D, MAX_PP_B);
        buf_xlayer = ggml_backend_alloc_ctx_tensors(ctx_xlayer, be);
        if (!buf_xlayer) { fprintf(stderr, "[qwen4-htp] X_layer alloc failed!\n"); shutdown(); return false; }

        allocr_dense = ggml_gallocr_new(buft);
        allocr_dec   = ggml_gallocr_new(buft);
        allocr_pp[0] = ggml_gallocr_new(buft);
        allocr_pp[1] = ggml_gallocr_new(buft);
        graph_mem.resize(16 * 1024 * 1024);
        graph_mem_pp[0].resize(16 * 1024 * 1024);
        graph_mem_pp[1].resize(16 * 1024 * 1024);

        // Prime ping-pong MoE Q4_0 tiles ONCE so HTP0 marks them tiled!
        memset(ggml_backend_buffer_get_base(buf_pp), 0, ggml_backend_buffer_get_size(buf_pp));
        for (int b = 0; b < 2; b++) {
            struct ggml_init_params pg = { graph_mem_pp[b].size(), graph_mem_pp[b].data(), true };
            ggml_context *cg = ggml_init(pg);
            ggml_tensor *xd = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, 32);
            ggml_tensor *xf = ggml_new_tensor_2d(cg, GGML_TYPE_F32, F, 32);
            ggml_cgraph *gf = ggml_new_graph_custom(cg, 1024, false);
            for (int e = 0; e < PP_CHUNK; e++) {
                ggml_build_forward_expand(gf, ggml_mul_mat(cg, pp_g[b][e], xd));
                ggml_build_forward_expand(gf, ggml_mul_mat(cg, pp_u[b][e], xd));
                ggml_build_forward_expand(gf, ggml_mul_mat(cg, pp_d[b][e], xf));
            }
            ggml_gallocr_alloc_graph(allocr_pp[b], gf);
            ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
            ggml_free(cg);
        }

        htp_worker.start();
        dsp_total_bytes = ggml_backend_buffer_get_size(buf_dense)
                        + ggml_backend_buffer_get_size(buf_pp)
                        + ggml_backend_buffer_get_size(buf_xlayer);
        ready = true;
        printf("[qwen4-htp] Hexagon v81 HMX ready! Dense+Router+Hot64K=%.1f MB (%zu tensors) + PingPong(2x%d)=%.1f MB (Total DSP=%.1f MB / 3180 MB)\n",
               ggml_backend_buffer_get_size(buf_dense) / 1e6, wmap.size(), PP_CHUNK,
               ggml_backend_buffer_get_size(buf_pp) / 1e6, dsp_total_bytes / 1e6);
        return true;
    }

    // Single strided batched linear projection on HTP0 HMX
    bool run_linear(const HtpWeight *w, int B, const float *X, int x_stride, float *Y, int y_stride) {
        if (!ready || !w || !w->t) return false;
        double t0 = now_s();
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Xt = ggml_new_tensor_2d(cg, GGML_TYPE_F32, w->K, B);
        ggml_tensor *Yt = ggml_mul_mat(cg, w->t, Xt);
        ggml_cgraph *gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, Yt);
        ggml_gallocr_alloc_graph(pick_allocr(B), gf);

        float *xd = (float *)Xt->data;
        if (x_stride == w->K) memcpy(xd, X, (size_t)B * w->K * 4);
        else for (int b = 0; b < B; b++) memcpy(xd + (size_t)b * w->K, X + (size_t)b * x_stride, (size_t)w->K * 4);

        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);

        const float *ys = (const float *)Yt->data;
        if (y_stride == w->M && w->M == w->M_pad) memcpy(Y, ys, (size_t)B * w->M * 4);
        else for (int b = 0; b < B; b++) memcpy(Y + (size_t)b * y_stride, ys + (size_t)b * w->M_pad, (size_t)w->M * 4);

        ggml_free(cg);
        p_dense_ms += (now_s() - t0) * 1000.0;
        return true;
    }

    // Fused pair projection (e.g. wqkv_z + ssm_beta_alpha, or sh_gate + sh_up) in 1 HTP0 graph!
    bool run_pair(const HtpWeight *w1, const HtpWeight *w2, int B,
                  const float *X, int x_stride, float *Y1, int y1_stride, float *Y2, int y2_stride) {
        if (!ready || !w1 || !w2 || w1->K != w2->K) return false;
        double t0 = now_s();
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Xt  = ggml_new_tensor_2d(cg, GGML_TYPE_F32, w1->K, B);
        ggml_tensor *Yt1 = ggml_mul_mat(cg, w1->t, Xt);
        ggml_tensor *Yt2 = ggml_mul_mat(cg, w2->t, Xt);
        ggml_cgraph *gf  = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, Yt1);
        ggml_build_forward_expand(gf, Yt2);
        ggml_gallocr_alloc_graph(pick_allocr(B), gf);

        float *xd = (float *)Xt->data;
        if (x_stride == w1->K) memcpy(xd, X, (size_t)B * w1->K * 4);
        else for (int b = 0; b < B; b++) memcpy(xd + (size_t)b * w1->K, X + (size_t)b * x_stride, (size_t)w1->K * 4);

        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);

        const float *ys1 = (const float *)Yt1->data;
        const float *ys2 = (const float *)Yt2->data;
        for (int b = 0; b < B; b++) {
            memcpy(Y1 + (size_t)b * y1_stride, ys1 + (size_t)b * w1->M_pad, (size_t)w1->M * 4);
            memcpy(Y2 + (size_t)b * y2_stride, ys2 + (size_t)b * w2->M_pad, (size_t)w2->M * 4);
        }
        ggml_free(cg);
        p_dense_ms += (now_s() - t0) * 1000.0;
        return true;
    }

    // Fused triple Q + K + V projection in 1 HTP0 graph!
    bool run_qkv(const HtpWeight *wq, const HtpWeight *wk, const HtpWeight *wv, int B,
                 const float *X, int x_stride,
                 float *Yq, int yq_stride, float *Yk, int yk_stride, float *Yv, int yv_stride) {
        if (!ready || !wq || !wk || !wv) return false;
        double t0 = now_s();
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Xt  = ggml_new_tensor_2d(cg, GGML_TYPE_F32, wq->K, B);
        ggml_tensor *oQ  = ggml_mul_mat(cg, wq->t, Xt);
        ggml_tensor *oK  = ggml_mul_mat(cg, wk->t, Xt);
        ggml_tensor *oV  = ggml_mul_mat(cg, wv->t, Xt);
        ggml_cgraph *gf  = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, oQ);
        ggml_build_forward_expand(gf, oK);
        ggml_build_forward_expand(gf, oV);
        ggml_gallocr_alloc_graph(pick_allocr(B), gf);

        float *xd = (float *)Xt->data;
        if (x_stride == wq->K) memcpy(xd, X, (size_t)B * wq->K * 4);
        else for (int b = 0; b < B; b++) memcpy(xd + (size_t)b * wq->K, X + (size_t)b * x_stride, (size_t)wq->K * 4);

        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);

        const float *sq = (const float *)oQ->data, *sk = (const float *)oK->data, *sv = (const float *)oV->data;
        for (int b = 0; b < B; b++) {
            memcpy(Yq + (size_t)b * yq_stride, sq + (size_t)b * wq->M_pad, (size_t)wq->M * 4);
            memcpy(Yk + (size_t)b * yk_stride, sk + (size_t)b * wk->M_pad, (size_t)wk->M * 4);
            memcpy(Yv + (size_t)b * yv_stride, sv + (size_t)b * wv->M_pad, (size_t)wv->M * 4);
        }
        ggml_free(cg);
        p_dense_ms += (now_s() - t0) * 1000.0;
        return true;
    }

    // Fused Shared Expert (Gate + Up + SiLU + Mul + Down) + Router Logits in 1 HTP0 graph!
    // Also copies X into x_layer_htp when B <= MAX_PP_B so MoE Ping-Pong uses zero-copy ggml_get_rows!
    bool run_shared_and_router(int l, int B, const float *X, float *sh_out, float *router_out, bool stage_xlayer) {
        if (!ready || !sh_g[l] || !sh_u[l] || !sh_d[l] || !routers[l]) return false;
        double t0 = now_s();
        if (stage_xlayer && B <= MAX_PP_B) {
            memcpy(x_layer_htp->data, X, (size_t)B * D * 4);
        }
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Xt = (stage_xlayer && B <= MAX_PP_B)
            ? ggml_view_2d(cg, x_layer_htp, D, B, (size_t)D * 4, 0)
            : ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, B);
        ggml_tensor *g  = ggml_mul_mat(cg, sh_g[l], Xt);
        ggml_tensor *u  = ggml_mul_mat(cg, sh_u[l], Xt);
        ggml_tensor *h  = ggml_mul(cg, ggml_silu(cg, g), u);
        ggml_tensor *y  = ggml_mul_mat(cg, sh_d[l], h);
        ggml_tensor *r  = ggml_mul_mat(cg, routers[l], Xt);
        ggml_cgraph *gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, y);
        ggml_build_forward_expand(gf, r);
        ggml_gallocr_alloc_graph(pick_allocr(B), gf);

        if (!(stage_xlayer && B <= MAX_PP_B)) memcpy(Xt->data, X, (size_t)B * D * 4);
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);

        memcpy(sh_out, y->data, (size_t)B * D * 4);
        int E_pad = (E + 31) & ~31;
        const float *rs = (const float *)r->data;
        for (int b = 0; b < B; b++) memcpy(router_out + (size_t)b * E, rs + (size_t)b * E_pad, (size_t)E * 4);
        ggml_free(cg);
        p_dense_ms += (now_s() - t0) * 1000.0;
        return true;
    }

    // Hot-64K + special tokens LM head on HTP0!
    bool run_lm_head_hot(int B, const float *H_in, float * const *y_ptrs) {
        if (!ready || !lm_hot) return false;
        double t0 = now_s();
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Xt  = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, B);
        ggml_tensor *oH  = ggml_mul_mat(cg, lm_hot, Xt);
        ggml_tensor *oS  = lm_sp ? ggml_mul_mat(cg, lm_sp, Xt) : nullptr;
        ggml_cgraph *gf  = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, oH);
        if (oS) ggml_build_forward_expand(gf, oS);
        ggml_gallocr_alloc_graph(pick_allocr(B), gf);

        memcpy(Xt->data, H_in, (size_t)B * D * 4);
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);

        const int hot_pad = (int)lm_hot->ne[1];
        const float *sh = (const float *)oH->data;
        for (int b = 0; b < B; b++) memcpy(y_ptrs[b], sh + (size_t)b * hot_pad, (size_t)lm_hot_n * 4);
        if (oS) {
            const int sp_pad = (int)lm_sp->ne[1];
            const float *ss = (const float *)oS->data;
            for (int b = 0; b < B; b++) memcpy(y_ptrs[b] + lm_sp_start, ss + (size_t)b * sp_pad, (size_t)lm_sp_n * 4);
        }
        ggml_free(cg);
        p_lm_ms += (now_s() - t0) * 1000.0;
        return true;
    }

    // Fill Ping-Pong buffer `buf` with `nc` Q2_0 experts (bit-exact -> primed HTP Q4_0 tiles!)
    void fill_pp_chunk_q2(
        qc::ThreadPool &pool, int buf,
        const uint8_t *g_base, const uint8_t *u_base, const uint8_t *d_base,
        size_t g_slice, size_t u_slice, size_t d_slice,
        const int *eids, int nc
    ) {
        pool.parallel_steal(nc, 1, [&](int k0, int k1) {
            for (int k = k0; k < k1; k++) {
                int e = eids[k];
                q2_0_to_htp_q4_0_tiled(g_base + (size_t)e * g_slice, F, D, (uint8_t *)pp_g[buf][k]->data);
                q2_0_to_htp_q4_0_tiled(u_base + (size_t)e * u_slice, F, D, (uint8_t *)pp_u[buf][k]->data);
                q2_0_to_htp_q4_0_tiled(d_base + (size_t)e * d_slice, D, F, (uint8_t *)pp_d[buf][k]->data);
            }
        });
    }

    // Scatter completed Ping-Pong MoE chunk into out_b[B, D]
    void finish_scatter(
        qc::ThreadPool &pool, PendingScatter &ps,
        const int *exp_offsets, const int *bkt_tok, const float *bkt_w,
        float *out_b, int B
    ) {
        if (!ps.valid) return;
        for (int k = 0; k < ps.nc; k++) {
            const float *os = ps.od_ptrs[k];
            if (!os) continue;
            int e = ps.slot_eids[k];
            int off = exp_offsets[e];
            int nr = ps.nraw[k];
            for (int j = 0; j < nr; j++) {
                int tb = bkt_tok[off + j];
                float w = bkt_w[off + j];
                float *dst = out_b + (size_t)tb * D;
                const float *src = os + (size_t)j * D;
                float32x4_t vw = vdupq_n_f32(w);
                for (int d = 0; d < D; d += 4)
                    vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
            }
        }
        ggml_free(ps.cg);
        ps.cg = nullptr;
        ps.valid = false;
    }

    // Full-Fused Double-Buffered Ping-Pong MoE Chunk on HTP0 (ggml_get_rows -> Gate -> Up -> SiLU -> Mul -> Down)
    template <typename OverlapFn>
    void exec_pp_chunk_pipelined(
        qc::ThreadPool &pool, int buf, int nc, const int *slot_eids,
        const int *exp_offsets, const int *bkt_tok, const float *bkt_w,
        float *out_b, int B,
        PendingScatter &prev_ps, PendingScatter &out_ps,
        OverlapFn &&overlap_fn
    ) {
        int off[PP_CHUNK], nraw[PP_CHUNK];
        int tot_toks = 0;
        for (int k = 0; k < nc; k++) {
            int e = slot_eids[k];
            int nt = exp_offsets[e + 1] - exp_offsets[e];
            nraw[k] = nt; off[k] = tot_toks; tot_toks += nt;
        }
        if (tot_toks == 0) {
            finish_scatter(pool, prev_ps, exp_offsets, bkt_tok, bkt_w, out_b, B);
            overlap_fn();
            out_ps.valid = false;
            return;
        }

        struct ggml_init_params pg = { graph_mem_pp[buf].size(), graph_mem_pp[buf].data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Xview  = ggml_view_2d(cg, x_layer_htp, D, B, (size_t)D * 4, 0);
        ggml_tensor *IdsAll = ggml_new_tensor_1d(cg, GGML_TYPE_I32, tot_toks);
        ggml_tensor *oD[PP_CHUNK]{};
        ggml_cgraph *gf = ggml_new_graph_custom(cg, 2048, false);
        for (int k = 0; k < nc; k++) {
            if (nraw[k] == 0) continue;
            ggml_tensor *xk = ggml_get_rows(cg, Xview, ggml_view_1d(cg, IdsAll, nraw[k], (size_t)off[k] * 4));
            ggml_tensor *g  = ggml_mul_mat(cg, pp_g[buf][k], xk);
            ggml_tensor *u  = ggml_mul_mat(cg, pp_u[buf][k], xk);
            ggml_tensor *h  = ggml_mul(cg, ggml_silu(cg, g), u);
            oD[k] = ggml_mul_mat(cg, pp_d[buf][k], h);
            ggml_build_forward_expand(gf, oD[k]);
        }
        ggml_gallocr_alloc_graph(allocr_pp[buf], gf);

        int32_t *id_dst = (int32_t *)IdsAll->data;
        for (int k = 0; k < nc; k++) {
            if (nraw[k] == 0) continue;
            int e = slot_eids[k];
            memcpy(id_dst + off[k], bkt_tok + exp_offsets[e], (size_t)nraw[k] * 4);
        }

        double dt_htp = 0, dt_ovl = 0;
        htp_worker.launch([&]() {
            double s = now_s();
            ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
            dt_htp = (now_s() - s) * 1000.0;
        });
        {
            double s = now_s();
            finish_scatter(pool, prev_ps, exp_offsets, bkt_tok, bkt_w, out_b, B);
            overlap_fn();
            dt_ovl = (now_s() - s) * 1000.0;
        }
        htp_worker.wait();
        p_moe_htp_ms += dt_htp;
        p_moe_ovl_ms += dt_ovl;

        out_ps.valid = true;
        out_ps.cg = cg;
        out_ps.nc = nc;
        for (int k = 0; k < nc; k++) {
            out_ps.slot_eids[k] = slot_eids[k];
            out_ps.nraw[k] = nraw[k];
            out_ps.od_ptrs[k] = oD[k] ? (const float *)oD[k]->data : nullptr;
        }
    }

    void shutdown() {
        htp_worker.shutdown();
        if (allocr_dec)   { ggml_gallocr_free(allocr_dec); allocr_dec = nullptr; }
        if (allocr_dense) { ggml_gallocr_free(allocr_dense); allocr_dense = nullptr; }
        if (allocr_pp[1]) { ggml_gallocr_free(allocr_pp[1]); allocr_pp[1] = nullptr; }
        if (allocr_pp[0]) { ggml_gallocr_free(allocr_pp[0]); allocr_pp[0] = nullptr; }
        if (buf_xlayer)   { ggml_backend_buffer_free(buf_xlayer); buf_xlayer = nullptr; }
        if (ctx_xlayer)   { ggml_free(ctx_xlayer); ctx_xlayer = nullptr; }
        if (buf_pp)       { ggml_backend_buffer_free(buf_pp); buf_pp = nullptr; }
        if (ctx_pp)       { ggml_free(ctx_pp); ctx_pp = nullptr; }
        if (buf_dense)    { ggml_backend_buffer_free(buf_dense); buf_dense = nullptr; }
        if (ctx_dense)    { ggml_free(ctx_dense); ctx_dense = nullptr; }
        if (be)           { ggml_backend_free(be); be = nullptr; }
        buft = nullptr;
        wmap.clear();
        lm_hot = lm_sp = nullptr;
        memset(routers, 0, sizeof(routers));
        memset(sh_g, 0, sizeof(sh_g)); memset(sh_u, 0, sizeof(sh_u)); memset(sh_d, 0, sizeof(sh_d));
        memset(pp_g, 0, sizeof(pp_g)); memset(pp_u, 0, sizeof(pp_u)); memset(pp_d, 0, sizeof(pp_d));
        x_layer_htp = nullptr;
        dsp_total_bytes = 0;
        ready = false;
    }

    ~Qwen4HtpEngine() { shutdown(); }
};

} // namespace qwen4_htp
