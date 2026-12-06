#pragma once
// ============================================================================
// MC5 v5.4 Hexagon v81 HMX Full-Fused NPU Engine (mc5_htp.h)
//
// NPU-First Architecture (~870 MB total DSP vmem — 72% below 3.11 GiB cap!):
//   1. Permanent Dense Arena (~667 MB on HTP0):
//      28L Q/K/V/Gate/O + blk.0 FFN + 27L Shared + 27L Router(F16!) + LM Head + RHT_512/4096
//   2. Full-Fused Attention+Gated+RHT_4096+Attn_O (1 HTP0 graph/layer, parallel memcpy/add!)
//   3. Full-Fused Shared + Router (1 HTP0 graph/layer -> eliminates 469ms CPU FP32 router!)
//   4. Double-Buffered Ping-Pong MoE (2 x 54 experts + 2 x allocr_pp):
//      - 1 SINGLE HTP0 graph per chunk: Gate+Up+SiLU+Mul+RHT_512(Q4_0)+Down
//      - Overlaps BOTH `scatter(prev)` AND `fill(next)` behind `htp_fused(cur)`!
//      - Cross-layer pipelined fill -> fill0 = 0.000s!
// ============================================================================
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "mc5_format.h"
#include "mc5_kernels.h"
#include "mc5_kv.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <algorithm>
#include <atomic>
#include <time.h>
#include <arm_neon.h>

namespace mc5_htp {

static inline double htp_now_s() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

template <typename TP>
static inline void parallel_memcpy(TP &tp, void *dst, const void *src, size_t nbytes) {
    if (nbytes < 262144) { memcpy(dst, src, nbytes); return; }
    tp.run_all([&](int tid, int nw) {
        size_t s0 = (nbytes * (size_t)tid) / (size_t)nw;
        size_t s1 = (nbytes * (size_t)(tid + 1)) / (size_t)nw;
        if (s1 > s0) memcpy((uint8_t *)dst + s0, (const uint8_t *)src + s0, s1 - s0);
    });
}

template <typename TP>
static inline void parallel_add_f32(TP &tp, float *dst, const float *src, int n) {
    if (n < 65536) {
        for (int i = 0; i < n; i += 4)
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        return;
    }
    tp.run_all([&](int tid, int nw) {
        int i0 = ((n * tid) / nw) & ~3;
        int i1 = (tid == nw - 1) ? n : (((n * (tid + 1)) / nw) & ~3);
        for (int i = i0; i < i1; i += 4)
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    });
}

// Build exact Q4_0 matrix for RHT(K): M[r, c] = (1/sqrt(K)) * H[r, c] * sign[c]
static inline void build_rht_q4_0(int K, uint8_t *dst_q4_0) {
    const uint32_t *sm = rht_tables().get(K);
    float inv_sq = 1.0f / sqrtf((float)K);
    __fp16 sc = (__fp16)(inv_sq * 0.25f);
    uint16_t d16; memcpy(&d16, &sc, 2);
    int nb = K / 32;
    for (int r = 0; r < K; r++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = dst_q4_0 + ((size_t)r * nb + b) * 18;
            memcpy(blk, &d16, 2);
            for (int i = 0; i < 16; i++) {
                int c0 = b * 32 + i, c1 = c0 + 16;
                int s0 = (__builtin_parity(r & c0) ^ (sm[c0] ? 1 : 0)) ? -4 : 4;
                int s1 = (__builtin_parity(r & c1) ^ (sm[c1] ? 1 : 0)) ? -4 : 4;
                blk[2 + i] = (uint8_t)((s0 + 8) | ((s1 + 8) << 4));
            }
        }
    }
}

// Standard block_q4_0 transcoder (used ONCE at load time before HTP0 lazy-tiles Dense weights)
static inline void mc5_to_q4_0_strip(
    const uint8_t *mat_base, uint32_t qtype, int M, int K, int mt, uint8_t *dst_base, size_t row_stride
) {
    const float *rs = (const float *)mat_base + mt * 32;
    const uint8_t *strip = mat_base + mc5_row_scales_bytes(M) + (size_t)mt * mc5_strip_bytes(K, qtype);
    const int nb32 = K / 32;
    uint16_t d16[32];
    for (int r = 0; r < 32; r++) { __fp16 h = (__fp16)rs[r]; memcpy(&d16[r], &h, 2); }
    alignas(64) uint8_t tmp[32][32];
    for (int bi = 0; bi < nb32; bi++) {
        if (qtype == MC5_Q4_ROW) {
            const int8_t *p = (const int8_t *)strip + (size_t)bi * 8 * 64;
            for (int k4 = 0; k4 < 8; k4++) {
                const int8_t *bk = p + k4 * 64; int kc = k4 * 4;
                for (int mi = 0; mi < 16; mi++)
                    for (int l = 0; l < 4; l++) {
                        int8_t b = bk[mi * 4 + l];
                        tmp[mi][kc + l]      = (uint8_t)(((int8_t)(b << 4) >> 4) + 8);
                        tmp[mi + 16][kc + l] = (uint8_t)((b >> 4) + 8);
                    }
            }
        } else if (qtype == MC5_Q2_ROW) {
            const int8_t *p = (const int8_t *)strip + (size_t)bi * 4 * 64;
            for (int k8 = 0; k8 < 4; k8++) {
                const int8_t *bk = p + k8 * 64; int kc = k8 * 8;
                for (int mi = 0; mi < 16; mi++)
                    for (int l = 0; l < 4; l++) {
                        int8_t b = bk[mi * 4 + l];
                        tmp[mi][kc + l]          = (uint8_t)(2 * ((int8_t)(b << 6) >> 6) + 9);
                        tmp[mi + 16][kc + l]     = (uint8_t)(2 * ((int8_t)(b << 4) >> 6) + 9);
                        tmp[mi][kc + 4 + l]      = (uint8_t)(2 * ((int8_t)(b << 2) >> 6) + 9);
                        tmp[mi + 16][kc + 4 + l] = (uint8_t)(2 * (b >> 6) + 9);
                    }
            }
        } else {
            const uint8_t *p = strip + (size_t)bi * 2 * 192;
            for (int k16 = 0; k16 < 2; k16++) {
                const uint8_t *pl0 = p + k16 * 192, *pl1 = pl0 + 64, *phi = pl0 + 128; int kc = k16 * 16;
                for (int mi = 0; mi < 16; mi++)
                    for (int l = 0; l < 4; l++) {
                        uint8_t b0 = pl0[mi*4+l], b1 = pl1[mi*4+l], bh = phi[mi*4+l];
                        tmp[mi][kc +  0 + l] = (uint8_t)((int)( b0       & 3) - (((bh >> 0) & 1) << 2) + 8);
                        tmp[mi+16][kc+0 + l] = (uint8_t)((int)((b0 >> 2) & 3) - (((bh >> 1) & 1) << 2) + 8);
                        tmp[mi][kc +  4 + l] = (uint8_t)((int)((b0 >> 4) & 3) - (((bh >> 2) & 1) << 2) + 8);
                        tmp[mi+16][kc+4 + l] = (uint8_t)((int)((b0 >> 6) & 3) - (((bh >> 3) & 1) << 2) + 8);
                        tmp[mi][kc +  8 + l] = (uint8_t)((int)( b1       & 3) - (((bh >> 4) & 1) << 2) + 8);
                        tmp[mi+16][kc+8 + l] = (uint8_t)((int)((b1 >> 2) & 3) - (((bh >> 5) & 1) << 2) + 8);
                        tmp[mi][kc + 12 + l] = (uint8_t)((int)((b1 >> 4) & 3) - (((bh >> 6) & 1) << 2) + 8);
                        tmp[mi+16][kc+12+ l] = (uint8_t)((int)((b1 >> 6) & 3) - (((bh >> 7) & 1) << 2) + 8);
                    }
            }
        }
        for (int r = 0; r < 32; r++) {
            uint8_t *blk = dst_base + (size_t)(mt * 32 + r) * row_stride + (size_t)bi * 18;
            memcpy(blk, &d16[r], 2);
            vst1q_u8(blk + 2, vorrq_u8(vld1q_u8(tmp[r]), vshlq_n_u8(vld1q_u8(tmp[r] + 16), 4)));
        }
    }
}

// ZERO-TRANSPOSE PURE NEON Direct MC5 -> Primed HTP0 HMX Q4_0 32x32 Tile Transcoder!
static inline void mc5_to_htp_q4_0_tiled_strip(
    const uint8_t *mat_base, uint32_t qtype, int M, int K, int mt, uint8_t *htp_dst
) {
    const float *rs = (const float *)mat_base + mt * 32;
    const uint8_t *strip = mat_base + mc5_row_scales_bytes(M) + (size_t)mt * mc5_strip_bytes(K, qtype);
    const int n_ktiles = K / 32;
    uint8_t *tile_row = htp_dst + (size_t)mt * n_ktiles * 576;

    alignas(16) __fp16 sc16[32];
    for (int r = 0; r < 32; r++) sc16[r] = (__fp16)rs[r];
    uint8x16_t s0 = vld1q_u8((const uint8_t *)sc16 +  0);
    uint8x16_t s1 = vld1q_u8((const uint8_t *)sc16 + 16);
    uint8x16_t s2 = vld1q_u8((const uint8_t *)sc16 + 32);
    uint8x16_t s3 = vld1q_u8((const uint8_t *)sc16 + 48);

    if (qtype == MC5_Q4_ROW) {
        const uint8x16_t m0f = vdupq_n_u8(0x0F), mF0 = vdupq_n_u8(0xF0), x88 = vdupq_n_u8(0x88);
        for (int kt = 0; kt < n_ktiles; kt++) {
            const uint8_t *sp = strip + (size_t)kt * 512;
            uint8_t *td = tile_row + (size_t)kt * 576;
            for (int p = 0; p < 4; p++) {
                const uint8_t *b0 = sp + p * 128, *b1 = b0 + 64;
                uint8_t *dlo = td + p * 128, *dhi = dlo + 64;
                for (int q = 0; q < 64; q += 16) {
                    uint8x16_t v0 = veorq_u8(vld1q_u8(b0 + q), x88);
                    uint8x16_t v1 = veorq_u8(vld1q_u8(b1 + q), x88);
                    vst1q_u8(dlo + q, vorrq_u8(vandq_u8(v0, m0f), vshlq_n_u8(v1, 4)));
                    vst1q_u8(dhi + q, vorrq_u8(vshrq_n_u8(v0, 4), vandq_u8(v1, mF0)));
                }
            }
            vst1q_u8(td + 512, s0); vst1q_u8(td + 528, s1);
            vst1q_u8(td + 544, s2); vst1q_u8(td + 560, s3);
        }
    } else if (qtype == MC5_Q2_ROW) {
        const uint8x16_t lut = { 0x99,0x9B,0x95,0x97, 0xB9,0xBB,0xB5,0xB7, 0x59,0x5B,0x55,0x57, 0x79,0x7B,0x75,0x77 };
        const uint8x16_t m03 = vdupq_n_u8(0x03), m0c = vdupq_n_u8(0x0C);
        for (int kt = 0; kt < n_ktiles; kt++) {
            const uint8_t *sp = strip + (size_t)kt * 256;
            uint8_t *td = tile_row + (size_t)kt * 576;
            for (int p = 0; p < 4; p++) {
                const uint8_t *b = sp + p * 64;
                uint8_t *dlo = td + p * 128, *dhi = dlo + 64;
                for (int q = 0; q < 64; q += 16) {
                    uint8x16_t v = vld1q_u8(b + q);
                    uint8x16_t ilo = vorrq_u8(vandq_u8(v, m03), vandq_u8(vshrq_n_u8(v, 2), m0c));
                    uint8x16_t ihi = vorrq_u8(vandq_u8(vshrq_n_u8(v, 2), m03), vandq_u8(vshrq_n_u8(v, 4), m0c));
                    vst1q_u8(dlo + q, vqtbl1q_u8(lut, ilo));
                    vst1q_u8(dhi + q, vqtbl1q_u8(lut, ihi));
                }
            }
            vst1q_u8(td + 512, s0); vst1q_u8(td + 528, s1);
            vst1q_u8(td + 544, s2); vst1q_u8(td + 560, s3);
        }
    } else {
        const uint8x16_t m03 = vdupq_n_u8(0x03), m04 = vdupq_n_u8(0x04), v8 = vdupq_n_u8(8);
        for (int kt = 0; kt < n_ktiles; kt++) {
            const uint8_t *sp = strip + (size_t)kt * 384;
            uint8_t *td = tile_row + (size_t)kt * 576;
            for (int b16 = 0; b16 < 2; b16++) {
                const uint8_t *pl0 = sp + b16 * 192, *pl1 = pl0 + 64, *phi = pl0 + 128;
                uint8_t *d0 = td + (b16 * 2 + 0) * 128;
                uint8_t *d1 = td + (b16 * 2 + 1) * 128;
                for (int q = 0; q < 64; q += 16) {
                    uint8x16_t l0 = vld1q_u8(pl0 + q), l1 = vld1q_u8(pl1 + q), h = vld1q_u8(phi + q);
                    uint8x16_t a0 = vsubq_u8(vaddq_u8(vandq_u8(l0, m03), v8),                 vandq_u8(vshlq_n_u8(h, 2), m04));
                    uint8x16_t a1 = vsubq_u8(vaddq_u8(vandq_u8(vshrq_n_u8(l0, 4), m03), v8),  vandq_u8(h, m04));
                    uint8x16_t b0 = vsubq_u8(vaddq_u8(vandq_u8(vshrq_n_u8(l0, 2), m03), v8),  vandq_u8(vshlq_n_u8(h, 1), m04));
                    uint8x16_t b1 = vsubq_u8(vaddq_u8(vshrq_n_u8(l0, 6), v8),                 vandq_u8(vshrq_n_u8(h, 1), m04));
                    vst1q_u8(d0 + q,      vorrq_u8(a0, vshlq_n_u8(a1, 4)));
                    vst1q_u8(d0 + 64 + q, vorrq_u8(b0, vshlq_n_u8(b1, 4)));
                    a0 = vsubq_u8(vaddq_u8(vandq_u8(l1, m03), v8),                 vandq_u8(vshrq_n_u8(h, 2), m04));
                    a1 = vsubq_u8(vaddq_u8(vandq_u8(vshrq_n_u8(l1, 4), m03), v8),  vandq_u8(vshrq_n_u8(h, 4), m04));
                    b0 = vsubq_u8(vaddq_u8(vandq_u8(vshrq_n_u8(l1, 2), m03), v8),  vandq_u8(vshrq_n_u8(h, 3), m04));
                    b1 = vsubq_u8(vaddq_u8(vshrq_n_u8(l1, 6), v8),                 vandq_u8(vshrq_n_u8(h, 5), m04));
                    vst1q_u8(d1 + q,      vorrq_u8(a0, vshlq_n_u8(a1, 4)));
                    vst1q_u8(d1 + 64 + q, vorrq_u8(b0, vshlq_n_u8(b1, 4)));
                }
            }
            vst1q_u8(td + 512, s0); vst1q_u8(td + 528, s1);
            vst1q_u8(td + 544, s2); vst1q_u8(td + 560, s3);
        }
    }
}

struct HtpLayerDense {
    ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr, *gate = nullptr, *o = nullptr;
    ggml_tensor *ff_gate = nullptr, *ff_up = nullptr, *ff_down = nullptr;
    ggml_tensor *sh_gate = nullptr, *sh_up = nullptr, *sh_down = nullptr;
    ggml_tensor *router = nullptr; // F16 [D, E] -> 0.65 MB/layer, runs Router on HTP0 HMX!
};

struct AsyncRunner {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::function<void()> fn;
    bool busy = false, stop = false;

    void start() {
        if (th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            busy = false; stop = false;
        }
        th = std::thread([this]() {
            while (true) {
                std::function<void()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_go.wait(lk, [&]() { return busy || stop; });
                    if (stop) break;
                    job = std::move(fn);
                }
                job();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    busy = false;
                }
                cv_done.notify_one();
            }
        });
    }
    void shutdown() {
        if (!th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_go.notify_one();
        th.join();
    }
    void launch(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = std::move(f);
            busy = true;
        }
        cv_go.notify_one();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !busy; });
    }
    ~AsyncRunner() { shutdown(); }
};

struct PendingScatter {
    bool valid = false;
    bool is_f16 = false;
    ggml_context *cg = nullptr;
    int nc = 0;
    int slot_eids[64]{};
    int nraw[64]{};
    const void *od_ptrs[64]{};
};

struct PreparedChunk {
    bool valid = false;
    int buf = 0;
    int nc = 0;
    ggml_context *cg = nullptr;
    ggml_cgraph *gf = nullptr;
    int slot_eids[64]{};
    int nraw[64]{};
    const void *od_ptrs[64]{};
};

struct HtpEngine {
    static constexpr int PP_CHUNK = 32; // 5 chunks = 160 experts! Saves 260 MB DSP RAM & 205ms faster HMX!

    bool ready = false;
    ggml_backend_t be = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;

    // 1. Permanent Dense Arena (~667 MB on HTP0) + Exact Q4_0 RHT + F16 Router!
    ggml_context *ctx_dense = nullptr;
    ggml_backend_buffer_t buf_dense = nullptr;
    HtpLayerDense layers[64];
    ggml_tensor *lm_head = nullptr;
    ggml_tensor *rht512 = nullptr;
    ggml_tensor *rht4096 = nullptr;

    // 2. Double-Buffered Ping-Pong MoE Arena (2 x 54 experts = 191 MB on HTP0)
    ggml_context *ctx_pp = nullptr;
    ggml_backend_buffer_t buf_pp = nullptr;
    ggml_tensor *pp_g[2][PP_CHUNK]{};
    ggml_tensor *pp_u[2][PP_CHUNK]{};
    ggml_tensor *pp_d[2][PP_CHUNK]{};

    // 3. Double-buffered Prefill scratch allocators + persistent X_layer_htp for HTP0 ggml_get_rows gather!
    ggml_gallocr_t allocr_pp[2]{};
    ggml_gallocr_t allocr_dense = nullptr;
    ggml_gallocr_t allocr_dec = nullptr;
    ggml_context *ctx_xlayer = nullptr;
    ggml_backend_buffer_t buf_xlayer = nullptr;
    ggml_tensor *x_layer_htp = nullptr; // [D, MAX_PP_B] F32 resident on HTP0 -> ZERO CPU gather!
    static constexpr int MAX_PP_B = 3072;
    std::vector<uint8_t> graph_mem;
    std::vector<uint8_t> graph_mem_pp[2];

    AsyncRunner htp_worker;

    double p_fill0 = 0, p_gather = 0, p_alloc = 0, p_htp = 0, p_ovl = 0, p_wall = 0, p_scatter = 0;
    void reset_prof() { p_fill0 = p_gather = p_alloc = p_htp = p_ovl = p_wall = p_scatter = 0; }

    int D = 2048, F = 512, E = 160, q_dim = 4096, kv_dim = 256, H = 32, Hkv = 2, HD = 128;

    template <typename LayerArr, typename TP>
    bool init(const char *lib_dir, const Mc5Header &hdr, const LayerArr *src_layers, const uint8_t *src_lm_head, TP &tp) {
        shutdown();
        static bool backends_loaded = false;
        if (!backends_loaded) {
            ggml_backend_load_all_from_path(lib_dir);
            backends_loaded = true;
        }
        ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
        if (!dev) { fprintf(stderr, "[mc5-htp] HTP0 device not found!\n"); return false; }
        be = ggml_backend_dev_init(dev, nullptr);
        if (!be) { fprintf(stderr, "[mc5-htp] HTP0 init failed!\n"); return false; }
        buft = ggml_backend_get_default_buffer_type(be);

        D = hdr.n_embd; F = hdr.n_ff_exp; E = hdr.n_experts;
        H = hdr.n_heads; Hkv = hdr.n_kv_heads; HD = hdr.head_dim;
        q_dim = H * HD; kv_dim = Hkv * HD;

        // 1. Allocate all Dense weights + F16 Router + exact Q4_0 RHT_512 & RHT_4096 (~667 MB)
        struct ggml_init_params pw = { 32 * 1024 * 1024, nullptr, true };
        ctx_dense = ggml_init(pw);
        for (uint32_t l = 0; l < hdr.n_layers; l++) {
            auto &L = layers[l];
            L.q    = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, q_dim);
            L.k    = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, kv_dim);
            L.v    = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, kv_dim);
            L.gate = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, q_dim);
            L.o    = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, q_dim, D);
            if (l < hdr.n_dense_layers) {
                L.ff_gate = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, hdr.n_ff_dense);
                L.ff_up   = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, hdr.n_ff_dense);
                L.ff_down = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, hdr.n_ff_dense, D);
            } else {
                L.sh_gate = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, F);
                L.sh_up   = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, F);
                L.sh_down = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, F, D);
                L.router  = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_F16,  D, E);
            }
        }
        lm_head = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, D, hdr.vocab_size);
        rht512  = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, F, F);
        rht4096 = ggml_new_tensor_2d(ctx_dense, GGML_TYPE_Q4_0, q_dim, q_dim);
        buf_dense = ggml_backend_alloc_ctx_tensors(ctx_dense, be);
        if (!buf_dense) { fprintf(stderr, "[mc5-htp] Dense HTP0 alloc failed!\n"); return false; }

        struct Job { const uint8_t *src; ggml_tensor *dst; uint32_t qt; int M, K; };
        std::vector<Job> jobs;
        for (uint32_t l = 0; l < hdr.n_layers; l++) {
            const auto &S = src_layers[l]; auto &L = layers[l];
            jobs.push_back({S.attn_q,    L.q,    hdr.dense_quant, q_dim, D});
            jobs.push_back({S.attn_k,    L.k,    hdr.dense_quant, kv_dim, D});
            jobs.push_back({S.attn_v,    L.v,    hdr.dense_quant, kv_dim, D});
            jobs.push_back({S.attn_gate, L.gate, hdr.dense_quant, q_dim, D});
            jobs.push_back({S.attn_o,    L.o,    hdr.dense_quant, D, q_dim});
            if (l < hdr.n_dense_layers) {
                jobs.push_back({S.ffn_gate, L.ff_gate, hdr.dense_quant, (int)hdr.n_ff_dense, D});
                jobs.push_back({S.ffn_up,   L.ff_up,   hdr.dense_quant, (int)hdr.n_ff_dense, D});
                jobs.push_back({S.ffn_down, L.ff_down, hdr.dense_quant, D, (int)hdr.n_ff_dense});
            } else {
                jobs.push_back({S.sh_gate, L.sh_gate, hdr.dense_quant, F, D});
                jobs.push_back({S.sh_up,   L.sh_up,   hdr.dense_quant, F, D});
                jobs.push_back({S.sh_down, L.sh_down, hdr.dense_quant, D, F});
                // Convert FP32 router_w -> F16 directly into HTP0 Dense buffer!
                __fp16 *rd = (__fp16 *)L.router->data;
                const float *rs = S.router_w;
                size_t nr = (size_t)E * D;
                for (size_t i = 0; i < nr; i++) rd[i] = (__fp16)rs[i];
            }
        }
        jobs.push_back({src_lm_head, lm_head, hdr.lm_head_quant, (int)hdr.vocab_size, D});

        std::atomic<int> next_j{0};
        tp.run_all([&](int, int) {
            while (true) {
                int j = next_j.fetch_add(1, std::memory_order_relaxed);
                if (j >= (int)jobs.size()) break;
                const auto &jb = jobs[j];
                for (int mt = 0; mt < jb.M / 32; mt++)
                    mc5_to_q4_0_strip(jb.src, jb.qt, jb.M, jb.K, mt, (uint8_t *)jb.dst->data, jb.dst->nb[1]);
            }
        });
        build_rht_q4_0(F,     (uint8_t *)rht512->data);
        build_rht_q4_0(q_dim, (uint8_t *)rht4096->data);

        // 2. Allocate Double-Buffered Ping-Pong MoE Arena (2 x 54 experts = 191 MB!)
        ctx_pp = ggml_init(pw);
        for (int b = 0; b < 2; b++) {
            for (int e = 0; e < PP_CHUNK; e++) {
                pp_g[b][e] = ggml_new_tensor_2d(ctx_pp, GGML_TYPE_Q4_0, D, F);
                pp_u[b][e] = ggml_new_tensor_2d(ctx_pp, GGML_TYPE_Q4_0, D, F);
                pp_d[b][e] = ggml_new_tensor_2d(ctx_pp, GGML_TYPE_Q4_0, F, D);
            }
        }
        buf_pp = ggml_backend_alloc_ctx_tensors(ctx_pp, be);
        if (!buf_pp) { fprintf(stderr, "[mc5-htp] Ping-Pong HTP0 alloc failed!\n"); return false; }

        // 3. Allocate persistent X_layer_htp ([D, MAX_PP_B] = 16 MB) + separate allocators + prime ping-pong tiles ONCE!
        struct ggml_init_params px = { 1024 * 1024, nullptr, true };
        ctx_xlayer = ggml_init(px);
        x_layer_htp = ggml_new_tensor_2d(ctx_xlayer, GGML_TYPE_F32, D, MAX_PP_B);
        buf_xlayer = ggml_backend_alloc_ctx_tensors(ctx_xlayer, be);
        if (!buf_xlayer) { fprintf(stderr, "[mc5-htp] X_layer HTP0 alloc failed!\n"); return false; }

        allocr_pp[0] = ggml_gallocr_new(buft);
        allocr_pp[1] = ggml_gallocr_new(buft);
        allocr_dense = ggml_gallocr_new(buft);
        allocr_dec   = ggml_gallocr_new(buft);
        graph_mem.resize(16 * 1024 * 1024);
        graph_mem_pp[0].resize(16 * 1024 * 1024);
        graph_mem_pp[1].resize(16 * 1024 * 1024);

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
        ready = true;
        printf("[mc5-htp] Hexagon v81 HMX v5.4 ready! Dense+Router+RHT=%.1f MB + PingPong(2x%d)=%.1f MB (Total DSP=%.1f MB / 3180 MB)\n",
               ggml_backend_buffer_get_size(buf_dense) / 1e6, PP_CHUNK,
               ggml_backend_buffer_get_size(buf_pp) / 1e6,
               (ggml_backend_buffer_get_size(buf_dense) + ggml_backend_buffer_get_size(buf_pp)) / 1e6);
        return true;
    }

    inline ggml_gallocr_t pick_dense_allocr(int B) const { return (B <= 16) ? allocr_dec : allocr_dense; }

    // Fused Q + K + V + Gate in 1 HTP0 graph (zero-copy RMSNorm+RHT + parallel output memcpy!)
    template <typename TP>
    void run_qkvg_norm(int l, TP &tp, const float *act_x, const float *attn_norm, float rms_eps, int B,
                       float *Q, float *K, float *V, float *Gate) {
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *X  = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, B);
        ggml_tensor *oQ = ggml_mul_mat(cg, layers[l].q, X);
        ggml_tensor *oK = ggml_mul_mat(cg, layers[l].k, X);
        ggml_tensor *oV = ggml_mul_mat(cg, layers[l].v, X);
        ggml_tensor *oG = ggml_mul_mat(cg, layers[l].gate, X);
        ggml_cgraph *gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, oQ); ggml_build_forward_expand(gf, oK);
        ggml_build_forward_expand(gf, oV); ggml_build_forward_expand(gf, oG);
        ggml_gallocr_alloc_graph(pick_dense_allocr(B), gf);

        float *xd = (float *)X->data;
        if (B >= 16) {
            tp.run_all([&](int tid, int nw) {
                int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
                for (int b = b0; b < b1; b++) {
                    float *dst = xd + (size_t)b * D;
                    rms_norm_f32(act_x + (size_t)b * D, attn_norm, dst, D, rms_eps);
                    rht_inplace(dst, D);
                }
            });
        } else {
            for (int b = 0; b < B; b++) {
                float *dst = xd + (size_t)b * D;
                rms_norm_f32(act_x + (size_t)b * D, attn_norm, dst, D, rms_eps);
                rht_inplace(dst, D);
            }
        }
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        parallel_memcpy(tp, Q,    oQ->data, (size_t)B * q_dim * 4);
        parallel_memcpy(tp, Gate, oG->data, (size_t)B * q_dim * 4);
        memcpy(K, oK->data, (size_t)B * kv_dim * 4);
        memcpy(V, oV->data, (size_t)B * kv_dim * 4);
        ggml_free(cg);
    }

    // MEGA-FUSED 1-GRAPH PREFILL ATTENTION (for ANY B>=32 when pos0==0, pads internally to B_pad=(B+31)&~31!):
    // RMSNorm+RHT -> Q/K/V/Gate -> RoPE(Q,K) -> F16 Cast(K,V) -> FlashAttn -> Sigmoid(Gate)*O -> RHT_4096 -> Attn_O!
    // ZERO Q CPU copy (1.88 GB saved!), ZERO Gate CPU copy (1.88 GB saved!), ZERO CPU RoPE/transpose!
    // Stores K/V into quantized lazy KvCache (q8q4 / q4 / f16) in parallel!
    template <typename TP, typename OverlapFn>
    void run_mega_attn_prefill(
        int l, TP &tp, const float *act_x_in, const float *attn_norm, float rms_eps, float rope_freq_base,
        int B, float *act_x_out, const mc5_kv::KvCache &kv, OverlapFn &&overlap_fn
    ) {
        int Bp = (B + 31) & ~31;
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *X    = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, Bp);
        ggml_tensor *Pos  = ggml_new_tensor_1d(cg, GGML_TYPE_I32, Bp);
        ggml_tensor *Mt   = ggml_new_tensor_4d(cg, GGML_TYPE_F16, Bp, Bp, 1, 1);

        ggml_tensor *oQ   = ggml_mul_mat(cg, layers[l].q, X);
        ggml_tensor *oK   = ggml_mul_mat(cg, layers[l].k, X);
        ggml_tensor *oV   = ggml_mul_mat(cg, layers[l].v, X);
        ggml_tensor *oG   = ggml_mul_mat(cg, layers[l].gate, X);

        ggml_tensor *Q3d  = ggml_reshape_3d(cg, oQ, HD, H, Bp);
        ggml_tensor *K3d  = ggml_reshape_3d(cg, oK, HD, Hkv, Bp);
        ggml_tensor *V3d  = ggml_reshape_3d(cg, oV, HD, Hkv, Bp);

        ggml_tensor *Qrop = ggml_rope_ext(cg, Q3d, Pos, nullptr, HD, 2, 131072, rope_freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor *Krop = ggml_rope_ext(cg, K3d, Pos, nullptr, HD, 2, 131072, rope_freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

        ggml_tensor *Qt   = ggml_cont(cg, ggml_permute(cg, Qrop, 0, 2, 1, 3)); // [HD, Bp, H, 1] F32
        ggml_tensor *Kt   = ggml_cast(cg, ggml_cont(cg, ggml_permute(cg, Krop, 0, 2, 1, 3)), GGML_TYPE_F16); // [HD, Bp, Hkv, 1]
        ggml_tensor *Vt   = ggml_cast(cg, ggml_cont(cg, ggml_permute(cg, V3d,  0, 2, 1, 3)), GGML_TYPE_F16); // [HD, Bp, Hkv, 1]
        ggml_set_output(Kt);
        ggml_set_output(Vt);

        ggml_tensor *Ot   = ggml_flash_attn_ext(cg, Qt, Kt, Vt, Mt, 1.0f / sqrtf((float)HD), 0.0f, 0.0f);
        ggml_tensor *O2   = ggml_reshape_2d(cg, Ot, q_dim, Bp);
        ggml_tensor *Og   = ggml_mul(cg, O2, ggml_sigmoid(cg, oG));
        ggml_tensor *Or   = ggml_mul_mat(cg, rht4096, Og);
        ggml_tensor *Yo   = ggml_mul_mat(cg, layers[l].o, Or);

        ggml_cgraph *gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, Yo);
        ggml_build_forward_expand(gf, Kt);
        ggml_build_forward_expand(gf, Vt);
        ggml_gallocr_alloc_graph(allocr_dense, gf);

        // Parallel RMSNorm+RHT into X->data + causal mask into Mt->data + Pos
        float *xd = (float *)X->data;
        int32_t *pd = (int32_t *)Pos->data;
        __fp16 *md = (__fp16 *)Mt->data;
        tp.run_all([&](int tid, int nw) {
            int b0 = (Bp * tid) / nw, b1 = (Bp * (tid + 1)) / nw;
            for (int b = b0; b < b1; b++) {
                float *dst = xd + (size_t)b * D;
                if (b < B) {
                    pd[b] = b;
                    rms_norm_f32(act_x_in + (size_t)b * D, attn_norm, dst, D, rms_eps);
                    rht_inplace(dst, D);
                } else {
                    pd[b] = 0;
                    memset(dst, 0, (size_t)D * 4);
                }
                __fp16 *mr = md + (size_t)b * Bp;
                int lim = (b < B) ? (b + 1) : 1;
                for (int t = 0; t < lim; t++) mr[t] = (__fp16)0.0f;
                for (int t = lim; t < Bp; t++) mr[t] = (__fp16)(-65504.0f);
            }
        });

        htp_worker.launch([&]() {
            ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
        });
        overlap_fn();
        htp_worker.wait();

        // Residual add + quantize & save K/V into lazy KvCache in parallel (0..B-1 ONLY, stride Bp in Kt/Vt)!
        const float *ys = (const float *)Yo->data;
        const __fp16 *ks = (const __fp16 *)Kt->data, *vs = (const __fp16 *)Vt->data;
        tp.run_all([&](int tid, int nw) {
            int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
            for (int b = b0; b < b1; b++) {
                float *dx = act_x_out + (size_t)b * D;
                const float *sy = ys + (size_t)b * D;
                for (int i = 0; i < D; i += 4)
                    vst1q_f32(dx + i, vaddq_f32(vld1q_f32(dx + i), vld1q_f32(sy + i)));
                for (int kvh = 0; kvh < Hkv; kvh++) {
                    kv.store_k_f16(l, b, kvh, ks + ((size_t)kvh * Bp + b) * HD);
                    kv.store_v_f16(l, b, kvh, vs + ((size_t)kvh * Bp + b) * HD);
                }
            }
        });
        ggml_free(cg);
    }

    // Fast HTP0 FlashAttention + Sigmoid(Gate)*O for Speculative Verify (4 <= B <= 16, NO RHT_4096!)
    // Runs 28L @ ctx=2048 in ~15ms; on-the-fly parallel NEON dequant from Q8_0/Q4_0 KvCache!
    template <typename TP>
    void run_flash_attn_verify(
        int l, TP &tp, int B, int pos0, const float *act_q, const float *act_gate, float *act_attn,
        const mc5_kv::KvCache &kv
    ) {
        int total_seq = pos0 + B;
        int seq_pad = (total_seq + 31) & ~31;
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Qt = ggml_new_tensor_4d(cg, GGML_TYPE_F32, HD, B, H, 1);
        ggml_tensor *Kt = ggml_new_tensor_4d(cg, GGML_TYPE_F16, HD, seq_pad, Hkv, 1);
        ggml_tensor *Vt = ggml_new_tensor_4d(cg, GGML_TYPE_F16, HD, seq_pad, Hkv, 1);
        ggml_tensor *Mt = ggml_new_tensor_4d(cg, GGML_TYPE_F16, seq_pad, B, 1, 1);
        ggml_tensor *Gt = ggml_new_tensor_2d(cg, GGML_TYPE_F32, q_dim, B);
        ggml_tensor *Ot = ggml_flash_attn_ext(cg, Qt, Kt, Vt, Mt, 1.0f / sqrtf((float)HD), 0.0f, 0.0f);
        ggml_tensor *Og = ggml_mul(cg, ggml_reshape_2d(cg, Ot, q_dim, B), ggml_sigmoid(cg, Gt));
        ggml_cgraph *gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, Og);
        ggml_gallocr_alloc_graph((total_seq > 8192) ? allocr_dense : allocr_dec, gf);

        float *qd = (float *)Qt->data;
        memcpy(Gt->data, act_gate, (size_t)B * q_dim * 4);
        __fp16 *kd_base = (__fp16 *)Kt->data, *vd_base = (__fp16 *)Vt->data, *md_base = (__fp16 *)Mt->data;
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++)
                memcpy(qd + ((size_t)h * B + b) * HD, act_q + ((size_t)b * H + h) * HD, HD * 4);
            __fp16 *mr = md_base + (size_t)b * seq_pad;
            int lim = pos0 + b + 1;
            for (int t = 0; t < lim; t++) mr[t] = (__fp16)0.0f;
            for (int t = lim; t < seq_pad; t++) mr[t] = (__fp16)(-65504.0f);
        }
        tp.run_all([&](int tid, int nw) {
            int t0 = (seq_pad * tid) / nw, t1 = (seq_pad * (tid + 1)) / nw;
            for (int t = t0; t < t1; t++) {
                for (int kvh = 0; kvh < Hkv; kvh++) {
                    __fp16 *kd = kd_base + ((size_t)kvh * seq_pad + t) * HD;
                    __fp16 *vd = vd_base + ((size_t)kvh * seq_pad + t) * HD;
                    if (t < total_seq) {
                        kv.load_k_f16(l, t, kvh, kd);
                        kv.load_v_f16(l, t, kvh, vd);
                    } else {
                        memset(kd, 0, HD * 2); memset(vd, 0, HD * 2);
                    }
                }
            }
        });
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        memcpy(act_attn, Og->data, (size_t)B * q_dim * 4);
        ggml_free(cg);
    }

    // FULL-FUSED Prefill Attention (for pos0 > 0 multi-turn KV reuse & >3K chunked prefill up to 128K!):
    template <typename TP, typename OverlapFn>
    void run_flash_attn_and_o(
        int l, TP &tp, int B, int pos0, const float *act_q, const float *act_gate, float *act_x,
        const mc5_kv::KvCache &kv, OverlapFn &&overlap_fn
    ) {
        int total_seq = pos0 + B;
        int seq_pad = (total_seq + 31) & ~31;

        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Qt = ggml_new_tensor_4d(cg, GGML_TYPE_F32, HD, B, H, 1);
        ggml_tensor *Kt = ggml_new_tensor_4d(cg, GGML_TYPE_F16, HD, seq_pad, Hkv, 1);
        ggml_tensor *Vt = ggml_new_tensor_4d(cg, GGML_TYPE_F16, HD, seq_pad, Hkv, 1);
        ggml_tensor *Mt = ggml_new_tensor_4d(cg, GGML_TYPE_F16, seq_pad, B, 1, 1);
        ggml_tensor *Gt = ggml_new_tensor_2d(cg, GGML_TYPE_F32, q_dim, B);
        ggml_tensor *Ot = ggml_flash_attn_ext(cg, Qt, Kt, Vt, Mt, 1.0f / sqrtf((float)HD), 0.0f, 0.0f);
        ggml_tensor *O2 = ggml_reshape_2d(cg, Ot, q_dim, B);
        ggml_tensor *Og = ggml_mul(cg, O2, ggml_sigmoid(cg, Gt));
        ggml_tensor *Or = ggml_mul_mat(cg, rht4096, Og);
        ggml_tensor *Yo = ggml_mul_mat(cg, layers[l].o, Or);
        ggml_cgraph *gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, Yo);
        ggml_gallocr_alloc_graph(allocr_dense, gf);

        float *qd = (float *)Qt->data, *gd = (float *)Gt->data;
        __fp16 *kd_base = (__fp16 *)Kt->data, *vd_base = (__fp16 *)Vt->data, *md_base = (__fp16 *)Mt->data;
        tp.run_all([&](int tid, int nw) {
            int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
            if (b1 > b0)
                memcpy(gd + (size_t)b0 * q_dim, act_gate + (size_t)b0 * q_dim, (size_t)(b1 - b0) * q_dim * 4);
            for (int b = b0; b < b1; b++) {
                for (int h = 0; h < H; h++)
                    memcpy(qd + ((size_t)h * B + b) * HD, act_q + ((size_t)b * H + h) * HD, HD * 4);
                __fp16 *mr = md_base + (size_t)b * seq_pad;
                int lim = pos0 + b + 1;
                for (int t = 0; t < lim; t++) mr[t] = (__fp16)0.0f;
                for (int t = lim; t < seq_pad; t++) mr[t] = (__fp16)(-65504.0f);
            }
            int t0 = (seq_pad * tid) / nw, t1 = (seq_pad * (tid + 1)) / nw;
            for (int t = t0; t < t1; t++) {
                for (int kvh = 0; kvh < Hkv; kvh++) {
                    __fp16 *kd = kd_base + ((size_t)kvh * seq_pad + t) * HD;
                    __fp16 *vd = vd_base + ((size_t)kvh * seq_pad + t) * HD;
                    if (t < total_seq) {
                        kv.load_k_f16(l, t, kvh, kd);
                        kv.load_v_f16(l, t, kvh, vd);
                    } else {
                        memset(kd, 0, HD * 2); memset(vd, 0, HD * 2);
                    }
                }
            }
        });

        htp_worker.launch([&]() {
            ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
        });
        overlap_fn();
        htp_worker.wait();

        parallel_add_f32(tp, act_x, (const float *)Yo->data, B * D);
        ggml_free(cg);
    }

    // FULL-FUSED Shared Expert + MoE Router (F16 HMX!) in 1 SINGLE HTP0 graph!
    // Directly reads `x_layer_htp` (already populated with RHT(RMSNorm(act_x)) -> ZERO copy for Shared AND MoE!)
    template <typename TP>
    void run_shared_and_router(int l, TP &tp, const float *X_rot, const float *X_norm, int B,
                               float *act_x, float *router_logits_out, bool use_xlayer_htp = false) {
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Xr = use_xlayer_htp
            ? ggml_view_2d(cg, x_layer_htp, D, B, (size_t)D * 4, 0)
            : ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, B);
        ggml_tensor *g  = ggml_mul_mat(cg, layers[l].sh_gate, Xr);
        ggml_tensor *u  = ggml_mul_mat(cg, layers[l].sh_up, Xr);
        ggml_tensor *h  = ggml_mul(cg, ggml_silu(cg, g), u);
        ggml_tensor *hr = ggml_mul_mat(cg, rht512, h);
        ggml_tensor *y  = ggml_mul_mat(cg, layers[l].sh_down, hr);
        ggml_cgraph *gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, y);

        ggml_tensor *Xn = nullptr, *oR = nullptr;
        if (router_logits_out && layers[l].router) {
            Xn = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, B);
            oR = ggml_mul_mat(cg, layers[l].router, Xn);
            ggml_build_forward_expand(gf, oR);
        }
        ggml_gallocr_alloc_graph(pick_dense_allocr(B), gf);
        if (!use_xlayer_htp) parallel_memcpy(tp, Xr->data, X_rot, (size_t)B * D * 4);
        if (Xn) parallel_memcpy(tp, Xn->data, X_norm, (size_t)B * D * 4);
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        parallel_add_f32(tp, act_x, (const float *)y->data, B * D);
        if (oR) memcpy(router_logits_out, oR->data, (size_t)B * E * 4);
        ggml_free(cg);
    }

    // Fused Gate + Up + SiLU + Mul (for dense layer 0)
    template <typename TP>
    void run_gate_up_swiglu(TP &tp, ggml_tensor *Wg, ggml_tensor *Wu, const float *X_rot, int B, int K_in, int M_out, float *H_out) {
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *X = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K_in, B);
        ggml_tensor *h = ggml_mul(cg, ggml_silu(cg, ggml_mul_mat(cg, Wg, X)), ggml_mul_mat(cg, Wu, X));
        ggml_cgraph *gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, h);
        ggml_gallocr_alloc_graph(pick_dense_allocr(B), gf);
        parallel_memcpy(tp, X->data, X_rot, (size_t)B * K_in * 4);
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        parallel_memcpy(tp, H_out, h->data, (size_t)B * M_out * 4);
        ggml_free(cg);
    }

    // Single linear projection on HTP0 HMX (attn_o for decode, ff_down, lm_head)
    template <typename TP>
    void run_linear(TP &tp, ggml_tensor *W, const float *X_rot, int B, int K_in, int M_out, float *Y) {
        struct ggml_init_params pg = { graph_mem.size(), graph_mem.data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *X  = ggml_new_tensor_2d(cg, GGML_TYPE_F32, K_in, B);
        ggml_tensor *oY = ggml_mul_mat(cg, W, X);
        ggml_cgraph *gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, oY);
        ggml_gallocr_alloc_graph(pick_dense_allocr(B), gf);
        parallel_memcpy(tp, X->data, X_rot, (size_t)B * K_in * 4);
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        parallel_memcpy(tp, Y, oY->data, (size_t)B * M_out * 4);
        ggml_free(cg);
    }

    template <typename TP>
    void fill_pp_chunk_seq(
        TP &tp, int buf, const uint8_t *layer_exp_base, size_t exp_stride,
        int eid_start, int nc, uint32_t qgu, uint32_t qdn, size_t sz_gu
    ) {
        tp.run_all([&](int tid, int nw) {
            int k0 = (nc * tid) / nw, k1 = (nc * (tid + 1)) / nw;
            for (int k = k0; k < k1; k++) {
                const uint8_t *ep = layer_exp_base + (size_t)(eid_start + k) * exp_stride;
                const uint8_t *eg = ep, *eu = ep + sz_gu, *ed = ep + 2 * sz_gu;
                for (int mt = 0; mt < F / 32; mt++) {
                    mc5_to_htp_q4_0_tiled_strip(eg, qgu, F, D, mt, (uint8_t *)pp_g[buf][k]->data);
                    mc5_to_htp_q4_0_tiled_strip(eu, qgu, F, D, mt, (uint8_t *)pp_u[buf][k]->data);
                }
                for (int mt = 0; mt < D / 32; mt++) {
                    mc5_to_htp_q4_0_tiled_strip(ed, qdn, D, F, mt, (uint8_t *)pp_d[buf][k]->data);
                }
            }
        });
    }

    template <typename TP>
    void fill_pp_chunk_list(
        TP &tp, int buf, const uint8_t *const *exp_ptrs, const int *order, int c_start, int nc,
        uint32_t qgu, uint32_t qdn, size_t sz_gu
    ) {
        tp.run_all([&](int tid, int nw) {
            int k0 = (nc * tid) / nw, k1 = (nc * (tid + 1)) / nw;
            for (int k = k0; k < k1; k++) {
                const uint8_t *ep = exp_ptrs[order[c_start + k]];
                const uint8_t *eg = ep, *eu = ep + sz_gu, *ed = ep + 2 * sz_gu;
                for (int mt = 0; mt < F / 32; mt++) {
                    mc5_to_htp_q4_0_tiled_strip(eg, qgu, F, D, mt, (uint8_t *)pp_g[buf][k]->data);
                    mc5_to_htp_q4_0_tiled_strip(eu, qgu, F, D, mt, (uint8_t *)pp_u[buf][k]->data);
                }
                for (int mt = 0; mt < D / 32; mt++) {
                    mc5_to_htp_q4_0_tiled_strip(ed, qdn, D, F, mt, (uint8_t *)pp_d[buf][k]->data);
                }
            }
        });
    }

    // Scatter a completed chunk's F16 (or F32) outputs into act_x and free its ggml_context!
    // F16 outputs cut HTP0 write + CPU scatter read DDR bandwidth in HALF (-450ms at B=3072)!
    template <typename TP>
    void finish_scatter(
        TP &tp, PendingScatter &ps, const int *exp_tok_ids, const float *exp_tok_w,
        int max_batch, float *act_x, int B
    ) {
        if (!ps.valid) return;
        tp.run_all([&](int tid, int nw) {
            int b0 = (B * tid) / nw, b1 = (B * (tid + 1)) / nw;
            for (int k = 0; k < ps.nc; k++) {
                const void *osv = ps.od_ptrs[k];
                if (!osv) continue;
                int e = ps.slot_eids[k];
                const int *tids = exp_tok_ids + (size_t)e * max_batch;
                const float *tws = exp_tok_w + (size_t)e * max_batch;
                int nr = ps.nraw[k];
                if (ps.is_f16) {
                    const __fp16 *os = (const __fp16 *)osv;
                    for (int j = 0; j < nr; j++) {
                        int tb = tids[j];
                        if (tb < b0 || tb >= b1) continue;
                        float *dst = act_x + (size_t)tb * D;
                        const __fp16 *src = os + (size_t)j * D;
                        float32x4_t vw = vdupq_n_f32(tws[j]);
                        for (int d = 0; d < D; d += 8) {
                            float16x8_t hv = vld1q_f16((const float16_t *)(src + d));
                            float32x4_t f0 = vcvt_f32_f16(vget_low_f16(hv));
                            float32x4_t f1 = vcvt_f32_f16(vget_high_f16(hv));
                            vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     f0, vw));
                            vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), f1, vw));
                        }
                    }
                } else {
                    const float *os = (const float *)osv;
                    for (int j = 0; j < nr; j++) {
                        int tb = tids[j];
                        if (tb < b0 || tb >= b1) continue;
                        float *dst = act_x + (size_t)tb * D;
                        const float *src = os + (size_t)j * D;
                        float32x4_t vw = vdupq_n_f32(tws[j]);
                        for (int d = 0; d < D; d += 4)
                            vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
                    }
                }
            }
        });
        ggml_free(ps.cg);
        ps.cg = nullptr;
        ps.valid = false;
    }

    // Prepare (build + alloc + gather) a FULL-FUSED F16-output chunk into `allocr_pp[buf]`!
    // Can be called INSIDE `overlap_fn` while HTP0 executes the OTHER buffer `1-buf` -> ZERO gather/get_rows stall!
    template <typename TP>
    void prepare_pp_chunk(
        TP &tp, int buf, int nc, const int *slot_eids,
        const int *exp_cnt, const int *exp_tok_ids, int max_batch,
        const float *norm_rot, PreparedChunk &pc
    ) {
        int off[PP_CHUNK], nraw[PP_CHUNK];
        int tot_toks = 0;
        for (int k = 0; k < nc; k++) {
            int nt = exp_cnt[slot_eids[k]];
            nraw[k] = nt; off[k] = tot_toks; tot_toks += nt;
        }
        if (tot_toks == 0) { pc.valid = false; return; }

        struct ggml_init_params pg = { graph_mem_pp[buf].size(), graph_mem_pp[buf].data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Xall = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, tot_toks);
        ggml_tensor *oD[PP_CHUNK]{};
        ggml_cgraph *gf = ggml_new_graph_custom(cg, 2048, false);
        for (int k = 0; k < nc; k++) {
            if (nraw[k] == 0) continue;
            ggml_tensor *xk = ggml_view_2d(cg, Xall, D, nraw[k], D * 4, (size_t)off[k] * D * 4);
            ggml_tensor *g  = ggml_mul_mat(cg, pp_g[buf][k], xk);
            ggml_tensor *u  = ggml_mul_mat(cg, pp_u[buf][k], xk);
            ggml_tensor *h  = ggml_mul(cg, ggml_silu(cg, g), u);
            ggml_tensor *hr = ggml_mul_mat(cg, rht512, h);
            // Cast output to F16 on HTP0 -> cuts output DDR traffic & CPU scatter in HALF!
            oD[k] = ggml_cast(cg, ggml_mul_mat(cg, pp_d[buf][k], hr), GGML_TYPE_F16);
            ggml_build_forward_expand(gf, oD[k]);
        }
        ggml_gallocr_alloc_graph(allocr_pp[buf], gf);

        float *xdst = (float *)Xall->data;
        tp.run_all([&](int tid, int nw) {
            for (int k = tid; k < nc; k += nw) {
                if (nraw[k] == 0) continue;
                int e = slot_eids[k];
                const int *tids = exp_tok_ids + (size_t)e * max_batch;
                float *dst = xdst + (size_t)off[k] * D;
                for (int j = 0; j < nraw[k]; j++)
                    memcpy(dst + (size_t)j * D, norm_rot + (size_t)tids[j] * D, D * 4);
            }
        });

        pc.valid = true; pc.buf = buf; pc.nc = nc; pc.cg = cg; pc.gf = gf;
        for (int k = 0; k < nc; k++) {
            pc.slot_eids[k] = slot_eids[k];
            pc.nraw[k] = nraw[k];
            pc.od_ptrs[k] = oD[k] ? (const void *)oD[k]->data : nullptr;
        }
    }

    // Execute a pre-prepared chunk on HTP0 WHILE CPU runs `overlap_fn()` (scatter prev + fill next + prepare next)!
    template <typename OverlapFn>
    void exec_prepared_chunk(PreparedChunk &pc, PendingScatter &out_ps, OverlapFn &&overlap_fn) {
        if (!pc.valid) { overlap_fn(); out_ps.valid = false; return; }
        double dt_htp = 0, dt_ovl = 0;
        double tw0 = htp_now_s();
        htp_worker.launch([&]() {
            double s = htp_now_s();
            ggml_backend_graph_compute(be, pc.gf);
            ggml_backend_synchronize(be);
            dt_htp = htp_now_s() - s;
        });
        {
            double s = htp_now_s();
            overlap_fn();
            dt_ovl = htp_now_s() - s;
        }
        htp_worker.wait();
        p_wall += (htp_now_s() - tw0);
        p_htp += dt_htp; p_ovl += dt_ovl;

        out_ps.valid = true; out_ps.is_f16 = true;
        out_ps.cg = pc.cg; out_ps.nc = pc.nc;
        for (int k = 0; k < pc.nc; k++) {
            out_ps.slot_eids[k] = pc.slot_eids[k];
            out_ps.nraw[k] = pc.nraw[k];
            out_ps.od_ptrs[k] = pc.od_ptrs[k];
        }
        pc.valid = false; pc.cg = nullptr; pc.gf = nullptr;
    }

    // FULL-FUSED Double-Buffered Ping-Pong MoE Chunk Execution (v5.7 winning 812 t/s path!):
    // Uses HTP0 native `ggml_get_rows(x_layer_htp, ik)` (gather=0.001s, 0 CPU copy!) + F32 oD
    // Overlaps BOTH `scatter(prev)` AND `fill(next)` behind `htp_fused(cur)`!
    template <typename TP, typename OverlapFn>
    void exec_pp_chunk_pipelined(
        TP &tp, int buf, int nc, const int *slot_eids,
        const int *exp_cnt, const int *exp_tok_ids, const float *exp_tok_w, int max_batch,
        const float *norm_rot, float *act_x, int B,
        PendingScatter &prev_ps, PendingScatter &out_ps,
        OverlapFn &&overlap_fn, bool use_htp_get_rows = true
    ) {
        int off[PP_CHUNK], nraw[PP_CHUNK];
        int tot_toks = 0;
        for (int k = 0; k < nc; k++) {
            int nt = exp_cnt[slot_eids[k]];
            nraw[k] = nt; off[k] = tot_toks; tot_toks += nt;
        }
        if (tot_toks == 0) {
            finish_scatter(tp, prev_ps, exp_tok_ids, exp_tok_w, max_batch, act_x, B);
            overlap_fn();
            out_ps.valid = false;
            return;
        }

        double t0 = htp_now_s();
        struct ggml_init_params pg = { graph_mem_pp[buf].size(), graph_mem_pp[buf].data(), true };
        ggml_context *cg = ggml_init(pg);
        ggml_tensor *Xall = nullptr, *IdsAll = nullptr;
        ggml_tensor *Xview = use_htp_get_rows ? ggml_view_2d(cg, x_layer_htp, D, B, (size_t)D * 4, 0) : nullptr;
        if (use_htp_get_rows) IdsAll = ggml_new_tensor_1d(cg, GGML_TYPE_I32, tot_toks);
        else                  Xall   = ggml_new_tensor_2d(cg, GGML_TYPE_F32, D, tot_toks);

        ggml_tensor *oD[PP_CHUNK]{};
        ggml_cgraph *gf = ggml_new_graph_custom(cg, 2048, false);
        for (int k = 0; k < nc; k++) {
            if (nraw[k] == 0) continue;
            ggml_tensor *xk = use_htp_get_rows
                ? ggml_get_rows(cg, Xview, ggml_view_1d(cg, IdsAll, nraw[k], (size_t)off[k] * 4))
                : ggml_view_2d(cg, Xall, D, nraw[k], D * 4, (size_t)off[k] * D * 4);
            ggml_tensor *g  = ggml_mul_mat(cg, pp_g[buf][k], xk);
            ggml_tensor *u  = ggml_mul_mat(cg, pp_u[buf][k], xk);
            ggml_tensor *h  = ggml_mul(cg, ggml_silu(cg, g), u);
            ggml_tensor *hr = ggml_mul_mat(cg, rht512, h);
            oD[k] = ggml_mul_mat(cg, pp_d[buf][k], hr);
            ggml_build_forward_expand(gf, oD[k]);
        }
        ggml_gallocr_alloc_graph(allocr_pp[buf], gf);
        double t1 = htp_now_s(); p_alloc += (t1 - t0);

        if (use_htp_get_rows) {
            int32_t *id_dst = (int32_t *)IdsAll->data;
            for (int k = 0; k < nc; k++) {
                if (nraw[k] == 0) continue;
                memcpy(id_dst + off[k], exp_tok_ids + (size_t)slot_eids[k] * max_batch, (size_t)nraw[k] * 4);
            }
        } else {
            float *xdst = (float *)Xall->data;
            tp.run_all([&](int tid, int nw) {
                for (int k = tid; k < nc; k += nw) {
                    if (nraw[k] == 0) continue;
                    int e = slot_eids[k];
                    const int *tids = exp_tok_ids + (size_t)e * max_batch;
                    float *dst = xdst + (size_t)off[k] * D;
                    for (int j = 0; j < nraw[k]; j++)
                        memcpy(dst + (size_t)j * D, norm_rot + (size_t)tids[j] * D, D * 4);
                }
            });
        }
        double t2 = htp_now_s(); p_gather += (t2 - t1);

        double dt_htp = 0, dt_ovl = 0;
        double tw0 = htp_now_s();
        htp_worker.launch([&]() {
            double s = htp_now_s();
            ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
            dt_htp = htp_now_s() - s;
        });
        {
            double s = htp_now_s();
            finish_scatter(tp, prev_ps, exp_tok_ids, exp_tok_w, max_batch, act_x, B);
            overlap_fn();
            dt_ovl = htp_now_s() - s;
        }
        htp_worker.wait();
        p_wall += (htp_now_s() - tw0);
        p_htp += dt_htp; p_ovl += dt_ovl;

        out_ps.valid = true; out_ps.is_f16 = false;
        out_ps.cg = cg; out_ps.nc = nc;
        for (int k = 0; k < nc; k++) {
            out_ps.slot_eids[k] = slot_eids[k];
            out_ps.nraw[k] = nraw[k];
            out_ps.od_ptrs[k] = oD[k] ? (const void *)oD[k]->data : nullptr;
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
        x_layer_htp = nullptr; lm_head = rht512 = rht4096 = nullptr;
        memset(layers, 0, sizeof(layers));
        memset(pp_g, 0, sizeof(pp_g)); memset(pp_u, 0, sizeof(pp_u)); memset(pp_d, 0, sizeof(pp_d));
        std::vector<uint8_t>().swap(graph_mem);
        std::vector<uint8_t>().swap(graph_mem_pp[0]);
        std::vector<uint8_t>().swap(graph_mem_pp[1]);
        ready = false;
    }

    ~HtpEngine() { shutdown(); }
};

} // namespace mc5_htp
