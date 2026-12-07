#pragma once
// ============================================================================
// SnapMoE LookAtMyQuant 51.9 MB 4-Bit Compact Eagle-3 Speculative Drafter
//
// Loads `Qwen4-35B-A3B-LookAtMyQuant-drafter` (`drafter_4bit.safetensors`):
//   - 2-layer GQA (16Q/4KV, HD=128, d_model=2048, d_ff=5120, SwiGLU)
//   - Pre-decodes all 15 `nvfp4r` matrices (absorbing H16*s_blk) -> Q4_0 (~55 MB!)
//   - Reuses target model's embedding + Hot-64K LM Head (0 extra head RAM!)
//   - Runs in ~3-5 ms per draft step on 6x Oryon ARMv8.6 i8mm CPU!
// ============================================================================
#include "kernels.hpp"
#include "lamq_codec.h"
#include "pool.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace lamq {

struct LamqEagleDrafter {
    bool ready = false;
    int d_model = 2048, n_heads = 16, n_kv_heads = 4, head_dim = 128, d_ff = 5120, n_layers = 2;

    struct Q4Mat {
        int M = 0, N = 0;
        std::vector<uint8_t> data; // standard BlockQ4_0 [M, N/32 * 18]
        size_t rs = 0;
    };

    struct Block {
        std::vector<float> norm1, norm2;
        Q4Mat q, k, v, o, gate, up, down;
    };

    Q4Mat fc_fuse; // [2048, 4096]
    std::vector<float> norm_out;
    std::vector<Block> blocks;

    // Tiny causal KV cache (~4 KB/token!)
    int max_seq = 4096;
    int seen = 0;
    std::vector<std::vector<float>> kv_k; // [n_layers][max_seq * n_kv_heads * head_dim]
    std::vector<std::vector<float>> kv_v;
    std::vector<float> last_h_draft;

    static void decode_nvfp4r_to_q4(
        qc::ThreadPool & pool, const SafeTensorsFile & st, const std::string & nm,
        int M, int N, const LamqLuts & luts, Q4Mat & dst
    ) {
        dst.M = M; dst.N = N;
        dst.rs = static_cast<size_t>(N / 32) * 18;
        dst.data.resize(static_cast<size_t>(M) * dst.rs);
        const uint8_t * codes = st.get(nm + ".codes").ptr;
        const uint8_t * bscales = st.get(nm + ".block_scales").ptr;
        const float outer = *reinterpret_cast<const float *>(st.get(nm + ".outer").ptr);
        std::vector<float> s_blk;
        tensor_to_f32(st.get(nm + ".s_blk"), s_blk);
        const size_t c_rs = static_cast<size_t>(N / 2);
        const size_t bs_rs = static_cast<size_t>(N / 16);

        pool.parallel_steal(M, 32, [&](int r0, int r1) {
            std::vector<float> row(N);
            for (int r = r0; r < r1; ++r) {
                decode_nvfp4r_row_weff(codes + static_cast<size_t>(r) * c_rs,
                                       bscales + static_cast<size_t>(r) * bs_rs,
                                       outer, s_blk.data(), luts, row.data(), N);
                quantize_row_f32_to_q4_0(row.data(), dst.data.data() + static_cast<size_t>(r) * dst.rs, N);
            }
        });
    }

    static void matvec_q4(qc::ThreadPool & pool, const Q4Mat & W, const float * x, float * y) {
        std::vector<qc::BlockQ8_0> xq(W.N / 32);
        qc::quantize_q8_0(x, xq.data(), W.N);
        pool.parallel_steal(W.M, 32, [&](int r0, int r1) {
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                qc::dot_q4_0_q8_0_4r(W.N, y + r,
                    W.data.data() + static_cast<size_t>(r + 0) * W.rs,
                    W.data.data() + static_cast<size_t>(r + 1) * W.rs,
                    W.data.data() + static_cast<size_t>(r + 2) * W.rs,
                    W.data.data() + static_cast<size_t>(r + 3) * W.rs, xq.data());
            }
            for (; r < r1; ++r) {
                y[r] = qc::dot_q4_0_q8_0_1r(W.N, W.data.data() + static_cast<size_t>(r) * W.rs, xq.data());
            }
        });
    }

    static void rms_norm(const float * x, const float * w, float * y, int n) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + 1e-6f);
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }

    bool load(const std::string & drafter_dir, const LamqLuts & luts, qc::ThreadPool & pool, int max_ctx = 4096) {
        JVal cfg = JsonParser::parse_file(drafter_dir + "/config.json");
        d_model    = cfg.at("d_model").as_int(2048);
        n_heads    = cfg.at("n_heads").as_int(16);
        n_kv_heads = cfg.at("n_kv_heads").as_int(4);
        d_ff       = cfg.at("d_ff").as_int(5120);
        n_layers   = cfg.at("n_layers").as_int(2);
        head_dim   = d_model / n_heads;
        max_seq    = max_ctx;

        SafeTensorsFile st;
        if (!st.open(drafter_dir + "/drafter_4bit.safetensors")) return false;

        pool.begin_active();
        decode_nvfp4r_to_q4(pool, st, "fc_fuse", d_model, d_model * 2, luts, fc_fuse);
        tensor_to_f32(st.get("norm_out.weight"), norm_out);
        blocks.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) {
            std::string bp = "blocks." + std::to_string(i);
            auto & blk = blocks[i];
            tensor_to_f32(st.get(bp + ".norm1.weight"), blk.norm1);
            tensor_to_f32(st.get(bp + ".norm2.weight"), blk.norm2);
            decode_nvfp4r_to_q4(pool, st, bp + ".q_proj",    d_model, d_model, luts, blk.q);
            decode_nvfp4r_to_q4(pool, st, bp + ".k_proj",    n_kv_heads * head_dim, d_model, luts, blk.k);
            decode_nvfp4r_to_q4(pool, st, bp + ".v_proj",    n_kv_heads * head_dim, d_model, luts, blk.v);
            decode_nvfp4r_to_q4(pool, st, bp + ".o_proj",    d_model, d_model, luts, blk.o);
            decode_nvfp4r_to_q4(pool, st, bp + ".gate_proj", d_ff,    d_model, luts, blk.gate);
            decode_nvfp4r_to_q4(pool, st, bp + ".up_proj",   d_ff,    d_model, luts, blk.up);
            decode_nvfp4r_to_q4(pool, st, bp + ".down_proj", d_model, d_ff,    luts, blk.down);
        }
        pool.end_active();
        st.close();

        const size_t kv_sz = static_cast<size_t>(max_seq) * n_kv_heads * head_dim;
        kv_k.assign(n_layers, std::vector<float>(kv_sz, 0.0f));
        kv_v.assign(n_layers, std::vector<float>(kv_sz, 0.0f));
        last_h_draft.resize(d_model);
        seen = 0;
        ready = true;
        std::printf("[lamq-eagle] Loaded 51.9 MB 4-bit Eagle-3 Drafter (%dL, %dQ/%dKV, d_ff=%d, ~55 MB Q4_0)\n",
                    n_layers, n_heads, n_kv_heads, d_ff);
        return true;
    }

    void reset() { seen = 0; }
    void truncate(int new_seen) { if (new_seen >= 0 && new_seen <= seen) seen = new_seen; }

    // Advance 1 token `(tok_emb[2048], h_prev[2048])` -> `out_h[2048]`
    void step(qc::ThreadPool & pool, const float * tok_emb, const float * h_prev, float * out_h) {
        if (!ready || seen >= max_seq) return;
        std::vector<float> inp(d_model * 2), x(d_model), u(d_model);
        std::memcpy(inp.data(), tok_emb, static_cast<size_t>(d_model) * 4);
        std::memcpy(inp.data() + d_model, h_prev, static_cast<size_t>(d_model) * 4);
        matvec_q4(pool, fc_fuse, inp.data(), x.data());

        const int kv_dim = n_kv_heads * head_dim;
        const int rep = n_heads / n_kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        std::vector<float> q(d_model), k(kv_dim), v(kv_dim), att(d_model), o(d_model);
        std::vector<float> g(d_ff), up_v(d_ff), scores(seen + 1);

        for (int bi = 0; bi < n_layers; ++bi) {
            const auto & blk = blocks[bi];
            rms_norm(x.data(), blk.norm1.data(), u.data(), d_model);
            matvec_q4(pool, blk.q, u.data(), q.data());
            matvec_q4(pool, blk.k, u.data(), k.data());
            matvec_q4(pool, blk.v, u.data(), v.data());

            // Note: LookAtMyQuant Qwen4DrafterCUDA uses NO RoPE inside drafter_attention! (verified lines 2118-2135!)
            std::memcpy(kv_k[bi].data() + static_cast<size_t>(seen) * kv_dim, k.data(), static_cast<size_t>(kv_dim) * 4);
            std::memcpy(kv_v[bi].data() + static_cast<size_t>(seen) * kv_dim, v.data(), static_cast<size_t>(kv_dim) * 4);

            const int T_cur = seen + 1;
            for (int h = 0; h < n_heads; ++h) {
                const int kvh = h / rep;
                const float * qh = q.data() + h * head_dim;
                float mx = -1e30f;
                for (int t = 0; t < T_cur; ++t) {
                    const float * kt = kv_k[bi].data() + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
                    float s = 0.0f;
                    for (int d = 0; d < head_dim; ++d) s += qh[d] * kt[d];
                    s *= scale;
                    scores[t] = s;
                    if (s > mx) mx = s;
                }
                float sum_e = 0.0f;
                for (int t = 0; t < T_cur; ++t) { scores[t] = std::exp(scores[t] - mx); sum_e += scores[t]; }
                float inv_s = 1.0f / sum_e;
                float * ah = att.data() + h * head_dim;
                std::memset(ah, 0, static_cast<size_t>(head_dim) * 4);
                for (int t = 0; t < T_cur; ++t) {
                    const float w = scores[t] * inv_s;
                    const float * vt = kv_v[bi].data() + static_cast<size_t>(t) * kv_dim + kvh * head_dim;
                    for (int d = 0; d < head_dim; ++d) ah[d] += w * vt[d];
                }
            }
            matvec_q4(pool, blk.o, att.data(), o.data());
            for (int i = 0; i < d_model; ++i) x[i] += o[i];

            rms_norm(x.data(), blk.norm2.data(), u.data(), d_model);
            matvec_q4(pool, blk.gate, u.data(), g.data());
            matvec_q4(pool, blk.up,   u.data(), up_v.data());
            for (int i = 0; i < d_ff; ++i) {
                float gv = g[i];
                g[i] = (gv / (1.0f + std::exp(-gv))) * up_v[i];
            }
            matvec_q4(pool, blk.down, g.data(), o.data());
            for (int i = 0; i < d_model; ++i) x[i] += o[i];
        }
        seen++;
        rms_norm(x.data(), norm_out.data(), out_h, d_model);
        std::memcpy(last_h_draft.data(), out_h, static_cast<size_t>(d_model) * 4);
    }
};

} // namespace lamq
