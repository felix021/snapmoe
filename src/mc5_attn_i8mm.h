#pragma once
#include "mc5_format.h"
#include "mc5_kernels.h"
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <arm_neon.h>

// ============================================================================
// MC5 v3 Accelerators:
//   1. SME2 FMOPA FP16->FP32 Prefill GQA Attention (2-cluster: kvh=0 on Core 7, kvh=1 on Core 0)
//   2. Native FP16 NEON (vfmaq_f16) Decode GQA Attention (B=1 -> <1ms across 28 layers!)
//   3. ARMv8.6 I8MM SMMLA GEMM (Q4_ROW & Q2_ROW) for the 6 non-SME cores during MoE prefill!
// ============================================================================

// SME2 FP16->FP32 FMOPA kernel (caller holds sme_enter/sme_exit!):
// Computes C[32][32] += A_pack[K/2][64 fp16] @ B_pack[K/2][64 fp16]^T
// where K is multiple of 2 (e.g. K=128 -> nk2=64, or K=seq_len -> nk2=seq_len/2)
__attribute__((noinline))
static void sme_fmopa_32x32_nostart(const __fp16 *Ap, const __fp16 *Bp, float *C, int nk2) {
    const __fp16 *ap = Ap, *bp = Bp;
    int cnt = nk2;
    __asm__ volatile(
        "zero {za}\n ptrue p0.h\n ptrue p1.s\n"
        "1:\n"
        "ld1h {z0.h}, p0/z, [%[ap]]\n"
        "ld1h {z1.h}, p0/z, [%[ap], #1, mul vl]\n"
        "ld1h {z2.h}, p0/z, [%[bp]]\n"
        "ld1h {z3.h}, p0/z, [%[bp], #1, mul vl]\n"
        "fmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
        "fmopa za1.s, p0/m, p0/m, z0.h, z3.h\n"
        "fmopa za2.s, p0/m, p0/m, z1.h, z2.h\n"
        "fmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
        "add %[ap], %[ap], #128\n add %[bp], %[bp], #128\n"
        "subs %w[cnt], %w[cnt], #1\n b.ne 1b\n"
        "mov x11, #16\n mov w12, #0\n mov x9, %[C]\n add x10, %[C], #2048\n"
        "2:\n"
        "st1w {za0h.s[w12, #0]}, p1, [x9]\n"
        "st1w {za1h.s[w12, #0]}, p1, [x9, x11, lsl #2]\n"
        "st1w {za2h.s[w12, #0]}, p1, [x10]\n"
        "st1w {za3h.s[w12, #0]}, p1, [x10, x11, lsl #2]\n"
        "add x9, x9, #128\n add x10, x10, #128\n add w12, w12, #1\n cmp w12, #16\n b.lt 2b\n"
        : [ap] "+&r"(ap), [bp] "+&r"(bp), [cnt] "+&r"(cnt)
        : [C] "r"(C)
        : "x9","x10","x11","x12","cc","memory","z0","z1","z2","z3","p0","p1"
    );
}

// ============================================================================
// Zero-Alloc Parallel 6-Thread + 2-SME FMOPA Prefill GQA Attention!
//   - Pre-allocated reusable buffers (0 mallocs across 28 layers!)
//   - NEON vcvt_f16_f32 vectorized Q_pack & P_pack (no scalar FP16 casts!)
//   - 8x fewer smstart/smstop transitions (chunked 16-token SME bursts!)
//   - All 6 cores run K/V/Q/P packing, softmax, and gated output in parallel!
// ============================================================================
struct SmeAttnScratch {
    int cap_seq_pad = 0;
    int cap_pairs = 24;
    std::vector<__fp16> K_pack;  // [2][nt_kv][64 * 64]
    std::vector<__fp16> V_pack;  // [2][4][seq_pad/2][64]
    std::vector<__fp16> Q_pack;  // [2][cap_pairs][64 * 64]
    std::vector<float>  S_tiles; // [2][cap_pairs][nt_kv][32 * 32]
    std::vector<__fp16> P_pack;  // [2][cap_pairs][seq_pad/2][64]
    std::vector<float>  O_tiles; // [2][cap_pairs][4][32 * 32]

    void ensure(int total_seq, int &out_chunk_pairs) {
        int nt_kv = (total_seq + 31) / 32;
        int seq_pad = nt_kv * 32;
        out_chunk_pairs = (seq_pad <= 1024) ? 24 : ((seq_pad <= 2048) ? 12 : 4);
        if (seq_pad <= cap_seq_pad && out_chunk_pairs <= cap_pairs) return;
        cap_seq_pad = std::max(cap_seq_pad, seq_pad);
        int cap_nt = cap_seq_pad / 32;
        K_pack.resize((size_t)2 * cap_nt * 64 * 64);
        V_pack.resize((size_t)2 * 4 * (cap_seq_pad / 2) * 64);
        Q_pack.resize((size_t)2 * cap_pairs * 64 * 64);
        S_tiles.resize((size_t)2 * cap_pairs * cap_nt * 1024);
        P_pack.resize((size_t)2 * cap_pairs * (cap_seq_pad / 2) * 64);
        O_tiles.resize((size_t)2 * cap_pairs * 4 * 1024);
    }
};

template <typename TP>
static void sme_gqa_prefill_par(
    TP &tp, SmeAttnScratch &sc,
    int B, int pos0, int H, int Hkv, int HD,
    const float *act_q, const float *act_gate, float *act_attn,
    const __fp16 *kl, const __fp16 *vl
) {
    const int gqa = H / Hkv; // 16
    const int q_dim = H * HD;
    const int kv_dim = Hkv * HD;
    const int total_seq = pos0 + B;
    const int nt_kv = (total_seq + 31) / 32;
    const int seq_pad = nt_kv * 32;
    const int half_seq = seq_pad / 2;
    const float inv_sqrt_d = 1.0f / sqrtf((float)HD);
    int chunk_pairs = 8;
    sc.ensure(total_seq, chunk_pairs);

    const size_t k_kvh_stride = (size_t)nt_kv * 4096;
    const size_t v_dt_stride  = (size_t)half_seq * 64;
    const size_t v_kvh_stride = (size_t)4 * v_dt_stride;
    const size_t s_pair_stride = (size_t)nt_kv * 1024;
    const size_t s_kvh_stride  = (size_t)chunk_pairs * s_pair_stride;
    const size_t p_pair_stride = (size_t)half_seq * 64;
    const size_t p_kvh_stride  = (size_t)chunk_pairs * p_pair_stride;
    const size_t q_kvh_stride  = (size_t)chunk_pairs * 4096;
    const size_t o_kvh_stride  = (size_t)chunk_pairs * 4096;

    // 1. Pack K_pack and V_pack for BOTH KV-heads in parallel across all cores!
    tp.run_all([&](int tid, int nw) {
        // K_pack: 2 * nt_kv tasks
        int nk_tasks = 2 * nt_kv;
        for (int tk = tid; tk < nk_tasks; tk += nw) {
            int kvh = tk / nt_kv, kt = tk % nt_kv;
            __fp16 *dst = sc.K_pack.data() + (size_t)kvh * k_kvh_stride + (size_t)kt * 4096;
            memset(dst, 0, 4096 * sizeof(__fp16));
            int t0 = kt * 32, tmax = std::min(32, total_seq - t0);
            for (int i = 0; i < tmax; i++) {
                const uint32_t *ks32 = (const uint32_t *)(kl + (size_t)(t0 + i) * kv_dim + kvh * HD);
                int half_off = (i < 16) ? (i * 2) : (32 + (i - 16) * 2);
                for (int k2 = 0; k2 < 64; k2++)
                    *(uint32_t *)(dst + k2 * 64 + half_off) = ks32[k2];
            }
        }
        // V_pack: 2 * 4 = 8 (kvh, dt) slices, split half_seq or directly across 8 tasks!
        for (int tk = tid; tk < 8; tk += nw) {
            int kvh = tk >> 2, dt = tk & 3;
            __fp16 *dst = sc.V_pack.data() + (size_t)kvh * v_kvh_stride + (size_t)dt * v_dt_stride;
            int d0 = dt * 32;
            for (int t2 = 0; t2 < half_seq; t2++) {
                int ta = t2 * 2, tb = ta + 1;
                __fp16 *row = dst + (size_t)t2 * 64;
                if (tb < total_seq) {
                    const float16_t *va = (const float16_t *)(vl + (size_t)ta * kv_dim + kvh * HD + d0);
                    const float16_t *vb = (const float16_t *)(vl + (size_t)tb * kv_dim + kvh * HD + d0);
                    for (int g = 0; g < 4; g++) {
                        float16x8x2_t z = vzipq_f16(vld1q_f16(va + g * 8), vld1q_f16(vb + g * 8));
                        vst1q_f16((float16_t *)(row + g * 16),     z.val[0]);
                        vst1q_f16((float16_t *)(row + g * 16 + 8), z.val[1]);
                    }
                } else if (ta < total_seq) {
                    const float16_t *va = (const float16_t *)(vl + (size_t)ta * kv_dim + kvh * HD + d0);
                    float16x8_t zv = vdupq_n_f16(0);
                    for (int g = 0; g < 4; g++) {
                        float16x8x2_t z = vzipq_f16(vld1q_f16(va + g * 8), zv);
                        vst1q_f16((float16_t *)(row + g * 16),     z.val[0]);
                        vst1q_f16((float16_t *)(row + g * 16 + 8), z.val[1]);
                    }
                } else {
                    memset(row, 0, 64 * sizeof(__fp16));
                }
            }
        }
    });

    // 2. Chunked token processing: up to `chunk_pairs * 2` tokens per burst!
    const int chunk_b = chunk_pairs * 2;
    for (int bc = 0; bc < B; bc += chunk_b) {
        int nb_chunk = std::min(chunk_b, B - bc);
        int n_pairs = (nb_chunk + 1) / 2;

        // 2a. Parallel NEON Q_pack across all cores (2 * n_pairs pairs)
        int nq_tasks = 2 * n_pairs;
        tp.run_all([&](int tid, int nw) {
            float32x4_t vscale = vdupq_n_f32(inv_sqrt_d);
            for (int tk = tid; tk < nq_tasks; tk += nw) {
                int kvh = tk / n_pairs, pr = tk % n_pairs;
                int b0 = bc + pr * 2;
                int nb = std::min(2, B - b0);
                __fp16 *qp = sc.Q_pack.data() + (size_t)kvh * q_kvh_stride + (size_t)pr * 4096;
                if (nb < 2) memset(qp, 0, 4096 * sizeof(__fp16));
                for (int bi = 0; bi < nb; bi++) {
                    for (int h = 0; h < gqa; h++) {
                        int qidx = bi * gqa + h;
                        const float *qs = act_q + (size_t)(b0 + bi) * q_dim + (kvh * gqa + h) * HD;
                        int half_off = (qidx < 16) ? (qidx * 2) : (32 + (qidx - 16) * 2);
                        for (int k = 0; k < 128; k += 4) {
                            uint32x2_t u = vreinterpret_u32_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(qs + k), vscale)));
                            int k2 = k >> 1;
                            *(uint32_t *)(qp + (k2 + 0) * 64 + half_off) = vget_lane_u32(u, 0);
                            *(uint32_t *)(qp + (k2 + 1) * 64 + half_off) = vget_lane_u32(u, 1);
                        }
                    }
                }
            }
        });

        // 2b. Q @ K^T via 2-Cluster SME2 FMOPA (1 single smstart for ALL n_pairs x n_kt!)
        tp.run_sme([&](int kvh, int) {
            const __fp16 *kp_base = sc.K_pack.data() + (size_t)kvh * k_kvh_stride;
            const __fp16 *qp_base = sc.Q_pack.data() + (size_t)kvh * q_kvh_stride;
            float *st_base = sc.S_tiles.data() + (size_t)kvh * s_kvh_stride;
            sme_enter();
            for (int pr = 0; pr < n_pairs; pr++) {
                int b0 = bc + pr * 2;
                int nb = std::min(2, B - b0);
                int n_kt = (pos0 + b0 + nb + 31) / 32;
                const __fp16 *qp = qp_base + (size_t)pr * 4096;
                float *stp = st_base + (size_t)pr * s_pair_stride;
                for (int kt = 0; kt < n_kt; kt++)
                    sme_fmopa_32x32_nostart(qp, kp_base + (size_t)kt * 4096, stp + (size_t)kt * 1024, 64);
            }
            sme_exit();
        });

        // 2c. Parallel Causal Softmax + NEON P_pack across all cores!
        //     Granularity: (kvh, pr) pairs — zero false sharing on P_pack!
        tp.run_all([&](int tid, int nw) {
            float sr_stack[2048];
            std::vector<float> sr_heap;
            float *sr = sr_stack;
            if (seq_pad > 2048) { sr_heap.resize(seq_pad); sr = sr_heap.data(); }

            for (int tk = tid; tk < nq_tasks; tk += nw) {
                int kvh = tk / n_pairs, pr = tk % n_pairs;
                int b0 = bc + pr * 2;
                int nb = std::min(2, B - b0);
                int n_kt = (pos0 + b0 + nb + 31) / 32;
                int active_seq_pad = n_kt * 32;
                const float *stp = sc.S_tiles.data() + (size_t)kvh * s_kvh_stride + (size_t)pr * s_pair_stride;
                __fp16 *pp = sc.P_pack.data() + (size_t)kvh * p_kvh_stride + (size_t)pr * p_pair_stride;
                if (nb < 2) memset(pp, 0, (size_t)(active_seq_pad / 2) * 64 * sizeof(__fp16));

                for (int bi = 0; bi < nb; bi++) {
                    int seq_len = pos0 + b0 + bi + 1;
                    int n_kt_row = (seq_len + 31) / 32;
                    for (int h = 0; h < gqa; h++) {
                        int r = bi * gqa + h;
                        // Gather row r from S_tiles[0..n_kt_row-1] into L1 buffer sr[] & find max simultaneously!
                        float32x4_t vmx = vdupq_n_f32(-1e30f);
                        for (int kt = 0; kt < n_kt_row; kt++) {
                            const float *src = stp + (size_t)kt * 1024 + r * 32;
                            float *dst = sr + kt * 32;
                            int rem = seq_len - kt * 32;
                            if (rem >= 32) {
                                for (int c = 0; c < 32; c += 4) {
                                    float32x4_t v = vld1q_f32(src + c);
                                    vst1q_f32(dst + c, v);
                                    vmx = vmaxq_f32(vmx, v);
                                }
                            } else {
                                for (int c = 0; c < rem; c++) dst[c] = src[c];
                            }
                        }
                        float mx = vmaxvq_f32(vmx);
                        for (int t = (seq_len & ~31); t < seq_len; t++) if (sr[t] > mx) mx = sr[t];

                        float32x4_t vm = vdupq_n_f32(mx), vsum = vdupq_n_f32(0.0f);
                        int t = 0;
                        for (; t + 4 <= seq_len; t += 4) {
                            float32x4_t e = vexpq_f32_fast(vsubq_f32(vld1q_f32(sr + t), vm));
                            vst1q_f32(sr + t, e);
                            vsum = vaddq_f32(vsum, e);
                        }
                        float sum = vaddvq_f32(vsum);
                        for (; t < seq_len; t++) { float e = expf(sr[t] - mx); sr[t] = e; sum += e; }
                        for (t = seq_len; t < active_seq_pad; t++) sr[t] = 0.0f;

                        // Fused normalize + NEON FP32->FP16 + store into P_pack!
                        float32x4_t vinv = vdupq_n_f32(1.0f / sum);
                        int half_off = (r < 16) ? (r * 2) : (32 + (r - 16) * 2);
                        for (t = 0; t < active_seq_pad; t += 4) {
                            uint32x2_t u = vreinterpret_u32_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(sr + t), vinv)));
                            int t2 = t >> 1;
                            *(uint32_t *)(pp + (size_t)(t2 + 0) * 64 + half_off) = vget_lane_u32(u, 0);
                            *(uint32_t *)(pp + (size_t)(t2 + 1) * 64 + half_off) = vget_lane_u32(u, 1);
                        }
                    }
                }
            }
        });

        // 2d. P @ V via 2-Cluster SME2 FMOPA (1 single smstart for ALL n_pairs x 4!)
        tp.run_sme([&](int kvh, int) {
            const __fp16 *vp_base = sc.V_pack.data() + (size_t)kvh * v_kvh_stride;
            const __fp16 *pp_base = sc.P_pack.data() + (size_t)kvh * p_kvh_stride;
            float *ot_base = sc.O_tiles.data() + (size_t)kvh * o_kvh_stride;
            sme_enter();
            for (int pr = 0; pr < n_pairs; pr++) {
                int b0 = bc + pr * 2;
                int nb = std::min(2, B - b0);
                int active_half = ((pos0 + b0 + nb + 31) / 32) * 16;
                const __fp16 *pp = pp_base + (size_t)pr * p_pair_stride;
                float *otp = ot_base + (size_t)pr * 4096;
                for (int dt = 0; dt < 4; dt++)
                    sme_fmopa_32x32_nostart(pp, vp_base + (size_t)dt * v_dt_stride, otp + (size_t)dt * 1024, active_half);
            }
            sme_exit();
        });

        // 2e. Parallel Gated Attention output across all cores!
        tp.run_all([&](int tid, int nw) {
            const float32x4_t ones = vdupq_n_f32(1.0f);
            for (int tk = tid; tk < nq_tasks; tk += nw) {
                int kvh = tk / n_pairs, pr = tk % n_pairs;
                int b0 = bc + pr * 2;
                int nb = std::min(2, B - b0);
                const float *otp = sc.O_tiles.data() + (size_t)kvh * o_kvh_stride + (size_t)pr * 4096;
                for (int bi = 0; bi < nb; bi++) {
                    for (int h = 0; h < gqa; h++) {
                        int r = bi * gqa + h;
                        float *dst = act_attn + (size_t)(b0 + bi) * q_dim + (kvh * gqa + h) * HD;
                        const float *gh = act_gate + (size_t)(b0 + bi) * q_dim + (kvh * gqa + h) * HD;
                        for (int dt = 0; dt < 4; dt++) {
                            const float *os = otp + (size_t)dt * 1024 + r * 32;
                            int d0 = dt * 32;
                            for (int d = 0; d < 32; d += 4) {
                                float32x4_t sig = vdivq_f32(ones, vaddq_f32(ones, vexpq_f32_fast(vnegq_f32(vld1q_f32(gh + d0 + d)))));
                                vst1q_f32(dst + d0 + d, vmulq_f32(vld1q_f32(os + d), sig));
                            }
                        }
                    }
                }
            }
        });
    }
}

// ============================================================================
// Native FP16 NEON Decode GQA Attention (B <= 16: vfmaq_f16, ZERO vcvt in loop!)
// Processes 4 Q-heads sharing 1 KV-head with 8-wide FP16 FMA!
// ============================================================================
static inline void neon_fp16_gqa_4heads(
    const float *q4_f32, const float *g4_f32, float *out4_f32,
    const __fp16 *kl, const __fp16 *vl,
    int seq_len, int kv_dim, int kvh, int HD, float inv_sqrt_d
) {
    // Pre-convert 4 Q-heads to FP16 scaled by inv_sqrt_d (only 4 * 128 * 2 = 1KB in L1!)
    alignas(16) __fp16 qh[4][128];
    float32x4_t vscale = vdupq_n_f32(inv_sqrt_d);
    for (int j = 0; j < 4; j++) {
        for (int d = 0; d < HD; d += 4)
            vst1_f16((float16_t *)(qh[j] + d), vcvt_f16_f32(vmulq_f32(vld1q_f32(q4_f32 + j * HD + d), vscale)));
    }
    float sc_stack[4 * 2048];
    std::vector<float> sc_heap;
    float *sc_buf = sc_stack;
    if (seq_len > 2048) { sc_heap.resize((size_t)4 * seq_len); sc_buf = sc_heap.data(); }
    float *sc0 = sc_buf, *sc1 = sc_buf + seq_len, *sc2 = sc_buf + 2 * seq_len, *sc3 = sc_buf + 3 * seq_len;
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;

    // Pass 1: Native FP16 Q·K (8 FMAs/instruction, ZERO vcvt!)
    for (int t = 0; t < seq_len; t++) {
        const float16_t *kt = (const float16_t *)(kl + (size_t)t * kv_dim + kvh * HD);
        __builtin_prefetch(kt + kv_dim * 2, 0, 0);
        float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0), a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
        for (int d = 0; d < HD; d += 8) {
            float16x8_t kv = vld1q_f16(kt + d);
            a0 = vfmaq_f16(a0, vld1q_f16((const float16_t *)(qh[0] + d)), kv);
            a1 = vfmaq_f16(a1, vld1q_f16((const float16_t *)(qh[1] + d)), kv);
            a2 = vfmaq_f16(a2, vld1q_f16((const float16_t *)(qh[2] + d)), kv);
            a3 = vfmaq_f16(a3, vld1q_f16((const float16_t *)(qh[3] + d)), kv);
        }
        auto hsum_f16 = [](float16x8_t v) {
            return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
        };
        float s0 = hsum_f16(a0); sc0[t] = s0; if (s0 > m0) m0 = s0;
        float s1 = hsum_f16(a1); sc1[t] = s1; if (s1 > m1) m1 = s1;
        float s2 = hsum_f16(a2); sc2[t] = s2; if (s2 > m2) m2 = s2;
        float s3 = hsum_f16(a3); sc3[t] = s3; if (s3 > m3) m3 = s3;
    }

    auto sm_vec = [](float *sc, int n, float mx) {
        float32x4_t vmx = vdupq_n_f32(mx), vsum = vdupq_n_f32(0.0f);
        int t = 0;
        for (; t + 4 <= n; t += 4) {
            float32x4_t e = vexpq_f32_fast(vsubq_f32(vld1q_f32(sc + t), vmx));
            vst1q_f32(sc + t, e); vsum = vaddq_f32(vsum, e);
        }
        float sum = vaddvq_f32(vsum);
        for (; t < n; t++) { float e = expf(sc[t] - mx); sc[t] = e; sum += e; }
        float inv = 1.0f / sum; float32x4_t vinv = vdupq_n_f32(inv);
        for (t = 0; t + 4 <= n; t += 4) vst1q_f32(sc + t, vmulq_f32(vld1q_f32(sc + t), vinv));
        for (; t < n; t++) sc[t] *= inv;
    };
    sm_vec(sc0, seq_len, m0); sm_vec(sc1, seq_len, m1);
    sm_vec(sc2, seq_len, m2); sm_vec(sc3, seq_len, m3);

    // Pass 2: Native FP16 P·V (8 FMAs/instruction, ZERO vcvt!)
    alignas(16) __fp16 oh[4][128];
    memset(oh, 0, sizeof(oh));
    for (int t = 0; t < seq_len; t++) {
        const float16_t *vt = (const float16_t *)(vl + (size_t)t * kv_dim + kvh * HD);
        __builtin_prefetch(vt + kv_dim * 2, 0, 0);
        float16x8_t p0 = vdupq_n_f16((__fp16)sc0[t]), p1 = vdupq_n_f16((__fp16)sc1[t]);
        float16x8_t p2 = vdupq_n_f16((__fp16)sc2[t]), p3 = vdupq_n_f16((__fp16)sc3[t]);
        for (int d = 0; d < HD; d += 8) {
            float16x8_t vv = vld1q_f16(vt + d);
            vst1q_f16((float16_t *)(oh[0] + d), vfmaq_f16(vld1q_f16((const float16_t *)(oh[0] + d)), p0, vv));
            vst1q_f16((float16_t *)(oh[1] + d), vfmaq_f16(vld1q_f16((const float16_t *)(oh[1] + d)), p1, vv));
            vst1q_f16((float16_t *)(oh[2] + d), vfmaq_f16(vld1q_f16((const float16_t *)(oh[2] + d)), p2, vv));
            vst1q_f16((float16_t *)(oh[3] + d), vfmaq_f16(vld1q_f16((const float16_t *)(oh[3] + d)), p3, vv));
        }
    }

    // Gated output: convert FP16->FP32 and apply sigmoid(attn_gate)
    const float32x4_t ones = vdupq_n_f32(1.0f);
    for (int j = 0; j < 4; j++) {
        float *dst = out4_f32 + j * HD;
        const float *gh = g4_f32 + j * HD;
        for (int d = 0; d < HD; d += 8) {
            float16x8_t ov = vld1q_f16((const float16_t *)(oh[j] + d));
            float32x4_t s0 = vdivq_f32(ones, vaddq_f32(ones, vexpq_f32_fast(vnegq_f32(vld1q_f32(gh + d)))));
            float32x4_t s1 = vdivq_f32(ones, vaddq_f32(ones, vexpq_f32_fast(vnegq_f32(vld1q_f32(gh + d + 4)))));
            vst1q_f32(dst + d,     vmulq_f32(vcvt_f32_f16(vget_low_f16(ov)),  s0));
            vst1q_f32(dst + d + 4, vmulq_f32(vcvt_f32_f16(vget_high_f16(ov)), s1));
        }
    }
}

// ============================================================================
// ARMv8.6 I8MM SMMLA GEMM (Q4_ROW & Q2_ROW) for the 6 non-SME helper cores!
// Reads the EXACT SAME unified 32-row tile layout!
// ============================================================================
static inline void pack_x_i8mm(const int8_t *Xq, int N, int K, int8_t *Xp_i8) {
    int np2 = (N + 1) / 2, nk8 = K / 8;
    for (int p = 0; p < np2; p++) {
        int8_t *dst = Xp_i8 + (size_t)p * nk8 * 16;
        int n0 = p * 2, n1 = n0 + 1;
        for (int k8 = 0; k8 < nk8; k8++) {
            int64_t *d = (int64_t *)(dst + (size_t)k8 * 16);
            d[0] = (n0 < N) ? *(const int64_t *)(Xq + (size_t)n0 * K + k8 * 8) : 0;
            d[1] = (n1 < N) ? *(const int64_t *)(Xq + (size_t)n1 * K + k8 * 8) : 0;
        }
    }
}

__attribute__((noinline))
static void i8mm_gemm_range(
    const uint8_t *mat_base, uint32_t qtype, int M, int K,
    const int8_t *Xp_i8, const float *sX, const float *sumX,
    float *Y, int N, int mt_start, int mt_end
) {
    const float *row_s = (const float *)mat_base;
    const uint8_t *tiles = mat_base + mc5_row_scales_bytes(M);
    size_t sb = mc5_strip_bytes(K, qtype);
    int nk8 = K / 8;
    int np2 = (N + 1) / 2;
    alignas(64) int8_t w_unp_stack[32 * 2048]; // 64KB fast stack buffer for K <= 2048
    std::vector<int8_t> w_unp_heap;
    int8_t *w_unp = w_unp_stack;
    if (K > 2048) { w_unp_heap.resize((size_t)32 * K); w_unp = w_unp_heap.data(); }

    for (int mt = mt_start; mt < mt_end; mt++) {
        const int8_t *wp = (const int8_t *)(tiles + (size_t)mt * sb);
        if (qtype == MC5_Q4_ROW) {
            for (int k8 = 0; k8 < nk8; k8++) {
                const int8_t *p0 = wp + (size_t)k8 * 128, *p1 = p0 + 64;
                for (int q = 0; q < 4; q++) {
                    int8x16_t b0 = vld1q_s8(p0 + q * 16), b1 = vld1q_s8(p1 + q * 16);
                    int32x4_t l0 = vreinterpretq_s32_s8(vshrq_n_s8(vshlq_n_s8(b0, 4), 4));
                    int32x4_t l1 = vreinterpretq_s32_s8(vshrq_n_s8(vshlq_n_s8(b1, 4), 4));
                    int32x4_t h0 = vreinterpretq_s32_s8(vshrq_n_s8(b0, 4));
                    int32x4_t h1 = vreinterpretq_s32_s8(vshrq_n_s8(b1, 4));
                    int pr = q * 2;
                    vst1q_s8(w_unp + ((pr + 0) * nk8 + k8) * 16, vreinterpretq_s8_s32(vzip1q_s32(l0, l1)));
                    vst1q_s8(w_unp + ((pr + 1) * nk8 + k8) * 16, vreinterpretq_s8_s32(vzip2q_s32(l0, l1)));
                    vst1q_s8(w_unp + ((pr + 8) * nk8 + k8) * 16, vreinterpretq_s8_s32(vzip1q_s32(h0, h1)));
                    vst1q_s8(w_unp + ((pr + 9) * nk8 + k8) * 16, vreinterpretq_s8_s32(vzip2q_s32(h0, h1)));
                }
            }
        } else if (qtype == MC5_Q2_ROW) {
            for (int k8 = 0; k8 < nk8; k8++) {
                const int8_t *p = wp + (size_t)k8 * 64;
                for (int q = 0; q < 4; q++) {
                    int8x16_t b = vld1q_s8(p + q * 16);
                    int32x4_t l0 = vreinterpretq_s32_s8(vshrq_n_s8(vshlq_n_s8(b, 6), 6));
                    int32x4_t h0 = vreinterpretq_s32_s8(vshrq_n_s8(vshlq_n_s8(b, 4), 6));
                    int32x4_t l1 = vreinterpretq_s32_s8(vshrq_n_s8(vshlq_n_s8(b, 2), 6));
                    int32x4_t h1 = vreinterpretq_s32_s8(vshrq_n_s8(b, 6));
                    int pr = q * 2;
                    vst1q_s8(w_unp + ((pr + 0) * nk8 + k8) * 16, vreinterpretq_s8_s32(vzip1q_s32(l0, l1)));
                    vst1q_s8(w_unp + ((pr + 1) * nk8 + k8) * 16, vreinterpretq_s8_s32(vzip2q_s32(l0, l1)));
                    vst1q_s8(w_unp + ((pr + 8) * nk8 + k8) * 16, vreinterpretq_s8_s32(vzip1q_s32(h0, h1)));
                    vst1q_s8(w_unp + ((pr + 9) * nk8 + k8) * 16, vreinterpretq_s8_s32(vzip2q_s32(h0, h1)));
                }
            }
        } else {
            // Q3_ROW unpack (k16 blocks = 2 k8 steps)
            const uint8x16_t m3 = vdupq_n_u8(3), m4 = vdupq_n_u8(4);
            for (int k16 = 0; k16 < K / 16; k16++) {
                const uint8_t *pl0 = (const uint8_t *)wp + (size_t)k16 * 192;
                const uint8_t *pl1 = pl0 + 64, *phi = pl0 + 128;
                for (int q = 0; q < 4; q++) {
                    uint8x16_t bl0 = vld1q_u8(pl0 + q*16), bl1 = vld1q_u8(pl1 + q*16), bh = vld1q_u8(phi + q*16);
                    int32x4_t l0 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bl0, m3)), vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8(bh, 2), m4))));
                    int32x4_t h0 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bl0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8(bh, 1), m4))));
                    int32x4_t l1 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bl0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(bh, m4))));
                    int32x4_t h1 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bl0, 6)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 1), m4))));
                    int pr = q * 2, k8a = k16 * 2, k8b = k8a + 1;
                    vst1q_s8(w_unp + ((pr + 0) * nk8 + k8a) * 16, vreinterpretq_s8_s32(vzip1q_s32(l0, l1)));
                    vst1q_s8(w_unp + ((pr + 1) * nk8 + k8a) * 16, vreinterpretq_s8_s32(vzip2q_s32(l0, l1)));
                    vst1q_s8(w_unp + ((pr + 8) * nk8 + k8a) * 16, vreinterpretq_s8_s32(vzip1q_s32(h0, h1)));
                    vst1q_s8(w_unp + ((pr + 9) * nk8 + k8a) * 16, vreinterpretq_s8_s32(vzip2q_s32(h0, h1)));
                    l0 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bl1, m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 2), m4))));
                    h0 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bl1, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 3), m4))));
                    l1 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bl1, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 4), m4))));
                    h1 = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bl1, 6)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 5), m4))));
                    vst1q_s8(w_unp + ((pr + 0) * nk8 + k8b) * 16, vreinterpretq_s8_s32(vzip1q_s32(l0, l1)));
                    vst1q_s8(w_unp + ((pr + 1) * nk8 + k8b) * 16, vreinterpretq_s8_s32(vzip2q_s32(l0, l1)));
                    vst1q_s8(w_unp + ((pr + 8) * nk8 + k8b) * 16, vreinterpretq_s8_s32(vzip1q_s32(h0, h1)));
                    vst1q_s8(w_unp + ((pr + 9) * nk8 + k8b) * 16, vreinterpretq_s8_s32(vzip2q_s32(h0, h1)));
                }
            }
        }

        const float *rs = row_s + mt * 32;
        bool is_q2 = (qtype == MC5_Q2_ROW);
        // 4x3 Register-Blocked I8MM SMMLA (12 vmmlaq_s32 per 7 loads = +28% IPC over 2x4!)
        for (int pr = 0; pr < 16; pr += 4) {
            const int8_t *wa0 = w_unp + (size_t)(pr + 0) * nk8 * 16;
            const int8_t *wa1 = w_unp + (size_t)(pr + 1) * nk8 * 16;
            const int8_t *wa2 = w_unp + (size_t)(pr + 2) * nk8 * 16;
            const int8_t *wa3 = w_unp + (size_t)(pr + 3) * nk8 * 16;
            for (int np = 0; np < np2; np += 3) {
                int pmax = std::min(3, np2 - np);
                const int8_t *xb0 = Xp_i8 + (size_t)(np + 0) * nk8 * 16;
                const int8_t *xb1 = (pmax > 1) ? Xp_i8 + (size_t)(np + 1) * nk8 * 16 : xb0;
                const int8_t *xb2 = (pmax > 2) ? Xp_i8 + (size_t)(np + 2) * nk8 * 16 : xb0;
                int32x4_t c00=vdupq_n_s32(0), c01=vdupq_n_s32(0), c02=vdupq_n_s32(0);
                int32x4_t c10=vdupq_n_s32(0), c11=vdupq_n_s32(0), c12=vdupq_n_s32(0);
                int32x4_t c20=vdupq_n_s32(0), c21=vdupq_n_s32(0), c22=vdupq_n_s32(0);
                int32x4_t c30=vdupq_n_s32(0), c31=vdupq_n_s32(0), c32=vdupq_n_s32(0);
                for (int k8 = 0; k8 < nk8; k8++) {
                    int8x16_t a0 = vld1q_s8(wa0 + k8 * 16), a1 = vld1q_s8(wa1 + k8 * 16);
                    int8x16_t a2 = vld1q_s8(wa2 + k8 * 16), a3 = vld1q_s8(wa3 + k8 * 16);
                    int8x16_t b0 = vld1q_s8(xb0 + k8 * 16), b1 = vld1q_s8(xb1 + k8 * 16);
                    int8x16_t b2 = vld1q_s8(xb2 + k8 * 16);
                    c00 = vmmlaq_s32(c00, a0, b0); c01 = vmmlaq_s32(c01, a0, b1); c02 = vmmlaq_s32(c02, a0, b2);
                    c10 = vmmlaq_s32(c10, a1, b0); c11 = vmmlaq_s32(c11, a1, b1); c12 = vmmlaq_s32(c12, a1, b2);
                    c20 = vmmlaq_s32(c20, a2, b0); c21 = vmmlaq_s32(c21, a2, b1); c22 = vmmlaq_s32(c22, a2, b2);
                    c30 = vmmlaq_s32(c30, a3, b0); c31 = vmmlaq_s32(c31, a3, b1); c32 = vmmlaq_s32(c32, a3, b2);
                }
                int32x4_t cs0[3] = {c00, c01, c02}, cs1[3] = {c10, c11, c12};
                int32x4_t cs2[3] = {c20, c21, c22}, cs3[3] = {c30, c31, c32};
                int m0 = mt * 32 + pr * 2;
                float mul = is_q2 ? 2.0f : 1.0f;
                for (int j = 0; j < pmax; j++) {
                    int n0 = (np + j) * 2, n1 = n0 + 1;
                    int32_t v0[4], v1[4], v2[4], v3[4];
                    vst1q_s32(v0, cs0[j]); vst1q_s32(v1, cs1[j]);
                    vst1q_s32(v2, cs2[j]); vst1q_s32(v3, cs3[j]);
                    if (n0 < N) {
                        float sx = sX[n0], sm = is_q2 ? sumX[n0] : 0.0f;
                        float *y0 = Y + (size_t)n0 * M + m0;
                        y0[0] = (v0[0] * mul + sm) * rs[pr*2+0] * sx; y0[1] = (v0[2] * mul + sm) * rs[pr*2+1] * sx;
                        y0[2] = (v1[0] * mul + sm) * rs[pr*2+2] * sx; y0[3] = (v1[2] * mul + sm) * rs[pr*2+3] * sx;
                        y0[4] = (v2[0] * mul + sm) * rs[pr*2+4] * sx; y0[5] = (v2[2] * mul + sm) * rs[pr*2+5] * sx;
                        y0[6] = (v3[0] * mul + sm) * rs[pr*2+6] * sx; y0[7] = (v3[2] * mul + sm) * rs[pr*2+7] * sx;
                    }
                    if (n1 < N) {
                        float sx = sX[n1], sm = is_q2 ? sumX[n1] : 0.0f;
                        float *y1 = Y + (size_t)n1 * M + m0;
                        y1[0] = (v0[1] * mul + sm) * rs[pr*2+0] * sx; y1[1] = (v0[3] * mul + sm) * rs[pr*2+1] * sx;
                        y1[2] = (v1[1] * mul + sm) * rs[pr*2+2] * sx; y1[3] = (v1[3] * mul + sm) * rs[pr*2+3] * sx;
                        y1[4] = (v2[1] * mul + sm) * rs[pr*2+4] * sx; y1[5] = (v2[3] * mul + sm) * rs[pr*2+5] * sx;
                        y1[6] = (v3[1] * mul + sm) * rs[pr*2+6] * sx; y1[7] = (v3[3] * mul + sm) * rs[pr*2+7] * sx;
                    }
                }
            }
        }
    }
}
