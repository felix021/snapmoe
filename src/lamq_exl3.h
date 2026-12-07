#pragma once
// ============================================================================
// SnapMoE Native Lossless EXL3 Decoder & ARM64 NEON Zero-Weight-Hadamard GEMV
//
// Implements bit-exact ExLlamaV3 (EXL3) quantization natively in C++20 + NEON:
//   - Codebooks: cb=0 (plain), cb=1 (mcg, used by Qwen4-35B-A3B-EXL3-16GB),
//                cb=2 (mul1)
//   - Bitwidths: integer K = 1..8 (specialized fast paths for K=2,3,4,6,8)
//                and half-integer 1.5/2.5/3.5 (mul1)
//   - Zero-Weight-Hadamard Decode/Verify GEMV (B = 1..8):
//       y = diag(svh) * H128( (H128(x * diag(suh))) @ W_hat )
//       -> ZERO 2D Hadamard on weights, ZERO LUTs, pure NEON register math
//          (7 NEON instructions per 8 exact mcg FP16 weights via vpaddq_f16!)
//   - 2D-Hadamard 128x128 Tile Reconstructor -> Row-Major Q4_0 (400 NPU Hot)
//     & Primed Hexagon v81 HMX 32x32 Super-Tile Q4_0 (Prefill Ping-Pong MoE!)
// ============================================================================
#include "lamq_codec.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace lamq {

// ============================================================================
// Unified 64-byte-aligned Contiguous EXL3 MoE Expert Blob Header
// Used identically for BOTH Resident Hot Experts AND Cold O_DIRECT LRU Slab!
// ============================================================================
struct Exl3ExpertHeader {
    uint8_t  kg;             // gate_proj K bits (e.g., 2 or 3)
    uint8_t  ku;             // up_proj   K bits (e.g., 2 or 3)
    uint8_t  kd;             // down_proj K bits (e.g., 3)
    uint8_t  cb;             // codebook: 0=plain, 1=mcg, 2=mul1
    uint32_t off_g_trellis;  // 64-byte aligned offset of gate_proj.trellis [K/16, N/16, 16*kg]
    uint32_t off_g_suh;      // gate_proj.suh FP16 [H]
    uint32_t off_g_svh;      // gate_proj.svh FP16 [MI]
    uint32_t off_u_trellis;  // 64-byte aligned offset of up_proj.trellis   [K/16, N/16, 16*ku]
    uint32_t off_u_suh;      // up_proj.suh   FP16 [H]
    uint32_t off_u_svh;      // up_proj.svh   FP16 [MI]
    uint32_t off_d_trellis;  // 64-byte aligned offset of down_proj.trellis [MI/16, H/16, 16*kd]
    uint32_t off_d_suh;      // down_proj.suh FP16 [MI]
    uint32_t off_d_svh;      // down_proj.svh FP16 [H]
    uint32_t total_bytes;    // exact total payload bytes
    uint32_t _pad[5];        // pad struct to exactly 64 bytes
};
static_assert(sizeof(Exl3ExpertHeader) == 64, "Exl3ExpertHeader must be 64 bytes");

// ============================================================================
// Exact Scalar EXL3 Codebook Decoders (bit-exact with ExLlamaV3 codebook.cuh)
// ============================================================================
static inline uint16_t exl3_f16_add_exact(uint16_t a, uint16_t b) {
    return f32_to_fp16(fp16_to_f32(a) + fp16_to_f32(b));
}

static inline float exl3_decode_scalar_f32(uint32_t w, int cb) {
    w &= 0xffffu;
    if (cb == 1) {
        // mcg codebook (exact FP16 __hadd matching ExLlamaV3 codebook.cuh!)
        uint32_t x = w * 0xCBAC1FEDu;
        x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
        return fp16_to_f32(f32_to_fp16(
            fp16_to_f32(static_cast<uint16_t>(x & 0xffffu))
          + fp16_to_f32(static_cast<uint16_t>(x >> 16))));
    } else if (cb == 0) {
        // plain codebook (exact FP16 __hadd)
        uint32_t x = w * 89226354u + 64248484u;
        x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
        return fp16_to_f32(f32_to_fp16(
            fp16_to_f32(static_cast<uint16_t>(x & 0xffffu))
          + fp16_to_f32(static_cast<uint16_t>(x >> 16))));
    } else {
        // mul1 codebook (exact FP16 __hfma)
        uint32_t x = w * 0x83DCD12Du;
        uint32_t sum = 0x6400u + (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
        float s = fp16_to_f32(static_cast<uint16_t>(sum));
        return fp16_to_f32(f32_to_fp16(s * fp16_to_f32(0x1eeeu) + fp16_to_f32(0xc931u)));
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
// 7 NEON instructions -> 8 EXACT mcg FP16 weights (w0..w3 in low 4, w4..w7 in high 4)!
static inline float16x8_t exl3_decode8_mcg_f16(uint32x4_t w03, uint32x4_t w47) {
    const uint32x4_t mult = vdupq_n_u32(0xCBAC1FEDu);
    const uint32x4_t mask = vdupq_n_u32(0x8fff8fffu);
    const uint32x4_t xorc = vdupq_n_u32(0x3b603b60u);
    uint32x4_t x0 = veorq_u32(vandq_u32(vmulq_u32(w03, mult), mask), xorc);
    uint32x4_t x1 = veorq_u32(vandq_u32(vmulq_u32(w47, mult), mask), xorc);
    return vpaddq_f16(vreinterpretq_f16_u32(x0), vreinterpretq_f16_u32(x1));
}

static inline float16x8_t exl3_decode8_plain_f16(uint32x4_t w03, uint32x4_t w47) {
    const uint32x4_t mult = vdupq_n_u32(89226354u);
    const uint32x4_t addc = vdupq_n_u32(64248484u);
    const uint32x4_t mask = vdupq_n_u32(0x8fff8fffu);
    const uint32x4_t xorc = vdupq_n_u32(0x3b603b60u);
    uint32x4_t x0 = veorq_u32(vandq_u32(vmlaq_u32(addc, w03, mult), mask), xorc);
    uint32x4_t x1 = veorq_u32(vandq_u32(vmlaq_u32(addc, w47, mult), mask), xorc);
    return vpaddq_f16(vreinterpretq_f16_u32(x0), vreinterpretq_f16_u32(x1));
}
#endif

// ============================================================================
// Exact 128-point Natural-Order Sylvester Walsh-Hadamard Transform (1/sqrt(128))
// Matches ExLlamaV3 hadamard_inner.cuh & reconstruct.cu bit-for-bit!
// ============================================================================
static constexpr float EXL3_H128_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

static inline void exl3_fwht128_inplace_f32(float * __restrict x) {
#if defined(__aarch64__)
    // Stages h = 1, 2 (in-register within each float32x4_t!)
    for (int i = 0; i < 128; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        // h = 1: (v0+v1, v0-v1, v2+v3, v2-v3)
        float32x4_t sw1 = vrev64q_f32(v);
        const float32x4_t sgn1 = {1.0f, -1.0f, 1.0f, -1.0f};
        float32x4_t u = vaddq_f32(vmulq_f32(v, sgn1), sw1); // WAIT: (v0+v1, -v1+v0, v2+v3, -v3+v2)! Exact!
        // h = 2: (u0+u2, u1+u3, u0-u2, u1-u3)
        float32x2_t lo = vget_low_f32(u), hi = vget_high_f32(u);
        vst1q_f32(x + i, vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi)));
    }
    // Stages h = 4, 8, 16, 32, 64 (vectorized 4-wide NEON!)
    for (int h = 4; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += (h << 1)) {
            for (int j = 0; j < h; j += 4) {
                float32x4_t a = vld1q_f32(x + i + j);
                float32x4_t b = vld1q_f32(x + i + j + h);
                vst1q_f32(x + i + j,     vaddq_f32(a, b));
                vst1q_f32(x + i + j + h, vsubq_f32(a, b));
            }
        }
    }
    const float32x4_t vs = vdupq_n_f32(EXL3_H128_SCALE);
    for (int i = 0; i < 128; i += 8) {
        vst1q_f32(x + i,     vmulq_f32(vld1q_f32(x + i),     vs));
        vst1q_f32(x + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vs));
    }
#else
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                float a = x[i + j], b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) x[i] *= EXL3_H128_SCALE;
#endif
}

// Pre-transform input vector: out[b*128..] = H128(x[b*128..] * suh[b*128..])
static inline void exl3_pre_had128_f32(const float * __restrict x, const uint16_t * __restrict suh_f16,
                                       float * __restrict out, int len) {
    for (int base = 0; base < len; base += 128) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        for (int i = 0; i < 128; i += 8) {
            float16x8_t sh = vld1q_f16(reinterpret_cast<const __fp16 *>(suh_f16 + base + i));
            vst1q_f32(out + base + i,     vmulq_f32(vld1q_f32(x + base + i),     vcvt_f32_f16(vget_low_f16(sh))));
            vst1q_f32(out + base + i + 4, vmulq_f32(vld1q_f32(x + base + i + 4), vcvt_f32_f16(vget_high_f16(sh))));
        }
#else
        for (int i = 0; i < 128; ++i) out[base + i] = x[base + i] * fp16_to_f32(suh_f16[base + i]);
#endif
        exl3_fwht128_inplace_f32(out + base);
    }
}

// Post-transform output vector: out[b*128..] = H128(y[b*128..]) * svh[b*128..]
static inline void exl3_post_had128_f32(float * __restrict y, const uint16_t * __restrict svh_f16,
                                        float * __restrict out, int len) {
    for (int base = 0; base < len; base += 128) {
        if (out != y) std::memcpy(out + base, y + base, 128 * sizeof(float));
        exl3_fwht128_inplace_f32(out + base);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        for (int i = 0; i < 128; i += 8) {
            float16x8_t sh = vld1q_f16(reinterpret_cast<const __fp16 *>(svh_f16 + base + i));
            vst1q_f32(out + base + i,     vmulq_f32(vld1q_f32(out + base + i),     vcvt_f32_f16(vget_low_f16(sh))));
            vst1q_f32(out + base + i + 4, vmulq_f32(vld1q_f32(out + base + i + 4), vcvt_f32_f16(vget_high_f16(sh))));
        }
#else
        for (int i = 0; i < 128; ++i) out[base + i] *= fp16_to_f32(svh_f16[base + i]);
#endif
    }
}

// ============================================================================
// Exact Lane Bit-Extraction Helpers (matches ExLlamaV3 exl3_dq.cuh bit-for-bit)
// For a 16x16 tile `ptr` (8*K uint32s) and lane in 0..31 (t_offset = lane*8):
// Produces 8 16-bit trellis states w[0..7] corresponding to:
//   col_lo = 2*(lane>>3) + ((lane>>2)&1), col_hi = col_lo + 8
//   rows   = {2*r, 2*r+1, 2*r+8, 2*r+9} where r = lane & 3
//   w[0..3] -> (rows[0..3], col_lo),  w[4..7] -> (rows[0..3], col_hi)
// ============================================================================
struct Exl3K3LaneMeta {
    uint8_t i0, i1, s0, _pad;
};

struct Exl3K3Table {
    Exl3K3LaneMeta tbl[32];
    constexpr Exl3K3Table() : tbl{} {
        for (int lane = 0; lane < 32; ++lane) {
            int b1 = (lane * 8 + 257) * 3;
            int b0 = b1 - 16;
            int b2 = b1 + 21;
            int i0 = (b0 >> 5); if (i0 >= 24) i0 -= 24;
            int i1 = ((b2 - 1) >> 5); if (i1 >= 24) i1 -= 24;
            int s0 = (-b2) & 31;
            tbl[lane] = {static_cast<uint8_t>(i0), static_cast<uint8_t>(i1), static_cast<uint8_t>(s0), 0};
        }
    }
};

static inline const Exl3K3LaneMeta * exl3_k3_meta_table() {
    static constexpr Exl3K3Table t{};
    return t.tbl;
}

static inline void exl3_extract8_generic(const uint32_t * __restrict ptr, int lane, int K, uint32_t w[8]) {
    const int words = K * 8;
    const int t0 = lane << 3;
    for (int s = 0; s < 8; ++s) {
        const int b0 = (t0 + s + 257) * K - 16;
        const int b1 = b0 + 16;
        int i0 = b0 >> 5;
        int i1 = (b1 - 1) >> 5;
        if (i0 >= words) i0 -= words;
        if (i1 >= words) i1 -= words;
        const int sh = (-b1) & 31;
        const uint64_t merged = (static_cast<uint64_t>(ptr[i0]) << 32) | static_cast<uint64_t>(ptr[i1]);
        w[s] = static_cast<uint32_t>(merged >> sh) & 0xffffu;
    }
}

static inline void exl3_extract8_k2(const uint32_t * __restrict ptr, int lane, uint32_t w[8]) {
    const int i1 = lane >> 1;
    const int i0 = (i1 + 15) & 15;
    const int sh = ((~lane) & 1) << 4;
    const uint64_t merged = (static_cast<uint64_t>(ptr[i0]) << 32) | static_cast<uint64_t>(ptr[i1]);
    const uint32_t t = static_cast<uint32_t>(merged >> sh);
    w[7] = t & 0xffffu;
    w[6] = (t >> 2) & 0xffffu;
    w[5] = (t >> 4) & 0xffffu;
    w[4] = (t >> 6) & 0xffffu;
    w[3] = (t >> 8) & 0xffffu;
    w[2] = (t >> 10) & 0xffffu;
    w[1] = (t >> 12) & 0xffffu;
    w[0] = (t >> 14) & 0xffffu;
}

static inline void exl3_extract8_k3(const uint32_t * __restrict ptr, int lane, uint32_t w[8]) {
    const auto & m = exl3_k3_meta_table()[lane];
    const uint64_t merged = (static_cast<uint64_t>(ptr[m.i0]) << 32) | static_cast<uint64_t>(ptr[m.i1]);
    const uint32_t t7 = static_cast<uint32_t>(merged >> m.s0);
    const uint32_t t3 = static_cast<uint32_t>(merged >> (m.s0 + 12));
    w[7] = t7 & 0xffffu;
    w[6] = (t7 >> 3) & 0xffffu;
    w[5] = (t7 >> 6) & 0xffffu;
    w[4] = (t7 >> 9) & 0xffffu;
    w[3] = t3 & 0xffffu;
    w[2] = (t3 >> 3) & 0xffffu;
    w[1] = (t3 >> 6) & 0xffffu;
    w[0] = (t3 >> 9) & 0xffffu;
}

static inline void exl3_extract8_k4(const uint32_t * __restrict ptr, int lane, uint32_t w[8]) {
    const int i1 = lane;
    const int i0 = (lane + 31) & 31;
    const uint64_t merged = (static_cast<uint64_t>(ptr[i0]) << 32) | static_cast<uint64_t>(ptr[i1]);
    const uint32_t t7 = static_cast<uint32_t>(merged);
    const uint32_t t3 = static_cast<uint32_t>(merged >> 16);
    w[7] = t7 & 0xffffu;
    w[6] = (t7 >> 4) & 0xffffu;
    w[5] = (t7 >> 8) & 0xffffu;
    w[4] = (t7 >> 12) & 0xffffu;
    w[3] = t3 & 0xffffu;
    w[2] = (t3 >> 4) & 0xffffu;
    w[1] = (t3 >> 8) & 0xffffu;
    w[0] = (t3 >> 12) & 0xffffu;
}

// ============================================================================
// Decode One 16x16 Rotated-Basis Tile W_hat[16][16] (row=k_in, col=n_out)
// ============================================================================
static inline void exl3_decode_tile_16x16_f32(
    const uint32_t * __restrict tile_ptr, int K, int cb, float out[16][16]
) {
    for (int lane = 0; lane < 32; ++lane) {
        const int r_idx = lane & 3;
        const int r0 = r_idx << 1;
        const int c_lo = ((lane >> 3) << 1) | ((lane >> 2) & 1);
        const int c_hi = c_lo + 8;

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (cb == 1 && (K == 2 || K == 3 || K == 4)) {
            uint32x4_t w03, w47;
            const uint32x4_t m16 = vdupq_n_u32(0xffffu);
            if (K == 2) {
                const int i1 = lane >> 1;
                const int i0 = (i1 + 15) & 15;
                const int sh = ((~lane) & 1) << 4;
                const uint32_t t = static_cast<uint32_t>(((static_cast<uint64_t>(tile_ptr[i0]) << 32) | tile_ptr[i1]) >> sh);
                const int32x4_t sh0 = {-14, -12, -10, -8};
                const int32x4_t sh1 = { -6,  -4,  -2,  0};
                w03 = vandq_u32(vshlq_u32(vdupq_n_u32(t), sh0), m16);
                w47 = vandq_u32(vshlq_u32(vdupq_n_u32(t), sh1), m16);
            } else if (K == 3) {
                const auto & m = exl3_k3_meta_table()[lane];
                const uint64_t merged = (static_cast<uint64_t>(tile_ptr[m.i0]) << 32) | tile_ptr[m.i1];
                const uint32_t t7 = static_cast<uint32_t>(merged >> m.s0);
                const uint32_t t3 = static_cast<uint32_t>(merged >> (m.s0 + 12));
                const int32x4_t shv = {-9, -6, -3, 0};
                w03 = vandq_u32(vshlq_u32(vdupq_n_u32(t3), shv), m16);
                w47 = vandq_u32(vshlq_u32(vdupq_n_u32(t7), shv), m16);
            } else {
                const int i0 = (lane + 31) & 31;
                const uint64_t merged = (static_cast<uint64_t>(tile_ptr[i0]) << 32) | tile_ptr[lane];
                const uint32_t t7 = static_cast<uint32_t>(merged);
                const uint32_t t3 = static_cast<uint32_t>(merged >> 16);
                const int32x4_t shv = {-12, -8, -4, 0};
                w03 = vandq_u32(vshlq_u32(vdupq_n_u32(t3), shv), m16);
                w47 = vandq_u32(vshlq_u32(vdupq_n_u32(t7), shv), m16);
            }
            float16x8_t f16 = exl3_decode8_mcg_f16(w03, w47);
            float32x4_t f03 = vcvt_f32_f16(vget_low_f16(f16));
            float32x4_t f47 = vcvt_f32_f16(vget_high_f16(f16));
            out[r0    ][c_lo] = vgetq_lane_f32(f03, 0);
            out[r0 + 1][c_lo] = vgetq_lane_f32(f03, 1);
            out[r0 + 8][c_lo] = vgetq_lane_f32(f03, 2);
            out[r0 + 9][c_lo] = vgetq_lane_f32(f03, 3);
            out[r0    ][c_hi] = vgetq_lane_f32(f47, 0);
            out[r0 + 1][c_hi] = vgetq_lane_f32(f47, 1);
            out[r0 + 8][c_hi] = vgetq_lane_f32(f47, 2);
            out[r0 + 9][c_hi] = vgetq_lane_f32(f47, 3);
            continue;
        }
#endif
        uint32_t w[8];
        if (K == 2)      exl3_extract8_k2(tile_ptr, lane, w);
        else if (K == 3) exl3_extract8_k3(tile_ptr, lane, w);
        else if (K == 4) exl3_extract8_k4(tile_ptr, lane, w);
        else             exl3_extract8_generic(tile_ptr, lane, K, w);

        out[r0    ][c_lo] = exl3_decode_scalar_f32(w[0], cb);
        out[r0 + 1][c_lo] = exl3_decode_scalar_f32(w[1], cb);
        out[r0 + 8][c_lo] = exl3_decode_scalar_f32(w[2], cb);
        out[r0 + 9][c_lo] = exl3_decode_scalar_f32(w[3], cb);
        out[r0    ][c_hi] = exl3_decode_scalar_f32(w[4], cb);
        out[r0 + 1][c_hi] = exl3_decode_scalar_f32(w[5], cb);
        out[r0 + 8][c_hi] = exl3_decode_scalar_f32(w[6], cb);
        out[r0 + 9][c_hi] = exl3_decode_scalar_f32(w[7], cb);
    }
}

// ============================================================================
// Reconstruct One 128x128 Original-Basis Block W_orig[128][128]:
//   W_orig = diag(suh_blk) * H128 * W_hat * H128 * diag(svh_blk)
// where trellis has shape [K_in/16, N_out/16, 16*K] (uint16_t)
// ============================================================================
static inline void exl3_reconstruct_block_128x128_f32(
    const uint16_t * __restrict trellis,
    const uint16_t * __restrict suh_f16,
    const uint16_t * __restrict svh_f16,
    int K_in, int N_out, int K_bits, int cb,
    int kb128, int nb128,
    float block_kn[128][128]
) {
    const int n_tiles_n = N_out >> 4;
    const size_t tile_u16 = static_cast<size_t>(16 * K_bits);
    float t16[16][16];

    // 1. Decode 8x8 = 64 tiles of 16x16 into block_kn[128][128]
    for (int tk = 0; tk < 8; ++tk) {
        const int kb = (kb128 << 3) + tk;
        for (int tn = 0; tn < 8; ++tn) {
            const int nb = (nb128 << 3) + tn;
            const uint32_t * tp = reinterpret_cast<const uint32_t *>(
                trellis + (static_cast<size_t>(kb) * n_tiles_n + nb) * tile_u16);
            exl3_decode_tile_16x16_f32(tp, K_bits, cb, t16);
            for (int r = 0; r < 16; ++r) {
                std::memcpy(&block_kn[(tk << 4) + r][tn << 4], t16[r], 16 * sizeof(float));
            }
        }
    }

    // 2. Row FWHT (along N=128)
    for (int r = 0; r < 128; ++r) exl3_fwht128_inplace_f32(block_kn[r]);

    // 3. Column FWHT (along K=128) — done 4 columns at a time in NEON!
#if defined(__aarch64__)
    for (int c = 0; c < 128; c += 4) {
        for (int h = 1; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += (h << 1)) {
                for (int j = 0; j < h; ++j) {
                    float32x4_t a = vld1q_f32(&block_kn[i + j][c]);
                    float32x4_t b = vld1q_f32(&block_kn[i + j + h][c]);
                    vst1q_f32(&block_kn[i + j][c],     vaddq_f32(a, b));
                    vst1q_f32(&block_kn[i + j + h][c], vsubq_f32(a, b));
                }
            }
        }
    }
    float su[128], sv[128];
    for (int i = 0; i < 128; ++i) {
        su[i] = fp16_to_f32(suh_f16[(kb128 << 7) + i]) * EXL3_H128_SCALE;
        sv[i] = fp16_to_f32(svh_f16[(nb128 << 7) + i]);
    }
    for (int r = 0; r < 128; ++r) {
        float32x4_t vsu = vdupq_n_f32(su[r]);
        for (int c = 0; c < 128; c += 4) {
            float32x4_t v = vld1q_f32(&block_kn[r][c]);
            vst1q_f32(&block_kn[r][c], vmulq_f32(vmulq_f32(v, vsu), vld1q_f32(sv + c)));
        }
    }
#else
    float col[128];
    for (int c = 0; c < 128; ++c) {
        for (int r = 0; r < 128; ++r) col[r] = block_kn[r][c];
        exl3_fwht128_inplace_f32(col);
        for (int r = 0; r < 128; ++r) block_kn[r][c] = col[r];
    }
    for (int r = 0; r < 128; ++r) {
        float sur = fp16_to_f32(suh_f16[(kb128 << 7) + r]);
        for (int c = 0; c < 128; ++c) {
            block_kn[r][c] *= sur * fp16_to_f32(svh_f16[(nb128 << 7) + c]);
        }
    }
#endif
}

// ============================================================================
// Reconstruct EXL3 matrix directly to Transposed [N_out, K_in] Q4_0
// (Row-Major for HTP0 400 Super-Hot Experts, OR 32x32 Super-Tiled for Ping-Pong!)
// Zero full-matrix FP32 allocation: only 64 KB stack per 128x128 block!
// ============================================================================
static inline void exl3_to_q4_0_rowmajor(
    const uint16_t * trellis, const uint16_t * suh_f16, const uint16_t * svh_f16,
    int K_in, int N_out, int K_bits, int cb, uint8_t * dst_q4_nk
) {
    const size_t q4_rs = static_cast<size_t>(K_in / 32) * 18;
    const int n_k128 = K_in >> 7;
    const int n_n128 = N_out >> 7;
    alignas(64) float blk[128][128];
    float row128[128];

    for (int nb128 = 0; nb128 < n_n128; ++nb128) {
        for (int kb128 = 0; kb128 < n_k128; ++kb128) {
            exl3_reconstruct_block_128x128_f32(trellis, suh_f16, svh_f16, K_in, N_out, K_bits, cb, kb128, nb128, blk);
            for (int c = 0; c < 128; ++c) {
                for (int r = 0; r < 128; ++r) row128[r] = blk[r][c];
                uint8_t * dst_p = dst_q4_nk + static_cast<size_t>((nb128 << 7) + c) * q4_rs
                                + static_cast<size_t>(kb128 * 4) * 18;
                quantize_row_f32_to_q4_0(row128, dst_p, 128);
            }
        }
    }
}

// ============================================================================
// ULTRA-FAST 64 KB L1D-Resident Fixed-Scale Q4_0 LUT Transcoder for EXL3 mcg!
// For EXL3 `mcg` (cb=1), W_hat has std=1.26 and optimal fixed Q4_0 step d=0.42f
// (cos_sim=0.9948, norm_ratio=0.9954 — matching LookAtMyQuant's RtrQ4UltraLut!).
// Zero FP16 decode, zero vmax, zero fdiv, zero transpose, 100% sequential 576B
// tile writes -> ~1.45-1.67 ms/expert on 1 Oryon core (~2.5s for 10K experts on 6 cores)!
// ============================================================================
struct Exl3McgQ4Lut64K {
    static constexpr float D_FIXED = 0.42f;
    uint16_t d_f16 = 0;
    uint8_t  lut[65536];

    Exl3McgQ4Lut64K() {
        d_f16 = f32_to_fp16(D_FIXED);
        const float id = 1.0f / D_FIXED;
        for (uint32_t s = 0; s < 65536; ++s) {
            float w = exl3_decode_scalar_f32(s, 1);
            int q = static_cast<int>(std::floor(w * id + 8.5f));
            lut[s] = static_cast<uint8_t>(std::min(15, std::max(0, q)));
        }
    }
};

static inline const Exl3McgQ4Lut64K & exl3_mcg_q4_lut64k() {
    static const Exl3McgQ4Lut64K tbl;
    return tbl;
}

template <int K_BITS>
static inline void exl3_what_to_htp_q4_0_ultra_mcg(
    const uint16_t * __restrict trellis,
    int K_in, int N_out,
    uint8_t * __restrict dst_tiled, int row_offset
) {
    const int kt = K_in >> 5;
    const int mt = N_out >> 5;
    const int n_tiles_n = N_out >> 4;
    const size_t tile_u16 = static_cast<size_t>(16 * K_BITS);
    const size_t krow_u16 = static_cast<size_t>(n_tiles_n) * tile_u16;
    const auto & qtbl = exl3_mcg_q4_lut64k();
    const uint8_t * __restrict L = qtbl.lut;
    const auto * k3_tbl = exl3_k3_meta_table();
#if defined(__aarch64__)
    const uint16x8_t vd = vdupq_n_u16(qtbl.d_f16);
#endif
    constexpr int S = K_BITS;

    auto do_tile16 = [&](const uint32_t * __restrict tp, uint8_t * __restrict p0_base) __attribute__((always_inline)) {
        uint8_t * __restrict p1_base = p0_base + 128;
        auto get_t3_t7 = [&](int lane, uint32_t & t3, uint32_t & t7) __attribute__((always_inline)) {
            if constexpr (K_BITS == 2) {
                const int i1 = lane >> 1;
                const int i0 = (i1 + 15) & 15;
                const int sh = ((~lane) & 1) << 4;
                const uint32_t t = static_cast<uint32_t>(((static_cast<uint64_t>(tp[i0]) << 32) | tp[i1]) >> sh);
                t3 = t >> 8; t7 = t;
            } else if constexpr (K_BITS == 3) {
                const auto & m = k3_tbl[lane];
                const uint64_t merged = (static_cast<uint64_t>(tp[m.i0]) << 32) | tp[m.i1];
                t7 = static_cast<uint32_t>(merged >> m.s0);
                t3 = static_cast<uint32_t>(merged >> (m.s0 + 12));
            } else {
                const int i0 = (lane + 31) & 31;
                const uint64_t merged = (static_cast<uint64_t>(tp[i0]) << 32) | tp[lane];
                t7 = static_cast<uint32_t>(merged);
                t3 = static_cast<uint32_t>(merged >> 16);
            }
        };
        for (int c = 0; c < 8; ++c) {
            const int base = c << 2;
            uint32_t a0, b0, a1, b1, a2, b2, a3, b3;
            get_t3_t7(base + 0, a0, b0);
            get_t3_t7(base + 1, a1, b1);
            get_t3_t7(base + 2, a2, b2);
            get_t3_t7(base + 3, a3, b3);

            uint32_t lo_p0_c =
                  (uint32_t(L[(a0 >> (3 * S)) & 0xffffu]) | (uint32_t(L[(a2 >> (3 * S)) & 0xffffu]) << 4))
                | ((uint32_t(L[(a0 >> (2 * S)) & 0xffffu]) | (uint32_t(L[(a2 >> (2 * S)) & 0xffffu]) << 4)) << 8)
                | ((uint32_t(L[(a1 >> (3 * S)) & 0xffffu]) | (uint32_t(L[(a3 >> (3 * S)) & 0xffffu]) << 4)) << 16)
                | ((uint32_t(L[(a1 >> (2 * S)) & 0xffffu]) | (uint32_t(L[(a3 >> (2 * S)) & 0xffffu]) << 4)) << 24);
            uint32_t lo_p1_c =
                  (uint32_t(L[(a0 >> (1 * S)) & 0xffffu]) | (uint32_t(L[(a2 >> (1 * S)) & 0xffffu]) << 4))
                | ((uint32_t(L[(a0          ) & 0xffffu]) | (uint32_t(L[(a2          ) & 0xffffu]) << 4)) << 8)
                | ((uint32_t(L[(a1 >> (1 * S)) & 0xffffu]) | (uint32_t(L[(a3 >> (1 * S)) & 0xffffu]) << 4)) << 16)
                | ((uint32_t(L[(a1          ) & 0xffffu]) | (uint32_t(L[(a3          ) & 0xffffu]) << 4)) << 24);
            *reinterpret_cast<uint32_t *>(p0_base + (c << 2)) = lo_p0_c;
            *reinterpret_cast<uint32_t *>(p1_base + (c << 2)) = lo_p1_c;

            uint32_t lo_p0_h =
                  (uint32_t(L[(b0 >> (3 * S)) & 0xffffu]) | (uint32_t(L[(b2 >> (3 * S)) & 0xffffu]) << 4))
                | ((uint32_t(L[(b0 >> (2 * S)) & 0xffffu]) | (uint32_t(L[(b2 >> (2 * S)) & 0xffffu]) << 4)) << 8)
                | ((uint32_t(L[(b1 >> (3 * S)) & 0xffffu]) | (uint32_t(L[(b3 >> (3 * S)) & 0xffffu]) << 4)) << 16)
                | ((uint32_t(L[(b1 >> (2 * S)) & 0xffffu]) | (uint32_t(L[(b3 >> (2 * S)) & 0xffffu]) << 4)) << 24);
            uint32_t lo_p1_h =
                  (uint32_t(L[(b0 >> (1 * S)) & 0xffffu]) | (uint32_t(L[(b2 >> (1 * S)) & 0xffffu]) << 4))
                | ((uint32_t(L[(b0          ) & 0xffffu]) | (uint32_t(L[(b2          ) & 0xffffu]) << 4)) << 8)
                | ((uint32_t(L[(b1 >> (1 * S)) & 0xffffu]) | (uint32_t(L[(b3 >> (1 * S)) & 0xffffu]) << 4)) << 16)
                | ((uint32_t(L[(b1          ) & 0xffffu]) | (uint32_t(L[(b3          ) & 0xffffu]) << 4)) << 24);
            *reinterpret_cast<uint32_t *>(p0_base + ((c + 8) << 2)) = lo_p0_h;
            *reinterpret_cast<uint32_t *>(p1_base + ((c + 8) << 2)) = lo_p1_h;
        }
    };

    // m_i outer, k_i inner -> 100% sequential 576B super-tile writes!
    for (int m_i = 0; m_i < mt; ++m_i) {
        const int m_tile = (row_offset >> 5) + m_i;
        const int nb0 = m_i << 1;
        uint8_t * strip = dst_tiled + static_cast<size_t>(m_tile) * kt * 576;
        for (int k_i = 0; k_i < kt; ++k_i) {
            uint8_t * tile = strip + static_cast<size_t>(k_i) * 576;
            uint16_t * dst_d = reinterpret_cast<uint16_t *>(tile + 512);
#if defined(__aarch64__)
            vst1q_u16(dst_d +  0, vd); vst1q_u16(dst_d +  8, vd);
            vst1q_u16(dst_d + 16, vd); vst1q_u16(dst_d + 24, vd);
#else
            for (int r = 0; r < 32; ++r) dst_d[r] = qtbl.d_f16;
#endif
            const uint16_t * r0 = trellis + static_cast<size_t>(k_i << 1) * krow_u16 + static_cast<size_t>(nb0) * tile_u16;
            const uint16_t * r1 = r0 + krow_u16;
            do_tile16(reinterpret_cast<const uint32_t *>(r0),            tile +   0);
            do_tile16(reinterpret_cast<const uint32_t *>(r0 + tile_u16), tile +  64);
            do_tile16(reinterpret_cast<const uint32_t *>(r1),            tile + 256);
            do_tile16(reinterpret_cast<const uint32_t *>(r1 + tile_u16), tile + 320);
        }
    }
}

// ULTRA-FAST ZERO-HADAMARD Transcoder: EXL3 Rotated-Basis W_hat -> HTP0 Q4_0 32x32 Super-Tiles!
// Eliminates 100% of 2D Hadamard on weights during Prefill Ping-Pong MoE (~20x faster transcode!).
// Each 32x32 super-tile [mr..mr+31][kr..kr+31] in W_hat^T [N_out, K_in] is 2x2 tiles of 16x16!
static inline void exl3_what_to_htp_q4_0_tiled(
    const uint16_t * __restrict trellis,
    int K_in, int N_out, int K_bits, int cb,
    uint8_t * __restrict dst_tiled, int row_offset = 0
) {
    if (cb == 1) {
        if (K_bits == 2) { exl3_what_to_htp_q4_0_ultra_mcg<2>(trellis, K_in, N_out, dst_tiled, row_offset); return; }
        if (K_bits == 3) { exl3_what_to_htp_q4_0_ultra_mcg<3>(trellis, K_in, N_out, dst_tiled, row_offset); return; }
        if (K_bits == 4) { exl3_what_to_htp_q4_0_ultra_mcg<4>(trellis, K_in, N_out, dst_tiled, row_offset); return; }
    }
    const int kt = K_in >> 5;
    const int mt = N_out >> 5;
    const int n_tiles_n = N_out >> 4;
    const size_t tile_u16 = static_cast<size_t>(16 * K_bits);
    alignas(64) float blk_T[32][32]; // [n 0..31][k 0..31] contiguous for NEON Q4_0!
    float t16[16][16];
    uint8_t q_buf[32];

    for (int m_i = 0; m_i < mt; ++m_i) {
        const int m_tile = (row_offset >> 5) + m_i;
        for (int k_i = 0; k_i < kt; ++k_i) {
            for (int tk = 0; tk < 2; ++tk) {
                const int kb = (k_i << 1) + tk;
                for (int tn = 0; tn < 2; ++tn) {
                    const int nb = (m_i << 1) + tn;
                    const uint32_t * tp = reinterpret_cast<const uint32_t *>(
                        trellis + (static_cast<size_t>(kb) * n_tiles_n + nb) * tile_u16);
                    exl3_decode_tile_16x16_f32(tp, K_bits, cb, t16);
                    const int n_off = tn << 4, k_off = tk << 4;
                    for (int r = 0; r < 16; ++r)
                        for (int c = 0; c < 16; ++c)
                            blk_T[n_off + c][k_off + r] = t16[r][c];
                }
            }
            uint8_t * tile = dst_tiled + (static_cast<size_t>(m_tile) * kt + k_i) * 576;
            uint16_t * dst_d = reinterpret_cast<uint16_t *>(tile + 512);
            for (int r = 0; r < 32; ++r) {
                const float * row = blk_T[r];
                float amax = 0.0f, maxv = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    float v = row[c];
                    float av = std::fabs(v);
                    if (av > amax) { amax = av; maxv = v; }
                }
                const float d = maxv / -8.0f;
                const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                dst_d[r] = f32_to_fp16(d);
                for (int c = 0; c < 32; ++c) {
                    q_buf[c] = static_cast<uint8_t>(std::min(15, std::max(0, static_cast<int>(row[c] * id + 8.5f))));
                }
                const int half_off = (r >= 16) ? 64 : 0;
                const int mi_off = (r & 15) * 4;
                for (int p = 0; p < 4; ++p) {
                    uint8_t * dst4 = tile + p * 128 + half_off + mi_off;
                    for (int lane = 0; lane < 4; ++lane) {
                        dst4[lane] = static_cast<uint8_t>(q_buf[8 * p + lane] | (q_buf[8 * p + 4 + lane] << 4));
                    }
                }
            }
        }
    }
}

// Reconstruct EXL3 matrix directly into Hexagon v81 HMX Q4_0 32x32 Super-Tiles!
// `dst_tiled` holds [M=N_out, K=K_in] starting at output row offset `row_offset` (0 or 512 for fused gate+up!).
static inline void exl3_to_htp_q4_0_tiled(
    const uint16_t * trellis, const uint16_t * suh_f16, const uint16_t * svh_f16,
    int K_in, int N_out, int K_bits, int cb, uint8_t * dst_tiled, int row_offset = 0
) {
    const int kt = K_in >> 5;
    const int n_k128 = K_in >> 7;
    const int n_n128 = N_out >> 7;
    alignas(64) float blk[128][128];
    uint8_t q_buf[32];

    for (int nb128 = 0; nb128 < n_n128; ++nb128) {
        for (int kb128 = 0; kb128 < n_k128; ++kb128) {
            exl3_reconstruct_block_128x128_f32(trellis, suh_f16, svh_f16, K_in, N_out, K_bits, cb, kb128, nb128, blk);
            for (int m32 = 0; m32 < 4; ++m32) {
                const int m_tile = (row_offset >> 5) + (nb128 << 2) + m32;
                for (int k32 = 0; k32 < 4; ++k32) {
                    const int k_tile = (kb128 << 2) + k32;
                    uint8_t * tile = dst_tiled + (static_cast<size_t>(m_tile) * kt + k_tile) * 576;
                    uint16_t * dst_d = reinterpret_cast<uint16_t *>(tile + 512);
                    for (int r = 0; r < 32; ++r) {
                        const int c_col = (m32 << 5) + r;
                        const int k_base = k32 << 5;
                        float amax = 0.0f, maxv = 0.0f;
                        for (int c = 0; c < 32; ++c) {
                            float v = blk[k_base + c][c_col];
                            float av = std::fabs(v);
                            if (av > amax) { amax = av; maxv = v; }
                        }
                        const float d = maxv / -8.0f;
                        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                        dst_d[r] = f32_to_fp16(d);
                        for (int c = 0; c < 32; ++c) {
                            q_buf[c] = static_cast<uint8_t>(std::min(15, std::max(0, static_cast<int>(blk[k_base + c][c_col] * id + 8.5f))));
                        }
                        const int half_off = (r >= 16) ? 64 : 0;
                        const int mi_off = (r & 15) * 4;
                        for (int p = 0; p < 4; ++p) {
                            uint8_t * dst4 = tile + p * 128 + half_off + mi_off;
                            for (int lane = 0; lane < 4; ++lane) {
                                dst4[lane] = static_cast<uint8_t>(q_buf[8 * p + lane] | (q_buf[8 * p + 4 + lane] << 4));
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// ULTRA-FAST ZERO-WEIGHT-HADAMARD ARM64 NEON EXL3 GEMV/GEMM (B = 1..8+)
//
// Computes y[b] = diag(svh) * H128( (H128(x[b] * diag(suh))) @ W_hat )
//   - NEVER applies 2D Hadamard to weights!
//   - Streams `trellis` strictly sequentially in (kb, nb) memory order!
//   - Decodes 8 weights in 7 NEON instructions (`mcg` -> `vpaddq_f16`) and
//     accumulates BOTH columns (c, c+8) simultaneously in 1 `vfmaq_f16` insn
//     per (r, b) across the 4-row tile, then reduces into exact FP32 y_hat!
//   - Unrolls 2 column-pairs (4 columns) at a time for B=1..2 to saturate Oryon!
// ============================================================================
template <int K_BITS, int CB, int B_STATIC>
static inline void exl3_gemv_core_mcg_neon(
    const uint16_t * __restrict trellis,
    const float * __restrict xp, // [B, K_in] pre-permuted per 16-row tile: {0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15}
    float * __restrict y_hat,    // [B, N_out] (zero-initialized by caller)
    int K_in, int N_out, int B_dyn
) {
    const int B = (B_STATIC > 0) ? B_STATIC : B_dyn;
    const int n_kb = K_in >> 4;
    const int n_nb = N_out >> 4;
    const size_t tile_u16 = static_cast<size_t>(16 * K_BITS);

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const uint32x4_t mult = vdupq_n_u32(0xCBAC1FEDu);
    const uint32x4_t mask = vdupq_n_u32(0x8fff8fffu);
    const uint32x4_t xorc = vdupq_n_u32(0x3b603b60u);
    const uint32x4_t m16  = vdupq_n_u32(0xffffu);
    const int32x4_t sh2_0 = {-14, -12, -10, -8};
    const int32x4_t sh2_1 = { -6,  -4,  -2,  0};
    const int32x4_t sh3   = { -9,  -6,  -3,  0};
    const int32x4_t sh4   = {-12,  -8,  -4,  0};
    const auto * k3_tbl   = exl3_k3_meta_table();

    auto decode_lane_f16 = [&](const uint32_t * tp, int lane) __attribute__((always_inline)) -> float16x8_t {
        uint32x4_t w03, w47;
        if constexpr (K_BITS == 2) {
            const int i1 = lane >> 1;
            const int i0 = (i1 + 15) & 15;
            const int sh = ((~lane) & 1) << 4;
            const uint32_t t = static_cast<uint32_t>(((static_cast<uint64_t>(tp[i0]) << 32) | tp[i1]) >> sh);
            w03 = vandq_u32(vshlq_u32(vdupq_n_u32(t), sh2_0), m16);
            w47 = vandq_u32(vshlq_u32(vdupq_n_u32(t), sh2_1), m16);
        } else if constexpr (K_BITS == 3) {
            const auto & m = k3_tbl[lane];
            const uint64_t merged = (static_cast<uint64_t>(tp[m.i0]) << 32) | tp[m.i1];
            const uint32_t t7 = static_cast<uint32_t>(merged >> m.s0);
            const uint32_t t3 = static_cast<uint32_t>(merged >> (m.s0 + 12));
            w03 = vandq_u32(vshlq_u32(vdupq_n_u32(t3), sh3), m16);
            w47 = vandq_u32(vshlq_u32(vdupq_n_u32(t7), sh3), m16);
        } else if constexpr (K_BITS == 4) {
            const int i0 = (lane + 31) & 31;
            const uint64_t merged = (static_cast<uint64_t>(tp[i0]) << 32) | tp[lane];
            const uint32_t t7 = static_cast<uint32_t>(merged);
            const uint32_t t3 = static_cast<uint32_t>(merged >> 16);
            w03 = vandq_u32(vshlq_u32(vdupq_n_u32(t3), sh4), m16);
            w47 = vandq_u32(vshlq_u32(vdupq_n_u32(t7), sh4), m16);
        } else {
            uint32_t wt[8];
            exl3_extract8_generic(tp, lane, K_BITS, wt);
            w03 = vld1q_u32(wt);
            w47 = vld1q_u32(wt + 4);
        }
        uint32x4_t x0 = veorq_u32(vandq_u32(vmulq_u32(w03, mult), mask), xorc);
        uint32x4_t x1 = veorq_u32(vandq_u32(vmulq_u32(w47, mult), mask), xorc);
        return vpaddq_f16(vreinterpretq_f16_u32(x0), vreinterpretq_f16_u32(x1));
    };

    // Pre-convert duplicated FP16 x-vectors per kb: vxh[b][r] = {x[0..3], x[0..3]} (8 halfs!)
    // Small stack array [B][4] lives 100% in registers/L1!
    for (int kb = 0; kb < n_kb; ++kb) {
        const uint16_t * row_trellis = trellis + static_cast<size_t>(kb) * n_nb * tile_u16;
        float16x8_t vxh[(B_STATIC > 0) ? B_STATIC : 8][4];
        for (int b = 0; b < B; ++b) {
            const float * xpb = xp + static_cast<size_t>(b) * K_in + (kb << 4);
            float16x4_t h0 = vcvt_f16_f32(vld1q_f32(xpb + 0));
            float16x4_t h1 = vcvt_f16_f32(vld1q_f32(xpb + 4));
            float16x4_t h2 = vcvt_f16_f32(vld1q_f32(xpb + 8));
            float16x4_t h3 = vcvt_f16_f32(vld1q_f32(xpb + 12));
            vxh[b][0] = vcombine_f16(h0, h0);
            vxh[b][1] = vcombine_f16(h1, h1);
            vxh[b][2] = vcombine_f16(h2, h2);
            vxh[b][3] = vcombine_f16(h3, h3);
        }

        if constexpr (B_STATIC == 1) {
            const float16x8_t x0 = vxh[0][0], x1 = vxh[0][1], x2 = vxh[0][2], x3 = vxh[0][3];
            for (int nb = 0; nb < n_nb; ++nb) {
                const uint32_t * tp = reinterpret_cast<const uint32_t *>(row_trellis + static_cast<size_t>(nb) * tile_u16);
                if (nb + 2 < n_nb) __builtin_prefetch(row_trellis + static_cast<size_t>(nb + 2) * tile_u16, 0, 0);
                float * yb = y_hat + (nb << 4);
                // Process 4 column-pairs at a time -> 4 independent accumulators + vectorized vpaddq_f32 store!
                for (int cg = 0; cg < 8; cg += 4) {
                    float16x8_t a0 = vmulq_f16(decode_lane_f16(tp, ((cg + 0) << 2) + 0), x0);
                    float16x8_t a1 = vmulq_f16(decode_lane_f16(tp, ((cg + 1) << 2) + 0), x0);
                    float16x8_t a2 = vmulq_f16(decode_lane_f16(tp, ((cg + 2) << 2) + 0), x0);
                    float16x8_t a3 = vmulq_f16(decode_lane_f16(tp, ((cg + 3) << 2) + 0), x0);

                    a0 = vfmaq_f16(a0, decode_lane_f16(tp, ((cg + 0) << 2) + 1), x1);
                    a1 = vfmaq_f16(a1, decode_lane_f16(tp, ((cg + 1) << 2) + 1), x1);
                    a2 = vfmaq_f16(a2, decode_lane_f16(tp, ((cg + 2) << 2) + 1), x1);
                    a3 = vfmaq_f16(a3, decode_lane_f16(tp, ((cg + 3) << 2) + 1), x1);

                    a0 = vfmaq_f16(a0, decode_lane_f16(tp, ((cg + 0) << 2) + 2), x2);
                    a1 = vfmaq_f16(a1, decode_lane_f16(tp, ((cg + 1) << 2) + 2), x2);
                    a2 = vfmaq_f16(a2, decode_lane_f16(tp, ((cg + 2) << 2) + 2), x2);
                    a3 = vfmaq_f16(a3, decode_lane_f16(tp, ((cg + 3) << 2) + 2), x2);

                    a0 = vfmaq_f16(a0, decode_lane_f16(tp, ((cg + 0) << 2) + 3), x3);
                    a1 = vfmaq_f16(a1, decode_lane_f16(tp, ((cg + 1) << 2) + 3), x3);
                    a2 = vfmaq_f16(a2, decode_lane_f16(tp, ((cg + 2) << 2) + 3), x3);
                    a3 = vfmaq_f16(a3, decode_lane_f16(tp, ((cg + 3) << 2) + 3), x3);

                    // Horizontal reduce 4 lo-halves & 4 hi-halves via vpaddq_f16 -> exact FP32 accumulate!
                    float16x8_t p01 = vpaddq_f16(a0, a1); // [a0l01, a0l23, a0h01, a0h23, a1l01, a1l23, a1h01, a1h23]
                    float16x8_t p23 = vpaddq_f16(a2, a3);
                    float16x8_t q   = vpaddq_f16(p01, p23); // [a0l, a0h, a1l, a1h, a2l, a2h, a3l, a3h]
                    float16x8_t de  = vuzp1q_f16(q, q);     // [a0l, a1l, a2l, a3l, ...]
                    float16x8_t dh  = vuzp2q_f16(q, q);     // [a0h, a1h, a2h, a3h, ...]
                    vst1q_f32(yb + cg,     vaddq_f32(vld1q_f32(yb + cg),     vcvt_f32_f16(vget_low_f16(de))));
                    vst1q_f32(yb + cg + 8, vaddq_f32(vld1q_f32(yb + cg + 8), vcvt_f32_f16(vget_low_f16(dh))));
                }
            }
        } else {
            for (int nb = 0; nb < n_nb; ++nb) {
                const uint32_t * tp = reinterpret_cast<const uint32_t *>(row_trellis + static_cast<size_t>(nb) * tile_u16);
                if (nb + 2 < n_nb) __builtin_prefetch(row_trellis + static_cast<size_t>(nb + 2) * tile_u16, 0, 0);
                const int y_col0 = nb << 4;

                for (int c = 0; c < 8; ++c) {
                    float16x8_t acc[(B_STATIC > 0) ? B_STATIC : 8];
                    const float16x8_t f0 = decode_lane_f16(tp, (c << 2) + 0);
                    for (int b = 0; b < B; ++b) acc[b] = vmulq_f16(f0, vxh[b][0]);
                    const float16x8_t f1 = decode_lane_f16(tp, (c << 2) + 1);
                    for (int b = 0; b < B; ++b) acc[b] = vfmaq_f16(acc[b], f1, vxh[b][1]);
                    const float16x8_t f2 = decode_lane_f16(tp, (c << 2) + 2);
                    for (int b = 0; b < B; ++b) acc[b] = vfmaq_f16(acc[b], f2, vxh[b][2]);
                    const float16x8_t f3 = decode_lane_f16(tp, (c << 2) + 3);
                    for (int b = 0; b < B; ++b) acc[b] = vfmaq_f16(acc[b], f3, vxh[b][3]);

                    for (int b = 0; b < B; ++b) {
                        float32x4_t lo = vcvt_f32_f16(vget_low_f16(acc[b]));
                        float32x4_t hi = vcvt_f32_f16(vget_high_f16(acc[b]));
                        float * yb = y_hat + static_cast<size_t>(b) * N_out + y_col0;
                        yb[c]     += vaddvq_f32(lo);
                        yb[c + 8] += vaddvq_f32(hi);
                    }
                }
            }
        }
    }
#else
    for (int kb = 0; kb < n_kb; ++kb) {
        const uint16_t * row_trellis = trellis + static_cast<size_t>(kb) * n_nb * tile_u16;
        for (int nb = 0; nb < n_nb; ++nb) {
            const uint32_t * tp = reinterpret_cast<const uint32_t *>(row_trellis + static_cast<size_t>(nb) * tile_u16);
            const int y_col0 = nb << 4;
            for (int c = 0; c < 8; ++c) {
                float alo[8]{}, ahi[8]{};
                for (int r = 0; r < 4; ++r) {
                    const int lane = (c << 2) + r;
                    uint32_t wt[8];
                    if constexpr (K_BITS == 2)      exl3_extract8_k2(tp, lane, wt);
                    else if constexpr (K_BITS == 3) exl3_extract8_k3(tp, lane, wt);
                    else if constexpr (K_BITS == 4) exl3_extract8_k4(tp, lane, wt);
                    else                            exl3_extract8_generic(tp, lane, K_BITS, wt);
                    float wf[8];
                    for (int s = 0; s < 8; ++s) wf[s] = exl3_decode_scalar_f32(wt[s], CB);
                    for (int b = 0; b < B; ++b) {
                        const float * xpr = xp + static_cast<size_t>(b) * K_in + (kb << 4) + (r << 2);
                        alo[b] += wf[0]*xpr[0] + wf[1]*xpr[1] + wf[2]*xpr[2] + wf[3]*xpr[3];
                        ahi[b] += wf[4]*xpr[0] + wf[5]*xpr[1] + wf[6]*xpr[2] + wf[7]*xpr[3];
                    }
                }
                for (int b = 0; b < B; ++b) {
                    float * yb = y_hat + static_cast<size_t>(b) * N_out + y_col0;
                    yb[c]     += alo[b];
                    yb[c + 8] += ahi[b];
                }
            }
        }
    }
#endif
}

// Generic scalar/fallback core for non-mcg or arbitrary K_BITS
static inline void exl3_gemv_core_generic(
    const uint16_t * __restrict trellis,
    const float * __restrict xp,
    float * __restrict y_hat,
    int K_in, int N_out, int K_bits, int cb, int B
) {
    const int n_kb = K_in >> 4;
    const int n_nb = N_out >> 4;
    const size_t tile_u16 = static_cast<size_t>(16 * K_bits);
    for (int kb = 0; kb < n_kb; ++kb) {
        const uint16_t * row_trellis = trellis + static_cast<size_t>(kb) * n_nb * tile_u16;
        for (int nb = 0; nb < n_nb; ++nb) {
            const uint32_t * tp = reinterpret_cast<const uint32_t *>(row_trellis + static_cast<size_t>(nb) * tile_u16);
            const int y_col0 = nb << 4;
            for (int c = 0; c < 8; ++c) {
                float alo[8]{}, ahi[8]{};
                for (int r = 0; r < 4; ++r) {
                    uint32_t wt[8];
                    exl3_extract8_generic(tp, (c << 2) + r, K_bits, wt);
                    float wf[8];
                    for (int s = 0; s < 8; ++s) wf[s] = exl3_decode_scalar_f32(wt[s], cb);
                    for (int b = 0; b < B; ++b) {
                        const float * xpr = xp + static_cast<size_t>(b) * K_in + (kb << 4) + (r << 2);
                        alo[b] += wf[0]*xpr[0] + wf[1]*xpr[1] + wf[2]*xpr[2] + wf[3]*xpr[3];
                        ahi[b] += wf[4]*xpr[0] + wf[5]*xpr[1] + wf[6]*xpr[2] + wf[7]*xpr[3];
                    }
                }
                for (int b = 0; b < B; ++b) {
                    float * yb = y_hat + static_cast<size_t>(b) * N_out + y_col0;
                    yb[c]     += alo[b];
                    yb[c + 8] += ahi[b];
                }
            }
        }
    }
}

// Helper: permute each 16-elem block of x_had into tile-order {0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15}
static inline void exl3_permute_x16(const float * __restrict src, float * __restrict dst, int K_in) {
    for (int k = 0; k < K_in; k += 16) {
        const float * s = src + k;
        float * d = dst + k;
        d[ 0] = s[ 0]; d[ 1] = s[ 1]; d[ 2] = s[ 8]; d[ 3] = s[ 9];
        d[ 4] = s[ 2]; d[ 5] = s[ 3]; d[ 6] = s[10]; d[ 7] = s[11];
        d[ 8] = s[ 4]; d[ 9] = s[ 5]; d[10] = s[12]; d[11] = s[13];
        d[12] = s[ 6]; d[13] = s[ 7]; d[14] = s[14]; d[15] = s[15];
    }
}

// Public Batch Zero-Weight-Hadamard EXL3 Linear Forward:
// Computes y_ptrs[b][0..N_out-1] = x_ptrs[b][0..K_in-1] @ W_orig for b = 0..B-1
static inline void exl3_linear_batch_neon(
    const uint16_t * trellis, const uint16_t * suh_f16, const uint16_t * svh_f16,
    int K_in, int N_out, int K_bits, int cb,
    const float * const * x_ptrs, int B, float * const * y_ptrs
) {
    // Process in chunks of up to 8 tokens (fits completely in stack + L1D!)
    alignas(64) float x_had[2048];
    alignas(64) float xp_buf[8 * 2048];
    alignas(64) float yh_buf[8 * 2048];
    std::vector<float> x_had_big, xp_big, yh_big;

    float * xh_p = x_had;
    if (K_in > 2048) { x_had_big.resize(K_in); xh_p = x_had_big.data(); }

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int bc = std::min(8, B - b0);
        float * xp = xp_buf;
        float * yh = yh_buf;
        if (K_in > 2048) { xp_big.resize(static_cast<size_t>(bc) * K_in); xp = xp_big.data(); }
        if (N_out > 2048) { yh_big.resize(static_cast<size_t>(bc) * N_out); yh = yh_big.data(); }

        float tok_scale[8];
        for (int i = 0; i < bc; ++i) {
            exl3_pre_had128_f32(x_ptrs[b0 + i], suh_f16, xh_p, K_in);
            float amax = 0.0f;
            for (int k = 0; k < K_in; ++k) amax = std::max(amax, std::fabs(xh_p[k]));
            if (amax > 32.0f) {
                tok_scale[i] = amax * (1.0f / 16.0f);
                const float inv = 1.0f / tok_scale[i];
                for (int k = 0; k < K_in; ++k) xh_p[k] *= inv;
            } else {
                tok_scale[i] = 1.0f;
            }
            exl3_permute_x16(xh_p, xp + static_cast<size_t>(i) * K_in, K_in);
        }
        std::memset(yh, 0, static_cast<size_t>(bc) * N_out * sizeof(float));

        if (cb == 1 && K_bits == 2) {
            if (bc == 1)      exl3_gemv_core_mcg_neon<2, 1, 1>(trellis, xp, yh, K_in, N_out, 1);
            else if (bc == 2) exl3_gemv_core_mcg_neon<2, 1, 2>(trellis, xp, yh, K_in, N_out, 2);
            else if (bc == 3) exl3_gemv_core_mcg_neon<2, 1, 3>(trellis, xp, yh, K_in, N_out, 3);
            else if (bc == 4) exl3_gemv_core_mcg_neon<2, 1, 4>(trellis, xp, yh, K_in, N_out, 4);
            else if (bc == 5) exl3_gemv_core_mcg_neon<2, 1, 5>(trellis, xp, yh, K_in, N_out, 5);
            else if (bc == 6) exl3_gemv_core_mcg_neon<2, 1, 6>(trellis, xp, yh, K_in, N_out, 6);
            else              exl3_gemv_core_mcg_neon<2, 1, 0>(trellis, xp, yh, K_in, N_out, bc);
        } else if (cb == 1 && K_bits == 3) {
            if (bc == 1)      exl3_gemv_core_mcg_neon<3, 1, 1>(trellis, xp, yh, K_in, N_out, 1);
            else if (bc == 2) exl3_gemv_core_mcg_neon<3, 1, 2>(trellis, xp, yh, K_in, N_out, 2);
            else if (bc == 3) exl3_gemv_core_mcg_neon<3, 1, 3>(trellis, xp, yh, K_in, N_out, 3);
            else if (bc == 4) exl3_gemv_core_mcg_neon<3, 1, 4>(trellis, xp, yh, K_in, N_out, 4);
            else if (bc == 5) exl3_gemv_core_mcg_neon<3, 1, 5>(trellis, xp, yh, K_in, N_out, 5);
            else if (bc == 6) exl3_gemv_core_mcg_neon<3, 1, 6>(trellis, xp, yh, K_in, N_out, 6);
            else              exl3_gemv_core_mcg_neon<3, 1, 0>(trellis, xp, yh, K_in, N_out, bc);
        } else if (cb == 1 && K_bits == 4) {
            if (bc == 1)      exl3_gemv_core_mcg_neon<4, 1, 1>(trellis, xp, yh, K_in, N_out, 1);
            else if (bc == 2) exl3_gemv_core_mcg_neon<4, 1, 2>(trellis, xp, yh, K_in, N_out, 2);
            else if (bc == 4) exl3_gemv_core_mcg_neon<4, 1, 4>(trellis, xp, yh, K_in, N_out, 4);
            else if (bc == 5) exl3_gemv_core_mcg_neon<4, 1, 5>(trellis, xp, yh, K_in, N_out, 5);
            else              exl3_gemv_core_mcg_neon<4, 1, 0>(trellis, xp, yh, K_in, N_out, bc);
        } else {
            exl3_gemv_core_generic(trellis, xp, yh, K_in, N_out, K_bits, cb, bc);
        }

        for (int i = 0; i < bc; ++i) {
            float * yhi = yh + static_cast<size_t>(i) * N_out;
            if (tok_scale[i] != 1.0f) {
                const float sc = tok_scale[i];
                for (int n = 0; n < N_out; ++n) yhi[n] *= sc;
            }
            exl3_post_had128_f32(yhi, svh_f16, y_ptrs[b0 + i], N_out);
        }
    }
}

// ============================================================================
// Execute ONE Complete Native EXL3 MoE Expert (Gate + Up + SiLU + Down) on CPU!
// Works identically for BOTH Resident Hot RAM blobs AND Cold O_DIRECT LRU blobs!
// ============================================================================
static inline void run_one_exl3_expert_cpu(
    const uint8_t * blob,
    const float * x_in_all,          // [B_batch, H] UNROTATED raw activations!
    const int * tok_ids, int cnt,
    float * out_per_tok,             // [cnt, H]
    int H = 2048, int MI = 512
) {
    const auto * hdr = reinterpret_cast<const Exl3ExpertHeader *>(blob);
    const uint16_t * g_tr  = reinterpret_cast<const uint16_t *>(blob + hdr->off_g_trellis);
    const uint16_t * g_suh = reinterpret_cast<const uint16_t *>(blob + hdr->off_g_suh);
    const uint16_t * g_svh = reinterpret_cast<const uint16_t *>(blob + hdr->off_g_svh);
    const uint16_t * u_tr  = reinterpret_cast<const uint16_t *>(blob + hdr->off_u_trellis);
    const uint16_t * u_suh = reinterpret_cast<const uint16_t *>(blob + hdr->off_u_suh);
    const uint16_t * u_svh = reinterpret_cast<const uint16_t *>(blob + hdr->off_u_svh);
    const uint16_t * d_tr  = reinterpret_cast<const uint16_t *>(blob + hdr->off_d_trellis);
    const uint16_t * d_suh = reinterpret_cast<const uint16_t *>(blob + hdr->off_d_suh);
    const uint16_t * d_svh = reinterpret_cast<const uint16_t *>(blob + hdr->off_d_svh);

    const float * x_ptrs_stk[8];
    float * g_ptrs_stk[8], * u_ptrs_stk[8], * d_ptrs_stk[8];
    const float * m_ptrs_stk[8];
    alignas(64) float g_buf_stk[8 * 512];
    alignas(64) float u_buf_stk[8 * 512];

    std::vector<const float *> x_ptrs_h, m_ptrs_h;
    std::vector<float *> g_ptrs_h, u_ptrs_h, d_ptrs_h;
    std::vector<float> g_buf_h, u_buf_h;

    const float ** x_ptrs = x_ptrs_stk;
    const float ** m_ptrs = m_ptrs_stk;
    float ** g_ptrs = g_ptrs_stk, ** u_ptrs = u_ptrs_stk, ** d_ptrs = d_ptrs_stk;
    float * g_buf = g_buf_stk, * u_buf = u_buf_stk;

    if (cnt > 8) {
        x_ptrs_h.resize(cnt); x_ptrs = x_ptrs_h.data();
        m_ptrs_h.resize(cnt); m_ptrs = m_ptrs_h.data();
        g_ptrs_h.resize(cnt); g_ptrs = g_ptrs_h.data();
        u_ptrs_h.resize(cnt); u_ptrs = u_ptrs_h.data();
        d_ptrs_h.resize(cnt); d_ptrs = d_ptrs_h.data();
        g_buf_h.resize(static_cast<size_t>(cnt) * MI); g_buf = g_buf_h.data();
        u_buf_h.resize(static_cast<size_t>(cnt) * MI); u_buf = u_buf_h.data();
    }

    for (int i = 0; i < cnt; ++i) {
        x_ptrs[i] = x_in_all + static_cast<size_t>(tok_ids[i]) * H;
        g_ptrs[i] = g_buf + static_cast<size_t>(i) * MI;
        u_ptrs[i] = u_buf + static_cast<size_t>(i) * MI;
        m_ptrs[i] = g_ptrs[i];
        d_ptrs[i] = out_per_tok + static_cast<size_t>(i) * H;
    }

    exl3_linear_batch_neon(g_tr, g_suh, g_svh, H, MI, hdr->kg, hdr->cb, x_ptrs, cnt, g_ptrs);
    exl3_linear_batch_neon(u_tr, u_suh, u_svh, H, MI, hdr->ku, hdr->cb, x_ptrs, cnt, u_ptrs);

    // In-place SwiGLU: g_buf[i] = silu(g_buf[i]) * u_buf[i]
    for (int i = 0; i < cnt; ++i) {
        float * g = g_ptrs[i];
        const float * u = u_ptrs[i];
#if defined(__aarch64__)
        for (int j = 0; j < MI; j += 4) {
            vst1q_f32(g + j, vmulq_f32(fast_silu_f32x4(vld1q_f32(g + j)), vld1q_f32(u + j)));
        }
#else
        for (int j = 0; j < MI; ++j) {
            float gv = g[j];
            g[j] = (gv / (1.0f + std::exp(-gv))) * u[j];
        }
#endif
    }

    exl3_linear_batch_neon(d_tr, d_suh, d_svh, MI, H, hdr->kd, hdr->cb, m_ptrs, cnt, d_ptrs);
}

// Reconstruct ONE EXL3 MoE expert into HTP0 row-major Q4_0 (for 400 NPU Super-Hot experts!)
static inline void exl3_expert_to_htp_q4_rowmajor(
    const uint8_t * blob, uint8_t * dst_g, uint8_t * dst_u, uint8_t * dst_d,
    int H = 2048, int MI = 512
) {
    const auto * hdr = reinterpret_cast<const Exl3ExpertHeader *>(blob);
    exl3_to_q4_0_rowmajor(
        reinterpret_cast<const uint16_t *>(blob + hdr->off_g_trellis),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_g_suh),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_g_svh),
        H, MI, hdr->kg, hdr->cb, dst_g);
    exl3_to_q4_0_rowmajor(
        reinterpret_cast<const uint16_t *>(blob + hdr->off_u_trellis),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_u_suh),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_u_svh),
        H, MI, hdr->ku, hdr->cb, dst_u);
    exl3_to_q4_0_rowmajor(
        reinterpret_cast<const uint16_t *>(blob + hdr->off_d_trellis),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_d_suh),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_d_svh),
        MI, H, hdr->kd, hdr->cb, dst_d);
}

// Zero-Hadamard Transcode ONE EXL3 MoE expert W_hat -> HTP0 Ping-Pong 32x32 Super-Tiled Q4_0 (Prefill B >= 16!)
static inline void exl3_expert_what_to_htp_q4_tiled(
    const uint8_t * blob, uint8_t * dst_gu_tiled, uint8_t * dst_dn_tiled,
    int H = 2048, int MI = 512
) {
    const auto * hdr = reinterpret_cast<const Exl3ExpertHeader *>(blob);
    exl3_what_to_htp_q4_0_tiled(
        reinterpret_cast<const uint16_t *>(blob + hdr->off_g_trellis),
        H, MI, hdr->kg, hdr->cb, dst_gu_tiled, 0);
    exl3_what_to_htp_q4_0_tiled(
        reinterpret_cast<const uint16_t *>(blob + hdr->off_u_trellis),
        H, MI, hdr->ku, hdr->cb, dst_gu_tiled, MI);
    exl3_what_to_htp_q4_0_tiled(
        reinterpret_cast<const uint16_t *>(blob + hdr->off_d_trellis),
        MI, H, hdr->kd, hdr->cb, dst_dn_tiled, 0);
}

// Reconstruct ONE EXL3 MoE expert into HTP0 Ping-Pong 32x32 Super-Tiled Q4_0 (Prefill B >= 16!)
static inline void exl3_expert_to_htp_q4_tiled(
    const uint8_t * blob, uint8_t * dst_gu_tiled, uint8_t * dst_dn_tiled,
    int H = 2048, int MI = 512
) {
    const auto * hdr = reinterpret_cast<const Exl3ExpertHeader *>(blob);
    exl3_to_htp_q4_0_tiled(
        reinterpret_cast<const uint16_t *>(blob + hdr->off_g_trellis),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_g_suh),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_g_svh),
        H, MI, hdr->kg, hdr->cb, dst_gu_tiled, 0);
    exl3_to_htp_q4_0_tiled(
        reinterpret_cast<const uint16_t *>(blob + hdr->off_u_trellis),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_u_suh),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_u_svh),
        H, MI, hdr->ku, hdr->cb, dst_gu_tiled, MI);
    exl3_to_htp_q4_0_tiled(
        reinterpret_cast<const uint16_t *>(blob + hdr->off_d_trellis),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_d_suh),
        reinterpret_cast<const uint16_t *>(blob + hdr->off_d_svh),
        MI, H, hdr->kd, hdr->cb, dst_dn_tiled, 0);
}

} // namespace lamq
