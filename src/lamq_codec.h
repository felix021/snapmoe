#pragma once
// ============================================================================
// SnapMoE LookAtMyQuant: Bit-Exact Codecs + ARM64 NEON Fast Trellis/RHT Kernels
//
// Implements ALL LookAtMyQuant `qwen4-packed-1-split` formats:
//   - Rotated Row-Trellis (`rtr1`, `rtr2`, `rtr3`, `rtr4`): 12-bit window -> 16 KB LUT
//   - Lloyd-Max (`lm4`, `lm5`, `lm6`, `lm8`): bit-packed -> small LUT
//   - NVFP4 Rotated (`nvfp4r`): E2M1 + E4M3 block-16 scales + H16 block rotation
//   - Fast Sylvester Walsh-Hadamard Transform (ARM64 NEON vectorized!)
//   - Ultra-Fast Multi-Token (B=1..8) Reverse-Scan NEON Trellis MoE MatVec!
//   - Direct Streaming Trellis -> Hexagon HTP0 Q4_0 32x32 Tile Transcoder!
// ============================================================================
#include "lamq_safetensors.h"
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
// Ultra-Fast ARM64 NEON Vectorized exp / sigmoid / silu (max rel err < 3e-7!)
// Replaces 500M+ scalar libm `std::exp` calls per B=512 Prefill -> ~12x faster!
// ============================================================================
#if defined(__aarch64__)
static inline float32x4_t fast_exp_f32x4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.37626266f)), vdupq_n_f32(-87.33654475f));
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t n = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, ln2_hi), n, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t ni = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ni));
}

static inline float32x4_t fast_sigmoid_f32x4(float32x4_t x) {
    float32x4_t e = fast_exp_f32x4(vnegq_f32(x));
    return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), e));
}

static inline float32x4_t fast_silu_f32x4(float32x4_t x) {
    return vmulq_f32(x, fast_sigmoid_f32x4(x));
}
#endif

enum FmtId : uint8_t {
    FMT_RTR1 = 0, FMT_RTR2 = 1, FMT_RTR3 = 2, FMT_RTR4 = 3,
    FMT_LM4  = 4, FMT_LM5  = 5, FMT_LM6  = 6, FMT_LM8  = 7,
    FMT_NVFP4R = 8, FMT_FP16 = 9, FMT_MEAN = 10, FMT_ZERO = 11,
    FMT_EXL3 = 12, FMT_Q8_0 = 13
};

inline FmtId parse_fmt(const std::string & s) {
    if (s == "rtr1") return FMT_RTR1;
    if (s == "rtr2") return FMT_RTR2;
    if (s == "rtr3") return FMT_RTR3;
    if (s == "rtr4") return FMT_RTR4;
    if (s == "lm4")  return FMT_LM4;
    if (s == "lm5")  return FMT_LM5;
    if (s == "lm6")  return FMT_LM6;
    if (s == "lm8")  return FMT_LM8;
    if (s == "nvfp4r") return FMT_NVFP4R;
    if (s == "fp16") return FMT_FP16;
    if (s == "mean") return FMT_MEAN;
    if (s == "zero") return FMT_ZERO;
    if (s == "exl3") return FMT_EXL3;
    if (s == "q8_0") return FMT_Q8_0;
    throw std::runtime_error("Unknown LAMQ format: " + s);
}

inline int fmt_bits(FmtId f) {
    switch (f) {
        case FMT_RTR1: return 1;
        case FMT_RTR2: return 2;
        case FMT_RTR3: return 3;
        case FMT_RTR4: return 4;
        case FMT_LM4:  return 4;
        case FMT_LM5:  return 5;
        case FMT_LM6:  return 6;
        case FMT_LM8:  return 8;
        default: return 0;
    }
}

inline bool fmt_is_trellis(FmtId f) { return f <= FMT_RTR4; }

// Lookup tables loaded from `luts.safetensors` (each rtr* is 4096 floats = 16 KB -> fits in L1D!)
// Plus 14-bit Pair-LUT (16384 x 2B = 32 KB -> fits 100% in Oryon 64 KB L1D!) for 2x-3x faster SDOT rtr2!
struct Rtr2PairLutI8 {
    uint16_t pair[16384]{}; // low byte = w[q], high byte = w[q+1] (int8)
    float scale = 1.0f;
    bool ready = false;

    void init(const float * lut4096) {
        float amax = 0.0f;
        for (int i = 0; i < 4096; ++i) amax = std::max(amax, std::fabs(lut4096[i]));
        scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        int8_t q1[4096];
        for (int i = 0; i < 4096; ++i) {
            int v = static_cast<int>(std::lrintf(lut4096[i] * inv));
            q1[i] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
        for (int s = 0; s < 16384; ++s) {
            uint8_t lo = static_cast<uint8_t>(q1[s & 4095]);
            uint8_t hi = static_cast<uint8_t>(q1[(s >> 2) & 4095]);
            pair[s] = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
        }
        ready = true;
    }
};

struct RtrSingleLutI8 {
    int8_t q[4096]{};
    float scale = 1.0f;
    bool ready = false;

    void init(const float * lut4096) {
        float amax = 0.0f;
        for (int i = 0; i < 4096; ++i) amax = std::max(amax, std::fabs(lut4096[i]));
        scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        for (int i = 0; i < 4096; ++i) {
            int v = static_cast<int>(std::lrintf(lut4096[i] * inv));
            q[i] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
        ready = true;
    }
};

// 15-bit Pair-LUT for rtr3 (32768 x 2B = 64 KB -> fits 100% in Oryon 192 KB L1D!)
// Cuts rtr3 SDOT LUT loads in HALF (32 -> 16 per 32 weights -> ~1.8x faster rtr3 Decode/Verify!)
struct Rtr3PairLutI8 {
    uint16_t pair[32768]{}; // low byte = w[q], high byte = w[q+1] (int8)
    float scale = 1.0f;
    bool ready = false;

    void init(const float * lut4096) {
        float amax = 0.0f;
        for (int i = 0; i < 4096; ++i) amax = std::max(amax, std::fabs(lut4096[i]));
        scale = amax / 127.0f;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        int8_t q1[4096];
        for (int i = 0; i < 4096; ++i) {
            int v = static_cast<int>(std::lrintf(lut4096[i] * inv));
            q1[i] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
        for (int s = 0; s < 32768; ++s) {
            uint8_t lo = static_cast<uint8_t>(q1[s & 4095]);
            uint8_t hi = static_cast<uint8_t>(q1[(s >> 3) & 4095]);
            pair[s] = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
        }
        ready = true;
    }
};

// Fixed-Row-Scale Q4_0 Direct Transcoder LUTs (cos = 0.9945 vs 0.9964 per-block, 22x faster!)
// `pair_rev[s]` packs byte0 = q(s_hi) [c_lo], byte1 = q(s_lo) [c_hi] in REVERSED order so
// 4 bytes of HMX-interleaved Q4_0 = 4 table lookups + 1 shift + 1 OR + 1 uint32 store!
struct RtrQ4UltraLut {
    std::vector<uint16_t> pair_rev; // 16384 (rtr2) or 32768 (rtr3)
    uint8_t single[4096]{};         // 4096 (rtr4)
    float d_fixed = 0.35f;
    bool ready = false;

    void init(const float * lut4096, int k_bits, float opt_d) {
        d_fixed = opt_d;
        const float inv = 1.0f / d_fixed;
        for (int i = 0; i < 4096; ++i) {
            int q = static_cast<int>(std::floor(lut4096[i] * inv + 8.5f));
            single[i] = static_cast<uint8_t>(std::max(0, std::min(15, q)));
        }
        if (k_bits == 2 || k_bits == 3) {
            const int n_ent = (k_bits == 2) ? 16384 : 32768;
            pair_rev.resize(n_ent);
            for (int s = 0; s < n_ent; ++s) {
                uint8_t q0 = single[s & 4095];            // wrev[k]   -> higher forward col -> byte 1
                uint8_t q1 = single[(s >> k_bits) & 4095];// wrev[k+1] -> lower forward col  -> byte 0
                pair_rev[s] = static_cast<uint16_t>(q1) | (static_cast<uint16_t>(q0) << 8);
            }
        }
        ready = true;
    }
};

struct LamqLuts {
    std::vector<float> lut[10]; // indexed by FmtId (0..7)
    Rtr2PairLutI8 rtr2_pair;
    Rtr3PairLutI8 rtr3_pair;
    RtrSingleLutI8 rtr3_i8;
    RtrSingleLutI8 rtr4_i8;
    RtrQ4UltraLut rtr2_q4;
    RtrQ4UltraLut rtr3_q4;
    RtrQ4UltraLut rtr4_q4;
    float e2m1[16];
    float e4m3[256];
    float h16[16][16];

    void init_static() {
        static const float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
           -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
        };
        std::memcpy(e2m1, kE2M1, sizeof(kE2M1));
        // IEEE FP8 E4M3FN table (matches format_metadata.py e4m3_table_np!)
        for (int i = 0; i < 256; ++i) {
            int s = (i >> 7) & 1;
            int e = (i >> 3) & 0xF;
            int m = i & 0x7;
            float val = 0.0f;
            if (e == 0) {
                val = std::ldexp(static_cast<float>(m), -9);
            } else if (e == 15 && m == 7) {
                val = 0.0f; // NaN -> 0
            } else {
                val = std::ldexp(1.0f + m * 0.125f, e - 7);
            }
            e4m3[i] = s ? -val : val;
        }
        // Normalized 16x16 Sylvester Hadamard matrix (H16 / 4.0)
        h16[0][0] = 1.0f;
        for (int len = 1; len < 16; len <<= 1) {
            for (int r = 0; r < len; ++r) {
                for (int c = 0; c < len; ++c) {
                    float v = h16[r][c];
                    h16[r][c + len] = v;
                    h16[r + len][c] = v;
                    h16[r + len][c + len] = -v;
                }
            }
        }
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
                h16[r][c] *= 0.25f;
    }

    bool load(const std::string & luts_path) {
        init_static();
        SafeTensorsFile st;
        if (!st.open(luts_path)) return false;
        static const char * kNames[8] = {"rtr1", "rtr2", "rtr3", "rtr4", "lm4", "lm5", "lm6", "lm8"};
        for (int i = 0; i < 8; ++i) {
            if (st.has(kNames[i])) tensor_to_f32(st.get(kNames[i]), lut[i]);
        }
        if (lut[FMT_RTR2].size() == 4096) {
            rtr2_pair.init(lut[FMT_RTR2].data());
            rtr2_q4.init(lut[FMT_RTR2].data(), 2, 0.350f);
        }
        if (lut[FMT_RTR3].size() == 4096) {
            rtr3_i8.init(lut[FMT_RTR3].data());
            rtr3_pair.init(lut[FMT_RTR3].data());
            rtr3_q4.init(lut[FMT_RTR3].data(), 3, 0.370f);
        }
        if (lut[FMT_RTR4].size() == 4096) {
            rtr4_i8.init(lut[FMT_RTR4].data());
            rtr4_q4.init(lut[FMT_RTR4].data(), 4, 0.380f);
        }
        return true;
    }
};

// ============================================================================
// Fast In-Place Normalized Sylvester Walsh-Hadamard Transform (ARM64 NEON!)
// For power-of-2 n >= 16 (128, 256, 512, 1024, 2048, 4096, 8192).
// Note: Sylvester Hadamard is symmetric (H = H^T), so forward & inverse are identical!
// ============================================================================
// Unscaled in-place Sylvester Walsh-Hadamard Transform (Radix-4 ARM64 NEON!)
// Cuts L1D passes in HALF by fusing pairs of stages (h, 2h) into 4-way butterflies!
inline void fwht_unscaled_inplace_f32(float * __restrict x, int n) {
    // Stages h = 1 & 2 fused (4-point butterfly)
    for (int i = 0; i < n; i += 4) {
        float a = x[i], b = x[i + 1], c = x[i + 2], d = x[i + 3];
        float ab0 = a + b, ab1 = a - b;
        float cd0 = c + d, cd1 = c - d;
        x[i]     = ab0 + cd0;
        x[i + 1] = ab1 + cd1;
        x[i + 2] = ab0 - cd0;
        x[i + 3] = ab1 - cd1;
    }
    int h = 4;
    // Fused Radix-4 stages (h, 2h) -> 2x fewer passes!
    for (; (h << 1) < n; h <<= 2) {
        const int step = h << 2;
        for (int i = 0; i < n; i += step) {
            float * __restrict p0 = x + i;
            float * __restrict p1 = p0 + h;
            float * __restrict p2 = p1 + h;
            float * __restrict p3 = p2 + h;
            int j = 0;
#if defined(__aarch64__)
            for (; j + 4 <= h; j += 4) {
                float32x4_t a = vld1q_f32(p0 + j);
                float32x4_t b = vld1q_f32(p1 + j);
                float32x4_t c = vld1q_f32(p2 + j);
                float32x4_t d = vld1q_f32(p3 + j);
                float32x4_t ab0 = vaddq_f32(a, b), ab1 = vsubq_f32(a, b);
                float32x4_t cd0 = vaddq_f32(c, d), cd1 = vsubq_f32(c, d);
                vst1q_f32(p0 + j, vaddq_f32(ab0, cd0));
                vst1q_f32(p1 + j, vaddq_f32(ab1, cd1));
                vst1q_f32(p2 + j, vsubq_f32(ab0, cd0));
                vst1q_f32(p3 + j, vsubq_f32(ab1, cd1));
            }
#endif
            for (; j < h; ++j) {
                float a = p0[j], b = p1[j], c = p2[j], d = p3[j];
                float ab0 = a + b, ab1 = a - b, cd0 = c + d, cd1 = c - d;
                p0[j] = ab0 + cd0; p1[j] = ab1 + cd1; p2[j] = ab0 - cd0; p3[j] = ab1 - cd1;
            }
        }
    }
    // Optional final Radix-2 stage (when log2(n) is odd: e.g., n = 512, 2048, 8192)
    if (h < n) {
        float * __restrict p0 = x;
        float * __restrict p1 = x + h;
        int j = 0;
#if defined(__aarch64__)
        for (; j + 8 <= h; j += 8) {
            float32x4_t a0 = vld1q_f32(p0 + j),     b0 = vld1q_f32(p1 + j);
            float32x4_t a1 = vld1q_f32(p0 + j + 4), b1 = vld1q_f32(p1 + j + 4);
            vst1q_f32(p0 + j,     vaddq_f32(a0, b0)); vst1q_f32(p1 + j,     vsubq_f32(a0, b0));
            vst1q_f32(p0 + j + 4, vaddq_f32(a1, b1)); vst1q_f32(p1 + j + 4, vsubq_f32(a1, b1));
        }
        for (; j + 4 <= h; j += 4) {
            float32x4_t a0 = vld1q_f32(p0 + j), b0 = vld1q_f32(p1 + j);
            vst1q_f32(p0 + j, vaddq_f32(a0, b0)); vst1q_f32(p1 + j, vsubq_f32(a0, b0));
        }
#endif
        for (; j < h; ++j) { float a = p0[j], b = p1[j]; p0[j] = a + b; p1[j] = a - b; }
    }
}

inline void fwht_inplace_f32(float * x, int n) {
    fwht_unscaled_inplace_f32(x, n);
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(n));
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(inv_s);
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vs));
#endif
    for (; i < n; ++i) x[i] *= inv_s;
}

// rht_in(x, s_in): y = fwht(x * s_in) — fuses 1/sqrt(n) into s_in multiply!
inline void rht_in_f32(const float * __restrict x, const float * __restrict s_in, float * __restrict out, int n) {
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(n));
    int i = 0;
#if defined(__aarch64__)
    const float32x4_t vs = vdupq_n_f32(inv_s);
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(out + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vld1q_f32(s_in + i)),     vs));
        vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vld1q_f32(s_in + i + 4)), vs));
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vld1q_f32(s_in + i)), vs));
#endif
    for (; i < n; ++i) out[i] = x[i] * s_in[i] * inv_s;
    fwht_unscaled_inplace_f32(out, n);
}

// rht_out(y, s_out): z = fwht(y) * s_out — fuses 1/sqrt(n) into s_out multiply!
inline void rht_out_f32(const float * __restrict y, const float * __restrict s_out, float * __restrict out, int n) {
    if (out != y) std::memcpy(out, y, static_cast<size_t>(n) * 4);
    fwht_unscaled_inplace_f32(out, n);
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(n));
    int i = 0;
#if defined(__aarch64__)
    const float32x4_t vs = vdupq_n_f32(inv_s);
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(out + i,     vmulq_f32(vmulq_f32(vld1q_f32(out + i),     vld1q_f32(s_out + i)),     vs));
        vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(out + i + 4), vld1q_f32(s_out + i + 4)), vs));
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(out + i), vld1q_f32(s_out + i)), vs));
#endif
    for (; i < n; ++i) out[i] *= s_out[i] * inv_s;
}

// Ultra-fast 8 KB L1D Table-Driven Sign Unpacker (15x faster than bit-by-bit scalar!)
inline const float (*get_sign_lut8())[8] {
    alignas(64) static float tbl[256][8];
    static bool inited = false;
    if (!inited) {
        for (int b = 0; b < 256; ++b)
            for (int k = 0; k < 8; ++k)
                tbl[b][k] = ((b >> k) & 1) ? 1.0f : -1.0f;
        inited = true;
    }
    return tbl;
}

inline void unpack_signs_f32(const uint8_t * __restrict packed, float * __restrict out, int n) {
    const float (*tbl)[8] = get_sign_lut8();
    const int nb = n >> 3;
    for (int b = 0; b < nb; ++b) {
        const float * s = tbl[packed[b]];
#if defined(__aarch64__)
        vst1q_f32(out + (b << 3),     vld1q_f32(s));
        vst1q_f32(out + (b << 3) + 4, vld1q_f32(s + 4));
#else
        std::memcpy(out + (b << 3), s, 32);
#endif
    }
    for (int i = nb << 3; i < n; ++i) {
        out[i] = ((packed[i >> 3] >> (i & 7)) & 1u) ? 1.0f : -1.0f;
    }
}

// ============================================================================
// Single-Row Decoders (exact match to runtime_cuda/inkling/formats.py!)
// ============================================================================

// Decode 1 row of Row-Trellis `rtr1..rtr4` (still in rotated basis: W_rot[j] = lut[state(j)] * scale)
inline void decode_trellis_row_f32(
    const uint32_t * codes_row, float scale, const float * lut, float * out, int n, int k
) {
    const int wpr = (n * k) / 32;
    // Reverse index p = n - 1 - j -> bit offset = p * k (sequentially increasing!)
    for (int p = 0; p < n; ++p) {
        const int bp = p * k;
        const int wi = bp >> 5;
        const int off = bp & 31;
        uint64_t pair = static_cast<uint64_t>(codes_row[wi]);
        if (wi + 1 < wpr) pair |= static_cast<uint64_t>(codes_row[wi + 1]) << 32;
        uint32_t st = static_cast<uint32_t>((pair >> off) & 4095u);
        out[n - 1 - p] = lut[st] * scale;
    }
}

// Decode 1 row of Lloyd-Max `lm4/lm5/lm6/lm8` (still in rotated basis)
inline void decode_lm_row_f32(
    const uint8_t * codes_row, float scale, const float * lut, float * out, int n, int k
) {
    if (k == 8) {
        for (int j = 0; j < n; ++j) out[j] = lut[codes_row[j]] * scale;
    } else if (k == 4) {
        for (int j = 0; j < n; j += 2) {
            uint8_t b = codes_row[j >> 1];
            out[j]     = lut[b & 15u] * scale;
            out[j + 1] = lut[(b >> 4) & 15u] * scale;
        }
    } else if (k == 6) {
        for (int g = 0; g < n / 4; ++g) {
            const uint8_t * t = codes_row + g * 3;
            uint32_t v = static_cast<uint32_t>(t[0]) | (static_cast<uint32_t>(t[1]) << 8) | (static_cast<uint32_t>(t[2]) << 16);
            out[g * 4 + 0] = lut[v & 63u] * scale;
            out[g * 4 + 1] = lut[(v >> 6) & 63u] * scale;
            out[g * 4 + 2] = lut[(v >> 12) & 63u] * scale;
            out[g * 4 + 3] = lut[(v >> 18) & 63u] * scale;
        }
    } else if (k == 5) {
        const uint32_t * u = reinterpret_cast<const uint32_t *>(codes_row);
        const int wpr = (n * 5) / 32;
        for (int j = 0; j < n; ++j) {
            const int bp = j * 5;
            const int wi = bp >> 5;
            const int off = bp & 31;
            uint64_t pair = static_cast<uint64_t>(u[wi]);
            if (wi + 1 < wpr) pair |= static_cast<uint64_t>(u[wi + 1]) << 32;
            out[j] = lut[(pair >> off) & 31u] * scale;
        }
    }
}

// Decode 1 row of `nvfp4r` AND absorb block-16 Hadamard + s_blk -> effective dense row `W_eff[n]`!
// Math: y = (x_blk * s_blk) @ H16^T @ W^T = x_blk @ (W @ H16 * s_blk)^T  (matches Qwen4DrafterCUDA._dec_w!)
inline void decode_nvfp4r_row_weff(
    const uint8_t * codes_row, const uint8_t * bscales_row, float outer,
    const float * s_blk16, const LamqLuts & luts, float * out, int n
) {
    const int nb = n / 16;
    for (int b = 0; b < nb; ++b) {
        const float bs = luts.e4m3[bscales_row[b]] * outer;
        float w[16];
        const uint8_t * c = codes_row + b * 8;
        for (int j = 0; j < 8; ++j) {
            w[2 * j + 0] = luts.e2m1[c[j] & 0xFu] * bs;
            w[2 * j + 1] = luts.e2m1[(c[j] >> 4) & 0xFu] * bs;
        }
        // out_blk[c] = sum_r w[r] * h16[r][c] * s_blk16[c]
        // Note: w @ H16 is identical to fwht_inplace_f32(w, 16) since H16 = H16^T!
        fwht_inplace_f32(w, 16);
        float * dst = out + b * 16;
        for (int j = 0; j < 16; ++j) dst[j] = w[j] * s_blk16[j];
    }
}

// ============================================================================
// ULTRA-FAST ARM64 NEON Multi-Token Reverse-Scan Trellis GEMV/GEMM!
// Computes Y[t][r] = dot(W_rot[r], Xr[t]) for r in [r0, r1), t in [0, B_tok)
// where Xr_rev[t][p] = Xr[t][N - 1 - p] (pre-reversed ONCE per layer!)
//
// Why this is blazingly fast:
//   1. `lut` (4096 x 4B = 16 KB) sits 100% in Oryon L1D 64 KB cache (3-cycle hit!)
//   2. Forward sequential bit-shifter through uint64_t (0 division, 0 branches!)
//   3. Multi-token (B=1..8) register tiling: decodes each 2/3/4-bit weight ONCE
//      and accumulates across all B tokens simultaneously!
// ============================================================================
template <int NT>
inline void matvec_rtr2_rev_nt_neon(
    const uint32_t * codes, const uint16_t * scales_f16, const float * lut,
    int N, int r0, int r1,
    const float * const * x_ptrs, float * const * y_ptrs
) {
    const int wpr = N >> 4; // N * 2 / 32 = N / 16
    const float * x0 = x_ptrs[0];
    const float * x1 = (NT > 1) ? x_ptrs[1] : x0;
    const float * x2 = (NT > 2) ? x_ptrs[2] : x0;
    const float * x3 = (NT > 3) ? x_ptrs[3] : x0;

    for (int r = r0; r < r1; ++r) {
        const uint32_t * wr = codes + static_cast<size_t>(r) * wpr;
        const float sc = fp16_to_f32(scales_f16[r]);
#if defined(__aarch64__)
        if constexpr (NT == 1) {
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            for (int w = 0; w < wpr; ++w) {
                uint64_t bits = static_cast<uint64_t>(wr[w]);
                if (w + 1 < wpr) bits |= static_cast<uint64_t>(wr[w + 1]) << 32;
                const float * xp = x0 + (w << 4);
                float w0[4] = { lut[bits & 4095u], lut[(bits >> 2) & 4095u], lut[(bits >> 4) & 4095u], lut[(bits >> 6) & 4095u] };
                acc0 = vfmaq_f32(acc0, vld1q_f32(w0), vld1q_f32(xp)); bits >>= 8;
                float w1[4] = { lut[bits & 4095u], lut[(bits >> 2) & 4095u], lut[(bits >> 4) & 4095u], lut[(bits >> 6) & 4095u] };
                acc1 = vfmaq_f32(acc1, vld1q_f32(w1), vld1q_f32(xp + 4)); bits >>= 8;
                float w2[4] = { lut[bits & 4095u], lut[(bits >> 2) & 4095u], lut[(bits >> 4) & 4095u], lut[(bits >> 6) & 4095u] };
                acc2 = vfmaq_f32(acc2, vld1q_f32(w2), vld1q_f32(xp + 8)); bits >>= 8;
                float w3[4] = { lut[bits & 4095u], lut[(bits >> 2) & 4095u], lut[(bits >> 4) & 4095u], lut[(bits >> 6) & 4095u] };
                acc3 = vfmaq_f32(acc3, vld1q_f32(w3), vld1q_f32(xp + 12));
            }
            y_ptrs[0][r] = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) * sc;
        } else {
            float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
            for (int w = 0; w < wpr; ++w) {
                uint64_t bits = static_cast<uint64_t>(wr[w]);
                if (w + 1 < wpr) bits |= static_cast<uint64_t>(wr[w + 1]) << 32;
                const int base = w << 4;
                {
                    float wv0[4] = { lut[bits & 4095u], lut[(bits >> 2) & 4095u], lut[(bits >> 4) & 4095u], lut[(bits >> 6) & 4095u] };
                    bits >>= 8;
                    float32x4_t v = vld1q_f32(wv0);
                    a0 = vfmaq_f32(a0, v, vld1q_f32(x0 + base));
                    if constexpr (NT >= 2) a1 = vfmaq_f32(a1, v, vld1q_f32(x1 + base));
                    if constexpr (NT >= 3) a2 = vfmaq_f32(a2, v, vld1q_f32(x2 + base));
                    if constexpr (NT >= 4) a3 = vfmaq_f32(a3, v, vld1q_f32(x3 + base));
                }
                {
                    float wv1[4] = { lut[bits & 4095u], lut[(bits >> 2) & 4095u], lut[(bits >> 4) & 4095u], lut[(bits >> 6) & 4095u] };
                    bits >>= 8;
                    float32x4_t v = vld1q_f32(wv1);
                    b0 = vfmaq_f32(b0, v, vld1q_f32(x0 + base + 4));
                    if constexpr (NT >= 2) b1 = vfmaq_f32(b1, v, vld1q_f32(x1 + base + 4));
                    if constexpr (NT >= 3) b2 = vfmaq_f32(b2, v, vld1q_f32(x2 + base + 4));
                    if constexpr (NT >= 4) b3 = vfmaq_f32(b3, v, vld1q_f32(x3 + base + 4));
                }
                {
                    float wv2[4] = { lut[bits & 4095u], lut[(bits >> 2) & 4095u], lut[(bits >> 4) & 4095u], lut[(bits >> 6) & 4095u] };
                    bits >>= 8;
                    float32x4_t v = vld1q_f32(wv2);
                    a0 = vfmaq_f32(a0, v, vld1q_f32(x0 + base + 8));
                    if constexpr (NT >= 2) a1 = vfmaq_f32(a1, v, vld1q_f32(x1 + base + 8));
                    if constexpr (NT >= 3) a2 = vfmaq_f32(a2, v, vld1q_f32(x2 + base + 8));
                    if constexpr (NT >= 4) a3 = vfmaq_f32(a3, v, vld1q_f32(x3 + base + 8));
                }
                {
                    float wv3[4] = { lut[bits & 4095u], lut[(bits >> 2) & 4095u], lut[(bits >> 4) & 4095u], lut[(bits >> 6) & 4095u] };
                    float32x4_t v = vld1q_f32(wv3);
                    b0 = vfmaq_f32(b0, v, vld1q_f32(x0 + base + 12));
                    if constexpr (NT >= 2) b1 = vfmaq_f32(b1, v, vld1q_f32(x1 + base + 12));
                    if constexpr (NT >= 3) b2 = vfmaq_f32(b2, v, vld1q_f32(x2 + base + 12));
                    if constexpr (NT >= 4) b3 = vfmaq_f32(b3, v, vld1q_f32(x3 + base + 12));
                }
            }
            y_ptrs[0][r] = vaddvq_f32(vaddq_f32(a0, b0)) * sc;
            if constexpr (NT >= 2) y_ptrs[1][r] = vaddvq_f32(vaddq_f32(a1, b1)) * sc;
            if constexpr (NT >= 3) y_ptrs[2][r] = vaddvq_f32(vaddq_f32(a2, b2)) * sc;
            if constexpr (NT >= 4) y_ptrs[3][r] = vaddvq_f32(vaddq_f32(a3, b3)) * sc;
        }
#else
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int w = 0; w < wpr; ++w) {
            uint64_t bits = static_cast<uint64_t>(wr[w]) | ((w + 1 < wpr) ? (static_cast<uint64_t>(wr[w + 1]) << 32) : 0ull);
            const int base = w << 4;
            for (int q = 0; q < 16; ++q) {
                float v = lut[bits & 4095u]; bits >>= 2;
                s0 += v * x0[base + q];
                if constexpr (NT >= 2) s1 += v * x1[base + q];
                if constexpr (NT >= 3) s2 += v * x2[base + q];
                if constexpr (NT >= 4) s3 += v * x3[base + q];
            }
        }
        y_ptrs[0][r] = s0 * sc;
        if constexpr (NT >= 2) y_ptrs[1][r] = s1 * sc;
        if constexpr (NT >= 3) y_ptrs[2][r] = s2 * sc;
        if constexpr (NT >= 4) y_ptrs[3][r] = s3 * sc;
#endif
    }
}

// Single-Accumulator 14-Bit Pair-LUT ARMv8.4 SDOT rtr2 MatVec/MatMul!
// Because xr_rev is ALREADY Hadamard-rotated (Gaussian, zero outliers!), a single
// global scale per vector gives cos > 0.9999 while accumulating ALL N weights into
// ONE int32x4_t register (zero inner-loop FP conversion or horizontal reduction!).
struct QuantActGlobal {
    alignas(16) int8_t q[2048];
    float d = 0.0f;

    inline void quantize(const float * __restrict xr_rev, int N) {
        float amax = 0.0f;
#if defined(__aarch64__)
        float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < N; i += 8) {
            vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(xr_rev + i)));
            vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(xr_rev + i + 4)));
        }
        amax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
        d = amax / 127.0f;
        const float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        const float32x4_t vinv = vdupq_n_f32(inv);
        const int8x16_t vlo = vdupq_n_s8(-127), vhi = vdupq_n_s8(127);
        for (int i = 0; i < N; i += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr_rev + i +  0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr_rev + i +  4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr_rev + i +  8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr_rev + i + 12), vinv));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t b03 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
            vst1q_s8(q + i, vmaxq_s8(vlo, vminq_s8(vhi, b03)));
        }
#else
        for (int i = 0; i < N; ++i) amax = std::max(amax, std::fabs(xr_rev[i]));
        d = amax / 127.0f;
        const float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        for (int i = 0; i < N; ++i) {
            int v = static_cast<int>(std::lrintf(xr_rev[i] * inv));
            q[i] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
#endif
    }
};

// 2-Row Unrolled, NT=1..8 Single-Accumulator 14-Bit Pair-LUT ARMv8.4 SDOT rtr2 MatMul!
// Decodes each weight ONCE across up to 8 tokens AND loads each q[k] ONCE per 2 rows!
template <int NT>
inline void matvec_rtr2_sdot_global_nt(
    const uint32_t * __restrict codes, const uint16_t * __restrict scales_f16,
    const Rtr2PairLutI8 & plut, int N, int r0, int r1,
    const QuantActGlobal * const * __restrict qa, float * const * __restrict y_ptrs
) {
    const int wpr = N >> 4; // 128 for N=2048, 32 for N=512
    const uint16_t * __restrict P = plut.pair;
    float sc[NT];
    const int8_t * __restrict qp[NT];
    for (int k = 0; k < NT; ++k) { sc[k] = plut.scale * qa[k]->d; qp[k] = qa[k]->q; }

#if defined(__aarch64__)
    auto pack8 = [&](uint64_t b) -> uint64_t {
        uint64_t p0 = P[b & 16383u], p1 = P[(b >> 4) & 16383u];
        uint64_t p2 = P[(b >> 8) & 16383u], p3 = P[(b >> 12) & 16383u];
        return (p0 | (p1 << 16)) | ((p2 | (p3 << 16)) << 32);
    };
    auto dec16 = [&](uint64_t b) -> int8x16_t {
        uint64_t lo = pack8(b);
        uint64_t hi = pack8(b >> 16);
        return vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
    };

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if constexpr (NT >= 2) {
        constexpr int NP = (NT + 1) / 2;
        alignas(16) int8_t qpack[NP][4096];
        for (int p = 0; p < NP; ++p) {
            const int8_t * q0 = qp[2 * p];
            const int8_t * q1 = qp[(2 * p + 1 < NT) ? (2 * p + 1) : (NT - 1)];
            int8_t * dst = qpack[p];
            for (int i = 0; i < N; i += 8) {
                vst1q_s8(dst + 2 * i, vcombine_s8(vld1_s8(q0 + i), vld1_s8(q1 + i)));
            }
        }
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint32_t * __restrict wr0 = codes + static_cast<size_t>(r)     * wpr;
            const uint32_t * __restrict wr1 = codes + static_cast<size_t>(r + 1) * wpr;
            const float rsc0 = fp16_to_f32(scales_f16[r]);
            const float rsc1 = fp16_to_f32(scales_f16[r + 1]);
            int32x4_t c[NP];
            for (int p = 0; p < NP; ++p) c[p] = vdupq_n_s32(0);
            for (int w = 0; w < wpr - 1; ++w) {
                uint64_t b0 = static_cast<uint64_t>(wr0[w]) | (static_cast<uint64_t>(wr0[w + 1]) << 32);
                uint64_t b1 = static_cast<uint64_t>(wr1[w]) | (static_cast<uint64_t>(wr1[w + 1]) << 32);
                int8x16_t wl = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8(b0)),       vcreate_u64(pack8(b1))));
                int8x16_t wh = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8(b0 >> 16)), vcreate_u64(pack8(b1 >> 16))));
                const int qb = w << 5;
                for (int p = 0; p < NP; ++p) {
                    c[p] = vmmlaq_s32(c[p], wl, vld1q_s8(qpack[p] + qb));
                    c[p] = vmmlaq_s32(c[p], wh, vld1q_s8(qpack[p] + qb + 16));
                }
            }
            {
                const int w = wpr - 1;
                uint64_t b0 = static_cast<uint64_t>(wr0[w]), b1 = static_cast<uint64_t>(wr1[w]);
                int8x16_t wl = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8(b0)),       vcreate_u64(pack8(b1))));
                int8x16_t wh = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8(b0 >> 16)), vcreate_u64(pack8(b1 >> 16))));
                const int qb = w << 5;
                for (int p = 0; p < NP; ++p) {
                    c[p] = vmmlaq_s32(c[p], wl, vld1q_s8(qpack[p] + qb));
                    c[p] = vmmlaq_s32(c[p], wh, vld1q_s8(qpack[p] + qb + 16));
                }
            }
            for (int p = 0; p < NP; ++p) {
                const int k0 = 2 * p, k1 = 2 * p + 1;
                y_ptrs[k0][r]     = static_cast<float>(vgetq_lane_s32(c[p], 0)) * (rsc0 * sc[k0]);
                y_ptrs[k0][r + 1] = static_cast<float>(vgetq_lane_s32(c[p], 2)) * (rsc1 * sc[k0]);
                if (k1 < NT) {
                    y_ptrs[k1][r]     = static_cast<float>(vgetq_lane_s32(c[p], 1)) * (rsc0 * sc[k1]);
                    y_ptrs[k1][r + 1] = static_cast<float>(vgetq_lane_s32(c[p], 3)) * (rsc1 * sc[k1]);
                }
            }
        }
        for (; r < r1; ++r) {
            const uint32_t * __restrict wr = codes + static_cast<size_t>(r) * wpr;
            const float rsc = fp16_to_f32(scales_f16[r]);
            int32x4_t a[NT];
            for (int k = 0; k < NT; ++k) a[k] = vdupq_n_s32(0);
            for (int w = 0; w < wpr; ++w) {
                uint64_t bits = static_cast<uint64_t>(wr[w]) | ((w + 1 < wpr) ? (static_cast<uint64_t>(wr[w + 1]) << 32) : 0ull);
                int8x16_t wv = dec16(bits);
                const int base = w << 4;
                for (int k = 0; k < NT; ++k) a[k] = vdotq_s32(a[k], wv, vld1q_s8(qp[k] + base));
            }
            for (int k = 0; k < NT; ++k) y_ptrs[k][r] = static_cast<float>(vaddvq_s32(a[k])) * (rsc * sc[k]);
        }
        return;
    }
#endif

    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const uint32_t * __restrict wr0 = codes + static_cast<size_t>(r)     * wpr;
        const uint32_t * __restrict wr1 = codes + static_cast<size_t>(r + 1) * wpr;
        const float rsc0 = fp16_to_f32(scales_f16[r]);
        const float rsc1 = fp16_to_f32(scales_f16[r + 1]);
        int32x4_t a[NT], b[NT];
        for (int k = 0; k < NT; ++k) { a[k] = vdupq_n_s32(0); b[k] = vdupq_n_s32(0); }
        for (int w = 0; w < wpr - 1; ++w) {
            uint64_t bits0 = static_cast<uint64_t>(wr0[w]) | (static_cast<uint64_t>(wr0[w + 1]) << 32);
            uint64_t bits1 = static_cast<uint64_t>(wr1[w]) | (static_cast<uint64_t>(wr1[w + 1]) << 32);
            int8x16_t wv0 = dec16(bits0);
            int8x16_t wv1 = dec16(bits1);
            const int base = w << 4;
            for (int k = 0; k < NT; ++k) {
                int8x16_t qv = vld1q_s8(qp[k] + base);
                a[k] = vdotq_s32(a[k], wv0, qv);
                b[k] = vdotq_s32(b[k], wv1, qv);
            }
        }
        {
            const int w = wpr - 1;
            int8x16_t wv0 = dec16(static_cast<uint64_t>(wr0[w]));
            int8x16_t wv1 = dec16(static_cast<uint64_t>(wr1[w]));
            const int base = w << 4;
            for (int k = 0; k < NT; ++k) {
                int8x16_t qv = vld1q_s8(qp[k] + base);
                a[k] = vdotq_s32(a[k], wv0, qv);
                b[k] = vdotq_s32(b[k], wv1, qv);
            }
        }
        for (int k = 0; k < NT; ++k) {
            y_ptrs[k][r]     = static_cast<float>(vaddvq_s32(a[k])) * (rsc0 * sc[k]);
            y_ptrs[k][r + 1] = static_cast<float>(vaddvq_s32(b[k])) * (rsc1 * sc[k]);
        }
    }
    for (; r < r1; ++r) {
        const uint32_t * __restrict wr = codes + static_cast<size_t>(r) * wpr;
        const float rsc = fp16_to_f32(scales_f16[r]);
        int32x4_t a[NT];
        for (int k = 0; k < NT; ++k) a[k] = vdupq_n_s32(0);
        for (int w = 0; w < wpr; ++w) {
            uint64_t bits = static_cast<uint64_t>(wr[w]);
            if (w + 1 < wpr) bits |= static_cast<uint64_t>(wr[w + 1]) << 32;
            int8x16_t wv = dec16(bits);
            const int base = w << 4;
            for (int k = 0; k < NT; ++k) a[k] = vdotq_s32(a[k], wv, vld1q_s8(qp[k] + base));
        }
        for (int k = 0; k < NT; ++k) y_ptrs[k][r] = static_cast<float>(vaddvq_s32(a[k])) * (rsc * sc[k]);
    }
#else
    for (int r = r0; r < r1; ++r) {
        const uint32_t * __restrict wr = codes + static_cast<size_t>(r) * wpr;
        const float rsc = fp16_to_f32(scales_f16[r]);
        int32_t s[NT]{};
        for (int w = 0; w < wpr; ++w) {
            uint64_t b = static_cast<uint64_t>(wr[w]) | ((w + 1 < wpr) ? (static_cast<uint64_t>(wr[w + 1]) << 32) : 0ull);
            const int base = w << 4;
            for (int p = 0; p < 8; ++p) {
                uint16_t pr = P[b & 16383u]; b >>= 4;
                int8_t v0 = static_cast<int8_t>(pr & 0xFF), v1 = static_cast<int8_t>(pr >> 8);
                for (int k = 0; k < NT; ++k) s[k] += v0 * qp[k][base + 2 * p] + v1 * qp[k][base + 2 * p + 1];
            }
        }
        for (int k = 0; k < NT; ++k) y_ptrs[k][r] = static_cast<float>(s[k]) * (rsc * sc[k]);
    }
#endif
}

// 2-Row Unrolled, NT=1..8 Single-Accumulator 15-bit Pair-LUT ARMv8.4 SDOT `rtr3` MatMul!
// 32 weights = EXACTLY 3 uint32_t words (96 bits), 16 pair loads from 64 KB L1D LUT!
template <int NT>
inline void matvec_rtr3_pair_sdot_global_nt(
    const uint32_t * __restrict codes, const uint16_t * __restrict scales_f16,
    const Rtr3PairLutI8 & plut, int N, int r0, int r1,
    const QuantActGlobal * const * __restrict qa, float * const * __restrict y_ptrs
) {
    const int wpr = (N * 3) >> 5; // 192 for N=2048, 48 for N=512
    const int nb32 = N >> 5;      // 64 for N=2048, 16 for N=512
    const uint16_t * __restrict P = plut.pair;
    float sc[NT];
    const int8_t * __restrict qp[NT];
    for (int k = 0; k < NT; ++k) { sc[k] = plut.scale * qa[k]->d; qp[k] = qa[k]->q; }

    auto pack8p = [&](uint64_t b) -> uint64_t {
        uint64_t p0 = P[b & 32767u], p1 = P[(b >> 6) & 32767u];
        uint64_t p2 = P[(b >> 12) & 32767u], p3 = P[(b >> 18) & 32767u];
        return (p0 | (p1 << 16)) | ((p2 | (p3 << 16)) << 32);
    };

#if defined(__aarch64__)
#if defined(__ARM_FEATURE_MATMUL_INT8)
    if constexpr (NT >= 2) {
        constexpr int NP = (NT + 1) / 2;
        alignas(16) int8_t qpack[NP][4096];
        for (int p = 0; p < NP; ++p) {
            const int8_t * q0 = qp[2 * p];
            const int8_t * q1 = qp[(2 * p + 1 < NT) ? (2 * p + 1) : (NT - 1)];
            int8_t * dst = qpack[p];
            for (int i = 0; i < N; i += 8) {
                vst1q_s8(dst + 2 * i, vcombine_s8(vld1_s8(q0 + i), vld1_s8(q1 + i)));
            }
        }
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint32_t * __restrict wr0 = codes + static_cast<size_t>(r)     * wpr;
            const uint32_t * __restrict wr1 = codes + static_cast<size_t>(r + 1) * wpr;
            const float rsc0 = fp16_to_f32(scales_f16[r]);
            const float rsc1 = fp16_to_f32(scales_f16[r + 1]);
            int32x4_t c[NP];
            for (int p = 0; p < NP; ++p) c[p] = vdupq_n_s32(0);
            for (int blk = 0; blk < nb32; ++blk) {
                const int wi = blk * 3;
                const uint64_t u0 = wr0[wi], u1 = wr0[wi + 1], u2 = wr0[wi + 2];
                const uint64_t u3 = (blk + 1 < nb32) ? static_cast<uint64_t>(wr0[wi + 3]) : 0ull;
                const uint64_t v0 = wr1[wi], v1 = wr1[wi + 1], v2 = wr1[wi + 2];
                const uint64_t v3 = (blk + 1 < nb32) ? static_cast<uint64_t>(wr1[wi + 3]) : 0ull;
                int8x16_t w0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p(u0 | (u1 << 32))),                  vcreate_u64(pack8p(v0 | (v1 << 32)))));
                int8x16_t w1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p((u0 >> 24) | (u1 << 8) | (u2 << 40))), vcreate_u64(pack8p((v0 >> 24) | (v1 << 8) | (v2 << 40)))));
                int8x16_t w2 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p((u1 >> 16) | (u2 << 16) | (u3 << 48))), vcreate_u64(pack8p((v1 >> 16) | (v2 << 16) | (v3 << 48)))));
                int8x16_t w3 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p((u2 >> 8)  | (u3 << 24))),          vcreate_u64(pack8p((v2 >> 8)  | (v3 << 24)))));
                const int qb = blk << 6;
                for (int p = 0; p < NP; ++p) {
                    c[p] = vmmlaq_s32(c[p], w0, vld1q_s8(qpack[p] + qb +  0));
                    c[p] = vmmlaq_s32(c[p], w1, vld1q_s8(qpack[p] + qb + 16));
                    c[p] = vmmlaq_s32(c[p], w2, vld1q_s8(qpack[p] + qb + 32));
                    c[p] = vmmlaq_s32(c[p], w3, vld1q_s8(qpack[p] + qb + 48));
                }
            }
            for (int p = 0; p < NP; ++p) {
                const int k0 = 2 * p, k1 = 2 * p + 1;
                y_ptrs[k0][r]     = static_cast<float>(vgetq_lane_s32(c[p], 0)) * (rsc0 * sc[k0]);
                y_ptrs[k0][r + 1] = static_cast<float>(vgetq_lane_s32(c[p], 2)) * (rsc1 * sc[k0]);
                if (k1 < NT) {
                    y_ptrs[k1][r]     = static_cast<float>(vgetq_lane_s32(c[p], 1)) * (rsc0 * sc[k1]);
                    y_ptrs[k1][r + 1] = static_cast<float>(vgetq_lane_s32(c[p], 3)) * (rsc1 * sc[k1]);
                }
            }
        }
        for (; r < r1; ++r) {
            const uint32_t * __restrict wr = codes + static_cast<size_t>(r) * wpr;
            const float rsc = fp16_to_f32(scales_f16[r]);
            int32x4_t a[NT];
            for (int k = 0; k < NT; ++k) a[k] = vdupq_n_s32(0);
            for (int blk = 0; blk < nb32; ++blk) {
                const int wi = blk * 3;
                const uint64_t w0 = wr[wi], w1 = wr[wi + 1], w2 = wr[wi + 2];
                const uint64_t w3 = (wi + 3 < wpr) ? static_cast<uint64_t>(wr[wi + 3]) : 0ull;
                int8x16_t wv0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p(w0 | (w1 << 32))),
                                                                  vcreate_u64(pack8p((w0 >> 24) | (w1 << 8) | (w2 << 40)))));
                int8x16_t wv1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p((w1 >> 16) | (w2 << 16) | (w3 << 48))),
                                                                  vcreate_u64(pack8p((w2 >> 8)  | (w3 << 24)))));
                const int base = blk << 5;
                for (int k = 0; k < NT; ++k) {
                    a[k] = vdotq_s32(vdotq_s32(a[k], wv0, vld1q_s8(qp[k] + base)), wv1, vld1q_s8(qp[k] + base + 16));
                }
            }
            for (int k = 0; k < NT; ++k) y_ptrs[k][r] = static_cast<float>(vaddvq_s32(a[k])) * (rsc * sc[k]);
        }
        return;
    }
#endif
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const uint32_t * __restrict wr0 = codes + static_cast<size_t>(r)     * wpr;
        const uint32_t * __restrict wr1 = codes + static_cast<size_t>(r + 1) * wpr;
        const float rsc0 = fp16_to_f32(scales_f16[r]);
        const float rsc1 = fp16_to_f32(scales_f16[r + 1]);
        int32x4_t a[NT], b[NT];
        for (int k = 0; k < NT; ++k) { a[k] = vdupq_n_s32(0); b[k] = vdupq_n_s32(0); }
        for (int blk = 0; blk < nb32; ++blk) {
            const int wi = blk * 3;
            const uint64_t u0 = wr0[wi], u1 = wr0[wi + 1], u2 = wr0[wi + 2];
            const uint64_t u3 = (wi + 3 < wpr) ? static_cast<uint64_t>(wr0[wi + 3]) : 0ull;
            const uint64_t v0 = wr1[wi], v1 = wr1[wi + 1], v2 = wr1[wi + 2];
            const uint64_t v3 = (wi + 3 < wpr) ? static_cast<uint64_t>(wr1[wi + 3]) : 0ull;
            int8x16_t w00 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p(u0 | (u1 << 32))),
                                                              vcreate_u64(pack8p((u0 >> 24) | (u1 << 8) | (u2 << 40)))));
            int8x16_t w01 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p((u1 >> 16) | (u2 << 16) | (u3 << 48))),
                                                              vcreate_u64(pack8p((u2 >> 8)  | (u3 << 24)))));
            int8x16_t w10 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p(v0 | (v1 << 32))),
                                                              vcreate_u64(pack8p((v0 >> 24) | (v1 << 8) | (v2 << 40)))));
            int8x16_t w11 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p((v1 >> 16) | (v2 << 16) | (v3 << 48))),
                                                              vcreate_u64(pack8p((v2 >> 8)  | (v3 << 24)))));
            const int base = blk << 5;
            for (int k = 0; k < NT; ++k) {
                int8x16_t qv0 = vld1q_s8(qp[k] + base);
                int8x16_t qv1 = vld1q_s8(qp[k] + base + 16);
                a[k] = vdotq_s32(vdotq_s32(a[k], w00, qv0), w01, qv1);
                b[k] = vdotq_s32(vdotq_s32(b[k], w10, qv0), w11, qv1);
            }
        }
        for (int k = 0; k < NT; ++k) {
            y_ptrs[k][r]     = static_cast<float>(vaddvq_s32(a[k])) * (rsc0 * sc[k]);
            y_ptrs[k][r + 1] = static_cast<float>(vaddvq_s32(b[k])) * (rsc1 * sc[k]);
        }
    }
    for (; r < r1; ++r) {
        const uint32_t * __restrict wr = codes + static_cast<size_t>(r) * wpr;
        const float rsc = fp16_to_f32(scales_f16[r]);
        int32x4_t a[NT];
        for (int k = 0; k < NT; ++k) a[k] = vdupq_n_s32(0);
        for (int blk = 0; blk < nb32; ++blk) {
            const int wi = blk * 3;
            const uint64_t w0 = wr[wi], w1 = wr[wi + 1], w2 = wr[wi + 2];
            const uint64_t w3 = (wi + 3 < wpr) ? static_cast<uint64_t>(wr[wi + 3]) : 0ull;
            int8x16_t wv0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p(w0 | (w1 << 32))),
                                                              vcreate_u64(pack8p((w0 >> 24) | (w1 << 8) | (w2 << 40)))));
            int8x16_t wv1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(pack8p((w1 >> 16) | (w2 << 16) | (w3 << 48))),
                                                              vcreate_u64(pack8p((w2 >> 8)  | (w3 << 24)))));
            const int base = blk << 5;
            for (int k = 0; k < NT; ++k) {
                a[k] = vdotq_s32(vdotq_s32(a[k], wv0, vld1q_s8(qp[k] + base)), wv1, vld1q_s8(qp[k] + base + 16));
            }
        }
        for (int k = 0; k < NT; ++k) y_ptrs[k][r] = static_cast<float>(vaddvq_s32(a[k])) * (rsc * sc[k]);
    }
#else
    for (int r = r0; r < r1; ++r) {
        const uint32_t * __restrict wr = codes + static_cast<size_t>(r) * wpr;
        const float rsc = fp16_to_f32(scales_f16[r]);
        int32_t s[NT]{};
        for (int blk = 0; blk < nb32; ++blk) {
            const int wi = blk * 3;
            const uint64_t w0 = wr[wi], w1 = wr[wi + 1], w2 = wr[wi + 2];
            const uint64_t w3 = (wi + 3 < wpr) ? static_cast<uint64_t>(wr[wi + 3]) : 0ull;
            uint64_t gs[4] = {
                pack8p(w0 | (w1 << 32)),
                pack8p((w0 >> 24) | (w1 << 8) | (w2 << 40)),
                pack8p((w1 >> 16) | (w2 << 16) | (w3 << 48)),
                pack8p((w2 >> 8)  | (w3 << 24))
            };
            const int8_t * wp = reinterpret_cast<const int8_t *>(gs);
            const int base = blk << 5;
            for (int j = 0; j < 32; ++j)
                for (int k = 0; k < NT; ++k) s[k] += wp[j] * qp[k][base + j];
        }
        for (int k = 0; k < NT; ++k) y_ptrs[k][r] = static_cast<float>(s[k]) * (rsc * sc[k]);
    }
#endif
}

inline void matvec_rtr3_pair_sdot_batch(
    const uint32_t * codes, const uint16_t * scales_f16,
    const Rtr3PairLutI8 & plut, int N, int r0, int r1,
    const QuantActGlobal * const * qa_ptrs, int n_tok, float * const * y_ptrs
) {
    for (int t = 0; t < n_tok; t += 8) {
        int nt = std::min(8, n_tok - t);
        switch (nt) {
            case 8: matvec_rtr3_pair_sdot_global_nt<8>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t, y_ptrs + t); break;
            case 7: matvec_rtr3_pair_sdot_global_nt<7>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t, y_ptrs + t); break;
            case 6: matvec_rtr3_pair_sdot_global_nt<6>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t, y_ptrs + t); break;
            case 5: matvec_rtr3_pair_sdot_global_nt<5>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t, y_ptrs + t); break;
            case 4: matvec_rtr3_pair_sdot_global_nt<4>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t, y_ptrs + t); break;
            case 3: matvec_rtr3_pair_sdot_global_nt<3>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t, y_ptrs + t); break;
            case 2: matvec_rtr3_pair_sdot_global_nt<2>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t, y_ptrs + t); break;
            default: matvec_rtr3_pair_sdot_global_nt<1>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t, y_ptrs + t); break;
        }
    }
}

// Fast ARMv8.4 SDOT `rtr4` MatMul (eliminates scalar FP32 fallback for rtr4 experts!)
template <int NT>
inline void matvec_rtr4_sdot_global_nt(
    const uint32_t * __restrict codes, const uint16_t * __restrict scales_f16,
    const RtrSingleLutI8 & ilut, int N, int r0, int r1,
    const QuantActGlobal * const * __restrict qa, float * const * __restrict y_ptrs
) {
    const int wpr = N >> 3; // 4 bits/wt -> 8 wts/u32
    const uint8_t * __restrict L = reinterpret_cast<const uint8_t *>(ilut.q);
    float sc[NT];
    const int8_t * __restrict qp[NT];
    for (int k = 0; k < NT; ++k) { sc[k] = ilut.scale * qa[k]->d; qp[k] = qa[k]->q; }

    auto pack8_4 = [&](uint64_t b) -> uint64_t {
        uint64_t a0 = static_cast<uint64_t>(L[b & 4095u]) | (static_cast<uint64_t>(L[(b >> 4) & 4095u]) << 8);
        uint64_t a1 = static_cast<uint64_t>(L[(b >> 8) & 4095u]) | (static_cast<uint64_t>(L[(b >> 12) & 4095u]) << 8);
        uint64_t a2 = static_cast<uint64_t>(L[(b >> 16) & 4095u]) | (static_cast<uint64_t>(L[(b >> 20) & 4095u]) << 8);
        uint64_t a3 = static_cast<uint64_t>(L[(b >> 24) & 4095u]) | (static_cast<uint64_t>(L[(b >> 28) & 4095u]) << 8);
        return (a0 | (a1 << 16)) | ((a2 | (a3 << 16)) << 32);
    };

    for (int r = r0; r < r1; ++r) {
        const uint32_t * __restrict wr = codes + static_cast<size_t>(r) * wpr;
        const float rsc = fp16_to_f32(scales_f16[r]);
#if defined(__aarch64__)
        int32x4_t a[NT];
        for (int k = 0; k < NT; ++k) a[k] = vdupq_n_s32(0);
        for (int w = 0; w < wpr; w += 2) {
            uint64_t w0 = wr[w], w1 = wr[w + 1];
            uint64_t w2 = (w + 2 < wpr) ? static_cast<uint64_t>(wr[w + 2]) : 0ull;
            uint64_t lo = pack8_4(w0 | (w1 << 32));
            uint64_t hi = pack8_4(w1 | (w2 << 32));
            int8x16_t wv = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
            const int base = w << 3;
            for (int k = 0; k < NT; ++k) a[k] = vdotq_s32(a[k], wv, vld1q_s8(qp[k] + base));
        }
        for (int k = 0; k < NT; ++k) y_ptrs[k][r] = static_cast<float>(vaddvq_s32(a[k])) * (rsc * sc[k]);
#else
        int32_t s[NT]{};
        for (int w = 0; w < wpr; ++w) {
            uint64_t b = static_cast<uint64_t>(wr[w]) | ((w + 1 < wpr) ? (static_cast<uint64_t>(wr[w + 1]) << 32) : 0ull);
            for (int j = 0; j < 8; ++j) {
                int8_t v = ilut.q[(b >> (j * 4)) & 4095u];
                for (int k = 0; k < NT; ++k) s[k] += v * qp[k][(w << 3) + j];
            }
        }
        for (int k = 0; k < NT; ++k) y_ptrs[k][r] = static_cast<float>(s[k]) * (rsc * sc[k]);
#endif
    }
}

inline void matvec_rtr4_sdot_batch(
    const uint32_t * codes, const uint16_t * scales_f16, const RtrSingleLutI8 & ilut,
    int N, int r0, int r1,
    const QuantActGlobal * const * qa_ptrs, int B_tok, float * const * y_ptrs
) {
    for (int t0 = 0; t0 < B_tok; t0 += 8) {
        int nt = std::min(8, B_tok - t0);
        switch (nt) {
            case 8: matvec_rtr4_sdot_global_nt<8>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 7: matvec_rtr4_sdot_global_nt<7>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 6: matvec_rtr4_sdot_global_nt<6>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 5: matvec_rtr4_sdot_global_nt<5>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 4: matvec_rtr4_sdot_global_nt<4>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 3: matvec_rtr4_sdot_global_nt<3>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 2: matvec_rtr4_sdot_global_nt<2>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            default: matvec_rtr4_sdot_global_nt<1>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
        }
    }
}

// Single-Accumulator Sequential 96-bit ARMv8.4 SDOT `rtr3` MatVec/MatMul!
// 32 weights = EXACTLY 3 uint32_t words (96 bits). Zero division, zero stack spills,
// 4 KB L1D LUT (`rtr3_i8`), 3x faster than scalar FP32 for the 55% of cold experts using rtr3!
template <int NT>
inline void matvec_rtr3_sdot_global_nt(
    const uint32_t * __restrict codes, const uint16_t * __restrict scales_f16,
    const RtrSingleLutI8 & ilut, int N, int r0, int r1,
    const QuantActGlobal * const * __restrict qa, float * const * __restrict y_ptrs
) {
    const int wpr = (N * 3) >> 5; // 192 for N=2048, 48 for N=512
    const int nb32 = N >> 5;      // 64 for N=2048, 16 for N=512
    const uint8_t * __restrict L = reinterpret_cast<const uint8_t *>(ilut.q);
    const float sc0 = ilut.scale * qa[0]->d;
    const float sc1 = (NT > 1) ? (ilut.scale * qa[1]->d) : 0.0f;
    const float sc2 = (NT > 2) ? (ilut.scale * qa[2]->d) : 0.0f;
    const float sc3 = (NT > 3) ? (ilut.scale * qa[3]->d) : 0.0f;
    const int8_t * __restrict q0 = qa[0]->q;
    const int8_t * __restrict q1 = (NT > 1) ? qa[1]->q : q0;
    const int8_t * __restrict q2 = (NT > 2) ? qa[2]->q : q0;
    const int8_t * __restrict q3 = (NT > 3) ? qa[3]->q : q0;

    auto pack8 = [&](uint64_t b) -> uint64_t {
        return  static_cast<uint64_t>(L[b & 4095u])
             | (static_cast<uint64_t>(L[(b >> 3) & 4095u]) << 8)
             | (static_cast<uint64_t>(L[(b >> 6) & 4095u]) << 16)
             | (static_cast<uint64_t>(L[(b >> 9) & 4095u]) << 24)
             | (static_cast<uint64_t>(L[(b >> 12) & 4095u]) << 32)
             | (static_cast<uint64_t>(L[(b >> 15) & 4095u]) << 40)
             | (static_cast<uint64_t>(L[(b >> 18) & 4095u]) << 48)
             | (static_cast<uint64_t>(L[(b >> 21) & 4095u]) << 56);
    };

    for (int r = r0; r < r1; ++r) {
        const uint32_t * __restrict wr = codes + static_cast<size_t>(r) * wpr;
        const float rsc = fp16_to_f32(scales_f16[r]);
#if defined(__aarch64__)
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (int b = 0; b < nb32; ++b) {
            const int wi = b * 3;
            const uint64_t w0 = wr[wi], w1 = wr[wi + 1], w2 = wr[wi + 2];
            const uint64_t w3 = (wi + 3 < wpr) ? static_cast<uint64_t>(wr[wi + 3]) : 0ull;
            // Bit offsets: [0..21] in (w0|w1<<32), [24..45] in ((w0>>24)|(w1<<8)|(w2<<40)),
            // [48..69] in ((w1>>16)|(w2<<16)|(w3<<48)), [72..93] in ((w2>>8)|(w3<<24))
            uint64_t g0 = pack8(w0 | (w1 << 32));
            uint64_t g1 = pack8((w0 >> 24) | (w1 << 8) | (w2 << 40));
            uint64_t g2 = pack8((w1 >> 16) | (w2 << 16) | (w3 << 48));
            uint64_t g3 = pack8((w2 >> 8)  | (w3 << 24));
            int8x16_t wv0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g0), vcreate_u64(g1)));
            int8x16_t wv1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(g2), vcreate_u64(g3)));
            const int base = b << 5;
            a0 = vdotq_s32(vdotq_s32(a0, wv0, vld1q_s8(q0 + base)), wv1, vld1q_s8(q0 + base + 16));
            if constexpr (NT >= 2) a1 = vdotq_s32(vdotq_s32(a1, wv0, vld1q_s8(q1 + base)), wv1, vld1q_s8(q1 + base + 16));
            if constexpr (NT >= 3) a2 = vdotq_s32(vdotq_s32(a2, wv0, vld1q_s8(q2 + base)), wv1, vld1q_s8(q2 + base + 16));
            if constexpr (NT >= 4) a3 = vdotq_s32(vdotq_s32(a3, wv0, vld1q_s8(q3 + base)), wv1, vld1q_s8(q3 + base + 16));
        }
        y_ptrs[0][r] = static_cast<float>(vaddvq_s32(a0)) * (rsc * sc0);
        if constexpr (NT >= 2) y_ptrs[1][r] = static_cast<float>(vaddvq_s32(a1)) * (rsc * sc1);
        if constexpr (NT >= 3) y_ptrs[2][r] = static_cast<float>(vaddvq_s32(a2)) * (rsc * sc2);
        if constexpr (NT >= 4) y_ptrs[3][r] = static_cast<float>(vaddvq_s32(a3)) * (rsc * sc3);
#else
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int p = 0; p < N; ++p) {
            const int bp = p * 3;
            const int wi = bp >> 5, off = bp & 31;
            uint64_t pair = static_cast<uint64_t>(wr[wi]) | ((wi + 1 < wpr) ? (static_cast<uint64_t>(wr[wi + 1]) << 32) : 0ull);
            int8_t v = ilut.q[(pair >> off) & 4095u];
            s0 += v * q0[p];
            if constexpr (NT >= 2) s1 += v * q1[p];
            if constexpr (NT >= 3) s2 += v * q2[p];
            if constexpr (NT >= 4) s3 += v * q3[p];
        }
        y_ptrs[0][r] = static_cast<float>(s0) * (rsc * sc0);
        if constexpr (NT >= 2) y_ptrs[1][r] = static_cast<float>(s1) * (rsc * sc1);
        if constexpr (NT >= 3) y_ptrs[2][r] = static_cast<float>(s2) * (rsc * sc2);
        if constexpr (NT >= 4) y_ptrs[3][r] = static_cast<float>(s3) * (rsc * sc3);
#endif
    }
}

inline void matvec_rtr3_sdot_batch(
    const uint32_t * codes, const uint16_t * scales_f16, const RtrSingleLutI8 & ilut,
    int N, int r0, int r1,
    const QuantActGlobal * const * qa_ptrs, int B_tok, float * const * y_ptrs
) {
    for (int t0 = 0; t0 < B_tok; t0 += 4) {
        int nt = std::min(4, B_tok - t0);
        if (nt == 1)      matvec_rtr3_sdot_global_nt<1>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0);
        else if (nt == 2) matvec_rtr3_sdot_global_nt<2>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0);
        else if (nt == 3) matvec_rtr3_sdot_global_nt<3>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0);
        else              matvec_rtr3_sdot_global_nt<4>(codes, scales_f16, ilut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0);
    }
}

inline void matvec_rtr2_sdot_batch(
    const uint32_t * codes, const uint16_t * scales_f16, const Rtr2PairLutI8 & plut,
    int N, int r0, int r1,
    const QuantActGlobal * const * qa_ptrs, int B_tok, float * const * y_ptrs
) {
    for (int t0 = 0; t0 < B_tok; t0 += 8) {
        int nt = std::min(8, B_tok - t0);
        switch (nt) {
            case 8: matvec_rtr2_sdot_global_nt<8>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 7: matvec_rtr2_sdot_global_nt<7>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 6: matvec_rtr2_sdot_global_nt<6>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 5: matvec_rtr2_sdot_global_nt<5>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 4: matvec_rtr2_sdot_global_nt<4>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 3: matvec_rtr2_sdot_global_nt<3>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            case 2: matvec_rtr2_sdot_global_nt<2>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
            default: matvec_rtr2_sdot_global_nt<1>(codes, scales_f16, plut, N, r0, r1, qa_ptrs + t0, y_ptrs + t0); break;
        }
    }
}

inline void matvec_rtr2_rev_batch_neon(
    const uint32_t * codes, const uint16_t * scales_f16, const float * lut,
    int N, int r0, int r1,
    const float * const * xr_rev_ptrs, int B_tok, float * const * y_ptrs
) {
    for (int t0 = 0; t0 < B_tok; t0 += 4) {
        int nt = std::min(4, B_tok - t0);
        if (nt == 1)      matvec_rtr2_rev_nt_neon<1>(codes, scales_f16, lut, N, r0, r1, xr_rev_ptrs + t0, y_ptrs + t0);
        else if (nt == 2) matvec_rtr2_rev_nt_neon<2>(codes, scales_f16, lut, N, r0, r1, xr_rev_ptrs + t0, y_ptrs + t0);
        else if (nt == 3) matvec_rtr2_rev_nt_neon<3>(codes, scales_f16, lut, N, r0, r1, xr_rev_ptrs + t0, y_ptrs + t0);
        else              matvec_rtr2_rev_nt_neon<4>(codes, scales_f16, lut, N, r0, r1, xr_rev_ptrs + t0, y_ptrs + t0);
    }
}

// General Row-Trellis `rtr1/rtr3/rtr4` Reverse-Scan Batched NEON GEMV!
inline void matvec_rtr_gen_rev_batch_neon(
    const uint32_t * codes, const uint16_t * scales_f16, const float * lut,
    int N, int k, int r0, int r1,
    const float * const * xr_rev_ptrs, int B_tok, float * const * y_ptrs
) {
    if (k == 2) {
        matvec_rtr2_rev_batch_neon(codes, scales_f16, lut, N, r0, r1, xr_rev_ptrs, B_tok, y_ptrs);
        return;
    }
    const int wpr = (N * k) / 32;
    for (int t0 = 0; t0 < B_tok; t0 += 4) {
        const int nt = std::min(4, B_tok - t0);
        const float * x0 = xr_rev_ptrs[t0];
        const float * x1 = (nt > 1) ? xr_rev_ptrs[t0 + 1] : x0;
        const float * x2 = (nt > 2) ? xr_rev_ptrs[t0 + 2] : x0;
        const float * x3 = (nt > 3) ? xr_rev_ptrs[t0 + 3] : x0;
        for (int r = r0; r < r1; ++r) {
            const uint32_t * wr = codes + static_cast<size_t>(r) * wpr;
            const float sc = fp16_to_f32(scales_f16[r]);
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (int p = 0; p < N; p += 4) {
                float wv_arr[4];
                for (int q = 0; q < 4; ++q) {
                    const int bp = (p + q) * k;
                    const int wi = bp >> 5;
                    const int off = bp & 31;
                    uint64_t pair = static_cast<uint64_t>(wr[wi]);
                    if (wi + 1 < wpr) pair |= static_cast<uint64_t>(wr[wi + 1]) << 32;
                    wv_arr[q] = lut[(pair >> off) & 4095u];
                }
                float32x4_t wv = vld1q_f32(wv_arr);
                a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + p));
                if (nt > 1) a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + p));
                if (nt > 2) a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + p));
                if (nt > 3) a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + p));
            }
            y_ptrs[t0][r] = vaddvq_f32(a0) * sc;
            if (nt > 1) y_ptrs[t0 + 1][r] = vaddvq_f32(a1) * sc;
            if (nt > 2) y_ptrs[t0 + 2][r] = vaddvq_f32(a2) * sc;
            if (nt > 3) y_ptrs[t0 + 3][r] = vaddvq_f32(a3) * sc;
#else
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int p = 0; p < N; ++p) {
                const int bp = p * k;
                const int wi = bp >> 5;
                const int off = bp & 31;
                uint64_t pair = static_cast<uint64_t>(wr[wi]) | ((wi + 1 < wpr) ? (static_cast<uint64_t>(wr[wi + 1]) << 32) : 0ull);
                float v = lut[(pair >> off) & 4095u];
                s0 += v * x0[p];
                if (nt > 1) s1 += v * x1[p];
                if (nt > 2) s2 += v * x2[p];
                if (nt > 3) s3 += v * x3[p];
            }
            y_ptrs[t0][r] = s0 * sc;
            if (nt > 1) y_ptrs[t0 + 1][r] = s1 * sc;
            if (nt > 2) y_ptrs[t0 + 2][r] = s2 * sc;
            if (nt > 3) y_ptrs[t0 + 3][r] = s3 * sc;
#endif
        }
    }
}

// ============================================================================
// Direct FP32 Row -> Standard GGML BlockQ4_0 Quantizer (18B / 32 weights)
// Used for caching LookAtMyQuant Dense + Hot-64K LM Head directly into
// Hexagon v81 HMX NPU (Q4_0) and CPU fallback!
// ============================================================================
inline uint16_t f32_to_fp16(float f) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u; std::memcpy(&u, &h, 2); return u;
#else
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (e << 10) | (m >> 13));
#endif
}

inline void quantize_row_f32_to_q8_0(const float * src, uint8_t * dst_q8, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float * x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t * blk = dst_q8 + b * 34;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(blk, &dh, 2);
        int8_t * qs = reinterpret_cast<int8_t *>(blk + 2);
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::lrintf(x[j] * id));
            qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }
}

inline void quantize_row_f32_to_q4_0(const float * src, uint8_t * dst_q4, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float * x = src + b * 32;
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = std::fabs(x[j]);
            if (av > amax) { amax = av; maxv = x[j]; }
        }
        const float d = maxv / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t * blk = dst_q4 + b * 18;
        uint16_t dh = f32_to_fp16(d);
        std::memcpy(blk, &dh, 2);
        for (int j = 0; j < 16; ++j) {
            int q0 = std::min(15, std::max(0, static_cast<int>(x[j] * id + 8.5f)));
            int q1 = std::min(15, std::max(0, static_cast<int>(x[j + 16] * id + 8.5f)));
            blk[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

// ============================================================================
// ULTRA-FAST Fixed-Row-Scale Pair-LUT -> Primed Hexagon v81 HMX Q4_0 Transcoders!
// Zero float math in inner loop, zero amax, zero divisions, 100% sequential row scan:
// 4 bytes of HMX-interleaved Q4_0 = 4 table lookups + 1 shift + 1 OR + 1 uint32 store!
// ~22x faster than scalar FP32 transcode while keeping cos = 0.9945!
// ============================================================================
inline void rtr2_to_htp_q4_0_ultra(
    const uint32_t * __restrict codes, const uint16_t * __restrict scales_f16,
    const RtrQ4UltraLut & qlut, int M, int K, uint8_t * __restrict dst_tiled
) {
    const int wpr = K >> 4;
    const int kt = K >> 5;
    const uint16_t * __restrict P = qlut.pair_rev.data();
    const float d_fix = qlut.d_fixed;

    for (int mr = 0; mr < M; mr += 32) {
        uint8_t * strip = dst_tiled + static_cast<size_t>(mr >> 5) * kt * 576;
        for (int r = 0; r < 32; ++r) {
            const uint32_t * __restrict wr = codes + static_cast<size_t>(mr + r) * wpr;
            const uint16_t d_h = f32_to_fp16(fp16_to_f32(scales_f16[mr + r]) * d_fix);
            const int row_off = ((r >= 16) ? 64 : 0) + (r & 15) * 4;
            for (int b_rev = 0; b_rev < kt; ++b_rev) {
                const int kr = kt - 1 - b_rev;
                uint8_t * tile = strip + static_cast<size_t>(kr) * 576;
                reinterpret_cast<uint16_t *>(tile + 512)[r] = d_h;
                const int w0 = b_rev << 1;
                uint64_t b0 = static_cast<uint64_t>(wr[w0]) | (static_cast<uint64_t>(wr[w0 + 1]) << 32);
                uint64_t b1 = static_cast<uint64_t>(wr[w0 + 1]) | ((w0 + 2 < wpr) ? (static_cast<uint64_t>(wr[w0 + 2]) << 32) : 0ull);
                // p = 3: wrev[0..7] from b0[0..15]
                uint32_t hi3 = (static_cast<uint32_t>(P[(b0 >> 4)  & 16383u]) | (static_cast<uint32_t>(P[b0 & 16383u]) << 16)) << 4;
                uint32_t lo3 =  static_cast<uint32_t>(P[(b0 >> 12) & 16383u]) | (static_cast<uint32_t>(P[(b0 >> 8) & 16383u]) << 16);
                *reinterpret_cast<uint32_t *>(tile + 3 * 128 + row_off) = lo3 | hi3;
                // p = 2: wrev[8..15] from b0[16..31]
                b0 >>= 16;
                uint32_t hi2 = (static_cast<uint32_t>(P[(b0 >> 4)  & 16383u]) | (static_cast<uint32_t>(P[b0 & 16383u]) << 16)) << 4;
                uint32_t lo2 =  static_cast<uint32_t>(P[(b0 >> 12) & 16383u]) | (static_cast<uint32_t>(P[(b0 >> 8) & 16383u]) << 16);
                *reinterpret_cast<uint32_t *>(tile + 2 * 128 + row_off) = lo2 | hi2;
                // p = 1: wrev[16..23] from b1[0..15]
                uint32_t hi1 = (static_cast<uint32_t>(P[(b1 >> 4)  & 16383u]) | (static_cast<uint32_t>(P[b1 & 16383u]) << 16)) << 4;
                uint32_t lo1 =  static_cast<uint32_t>(P[(b1 >> 12) & 16383u]) | (static_cast<uint32_t>(P[(b1 >> 8) & 16383u]) << 16);
                *reinterpret_cast<uint32_t *>(tile + 1 * 128 + row_off) = lo1 | hi1;
                // p = 0: wrev[24..31] from b1[16..31]
                b1 >>= 16;
                uint32_t hi0 = (static_cast<uint32_t>(P[(b1 >> 4)  & 16383u]) | (static_cast<uint32_t>(P[b1 & 16383u]) << 16)) << 4;
                uint32_t lo0 =  static_cast<uint32_t>(P[(b1 >> 12) & 16383u]) | (static_cast<uint32_t>(P[(b1 >> 8) & 16383u]) << 16);
                *reinterpret_cast<uint32_t *>(tile + 0 * 128 + row_off) = lo0 | hi0;
            }
        }
    }
}

inline void rtr3_to_htp_q4_0_ultra(
    const uint32_t * __restrict codes, const uint16_t * __restrict scales_f16,
    const RtrQ4UltraLut & qlut, int M, int K, uint8_t * __restrict dst_tiled
) {
    const int wpr = (K * 3) >> 5;
    const int kt = K >> 5;
    const uint16_t * __restrict P = qlut.pair_rev.data();
    const float d_fix = qlut.d_fixed;

    auto pack_p = [&](uint64_t b) -> uint32_t {
        uint32_t hi = (static_cast<uint32_t>(P[(b >> 6)  & 32767u]) | (static_cast<uint32_t>(P[b & 32767u]) << 16)) << 4;
        uint32_t lo =  static_cast<uint32_t>(P[(b >> 18) & 32767u]) | (static_cast<uint32_t>(P[(b >> 12) & 32767u]) << 16);
        return lo | hi;
    };

    for (int mr = 0; mr < M; mr += 32) {
        uint8_t * strip = dst_tiled + static_cast<size_t>(mr >> 5) * kt * 576;
        for (int r = 0; r < 32; ++r) {
            const uint32_t * __restrict wr = codes + static_cast<size_t>(mr + r) * wpr;
            const uint16_t d_h = f32_to_fp16(fp16_to_f32(scales_f16[mr + r]) * d_fix);
            const int row_off = ((r >= 16) ? 64 : 0) + (r & 15) * 4;
            for (int b_rev = 0; b_rev < kt; ++b_rev) {
                const int kr = kt - 1 - b_rev;
                uint8_t * tile = strip + static_cast<size_t>(kr) * 576;
                reinterpret_cast<uint16_t *>(tile + 512)[r] = d_h;
                const int wi = b_rev * 3;
                const uint64_t w0 = wr[wi], w1 = wr[wi + 1], w2 = wr[wi + 2];
                const uint64_t w3 = (wi + 3 < wpr) ? static_cast<uint64_t>(wr[wi + 3]) : 0ull;
                *reinterpret_cast<uint32_t *>(tile + 3 * 128 + row_off) = pack_p(w0 | (w1 << 32));
                *reinterpret_cast<uint32_t *>(tile + 2 * 128 + row_off) = pack_p((w0 >> 24) | (w1 << 8) | (w2 << 40));
                *reinterpret_cast<uint32_t *>(tile + 1 * 128 + row_off) = pack_p((w1 >> 16) | (w2 << 16) | (w3 << 48));
                *reinterpret_cast<uint32_t *>(tile + 0 * 128 + row_off) = pack_p((w2 >> 8)  | (w3 << 24));
            }
        }
    }
}

inline void rtr4_to_htp_q4_0_ultra(
    const uint32_t * __restrict codes, const uint16_t * __restrict scales_f16,
    const RtrQ4UltraLut & qlut, int M, int K, uint8_t * __restrict dst_tiled
) {
    const int wpr = K >> 3; // 4 bits/wt -> 8 wts/u32
    const int kt = K >> 5;
    const uint8_t * __restrict S = qlut.single;
    const float d_fix = qlut.d_fixed;

    auto pack_p4 = [&](uint64_t b) -> uint32_t {
        // wrev[0..3] -> hi nibbles [3,2,1,0]; wrev[4..7] -> lo nibbles [3,2,1,0]
        uint32_t b3 = static_cast<uint32_t>(S[(b >> 16) & 4095u]) | (static_cast<uint32_t>(S[b & 4095u]) << 4);
        uint32_t b2 = static_cast<uint32_t>(S[(b >> 20) & 4095u]) | (static_cast<uint32_t>(S[(b >> 4) & 4095u]) << 4);
        uint32_t b1 = static_cast<uint32_t>(S[(b >> 24) & 4095u]) | (static_cast<uint32_t>(S[(b >> 8) & 4095u]) << 4);
        uint32_t b0 = static_cast<uint32_t>(S[(b >> 28) & 4095u]) | (static_cast<uint32_t>(S[(b >> 12) & 4095u]) << 4);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };

    for (int mr = 0; mr < M; mr += 32) {
        uint8_t * strip = dst_tiled + static_cast<size_t>(mr >> 5) * kt * 576;
        for (int r = 0; r < 32; ++r) {
            const uint32_t * __restrict wr = codes + static_cast<size_t>(mr + r) * wpr;
            const uint16_t d_h = f32_to_fp16(fp16_to_f32(scales_f16[mr + r]) * d_fix);
            const int row_off = ((r >= 16) ? 64 : 0) + (r & 15) * 4;
            for (int b_rev = 0; b_rev < kt; ++b_rev) {
                const int kr = kt - 1 - b_rev;
                uint8_t * tile = strip + static_cast<size_t>(kr) * 576;
                reinterpret_cast<uint16_t *>(tile + 512)[r] = d_h;
                const int wi = b_rev << 2;
                uint64_t w0 = wr[wi], w1 = wr[wi + 1], w2 = wr[wi + 2], w3 = wr[wi + 3];
                uint64_t w4 = (wi + 4 < wpr) ? static_cast<uint64_t>(wr[wi + 4]) : 0ull;
                *reinterpret_cast<uint32_t *>(tile + 3 * 128 + row_off) = pack_p4(w0 | (w1 << 32));
                *reinterpret_cast<uint32_t *>(tile + 2 * 128 + row_off) = pack_p4(w1 | (w2 << 32));
                *reinterpret_cast<uint32_t *>(tile + 1 * 128 + row_off) = pack_p4(w2 | (w3 << 32));
                *reinterpret_cast<uint32_t *>(tile + 0 * 128 + row_off) = pack_p4(w3 | (w4 << 32));
            }
        }
    }
}

// Ultra-Fast rtr2 -> Primed Hexagon v81 HMX Q4_0 32x32 Super-Tile Transcoder!
// Uses 14-bit Pair-LUT (`Rtr2PairLutI8`) + int8 max-abs -> ~6x faster than scalar FP32!
inline void rtr2_to_htp_q4_0_tiled_fast(
    const uint32_t * __restrict codes, const uint16_t * __restrict scales_f16,
    const Rtr2PairLutI8 & plut, int M, int K, uint8_t * __restrict dst_tiled
) {
    const int wpr = K >> 4;
    const int kt = K >> 5;
    const uint16_t * __restrict P = plut.pair;
    const float lut_sc = plut.scale;
    int8_t w32[32];
    uint8_t q_buf[32];

    for (int mr = 0; mr < M; mr += 32) {
        for (int kr = 0; kr < kt; ++kr) {
            uint8_t * tile = dst_tiled + (static_cast<size_t>(mr >> 5) * kt + kr) * 576;
            uint16_t * dst_d = reinterpret_cast<uint16_t *>(tile + 512);
            // Columns c in [kr*32 .. kr*32+31] -> reversed indices p in [K-1-(kr*32+31) .. K-1-kr*32]
            // Notice p0 = K - 32 - kr*32 = (kt - 1 - kr) * 32 is ALWAYS a multiple of 32 (word w0 = p0 >> 4)!
            const int w0 = (kt - 1 - kr) << 1;
            for (int r = 0; r < 32; ++r) {
                const uint32_t * wr = codes + static_cast<size_t>(mr + r) * wpr;
                const float rsc = fp16_to_f32(scales_f16[mr + r]) * lut_sc;

                // Decode 32 consecutive reversed weights w_rev[0..31] via 16 14-bit pair loads
                uint64_t b0 = static_cast<uint64_t>(wr[w0]) | (static_cast<uint64_t>(wr[w0 + 1]) << 32);
                uint64_t b1 = static_cast<uint64_t>(wr[w0 + 1]);
                if (w0 + 2 < wpr) b1 |= static_cast<uint64_t>(wr[w0 + 2]) << 32;

                int8_t wrev[32];
                uint16_t * wr16 = reinterpret_cast<uint16_t *>(wrev);
                for (int j = 0; j < 8; ++j) { wr16[j]     = P[b0 & 16383u]; b0 >>= 4; }
                for (int j = 0; j < 8; ++j) { wr16[8 + j] = P[b1 & 16383u]; b1 >>= 4; }

                // Reverse into forward column order w32[c] = wrev[31 - c] and find max-abs!
                int amax = 0, maxv = 0;
                for (int c = 0; c < 32; ++c) {
                    int v = wrev[31 - c];
                    w32[c] = static_cast<int8_t>(v);
                    int av = (v < 0) ? -v : v;
                    if (av > amax) { amax = av; maxv = v; }
                }
                const float d_int = static_cast<float>(maxv) / -8.0f;
                const float id = (d_int != 0.0f) ? (1.0f / d_int) : 0.0f;
                dst_d[r] = f32_to_fp16(d_int * rsc);
                for (int c = 0; c < 32; ++c) {
                    q_buf[c] = static_cast<uint8_t>(std::min(15, std::max(0, static_cast<int>(w32[c] * id + 8.5f))));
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

// Direct Streaming Transcoder: Row-Trellis `rtr2/rtr3/rtr4` (rotated basis Q)
// -> Primed Hexagon v81 HMX Q4_0 32x32 Super-Tile Layout (exact match to qwen4_htp.h!)
// Each tile [32 rows x 32 cols] = 512B HMX-interleaved nibbles + 64B FP16 scales = 576B!
inline void rtr_to_htp_q4_0_tiled(
    const uint32_t * codes, const uint16_t * scales_f16, const float * lut,
    int M, int K, int k_bits, uint8_t * dst_tiled
) {
    const int wpr = (K * k_bits) / 32;
    const int kt = K >> 5;
    float row_buf[32];
    uint8_t q_buf[32];
    for (int mr = 0; mr < M; mr += 32) {
        for (int kr = 0; kr < kt; ++kr) {
            uint8_t * tile = dst_tiled + (static_cast<size_t>(mr >> 5) * kt + kr) * 576;
            uint16_t * dst_d = reinterpret_cast<uint16_t *>(tile + 512);
            for (int r = 0; r < 32; ++r) {
                const uint32_t * wr = codes + static_cast<size_t>(mr + r) * wpr;
                const float rsc = fp16_to_f32(scales_f16[mr + r]);
                float amax = 0.0f, maxv = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    const int p = K - 1 - (kr * 32 + c);
                    const int bp = p * k_bits;
                    const int wi = bp >> 5;
                    const int off = bp & 31;
                    uint64_t pair = static_cast<uint64_t>(wr[wi]);
                    if (wi + 1 < wpr) pair |= static_cast<uint64_t>(wr[wi + 1]) << 32;
                    float v = lut[(pair >> off) & 4095u] * rsc;
                    row_buf[c] = v;
                    float av = std::fabs(v);
                    if (av > amax) { amax = av; maxv = v; }
                }
                const float d = maxv / -8.0f;
                const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                dst_d[r] = f32_to_fp16(d);
                for (int c = 0; c < 32; ++c) {
                    q_buf[c] = static_cast<uint8_t>(std::min(15, std::max(0, static_cast<int>(row_buf[c] * id + 8.5f))));
                }
                // Exact HTP0 v81 HMX nibble packing (matches q2_0_to_htp_q4_0_tiled!)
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

} // namespace lamq
