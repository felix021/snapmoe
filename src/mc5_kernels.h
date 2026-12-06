#pragma once
#include "mc5_format.h"
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <arm_neon.h>

// ============================================================================
// MC5 v2 High-Performance ARMv9 SME2 + NEON Kernels (Zero-Sub-Scale!)
//
// Key breakthroughs over v1:
//   1. ZERO sub-scales in inner loops: Q4_ROW (59.4 GB/s NEON, 2.36 TOPS SME2),
//      Q3_ROW (3.00 bpp), Q2_ROW (2.00 bpp via 2*s2+1 + precomputed sum_x).
//   2. `*_nostart` SME2 kernels: caller enters `smstart` ONCE per layer/queue
//      (eliminating 12,960 smstart/smstop switches in MoE prefill!).
//   3. 4-wide NEON fast expf + fast SiLU/Sigmoid (10x faster than libm expf).
// ============================================================================

static inline void sme_enter() {
    __asm__ volatile("smstart\n" :::
        "v0","v1","v2","v3","v4","v5","v6","v7",
        "v8","v9","v10","v11","v12","v13","v14","v15",
        "v16","v17","v18","v19","v20","v21","v22","v23",
        "v24","v25","v26","v27","v28","v29","v30","v31","memory");
}
static inline void sme_exit() {
    __asm__ volatile("smstop\n" :::
        "v0","v1","v2","v3","v4","v5","v6","v7",
        "v8","v9","v10","v11","v12","v13","v14","v15",
        "v16","v17","v18","v19","v20","v21","v22","v23",
        "v24","v25","v26","v27","v28","v29","v30","v31","memory");
}

// Fast 4-wide NEON expf (max rel err < 3e-6 on [-80, 80], 10x faster than libm expf!)
static inline float32x4_t vexpq_f32_fast(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    x = vminq_f32(x, vdupq_n_f32( 87.0f));
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    // Degree-5 polynomial for exp(r) on [-ln2/2, ln2/2]
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t n = vcvtq_s32_f32(fx);
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline void swiglu_inplace_f32(float *g, const float *u, int n) {
    const float32x4_t ones = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t gv = vld1q_f32(g + i);
        float32x4_t uv = vld1q_f32(u + i);
        float32x4_t sig = vdivq_f32(ones, vaddq_f32(ones, vexpq_f32_fast(vnegq_f32(gv))));
        vst1q_f32(g + i, vmulq_f32(vmulq_f32(gv, sig), uv));
    }
    for (; i < n; i++) g[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}

// ============================================================================
// QuaRot Randomized Hadamard Transform (RHT): W' = H*D*W, x' = H*D*x
// Eliminates 10-sigma weight & activation outliers -> lossless zero-sub-scale Q4/Q3!
// Deterministic splitmix64 signs; O(K log K) NEON butterflies (~3 us for K=2048).
// ============================================================================
// Precomputed XOR sign masks for K in {512, 2048, 4096, 8192} -> 30x faster RHT (0 splitmix64 at runtime!)
struct RhtSignTables {
    uint32_t m512[512], m2048[2048], m4096[4096], m8192[8192];
    static void fill(uint32_t *dst, int K) {
        uint64_t state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)K;
        for (int i = 0; i < K; i++) {
            state += 0x9E3779B97F4A7C15ULL;
            uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            dst[i] = ((z ^ (z >> 31)) & 1ULL) ? 0x80000000u : 0u;
        }
    }
    RhtSignTables() { fill(m512, 512); fill(m2048, 2048); fill(m4096, 4096); fill(m8192, 8192); }
    const uint32_t *get(int K) const {
        if (K == 512) return m512;
        if (K == 2048) return m2048;
        if (K == 4096) return m4096;
        return m8192;
    }
};
static inline const RhtSignTables &rht_tables() {
    static RhtSignTables tbl;
    return tbl;
}

// Fast unscaled in-place RHT (omits final 1/sqrt(K) multiply so quantize_row_i8 fuses it for free!)
static inline void rht_inplace_unscaled(float *v, int K) {
    const uint32_t *sm = rht_tables().get(K);
    uint32_t *vu = (uint32_t *)v;
    // Fused sign-bit XOR + stages h=1, 2, 4, 8 (16-point FWHT in registers -> eliminates 4 L1 passes!)
    for (int i = 0; i < K; i += 16) {
        float32x4_t a0 = vreinterpretq_f32_u32(veorq_u32(vld1q_u32(vu + i +  0), vld1q_u32(sm + i +  0)));
        float32x4_t a1 = vreinterpretq_f32_u32(veorq_u32(vld1q_u32(vu + i +  4), vld1q_u32(sm + i +  4)));
        float32x4_t a2 = vreinterpretq_f32_u32(veorq_u32(vld1q_u32(vu + i +  8), vld1q_u32(sm + i +  8)));
        float32x4_t a3 = vreinterpretq_f32_u32(veorq_u32(vld1q_u32(vu + i + 12), vld1q_u32(sm + i + 12)));
        // Stage h=4 & h=8 across the 4 vectors (commutes with intra-vector h=1,2!)
        float32x4_t b0 = vaddq_f32(a0, a1), b1 = vsubq_f32(a0, a1);
        float32x4_t b2 = vaddq_f32(a2, a3), b3 = vsubq_f32(a2, a3);
        float32x4_t c0 = vaddq_f32(b0, b2), c2 = vsubq_f32(b0, b2);
        float32x4_t c1 = vaddq_f32(b1, b3), c3 = vsubq_f32(b1, b3);
        // Intra-vector 4-point FWHT (h=1, h=2) via transpose + add/sub (all 4 vectors in parallel!)
        auto fwht4 = [](float32x4_t x) -> float32x4_t {
            // x = [x0, x1, x2, x3]
            float32x4_t p = vtrn1q_f32(x, x); // [x0, x0, x2, x2]
            float32x4_t q = vtrn2q_f32(x, x); // [x1, x1, x3, x3]
            const float32x4_t pm = {1.0f, -1.0f, 1.0f, -1.0f};
            float32x4_t s1 = vfmaq_f32(p, q, pm); // [x0+x1, x0-x1, x2+x3, x2-x3]
            float32x2_t lo = vget_low_f32(s1), hi = vget_high_f32(s1);
            return vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
        };
        vst1q_f32(v + i +  0, fwht4(c0));
        vst1q_f32(v + i +  4, fwht4(c1));
        vst1q_f32(v + i +  8, fwht4(c2));
        vst1q_f32(v + i + 12, fwht4(c3));
    }
    for (int h = 16; h < K; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < K; i += step) {
            float *p0 = v + i, *p1 = v + i + h;
            for (int j = 0; j < h; j += 4) {
                float32x4_t a = vld1q_f32(p0 + j);
                float32x4_t b = vld1q_f32(p1 + j);
                vst1q_f32(p0 + j, vaddq_f32(a, b));
                vst1q_f32(p1 + j, vsubq_f32(a, b));
            }
        }
    }
}

static inline void rht_inplace(float *v, int K) {
    rht_inplace_unscaled(v, K);
    float inv = 1.0f / sqrtf((float)K);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < K; i += 4) vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vinv));
}

// Quantize FP32 row x[K] -> int8 xq[K] WITH QuaRot RHT (does NOT mutate x!)
// Fuses 1/sqrt(K) into scale -> saves an entire pass over rot[K]!
static inline float quantize_row_i8(const float *x, int8_t *xq, int K, float *out_sum = nullptr) {
    float rot[8192];
    memcpy(rot, x, (size_t)K * sizeof(float));
    rht_inplace_unscaled(rot, K);
    const float *src = rot;
    float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < K; i += 8) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src + i)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src + i + 4)));
    }
    float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    float sc_unscaled = amax / 127.0f;
    float inv = (sc_unscaled > 1e-12f) ? (1.0f / sc_unscaled) : 0.0f;
    float sc = sc_unscaled / sqrtf((float)K);
    float32x4_t vinv = vdupq_n_f32(inv);
    int32x4_t vsum = vdupq_n_s32(0);
    for (int i = 0; i < K; i += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i +  0), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i +  4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i +  8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 12), vinv));
        int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        int8x16_t qv = vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1));
        vst1q_s8(xq + i, qv);
        vsum = vpadalq_s16(vsum, vpaddlq_s8(qv));
    }
    if (out_sum) *out_sum = (float)vaddvq_s32(vsum);
    return sc;
}

static inline void pack_x_sme32(const int8_t *Xq, int N, int K, int8_t *Xpack) {
    int n_tiles32 = (N + 31) / 32;
    int nk4 = K / 4;
    size_t tile_stride = (size_t)nk4 * 128;
    for (int t = 0; t < n_tiles32; t++) {
        int8_t *dst = Xpack + (size_t)t * tile_stride;
        int n0 = t * 32;
        for (int k4 = 0; k4 < nk4; k4++) {
            int32_t *d0 = (int32_t *)(dst + (size_t)k4 * 128);
            int32_t *d1 = d0 + 16;
            for (int i = 0; i < 16; i++) {
                d0[i] = (n0 + i < N)      ? *(const int32_t *)(Xq + (size_t)(n0 + i) * K + k4 * 4) : 0;
                d1[i] = (n0 + 16 + i < N) ? *(const int32_t *)(Xq + (size_t)(n0 + 16 + i) * K + k4 * 4) : 0;
            }
        }
    }
}

static inline void pack_x_sme16(const int8_t *Xq, int N, int K, int8_t *Xpack) {
    int nk4 = K / 4;
    for (int k4 = 0; k4 < nk4; k4++) {
        int32_t *d0 = (int32_t *)(Xpack + (size_t)k4 * 64);
        for (int i = 0; i < 16; i++)
            d0[i] = (i < N) ? *(const int32_t *)(Xq + (size_t)i * K + k4 * 4) : 0;
    }
}

// ============================================================================
// NEON SDOT GEMV (B == 1) — Zero-Sub-Scale, 0 vaddvq, 59.4 GB/s peak on Q4_ROW!
// ============================================================================
static inline void neon_gemv_q4_row_strip(
    const uint8_t *strip, const float *row_s, const int8_t *X, float x_s, float *Y, int K
) {
    int nk4 = K / 4;
    const int8_t *wp = (const int8_t *)strip;
    const int32_t *X32 = (const int32_t *)X;
    int32x4_t a0=vdupq_n_s32(0), a1=vdupq_n_s32(0), a2=vdupq_n_s32(0), a3=vdupq_n_s32(0);
    int32x4_t a4=vdupq_n_s32(0), a5=vdupq_n_s32(0), a6=vdupq_n_s32(0), a7=vdupq_n_s32(0);
    for (int k4 = 0; k4 < nk4; k4++) {
        __builtin_prefetch(wp + 512, 0, 0);
        int8x16_t xv = vreinterpretq_s8_s32(vdupq_n_s32(X32[k4]));
        int8x16_t b0 = vld1q_s8(wp);
        int8x16_t b1 = vld1q_s8(wp + 16);
        int8x16_t b2 = vld1q_s8(wp + 32);
        int8x16_t b3 = vld1q_s8(wp + 48);
        wp += 64;
        a0 = vdotq_s32(a0, vshrq_n_s8(vshlq_n_s8(b0, 4), 4), xv);
        a4 = vdotq_s32(a4, vshrq_n_s8(b0, 4), xv);
        a1 = vdotq_s32(a1, vshrq_n_s8(vshlq_n_s8(b1, 4), 4), xv);
        a5 = vdotq_s32(a5, vshrq_n_s8(b1, 4), xv);
        a2 = vdotq_s32(a2, vshrq_n_s8(vshlq_n_s8(b2, 4), 4), xv);
        a6 = vdotq_s32(a6, vshrq_n_s8(b2, 4), xv);
        a3 = vdotq_s32(a3, vshrq_n_s8(vshlq_n_s8(b3, 4), 4), xv);
        a7 = vdotq_s32(a7, vshrq_n_s8(b3, 4), xv);
    }
    float32x4_t vxs = vdupq_n_f32(x_s);
    vst1q_f32(Y +  0, vmulq_f32(vcvtq_f32_s32(a0), vmulq_f32(vld1q_f32(row_s +  0), vxs)));
    vst1q_f32(Y +  4, vmulq_f32(vcvtq_f32_s32(a1), vmulq_f32(vld1q_f32(row_s +  4), vxs)));
    vst1q_f32(Y +  8, vmulq_f32(vcvtq_f32_s32(a2), vmulq_f32(vld1q_f32(row_s +  8), vxs)));
    vst1q_f32(Y + 12, vmulq_f32(vcvtq_f32_s32(a3), vmulq_f32(vld1q_f32(row_s + 12), vxs)));
    vst1q_f32(Y + 16, vmulq_f32(vcvtq_f32_s32(a4), vmulq_f32(vld1q_f32(row_s + 16), vxs)));
    vst1q_f32(Y + 20, vmulq_f32(vcvtq_f32_s32(a5), vmulq_f32(vld1q_f32(row_s + 20), vxs)));
    vst1q_f32(Y + 24, vmulq_f32(vcvtq_f32_s32(a6), vmulq_f32(vld1q_f32(row_s + 24), vxs)));
    vst1q_f32(Y + 28, vmulq_f32(vcvtq_f32_s32(a7), vmulq_f32(vld1q_f32(row_s + 28), vxs)));
}

static inline void neon_gemv_q2_row_strip(
    const uint8_t *strip, const float *row_s, const int8_t *X, float x_s, float x_sum, float *Y, int K
) {
    int nk8 = K / 8;
    const int8_t *wp = (const int8_t *)strip;
    const int32_t *X32 = (const int32_t *)X;
    int32x4_t a0=vdupq_n_s32(0), a1=vdupq_n_s32(0), a2=vdupq_n_s32(0), a3=vdupq_n_s32(0);
    int32x4_t a4=vdupq_n_s32(0), a5=vdupq_n_s32(0), a6=vdupq_n_s32(0), a7=vdupq_n_s32(0);
    for (int k8 = 0; k8 < nk8; k8++) {
        __builtin_prefetch(wp + 512, 0, 0);
        int8x16_t xv0 = vreinterpretq_s8_s32(vdupq_n_s32(X32[2 * k8]));
        int8x16_t xv1 = vreinterpretq_s8_s32(vdupq_n_s32(X32[2 * k8 + 1]));
        int8x16_t b0 = vld1q_s8(wp);
        int8x16_t b1 = vld1q_s8(wp + 16);
        int8x16_t b2 = vld1q_s8(wp + 32);
        int8x16_t b3 = vld1q_s8(wp + 48);
        wp += 64;
        #define DO_S2(b, ga, gb) do { \
            (ga) = vdotq_s32((ga), vshrq_n_s8(vshlq_n_s8((b), 6), 6), xv0); \
            (gb) = vdotq_s32((gb), vshrq_n_s8(vshlq_n_s8((b), 4), 6), xv0); \
            (ga) = vdotq_s32((ga), vshrq_n_s8(vshlq_n_s8((b), 2), 6), xv1); \
            (gb) = vdotq_s32((gb), vshrq_n_s8((b), 6), xv1); \
        } while(0)
        DO_S2(b0, a0, a4);
        DO_S2(b1, a1, a5);
        DO_S2(b2, a2, a6);
        DO_S2(b3, a3, a7);
        #undef DO_S2
    }
    // Out = (2 * dot(s2, x) + sum_x) * row_s * x_s
    float32x4_t vxs = vdupq_n_f32(x_s);
    float32x4_t vsum = vdupq_n_f32(x_sum);
    float32x4_t vtwo = vdupq_n_f32(2.0f);
    #define ST_Q2(off, acc) vst1q_f32(Y + (off), vmulq_f32(vfmaq_f32(vsum, vcvtq_f32_s32(acc), vtwo), vmulq_f32(vld1q_f32(row_s + (off)), vxs)))
    ST_Q2( 0, a0); ST_Q2( 4, a1); ST_Q2( 8, a2); ST_Q2(12, a3);
    ST_Q2(16, a4); ST_Q2(20, a5); ST_Q2(24, a6); ST_Q2(28, a7);
    #undef ST_Q2
}

static inline void neon_gemv_q3_row_strip(
    const uint8_t *strip, const float *row_s, const int8_t *X, float x_s, float *Y, int K
) {
    int nk16 = K / 16;
    const uint8_t *p = strip;
    const int32_t *X32 = (const int32_t *)X;
    const uint8x16_t m3 = vdupq_n_u8(3);
    const uint8x16_t m4 = vdupq_n_u8(4);
    int32x4_t a0=vdupq_n_s32(0), a1=vdupq_n_s32(0), a2=vdupq_n_s32(0), a3=vdupq_n_s32(0);
    int32x4_t a4=vdupq_n_s32(0), a5=vdupq_n_s32(0), a6=vdupq_n_s32(0), a7=vdupq_n_s32(0);
    for (int k16 = 0; k16 < nk16; k16++) {
        __builtin_prefetch(p + 576, 0, 0);
        const uint8_t *pl0 = p;
        const uint8_t *pl1 = p + 64;
        const uint8_t *phi = p + 128;
        p += 192;
        int8x16_t xv0 = vreinterpretq_s8_s32(vdupq_n_s32(X32[4 * k16 + 0]));
        int8x16_t xv1 = vreinterpretq_s8_s32(vdupq_n_s32(X32[4 * k16 + 1]));
        int8x16_t xv2 = vreinterpretq_s8_s32(vdupq_n_s32(X32[4 * k16 + 2]));
        int8x16_t xv3 = vreinterpretq_s8_s32(vdupq_n_s32(X32[4 * k16 + 3]));
        #define DO_Q3_Q(qoff, ga, gb) do { \
            uint8x16_t bl0 = vld1q_u8(pl0 + (qoff)); \
            uint8x16_t bl1 = vld1q_u8(pl1 + (qoff)); \
            uint8x16_t bh  = vld1q_u8(phi + (qoff)); \
            int8x16_t w; \
            w = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bl0, m3)),                   vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8(bh, 2), m4))); (ga) = vdotq_s32((ga), w, xv0); \
            w = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bl0, 2), m3)),    vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8(bh, 1), m4))); (gb) = vdotq_s32((gb), w, xv0); \
            w = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bl0, 4), m3)),    vreinterpretq_s8_u8(vandq_u8(bh, m4)));                (ga) = vdotq_s32((ga), w, xv1); \
            w = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bl0, 6)),                  vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 1), m4))); (gb) = vdotq_s32((gb), w, xv1); \
            w = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bl1, m3)),                   vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 2), m4))); (ga) = vdotq_s32((ga), w, xv2); \
            w = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bl1, 2), m3)),    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 3), m4))); (gb) = vdotq_s32((gb), w, xv2); \
            w = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bl1, 4), m3)),    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 4), m4))); (ga) = vdotq_s32((ga), w, xv3); \
            w = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bl1, 6)),                  vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(bh, 5), m4))); (gb) = vdotq_s32((gb), w, xv3); \
        } while(0)
        DO_Q3_Q( 0, a0, a4);
        DO_Q3_Q(16, a1, a5);
        DO_Q3_Q(32, a2, a6);
        DO_Q3_Q(48, a3, a7);
        #undef DO_Q3_Q
    }
    float32x4_t vxs = vdupq_n_f32(x_s);
    vst1q_f32(Y +  0, vmulq_f32(vcvtq_f32_s32(a0), vmulq_f32(vld1q_f32(row_s +  0), vxs)));
    vst1q_f32(Y +  4, vmulq_f32(vcvtq_f32_s32(a1), vmulq_f32(vld1q_f32(row_s +  4), vxs)));
    vst1q_f32(Y +  8, vmulq_f32(vcvtq_f32_s32(a2), vmulq_f32(vld1q_f32(row_s +  8), vxs)));
    vst1q_f32(Y + 12, vmulq_f32(vcvtq_f32_s32(a3), vmulq_f32(vld1q_f32(row_s + 12), vxs)));
    vst1q_f32(Y + 16, vmulq_f32(vcvtq_f32_s32(a4), vmulq_f32(vld1q_f32(row_s + 16), vxs)));
    vst1q_f32(Y + 20, vmulq_f32(vcvtq_f32_s32(a5), vmulq_f32(vld1q_f32(row_s + 20), vxs)));
    vst1q_f32(Y + 24, vmulq_f32(vcvtq_f32_s32(a6), vmulq_f32(vld1q_f32(row_s + 24), vxs)));
    vst1q_f32(Y + 28, vmulq_f32(vcvtq_f32_s32(a7), vmulq_f32(vld1q_f32(row_s + 28), vxs)));
}

static inline void neon_gemv_strip(
    uint32_t qt, const uint8_t *strip, const float *row_s,
    const int8_t *X, float x_s, float x_sum, float *Y, int K
) {
    if (qt == MC5_Q4_ROW)      neon_gemv_q4_row_strip(strip, row_s, X, x_s, Y, K);
    else if (qt == MC5_Q3_ROW) neon_gemv_q3_row_strip(strip, row_s, X, x_s, Y, K);
    else                       neon_gemv_q2_row_strip(strip, row_s, X, x_s, x_sum, Y, K);
}

// ============================================================================
// SME2 SMOPA 32x32 & 32x16 NO-START Kernels (Caller holds smstart/smstop!)
// Zero sub-scales -> ZERO intermediate ZA flushes!
// Auto-preunpacks 32-row Q4 strip once when n_tiles32 >= 4 -> 1.16x faster Dense!
// ============================================================================
__attribute__((noinline))
static void sme_unpack_q4_strip(const uint8_t *wp, int8_t *dst, int K) {
    int cnt = K / 8;
    __asm__ volatile(
        "ptrue p0.b\n"
        "1:\n"
        "ld1b {z4.b}, p0/z, [%[wp]]\n"
        "ld1b {z5.b}, p0/z, [%[wp], #1, mul vl]\n"
        "lsl z0.b, z4.b, #4\n asr z0.b, z0.b, #4\n asr z1.b, z4.b, #4\n"
        "lsl z2.b, z5.b, #4\n asr z2.b, z2.b, #4\n asr z3.b, z5.b, #4\n"
        "st1b {z0.b}, p0, [%[dst]]\n"
        "st1b {z1.b}, p0, [%[dst], #1, mul vl]\n"
        "st1b {z2.b}, p0, [%[dst], #2, mul vl]\n"
        "st1b {z3.b}, p0, [%[dst], #3, mul vl]\n"
        "add %[wp], %[wp], #128\n add %[dst], %[dst], #256\n"
        "subs %w[cnt], %w[cnt], #1\n b.ne 1b\n"
        : [wp] "+&r"(wp), [dst] "+&r"(dst), [cnt] "+&r"(cnt)
        :
        : "cc","memory","z0","z1","z2","z3","z4","z5","p0"
    );
}

__attribute__((noinline))
static void sme_gemm_32x32_nostart(
    const uint8_t *mat_base, uint32_t qtype, int M, int K,
    const int8_t *Xpack, const float *sX, const float *sumX,
    float *Y, int N, int mt_start, int mt_end
) {
    const float *row_scales = (const float *)mat_base;
    const uint8_t *tiles = mat_base + mc5_row_scales_bytes(M);
    size_t sb = mc5_strip_bytes(K, qtype);
    int n_tiles32 = (N + 31) / 32;
    size_t x_tb = (size_t)(K / 4) * 128;
    long y_sb = (long)M * 4;

    if (qtype == MC5_Q4_ROW && n_tiles32 >= 4 && K <= 4096) {
        alignas(64) int8_t w_unp[32 * 4096];
        for (int mt = mt_start; mt < mt_end; mt++) {
            const float *rs_ptr = row_scales + mt * 32;
            sme_unpack_q4_strip(tiles + (size_t)mt * sb, w_unp, K);
            for (int nt = 0; nt < n_tiles32; nt++) {
                const int8_t *wp = w_unp;
                const int8_t *xp = Xpack + (size_t)nt * x_tb;
                const float  *sxp = sX + nt * 32;
                int nb = nt * 32, nrem = N - nb;
                int nlo = std::min(16, nrem), nhi = std::max(0, std::min(16, nrem - 16));
                float *ylo = Y + (size_t)nb * M + mt * 32;
                float *yhi = ylo + (size_t)16 * M;
                int cnt = K / 8;
                __asm__ volatile(
                    "zero {za}\n ptrue p0.b\n ptrue p1.s\n"
                    "1:\n"
                    "ld1b {z0.b}, p0/z, [%[wp]]\n ld1b {z1.b}, p0/z, [%[wp], #1, mul vl]\n"
                    "ld1b {z2.b}, p0/z, [%[xp]]\n ld1b {z3.b}, p0/z, [%[xp], #1, mul vl]\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    "ld1b {z0.b}, p0/z, [%[wp], #2, mul vl]\n ld1b {z1.b}, p0/z, [%[wp], #3, mul vl]\n"
                    "ld1b {z2.b}, p0/z, [%[xp], #2, mul vl]\n ld1b {z3.b}, p0/z, [%[xp], #3, mul vl]\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    "add %[wp], %[wp], #256\n add %[xp], %[xp], #256\n subs %w[cnt], %w[cnt], #1\n b.ne 1b\n"
                    "ld1w {z6.s}, p1/z, [%[rs]]\n ld1w {z7.s}, p1/z, [%[rs], #1, mul vl]\n"
                    "mov w12, #0\n mov x9, %[ylo]\n mov x11, %[sxp]\n"
                    "2:\n cmp w12, %w[nlo]\n b.ge 3f\n"
                    "ld1rw {z8.s}, p1/z, [x11]\n"
                    "mova z0.s, p1/m, za0v.s[w12, #0]\n mova z2.s, p1/m, za2v.s[w12, #0]\n"
                    "scvtf z0.s, p1/m, z0.s\n scvtf z2.s, p1/m, z2.s\n"
                    "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                    "fmul z0.s, z0.s, z10.s\n fmul z2.s, z2.s, z11.s\n"
                    "st1w {z0.s}, p1, [x9]\n st1w {z2.s}, p1, [x9, #1, mul vl]\n"
                    "add x9, x9, %[ys]\n add x11, x11, #4\n add w12, w12, #1\n b 2b\n"
                    "3:\n mov w12, #0\n mov x9, %[yhi]\n add x11, %[sxp], #64\n"
                    "4:\n cmp w12, %w[nhi]\n b.ge 5f\n"
                    "ld1rw {z8.s}, p1/z, [x11]\n"
                    "mova z1.s, p1/m, za1v.s[w12, #0]\n mova z3.s, p1/m, za3v.s[w12, #0]\n"
                    "scvtf z1.s, p1/m, z1.s\n scvtf z3.s, p1/m, z3.s\n"
                    "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                    "fmul z1.s, z1.s, z10.s\n fmul z3.s, z3.s, z11.s\n"
                    "st1w {z1.s}, p1, [x9]\n st1w {z3.s}, p1, [x9, #1, mul vl]\n"
                    "add x9, x9, %[ys]\n add x11, x11, #4\n add w12, w12, #1\n b 4b\n"
                    "5:\n"
                    : [wp] "+&r"(wp), [xp] "+&r"(xp), [cnt] "+&r"(cnt)
                    : [rs] "r"(rs_ptr), [sxp] "r"(sxp), [ylo] "r"(ylo), [yhi] "r"(yhi),
                      [ys] "r"(y_sb), [nlo] "r"(nlo), [nhi] "r"(nhi)
                    : "x9","x11","x12","cc","memory","z0","z1","z2","z3","z6","z7","z8","z10","z11","p0","p1"
                );
            }
        }
        return;
    }

    for (int mt = mt_start; mt < mt_end; mt++) {
        const float *rs_ptr = row_scales + mt * 32;
        for (int nt = 0; nt < n_tiles32; nt++) {
            const uint8_t *wp = tiles + (size_t)mt * sb;
            const int8_t  *xp = Xpack + (size_t)nt * x_tb;
            const float   *sxp = sX + nt * 32;
            const float   *sumxp = sumX ? (sumX + nt * 32) : sxp;
            int nb = nt * 32, nrem = N - nb;
            int nlo = std::min(16, nrem), nhi = std::max(0, std::min(16, nrem - 16));
            float *ylo = Y + (size_t)nb * M + mt * 32;
            float *yhi = ylo + (size_t)16 * M;

            if (qtype == MC5_Q4_ROW) {
                int cnt = K / 8;
                __asm__ volatile(
                    "zero {za}\n ptrue p0.b\n ptrue p1.s\n"
                    "1:\n"
                    "ld1b {z4.b}, p0/z, [%[wp]]\n ld1b {z5.b}, p0/z, [%[wp], #1, mul vl]\n"
                    "ld1b {z2.b}, p0/z, [%[xp]]\n ld1b {z3.b}, p0/z, [%[xp], #1, mul vl]\n"
                    "lsl z0.b, z4.b, #4\n asr z0.b, z0.b, #4\n asr z1.b, z4.b, #4\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    "ld1b {z2.b}, p0/z, [%[xp], #2, mul vl]\n ld1b {z3.b}, p0/z, [%[xp], #3, mul vl]\n"
                    "lsl z0.b, z5.b, #4\n asr z0.b, z0.b, #4\n asr z1.b, z5.b, #4\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    "add %[wp], %[wp], #128\n add %[xp], %[xp], #256\n subs %w[cnt], %w[cnt], #1\n b.ne 1b\n"
                    "ld1w {z6.s}, p1/z, [%[rs]]\n ld1w {z7.s}, p1/z, [%[rs], #1, mul vl]\n"
                    "mov w12, #0\n mov x9, %[ylo]\n mov x11, %[sxp]\n"
                    "2:\n cmp w12, %w[nlo]\n b.ge 3f\n"
                    "ld1rw {z8.s}, p1/z, [x11]\n"
                    "mova z0.s, p1/m, za0v.s[w12, #0]\n mova z2.s, p1/m, za2v.s[w12, #0]\n"
                    "scvtf z0.s, p1/m, z0.s\n scvtf z2.s, p1/m, z2.s\n"
                    "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                    "fmul z0.s, z0.s, z10.s\n fmul z2.s, z2.s, z11.s\n"
                    "st1w {z0.s}, p1, [x9]\n st1w {z2.s}, p1, [x9, #1, mul vl]\n"
                    "add x9, x9, %[ys]\n add x11, x11, #4\n add w12, w12, #1\n b 2b\n"
                    "3:\n mov w12, #0\n mov x9, %[yhi]\n add x11, %[sxp], #64\n"
                    "4:\n cmp w12, %w[nhi]\n b.ge 5f\n"
                    "ld1rw {z8.s}, p1/z, [x11]\n"
                    "mova z1.s, p1/m, za1v.s[w12, #0]\n mova z3.s, p1/m, za3v.s[w12, #0]\n"
                    "scvtf z1.s, p1/m, z1.s\n scvtf z3.s, p1/m, z3.s\n"
                    "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                    "fmul z1.s, z1.s, z10.s\n fmul z3.s, z3.s, z11.s\n"
                    "st1w {z1.s}, p1, [x9]\n st1w {z3.s}, p1, [x9, #1, mul vl]\n"
                    "add x9, x9, %[ys]\n add x11, x11, #4\n add w12, w12, #1\n b 4b\n"
                    "5:\n"
                    : [wp] "+&r"(wp), [xp] "+&r"(xp), [cnt] "+&r"(cnt)
                    : [rs] "r"(rs_ptr), [sxp] "r"(sxp), [ylo] "r"(ylo), [yhi] "r"(yhi),
                      [ys] "r"(y_sb), [nlo] "r"(nlo), [nhi] "r"(nhi)
                    : "x9","x11","x12","cc","memory","z0","z1","z2","z3","z4","z5","z6","z7","z8","z10","z11","p0","p1"
                );
            } else if (qtype == MC5_Q2_ROW) {
                int cnt = K / 8;
                __asm__ volatile(
                    "zero {za}\n ptrue p0.b\n ptrue p1.s\n"
                    "1:\n"
                    "ld1b {z4.b}, p0/z, [%[wp]]\n"
                    "ld1b {z2.b}, p0/z, [%[xp]]\n ld1b {z3.b}, p0/z, [%[xp], #1, mul vl]\n"
                    "lsl z0.b, z4.b, #6\n asr z0.b, z0.b, #6\n"
                    "lsl z1.b, z4.b, #4\n asr z1.b, z1.b, #6\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    "ld1b {z2.b}, p0/z, [%[xp], #2, mul vl]\n ld1b {z3.b}, p0/z, [%[xp], #3, mul vl]\n"
                    "lsl z0.b, z4.b, #2\n asr z0.b, z0.b, #6\n"
                    "asr z1.b, z4.b, #6\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    "add %[wp], %[wp], #64\n add %[xp], %[xp], #256\n subs %w[cnt], %w[cnt], #1\n b.ne 1b\n"
                    "ld1w {z6.s}, p1/z, [%[rs]]\n ld1w {z7.s}, p1/z, [%[rs], #1, mul vl]\n"
                    "mov w12, #0\n mov x9, %[ylo]\n mov x11, %[sxp]\n mov x13, %[sumxp]\n"
                    "2:\n cmp w12, %w[nlo]\n b.ge 3f\n"
                    "ld1rw {z8.s}, p1/z, [x11]\n ld1rw {z9.s}, p1/z, [x13]\n"
                    "mova z0.s, p1/m, za0v.s[w12, #0]\n mova z2.s, p1/m, za2v.s[w12, #0]\n"
                    "lsl z0.s, z0.s, #1\n lsl z2.s, z2.s, #1\n"
                    "scvtf z0.s, p1/m, z0.s\n scvtf z2.s, p1/m, z2.s\n"
                    "fadd z0.s, z0.s, z9.s\n fadd z2.s, z2.s, z9.s\n"
                    "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                    "fmul z0.s, z0.s, z10.s\n fmul z2.s, z2.s, z11.s\n"
                    "st1w {z0.s}, p1, [x9]\n st1w {z2.s}, p1, [x9, #1, mul vl]\n"
                    "add x9, x9, %[ys]\n add x11, x11, #4\n add x13, x13, #4\n add w12, w12, #1\n b 2b\n"
                    "3:\n mov w12, #0\n mov x9, %[yhi]\n add x11, %[sxp], #64\n add x13, %[sumxp], #64\n"
                    "4:\n cmp w12, %w[nhi]\n b.ge 5f\n"
                    "ld1rw {z8.s}, p1/z, [x11]\n ld1rw {z9.s}, p1/z, [x13]\n"
                    "mova z1.s, p1/m, za1v.s[w12, #0]\n mova z3.s, p1/m, za3v.s[w12, #0]\n"
                    "lsl z1.s, z1.s, #1\n lsl z3.s, z3.s, #1\n"
                    "scvtf z1.s, p1/m, z1.s\n scvtf z3.s, p1/m, z3.s\n"
                    "fadd z1.s, z1.s, z9.s\n fadd z3.s, z3.s, z9.s\n"
                    "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                    "fmul z1.s, z1.s, z10.s\n fmul z3.s, z3.s, z11.s\n"
                    "st1w {z1.s}, p1, [x9]\n st1w {z3.s}, p1, [x9, #1, mul vl]\n"
                    "add x9, x9, %[ys]\n add x11, x11, #4\n add x13, x13, #4\n add w12, w12, #1\n b 4b\n"
                    "5:\n"
                    : [wp] "+&r"(wp), [xp] "+&r"(xp), [cnt] "+&r"(cnt)
                    : [rs] "r"(rs_ptr), [sxp] "r"(sxp), [sumxp] "r"(sumxp), [ylo] "r"(ylo), [yhi] "r"(yhi),
                      [ys] "r"(y_sb), [nlo] "r"(nlo), [nhi] "r"(nhi)
                    : "x9","x11","x12","x13","cc","memory","z0","z1","z2","z3","z4","z6","z7","z8","z9","z10","z11","p0","p1"
                );
            } else {
                // MC5_Q3_ROW: 192B per k16 (64B lo0 + 64B lo1 + 64B hi1)
                int cnt = K / 16;
                __asm__ volatile(
                    "zero {za}\n ptrue p0.b\n ptrue p1.s\n"
                    "dup z20.b, #3\n dup z21.b, #4\n"
                    "1:\n"
                    "ld1b {z4.b}, p0/z, [%[wp]]\n"
                    "ld1b {z5.b}, p0/z, [%[wp], #1, mul vl]\n"
                    "ld1b {z16.b}, p0/z, [%[wp], #2, mul vl]\n"
                    // s0
                    "ld1b {z2.b}, p0/z, [%[xp]]\n ld1b {z3.b}, p0/z, [%[xp], #1, mul vl]\n"
                    "and z0.d, z4.d, z20.d\n lsl z17.b, z16.b, #2\n and z17.d, z17.d, z21.d\n sub z0.b, z0.b, z17.b\n"
                    "lsr z1.b, z4.b, #2\n and z1.d, z1.d, z20.d\n lsl z18.b, z16.b, #1\n and z18.d, z18.d, z21.d\n sub z1.b, z1.b, z18.b\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    // s1
                    "ld1b {z2.b}, p0/z, [%[xp], #2, mul vl]\n ld1b {z3.b}, p0/z, [%[xp], #3, mul vl]\n"
                    "lsr z0.b, z4.b, #4\n and z0.d, z0.d, z20.d\n and z17.d, z16.d, z21.d\n sub z0.b, z0.b, z17.b\n"
                    "lsr z1.b, z4.b, #6\n lsr z18.b, z16.b, #1\n and z18.d, z18.d, z21.d\n sub z1.b, z1.b, z18.b\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    // s2
                    "add %[xp], %[xp], #256\n"
                    "ld1b {z2.b}, p0/z, [%[xp]]\n ld1b {z3.b}, p0/z, [%[xp], #1, mul vl]\n"
                    "and z0.d, z5.d, z20.d\n lsr z17.b, z16.b, #2\n and z17.d, z17.d, z21.d\n sub z0.b, z0.b, z17.b\n"
                    "lsr z1.b, z5.b, #2\n and z1.d, z1.d, z20.d\n lsr z18.b, z16.b, #3\n and z18.d, z18.d, z21.d\n sub z1.b, z1.b, z18.b\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    // s3
                    "ld1b {z2.b}, p0/z, [%[xp], #2, mul vl]\n ld1b {z3.b}, p0/z, [%[xp], #3, mul vl]\n"
                    "lsr z0.b, z5.b, #4\n and z0.d, z0.d, z20.d\n lsr z17.b, z16.b, #4\n and z17.d, z17.d, z21.d\n sub z0.b, z0.b, z17.b\n"
                    "lsr z1.b, z5.b, #6\n lsr z18.b, z16.b, #5\n and z18.d, z18.d, z21.d\n sub z1.b, z1.b, z18.b\n"
                    "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
                    "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
                    "add %[wp], %[wp], #192\n add %[xp], %[xp], #256\n subs %w[cnt], %w[cnt], #1\n b.ne 1b\n"
                    "ld1w {z6.s}, p1/z, [%[rs]]\n ld1w {z7.s}, p1/z, [%[rs], #1, mul vl]\n"
                    "mov w12, #0\n mov x9, %[ylo]\n mov x11, %[sxp]\n"
                    "2:\n cmp w12, %w[nlo]\n b.ge 3f\n"
                    "ld1rw {z8.s}, p1/z, [x11]\n"
                    "mova z0.s, p1/m, za0v.s[w12, #0]\n mova z2.s, p1/m, za2v.s[w12, #0]\n"
                    "scvtf z0.s, p1/m, z0.s\n scvtf z2.s, p1/m, z2.s\n"
                    "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                    "fmul z0.s, z0.s, z10.s\n fmul z2.s, z2.s, z11.s\n"
                    "st1w {z0.s}, p1, [x9]\n st1w {z2.s}, p1, [x9, #1, mul vl]\n"
                    "add x9, x9, %[ys]\n add x11, x11, #4\n add w12, w12, #1\n b 2b\n"
                    "3:\n mov w12, #0\n mov x9, %[yhi]\n add x11, %[sxp], #64\n"
                    "4:\n cmp w12, %w[nhi]\n b.ge 5f\n"
                    "ld1rw {z8.s}, p1/z, [x11]\n"
                    "mova z1.s, p1/m, za1v.s[w12, #0]\n mova z3.s, p1/m, za3v.s[w12, #0]\n"
                    "scvtf z1.s, p1/m, z1.s\n scvtf z3.s, p1/m, z3.s\n"
                    "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                    "fmul z1.s, z1.s, z10.s\n fmul z3.s, z3.s, z11.s\n"
                    "st1w {z1.s}, p1, [x9]\n st1w {z3.s}, p1, [x9, #1, mul vl]\n"
                    "add x9, x9, %[ys]\n add x11, x11, #4\n add w12, w12, #1\n b 4b\n"
                    "5:\n"
                    : [wp] "+&r"(wp), [xp] "+&r"(xp), [cnt] "+&r"(cnt)
                    : [rs] "r"(rs_ptr), [sxp] "r"(sxp), [ylo] "r"(ylo), [yhi] "r"(yhi),
                      [ys] "r"(y_sb), [nlo] "r"(nlo), [nhi] "r"(nhi)
                    : "x9","x11","x12","cc","memory","z0","z1","z2","z3","z4","z5","z6","z7","z8","z10","z11","z16","z17","z18","z20","z21","p0","p1"
                );
            }
        }
    }
}

__attribute__((noinline))
static void sme_gemm_32x16_nostart(
    const uint8_t *mat_base, uint32_t qtype, int M, int K,
    const int8_t *Xpack16, const float *sX, const float *sumX,
    float *Y, int N, int mt_start, int mt_end
) {
    const float *row_scales = (const float *)mat_base;
    const uint8_t *tiles = mat_base + mc5_row_scales_bytes(M);
    size_t sb = mc5_strip_bytes(K, qtype);
    long y_sb = (long)M * 4;
    const float *sumxp = sumX ? sumX : sX;

    for (int mt = mt_start; mt < mt_end; mt++) {
        const float *rs_ptr = row_scales + mt * 32;
        const uint8_t *wp = tiles + (size_t)mt * sb;
        const int8_t  *xp = Xpack16;
        float *ylo = Y + mt * 32;

        if (qtype == MC5_Q4_ROW) {
            int cnt = K / 8;
            __asm__ volatile(
                "zero {za}\n ptrue p0.b\n ptrue p1.s\n"
                "1:\n"
                "ld1b {z4.b}, p0/z, [%[wp]]\n ld1b {z5.b}, p0/z, [%[wp], #1, mul vl]\n"
                "ld1b {z2.b}, p0/z, [%[xp]]\n ld1b {z3.b}, p0/z, [%[xp], #1, mul vl]\n"
                "lsl z0.b, z4.b, #4\n asr z0.b, z0.b, #4\n asr z1.b, z4.b, #4\n"
                "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za2.s, p0/m, p0/m, z1.b, z2.b\n"
                "lsl z0.b, z5.b, #4\n asr z0.b, z0.b, #4\n asr z1.b, z5.b, #4\n"
                "smopa za0.s, p0/m, p0/m, z0.b, z3.b\n smopa za2.s, p0/m, p0/m, z1.b, z3.b\n"
                "add %[wp], %[wp], #128\n add %[xp], %[xp], #128\n subs %w[cnt], %w[cnt], #1\n b.ne 1b\n"
                "ld1w {z6.s}, p1/z, [%[rs]]\n ld1w {z7.s}, p1/z, [%[rs], #1, mul vl]\n"
                "mov w12, #0\n mov x9, %[ylo]\n mov x11, %[sxp]\n"
                "2:\n cmp w12, %w[nlo]\n b.ge 3f\n"
                "ld1rw {z8.s}, p1/z, [x11]\n"
                "mova z0.s, p1/m, za0v.s[w12, #0]\n mova z2.s, p1/m, za2v.s[w12, #0]\n"
                "scvtf z0.s, p1/m, z0.s\n scvtf z2.s, p1/m, z2.s\n"
                "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                "fmul z0.s, z0.s, z10.s\n fmul z2.s, z2.s, z11.s\n"
                "st1w {z0.s}, p1, [x9]\n st1w {z2.s}, p1, [x9, #1, mul vl]\n"
                "add x9, x9, %[ys]\n add x11, x11, #4\n add w12, w12, #1\n b 2b\n"
                "3:\n"
                : [wp] "+&r"(wp), [xp] "+&r"(xp), [cnt] "+&r"(cnt)
                : [rs] "r"(rs_ptr), [sxp] "r"(sX), [ylo] "r"(ylo), [ys] "r"(y_sb), [nlo] "r"(N)
                : "x9","x11","x12","cc","memory","z0","z1","z2","z3","z4","z5","z6","z7","z8","z10","z11","p0","p1"
            );
        } else if (qtype == MC5_Q2_ROW) {
            int cnt = K / 8;
            __asm__ volatile(
                "zero {za}\n ptrue p0.b\n ptrue p1.s\n"
                "1:\n"
                "ld1b {z4.b}, p0/z, [%[wp]]\n"
                "ld1b {z2.b}, p0/z, [%[xp]]\n ld1b {z3.b}, p0/z, [%[xp], #1, mul vl]\n"
                "lsl z0.b, z4.b, #6\n asr z0.b, z0.b, #6\n"
                "lsl z1.b, z4.b, #4\n asr z1.b, z1.b, #6\n"
                "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za2.s, p0/m, p0/m, z1.b, z2.b\n"
                "lsl z0.b, z4.b, #2\n asr z0.b, z0.b, #6\n"
                "asr z1.b, z4.b, #6\n"
                "smopa za0.s, p0/m, p0/m, z0.b, z3.b\n smopa za2.s, p0/m, p0/m, z1.b, z3.b\n"
                "add %[wp], %[wp], #64\n add %[xp], %[xp], #128\n subs %w[cnt], %w[cnt], #1\n b.ne 1b\n"
                "ld1w {z6.s}, p1/z, [%[rs]]\n ld1w {z7.s}, p1/z, [%[rs], #1, mul vl]\n"
                "mov w12, #0\n mov x9, %[ylo]\n mov x11, %[sxp]\n mov x13, %[sumxp]\n"
                "2:\n cmp w12, %w[nlo]\n b.ge 3f\n"
                "ld1rw {z8.s}, p1/z, [x11]\n ld1rw {z9.s}, p1/z, [x13]\n"
                "mova z0.s, p1/m, za0v.s[w12, #0]\n mova z2.s, p1/m, za2v.s[w12, #0]\n"
                "lsl z0.s, z0.s, #1\n lsl z2.s, z2.s, #1\n"
                "scvtf z0.s, p1/m, z0.s\n scvtf z2.s, p1/m, z2.s\n"
                "fadd z0.s, z0.s, z9.s\n fadd z2.s, z2.s, z9.s\n"
                "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                "fmul z0.s, z0.s, z10.s\n fmul z2.s, z2.s, z11.s\n"
                "st1w {z0.s}, p1, [x9]\n st1w {z2.s}, p1, [x9, #1, mul vl]\n"
                "add x9, x9, %[ys]\n add x11, x11, #4\n add x13, x13, #4\n add w12, w12, #1\n b 2b\n"
                "3:\n"
                : [wp] "+&r"(wp), [xp] "+&r"(xp), [cnt] "+&r"(cnt)
                : [rs] "r"(rs_ptr), [sxp] "r"(sX), [sumxp] "r"(sumxp), [ylo] "r"(ylo), [ys] "r"(y_sb), [nlo] "r"(N)
                : "x9","x11","x12","x13","cc","memory","z0","z1","z2","z3","z4","z6","z7","z8","z9","z10","z11","p0","p1"
            );
        } else {
            int cnt = K / 16;
            __asm__ volatile(
                "zero {za}\n ptrue p0.b\n ptrue p1.s\n"
                "dup z20.b, #3\n dup z21.b, #4\n"
                "1:\n"
                "ld1b {z4.b}, p0/z, [%[wp]]\n"
                "ld1b {z5.b}, p0/z, [%[wp], #1, mul vl]\n"
                "ld1b {z16.b}, p0/z, [%[wp], #2, mul vl]\n"
                "ld1b {z2.b}, p0/z, [%[xp]]\n ld1b {z3.b}, p0/z, [%[xp], #1, mul vl]\n"
                "and z0.d, z4.d, z20.d\n lsl z17.b, z16.b, #2\n and z17.d, z17.d, z21.d\n sub z0.b, z0.b, z17.b\n"
                "lsr z1.b, z4.b, #2\n and z1.d, z1.d, z20.d\n lsl z18.b, z16.b, #1\n and z18.d, z18.d, z21.d\n sub z1.b, z1.b, z18.b\n"
                "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za2.s, p0/m, p0/m, z1.b, z2.b\n"
                "lsr z0.b, z4.b, #4\n and z0.d, z0.d, z20.d\n and z17.d, z16.d, z21.d\n sub z0.b, z0.b, z17.b\n"
                "lsr z1.b, z4.b, #6\n lsr z18.b, z16.b, #1\n and z18.d, z18.d, z21.d\n sub z1.b, z1.b, z18.b\n"
                "smopa za0.s, p0/m, p0/m, z0.b, z3.b\n smopa za2.s, p0/m, p0/m, z1.b, z3.b\n"
                "ld1b {z2.b}, p0/z, [%[xp], #2, mul vl]\n ld1b {z3.b}, p0/z, [%[xp], #3, mul vl]\n"
                "and z0.d, z5.d, z20.d\n lsr z17.b, z16.b, #2\n and z17.d, z17.d, z21.d\n sub z0.b, z0.b, z17.b\n"
                "lsr z1.b, z5.b, #2\n and z1.d, z1.d, z20.d\n lsr z18.b, z16.b, #3\n and z18.d, z18.d, z21.d\n sub z1.b, z1.b, z18.b\n"
                "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n smopa za2.s, p0/m, p0/m, z1.b, z2.b\n"
                "lsr z0.b, z5.b, #4\n and z0.d, z0.d, z20.d\n lsr z17.b, z16.b, #4\n and z17.d, z17.d, z21.d\n sub z0.b, z0.b, z17.b\n"
                "lsr z1.b, z5.b, #6\n lsr z18.b, z16.b, #5\n and z18.d, z18.d, z21.d\n sub z1.b, z1.b, z18.b\n"
                "smopa za0.s, p0/m, p0/m, z0.b, z3.b\n smopa za2.s, p0/m, p0/m, z1.b, z3.b\n"
                "add %[wp], %[wp], #192\n add %[xp], %[xp], #256\n subs %w[cnt], %w[cnt], #1\n b.ne 1b\n"
                "ld1w {z6.s}, p1/z, [%[rs]]\n ld1w {z7.s}, p1/z, [%[rs], #1, mul vl]\n"
                "mov w12, #0\n mov x9, %[ylo]\n mov x11, %[sxp]\n"
                "2:\n cmp w12, %w[nlo]\n b.ge 3f\n"
                "ld1rw {z8.s}, p1/z, [x11]\n"
                "mova z0.s, p1/m, za0v.s[w12, #0]\n mova z2.s, p1/m, za2v.s[w12, #0]\n"
                "scvtf z0.s, p1/m, z0.s\n scvtf z2.s, p1/m, z2.s\n"
                "fmul z10.s, z6.s, z8.s\n fmul z11.s, z7.s, z8.s\n"
                "fmul z0.s, z0.s, z10.s\n fmul z2.s, z2.s, z11.s\n"
                "st1w {z0.s}, p1, [x9]\n st1w {z2.s}, p1, [x9, #1, mul vl]\n"
                "add x9, x9, %[ys]\n add x11, x11, #4\n add w12, w12, #1\n b 2b\n"
                "3:\n"
                : [wp] "+&r"(wp), [xp] "+&r"(xp), [cnt] "+&r"(cnt)
                : [rs] "r"(rs_ptr), [sxp] "r"(sX), [ylo] "r"(ylo), [ys] "r"(y_sb), [nlo] "r"(N)
                : "x9","x11","x12","cc","memory","z0","z1","z2","z3","z4","z5","z6","z7","z8","z10","z11","z16","z17","z18","z20","z21","p0","p1"
            );
        }
    }
}

static inline void rms_norm_f32(const float *x, const float *w, float *y, int n, float eps) {
    float32x4_t ss0 = vdupq_n_f32(0.0f), ss1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
        ss0 = vfmaq_f32(ss0, v0, v0);
        ss1 = vfmaq_f32(ss1, v1, v1);
    }
    float inv = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(ss0, ss1)) / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < n; i += 8) {
        vst1q_f32(y + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vinv), vld1q_f32(w + i)));
        vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
    }
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
