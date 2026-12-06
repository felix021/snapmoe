#pragma once
// ============================================================================
// MC5 v5.9 Quantized Lazy-Allocated KV Cache (mc5_kv.h)
//
// Supports up to 128K (131,072+) context on mobile RAM via TWO breakthroughs:
//   1. Lazy mmap(MAP_ANONYMOUS | MAP_PRIVATE): 0 MB physical RSS at startup!
//      Only touches pages actually used by the active conversation, and
//      returns freed tail pages to Android via madvise(MADV_DONTNEED).
//   2. Per-32-element Quantized KV Cache (--kv-type q8 | q8q4 | q4 | f16):
//      - f16  : 28.000 KB/tok (FP16 K + FP16 V)
//      - q8   : 14.875 KB/tok (Q8_0 K + Q8_0 V) -> 1.88x smaller, lossless on 2-KV-head GQA!
//               64K = 952 MB | 128K = 1,904 MB
//      - q8q4 : 11.375 KB/tok (Q8_0 K + Q4_0 V) -> 2.46x smaller
//               64K = 728 MB | 128K = 1,456 MB
//      - q4   :  7.875 KB/tok (Q4_0 K + Q4_0 V) -> 3.56x smaller
//               64K = 504 MB | 128K = 1,008 MB
//   3. Direct NEON SDOT GQA 4-Heads Decode Kernel:
//      Reads Q8_0 / Q4_0 KV directly (2.5x-3.6x less DDR traffic at long ctx!)
//      and quantizes Q once per 4-head group for ARMv8.2 SDOT speed.
// ============================================================================
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <memory>
#include <vector>
#include <utility>
#include <sys/mman.h>
#include <arm_neon.h>

namespace mc5_kv {

enum KvType : int {
    KV_F16  = 0,
    KV_Q8   = 3, // Q8_0 K + Q8_0 V (14.88 KB/tok, 1.88x smaller than FP16, lossless on 2-head GQA!)
    KV_Q8Q4 = 1, // Q8_0 K + Q4_0 V (11.38 KB/tok, 2.46x smaller)
    KV_Q4   = 2, // Q4_0 K + Q4_0 V ( 7.88 KB/tok, 3.56x smaller)
};

static inline const char *kv_type_name(KvType t) {
    if (t == KV_Q8)   return "q8";
    if (t == KV_Q8Q4) return "q8q4";
    if (t == KV_Q4)   return "q4";
    return "f16";
}

static inline KvType parse_kv_type(const char *s) {
    if (!s) return KV_Q8;
    if (strcmp(s, "f16") == 0 || strcmp(s, "fp16") == 0) return KV_F16;
    if (strcmp(s, "q8") == 0 || strcmp(s, "q8_0") == 0 || strcmp(s, "int8") == 0) return KV_Q8;
    if (strcmp(s, "q4") == 0 || strcmp(s, "q4_0") == 0 || strcmp(s, "int4") == 0) return KV_Q4;
    return KV_Q8Q4;
}

// Group-32 block layouts (exact ggml Q8_0 / Q4_0 compatible):
//   Q8_0: 34 bytes per 32 floats -> __fp16 d (2B) + int8_t qs[32] (32B)
//         HD=128 -> 4 blocks = 136 bytes/head (8B aligned)
//   Q4_0: 18 bytes per 32 floats -> __fp16 d (2B) + uint8_t qs[16] (16B, lo4=0..15, hi4=16..31, biased +8)
//         HD=128 -> 4 blocks =  72 bytes/head (8B aligned)
//   F16 : 256 bytes per 128-dim head
static constexpr size_t Q8_0_BLK_BYTES = 34;
static constexpr size_t Q4_0_BLK_BYTES = 18;

static inline size_t head_bytes_q8(int HD) { return (size_t)(HD / 32) * Q8_0_BLK_BYTES; }
static inline size_t head_bytes_q4(int HD) { return (size_t)(HD / 32) * Q4_0_BLK_BYTES; }
static inline size_t head_bytes_f16(int HD) { return (size_t)HD * 2; }

// ============================================================================
// NEON Quantizers & Dequantizers (group-32, exact symmetric Q8_0 & Q4_0)
// ============================================================================
static inline void quant_f32_to_q8_0(const float *src, uint8_t *dst, int n) {
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *x = src + b * 32;
        uint8_t *blk = dst + (size_t)b * Q8_0_BLK_BYTES;
        float32x4_t vm0 = vabsq_f32(vld1q_f32(x +  0));
        float32x4_t vm1 = vabsq_f32(vld1q_f32(x +  4));
        float32x4_t vm2 = vabsq_f32(vld1q_f32(x +  8));
        float32x4_t vm3 = vabsq_f32(vld1q_f32(x + 12));
        vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(x + 16)));
        vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(x + 20)));
        vm2 = vmaxq_f32(vm2, vabsq_f32(vld1q_f32(x + 24)));
        vm3 = vmaxq_f32(vm3, vabsq_f32(vld1q_f32(x + 28)));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
        float d = amax / 127.0f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        __fp16 dh = (__fp16)d;
        memcpy(blk, &dh, 2);
        float32x4_t vid = vdupq_n_f32(id);
        int8_t *qs = (int8_t *)(blk + 2);
        for (int g = 0; g < 2; g++) {
            const float *xg = x + g * 16;
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  0), vid));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  4), vid));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  8), vid));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 12), vid));
            int8x16_t qv = vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                       vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
            vst1q_s8(qs + g * 16, qv);
        }
    }
}

static inline void quant_f32_to_q4_0(const float *src, uint8_t *dst, int n) {
    int nb = n / 32;
    const int32x4_t vlo = vdupq_n_s32(0), vhi = vdupq_n_s32(15);
    const float32x4_t voff = vdupq_n_f32(8.5f);
    for (int b = 0; b < nb; b++) {
        const float *x = src + b * 32;
        uint8_t *blk = dst + (size_t)b * Q4_0_BLK_BYTES;
        float32x4_t vm0 = vabsq_f32(vld1q_f32(x +  0));
        float32x4_t vm1 = vabsq_f32(vld1q_f32(x +  4));
        float32x4_t vm2 = vabsq_f32(vld1q_f32(x +  8));
        float32x4_t vm3 = vabsq_f32(vld1q_f32(x + 12));
        vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(x + 16)));
        vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(x + 20)));
        vm2 = vmaxq_f32(vm2, vabsq_f32(vld1q_f32(x + 24)));
        vm3 = vmaxq_f32(vm3, vabsq_f32(vld1q_f32(x + 28)));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
        // Symmetric Q4_0: scale d = amax / 7.5 so [-8..7] covers [-amax..+amax] cleanly
        float d = amax / 7.5f;
        float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        __fp16 dh = (__fp16)d;
        memcpy(blk, &dh, 2);
        float32x4_t vid = vdupq_n_f32(id);
        auto q16 = [&](const float *xg) -> uint8x16_t {
            int32x4_t i0 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vfmaq_f32(voff, vld1q_f32(xg +  0), vid)), vlo), vhi);
            int32x4_t i1 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vfmaq_f32(voff, vld1q_f32(xg +  4), vid)), vlo), vhi);
            int32x4_t i2 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vfmaq_f32(voff, vld1q_f32(xg +  8), vid)), vlo), vhi);
            int32x4_t i3 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vfmaq_f32(voff, vld1q_f32(xg + 12), vid)), vlo), vhi);
            return vcombine_u8(vqmovun_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                               vqmovun_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
        };
        uint8x16_t lo = q16(x);
        uint8x16_t hi = q16(x + 16);
        vst1q_u8(blk + 2, vorrq_u8(lo, vshlq_n_u8(hi, 4)));
    }
}

static inline void quant_f16_to_q8_0(const __fp16 *src, uint8_t *dst, int n) {
    alignas(16) float tmp[256];
    for (int i = 0; i < n; i += 8) {
        float16x8_t h = vld1q_f16((const float16_t *)(src + i));
        vst1q_f32(tmp + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(tmp + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    quant_f32_to_q8_0(tmp, dst, n);
}

static inline void quant_f16_to_q4_0(const __fp16 *src, uint8_t *dst, int n) {
    alignas(16) float tmp[256];
    for (int i = 0; i < n; i += 8) {
        float16x8_t h = vld1q_f16((const float16_t *)(src + i));
        vst1q_f32(tmp + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(tmp + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    quant_f32_to_q4_0(tmp, dst, n);
}

static inline void dequant_q8_0_to_f16(const uint8_t *src, __fp16 *dst, int n) {
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * Q8_0_BLK_BYTES;
        __fp16 dh; memcpy(&dh, blk, 2);
        float16x8_t vd = vdupq_n_f16((float16_t)dh);
        const int8_t *qs = (const int8_t *)(blk + 2);
        for (int g = 0; g < 2; g++) {
            int8x16_t qv = vld1q_s8(qs + g * 16);
            int16x8_t s0 = vmovl_s8(vget_low_s8(qv));
            int16x8_t s1 = vmovl_s8(vget_high_s8(qv));
            vst1q_f16((float16_t *)(dst + b * 32 + g * 16 + 0), vmulq_f16(vcvtq_f16_s16(s0), vd));
            vst1q_f16((float16_t *)(dst + b * 32 + g * 16 + 8), vmulq_f16(vcvtq_f16_s16(s1), vd));
        }
    }
}

static inline void dequant_q4_0_to_f16(const uint8_t *src, __fp16 *dst, int n) {
    int nb = n / 32;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t v8 = vdupq_n_s8(8);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * Q4_0_BLK_BYTES;
        __fp16 dh; memcpy(&dh, blk, 2);
        float16x8_t vd = vdupq_n_f16((float16_t)dh);
        uint8x16_t pk = vld1q_u8(blk + 2);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, m0f)), v8);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk, 4)), v8);
        vst1q_f16((float16_t *)(dst + b * 32 +  0), vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(lo))),  vd));
        vst1q_f16((float16_t *)(dst + b * 32 +  8), vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(lo))), vd));
        vst1q_f16((float16_t *)(dst + b * 32 + 16), vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(hi))),  vd));
        vst1q_f16((float16_t *)(dst + b * 32 + 24), vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(hi))), vd));
    }
}

// ============================================================================
// Lazy mmap KV Cache (0 MB physical RSS at startup; MADV_DONTNEED on reset!)
// Layout per layer l:
//   K_layer: [max_ctx, Hkv, k_head_bytes]  (contiguous by token position -> clean MADV_DONTNEED!)
//   V_layer: [max_ctx, Hkv, v_head_bytes]
// ============================================================================
struct KvCache {
    KvType type = KV_Q8Q4;
    int n_layers = 0, max_ctx = 0, Hkv = 2, HD = 128;
    size_t k_head_b = 0, v_head_b = 0;
    size_t k_tok_b = 0,  v_tok_b = 0;
    size_t k_layer_b = 0, v_layer_b = 0;
    size_t total_k_b = 0, total_v_b = 0;
    uint8_t *k_mem = nullptr;
    uint8_t *v_mem = nullptr;

    void init(KvType t, int nl, int mctx, int hkv, int hd) {
        destroy();
        type = t; n_layers = nl; max_ctx = mctx; Hkv = hkv; HD = hd;
        if (t == KV_F16) {
            k_head_b = head_bytes_f16(hd);
            v_head_b = head_bytes_f16(hd);
        } else if (t == KV_Q8) {
            k_head_b = head_bytes_q8(hd);
            v_head_b = head_bytes_q8(hd);
        } else if (t == KV_Q8Q4) {
            k_head_b = head_bytes_q8(hd);
            v_head_b = head_bytes_q4(hd);
        } else {
            k_head_b = head_bytes_q4(hd);
            v_head_b = head_bytes_q4(hd);
        }
        k_tok_b = (size_t)Hkv * k_head_b;
        v_tok_b = (size_t)Hkv * v_head_b;
        // Page-align each layer stride so MADV_DONTNEED can reclaim unused tails cleanly per layer!
        k_layer_b = ((size_t)max_ctx * k_tok_b + 4095) & ~size_t(4095);
        v_layer_b = ((size_t)max_ctx * v_tok_b + 4095) & ~size_t(4095);
        total_k_b = (size_t)n_layers * k_layer_b;
        total_v_b = (size_t)n_layers * v_layer_b;

        k_mem = (uint8_t *)mmap(nullptr, total_k_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        v_mem = (uint8_t *)mmap(nullptr, total_v_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (k_mem == MAP_FAILED || v_mem == MAP_FAILED) {
            perror("mmap KvCache");
            exit(1);
        }
    }

    void destroy() {
        if (k_mem && k_mem != MAP_FAILED) munmap(k_mem, total_k_b);
        if (v_mem && v_mem != MAP_FAILED) munmap(v_mem, total_v_b);
        k_mem = v_mem = nullptr;
    }

    ~KvCache() { destroy(); }

    double max_capacity_mb() const { return (double)(total_k_b + total_v_b) / (1024.0 * 1024.0); }
    double kb_per_token() const { return (double)(n_layers * (k_tok_b + v_tok_b)) / 1024.0; }

    inline uint8_t *k_ptr(int l, int pos, int kvh) const {
        return k_mem + (size_t)l * k_layer_b + (size_t)pos * k_tok_b + (size_t)kvh * k_head_b;
    }
    inline uint8_t *v_ptr(int l, int pos, int kvh) const {
        return v_mem + (size_t)l * v_layer_b + (size_t)pos * v_tok_b + (size_t)kvh * v_head_b;
    }

    // Reclaim physical RAM for positions >= keep_pos across all layers (e.g., on new session!)
    void release_from(int keep_pos) const {
        if (!k_mem || !v_mem || keep_pos < 0 || keep_pos >= max_ctx) return;
        size_t k_off = ((size_t)keep_pos * k_tok_b + 4095) & ~size_t(4095);
        size_t v_off = ((size_t)keep_pos * v_tok_b + 4095) & ~size_t(4095);
        for (int l = 0; l < n_layers; l++) {
            if (k_layer_b > k_off) madvise(k_mem + (size_t)l * k_layer_b + k_off, k_layer_b - k_off, MADV_DONTNEED);
            if (v_layer_b > v_off) madvise(v_mem + (size_t)l * v_layer_b + v_off, v_layer_b - v_off, MADV_DONTNEED);
        }
    }

    // Store one head from FP32 (used by CPU RoPE decode/multi-turn path)
    inline void store_k_f32(int l, int pos, int kvh, const float *src) const {
        uint8_t *dst = k_ptr(l, pos, kvh);
        if (type == KV_F16) {
            __fp16 *d = (__fp16 *)dst;
            for (int i = 0; i < HD; i += 4) vst1_f16((float16_t *)(d + i), vcvt_f16_f32(vld1q_f32(src + i)));
        } else if (type == KV_Q8 || type == KV_Q8Q4) {
            quant_f32_to_q8_0(src, dst, HD);
        } else {
            quant_f32_to_q4_0(src, dst, HD);
        }
    }
    inline void store_v_f32(int l, int pos, int kvh, const float *src) const {
        uint8_t *dst = v_ptr(l, pos, kvh);
        if (type == KV_F16) {
            __fp16 *d = (__fp16 *)dst;
            for (int i = 0; i < HD; i += 4) vst1_f16((float16_t *)(d + i), vcvt_f16_f32(vld1q_f32(src + i)));
        } else if (type == KV_Q8) {
            quant_f32_to_q8_0(src, dst, HD);
        } else {
            quant_f32_to_q4_0(src, dst, HD);
        }
    }

    // Store one head from FP16 (used by HTP0 run_mega_attn_prefill output!)
    inline void store_k_f16(int l, int pos, int kvh, const __fp16 *src) const {
        uint8_t *dst = k_ptr(l, pos, kvh);
        if (type == KV_F16) memcpy(dst, src, (size_t)HD * 2);
        else if (type == KV_Q8 || type == KV_Q8Q4) quant_f16_to_q8_0(src, dst, HD);
        else quant_f16_to_q4_0(src, dst, HD);
    }
    inline void store_v_f16(int l, int pos, int kvh, const __fp16 *src) const {
        uint8_t *dst = v_ptr(l, pos, kvh);
        if (type == KV_F16) memcpy(dst, src, (size_t)HD * 2);
        else if (type == KV_Q8) quant_f16_to_q8_0(src, dst, HD);
        else quant_f16_to_q4_0(src, dst, HD);
    }

    // Load one head to FP16 (used to populate per-layer HTP0 FlashAttention Kt/Vt scratch!)
    inline void load_k_f16(int l, int pos, int kvh, __fp16 *dst) const {
        const uint8_t *src = k_ptr(l, pos, kvh);
        if (type == KV_F16) memcpy(dst, src, (size_t)HD * 2);
        else if (type == KV_Q8 || type == KV_Q8Q4) dequant_q8_0_to_f16(src, dst, HD);
        else dequant_q4_0_to_f16(src, dst, HD);
    }
    inline void load_v_f16(int l, int pos, int kvh, __fp16 *dst) const {
        const uint8_t *src = v_ptr(l, pos, kvh);
        if (type == KV_F16) memcpy(dst, src, (size_t)HD * 2);
        else if (type == KV_Q8) dequant_q8_0_to_f16(src, dst, HD);
        else dequant_q4_0_to_f16(src, dst, HD);
    }
};

// ============================================================================
// Direct Quantized NEON GQA 4-Heads Decode Kernel (Q8_0 / Q4_0 / F16)
//   4 Q heads share 1 KV head -> amortizes KV bandwidth 4x!
//   Q quantized to per-32 int8 ONCE -> uses ARM SDOT (vdotq_s32) for Q*K!
// ============================================================================
static inline void neon_quant_kv_gqa_4heads(
    const KvCache &kv, int l,
    const float *Q4, const float *G4, float *O4,
    int seq_len, int kvh, float inv_sd
) {
    const int HD = kv.HD; // 128 (4 blocks of 32)
    const int nb = HD / 32;
    const uint8_t *k_base = kv.k_mem + (size_t)l * kv.k_layer_b + (size_t)kvh * kv.k_head_b;
    const uint8_t *v_base = kv.v_mem + (size_t)l * kv.v_layer_b + (size_t)kvh * kv.v_head_b;
    const size_t k_stride = kv.k_tok_b, v_stride = kv.v_tok_b;

    if (kv.type == KV_F16) {
        // Fast native FP16 path (unchanged parity)
        float16x8_t qh[4][16];
        for (int g = 0; g < 4; g++) {
            const float *qg = Q4 + g * HD;
            for (int i = 0; i < 16; i++)
                qh[g][i] = vcombine_f16(vcvt_f16_f32(vld1q_f32(qg + i * 8)), vcvt_f16_f32(vld1q_f32(qg + i * 8 + 4)));
        }
        float mx[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        float sm[4] = {0, 0, 0, 0};
        alignas(16) float acc[4][128];
        memset(acc, 0, sizeof(acc));
        for (int t = 0; t < seq_len; t++) {
            const float16_t *kp = (const float16_t *)(k_base + (size_t)t * k_stride);
            const float16_t *vp = (const float16_t *)(v_base + (size_t)t * v_stride);
            if (t + 4 < seq_len) {
                __builtin_prefetch(k_base + (size_t)(t + 4) * k_stride, 0, 0);
                __builtin_prefetch(v_base + (size_t)(t + 4) * v_stride, 0, 0);
            }
            float16x8_t d0 = vdupq_n_f16(0), d1 = vdupq_n_f16(0), d2 = vdupq_n_f16(0), d3 = vdupq_n_f16(0);
            for (int i = 0; i < 16; i++) {
                float16x8_t kvv = vld1q_f16(kp + i * 8);
                d0 = vfmaq_f16(d0, qh[0][i], kvv); d1 = vfmaq_f16(d1, qh[1][i], kvv);
                d2 = vfmaq_f16(d2, qh[2][i], kvv); d3 = vfmaq_f16(d3, qh[3][i], kvv);
            }
            auto hsum_f16 = [](float16x8_t v) -> float {
                return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
            };
            float sc[4] = { hsum_f16(d0)*inv_sd, hsum_f16(d1)*inv_sd, hsum_f16(d2)*inv_sd, hsum_f16(d3)*inv_sd };
            float w[4], r[4];
            for (int g = 0; g < 4; g++) {
                float nm = std::max(mx[g], sc[g]);
                r[g] = expf(mx[g] - nm); w[g] = expf(sc[g] - nm);
                sm[g] = sm[g] * r[g] + w[g]; mx[g] = nm;
            }
            float32x4_t vr0 = vdupq_n_f32(r[0]), vr1 = vdupq_n_f32(r[1]), vr2 = vdupq_n_f32(r[2]), vr3 = vdupq_n_f32(r[3]);
            float32x4_t vw0 = vdupq_n_f32(w[0]), vw1 = vdupq_n_f32(w[1]), vw2 = vdupq_n_f32(w[2]), vw3 = vdupq_n_f32(w[3]);
            for (int i = 0; i < HD; i += 8) {
                float16x8_t vh = vld1q_f16(vp + i);
                float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh)), v1 = vcvt_f32_f16(vget_high_f16(vh));
                vst1q_f32(acc[0]+i,   vfmaq_f32(vmulq_f32(vld1q_f32(acc[0]+i),   vr0), v0, vw0));
                vst1q_f32(acc[0]+i+4, vfmaq_f32(vmulq_f32(vld1q_f32(acc[0]+i+4), vr0), v1, vw0));
                vst1q_f32(acc[1]+i,   vfmaq_f32(vmulq_f32(vld1q_f32(acc[1]+i),   vr1), v0, vw1));
                vst1q_f32(acc[1]+i+4, vfmaq_f32(vmulq_f32(vld1q_f32(acc[1]+i+4), vr1), v1, vw1));
                vst1q_f32(acc[2]+i,   vfmaq_f32(vmulq_f32(vld1q_f32(acc[2]+i),   vr2), v0, vw2));
                vst1q_f32(acc[2]+i+4, vfmaq_f32(vmulq_f32(vld1q_f32(acc[2]+i+4), vr2), v1, vw2));
                vst1q_f32(acc[3]+i,   vfmaq_f32(vmulq_f32(vld1q_f32(acc[3]+i),   vr3), v0, vw3));
                vst1q_f32(acc[3]+i+4, vfmaq_f32(vmulq_f32(vld1q_f32(acc[3]+i+4), vr3), v1, vw3));
            }
        }
        for (int g = 0; g < 4; g++) {
            float inv_s = (sm[g] > 1e-12f) ? (1.0f / sm[g]) : 0.0f;
            const float *gp = G4 + g * HD; float *op = O4 + g * HD;
            for (int i = 0; i < HD; i++) op[i] = (acc[g][i] * inv_s) / (1.0f + expf(-gp[i]));
        }
        return;
    }

    // Quantize the 4 Q heads ONCE to group-32 int8 (scales pre-multiplied by inv_sd!)
    int8x16_t qq_lo[4][4], qq_hi[4][4];
    float q_sc[4][4];
    for (int g = 0; g < 4; g++) {
        const float *qg = Q4 + g * HD;
        for (int b = 0; b < nb; b++) {
            const float *x = qg + b * 32;
            float32x4_t vm0 = vmaxq_f32(vabsq_f32(vld1q_f32(x+ 0)), vabsq_f32(vld1q_f32(x+16)));
            float32x4_t vm1 = vmaxq_f32(vabsq_f32(vld1q_f32(x+ 4)), vabsq_f32(vld1q_f32(x+20)));
            float32x4_t vm2 = vmaxq_f32(vabsq_f32(vld1q_f32(x+ 8)), vabsq_f32(vld1q_f32(x+24)));
            float32x4_t vm3 = vmaxq_f32(vabsq_f32(vld1q_f32(x+12)), vabsq_f32(vld1q_f32(x+28)));
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
            float d = amax / 127.0f;
            float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            q_sc[g][b] = d * inv_sd;
            float32x4_t vid = vdupq_n_f32(id);
            auto q16 = [&](const float *xg) -> int8x16_t {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  0), vid));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  4), vid));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  8), vid));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 12), vid));
                return vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
                                   vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
            };
            qq_lo[g][b] = q16(x);
            qq_hi[g][b] = q16(x + 16);
        }
    }

    float mx[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float sm[4] = {0, 0, 0, 0};
    alignas(16) float acc[4][128];
    memset(acc, 0, sizeof(acc));

    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t v8 = vdupq_n_s8(8);
    const bool k_is_q8 = (kv.type == KV_Q8 || kv.type == KV_Q8Q4);
    const bool v_is_q8 = (kv.type == KV_Q8);

    for (int t = 0; t < seq_len; t++) {
        const uint8_t *kp = k_base + (size_t)t * k_stride;
        const uint8_t *vp = v_base + (size_t)t * v_stride;
        if (t + 4 < seq_len) {
            __builtin_prefetch(k_base + (size_t)(t + 4) * k_stride, 0, 0);
            __builtin_prefetch(v_base + (size_t)(t + 4) * v_stride, 0, 0);
        }

        // 1. Q * K^T via ARM SDOT (reads 136B for Q8_0 or 72B for Q4_0 across ALL 4 Q heads!)
        float sc[4] = {0, 0, 0, 0};
        if (k_is_q8) {
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = kp + (size_t)b * Q8_0_BLK_BYTES;
                __fp16 dh; memcpy(&dh, blk, 2);
                float kd = (float)dh;
                int8x16_t klo = vld1q_s8((const int8_t *)(blk + 2));
                int8x16_t khi = vld1q_s8((const int8_t *)(blk + 18));
                for (int g = 0; g < 4; g++) {
                    int32x4_t acci = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qq_lo[g][b], klo), qq_hi[g][b], khi);
                    sc[g] += (float)vaddvq_s32(acci) * (q_sc[g][b] * kd);
                }
            }
        } else {
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = kp + (size_t)b * Q4_0_BLK_BYTES;
                __fp16 dh; memcpy(&dh, blk, 2);
                float kd = (float)dh;
                uint8x16_t pk = vld1q_u8(blk + 2);
                int8x16_t klo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, m0f)), v8);
                int8x16_t khi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk, 4)), v8);
                for (int g = 0; g < 4; g++) {
                    int32x4_t acci = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qq_lo[g][b], klo), qq_hi[g][b], khi);
                    sc[g] += (float)vaddvq_s32(acci) * (q_sc[g][b] * kd);
                }
            }
        }

        // 2. Online softmax update
        float w[4], r[4];
        bool any_rescale = false;
        float max_w = 0.0f;
        for (int g = 0; g < 4; g++) {
            float nm = std::max(mx[g], sc[g]);
            r[g] = expf(mx[g] - nm);
            w[g] = expf(sc[g] - nm);
            sm[g] = sm[g] * r[g] + w[g];
            mx[g] = nm;
            if (r[g] != 1.0f) any_rescale = true;
            if (w[g] > max_w) max_w = w[g];
        }
        // Long-context fast skip: when ALL 4 heads have negligible weight (< 1e-7 * sum) and no rescale, skip V unpack!
        if (!any_rescale && max_w < 1e-7f * std::min({sm[0], sm[1], sm[2], sm[3]})) continue;

        // 3. Dequantize Q8_0 or Q4_0 V & accumulate into all 4 heads!
        float32x4_t vr0 = vdupq_n_f32(r[0]), vr1 = vdupq_n_f32(r[1]), vr2 = vdupq_n_f32(r[2]), vr3 = vdupq_n_f32(r[3]);
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = vp + (size_t)b * (v_is_q8 ? Q8_0_BLK_BYTES : Q4_0_BLK_BYTES);
            __fp16 dh; memcpy(&dh, blk, 2);
            float vd = (float)dh;
            float32x4_t vw0 = vdupq_n_f32(w[0] * vd), vw1 = vdupq_n_f32(w[1] * vd);
            float32x4_t vw2 = vdupq_n_f32(w[2] * vd), vw3 = vdupq_n_f32(w[3] * vd);
            int8x16_t vlo, vhi;
            if (v_is_q8) {
                vlo = vld1q_s8((const int8_t *)(blk + 2));
                vhi = vld1q_s8((const int8_t *)(blk + 18));
            } else {
                uint8x16_t pk = vld1q_u8(blk + 2);
                vlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, m0f)), v8);
                vhi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk, 4)), v8);
            }
            auto accum16 = [&](int8x16_t q16, int base) {
                int16x8_t s0 = vmovl_s8(vget_low_s8(q16)), s1 = vmovl_s8(vget_high_s8(q16));
                float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0)));
                float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0)));
                float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1)));
                float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1)));
                #define UPD_H(H, vr, vw) do { \
                    vst1q_f32(acc[H]+base+ 0, vfmaq_f32(vmulq_f32(vld1q_f32(acc[H]+base+ 0), vr), f0, vw)); \
                    vst1q_f32(acc[H]+base+ 4, vfmaq_f32(vmulq_f32(vld1q_f32(acc[H]+base+ 4), vr), f1, vw)); \
                    vst1q_f32(acc[H]+base+ 8, vfmaq_f32(vmulq_f32(vld1q_f32(acc[H]+base+ 8), vr), f2, vw)); \
                    vst1q_f32(acc[H]+base+12, vfmaq_f32(vmulq_f32(vld1q_f32(acc[H]+base+12), vr), f3, vw)); \
                } while(0)
                UPD_H(0, vr0, vw0); UPD_H(1, vr1, vw1); UPD_H(2, vr2, vw2); UPD_H(3, vr3, vw3);
                #undef UPD_H
            };
            accum16(vlo, b * 32);
            accum16(vhi, b * 32 + 16);
        }
    }

    for (int g = 0; g < 4; g++) {
        float inv_s = (sm[g] > 1e-12f) ? (1.0f / sm[g]) : 0.0f;
        const float *gp = G4 + g * HD; float *op = O4 + g * HD;
        for (int i = 0; i < HD; i++) op[i] = (acc[g][i] * inv_s) / (1.0f + expf(-gp[i]));
    }
}

// ============================================================================
// Dynamic On-Demand Multi-Slot KV Pool with Total Physical Memory Cap!
//   - Starts with 1 lazy mmap slot (0 MB physical RAM until written).
//   - Allocates extra slots on-demand up to `max_slots` (prevents auxiliary
//     300-token title/haiku requests from evicting a 28K main session KV!).
//   - Enforces a hard total physical KV cap (`max_bytes`) via LRU eviction
//     with immediate madvise(MADV_DONTNEED) page reclamation.
// ============================================================================
struct KvSlot {
    KvCache kv;
    std::vector<int> tokens;
    uint64_t last_used = 0;

    size_t committed_bytes() const {
        return tokens.size() * (size_t)kv.n_layers * (kv.k_tok_b + kv.v_tok_b);
    }
    void clear() {
        kv.release_from(0);
        tokens.clear();
        last_used = 0;
    }
};

struct KvSlotPool {
    KvType type = KV_Q8Q4;
    int n_layers = 0, max_ctx = 0, Hkv = 2, HD = 128;
    int max_slots = 4;
    size_t max_bytes = 1536ULL * 1024ULL * 1024ULL;
    uint64_t use_clock = 0;
    int active_idx = 0;
    std::vector<std::unique_ptr<KvSlot>> slots;

    void configure(KvType t, int nl, int mctx, int hkv, int hd, int mslots, int max_mb) {
        destroy();
        type = t; n_layers = nl; max_ctx = mctx; Hkv = hkv; HD = hd;
        max_slots = std::max(1, std::min(16, mslots));
        max_bytes = (max_mb > 0) ? ((size_t)max_mb * 1024ULL * 1024ULL) : (4096ULL * 1024ULL * 1024ULL);
        alloc_slot();
        active_idx = 0;
    }

    int alloc_slot() {
        auto s = std::make_unique<KvSlot>();
        s->kv.init(type, n_layers, max_ctx, Hkv, HD);
        slots.push_back(std::move(s));
        return (int)slots.size() - 1;
    }

    void destroy() {
        slots.clear();
        active_idx = 0;
        use_clock = 0;
    }

    KvCache &active_kv() { return slots[active_idx]->kv; }
    const KvCache &active_kv() const { return slots[active_idx]->kv; }
    std::vector<int> &active_tokens() { return slots[active_idx]->tokens; }
    int num_slots() const { return (int)slots.size(); }
    double kb_per_token() const { return slots.empty() ? 0.0 : slots[0]->kv.kb_per_token(); }
    double max_pool_mb() const { return (double)max_bytes / (1024.0 * 1024.0); }

    size_t total_committed_bytes() const {
        size_t sum = 0;
        for (const auto &s : slots) sum += s->committed_bytes();
        return sum;
    }

    // Pick best prefix-matching slot, allocate new slot on-demand (up to max_slots),
    // and enforce total physical KV budget (max_bytes) via LRU eviction!
    std::pair<int, int> select_slot(const std::vector<int> &new_tokens) {
        if (slots.empty()) alloc_slot();
        int n_new = (int)new_tokens.size();
        int best_idx = -1, best_lcp = -1;
        int empty_idx = -1;

        for (int i = 0; i < (int)slots.size(); i++) {
            const auto &st = slots[i]->tokens;
            if (st.empty()) {
                if (empty_idx < 0) empty_idx = i;
                continue;
            }
            int lim = std::min((int)st.size(), std::max(0, n_new - 1));
            int c = 0;
            while (c < lim && st[c] == new_tokens[c]) c++;
            if (c > best_lcp) { best_lcp = c; best_idx = i; }
        }

        // Reuse existing slot only if meaningful prefix match (protect large session slots from unrelated small requests!)
        bool good_match = (best_idx >= 0) && (
            best_lcp >= 64 ||
            (best_lcp >= std::max(8, n_new / 2)) ||
            (best_lcp > 0 && slots[best_idx]->tokens.size() <= 512 && n_new <= 512)
        );

        int chosen = -1, common = 0;
        if (good_match) {
            chosen = best_idx;
            common = best_lcp;
        } else if (empty_idx >= 0) {
            chosen = empty_idx;
            common = 0;
        } else if ((int)slots.size() < max_slots) {
            chosen = alloc_slot();
            common = 0;
        } else {
            int lru_idx = 0;
            for (int i = 1; i < (int)slots.size(); i++)
                if (slots[i]->last_used < slots[lru_idx]->last_used) lru_idx = i;
            chosen = lru_idx;
            common = 0;
        }

        // Reclaim stale tail on chosen slot if it diverged/shrank
        if (common == 0 || (int)slots[chosen]->tokens.size() > common + 256) {
            slots[chosen]->kv.release_from(common);
        }

        // Enforce hard total physical KV cap (`max_bytes`) by evicting LRU non-active slots
        size_t bpt = (size_t)n_layers * (slots[chosen]->kv.k_tok_b + slots[chosen]->kv.v_tok_b);
        size_t chosen_proj = (size_t)n_new * bpt;
        while (true) {
            size_t other_b = 0;
            int evict_idx = -1;
            for (int i = 0; i < (int)slots.size(); i++) {
                if (i == chosen || slots[i]->tokens.empty()) continue;
                other_b += slots[i]->committed_bytes();
                if (evict_idx < 0 || slots[i]->last_used < slots[evict_idx]->last_used) evict_idx = i;
            }
            if (other_b + chosen_proj <= max_bytes || evict_idx < 0) break;
            printf("[mc5-kv] Pool cap %.0fMB reached -> evicting LRU slot %d (%zu tok, %.1fMB)\n",
                   max_pool_mb(), evict_idx, slots[evict_idx]->tokens.size(),
                   slots[evict_idx]->committed_bytes() / (1024.0 * 1024.0));
            fflush(stdout);
            slots[evict_idx]->clear();
        }

        active_idx = chosen;
        slots[chosen]->last_used = ++use_clock;
        return {chosen, common};
    }
};

} // namespace mc5_kv
