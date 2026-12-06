#pragma once
#include <cstdint>
#include <cstddef>

// ============================================================================
// MC5 Binary Format v2 — Zero-Sub-Scale Unified SME2 + I8MM + NEON Format
//
// Supported matrix quant types (ALL M % 32 == 0, K % 64 == 0, ZERO sub-scales!):
//   MC5_Q4_ROW (1): 4.00 bpp, cos=0.9941 (MSE-optimal clipped per-row scale)
//     - row_scale[M] (fp32, 64B-aligned)
//     - (M/32) strips * (K/4) blocks * 64B:
//         byte[mi*4 + lane]: lo4 = signed 4-bit row mi, hi4 = signed 4-bit row 16+mi
//   MC5_Q2_ROW (2): 2.00 bpp, symmetric {-3,-1,+1,+3} = 2*s2 + 1 (s2 in {-2,-1,0,1})
//     - row_scale[M] (fp32, 64B-aligned)
//     - (M/32) strips * (K/8) blocks * 64B:
//         byte[mi*4 + lane]:
//           bits[1:0] = s2(mi, k0),   bits[3:2] = s2(16+mi, k0)
//           bits[5:4] = s2(mi, k1),   bits[7:6] = s2(16+mi, k1)
//         Dot product: (2 * dot(s2, xq) + sum(xq)) * row_scale * sx!
//   MC5_Q3_ROW (4): 3.00 bpp, cos=0.9797, signed {-4..+3} = lo2 - 4*hi1
//     - row_scale[M] (fp32, 64B-aligned)
//     - (M/32) strips * (K/16) blocks * 192B:
//         First 128B: 2 x 64B of lo2 (unsigned 0..3, same 4-per-byte packing as Q2_ROW)
//         Next   64B: 64B of hi1 (8 bits per byte[mi*4+lane]:
//           bit0=(mi,s0), bit1=(16+mi,s0), bit2=(mi,s1), bit3=(16+mi,s1),
//           bit4=(mi,s2), bit5=(16+mi,s2), bit6=(mi,s3), bit7=(16+mi,s3))
//   MC5_Q8_ROW (3): For demand-paged mmap token_embd (~0 MB RSS!)
// ============================================================================

static constexpr uint32_t MC5_MAGIC   = 0x35434D46; // "FMC5"
static constexpr uint32_t MC5_VERSION = 2;

enum Mc5QuantType : uint32_t {
    MC5_F32    = 0,
    MC5_Q4_ROW = 1,
    MC5_Q2_ROW = 2,
    MC5_Q8_ROW = 3,
    MC5_Q3_ROW = 4,
};

struct Mc5Header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;           // 28
    uint32_t n_dense_layers;     // 1
    uint32_t n_embd;             // 2048
    uint32_t n_ff_dense;         // 8192
    uint32_t n_ff_exp;           // 512
    uint32_t n_heads;            // 32
    uint32_t n_kv_heads;         // 2
    uint32_t head_dim;           // 128
    uint32_t n_experts;          // 160
    uint32_t n_experts_used;     // 16
    uint32_t vocab_size;         // 130560
    uint32_t bos_token_id;
    uint32_t eos_token_id;
    float    rms_eps;
    float    rope_freq_base;
    float    expert_weights_scale;

    // Flexible per-role quantization (supports Q4, Q3, Q2.5 Unsloth Dynamic, Q2!)
    uint32_t dense_quant;        // MC5_Q4_ROW
    uint32_t lm_head_quant;      // MC5_Q4_ROW
    uint32_t exp_gu_quant[64];   // per-layer expert gate/up quant
    uint32_t exp_dn_quant[64];   // per-layer expert down quant

    uint64_t off_tokenizer;
    uint64_t size_tokenizer;
    uint64_t off_embd;
    uint64_t size_embd;
    uint64_t off_dense;
    uint64_t size_dense;
    uint64_t off_experts;
    uint64_t size_experts;

    uint64_t rel_output_norm;
    uint64_t rel_lm_head;
    uint64_t rel_layer_dense[64];
    // Per-MoE-layer expert layout (allows early layers Q4 and later layers Q3/Q2.5!)
    uint64_t rel_layer_experts[64];   // offset relative to off_experts
    uint64_t layer_exp_stride[64];    // 4096-aligned bytes per expert in layer l
    uint64_t layer_exp_sz_gu[64];     // bytes of gate (and up) matrix in layer l
    uint64_t layer_exp_sz_dn[64];     // bytes of down matrix in layer l
};

static inline size_t mc5_row_scales_bytes(int M) {
    return ((size_t)M * sizeof(float) + 63) & ~size_t(63);
}

static inline size_t mc5_strip_bytes(int K, uint32_t qtype) {
    if (qtype == MC5_Q4_ROW) return (size_t)(K / 4)  * 64;  // 16 * K bytes (4 bpp)
    if (qtype == MC5_Q3_ROW) return (size_t)(K / 16) * 192; // 12 * K bytes (3 bpp)
    if (qtype == MC5_Q2_ROW) return (size_t)(K / 8)  * 64;  //  8 * K bytes (2 bpp)
    return (size_t)32 * K * 4;
}

static inline size_t mc5_matrix_bytes(int M, int K, uint32_t qtype) {
    size_t sc = mc5_row_scales_bytes(M);
    size_t data = (size_t)(M / 32) * mc5_strip_bytes(K, qtype);
    return (sc + data + 63) & ~size_t(63);
}
