// Fast OpenMP C++ shared library wrapping lamq_exl3.h for pack_exl3_to_lamq.py!
// Reconstructs EXL3 dense linears -> Transposed F16 [N_out, K_in] and Q8_0 [N_out, K_in/32*34]
// with guaranteed 100% bit-exact parity with our C++ engine!
#include "lamq_exl3.h"
#include <cstdint>
#include <cstring>
#include <omp.h>

extern "C" {

// Reconstruct EXL3 tensor [K_in/16, N_out/16, 16*K] -> Transposed F16 [N_out, K_in]
void exl3_reconstruct_to_f16_T(
    const uint16_t * trellis, const uint16_t * suh_f16, const uint16_t * svh_f16,
    int K_in, int N_out, int K_bits, int cb, uint16_t * dst_f16_T
) {
    const int n_k128 = K_in >> 7;
    const int n_n128 = N_out >> 7;
    #pragma omp parallel for schedule(dynamic)
    for (int nb128 = 0; nb128 < n_n128; ++nb128) {
        alignas(64) float blk[128][128];
        for (int kb128 = 0; kb128 < n_k128; ++kb128) {
            lamq::exl3_reconstruct_block_128x128_f32(
                trellis, suh_f16, svh_f16, K_in, N_out, K_bits, cb, kb128, nb128, blk);
            for (int c = 0; c < 128; ++c) {
                uint16_t * dst_row = dst_f16_T + static_cast<size_t>((nb128 << 7) + c) * K_in + (kb128 << 7);
                for (int r = 0; r < 128; ++r) {
                    dst_row[r] = lamq::f32_to_fp16(blk[r][c]);
                }
            }
        }
    }
}

// Quantize F16 rows [M, K] -> Q8_0 [M, (K/32)*34]
void f16_rows_to_q8_0(const uint16_t * src_f16, int M, int K, uint8_t * dst_q8) {
    const size_t q8_rs = static_cast<size_t>(K / 32) * 34;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; ++r) {
        float row[4096];
        const uint16_t * sp = src_f16 + static_cast<size_t>(r) * K;
        for (int c = 0; c < K; ++c) row[c] = lamq::fp16_to_f32(sp[c]);
        lamq::quantize_row_f32_to_q8_0(row, dst_q8 + static_cast<size_t>(r) * q8_rs, K);
    }
}

} // extern "C"
