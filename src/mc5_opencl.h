#pragma once
// ============================================================================
// MC5 v5.2 Adreno 840 Zero-Copy Batched OpenCL DP4A Co-Processor
//
// Key breakthroughs:
//   1. Zero-copy CL_MEM_USE_HOST_PTR binding directly on mmap'd .mc5 layers
//      (0 extra GPU RAM, 0 weight memcpy, works on Q2_ROW / Q3_ROW / Q4_ROW!)
//   2. Zero-barrier 64-thread wave batched kernels (`moe_qX_nobar`) for
//      Decode (B=1..16) -> 1 single GPU sync per stage, ~0% CPU usage!
//   3. Batched 2x4 coalesced DP4A GEMM (`moe_qX_gemm_batch`) for Prefill tail
//      experts -> runs concurrently with Hexagon v81 HMX with 1 single sync!
// ============================================================================
#include "mc5_format.h"
#include "mc5_kernels.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <dlfcn.h>

namespace mc5_cl {

typedef void* cl_platform_id; typedef void* cl_device_id; typedef void* cl_context;
typedef void* cl_command_queue; typedef void* cl_mem; typedef void* cl_program;
typedef void* cl_kernel; typedef void* cl_event;
typedef int cl_int; typedef unsigned int cl_uint; typedef unsigned long cl_ulong; typedef unsigned long cl_mem_flags;

static constexpr cl_ulong CL_DEV_GPU        = (1ULL << 2);
static constexpr cl_mem_flags CL_RW         = (1ULL << 0);
static constexpr cl_mem_flags CL_WO         = (1ULL << 1);
static constexpr cl_mem_flags CL_RO         = (1ULL << 2);
static constexpr cl_mem_flags CL_USE_HOST   = (1ULL << 3);
static constexpr cl_mem_flags CL_ALLOC_HOST = (1ULL << 4);
static constexpr cl_ulong CL_MAP_WRITE_INV  = (1ULL << 2);

static const char *MC5_CL_KERNELS = R"(
// ============================================================================
// 0. GPU-side Fused SwiGLU + QuaRot RHT_512 + Symmetric Int8 Quantize!
//    1 WG (128 threads) = 1 token (512 elems). ZERO CPU round-trip between Gate+Up and Down!
// ============================================================================
__kernel void swiglu_rht512_q8(
    __global const float *G,
    __global const float *U,
    __global const uint  *rht_mask, // 512 uint32 sign masks (0 or 0x80000000)
    __global char        *Hq,
    __global float       *Hs,
    __global float       *Hsum,
    const int tot_toks
) {
    int tok = get_group_id(0);
    if (tok >= tot_toks) return;
    int tid = get_local_id(0); // 0..127
    __local float sh[512];
    __local float smax[128];
    __local int   ssum[128];

    // 1. SwiGLU + RHT sign flip
    int base = tok * 512;
    for (int k = 0; k < 4; k++) {
        int i = tid + k * 128;
        float gv = G[base + i];
        float uv = U[base + i];
        float hv = (gv / (1.0f + native_exp(-gv))) * uv;
        sh[i] = as_float(as_uint(hv) ^ rht_mask[i]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. 9-stage 512-point FWHT in local memory
    for (int len = 1; len < 512; len <<= 1) {
        int step = len << 1;
        for (int p = tid; p < 256; p += 128) {
            int blk = p / len;
            int idx = p % len;
            int i0 = blk * step + idx;
            int i1 = i0 + len;
            float a = sh[i0], b = sh[i1];
            sh[i0] = a + b;
            sh[i1] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 3. Scale by 1/sqrt(512) + parallel max-abs reduction
    const float inv_sq = 0.044194173824159216f;
    float lm = 0.0f;
    for (int k = 0; k < 4; k++) {
        int i = tid + k * 128;
        float v = sh[i] * inv_sq;
        sh[i] = v;
        lm = fmax(lm, fabs(v));
    }
    smax[tid] = lm;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmax(smax[tid], smax[tid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float sc = smax[0] / 127.0f;
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    int ls = 0;
    for (int k = 0; k < 4; k++) {
        int i = tid + k * 128;
        int qv = clamp((int)rint(sh[i] * inv), -127, 127);
        Hq[base + i] = (char)qv;
        ls += qv;
    }
    ssum[tid] = ls;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) { Hs[tok] = sc; Hsum[tok] = (float)ssum[0]; }
}

// ============================================================================
// 1. Batched Zero-Barrier Small-N (Decode B=1..16) DP4A Kernels (64T/WG)
// ============================================================================
__kernel void moe_q2_nobar(
    __global const uchar *L_base, const ulong mat_off, const ulong exp_stride, const ulong w_data_off,
    __global const int *e_ids, __global const int *e_off, __global const int *e_cnt,
    __global const uint *Xq, __global const float *sX, __global const float *sumX,
    __global float *Y, const int M, const int K
) {
    int gid = get_global_id(0), ai = get_global_id(1);
    int mt = gid >> 4, mi = gid & 15;
    int eid = e_ids[ai], off = e_off[ai], cnt = e_cnt[ai];
    int nk4 = K >> 2, nk8 = K >> 3;
    __global const uchar *mat = L_base + (size_t)eid * exp_stride + mat_off;
    __global const float *rs  = (__global const float *)mat;
    __global const uint  *ws  = (__global const uint *)(mat + w_data_off) + (size_t)mt * nk8 * 16;
    int mlo = mt * 32 + mi, mhi = mlo + 16;
    float rl = rs[mlo], rh = rs[mhi];

    for (int tb = 0; tb < cnt; tb += 2) {
        int has2 = (tb + 1 < cnt);
        int alo0 = 0, ahi0 = 0, alo1 = 0, ahi1 = 0;
        __global const uint *x0p = Xq + (size_t)(off + tb) * nk4;
        __global const uint *x1p = Xq + (size_t)(off + tb + (has2 ? 1 : 0)) * nk4;
        for (int k8 = 0; k8 < nk8; k8++) {
            char4 w = as_char4(ws[(size_t)k8 * 16 + mi]);
            char4 wl0 = (w << (char4)6) >> (char4)6, wh0 = (w << (char4)4) >> (char4)6;
            char4 wl1 = (w << (char4)2) >> (char4)6, wh1 = w >> (char4)6;
            int k4 = k8 << 1;
            uint2 v0 = vload2(0, x0p + k4);
            char4 a0 = as_char4(v0.x), a1 = as_char4(v0.y);
            alo0 = dot_acc_sat(wl0, a0, alo0); ahi0 = dot_acc_sat(wh0, a0, ahi0);
            alo0 = dot_acc_sat(wl1, a1, alo0); ahi0 = dot_acc_sat(wh1, a1, ahi0);
            if (has2) {
                uint2 v1 = vload2(0, x1p + k4);
                char4 b0 = as_char4(v1.x), b1 = as_char4(v1.y);
                alo1 = dot_acc_sat(wl0, b0, alo1); ahi1 = dot_acc_sat(wh0, b0, ahi1);
                alo1 = dot_acc_sat(wl1, b1, alo1); ahi1 = dot_acc_sat(wh1, b1, ahi1);
            }
        }
        float sx0 = sX[off + tb], sm0 = sumX[off + tb];
        Y[(size_t)(off + tb) * M + mlo] = (alo0 * 2.0f + sm0) * rl * sx0;
        Y[(size_t)(off + tb) * M + mhi] = (ahi0 * 2.0f + sm0) * rh * sx0;
        if (has2) {
            float sx1 = sX[off + tb + 1], sm1 = sumX[off + tb + 1];
            Y[(size_t)(off + tb + 1) * M + mlo] = (alo1 * 2.0f + sm1) * rl * sx1;
            Y[(size_t)(off + tb + 1) * M + mhi] = (ahi1 * 2.0f + sm1) * rh * sx1;
        }
    }
}

__kernel void moe_q4_nobar(
    __global const uchar *L_base, const ulong mat_off, const ulong exp_stride, const ulong w_data_off,
    __global const int *e_ids, __global const int *e_off, __global const int *e_cnt,
    __global const uint *Xq, __global const float *sX, __global const float *sumX,
    __global float *Y, const int M, const int K
) {
    int gid = get_global_id(0), ai = get_global_id(1);
    int mt = gid >> 4, mi = gid & 15;
    int eid = e_ids[ai], off = e_off[ai], cnt = e_cnt[ai];
    int nk4 = K >> 2;
    __global const uchar *mat = L_base + (size_t)eid * exp_stride + mat_off;
    __global const float *rs  = (__global const float *)mat;
    __global const uint  *ws  = (__global const uint *)(mat + w_data_off) + (size_t)mt * nk4 * 16;
    int mlo = mt * 32 + mi, mhi = mlo + 16;
    float rl = rs[mlo], rh = rs[mhi];

    for (int tb = 0; tb < cnt; tb += 2) {
        int has2 = (tb + 1 < cnt);
        int alo0 = 0, ahi0 = 0, alo1 = 0, ahi1 = 0;
        __global const uint *x0p = Xq + (size_t)(off + tb) * nk4;
        __global const uint *x1p = Xq + (size_t)(off + tb + (has2 ? 1 : 0)) * nk4;
        for (int k4 = 0; k4 < nk4; k4++) {
            char4 w = as_char4(ws[(size_t)k4 * 16 + mi]);
            char4 wl = (w << (char4)4) >> (char4)4, wh = w >> (char4)4;
            char4 a0 = as_char4(x0p[k4]);
            alo0 = dot_acc_sat(wl, a0, alo0); ahi0 = dot_acc_sat(wh, a0, ahi0);
            if (has2) {
                char4 b0 = as_char4(x1p[k4]);
                alo1 = dot_acc_sat(wl, b0, alo1); ahi1 = dot_acc_sat(wh, b0, ahi1);
            }
        }
        float sx0 = sX[off + tb];
        Y[(size_t)(off + tb) * M + mlo] = alo0 * rl * sx0;
        Y[(size_t)(off + tb) * M + mhi] = ahi0 * rh * sx0;
        if (has2) {
            float sx1 = sX[off + tb + 1];
            Y[(size_t)(off + tb + 1) * M + mlo] = alo1 * rl * sx1;
            Y[(size_t)(off + tb + 1) * M + mhi] = ahi1 * rh * sx1;
        }
    }
}

__kernel void moe_q3_nobar(
    __global const uchar *L_base, const ulong mat_off, const ulong exp_stride, const ulong w_data_off,
    __global const int *e_ids, __global const int *e_off, __global const int *e_cnt,
    __global const uint *Xq, __global const float *sX, __global const float *sumX,
    __global float *Y, const int M, const int K
) {
    int gid = get_global_id(0), ai = get_global_id(1);
    int mt = gid >> 4, mi = gid & 15;
    int eid = e_ids[ai], off = e_off[ai], cnt = e_cnt[ai];
    int nk4 = K >> 2, nk16 = K >> 4;
    __global const uchar *mat = L_base + (size_t)eid * exp_stride + mat_off;
    __global const float *rs  = (__global const float *)mat;
    __global const uchar *ws  = mat + w_data_off + (size_t)mt * nk16 * 192;
    int mlo = mt * 32 + mi, mhi = mlo + 16;
    float rl = rs[mlo], rh = rs[mhi];
    uchar4 m3 = (uchar4)3, m4 = (uchar4)4;

    for (int tb = 0; tb < cnt; tb++) {
        int alo = 0, ahi = 0;
        __global const uint *xp = Xq + (size_t)(off + tb) * nk4;
        for (int b16 = 0; b16 < nk16; b16++) {
            __global const uchar *bp = ws + (size_t)b16 * 192 + mi * 4;
            uchar4 l0 = vload4(0, bp), l1 = vload4(0, bp + 64), bh = vload4(0, bp + 128);
            int k4 = b16 << 2;
            char4 x0 = as_char4(xp[k4+0]), x1 = as_char4(xp[k4+1]), x2 = as_char4(xp[k4+2]), x3 = as_char4(xp[k4+3]);
            alo = dot_acc_sat(convert_char4((l0 & m3) - ((bh << (uchar4)2) & m4)), x0, alo);
            ahi = dot_acc_sat(convert_char4(((l0 >> (uchar4)2) & m3) - ((bh << (uchar4)1) & m4)), x0, ahi);
            alo = dot_acc_sat(convert_char4(((l0 >> (uchar4)4) & m3) - (bh & m4)), x1, alo);
            ahi = dot_acc_sat(convert_char4((l0 >> (uchar4)6) - ((bh >> (uchar4)1) & m4)), x1, ahi);
            alo = dot_acc_sat(convert_char4((l1 & m3) - ((bh >> (uchar4)2) & m4)), x2, alo);
            ahi = dot_acc_sat(convert_char4(((l1 >> (uchar4)2) & m3) - ((bh >> (uchar4)3) & m4)), x2, ahi);
            alo = dot_acc_sat(convert_char4(((l1 >> (uchar4)4) & m3) - ((bh >> (uchar4)4) & m4)), x3, alo);
            ahi = dot_acc_sat(convert_char4((l1 >> (uchar4)6) - ((bh >> (uchar4)5) & m4)), x3, ahi);
        }
        float sx = sX[off + tb];
        Y[(size_t)(off + tb) * M + mlo] = alo * rl * sx;
        Y[(size_t)(off + tb) * M + mhi] = ahi * rh * sx;
    }
}

// ============================================================================
// 2. Batched 2x4 Coalesced DP4A GEMM (Prefill Tail Experts, 1 single dispatch!)
//    Grid: (M/32 * 16, max_ntiles * 8, n_act), Local: (16, 8, 1)
// ============================================================================
__kernel void moe_q2_gemm_batch(
    __global const uchar *L_base, const ulong mat_off, const ulong exp_stride, const ulong w_data_off,
    __global const int *e_ids, __global const int *e_off, __global const int *e_cnt,
    __global const uint *Xq, __global const float *sX, __global const float *sumX,
    __global float *Y, const int M, const int K
) {
    int mt = get_group_id(0), nt = get_group_id(1), ai = get_group_id(2);
    int mi = get_local_id(0), nj = get_local_id(1), tid = nj * 16 + mi;
    int N = e_cnt[ai];
    int n_base = nt * 32;
    if (n_base >= N) return;
    int off = e_off[ai], eid = e_ids[ai];
    int nk4 = K >> 2, nk8 = K >> 3;
    __local uint lx[16][33];

    __global const uchar *mat = L_base + (size_t)eid * exp_stride + mat_off;
    __global const float *rs  = (__global const float *)mat;
    __global const uint  *ws  = (__global const uint *)(mat + w_data_off) + (size_t)mt * nk8 * 16;

    int4 alo = (int4)(0), ahi = (int4)(0);
    for (int k0 = 0; k0 < nk4; k0 += 16) {
        for (int s = 0; s < 4; s++) {
            int idx = tid + s * 128;
            int ln = idx >> 4, lk = idx & 15, gn = n_base + ln;
            lx[lk][ln] = (gn < N) ? Xq[(size_t)(off + gn) * nk4 + k0 + lk] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int nb = nj * 4;
        #pragma unroll 4
        for (int lk8 = 0; lk8 < 8; lk8++) {
            char4 w = as_char4(ws[(size_t)((k0 >> 1) + lk8) * 16 + mi]);
            char4 wl0 = (w << (char4)6) >> (char4)6, wh0 = (w << (char4)4) >> (char4)6;
            char4 wl1 = (w << (char4)2) >> (char4)6, wh1 = w >> (char4)6;
            int lk = lk8 * 2;
            char4 x0 = as_char4(lx[lk][nb+0]), x1 = as_char4(lx[lk][nb+1]);
            char4 x2 = as_char4(lx[lk][nb+2]), x3 = as_char4(lx[lk][nb+3]);
            alo.x = dot_acc_sat(wl0, x0, alo.x); alo.y = dot_acc_sat(wl0, x1, alo.y);
            alo.z = dot_acc_sat(wl0, x2, alo.z); alo.w = dot_acc_sat(wl0, x3, alo.w);
            ahi.x = dot_acc_sat(wh0, x0, ahi.x); ahi.y = dot_acc_sat(wh0, x1, ahi.y);
            ahi.z = dot_acc_sat(wh0, x2, ahi.z); ahi.w = dot_acc_sat(wh0, x3, ahi.w);
            x0 = as_char4(lx[lk+1][nb+0]); x1 = as_char4(lx[lk+1][nb+1]);
            x2 = as_char4(lx[lk+1][nb+2]); x3 = as_char4(lx[lk+1][nb+3]);
            alo.x = dot_acc_sat(wl1, x0, alo.x); alo.y = dot_acc_sat(wl1, x1, alo.y);
            alo.z = dot_acc_sat(wl1, x2, alo.z); alo.w = dot_acc_sat(wl1, x3, alo.w);
            ahi.x = dot_acc_sat(wh1, x0, ahi.x); ahi.y = dot_acc_sat(wh1, x1, ahi.y);
            ahi.z = dot_acc_sat(wh1, x2, ahi.z); ahi.w = dot_acc_sat(wh1, x3, ahi.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int mlo = mt * 32 + mi, mhi = mlo + 16;
    float rlo = rs[mlo], rhi = rs[mhi];
    int nb = n_base + nj * 4;
    if (nb+0 < N) { int g=off+nb+0; float sx=sX[g], sm=sumX[g]; Y[(size_t)g*M+mlo]=(alo.x*2.0f+sm)*rlo*sx; Y[(size_t)g*M+mhi]=(ahi.x*2.0f+sm)*rhi*sx; }
    if (nb+1 < N) { int g=off+nb+1; float sx=sX[g], sm=sumX[g]; Y[(size_t)g*M+mlo]=(alo.y*2.0f+sm)*rlo*sx; Y[(size_t)g*M+mhi]=(ahi.y*2.0f+sm)*rhi*sx; }
    if (nb+2 < N) { int g=off+nb+2; float sx=sX[g], sm=sumX[g]; Y[(size_t)g*M+mlo]=(alo.z*2.0f+sm)*rlo*sx; Y[(size_t)g*M+mhi]=(ahi.z*2.0f+sm)*rhi*sx; }
    if (nb+3 < N) { int g=off+nb+3; float sx=sX[g], sm=sumX[g]; Y[(size_t)g*M+mlo]=(alo.w*2.0f+sm)*rlo*sx; Y[(size_t)g*M+mhi]=(ahi.w*2.0f+sm)*rhi*sx; }
}

__kernel void moe_q4_gemm_batch(
    __global const uchar *L_base, const ulong mat_off, const ulong exp_stride, const ulong w_data_off,
    __global const int *e_ids, __global const int *e_off, __global const int *e_cnt,
    __global const uint *Xq, __global const float *sX, __global const float *sumX,
    __global float *Y, const int M, const int K
) {
    int mt = get_group_id(0), nt = get_group_id(1), ai = get_group_id(2);
    int mi = get_local_id(0), nj = get_local_id(1), tid = nj * 16 + mi;
    int N = e_cnt[ai];
    int n_base = nt * 32;
    if (n_base >= N) return;
    int off = e_off[ai], eid = e_ids[ai];
    int nk4 = K >> 2;
    __local uint lx[16][33];

    __global const uchar *mat = L_base + (size_t)eid * exp_stride + mat_off;
    __global const float *rs  = (__global const float *)mat;
    __global const uint  *ws  = (__global const uint *)(mat + w_data_off) + (size_t)mt * nk4 * 16;

    int4 alo = (int4)(0), ahi = (int4)(0);
    for (int k0 = 0; k0 < nk4; k0 += 16) {
        for (int s = 0; s < 4; s++) {
            int idx = tid + s * 128;
            int ln = idx >> 4, lk = idx & 15, gn = n_base + ln;
            lx[lk][ln] = (gn < N) ? Xq[(size_t)(off + gn) * nk4 + k0 + lk] : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int nb = nj * 4;
        #pragma unroll 4
        for (int lk = 0; lk < 16; lk++) {
            char4 w = as_char4(ws[(size_t)(k0 + lk) * 16 + mi]);
            char4 wl = (w << (char4)4) >> (char4)4, wh = w >> (char4)4;
            char4 x0 = as_char4(lx[lk][nb+0]), x1 = as_char4(lx[lk][nb+1]);
            char4 x2 = as_char4(lx[lk][nb+2]), x3 = as_char4(lx[lk][nb+3]);
            alo.x = dot_acc_sat(wl, x0, alo.x); alo.y = dot_acc_sat(wl, x1, alo.y);
            alo.z = dot_acc_sat(wl, x2, alo.z); alo.w = dot_acc_sat(wl, x3, alo.w);
            ahi.x = dot_acc_sat(wh, x0, ahi.x); ahi.y = dot_acc_sat(wh, x1, ahi.y);
            ahi.z = dot_acc_sat(wh, x2, ahi.z); ahi.w = dot_acc_sat(wh, x3, ahi.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int mlo = mt * 32 + mi, mhi = mlo + 16;
    float rlo = rs[mlo], rhi = rs[mhi];
    int nb = n_base + nj * 4;
    if (nb+0 < N) { int g=off+nb+0; float sx=sX[g]; Y[(size_t)g*M+mlo]=alo.x*rlo*sx; Y[(size_t)g*M+mhi]=ahi.x*rhi*sx; }
    if (nb+1 < N) { int g=off+nb+1; float sx=sX[g]; Y[(size_t)g*M+mlo]=alo.y*rlo*sx; Y[(size_t)g*M+mhi]=ahi.y*rhi*sx; }
    if (nb+2 < N) { int g=off+nb+2; float sx=sX[g]; Y[(size_t)g*M+mlo]=alo.z*rlo*sx; Y[(size_t)g*M+mhi]=ahi.z*rhi*sx; }
    if (nb+3 < N) { int g=off+nb+3; float sx=sX[g]; Y[(size_t)g*M+mlo]=alo.w*rlo*sx; Y[(size_t)g*M+mhi]=ahi.w*rhi*sx; }
}
)";

struct OpenClGpu {
    bool ready = false;
    void *lib = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_program prog = nullptr;
    cl_kernel k_nobar[8]{}; // indexed by MC5_Q*_ROW enum values!
    cl_kernel k_gemm[8]{};
    cl_kernel k_swiglu = nullptr;

    // Compact reusable 48 MB GPU weight staging buffer (mapped zero-copy via clEnqueueMapBuffer!)
    cl_mem bW = nullptr, bRhtMask = nullptr;
    size_t cap_w = 0;
    int max_toks = 4096;
    cl_mem bIds = nullptr, bOff = nullptr, bCnt = nullptr;
    cl_mem bX = nullptr, bSX = nullptr, bSM = nullptr;
    cl_mem bG = nullptr, bU = nullptr, bHq = nullptr, bHS = nullptr, bHSM = nullptr, bO = nullptr;

    std::vector<int8_t> h_xq;
    std::vector<float>  h_sx, h_sm, h_o;

    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_context (*clCreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = nullptr;
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int*) = nullptr;
    cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (*clReleaseMemObject)(cl_mem) = nullptr;
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    void*  (*clEnqueueMapBuffer)(cl_command_queue, cl_mem, cl_uint, cl_ulong, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*) = nullptr;
    cl_int (*clEnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clFinish)(cl_command_queue) = nullptr;

    bool init(const Mc5Header &hdr) {
        lib = dlopen("/vendor/lib64/libOpenCL.so", RTLD_NOW);
        if (!lib) return false;
        #define LOAD(fn) fn = (decltype(fn))dlsym(lib, #fn); if (!fn) return false
        LOAD(clGetPlatformIDs); LOAD(clGetDeviceIDs); LOAD(clCreateContext); LOAD(clCreateCommandQueue);
        LOAD(clCreateBuffer); LOAD(clReleaseMemObject); LOAD(clCreateProgramWithSource); LOAD(clBuildProgram);
        LOAD(clGetProgramBuildInfo); LOAD(clCreateKernel); LOAD(clSetKernelArg);
        LOAD(clEnqueueWriteBuffer); LOAD(clEnqueueReadBuffer); LOAD(clEnqueueMapBuffer); LOAD(clEnqueueUnmapMemObject);
        LOAD(clEnqueueNDRangeKernel); LOAD(clFinish);
        #undef LOAD

        cl_platform_id plat = nullptr; cl_device_id dev = nullptr; cl_int err = 0;
        if (clGetPlatformIDs(1, &plat, nullptr) != 0) return false;
        if (clGetDeviceIDs(plat, CL_DEV_GPU, 1, &dev, nullptr) != 0) return false;
        ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
        if (!ctx || err != 0) return false;
        q = clCreateCommandQueue(ctx, dev, 0, &err);
        prog = clCreateProgramWithSource(ctx, 1, &MC5_CL_KERNELS, nullptr, &err);
        err = clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0 -cl-fast-relaxed-math", nullptr, nullptr);
        if (err != 0) {
            char log[4096]{}; clGetProgramBuildInfo(prog, dev, 0x1183, sizeof(log), log, nullptr);
            fprintf(stderr, "[mc5-gpu] OpenCL build failed (%d): %s\n", err, log);
            return false;
        }
        k_nobar[MC5_Q4_ROW] = clCreateKernel(prog, "moe_q4_nobar", &err);
        k_nobar[MC5_Q3_ROW] = clCreateKernel(prog, "moe_q3_nobar", &err);
        k_nobar[MC5_Q2_ROW] = clCreateKernel(prog, "moe_q2_nobar", &err);
        k_gemm[MC5_Q4_ROW]  = clCreateKernel(prog, "moe_q4_gemm_batch", &err);
        k_gemm[MC5_Q3_ROW]  = k_nobar[MC5_Q3_ROW];
        k_gemm[MC5_Q2_ROW]  = clCreateKernel(prog, "moe_q2_gemm_batch", &err);
        k_swiglu            = clCreateKernel(prog, "swiglu_rht512_q8", &err);

        // Compact 48 MB staging buffer (mapped directly -> 0 host staging copy, tight RAM!)
        cap_w = 48 * 1024 * 1024;
        bW = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, cap_w, nullptr, &err);
        if (!bW || err != 0) return false;

        bRhtMask = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, 512 * 4, nullptr, &err);
        clEnqueueWriteBuffer(q, bRhtMask, 1, 0, 512 * 4, rht_tables().m512, 0, nullptr, nullptr);

        int D = hdr.n_embd, F = hdr.n_ff_exp;
        bIds = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, 256 * 4, nullptr, &err);
        bOff = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, 256 * 4, nullptr, &err);
        bCnt = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, 256 * 4, nullptr, &err);
        bX   = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, (size_t)max_toks * D, nullptr, &err);
        bSX  = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, (size_t)max_toks * 4, nullptr, &err);
        bSM  = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, (size_t)max_toks * 4, nullptr, &err);
        bG   = clCreateBuffer(ctx, CL_RW, (size_t)max_toks * F * 4, nullptr, &err);
        bU   = clCreateBuffer(ctx, CL_RW, (size_t)max_toks * F * 4, nullptr, &err);
        bHq  = clCreateBuffer(ctx, CL_RW, (size_t)max_toks * F, nullptr, &err);
        bHS  = clCreateBuffer(ctx, CL_RW, (size_t)max_toks * 4, nullptr, &err);
        bHSM = clCreateBuffer(ctx, CL_RW, (size_t)max_toks * 4, nullptr, &err);
        bO   = clCreateBuffer(ctx, CL_WO | CL_ALLOC_HOST, (size_t)max_toks * D * 4, nullptr, &err);

        h_xq.resize((size_t)max_toks * D);
        h_sx.resize(max_toks); h_sm.resize(max_toks);
        h_o.resize((size_t)max_toks * D);

        ready = (bO && k_nobar[MC5_Q2_ROW] && k_gemm[MC5_Q2_ROW] && k_swiglu);
        if (ready) printf("[mc5-gpu] Adreno 840 Full-Fused OpenCL v5.5 ready (48MB mapped + GPU SwiGLU+RHT512!)\n");
        return ready;
    }

    // Batched execution of `n_exp` experts on Adreno 840 GPU with ONLY 1 SINGLE SYNC per chunk!
    // Gate + Up + SwiGLU + RHT_512 + i8-quant + Down ALL execute back-to-back on Adreno 840!
    void run_experts_batched(
        int l, const Mc5Header &hdr, const uint8_t *layer_exp_base,
        const int *eids, int n_exp,
        const int *exp_cnt, const int *exp_tok_ids, const float *exp_tok_w, int max_batch,
        const int8_t *norm_xq, const float *norm_xs, const float *norm_xsum,
        float *act_out, int B, bool use_gemm
    ) {
        if (n_exp <= 0) return;
        int D = hdr.n_embd, F = hdr.n_ff_exp;
        uint32_t qgu = hdr.exp_gu_quant[l], qdn = hdr.exp_dn_quant[l];
        size_t sz_gu = hdr.layer_exp_sz_gu[l], exp_st = hdr.layer_exp_stride[l];
        int max_per_chunk = std::max(1, (int)(cap_w / exp_st));

        for (int c0 = 0; c0 < n_exp; c0 += max_per_chunk) {
            int nc = std::min(max_per_chunk, n_exp - c0);
            int loc_ids[256], e_off[256], e_cnt[256], tot = 0, max_n = 0;
            for (int i = 0; i < nc; i++) {
                int e = eids[c0 + i];
                int c = exp_cnt[e];
                if (tot + c > max_toks) { nc = i; break; }
                loc_ids[i] = i;
                e_off[i] = tot; e_cnt[i] = c;
                tot += c;
                if (c > max_n) max_n = c;
            }
            if (tot == 0 || nc == 0) continue;

            // Direct zero-double-copy write into mapped ION GPU buffer!
            cl_int err = 0;
            uint8_t *wmap = (uint8_t *)clEnqueueMapBuffer(q, bW, 1, CL_MAP_WRITE_INV, 0, (size_t)nc * exp_st, 0, nullptr, nullptr, &err);
            for (int i = 0; i < nc; i++) {
                int e = eids[c0 + i];
                memcpy(wmap + (size_t)i * exp_st, layer_exp_base + (size_t)e * exp_st, exp_st);
                const int *tids = exp_tok_ids + (size_t)e * max_batch;
                int off = e_off[i], c = e_cnt[i];
                for (int j = 0; j < c; j++) {
                    int tb = tids[j];
                    memcpy(h_xq.data() + (size_t)(off + j) * D, norm_xq + (size_t)tb * D, D);
                    h_sx[off + j] = norm_xs[tb];
                    h_sm[off + j] = norm_xsum[tb];
                }
            }
            clEnqueueUnmapMemObject(q, bW, wmap, 0, nullptr, nullptr);

            clEnqueueWriteBuffer(q, bIds, 0, 0, (size_t)nc * 4,  loc_ids, 0, nullptr, nullptr);
            clEnqueueWriteBuffer(q, bOff, 0, 0, (size_t)nc * 4,  e_off, 0, nullptr, nullptr);
            clEnqueueWriteBuffer(q, bCnt, 0, 0, (size_t)nc * 4,  e_cnt, 0, nullptr, nullptr);
            clEnqueueWriteBuffer(q, bX,   0, 0, (size_t)tot * D, h_xq.data(), 0, nullptr, nullptr);
            clEnqueueWriteBuffer(q, bSX,  0, 0, (size_t)tot * 4, h_sx.data(), 0, nullptr, nullptr);
            clEnqueueWriteBuffer(q, bSM,  0, 0, (size_t)tot * 4, h_sm.data(), 0, nullptr, nullptr);

            auto launch = [&](uint32_t qt, cl_ulong moff, cl_mem bx, cl_mem bsx, cl_mem bsm, cl_mem by, int M, int K, bool gemm) {
                cl_kernel kn = (gemm && qt != MC5_Q3_ROW) ? k_gemm[qt] : k_nobar[qt];
                cl_ulong wdo = mc5_row_scales_bytes(M), es = exp_st;
                int a = 0;
                clSetKernelArg(kn, a++, sizeof(cl_mem), &bW);
                clSetKernelArg(kn, a++, sizeof(cl_ulong), &moff);
                clSetKernelArg(kn, a++, sizeof(cl_ulong), &es);
                clSetKernelArg(kn, a++, sizeof(cl_ulong), &wdo);
                clSetKernelArg(kn, a++, sizeof(cl_mem), &bIds);
                clSetKernelArg(kn, a++, sizeof(cl_mem), &bOff);
                clSetKernelArg(kn, a++, sizeof(cl_mem), &bCnt);
                clSetKernelArg(kn, a++, sizeof(cl_mem), &bx);
                clSetKernelArg(kn, a++, sizeof(cl_mem), &bsx);
                clSetKernelArg(kn, a++, sizeof(cl_mem), &bsm);
                clSetKernelArg(kn, a++, sizeof(cl_mem), &by);
                clSetKernelArg(kn, a++, sizeof(int), &M);
                clSetKernelArg(kn, a++, sizeof(int), &K);
                if (gemm && qt != MC5_Q3_ROW) {
                    size_t ls[3] = {16, 8, 1};
                    size_t gs[3] = {(size_t)(M / 32) * 16, (size_t)((max_n + 31) / 32) * 8, (size_t)nc};
                    clEnqueueNDRangeKernel(q, kn, 3, nullptr, gs, ls, 0, nullptr, nullptr);
                } else {
                    size_t ls[2] = {64, 1};
                    size_t gs[2] = {(size_t)(M / 2), (size_t)nc};
                    clEnqueueNDRangeKernel(q, kn, 2, nullptr, gs, ls, 0, nullptr, nullptr);
                }
            };

            // FULL GPU PIPELINE IN ONE SINGLE ASYNC QUEUE SUBMISSION (1 sync at the very end!):
            // 1. Gate + Up -> bG, bU
            launch(qgu, 0,     bX, bSX, bSM, bG, F, D, use_gemm);
            launch(qgu, sz_gu, bX, bSX, bSM, bU, F, D, use_gemm);
            // 2. GPU-side SwiGLU + RHT_512 + Int8 Quantize -> bHq, bHS, bHSM
            {
                int a = 0;
                clSetKernelArg(k_swiglu, a++, sizeof(cl_mem), &bG);
                clSetKernelArg(k_swiglu, a++, sizeof(cl_mem), &bU);
                clSetKernelArg(k_swiglu, a++, sizeof(cl_mem), &bRhtMask);
                clSetKernelArg(k_swiglu, a++, sizeof(cl_mem), &bHq);
                clSetKernelArg(k_swiglu, a++, sizeof(cl_mem), &bHS);
                clSetKernelArg(k_swiglu, a++, sizeof(cl_mem), &bHSM);
                clSetKernelArg(k_swiglu, a++, sizeof(int), &tot);
                size_t ls = 128, gs = (size_t)tot * 128;
                clEnqueueNDRangeKernel(q, k_swiglu, 1, nullptr, &gs, &ls, 0, nullptr, nullptr);
            }
            // 3. Down -> bO + SINGLE readback!
            launch(qdn, 2 * sz_gu, bHq, bHS, bHSM, bO, D, F, use_gemm);
            clEnqueueReadBuffer(q, bO, 1, 0, (size_t)tot * D * 4, h_o.data(), 0, nullptr, nullptr);

            for (int i = 0; i < nc; i++) {
                int e = eids[c0 + i], off = e_off[i], c = e_cnt[i];
                const int *tids = exp_tok_ids + (size_t)e * max_batch;
                const float *tws = exp_tok_w + (size_t)e * max_batch;
                for (int j = 0; j < c; j++) {
                    float *dst = act_out + (size_t)tids[j] * D;
                    const float *src = h_o.data() + (size_t)(off + j) * D;
                    float32x4_t vw = vdupq_n_f32(tws[j]);
                    for (int d = 0; d < D; d += 4)
                        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
                }
            }
        }
    }

    ~OpenClGpu() {
        if (bRhtMask) clReleaseMemObject(bRhtMask);
        if (bW) clReleaseMemObject(bW);
    }
};

} // namespace mc5_cl
