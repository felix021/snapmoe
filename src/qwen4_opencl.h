#pragma once
// ============================================================================
// SnapMoE Qwen4-35B-A3B Adreno 840 Zero-Copy OpenCL Q2_0 MoE Co-Processor
//
// Runs native ggml BlockQ2_0 (18B/64w, {-1,0,+1,+2}*d) MoE experts directly
// from pinned host RAM via zero-copy CL_MEM_USE_HOST_PTR (0 extra VRAM!):
//   1. Fused Gate + Up + SiLU + Mul -> Q8_0 intermediate in 1 GPU kernel!
//   2. Down projection directly from Q2_0 x Q8_0 (DP4A dot_acc_sat) -> F32!
//   3. Single clFinish() per layer -> runs 100% concurrently with Hexagon v81
//      HMX NPU (Prefill) OR 6x Oryon CPU mid-cores (Decode B=1 & DFlash2 B=4..8)!
// ============================================================================
#include "kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <dlfcn.h>
#include <arm_neon.h>

namespace qwen4_cl {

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

static const char *QWEN4_CL_KERNELS = R"(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// Helper: unpack 1 BlockQ2_0 byte (4 x 2-bit values in {0,1,2,3}) -> char4 in {-1,0,+1,+2}
inline char4 q2_unpack4(uchar b) {
    return (char4)(
        (char)((b & 3u) - 1),
        (char)(((b >> 2) & 3u) - 1),
        (char)(((b >> 4) & 3u) - 1),
        (char)(((b >> 6) & 3u) - 1)
    );
}

// ============================================================================
// 1. Fused Q2_0 Gate + Up + SiLU*Up (1 thread per output row m in 0..MI-1, ai in 0..n_act-1)
//    Reads BlockQ2_0 (18 bytes = 2B half d + 16B qs = 64 weights) ONCE per tile of up to 4 tokens!
//    Input X_q8 is packed as flat int8[tot_toks, K] + half d_x[tot_toks, K/32] for aligned uint loads!
// ============================================================================
__kernel void qwen4_moe_q2_gu_swiglu(
    __global const uchar *G_base,
    __global const uchar *U_base,
    const ulong g_slice, const ulong u_slice,
    __global const int   *e_ids,
    __global const int   *e_off,
    __global const int   *e_cnt,
    __global const uint  *X_qs,   // [tot_toks, K/4] (4 int8s per uint)
    __global const half  *X_ds,   // [tot_toks, K/32]
    __global float       *H_out,  // [tot_toks, MI]
    const int MI, const int K
) {
    int m  = get_global_id(0);
    int ai = get_global_id(1);
    if (m >= MI) return;

    int eid = e_ids[ai];
    int off = e_off[ai];
    int cnt = e_cnt[ai];
    int nb64 = K >> 6;
    int nb32 = K >> 5;
    int nk4  = K >> 2;
    size_t row_bytes = (size_t)nb64 * 18;

    __global const uchar *gr = G_base + (size_t)eid * g_slice + (size_t)m * row_bytes;
    __global const uchar *ur = U_base + (size_t)eid * u_slice + (size_t)m * row_bytes;

    for (int tb0 = 0; tb0 < cnt; tb0 += 4) {
        int n = min(4, cnt - tb0);
        int s0 = off + tb0;
        int s1 = s0 + (n > 1 ? 1 : 0);
        int s2 = s0 + (n > 2 ? 2 : 0);
        int s3 = s0 + (n > 3 ? 3 : 0);

        __global const uint *xq0 = X_qs + (size_t)s0 * nk4;
        __global const uint *xq1 = X_qs + (size_t)s1 * nk4;
        __global const uint *xq2 = X_qs + (size_t)s2 * nk4;
        __global const uint *xq3 = X_qs + (size_t)s3 * nk4;
        __global const half *xd0 = X_ds + (size_t)s0 * nb32;
        __global const half *xd1 = X_ds + (size_t)s1 * nb32;
        __global const half *xd2 = X_ds + (size_t)s2 * nb32;
        __global const half *xd3 = X_ds + (size_t)s3 * nb32;

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

        for (int b = 0; b < nb64; b++) {
            __global const uchar *gb = gr + b * 18;
            __global const uchar *ub = ur + b * 18;
            float dg = (float)vload_half(0, (__global const half *)gb);
            float du = (float)vload_half(0, (__global const half *)ub);
            int xbase = b * 16;

            int ig0a = 0, ig0b = 0, iu0a = 0, iu0b = 0;
            int ig1a = 0, ig1b = 0, iu1a = 0, iu1b = 0;
            int ig2a = 0, ig2b = 0, iu2a = 0, iu2b = 0;
            int ig3a = 0, ig3b = 0, iu3a = 0, iu3b = 0;

            #pragma unroll 4
            for (int j = 0; j < 8; j++) {
                char4 wg = q2_unpack4(gb[2 + j]);
                char4 wu = q2_unpack4(ub[2 + j]);
                char4 xv0 = as_char4(xq0[xbase + j]);
                ig0a = dot_acc_sat(wg, xv0, ig0a);
                iu0a = dot_acc_sat(wu, xv0, iu0a);
                if (n > 1) {
                    char4 xv1 = as_char4(xq1[xbase + j]);
                    ig1a = dot_acc_sat(wg, xv1, ig1a);
                    iu1a = dot_acc_sat(wu, xv1, iu1a);
                }
                if (n > 2) {
                    char4 xv2 = as_char4(xq2[xbase + j]);
                    ig2a = dot_acc_sat(wg, xv2, ig2a);
                    iu2a = dot_acc_sat(wu, xv2, iu2a);
                }
                if (n > 3) {
                    char4 xv3 = as_char4(xq3[xbase + j]);
                    ig3a = dot_acc_sat(wg, xv3, ig3a);
                    iu3a = dot_acc_sat(wu, xv3, iu3a);
                }
            }
            #pragma unroll 4
            for (int j = 8; j < 16; j++) {
                char4 wg = q2_unpack4(gb[2 + j]);
                char4 wu = q2_unpack4(ub[2 + j]);
                char4 xv0 = as_char4(xq0[xbase + j]);
                ig0b = dot_acc_sat(wg, xv0, ig0b);
                iu0b = dot_acc_sat(wu, xv0, iu0b);
                if (n > 1) {
                    char4 xv1 = as_char4(xq1[xbase + j]);
                    ig1b = dot_acc_sat(wg, xv1, ig1b);
                    iu1b = dot_acc_sat(wu, xv1, iu1b);
                }
                if (n > 2) {
                    char4 xv2 = as_char4(xq2[xbase + j]);
                    ig2b = dot_acc_sat(wg, xv2, ig2b);
                    iu2b = dot_acc_sat(wu, xv2, iu2b);
                }
                if (n > 3) {
                    char4 xv3 = as_char4(xq3[xbase + j]);
                    ig3b = dot_acc_sat(wg, xv3, ig3b);
                    iu3b = dot_acc_sat(wu, xv3, iu3b);
                }
            }

            {
                float dx_a = (float)xd0[2 * b + 0], dx_b = (float)xd0[2 * b + 1];
                ag0 += dg * (dx_a * (float)ig0a + dx_b * (float)ig0b);
                au0 += du * (dx_a * (float)iu0a + dx_b * (float)iu0b);
            }
            if (n > 1) {
                float dx_a = (float)xd1[2 * b + 0], dx_b = (float)xd1[2 * b + 1];
                ag1 += dg * (dx_a * (float)ig1a + dx_b * (float)ig1b);
                au1 += du * (dx_a * (float)iu1a + dx_b * (float)iu1b);
            }
            if (n > 2) {
                float dx_a = (float)xd2[2 * b + 0], dx_b = (float)xd2[2 * b + 1];
                ag2 += dg * (dx_a * (float)ig2a + dx_b * (float)ig2b);
                au2 += du * (dx_a * (float)iu2a + dx_b * (float)iu2b);
            }
            if (n > 3) {
                float dx_a = (float)xd3[2 * b + 0], dx_b = (float)xd3[2 * b + 1];
                ag3 += dg * (dx_a * (float)ig3a + dx_b * (float)ig3b);
                au3 += du * (dx_a * (float)iu3a + dx_b * (float)iu3b);
            }
        }

        H_out[(size_t)s0 * MI + m] = (ag0 / (1.0f + native_exp(-ag0))) * au0;
        if (n > 1) H_out[(size_t)s1 * MI + m] = (ag1 / (1.0f + native_exp(-ag1))) * au1;
        if (n > 2) H_out[(size_t)s2 * MI + m] = (ag2 / (1.0f + native_exp(-ag2))) * au2;
        if (n > 3) H_out[(size_t)s3 * MI + m] = (ag3 / (1.0f + native_exp(-ag3))) * au3;
    }
}

// ============================================================================
// 2. Quantize F32 H_out[tot_toks, MI] -> Q8_0 (H_qs[tot_toks, MI/4], H_ds[tot_toks, MI/32])
//    1 WG (32 threads) = 1 32-element block -> zero CPU round-trip!
// ============================================================================
__kernel void qwen4_quant_f32_to_q8(
    __global const float *H_in,
    __global char        *H_qs,
    __global half        *H_ds,
    const int tot_blocks
) {
    int blk = get_group_id(0);
    if (blk >= tot_blocks) return;
    int tid = get_local_id(0); // 0..31
    __local float vals[32];
    __local float smax[32];

    float v = H_in[(size_t)blk * 32 + tid];
    vals[tid] = v;
    smax[tid] = fabs(v);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmax(smax[tid], smax[tid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float d = smax[0] / 127.0f;
    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    int q = clamp((int)rint(v * id), -127, 127);
    H_qs[(size_t)blk * 32 + tid] = (char)q;
    if (tid == 0) H_ds[blk] = (half)d;
}

// ============================================================================
// 3. Q2_0 Down Projection (1 thread per output row m in 0..D-1, ai in 0..n_act-1)
//    Reads BlockQ2_0 weight row ONCE per tile of up to 4 tokens!
// ============================================================================
__kernel void qwen4_moe_q2_down(
    __global const uchar *D_base,
    const ulong d_slice,
    __global const int   *e_ids,
    __global const int   *e_off,
    __global const int   *e_cnt,
    __global const uint  *H_qs,   // [tot_toks, MI/4]
    __global const half  *H_ds,   // [tot_toks, MI/32]
    __global float       *Y_out,  // [tot_toks, D]
    const int D, const int MI
) {
    int m  = get_global_id(0);
    int ai = get_global_id(1);
    if (m >= D) return;

    int eid = e_ids[ai];
    int off = e_off[ai];
    int cnt = e_cnt[ai];
    int nb64 = MI >> 6;
    int nb32 = MI >> 5;
    int nk4  = MI >> 2;
    size_t row_bytes = (size_t)nb64 * 18;

    __global const uchar *dr = D_base + (size_t)eid * d_slice + (size_t)m * row_bytes;

    for (int tb0 = 0; tb0 < cnt; tb0 += 4) {
        int n = min(4, cnt - tb0);
        int s0 = off + tb0;
        int s1 = s0 + (n > 1 ? 1 : 0);
        int s2 = s0 + (n > 2 ? 2 : 0);
        int s3 = s0 + (n > 3 ? 3 : 0);

        __global const uint *hq0 = H_qs + (size_t)s0 * nk4;
        __global const uint *hq1 = H_qs + (size_t)s1 * nk4;
        __global const uint *hq2 = H_qs + (size_t)s2 * nk4;
        __global const uint *hq3 = H_qs + (size_t)s3 * nk4;
        __global const half *hd0 = H_ds + (size_t)s0 * nb32;
        __global const half *hd1 = H_ds + (size_t)s1 * nb32;
        __global const half *hd2 = H_ds + (size_t)s2 * nb32;
        __global const half *hd3 = H_ds + (size_t)s3 * nb32;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = 0; b < nb64; b++) {
            __global const uchar *db = dr + b * 18;
            float dd = (float)vload_half(0, (__global const half *)db);
            int hbase = b * 16;

            int i0a = 0, i0b = 0, i1a = 0, i1b = 0, i2a = 0, i2b = 0, i3a = 0, i3b = 0;

            #pragma unroll 4
            for (int j = 0; j < 8; j++) {
                char4 wd = q2_unpack4(db[2 + j]);
                i0a = dot_acc_sat(wd, as_char4(hq0[hbase + j]), i0a);
                if (n > 1) i1a = dot_acc_sat(wd, as_char4(hq1[hbase + j]), i1a);
                if (n > 2) i2a = dot_acc_sat(wd, as_char4(hq2[hbase + j]), i2a);
                if (n > 3) i3a = dot_acc_sat(wd, as_char4(hq3[hbase + j]), i3a);
            }
            #pragma unroll 4
            for (int j = 8; j < 16; j++) {
                char4 wd = q2_unpack4(db[2 + j]);
                i0b = dot_acc_sat(wd, as_char4(hq0[hbase + j]), i0b);
                if (n > 1) i1b = dot_acc_sat(wd, as_char4(hq1[hbase + j]), i1b);
                if (n > 2) i2b = dot_acc_sat(wd, as_char4(hq2[hbase + j]), i2b);
                if (n > 3) i3b = dot_acc_sat(wd, as_char4(hq3[hbase + j]), i3b);
            }
            a0 += dd * ((float)hd0[2 * b + 0] * (float)i0a + (float)hd0[2 * b + 1] * (float)i0b);
            if (n > 1) a1 += dd * ((float)hd1[2 * b + 0] * (float)i1a + (float)hd1[2 * b + 1] * (float)i1b);
            if (n > 2) a2 += dd * ((float)hd2[2 * b + 0] * (float)i2a + (float)hd2[2 * b + 1] * (float)i2b);
            if (n > 3) a3 += dd * ((float)hd3[2 * b + 0] * (float)i3a + (float)hd3[2 * b + 1] * (float)i3b);
        }

        Y_out[(size_t)s0 * D + m] = a0;
        if (n > 1) Y_out[(size_t)s1 * D + m] = a1;
        if (n > 2) Y_out[(size_t)s2 * D + m] = a2;
        if (n > 3) Y_out[(size_t)s3 * D + m] = a3;
    }
}
)";

struct Qwen4OpenCLEngine {
    bool ready = false;
    void *lib = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program prog = nullptr;
    cl_kernel k_gu = nullptr, k_quant = nullptr, k_down = nullptr;

    // Function pointers
    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_context (*clCreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = nullptr;
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int*) = nullptr;
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    void*  (*clEnqueueMapBuffer)(cl_command_queue, cl_mem, cl_uint, cl_ulong, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*) = nullptr;
    cl_int (*clEnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clFinish)(cl_command_queue) = nullptr;
    cl_int (*clReleaseMemObject)(cl_mem) = nullptr;
    cl_int (*clReleaseKernel)(cl_kernel) = nullptr;
    cl_int (*clReleaseProgram)(cl_program) = nullptr;
    cl_int (*clReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (*clReleaseContext)(cl_context) = nullptr;

    // Zero-copy per-layer expert buffer handles (0 extra GPU RAM!)
    struct LayerBufs {
        const uint8_t *gp = nullptr, *up = nullptr, *dp = nullptr;
        cl_mem bg = nullptr, bu = nullptr, bd = nullptr;
    };
    std::vector<LayerBufs> lbufs;

    // Persistent scratch buffers on GPU
    int max_slots = 0, D = 2048, MI = 512;
    cl_mem d_eids = nullptr, d_eoff = nullptr, d_ecnt = nullptr;
    cl_mem d_xqs = nullptr, d_xds = nullptr;
    cl_mem d_h = nullptr, d_hqs = nullptr, d_hds = nullptr;
    cl_mem d_y = nullptr;

    std::vector<int8_t> h_xqs;
    std::vector<uint16_t> h_xds;
    std::vector<int> h_eids, h_eoff, h_ecnt;
    std::vector<float> h_y;

    bool init(int n_layers, int D_in, int MI_in, int max_slots_in = 1024) {
        shutdown();
        D = D_in; MI = MI_in; max_slots = max_slots_in;
        static const char *kLibs[] = {
            "/vendor/lib64/libOpenCL.so", "libOpenCL.so", "/system/vendor/lib64/libOpenCL.so", nullptr
        };
        for (int i = 0; kLibs[i]; i++) {
            lib = dlopen(kLibs[i], RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
        if (!lib) return false;
        #define LD(fn) fn = reinterpret_cast<decltype(fn)>(dlsym(lib, #fn)); if (!fn) return false
        LD(clGetPlatformIDs); LD(clGetDeviceIDs); LD(clGetDeviceInfo);
        LD(clCreateContext); LD(clCreateCommandQueue);
        LD(clCreateProgramWithSource); LD(clBuildProgram); LD(clGetProgramBuildInfo);
        LD(clCreateKernel); LD(clCreateBuffer); LD(clSetKernelArg);
        LD(clEnqueueWriteBuffer); LD(clEnqueueReadBuffer);
        LD(clEnqueueMapBuffer); LD(clEnqueueUnmapMemObject);
        LD(clEnqueueNDRangeKernel);
        LD(clFinish); LD(clReleaseMemObject); LD(clReleaseKernel);
        LD(clReleaseProgram); LD(clReleaseCommandQueue); LD(clReleaseContext);
        #undef LD

        cl_uint np = 0;
        if (clGetPlatformIDs(0, nullptr, &np) != 0 || np == 0) return false;
        std::vector<cl_platform_id> plats(np);
        clGetPlatformIDs(np, plats.data(), nullptr);
        cl_device_id dev = nullptr;
        for (auto p : plats) {
            cl_uint nd = 0;
            if (clGetDeviceIDs(p, CL_DEV_GPU, 1, &dev, &nd) == 0 && nd > 0) break;
        }
        if (!dev) return false;

        char dname[256] = {};
        clGetDeviceInfo(dev, 0x102B, sizeof(dname) - 1, dname, nullptr);
        cl_int err = 0;
        ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
        if (!ctx || err != 0) return false;
        queue = clCreateCommandQueue(ctx, dev, 0, &err);
        if (!queue || err != 0) return false;

        const char *src = QWEN4_CL_KERNELS;
        size_t slen = strlen(src);
        prog = clCreateProgramWithSource(ctx, 1, &src, &slen, &err);
        err = clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math", nullptr, nullptr);
        if (err != 0) {
            char log[4096] = {};
            clGetProgramBuildInfo(prog, dev, 0x1183, sizeof(log) - 1, log, nullptr);
            fprintf(stderr, "[qwen4-cl] OpenCL build failed (%d):\n%s\n", err, log);
            shutdown();
            return false;
        }
        k_gu    = clCreateKernel(prog, "qwen4_moe_q2_gu_swiglu", &err);
        k_quant = clCreateKernel(prog, "qwen4_quant_f32_to_q8", &err);
        k_down  = clCreateKernel(prog, "qwen4_moe_q2_down", &err);
        if (!k_gu || !k_quant || !k_down) { shutdown(); return false; }

        lbufs.resize(n_layers);
        d_eids = clCreateBuffer(ctx, CL_RO, 256 * sizeof(int), nullptr, &err);
        d_eoff = clCreateBuffer(ctx, CL_RO, 256 * sizeof(int), nullptr, &err);
        d_ecnt = clCreateBuffer(ctx, CL_RO, 256 * sizeof(int), nullptr, &err);
        d_xqs  = clCreateBuffer(ctx, CL_RO, (size_t)max_slots * D, nullptr, &err);
        d_xds  = clCreateBuffer(ctx, CL_RO, (size_t)max_slots * (D / 32) * 2, nullptr, &err);
        d_h    = clCreateBuffer(ctx, CL_RW, (size_t)max_slots * MI * 4, nullptr, &err);
        d_hqs  = clCreateBuffer(ctx, CL_RW, (size_t)max_slots * MI, nullptr, &err);
        d_hds  = clCreateBuffer(ctx, CL_RW, (size_t)max_slots * (MI / 32) * 2, nullptr, &err);
        d_y    = clCreateBuffer(ctx, CL_WO, (size_t)max_slots * D * 4, nullptr, &err);

        h_xqs.resize((size_t)max_slots * D);
        h_xds.resize((size_t)max_slots * (D / 32));
        h_y.resize((size_t)max_slots * D);
        h_eids.reserve(256); h_eoff.reserve(256); h_ecnt.reserve(256);

        ready = true;
        printf("[qwen4-cl] Adreno GPU OpenCL Q2_0 MoE ready! Device=%s (zero-copy USE_HOST_PTR)\n", dname);
        return true;
    }

    // Allocate TRUE zero-copy shared UMA buffers (CL_MEM_ALLOC_HOST_PTR) for a pinned MoE layer:
    // CPU preads directly into the mapped pointers, flushes once, and BOTH CPU & Adreno 840 GPU
    // share the EXACT SAME physical pages -> 0 MB GPU memory duplication!
    bool alloc_uma_layer(int l, size_t g_bytes, size_t u_bytes, size_t d_bytes,
                         uint8_t *&g_out, uint8_t *&u_out, uint8_t *&d_out) {
        if (!ready || l < 0 || l >= (int)lbufs.size()) return false;
        auto &lb = lbufs[l];
        cl_int err = 0;
        lb.bg = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, g_bytes, nullptr, &err);
        if (!lb.bg || err != 0) return false;
        lb.bu = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, u_bytes, nullptr, &err);
        if (!lb.bu || err != 0) return false;
        lb.bd = clCreateBuffer(ctx, CL_RO | CL_ALLOC_HOST, d_bytes, nullptr, &err);
        if (!lb.bd || err != 0) return false;
        // Map for write (CL_MAP_WRITE = 1<<1)
        g_out = (uint8_t *)clEnqueueMapBuffer(queue, lb.bg, 1, (1ULL << 1), 0, g_bytes, 0, nullptr, nullptr, &err);
        u_out = (uint8_t *)clEnqueueMapBuffer(queue, lb.bu, 1, (1ULL << 1), 0, u_bytes, 0, nullptr, nullptr, &err);
        d_out = (uint8_t *)clEnqueueMapBuffer(queue, lb.bd, 1, (1ULL << 1), 0, d_bytes, 0, nullptr, nullptr, &err);
        if (!g_out || !u_out || !d_out) return false;
        lb.gp = g_out; lb.up = u_out; lb.dp = d_out;
        return true;
    }

    // Flush CPU writes to Adreno SMMU/cache and re-map read-only so CPU & GPU share zero-copy pages!
    void commit_uma_layer(int l, size_t g_bytes, size_t u_bytes, size_t d_bytes,
                          const uint8_t *&g_ptr, const uint8_t *&u_ptr, const uint8_t *&d_ptr) {
        if (!ready || l < 0 || l >= (int)lbufs.size()) return;
        auto &lb = lbufs[l];
        cl_int err = 0;
        clEnqueueUnmapMemObject(queue, lb.bg, const_cast<uint8_t *>(lb.gp), 0, nullptr, nullptr);
        clEnqueueUnmapMemObject(queue, lb.bu, const_cast<uint8_t *>(lb.up), 0, nullptr, nullptr);
        clEnqueueUnmapMemObject(queue, lb.bd, const_cast<uint8_t *>(lb.dp), 0, nullptr, nullptr);
        clFinish(queue);
        // Re-map read-only (CL_MAP_READ = 1<<0) so CPU can also read the exact same physical pages!
        lb.gp = (const uint8_t *)clEnqueueMapBuffer(queue, lb.bg, 1, (1ULL << 0), 0, g_bytes, 0, nullptr, nullptr, &err);
        lb.up = (const uint8_t *)clEnqueueMapBuffer(queue, lb.bu, 1, (1ULL << 0), 0, u_bytes, 0, nullptr, nullptr, &err);
        lb.dp = (const uint8_t *)clEnqueueMapBuffer(queue, lb.bd, 1, (1ULL << 0), 0, d_bytes, 0, nullptr, nullptr, &err);
        g_ptr = lb.gp; u_ptr = lb.up; d_ptr = lb.dp;
    }

    bool layer_ready(int l) const { return ready && l >= 0 && l < (int)lbufs.size() && lbufs[l].bg != nullptr; }

    // Bind zero-copy CL_MEM_USE_HOST_PTR handles onto a layer's expert pointers (0 extra RAM!)
    void bind_layer(int l, const uint8_t *gp, size_t g_bytes, const uint8_t *up, size_t u_bytes, const uint8_t *dp, size_t d_bytes) {
        if (!ready || l < 0 || l >= (int)lbufs.size()) return;
        auto &lb = lbufs[l];
        if (lb.gp == gp && lb.up == up && lb.dp == dp && lb.bg) return;
        if (lb.bg) clReleaseMemObject(lb.bg);
        if (lb.bu) clReleaseMemObject(lb.bu);
        if (lb.bd) clReleaseMemObject(lb.bd);
        cl_int err = 0;
        lb.gp = gp; lb.up = up; lb.dp = dp;
        lb.bg = clCreateBuffer(ctx, CL_RO | CL_USE_HOST, g_bytes, const_cast<uint8_t *>(gp), &err);
        lb.bu = clCreateBuffer(ctx, CL_RO | CL_USE_HOST, u_bytes, const_cast<uint8_t *>(up), &err);
        lb.bd = clCreateBuffer(ctx, CL_RO | CL_USE_HOST, d_bytes, const_cast<uint8_t *>(dp), &err);
    }

    // Run a subset of active Q2_0 experts (`eids[0..n_act-1]`) on Adreno 840 GPU and accumulate weighted outputs into `out_b`!
    void run_experts_q2(
        int l, size_t g_slice, size_t u_slice, size_t d_slice,
        const int *eids, int n_act,
        const int *exp_offsets, const int *bkt_tok, const float *bkt_w,
        const qc::BlockQ8_0 *all_q8, float *out_b, int B
    ) {
        if (!ready || n_act <= 0) return;
        const auto &lb = lbufs[l];
        if (!lb.bg || !lb.bu || !lb.bd) return;

        h_eids.clear(); h_eoff.clear(); h_ecnt.clear();
        int tot = 0;
        for (int i = 0; i < n_act; i++) {
            int e = eids[i];
            int cnt = exp_offsets[e + 1] - exp_offsets[e];
            if (cnt <= 0) continue;
            if (tot + cnt > max_slots) break;
            h_eids.push_back(e);
            h_eoff.push_back(tot);
            h_ecnt.push_back(cnt);
            tot += cnt;
        }
        int na = (int)h_eids.size();
        if (na == 0 || tot == 0) return;

        // Pack flat X_qs & X_ds for GPU coalesced loads
        const int nb32 = D / 32;
        for (int i = 0; i < na; i++) {
            int e = h_eids[i];
            int goff = exp_offsets[e];
            int soff = h_eoff[i];
            int cnt = h_ecnt[i];
            for (int j = 0; j < cnt; j++) {
                int tb = bkt_tok[goff + j];
                const qc::BlockQ8_0 *src = all_q8 + (size_t)tb * nb32;
                int8_t *dq = h_xqs.data() + (size_t)(soff + j) * D;
                uint16_t *dd = h_xds.data() + (size_t)(soff + j) * nb32;
                for (int b = 0; b < nb32; b++) {
                    dd[b] = src[b].d;
                    memcpy(dq + b * 32, src[b].qs, 32);
                }
            }
        }

        clEnqueueWriteBuffer(queue, d_eids, 0, 0, (size_t)na * 4, h_eids.data(), 0, nullptr, nullptr);
        clEnqueueWriteBuffer(queue, d_eoff, 0, 0, (size_t)na * 4, h_eoff.data(), 0, nullptr, nullptr);
        clEnqueueWriteBuffer(queue, d_ecnt, 0, 0, (size_t)na * 4, h_ecnt.data(), 0, nullptr, nullptr);
        clEnqueueWriteBuffer(queue, d_xqs,  0, 0, (size_t)tot * D, h_xqs.data(), 0, nullptr, nullptr);
        clEnqueueWriteBuffer(queue, d_xds,  0, 0, (size_t)tot * nb32 * 2, h_xds.data(), 0, nullptr, nullptr);

        // 1. Gate + Up + SiLU*Up
        cl_ulong gs = (cl_ulong)g_slice, us = (cl_ulong)u_slice, ds = (cl_ulong)d_slice;
        cl_int mi_i = MI, k_i = D, d_i = D;
        clSetKernelArg(k_gu, 0, sizeof(cl_mem), &lb.bg);
        clSetKernelArg(k_gu, 1, sizeof(cl_mem), &lb.bu);
        clSetKernelArg(k_gu, 2, sizeof(cl_ulong), &gs);
        clSetKernelArg(k_gu, 3, sizeof(cl_ulong), &us);
        clSetKernelArg(k_gu, 4, sizeof(cl_mem), &d_eids);
        clSetKernelArg(k_gu, 5, sizeof(cl_mem), &d_eoff);
        clSetKernelArg(k_gu, 6, sizeof(cl_mem), &d_ecnt);
        clSetKernelArg(k_gu, 7, sizeof(cl_mem), &d_xqs);
        clSetKernelArg(k_gu, 8, sizeof(cl_mem), &d_xds);
        clSetKernelArg(k_gu, 9, sizeof(cl_mem), &d_h);
        clSetKernelArg(k_gu, 10, sizeof(cl_int), &mi_i);
        clSetKernelArg(k_gu, 11, sizeof(cl_int), &k_i);
        size_t g_gu[2] = { (size_t)MI, (size_t)na };
        size_t l_gu[2] = { 64, 1 };
        clEnqueueNDRangeKernel(queue, k_gu, 2, nullptr, g_gu, l_gu, 0, nullptr, nullptr);

        // 2. Quantize H_out -> Q8_0 on GPU
        cl_int tot_blks = tot * (MI / 32);
        clSetKernelArg(k_quant, 0, sizeof(cl_mem), &d_h);
        clSetKernelArg(k_quant, 1, sizeof(cl_mem), &d_hqs);
        clSetKernelArg(k_quant, 2, sizeof(cl_mem), &d_hds);
        clSetKernelArg(k_quant, 3, sizeof(cl_int), &tot_blks);
        size_t g_q = (size_t)tot_blks * 32;
        size_t l_q = 32;
        clEnqueueNDRangeKernel(queue, k_quant, 1, nullptr, &g_q, &l_q, 0, nullptr, nullptr);

        // 3. Down projection
        clSetKernelArg(k_down, 0, sizeof(cl_mem), &lb.bd);
        clSetKernelArg(k_down, 1, sizeof(cl_ulong), &ds);
        clSetKernelArg(k_down, 2, sizeof(cl_mem), &d_eids);
        clSetKernelArg(k_down, 3, sizeof(cl_mem), &d_eoff);
        clSetKernelArg(k_down, 4, sizeof(cl_mem), &d_ecnt);
        clSetKernelArg(k_down, 5, sizeof(cl_mem), &d_hqs);
        clSetKernelArg(k_down, 6, sizeof(cl_mem), &d_hds);
        clSetKernelArg(k_down, 7, sizeof(cl_mem), &d_y);
        clSetKernelArg(k_down, 8, sizeof(cl_int), &d_i);
        clSetKernelArg(k_down, 9, sizeof(cl_int), &mi_i);
        size_t g_dn[2] = { (size_t)D, (size_t)na };
        size_t l_dn[2] = { 64, 1 };
        clEnqueueNDRangeKernel(queue, k_down, 2, nullptr, g_dn, l_dn, 0, nullptr, nullptr);

        // Single blocking readback (1 sync per layer!)
        clEnqueueReadBuffer(queue, d_y, 1, 0, (size_t)tot * D * 4, h_y.data(), 0, nullptr, nullptr);

        // Scatter weighted outputs into out_b
        for (int i = 0; i < na; i++) {
            int e = h_eids[i];
            int goff = exp_offsets[e];
            int soff = h_eoff[i];
            int cnt = h_ecnt[i];
            for (int j = 0; j < cnt; j++) {
                int tb = bkt_tok[goff + j];
                float w = bkt_w[goff + j];
                float *dst = out_b + (size_t)tb * D;
                const float *src = h_y.data() + (size_t)(soff + j) * D;
                float32x4_t vw = vdupq_n_f32(w);
                for (int d = 0; d < D; d += 4)
                    vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
            }
        }
    }

    void shutdown() {
        for (auto &lb : lbufs) {
            if (lb.bg) clReleaseMemObject(lb.bg);
            if (lb.bu) clReleaseMemObject(lb.bu);
            if (lb.bd) clReleaseMemObject(lb.bd);
        }
        lbufs.clear();
        auto rel = [&](cl_mem &m) { if (m) { clReleaseMemObject(m); m = nullptr; } };
        rel(d_eids); rel(d_eoff); rel(d_ecnt);
        rel(d_xqs); rel(d_xds); rel(d_h); rel(d_hqs); rel(d_hds); rel(d_y);
        if (k_gu)    { clReleaseKernel(k_gu); k_gu = nullptr; }
        if (k_quant) { clReleaseKernel(k_quant); k_quant = nullptr; }
        if (k_down)  { clReleaseKernel(k_down); k_down = nullptr; }
        if (prog)    { clReleaseProgram(prog); prog = nullptr; }
        if (queue)   { clReleaseCommandQueue(queue); queue = nullptr; }
        if (ctx)     { clReleaseContext(ctx); ctx = nullptr; }
        if (lib)     { dlclose(lib); lib = nullptr; }
        ready = false;
    }

    ~Qwen4OpenCLEngine() { shutdown(); }
};

} // namespace qwen4_cl
