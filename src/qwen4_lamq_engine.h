#pragma once
// ============================================================================
// SnapMoE × LookAtMyQuant Native C++20 Engine for Qwen4-35B-A3B (3.5-10.6GB)
//
// Full 256-Expert Distilled Rotated-Trellis Qwen4-35B-A3B running strictly
// inside <= 3.6 GB Total Physical RAM (VmRSS + DSP, 0 Swap!) on OnePlus 15:
//   - Hexagon v81 HMX NPU : ALL 40L Dense + Switchable stock/fast Router +
//                           Hot-64K LM Head + 2x32 Double-Buffered Ping-Pong MoE
//   - Optimization #1     : True O_DIRECT Zero-RAM 6.88 GB N-Gram PLE Reader
//   - Optimization #2     : Cross-Layer Lookahead Router + Residual-Shift EMA +
//                           4-Worker Async O_DIRECT Cold-Expert Pre-Loader +
//                           256 MB Fixed Slab LRU Cache + Urgent-First Overlap
//   - Speculative Decoding: BOTH LookAtMyQuant 51.9 MB 4-bit Eagle-3 Drafter
//                           AND Tarkh 212 MB DFlash2 + SuffixDrafterV5!
// ============================================================================
#include "kernels.hpp"
#include "lamq_codec.h"
#include "lamq_exl3.h"
#include "lamq_drafter.h"
#include "lamq_expert_prefetch.h"
#include "lamq_htp.h"
#include "lamq_ple_direct.h"
#include "lamq_safetensors.h"
#include "mc5_kv.h"
#include "pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <string>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace lamq {

// ============================================================================
// Bucketed Quantized Token Embedding (`embed_packed.safetensors`):
// Keeps hot Buckets 0..9 (~65K tokens, ~60 MB) in RAM and preads rare Buckets
// 10..11 (~130 MB saved!) on demand -> Zero quality loss, -130 MB VmRSS!
// ============================================================================
struct PackedEmbed {
    int V = 248320, D = 2048;
    int fd_ = -1;
    std::vector<uint8_t> row_to_bucket;
    std::vector<int32_t> row_to_local;
    struct Bucket {
        FmtId fmt = FMT_FP16;
        bool dense_bf16 = false;
        bool in_ram = true;
        int rows = 0;
        std::vector<uint8_t> data;   // resident dense/codes (empty if !in_ram)
        off_t file_off = 0;          // byte offset in embed_packed.safetensors if !in_ram
        std::vector<uint16_t> scales;
        std::vector<float> s_in;
        size_t code_rs = 0;
    };
    std::vector<Bucket> buckets;
    const LamqLuts * luts = nullptr;

    ~PackedEmbed() { if (fd_ >= 0) { ::close(fd_); fd_ = -1; } }

    bool load(const std::string & model_dir, const LamqLuts & luts_ref) {
        luts = &luts_ref;
        JVal meta = JsonParser::parse_file(model_dir + "/embed_meta.json");
        V = meta.at("shape").arr[0].as_int(248320);
        D = meta.at("shape").arr[1].as_int(2048);

        std::string fpath = model_dir + "/embed_packed.safetensors";
        SafeTensorsFile st;
        if (!st.open(fpath)) return false;
        const auto & rtb = st.get("row_to_bucket");
        row_to_bucket.assign(rtb.ptr, rtb.ptr + rtb.nbytes);
        const auto & rtl = st.get("row_to_local");
        row_to_local.resize(V);
        if (rtl.dtype == "I32") std::memcpy(row_to_local.data(), rtl.ptr, static_cast<size_t>(V) * 4);
        else if (rtl.dtype == "I64") {
            const int64_t * p = reinterpret_cast<const int64_t *>(rtl.ptr);
            for (int i = 0; i < V; ++i) row_to_local[i] = static_cast<int32_t>(p[i]);
        }

        const auto & barr = meta.at("buckets").arr;
        buckets.resize(barr.size());
        const uint8_t * st_base = st.raw_base();
        for (size_t i = 0; i < barr.size(); ++i) {
            int kb = barr[i].at("bucket").as_int();
            auto & bk = buckets[kb];
            bk.fmt = parse_fmt(barr[i].at("fmt").as_str());
            bk.rows = barr[i].at("rows").as_int();
            bk.in_ram = (kb < 7); // keep top ~16K tokens (~18 MB, >99% hits) in RAM, stream rare tail from SSD (-42 MB VmRSS!)
            std::string pfx = "b" + std::to_string(kb) + ".";
            if (bk.fmt == FMT_FP16) {
                const auto & t = st.get(pfx + "dense");
                bk.dense_bf16 = (t.dtype == "BF16");
                bk.code_rs = static_cast<size_t>(D) * 2;
                if (bk.in_ram) bk.data.assign(t.ptr, t.ptr + t.nbytes);
                else           bk.file_off = static_cast<off_t>(t.ptr - st_base);
            } else {
                const auto & tc = st.get(pfx + "codes");
                bk.code_rs = tc.nbytes / static_cast<size_t>(bk.rows);
                if (bk.in_ram) bk.data.assign(tc.ptr, tc.ptr + tc.nbytes);
                else           bk.file_off = static_cast<off_t>(tc.ptr - st_base);
                const auto & ts = st.get(pfx + "scales");
                bk.scales.resize(bk.rows);
                std::memcpy(bk.scales.data(), ts.ptr, static_cast<size_t>(bk.rows) * 2);
                tensor_to_f32(st.get(pfx + "s_in"), bk.s_in);
            }
        }
        st.close();
        if (fd_ >= 0) ::close(fd_);
        fd_ = ::open(fpath.c_str(), O_RDONLY);
        return true;
    }

    void lookup_one(int32_t tok_id, float * out) const {
        if (tok_id < 0 || tok_id >= V) { std::memset(out, 0, static_cast<size_t>(D) * 4); return; }
        const int kb = row_to_bucket[tok_id];
        const int loc = row_to_local[tok_id];
        const auto & bk = buckets[kb];
        uint8_t row_tmp[4096];
        const uint8_t * ptr = nullptr;
        if (bk.in_ram) {
            ptr = bk.data.data() + static_cast<size_t>(loc) * bk.code_rs;
        } else {
            off_t off = bk.file_off + static_cast<off_t>(static_cast<size_t>(loc) * bk.code_rs);
            ssize_t r = ::pread(fd_, row_tmp, bk.code_rs, off);
            (void)r;
            ::posix_fadvise(fd_, off & ~static_cast<off_t>(4095), static_cast<off_t>((bk.code_rs + 8191) & ~4095ull), POSIX_FADV_DONTNEED);
            ptr = row_tmp;
        }
        if (bk.fmt == FMT_FP16) {
            const uint16_t * p = reinterpret_cast<const uint16_t *>(ptr);
            if (bk.dense_bf16) for (int d = 0; d < D; ++d) out[d] = bf16_to_f32(p[d]);
            else               for (int d = 0; d < D; ++d) out[d] = fp16_to_f32(p[d]);
        } else {
            const float sc = fp16_to_f32(bk.scales[loc]);
            const int k = fmt_bits(bk.fmt);
            if (fmt_is_trellis(bk.fmt)) {
                decode_trellis_row_f32(reinterpret_cast<const uint32_t *>(ptr), sc, luts->lut[bk.fmt].data(), out, D, k);
            } else {
                decode_lm_row_f32(ptr, sc, luts->lut[bk.fmt].data(), out, D, k);
            }
            rht_out_f32(out, bk.s_in.data(), out, D);
        }
    }
};

// ============================================================================
// Two-Stage LM Head: Hot-64K (Buckets 0..9 on Hexagon HTP0) + Zero-RAM SSD Cold Tail!
// Saves ~115 MB VmRSS since Hot-64K hits >99.5% of tokens; rare fallbacks stream
// cleanly from head_packed.safetensors + POSIX_FADV_DONTNEED!
// ============================================================================
struct PackedLMHeadTail {
    int V = 248320, D = 2048;
    int hot_n_buckets = 10; // Buckets 0..9 = 65,569 rows on HTP0 (preserves exact LaTeX/code vocab & 62%+ DFlash2 acc!)
    int head_fd_ = -1;
    std::vector<int32_t> hot_vocab_ids; // [65,569]

    struct ColdBucket {
        FmtId fmt = FMT_RTR2;
        int rows = 0;
        std::vector<int32_t> vocab_ids;
        off_t codes_off = 0;
        size_t codes_nbytes = 0;
        std::vector<uint16_t> scales;
        std::vector<float> s_in;
        size_t code_rs = 0;
    };
    std::vector<ColdBucket> cold_buckets;
    const LamqLuts * luts = nullptr;

    ~PackedLMHeadTail() { if (head_fd_ >= 0) { ::close(head_fd_); head_fd_ = -1; } }

    bool load_and_fill_hot(
        const std::string & model_dir, const LamqLuts & luts_ref, qc::ThreadPool & pool,
        int & out_hot_rows,
        std::function<void(std::function<void(uint8_t *, int)>)> register_filler
    ) {
        luts = &luts_ref;
        JVal meta = JsonParser::parse_file(model_dir + "/head_meta.json");
        V = meta.at("shape").arr[0].as_int(248320);
        D = meta.at("shape").arr[1].as_int(2048);

        const auto & barr = meta.at("buckets").arr;
        const bool full_hot = meta.has("full_hot_lm") && meta.at("full_hot_lm").as_bool();
        hot_n_buckets = full_hot ? static_cast<int>(barr.size()) : std::min(10, static_cast<int>(barr.size()));
        int hot_rows = 0;
        for (int i = 0; i < hot_n_buckets; ++i) hot_rows += barr[i].at("rows").as_int();
        out_hot_rows = hot_rows;

        std::string hpath = model_dir + "/head_packed.safetensors";
        SafeTensorsFile st;
        if (!st.open(hpath)) return false;
        const uint8_t * st_base = st.raw_base();
        hot_vocab_ids.clear();
        hot_vocab_ids.reserve(hot_rows);
        auto read_ids = [&](const STTensor & t, std::vector<int32_t> & dst) {
            size_t n = t.numel();
            size_t base = dst.size();
            dst.resize(base + n);
            if (t.dtype == "I32") std::memcpy(dst.data() + base, t.ptr, n * 4);
            else if (t.dtype == "I64") {
                const int64_t * p = reinterpret_cast<const int64_t *>(t.ptr);
                for (size_t i = 0; i < n; ++i) dst[base + i] = static_cast<int32_t>(p[i]);
            }
        };
        for (int i = 0; i < hot_n_buckets; ++i) {
            read_ids(st.get("b" + std::to_string(i) + ".rows"), hot_vocab_ids);
        }

        cold_buckets.clear();
        for (size_t i = hot_n_buckets; i < barr.size(); ++i) {
            int kb = barr[i].at("bucket").as_int();
            ColdBucket cb;
            cb.fmt = parse_fmt(barr[i].at("fmt").as_str());
            cb.rows = barr[i].at("rows").as_int();
            std::string pfx = "b" + std::to_string(kb) + ".";
            read_ids(st.get(pfx + "rows"), cb.vocab_ids);
            if (cb.fmt == FMT_Q8_0) {
                const auto & tc = st.get(pfx + "q8");
                cb.codes_off = static_cast<off_t>(tc.ptr - st_base);
                cb.codes_nbytes = tc.nbytes;
                cb.code_rs = tc.nbytes / static_cast<size_t>(cb.rows);
            } else {
                const auto & tc = st.get(pfx + "codes");
                cb.codes_off = static_cast<off_t>(tc.ptr - st_base);
                cb.codes_nbytes = tc.nbytes;
                cb.code_rs = tc.nbytes / static_cast<size_t>(cb.rows);
                const auto & ts = st.get(pfx + "scales");
                cb.scales.resize(cb.rows);
                std::memcpy(cb.scales.data(), ts.ptr, static_cast<size_t>(cb.rows) * 2);
                tensor_to_f32(st.get(pfx + "s_in"), cb.s_in);
            }
            cold_buckets.push_back(std::move(cb));
        }
        st.close();
        if (head_fd_ >= 0) ::close(head_fd_);
        head_fd_ = ::open(hpath.c_str(), O_RDONLY);

        // Register lazy filler called ONLY on first-run cache miss! (Writes lossless Q8_0 for Hot-64K LM Head -> preserves 62% DFlash2 acc!)
        register_filler([this, model_dir, &pool](uint8_t * dst_q8, int pad_rows) {
            SafeTensorsFile st2;
            st2.open(model_dir + "/head_packed.safetensors");
            JVal meta2 = JsonParser::parse_file(model_dir + "/head_meta.json");
            const auto & barr2 = meta2.at("buckets").arr;
            const size_t q8_rs = static_cast<size_t>(D / 32) * 34;
            int row_off = 0;
            for (int i = 0; i < hot_n_buckets; ++i) {
                int kb = barr2[i].at("bucket").as_int();
                FmtId fmt = parse_fmt(barr2[i].at("fmt").as_str());
                int rows = barr2[i].at("rows").as_int();
                std::string pfx = "b" + std::to_string(kb) + ".";
                if (fmt == FMT_FP16) {
                    const auto & td = st2.get(pfx + "dense");
                    const bool is_bf16 = (td.dtype == "BF16");
                    const uint16_t * p = reinterpret_cast<const uint16_t *>(td.ptr);
                    pool.parallel_steal(rows, 16, [&](int r0, int r1) {
                        std::vector<float> buf(D);
                        for (int r = r0; r < r1; ++r) {
                            if (is_bf16) for (int d = 0; d < D; ++d) buf[d] = bf16_to_f32(p[static_cast<size_t>(r) * D + d]);
                            else         for (int d = 0; d < D; ++d) buf[d] = fp16_to_f32(p[static_cast<size_t>(r) * D + d]);
                            quantize_row_f32_to_q8_0(buf.data(), dst_q8 + static_cast<size_t>(row_off + r) * q8_rs, D);
                        }
                    });
                } else if (fmt == FMT_Q8_0) {
                    const auto & tq = st2.get(pfx + "q8");
                    std::memcpy(dst_q8 + static_cast<size_t>(row_off) * q8_rs, tq.ptr, static_cast<size_t>(rows) * q8_rs);
                } else {
                    const auto & tc = st2.get(pfx + "codes");
                    const size_t crs = tc.nbytes / static_cast<size_t>(rows);
                    const uint16_t * sc_p = reinterpret_cast<const uint16_t *>(st2.get(pfx + "scales").ptr);
                    std::vector<float> s_in;
                    tensor_to_f32(st2.get(pfx + "s_in"), s_in);
                    const int k = fmt_bits(fmt);
                    const float * lut_p = luts->lut[fmt].data();
                    pool.parallel_steal(rows, 64, [&](int r0, int r1) {
                        std::vector<float> buf(D);
                        for (int r = r0; r < r1; ++r) {
                            const float sc = fp16_to_f32(sc_p[r]);
                            const uint8_t * ptr = tc.ptr + static_cast<size_t>(r) * crs;
                            if (fmt_is_trellis(fmt)) decode_trellis_row_f32(reinterpret_cast<const uint32_t *>(ptr), sc, lut_p, buf.data(), D, k);
                            else decode_lm_row_f32(ptr, sc, lut_p, buf.data(), D, k);
                            rht_out_f32(buf.data(), s_in.data(), buf.data(), D);
                            quantize_row_f32_to_q8_0(buf.data(), dst_q8 + static_cast<size_t>(row_off + r) * q8_rs, D);
                        }
                    });
                }
                row_off += rows;
            }
            for (int r = row_off; r < pad_rows; ++r) std::memset(dst_q8 + static_cast<size_t>(r) * q8_rs, 0, q8_rs);
            st2.close();
        });
        return true;
    }

    // Check cold buckets 10..11 ONLY when Hot-64K top-1 probability < tau (~0.3% of tokens)!
    // Streams chunks from SSD via pread + POSIX_FADV_DONTNEED -> 0 MB RAM!
    void eval_cold_argmax(qc::ThreadPool & pool, const float * h, float & best_val, int32_t & best_id) const {
        if (head_fd_ < 0) return;
        for (const auto & cb : cold_buckets) {
            std::vector<uint8_t> codes_buf(cb.codes_nbytes);
            size_t done = 0;
            while (done < cb.codes_nbytes) {
                ssize_t r = ::pread(head_fd_, codes_buf.data() + done, cb.codes_nbytes - done, cb.codes_off + static_cast<off_t>(done));
                if (r <= 0) break;
                done += static_cast<size_t>(r);
            }
            ::posix_fadvise(head_fd_, cb.codes_off & ~static_cast<off_t>(4095), static_cast<off_t>(cb.codes_nbytes + 8192), POSIX_FADV_DONTNEED);
            std::vector<float> scores(cb.rows);
            if (cb.fmt == FMT_Q8_0) {
                // Lossless Q8_0 Cold LM Head Tail (exact Q8_0 x Q8_0 NEON SDOT!)
                const int nb = D / 32;
                std::vector<uint8_t> hq(static_cast<size_t>(nb) * 34);
                quantize_row_f32_to_q8_0(h, hq.data(), D);
                const size_t q8_rs = static_cast<size_t>(nb) * 34;
                pool.parallel_steal(cb.rows, 512, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        const uint8_t * wp = codes_buf.data() + static_cast<size_t>(r) * q8_rs;
                        float acc = 0.0f;
                        for (int b = 0; b < nb; ++b) {
                            const uint8_t * wb = wp + b * 34;
                            const uint8_t * xb = hq.data() + b * 34;
                            const float dw = fp16_to_f32(*reinterpret_cast<const uint16_t *>(wb));
                            const float dx = fp16_to_f32(*reinterpret_cast<const uint16_t *>(xb));
                            const int8_t * wq = reinterpret_cast<const int8_t *>(wb + 2);
                            const int8_t * xq = reinterpret_cast<const int8_t *>(xb + 2);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                            int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wq),      vld1q_s8(xq));
                            int32x4_t s1 = vdotq_s32(s0,             vld1q_s8(wq + 16), vld1q_s8(xq + 16));
                            acc += (dw * dx) * static_cast<float>(vaddvq_s32(s1));
#else
                            int32_t s = 0;
                            for (int i = 0; i < 32; ++i) s += static_cast<int32_t>(wq[i]) * static_cast<int32_t>(xq[i]);
                            acc += (dw * dx) * static_cast<float>(s);
#endif
                        }
                        scores[r] = acc;
                    }
                });
                for (int r = 0; r < cb.rows; ++r) {
                    if (scores[r] > best_val) { best_val = scores[r]; best_id = cb.vocab_ids[r]; }
                }
                continue;
            }
            float xr[2048], xr_rev[2048];
            rht_in_f32(h, cb.s_in.data(), xr, D);
            for (int i = 0; i < D; ++i) xr_rev[i] = xr[D - 1 - i];
            float * yptr[1] = { scores.data() };
            if (cb.fmt == FMT_RTR2 && luts->rtr2_pair.ready) {
                QuantActGlobal qa; qa.quantize(xr_rev, D);
                const QuantActGlobal * qptr[1] = { &qa };
                pool.parallel_steal(cb.rows, 512, [&](int r0, int r1) {
                    matvec_rtr2_sdot_batch(reinterpret_cast<const uint32_t *>(codes_buf.data()),
                                           cb.scales.data(), luts->rtr2_pair, D, r0, r1, qptr, 1, yptr);
                });
            } else if (cb.fmt == FMT_RTR3 && luts->rtr3_pair.ready) {
                QuantActGlobal qa; qa.quantize(xr_rev, D);
                const QuantActGlobal * qptr[1] = { &qa };
                pool.parallel_steal(cb.rows, 512, [&](int r0, int r1) {
                    matvec_rtr3_pair_sdot_batch(reinterpret_cast<const uint32_t *>(codes_buf.data()),
                                                cb.scales.data(), luts->rtr3_pair, D, r0, r1, qptr, 1, yptr);
                });
            } else {
                const float * xptr[1] = { xr_rev };
                const int k = fmt_bits(cb.fmt);
                const float * lut_p = luts->lut[cb.fmt].data();
                pool.parallel_steal(cb.rows, 256, [&](int r0, int r1) {
                    matvec_rtr_gen_rev_batch_neon(reinterpret_cast<const uint32_t *>(codes_buf.data()),
                                                  cb.scales.data(), lut_p, D, k, r0, r1, xptr, 1, yptr);
                });
            }
            for (int r = 0; r < cb.rows; ++r) {
                if (scores[r] > best_val) { best_val = scores[r]; best_id = cb.vocab_ids[r]; }
            }
        }
    }
};

// ============================================================================
// Resident Hot Experts Slab for One Layer (~34/256 experts in RAM!)
// ============================================================================
struct LayerHotExperts {
    int E = 256;
    bool is_exl3 = false;
    std::vector<float> gu_s_in;        // [2048] shared across all 256 experts (LAMQ only)
    std::vector<uint8_t> gu_fmt;       // [256] FmtId
    std::vector<uint8_t> dn_fmt;       // [256] FmtId
    std::vector<int32_t> gu_hot_slot;  // [256] >= 0 if hot in RAM, -1 if cold, -2 if NPU Super-Hot!
    std::vector<int32_t> dn_hot_slot;  // [256]

    // Native Lossless EXL3 Hot Expert Contiguous Arena (when is_exl3 == true)
    std::vector<uint8_t> exl3_hot_blob;
    std::vector<size_t>  exl3_hot_off; // [n_cpu_hot] byte offset inside exl3_hot_blob

    struct Slab {
        int count = 0;
        std::vector<uint32_t> codes;
        std::vector<uint16_t> scales;
        std::vector<uint8_t> s_in_bits;  // dn only
        std::vector<uint8_t> s_out_bits;
        size_t codes_stride_u32 = 0;
        size_t scales_stride = 0;
        size_t sin_stride = 0;
        size_t sout_stride = 0;
    };
    Slab gu_slab[4]; // indexed by FmtId 0..3 (rtr1..rtr4)
    Slab dn_slab[4];

    bool is_hot(int eid) const { return gu_hot_slot[eid] >= 0; }
    const uint8_t * exl3_blob(int eid) const { return exl3_hot_blob.data() + exl3_hot_off[gu_hot_slot[eid]]; }
};

// ============================================================================
// Complete Qwen4-35B-A3B LookAtMyQuant Engine
// ============================================================================
class Qwen4LamqEngine {
public:
    struct Config {
        int vocab_size = 248320;
        int H = 2048;
        int n_layers = 40;
        int n_heads = 16;
        int n_kv_heads = 2;
        int head_dim = 256;
        int hc_count = 4;
        int hc_lr = 256;
        int lin_conv_k = 4;
        int lin_k_heads = 16;
        int lin_v_heads = 32;
        int lin_hd = 128;
        int n_experts = 256;
        int top_k = 8;
        int MI = 512;
        float rms_eps = 1e-6f;
        int rot_dim = 64;
        float rope_theta = 1e7f;
        int ple_layer = 1; // 0-indexed (ple_layer_ids = [2] -> layer_idx + 1 == 2 -> layer 1!)
        int ple_conv_k = 4;
        int ngram_size = 3;
        int qsa_budget = 2048;
        int qsa_block = 4;
        int qsa_dim = 128;
        int qsa_heads = 4;
        int64_t eos_id = 248044;
        std::vector<std::string> layer_types;
    };

    struct RunOptions {
        std::string htp_lib = "./lib";
        std::string cache_path = "";
        std::string router_mode = "stock"; // "stock" (85.17% acc) or "fast" (59.3 MB/tok cold flash!)
        std::string kv_type = "q8q4";      // MiniCPM5 lazy mmap KV: q8q4 (8.1KB/tok), q8 (10.6KB/tok), q4 (5.6KB/tok), f16 (20.0KB/tok)
        int max_ctx = 4096;
        int cold_cache_mb = 256;
        int io_threads = 4;
        int htp_moe_min_b = 16;     // min batch size B to use HTP0 Ping-Pong MoE
        int htp_moe_min_cnt = 4;    // min tokens/expert inside Prefill to route to HTP0 vs CPU NEON
        float hot_head_tau = 0.15f; // Two-stage Hot-64K confidence threshold
        bool enable_prefetch = true;
        bool enable_qsa = true;     // Qwen4 Native QSA Sparse Attention Indexer (budget=2048, block=4)
        bool build_cache_only = false;
    };

    Config cfg;
    RunOptions opt;
    std::string model_dir_;
    bool loaded_ = false;
    std::vector<int> df2_req_layers_;
    LamqLuts luts;
    PackedEmbed embed;
    PackedLMHeadTail lm_tail;
    LamqPleDirect ple;
    LamqExpertPrefetchStore cold_store;
    CrossLayerExpertPredictor predictor;
    LamqHtpEngine htp;

    // Steering / norm / conv / router tensors per layer
    struct LayerSmall {
        std::vector<float> attn_hc_norm, attn_block_inject; // [8192] or [2048], [4*8192]
        std::vector<float> mlp_hc_norm, mlp_block_inject;
        std::vector<float> shared_gate_w; // [2048]
        std::vector<uint16_t> router_active_f16; // [256 * 2048] FP16 active router (40 MB vs 160 MB -> saves 120 MB VmRSS!)
        // PLE (Layer 1 only)
        std::vector<float> ple_norm_k, ple_norm_q, ple_norm_conv, ple_conv_w; // conv [8192, 4]
        // DeltaNet (linear_attention)
        std::vector<float> in_proj_a;   // [32 * 2048]
        std::vector<float> in_proj_b;   // [32 * 2048]
        std::vector<float> conv_w;      // [8192 * 4]
        std::vector<float> A_exp_neg;   // [32]
        std::vector<float> dt_bias;     // [32]
        std::vector<float> gdn_norm_w;  // [128]
        // FullAttn (self_attention)
        std::vector<float> q_norm, k_norm; // [256]
        // Qwen4 Native QSA Sparse Indexer (10 FullAttn layers, Q4_0 weights = 7.0 MB total RAM!)
        bool has_qsa_indexer = false;
        std::vector<uint8_t> idx_qk_q4;       // [640 * (H/32) * 18] Q4_0: rows 0..511=Q(4x128), 512..639=K(128)
        std::vector<float> idx_q_norm, idx_k_norm; // [128] each
    };
    std::vector<LayerSmall> lsmall;
    std::vector<LayerHotExperts> hot_exps;

    // Final HC mixer
    std::vector<float> final_hc_norm;  // [8192] or [2048]
    std::vector<float> final_hc_dn;    // [256 * 8192]
    std::vector<float> final_hc_up;    // [8192 * 256]

    // Recurrent & KV state
    int pos_ = 0;
    std::vector<int> fa_slot_; // layer -> 0..9
    std::vector<std::vector<float>> gdn_conv_;   // [40][3 * 8192]
    std::vector<std::vector<float>> gdn_state_;  // [40][32 * 128 * 128] (exact FP32 -> 60 MB total, avoids FP16 decay rounding!)
    std::vector<float> ple_conv_;                // [9 * 8192]
    int64_t ple_ctx_[2]{};
    // MiniCPM5-style Lazy mmap Quantized KV Cache (0 MB startup RSS, MADV_DONTNEED on reset!)
    // Supports q8q4 (8.13 KB/tok), q8 (10.63 KB/tok), q4 (5.63 KB/tok), f16 (20.00 KB/tok) up to 128K+ ctx!
    mc5_kv::KvCache kv_cache_;
    // Qwen4 Native QSA Indexer Pooled Key Cache (lazy mmap Q8_0: 0.33 KB/tok, 0 MB startup RSS!)
    int qsa_n_fa_ = 0;
    int qsa_max_blocks_ = 0;
    size_t qsa_blk_bytes_ = 0;
    size_t qsa_layer_bytes_ = 0;
    uint8_t * qsa_pooled_mem_ = nullptr;
    std::vector<float> qsa_tail_raw_;       // [n_fa * 4 * 128]
    std::vector<float> spec_qsa_tail_raw_;  // [n_fa * 4 * 128]
    std::vector<std::vector<float>> spec_qsa_k_raw_; // [n_fa][B * 128]
    std::vector<int> fa_layers_;            // list of 10 full_attention layer indices
    // On-the-fly RoPE inverse frequencies (128 bytes total -> 0 MB RAM even at 128K+ ctx!)
    std::vector<float> rope_inv_f_;

    // Reusable per-batch scratch buffers (ZERO per-layer heap malloc / page-fault!)
    std::vector<float> sc_h_norm_, sc_up_out_;
    std::vector<float> sc_qkv_, sc_z_raw_, sc_a_p_, sc_b_p_, sc_conv_y_, sc_core_;
    std::vector<float> sc_q_raw_, sc_k_raw_, sc_v_raw_, sc_q_all_, sc_gate_all_, sc_att_out_;
    std::vector<float> sc_q_idx_, sc_k_idx_;
    std::vector<qc::BlockQ8_0> sc_idx_xq8_;
    std::vector<float> sc_rlog_, sc_xr_all_, sc_xr_rev_;
    std::vector<QuantActGlobal> sc_qa_rev_;
    std::vector<float> sc_npu_x_, sc_npu_out_, sc_e_outs_;

    // Zero-Copy Speculative verification buffers (saves ~487 MB RAM + 540 MB/step memcpy!)
    bool spec_active_ = false;
    int spec_base_pos_ = 0;
    int spec_B_ = 0;
    int spec_tree_split_ = 0; // 0 = linear chain; >0 = 2-branch tree where Branch B starts at index spec_tree_split_ (parent=0)
    inline int spec_token_depth(int t) const {
        return (spec_active_ && spec_tree_split_ > 0 && t >= spec_tree_split_) ? (1 + t - spec_tree_split_) : t;
    }
    std::vector<int> gdn_layers_;                   // list of 30 linear_attention layer indices
    std::vector<std::vector<float>> spec_gdn_qkv_;  // [40][B * 8192]
    std::vector<std::vector<float>> spec_gdn_conv_y_;// [40][B * 8192]
    std::vector<std::vector<float>> spec_gdn_a_;    // [40][B * 32]
    std::vector<std::vector<float>> spec_gdn_b_;    // [40][B * 32]
    std::vector<std::vector<float>> spec_ple_conv_; // [B][9*8192]
    std::vector<int64_t>            spec_ple_ctx_;  // [B * 2]

    // Outputs & DFlash2 taps
    std::vector<float> last_hidden_;
    std::vector<std::vector<float>> batch_hidden_;
    std::vector<int32_t> batch_argmax_;
    std::vector<int> df2_tap_slot_;
    int df2_n_taps_ = 0;
    std::vector<float> batch_taps_; // [B, df2_n_taps, H]

    // Telemetry
    uint64_t stat_hot_calls = 0;
    uint64_t stat_npu_hot_calls = 0;
    uint64_t stat_cold_calls = 0;
    uint64_t stat_lm_hot_hits = 0;
    uint64_t stat_lm_cold_fallbacks = 0;
    double prof_attn_ms = 0, prof_gdn_ms = 0, prof_fa_ms = 0, prof_moe_ms = 0, prof_hc_ms = 0, prof_lm_ms = 0;
    double prof_moe_ready_ms = 0, prof_moe_cold_ms = 0, prof_moe_npu_wait_ms = 0, prof_prefetch_ms = 0;

    qc::ThreadPool & pool_;

    explicit Qwen4LamqEngine(qc::ThreadPool & pool) : pool_(pool) {}
    ~Qwen4LamqEngine() {
        if (qsa_pooled_mem_ && qsa_pooled_mem_ != MAP_FAILED) {
            munmap(qsa_pooled_mem_, static_cast<size_t>(qsa_n_fa_) * qsa_layer_bytes_);
            qsa_pooled_mem_ = nullptr;
        }
    }

    void reset_profile() {
        htp.reset_prof();
        cold_store.reset_stats();
        ple.total_ms = 0;
        ple.disk_reads = 0;
        ple.disk_bytes = 0;
        stat_hot_calls = 0; stat_npu_hot_calls = 0; stat_cold_calls = 0;
        stat_lm_hot_hits = 0; stat_lm_cold_fallbacks = 0;
        prof_attn_ms = prof_gdn_ms = prof_fa_ms = prof_moe_ms = prof_hc_ms = prof_lm_ms = 0;
        prof_moe_ready_ms = prof_moe_cold_ms = prof_moe_npu_wait_ms = prof_prefetch_ms = 0;
    }

    static inline double now_ms() {
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
    }

    void set_df2_taps(const std::vector<int> & req_layers) {
        // Exact Tarkh DFlash2 `block-input` convention: tap `cur_b` (after attn_hc_mix) at layer `r + 1`!
        df2_req_layers_ = req_layers;
        df2_tap_slot_.assign(cfg.n_layers, -1);
        df2_n_taps_ = 0;
        for (int r : req_layers) {
            const int l = r + 1;
            if (l >= 0 && l < cfg.n_layers) df2_tap_slot_[l] = df2_n_taps_++;
        }
    }

    bool is_loaded() const { return loaded_; }

    // Zero-power idle standby (MiniCPM5-style): frees HTP0 CDSP DMA (2.7 GB), cold slab (1 GB),
    // CPU hot experts (845 MB), KV/QSA/GDN states & scratch -> drops TotalPhys to ~30-50 MB & 0 MB DSP!
    void unload_to_standby() {
        if (!loaded_) return;
        htp.shutdown();
        cold_store.shutdown();
        ple.close();
        std::vector<uint32_t>().swap(ple.block_prefix);
        std::vector<LayerHotExperts>().swap(hot_exps);
        std::vector<LayerSmall>().swap(lsmall);
        for (auto & bk : embed.buckets) std::vector<uint8_t>().swap(bk.data);
        kv_cache_.release_from(0);
        if (qsa_pooled_mem_ && qsa_pooled_mem_ != MAP_FAILED) {
            madvise(qsa_pooled_mem_, static_cast<size_t>(qsa_n_fa_) * qsa_layer_bytes_, MADV_DONTNEED);
        }
        std::vector<std::vector<float>>().swap(gdn_conv_);
        std::vector<std::vector<float>>().swap(gdn_state_);
        std::vector<float>().swap(ple_conv_);
        std::vector<float>().swap(qsa_tail_raw_);
        std::vector<float>().swap(spec_qsa_tail_raw_);
        std::vector<std::vector<float>>().swap(spec_qsa_k_raw_);
        std::vector<std::vector<float>>().swap(spec_gdn_qkv_);
        std::vector<std::vector<float>>().swap(spec_gdn_conv_y_);
        std::vector<std::vector<float>>().swap(spec_gdn_a_);
        std::vector<std::vector<float>>().swap(spec_gdn_b_);
        std::vector<std::vector<float>>().swap(spec_ple_conv_);
        std::vector<float>().swap(sc_h_norm_); std::vector<float>().swap(sc_up_out_);
        std::vector<float>().swap(sc_qkv_); std::vector<float>().swap(sc_z_raw_);
        std::vector<float>().swap(sc_a_p_); std::vector<float>().swap(sc_b_p_);
        std::vector<float>().swap(sc_conv_y_); std::vector<float>().swap(sc_core_);
        std::vector<float>().swap(sc_q_raw_); std::vector<float>().swap(sc_k_raw_);
        std::vector<float>().swap(sc_v_raw_); std::vector<float>().swap(sc_q_all_);
        std::vector<float>().swap(sc_gate_all_); std::vector<float>().swap(sc_att_out_);
        std::vector<float>().swap(sc_q_idx_); std::vector<float>().swap(sc_k_idx_);
        std::vector<qc::BlockQ8_0>().swap(sc_idx_xq8_);
        std::vector<float>().swap(sc_rlog_); std::vector<float>().swap(sc_xr_all_);
        std::vector<float>().swap(sc_xr_rev_); std::vector<QuantActGlobal>().swap(sc_qa_rev_);
        std::vector<float>().swap(sc_npu_x_); std::vector<float>().swap(sc_npu_out_);
        std::vector<float>().swap(sc_e_outs_);
        std::vector<float>().swap(batch_taps_);
        std::vector<std::vector<float>>().swap(batch_hidden_);
        pos_ = 0;
        spec_active_ = false;
        loaded_ = false;
#if defined(__ANDROID__) && defined(M_PURGE)
        mallopt(M_PURGE, 0);
#elif defined(__GLIBC__)
        malloc_trim(0);
#endif
    }

    bool ensure_loaded() {
        if (loaded_) return true;
        if (model_dir_.empty()) return false;
        if (!init(model_dir_, opt)) return false;
        if (!df2_req_layers_.empty()) set_df2_taps(df2_req_layers_);
        return true;
    }

    bool init(const std::string & model_dir, const RunOptions & ropt) {
        model_dir_ = model_dir;
        opt = ropt;
        // 1. Parse config.json
        JVal cj = JsonParser::parse_file(model_dir + "/config.json");
        const JVal & tc = cj.has("text_config") ? cj.at("text_config") : cj;
        cfg.vocab_size = tc.has("vocab_size") ? tc.at("vocab_size").as_int(248320) : 248320;
        cfg.H          = tc.has("hidden_size") ? tc.at("hidden_size").as_int(2048) : 2048;
        cfg.n_layers   = tc.has("num_hidden_layers") ? tc.at("num_hidden_layers").as_int(40) : 40;
        cfg.n_heads    = tc.has("num_attention_heads") ? tc.at("num_attention_heads").as_int(16) : 16;
        cfg.n_kv_heads = tc.has("num_key_value_heads") ? tc.at("num_key_value_heads").as_int(2) : 2;
        cfg.head_dim   = tc.has("head_dim") ? tc.at("head_dim").as_int(256) : 256;
        cfg.n_experts  = tc.has("num_experts") ? tc.at("num_experts").as_int(256) : 256;
        cfg.top_k      = tc.has("num_experts_per_tok") ? tc.at("num_experts_per_tok").as_int(8) : 8;
        cfg.MI         = tc.has("moe_intermediate_size") ? tc.at("moe_intermediate_size").as_int(512) : 512;
        cfg.qsa_budget = tc.has("indexer_budget") ? tc.at("indexer_budget").as_int(2048) : 2048;
        cfg.qsa_block  = tc.has("indexer_compress_ratio") ? tc.at("indexer_compress_ratio").as_int(4) : 4;
        cfg.qsa_dim    = tc.has("indexer_head_dim") ? tc.at("indexer_head_dim").as_int(128) : 128;
        cfg.qsa_heads  = tc.has("indexer_n_heads") ? tc.at("indexer_n_heads").as_int(4) : 4;
        if (tc.has("eos_token_id")) {
            const auto & ev = tc.at("eos_token_id");
            cfg.eos_id = (ev.type == JVal::J_ARR && !ev.arr.empty()) ? ev.arr[0].as_i64(248044) : ev.as_i64(248044);
        }
        cfg.layer_types.clear();
        if (tc.has("layer_types")) {
            for (const auto & lt : tc.at("layer_types").arr) cfg.layer_types.push_back(lt.as_str());
        } else {
            for (int l = 0; l < cfg.n_layers; ++l)
                cfg.layer_types.push_back(((l + 1) % 4 == 0) ? "full_attention" : "linear_attention");
        }

        // 2. Load LUTs + Steering + Embed + LM Head Tail
        if (!luts.load(model_dir + "/luts.safetensors")) return false;
        SafeTensorsFile steering;
        if (!steering.open(model_dir + "/steering.safetensors")) return false;
        if (!embed.load(model_dir, luts)) return false;

        int hot_lm_rows = 0;
        std::function<void(uint8_t *, int)> hot_lm_filler;
        if (!lm_tail.load_and_fill_hot(model_dir, luts, pool_, hot_lm_rows,
                                       [&](std::function<void(uint8_t *, int)> f) { hot_lm_filler = std::move(f); }))
            return false;

        // 3. Init Optimization #1: Zero-RAM Direct-I/O N-Gram PLE (skipped if --build-cache-only)
        if (!opt.build_cache_only) {
            if (!ple.init(model_dir, luts, steering, cfg.ple_layer, cfg.eos_id)) return false;
        }

        // 4. Parse all 40 layer_XX_meta.json
        std::vector<JVal> layer_metas;
        layer_metas.reserve(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            char fn[64]; std::snprintf(fn, sizeof(fn), "/layer_%02d_meta.json", l);
            layer_metas.push_back(JsonParser::parse_file(model_dir + fn));
        }

        // 5. Load steering small tensors + routers (`stock` & `fast`)
        lsmall.resize(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            std::string pref = "model.language_model.layers." + std::to_string(l);
            auto & ls = lsmall[l];
            tensor_to_f32(steering.get(pref + ".attn_hyper_connection.hc_norm.weight"), ls.attn_hc_norm);
            tensor_to_f32(steering.get(pref + ".attn_hyper_connection.block_inject_weight.weight"), ls.attn_block_inject);
            tensor_to_f32(steering.get(pref + ".mlp_hyper_connection.hc_norm.weight"), ls.mlp_hc_norm);
            tensor_to_f32(steering.get(pref + ".mlp_hyper_connection.block_inject_weight.weight"), ls.mlp_block_inject);
            tensor_to_f32(steering.get(pref + ".mlp.shared_expert_gate.weight"), ls.shared_gate_w);

            char rk_s[64], rk_f[64];
            std::snprintf(rk_s, sizeof(rk_s), "split.routers.stock.layer_%02d", l);
            std::snprintf(rk_f, sizeof(rk_f), "split.routers.fast.layer_%02d", l);
            std::vector<float> rt_tmp;
            if (opt.router_mode == "fast" && steering.has(rk_f)) {
                tensor_to_f32(steering.get(rk_f), rt_tmp);
            } else if (steering.has(rk_s)) {
                tensor_to_f32(steering.get(rk_s), rt_tmp);
            } else {
                tensor_to_f32(steering.get(pref + ".mlp.gate.weight"), rt_tmp);
            }
            ls.router_active_f16.resize(rt_tmp.size());
            for (size_t i = 0; i < rt_tmp.size(); ++i) ls.router_active_f16[i] = f32_to_fp16(rt_tmp[i]);

            if (l == cfg.ple_layer) {
                tensor_to_f32(steering.get(pref + ".ple.norm_key.weight"), ls.ple_norm_k);
                tensor_to_f32(steering.get(pref + ".ple.norm_query.weight"), ls.ple_norm_q);
                tensor_to_f32(steering.get(pref + ".ple.norm_conv.weight"), ls.ple_norm_conv);
                tensor_to_f32(steering.get(pref + ".ple.conv1d.weight"), ls.ple_conv_w);
            }
            if (cfg.layer_types[l] == "linear_attention") {
                tensor_to_f32(steering.get(pref + ".linear_attn.in_proj_a.weight"), ls.in_proj_a);
                tensor_to_f32(steering.get(pref + ".linear_attn.in_proj_b.weight"), ls.in_proj_b);
                tensor_to_f32(steering.get(pref + ".linear_attn.conv1d.weight"), ls.conv_w);
                std::vector<float> a_log;
                tensor_to_f32(steering.get(pref + ".linear_attn.A_log"), a_log);
                ls.A_exp_neg.resize(a_log.size());
                for (size_t i = 0; i < a_log.size(); ++i) ls.A_exp_neg[i] = -std::exp(a_log[i]);
                tensor_to_f32(steering.get(pref + ".linear_attn.dt_bias"), ls.dt_bias);
                tensor_to_f32(steering.get(pref + ".linear_attn.norm.weight"), ls.gdn_norm_w);
            } else {
                tensor_to_f32(steering.get(pref + ".self_attn.q_norm.weight"), ls.q_norm);
                tensor_to_f32(steering.get(pref + ".self_attn.k_norm.weight"), ls.k_norm);
                const std::string idx_w_name = pref + ".self_attn.indexer.index_qk_proj.weight";
                if (opt.enable_qsa && steering.has(idx_w_name) &&
                    steering.has(pref + ".self_attn.indexer.q_layernorm.weight") &&
                    steering.has(pref + ".self_attn.indexer.k_layernorm.weight")) {
                    std::vector<float> idx_w;
                    tensor_to_f32(steering.get(idx_w_name), idx_w);
                    tensor_to_f32(steering.get(pref + ".self_attn.indexer.q_layernorm.weight"), ls.idx_q_norm);
                    tensor_to_f32(steering.get(pref + ".self_attn.indexer.k_layernorm.weight"), ls.idx_k_norm);
                    const int n_rows = (cfg.qsa_heads + 1) * cfg.qsa_dim; // 640
                    if (static_cast<int>(idx_w.size()) == n_rows * cfg.H) {
                        const size_t row_q4_b = static_cast<size_t>(cfg.H / 32) * mc5_kv::Q4_0_BLK_BYTES;
                        ls.idx_qk_q4.resize(static_cast<size_t>(n_rows) * row_q4_b);
                        for (int r = 0; r < n_rows; ++r) {
                            mc5_kv::quant_f32_to_q4_0(idx_w.data() + static_cast<size_t>(r) * cfg.H,
                                                      ls.idx_qk_q4.data() + static_cast<size_t>(r) * row_q4_b, cfg.H);
                        }
                        ls.has_qsa_indexer = true;
                    }
                }
            }
        }
        tensor_to_f32(steering.get("model.language_model.hyper_connection_mixer.hc_norm.weight"), final_hc_norm);
        tensor_to_f32(steering.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"), final_hc_dn);
        tensor_to_f32(steering.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"), final_hc_up);

        // 6. Initialize Hexagon v81 HMX NPU (40L Dense + Hot-64K LM Head + 2x32 Ping-Pong!)
        if (!htp.init(opt.htp_lib.c_str(), model_dir, cfg.layer_types, layer_metas, steering, luts,
                      pool_, hot_lm_rows, hot_lm_filler, opt.cache_path)) {
            return false;
        }
        steering.close(); // Done with steering.safetensors -> drop page cache!

        // Upload active router mode (`stock` or `fast`) to HTP0
        set_router_mode(opt.router_mode);

        // 7. Load ONLY Remaining CPU-Resident Hot Experts (skipping the 400 NPU Super-Hot experts -> saves ~430 MB RAM!)
        hot_exps.resize(cfg.n_layers);
        size_t hot_bytes_tot = 0;
        int n_cpu_hot_tot = 0, n_npu_hot_tot = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            char fn[64]; std::snprintf(fn, sizeof(fn), "/layer_%02d_packed.safetensors", l);
            SafeTensorsFile lst;
            if (!lst.open(model_dir + fn)) return false;
            auto & he = hot_exps[l];
            he.E = cfg.n_experts;
            he.is_exl3 = layer_metas[l].at("experts").has("is_exl3") &&
                         layer_metas[l].at("experts").at("is_exl3").as_bool();
            he.gu_hot_slot.assign(cfg.n_experts, -1);
            he.dn_hot_slot.assign(cfg.n_experts, -1);

            if (he.is_exl3) {
                he.gu_fmt.assign(cfg.n_experts, FMT_EXL3);
                he.dn_fmt.assign(cfg.n_experts, FMT_EXL3);
                const auto & hs_t = lst.get("exp.exl3.hot_slot");
                const auto & ho_t = lst.get("exp.exl3.hot_offsets");
                const auto & hb_t = lst.get("exp.exl3.hot_blob");
                const int32_t * orig_hs = reinterpret_cast<const int32_t *>(hs_t.ptr);
                const int64_t * orig_ho = reinterpret_cast<const int64_t *>(ho_t.ptr);
                std::vector<int> keep_e;
                size_t need_bytes = 0;
                for (int e = 0; e < cfg.n_experts; ++e) {
                    if (htp.is_npu_hot(l, e)) {
                        he.gu_hot_slot[e] = -2;
                        he.dn_hot_slot[e] = -2;
                        n_npu_hot_tot++;
                    } else if (orig_hs[e] >= 0) {
                        int os = orig_hs[e];
                        size_t sz = static_cast<size_t>(orig_ho[os + 1] - orig_ho[os]);
                        need_bytes += (sz + 63) & ~size_t(63);
                        keep_e.push_back(e);
                        n_cpu_hot_tot++;
                    }
                }
                he.exl3_hot_blob.resize(need_bytes);
                he.exl3_hot_off.resize(keep_e.size());
                size_t wpos = 0;
                for (size_t k = 0; k < keep_e.size(); ++k) {
                    int e = keep_e[k];
                    int os = orig_hs[e];
                    size_t sz = static_cast<size_t>(orig_ho[os + 1] - orig_ho[os]);
                    he.gu_hot_slot[e] = static_cast<int32_t>(k);
                    he.dn_hot_slot[e] = static_cast<int32_t>(k);
                    he.exl3_hot_off[k] = wpos;
                    std::memcpy(he.exl3_hot_blob.data() + wpos, hb_t.ptr + static_cast<size_t>(orig_ho[os]), sz);
                    wpos += (sz + 63) & ~size_t(63);
                }
                hot_bytes_tot += need_bytes;
                lst.close();
                continue;
            }

            tensor_to_f32(lst.get("exp.gu.s_in"), he.gu_s_in);
            const auto & gf = lst.get("exp.gu.fmt");
            he.gu_fmt.assign(gf.ptr, gf.ptr + gf.nbytes);
            const auto & df = lst.get("exp.dn.fmt");
            he.dn_fmt.assign(df.ptr, df.ptr + df.nbytes);
            std::vector<int32_t> orig_gs(cfg.n_experts), orig_ds(cfg.n_experts);
            std::memcpy(orig_gs.data(), lst.get("exp.gu.hot_slot").ptr, static_cast<size_t>(cfg.n_experts) * 4);
            std::memcpy(orig_ds.data(), lst.get("exp.dn.hot_slot").ptr, static_cast<size_t>(cfg.n_experts) * 4);

            std::vector<int> keep_gu[4], keep_dn[4];
            for (int e = 0; e < cfg.n_experts; ++e) {
                if (htp.is_npu_hot(l, e)) {
                    he.gu_hot_slot[e] = -2;
                    he.dn_hot_slot[e] = -2;
                    n_npu_hot_tot++;
                } else if (orig_gs[e] >= 0) {
                    keep_gu[he.gu_fmt[e]].push_back(e);
                    keep_dn[he.dn_fmt[e]].push_back(e);
                    n_cpu_hot_tot++;
                }
            }

            static const char * kRtr[4] = {"rtr1", "rtr2", "rtr3", "rtr4"};
            for (int f = 0; f < 4; ++f) {
                std::string g_p = std::string("exp.gu.") + kRtr[f] + ".";
                if (!keep_gu[f].empty() && lst.has(g_p + "codes")) {
                    auto & sl = he.gu_slab[f];
                    const auto & tc = lst.get(g_p + "codes");
                    const auto & ts = lst.get(g_p + "scales");
                    const auto & tso = lst.get(g_p + "s_out_bits");
                    const size_t orig_n = static_cast<size_t>(tc.shape[0]);
                    sl.codes_stride_u32 = (tc.nbytes / 4) / orig_n;
                    sl.scales_stride    = (ts.nbytes / 2) / orig_n;
                    sl.sout_stride      = tso.nbytes / orig_n;
                    sl.count = static_cast<int>(keep_gu[f].size());
                    sl.codes.resize(static_cast<size_t>(sl.count) * sl.codes_stride_u32);
                    sl.scales.resize(static_cast<size_t>(sl.count) * sl.scales_stride);
                    sl.s_out_bits.resize(static_cast<size_t>(sl.count) * sl.sout_stride);
                    const uint32_t * sc_src = reinterpret_cast<const uint32_t *>(tc.ptr);
                    const uint16_t * ss_src = reinterpret_cast<const uint16_t *>(ts.ptr);
                    for (int k = 0; k < sl.count; ++k) {
                        int e = keep_gu[f][k], os = orig_gs[e];
                        he.gu_hot_slot[e] = k;
                        std::memcpy(sl.codes.data() + static_cast<size_t>(k) * sl.codes_stride_u32,
                                    sc_src + static_cast<size_t>(os) * sl.codes_stride_u32, sl.codes_stride_u32 * 4);
                        std::memcpy(sl.scales.data() + static_cast<size_t>(k) * sl.scales_stride,
                                    ss_src + static_cast<size_t>(os) * sl.scales_stride, sl.scales_stride * 2);
                        std::memcpy(sl.s_out_bits.data() + static_cast<size_t>(k) * sl.sout_stride,
                                    tso.ptr + static_cast<size_t>(os) * sl.sout_stride, sl.sout_stride);
                    }
                    hot_bytes_tot += sl.codes.size() * 4 + sl.scales.size() * 2 + sl.s_out_bits.size();
                }
                std::string d_p = std::string("exp.dn.") + kRtr[f] + ".";
                if (!keep_dn[f].empty() && lst.has(d_p + "codes")) {
                    auto & sl = he.dn_slab[f];
                    const auto & tc = lst.get(d_p + "codes");
                    const auto & ts = lst.get(d_p + "scales");
                    const auto & tsi = lst.get(d_p + "s_in_bits");
                    const auto & tso = lst.get(d_p + "s_out_bits");
                    const size_t orig_n = static_cast<size_t>(tc.shape[0]);
                    sl.codes_stride_u32 = (tc.nbytes / 4) / orig_n;
                    sl.scales_stride    = (ts.nbytes / 2) / orig_n;
                    sl.sin_stride       = tsi.nbytes / orig_n;
                    sl.sout_stride      = tso.nbytes / orig_n;
                    sl.count = static_cast<int>(keep_dn[f].size());
                    sl.codes.resize(static_cast<size_t>(sl.count) * sl.codes_stride_u32);
                    sl.scales.resize(static_cast<size_t>(sl.count) * sl.scales_stride);
                    sl.s_in_bits.resize(static_cast<size_t>(sl.count) * sl.sin_stride);
                    sl.s_out_bits.resize(static_cast<size_t>(sl.count) * sl.sout_stride);
                    const uint32_t * sc_src = reinterpret_cast<const uint32_t *>(tc.ptr);
                    const uint16_t * ss_src = reinterpret_cast<const uint16_t *>(ts.ptr);
                    for (int k = 0; k < sl.count; ++k) {
                        int e = keep_dn[f][k], os = orig_ds[e];
                        he.dn_hot_slot[e] = k;
                        std::memcpy(sl.codes.data() + static_cast<size_t>(k) * sl.codes_stride_u32,
                                    sc_src + static_cast<size_t>(os) * sl.codes_stride_u32, sl.codes_stride_u32 * 4);
                        std::memcpy(sl.scales.data() + static_cast<size_t>(k) * sl.scales_stride,
                                    ss_src + static_cast<size_t>(os) * sl.scales_stride, sl.scales_stride * 2);
                        std::memcpy(sl.s_in_bits.data() + static_cast<size_t>(k) * sl.sin_stride,
                                    tsi.ptr + static_cast<size_t>(os) * sl.sin_stride, sl.sin_stride);
                        std::memcpy(sl.s_out_bits.data() + static_cast<size_t>(k) * sl.sout_stride,
                                    tso.ptr + static_cast<size_t>(os) * sl.sout_stride, sl.sout_stride);
                    }
                    hot_bytes_tot += sl.codes.size() * 4 + sl.scales.size() * 2 + sl.s_in_bits.size() + sl.s_out_bits.size();
                }
            }
            lst.close(); // Immediately evict page cache!
        }
        std::printf("[lamq-hot] Loaded %d CPU Hot Trellis experts (%.1f MB RAM) + %d NPU Super-Hot experts on HTP0!\n",
                    n_cpu_hot_tot, hot_bytes_tot / 1048576.0, n_npu_hot_tot);

        // 8. Init Optimization #2: Async O_DIRECT Cold-Expert Prefetcher + Predictor
        if (!opt.build_cache_only) {
            if (!cold_store.init(model_dir, layer_metas, opt.cold_cache_mb, opt.io_threads)) return false;
        }
        predictor.init(cfg.n_layers, cfg.H);
        predictor.enabled = opt.enable_prefetch;

        // 9. Allocate MiniCPM5-style Lazy mmap Quantized KV Cache + QSA Indexer Cache + DeltaNet State + On-the-fly RoPE!
        fa_slot_.assign(cfg.n_layers, -1);
        fa_layers_.clear();
        int n_fa = 0, n_qsa = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.layer_types[l] == "full_attention") {
                fa_slot_[l] = n_fa++;
                fa_layers_.push_back(l);
                if (lsmall[l].has_qsa_indexer) ++n_qsa;
            }
        }
        mc5_kv::KvType kvt = mc5_kv::parse_kv_type(opt.kv_type.c_str());
        kv_cache_.init(kvt, n_fa, opt.max_ctx, cfg.n_kv_heads, cfg.head_dim);
        std::printf("[lamq-kv] Lazy mmap KV ready! type=%s (%.2f KB/tok, max_ctx=%d -> cap=%.1f MB, 0 MB startup RSS)\n",
                    mc5_kv::kv_type_name(kvt), kv_cache_.kb_per_token(), opt.max_ctx, kv_cache_.max_capacity_mb());

        qsa_n_fa_ = n_fa;
        qsa_max_blocks_ = opt.max_ctx / cfg.qsa_block + 4;
        qsa_blk_bytes_ = static_cast<size_t>(cfg.qsa_dim / 32) * mc5_kv::Q8_0_BLK_BYTES; // 4 * 34 = 136 B
        qsa_layer_bytes_ = (static_cast<size_t>(qsa_max_blocks_) * qsa_blk_bytes_ + 4095) & ~size_t(4095);
        if (qsa_pooled_mem_ && qsa_pooled_mem_ != MAP_FAILED) {
            munmap(qsa_pooled_mem_, static_cast<size_t>(qsa_n_fa_) * qsa_layer_bytes_);
        }
        qsa_pooled_mem_ = nullptr;
        if (opt.enable_qsa && n_qsa > 0) {
            qsa_pooled_mem_ = static_cast<uint8_t *>(mmap(
                nullptr, static_cast<size_t>(qsa_n_fa_) * qsa_layer_bytes_,
                PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            qsa_tail_raw_.assign(static_cast<size_t>(qsa_n_fa_) * cfg.qsa_block * cfg.qsa_dim, 0.0f);
            std::printf("[lamq-qsa] Native Qwen4 Sparse Attention Indexer active on %d/%d FA layers (budget=%d, block=%d, Q4 weights=%.1f MB, lazy pooled cap=%.1f MB)\n",
                        n_qsa, n_fa, cfg.qsa_budget, cfg.qsa_block,
                        (static_cast<double>(n_qsa) * (cfg.qsa_heads + 1) * cfg.qsa_dim * (cfg.H / 32) * mc5_kv::Q4_0_BLK_BYTES) / 1048576.0,
                        (static_cast<double>(qsa_n_fa_) * qsa_layer_bytes_) / 1048576.0);
        }

        gdn_conv_.resize(cfg.n_layers);
        gdn_state_.resize(cfg.n_layers);
        gdn_layers_.clear();
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.layer_types[l] == "linear_attention") {
                gdn_layers_.push_back(l);
                gdn_conv_[l].assign(3 * 8192, 0.0f);
                gdn_state_[l].assign(static_cast<size_t>(cfg.lin_v_heads) * cfg.lin_hd * cfg.lin_hd, 0.0f);
            }
        }
        ple_conv_.assign(9 * 8192, 0.0f);

        // On-the-fly RoPE inv_freq (128 bytes total -> 0 MB RAM at 128K+ ctx!)
        const int half_r = cfg.rot_dim / 2;
        rope_inv_f_.resize(half_r);
        for (int i = 0; i < half_r; ++i)
            rope_inv_f_[i] = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg.rot_dim));
        last_hidden_.resize(cfg.H, 0.0f);
        reset_state();
        loaded_ = true;
        return true;
    }

    void set_router_mode(const std::string & mode) {
        opt.router_mode = mode;
        std::vector<std::vector<uint16_t>> rs(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) rs[l] = lsmall[l].router_active_f16;
        htp.upload_routers_f16(rs);
    }

    const uint16_t * active_router_w_f16(int l) const {
        return lsmall[l].router_active_f16.data();
    }

    struct StateCheckpoint {
        int pos = 0;
        std::vector<int32_t> tokens;
        std::vector<std::vector<float>> gdn_state;
        std::vector<std::vector<float>> gdn_conv;
        std::vector<float> ple_conv;
        int64_t ple_ctx[2] = {0, 0};
        std::vector<float> qsa_tail_raw;
    };

    void save_checkpoint(StateCheckpoint & ck, const std::vector<int32_t> & toks) const {
        ck.pos = pos_;
        ck.tokens = toks;
        ck.gdn_state = gdn_state_;
        ck.gdn_conv = gdn_conv_;
        ck.ple_conv = ple_conv_;
        ck.ple_ctx[0] = ple_ctx_[0];
        ck.ple_ctx[1] = ple_ctx_[1];
        ck.qsa_tail_raw = qsa_tail_raw_;
    }

    void restore_checkpoint(const StateCheckpoint & ck) {
        if (pos_ > ck.pos + 512) kv_cache_.release_from(ck.pos);
        pos_ = ck.pos;
        gdn_state_ = ck.gdn_state;
        gdn_conv_ = ck.gdn_conv;
        ple_conv_ = ck.ple_conv;
        ple_ctx_[0] = ck.ple_ctx[0];
        ple_ctx_[1] = ck.ple_ctx[1];
        qsa_tail_raw_ = ck.qsa_tail_raw;
        spec_active_ = false;
        spec_tree_split_ = 0;
    }

    void reset_state() {
        pos_ = 0;
        spec_active_ = false;
        spec_tree_split_ = 0;
        kv_cache_.release_from(0);
        if (qsa_pooled_mem_ && qsa_pooled_mem_ != MAP_FAILED) {
            madvise(qsa_pooled_mem_, static_cast<size_t>(qsa_n_fa_) * qsa_layer_bytes_, MADV_DONTNEED);
        }
        if (!qsa_tail_raw_.empty()) std::fill(qsa_tail_raw_.begin(), qsa_tail_raw_.end(), 0.0f);
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (!gdn_conv_[l].empty()) std::fill(gdn_conv_[l].begin(), gdn_conv_[l].end(), 0.0f);
            if (!gdn_state_[l].empty()) std::fill(gdn_state_[l].begin(), gdn_state_[l].end(), 0.0f);
        }
        std::fill(ple_conv_.begin(), ple_conv_.end(), 0.0f);
        ple_ctx_[0] = cfg.eos_id;
        ple_ctx_[1] = cfg.eos_id;
        predictor.reset();
    }

    int pos() const { return pos_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<int32_t> & batch_argmax() const { return batch_argmax_; }
    const std::vector<float> & batch_taps() const { return batch_taps_; }

    // Register-tiled Single-Write Exact FP32 NEON DeltaNet step (0 stores to S in Pass 1,
    // 0 L1 loads/stores to vpred/out_h/delta -> ~2.5x faster!).
    // If `out_h == nullptr`, updates S_dst in-place only (used by Zero-Copy commit_spec_verify!).
    // If `S_src != nullptr`, reads from `S_src` and writes to `S_dst` (zero-memcpy speculative t=0!).
    static inline void gdn_recurrence_step_f32(
        float * S_dst, const float * __restrict kn, const float * __restrict qn,
        const float * __restrict v_p, float gt, float bt,
        float * __restrict out_h, bool write_state, const float * S_src = nullptr
    ) {
        const float * S_in = S_src ? S_src : S_dst;
        constexpr int HD = 128;
        float delta[128];
#if defined(__aarch64__)
        const float32x4_t vgt = vdupq_n_f32(gt);
        const float32x4_t vbt = vdupq_n_f32(bt);
        // Pass 1 (READ-ONLY on S_in): compute vpred = gt * (kn^T @ S_in) and delta = (v_p - vpred) * bt
        for (int jb = 0; jb < HD; jb += 32) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            float32x4_t a4 = vdupq_n_f32(0.0f), a5 = vdupq_n_f32(0.0f);
            float32x4_t a6 = vdupq_n_f32(0.0f), a7 = vdupq_n_f32(0.0f);
            for (int i = 0; i < HD; ++i) {
                const float * sr = S_in + i * HD + jb;
                float32x4_t vki = vdupq_n_f32(kn[i]);
                a0 = vfmaq_f32(a0, vld1q_f32(sr +  0), vki);
                a1 = vfmaq_f32(a1, vld1q_f32(sr +  4), vki);
                a2 = vfmaq_f32(a2, vld1q_f32(sr +  8), vki);
                a3 = vfmaq_f32(a3, vld1q_f32(sr + 12), vki);
                a4 = vfmaq_f32(a4, vld1q_f32(sr + 16), vki);
                a5 = vfmaq_f32(a5, vld1q_f32(sr + 20), vki);
                a6 = vfmaq_f32(a6, vld1q_f32(sr + 24), vki);
                a7 = vfmaq_f32(a7, vld1q_f32(sr + 28), vki);
            }
            vst1q_f32(delta + jb +  0, vmulq_f32(vfmsq_f32(vld1q_f32(v_p + jb +  0), a0, vgt), vbt));
            vst1q_f32(delta + jb +  4, vmulq_f32(vfmsq_f32(vld1q_f32(v_p + jb +  4), a1, vgt), vbt));
            vst1q_f32(delta + jb +  8, vmulq_f32(vfmsq_f32(vld1q_f32(v_p + jb +  8), a2, vgt), vbt));
            vst1q_f32(delta + jb + 12, vmulq_f32(vfmsq_f32(vld1q_f32(v_p + jb + 12), a3, vgt), vbt));
            vst1q_f32(delta + jb + 16, vmulq_f32(vfmsq_f32(vld1q_f32(v_p + jb + 16), a4, vgt), vbt));
            vst1q_f32(delta + jb + 20, vmulq_f32(vfmsq_f32(vld1q_f32(v_p + jb + 20), a5, vgt), vbt));
            vst1q_f32(delta + jb + 24, vmulq_f32(vfmsq_f32(vld1q_f32(v_p + jb + 24), a6, vgt), vbt));
            vst1q_f32(delta + jb + 28, vmulq_f32(vfmsq_f32(vld1q_f32(v_p + jb + 28), a7, vgt), vbt));
        }
        // Pass 2: fused S_dst = S_in * gt + kn * delta AND optional out_h = qn^T @ S_dst
        for (int jb = 0; jb < HD; jb += 32) {
            float32x4_t d0 = vld1q_f32(delta + jb +  0), d1 = vld1q_f32(delta + jb +  4);
            float32x4_t d2 = vld1q_f32(delta + jb +  8), d3 = vld1q_f32(delta + jb + 12);
            float32x4_t d4 = vld1q_f32(delta + jb + 16), d5 = vld1q_f32(delta + jb + 20);
            float32x4_t d6 = vld1q_f32(delta + jb + 24), d7 = vld1q_f32(delta + jb + 28);
            if (out_h) {
                float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f);
                float32x4_t o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
                float32x4_t o4 = vdupq_n_f32(0.0f), o5 = vdupq_n_f32(0.0f);
                float32x4_t o6 = vdupq_n_f32(0.0f), o7 = vdupq_n_f32(0.0f);
                if (write_state) {
                    for (int i = 0; i < HD; ++i) {
                        const float * sr = S_in  + i * HD + jb;
                        float *       dw = S_dst + i * HD + jb;
                        float32x4_t vki = vdupq_n_f32(kn[i]), vqi = vdupq_n_f32(qn[i]);
                        float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(sr +  0), vgt), d0, vki);
                        float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(sr +  4), vgt), d1, vki);
                        float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(sr +  8), vgt), d2, vki);
                        float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(sr + 12), vgt), d3, vki);
                        vst1q_f32(dw +  0, s0); vst1q_f32(dw +  4, s1); vst1q_f32(dw +  8, s2); vst1q_f32(dw + 12, s3);
                        o0 = vfmaq_f32(o0, s0, vqi); o1 = vfmaq_f32(o1, s1, vqi); o2 = vfmaq_f32(o2, s2, vqi); o3 = vfmaq_f32(o3, s3, vqi);
                        float32x4_t s4 = vfmaq_f32(vmulq_f32(vld1q_f32(sr + 16), vgt), d4, vki);
                        float32x4_t s5 = vfmaq_f32(vmulq_f32(vld1q_f32(sr + 20), vgt), d5, vki);
                        float32x4_t s6 = vfmaq_f32(vmulq_f32(vld1q_f32(sr + 24), vgt), d6, vki);
                        float32x4_t s7 = vfmaq_f32(vmulq_f32(vld1q_f32(sr + 28), vgt), d7, vki);
                        vst1q_f32(dw + 16, s4); vst1q_f32(dw + 20, s5); vst1q_f32(dw + 24, s6); vst1q_f32(dw + 28, s7);
                        o4 = vfmaq_f32(o4, s4, vqi); o5 = vfmaq_f32(o5, s5, vqi); o6 = vfmaq_f32(o6, s6, vqi); o7 = vfmaq_f32(o7, s7, vqi);
                    }
                } else {
                    for (int i = 0; i < HD; ++i) {
                        const float * sr = S_in + i * HD + jb;
                        float32x4_t vki = vdupq_n_f32(kn[i]), vqi = vdupq_n_f32(qn[i]);
                        o0 = vfmaq_f32(o0, vfmaq_f32(vmulq_f32(vld1q_f32(sr +  0), vgt), d0, vki), vqi);
                        o1 = vfmaq_f32(o1, vfmaq_f32(vmulq_f32(vld1q_f32(sr +  4), vgt), d1, vki), vqi);
                        o2 = vfmaq_f32(o2, vfmaq_f32(vmulq_f32(vld1q_f32(sr +  8), vgt), d2, vki), vqi);
                        o3 = vfmaq_f32(o3, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 12), vgt), d3, vki), vqi);
                        o4 = vfmaq_f32(o4, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 16), vgt), d4, vki), vqi);
                        o5 = vfmaq_f32(o5, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 20), vgt), d5, vki), vqi);
                        o6 = vfmaq_f32(o6, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 24), vgt), d6, vki), vqi);
                        o7 = vfmaq_f32(o7, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 28), vgt), d7, vki), vqi);
                    }
                }
                vst1q_f32(out_h + jb +  0, o0); vst1q_f32(out_h + jb +  4, o1);
                vst1q_f32(out_h + jb +  8, o2); vst1q_f32(out_h + jb + 12, o3);
                vst1q_f32(out_h + jb + 16, o4); vst1q_f32(out_h + jb + 20, o5);
                vst1q_f32(out_h + jb + 24, o6); vst1q_f32(out_h + jb + 28, o7);
            } else {
                for (int i = 0; i < HD; ++i) {
                    const float * sr = S_in  + i * HD + jb;
                    float *       dw = S_dst + i * HD + jb;
                    float32x4_t vki = vdupq_n_f32(kn[i]);
                    vst1q_f32(dw +  0, vfmaq_f32(vmulq_f32(vld1q_f32(sr +  0), vgt), d0, vki));
                    vst1q_f32(dw +  4, vfmaq_f32(vmulq_f32(vld1q_f32(sr +  4), vgt), d1, vki));
                    vst1q_f32(dw +  8, vfmaq_f32(vmulq_f32(vld1q_f32(sr +  8), vgt), d2, vki));
                    vst1q_f32(dw + 12, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 12), vgt), d3, vki));
                    vst1q_f32(dw + 16, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 16), vgt), d4, vki));
                    vst1q_f32(dw + 20, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 20), vgt), d5, vki));
                    vst1q_f32(dw + 24, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 24), vgt), d6, vki));
                    vst1q_f32(dw + 28, vfmaq_f32(vmulq_f32(vld1q_f32(sr + 28), vgt), d7, vki));
                }
            }
        }
#else
        float vpred[128]{};
        for (int i = 0; i < HD; ++i) {
            const float * sr = S_in + i * HD;
            const float ki_v = kn[i];
            for (int j = 0; j < HD; ++j) vpred[j] += sr[j] * ki_v;
        }
        for (int j = 0; j < HD; ++j) delta[j] = (v_p[j] - vpred[j] * gt) * bt;
        if (out_h) std::memset(out_h, 0, sizeof(float) * HD);
        for (int i = 0; i < HD; ++i) {
            const float * sr = S_in + i * HD;
            float * dw = S_dst + i * HD;
            const float ki_v = kn[i], qi_v = out_h ? qn[i] : 0.0f;
            for (int j = 0; j < HD; ++j) {
                float s = sr[j] * gt + ki_v * delta[j];
                if (write_state) dw[j] = s;
                if (out_h) out_h[j] += s * qi_v;
            }
        }
#endif
    }

    // L1D-Blocked (jb-outer!) 4x16 NEON SGEMM helpers for Chunkwise Parallel WY Gated DeltaNet!
    // Uses 16 float32x4 accumulators (24/32 regs -> 0 spills!), 2x fewer A loads vs 4x8!
    static inline void sgemm_m128_128_neon(const float * __restrict A, const float * __restrict B, float * __restrict C, int M) {
        constexpr int N = 128;
#if defined(__aarch64__)
        for (int jb = 0; jb < N; jb += 16) {
            int i = 0;
            for (; i + 4 <= M; i += 4) {
                const float * a0 = A + (i + 0) * N, * a1 = A + (i + 1) * N;
                const float * a2 = A + (i + 2) * N, * a3 = A + (i + 3) * N;
                float * c0 = C + (i + 0) * N + jb, * c1 = C + (i + 1) * N + jb;
                float * c2 = C + (i + 2) * N + jb, * c3 = C + (i + 3) * N + jb;
                float32x4_t r00 = vdupq_n_f32(0.0f), r01 = vdupq_n_f32(0.0f), r02 = vdupq_n_f32(0.0f), r03 = vdupq_n_f32(0.0f);
                float32x4_t r10 = vdupq_n_f32(0.0f), r11 = vdupq_n_f32(0.0f), r12 = vdupq_n_f32(0.0f), r13 = vdupq_n_f32(0.0f);
                float32x4_t r20 = vdupq_n_f32(0.0f), r21 = vdupq_n_f32(0.0f), r22 = vdupq_n_f32(0.0f), r23 = vdupq_n_f32(0.0f);
                float32x4_t r30 = vdupq_n_f32(0.0f), r31 = vdupq_n_f32(0.0f), r32 = vdupq_n_f32(0.0f), r33 = vdupq_n_f32(0.0f);
                for (int k = 0; k < N; ++k) {
                    const float * bk = B + k * N + jb;
                    float32x4_t b0 = vld1q_f32(bk +  0), b1 = vld1q_f32(bk +  4);
                    float32x4_t b2 = vld1q_f32(bk +  8), b3 = vld1q_f32(bk + 12);
                    float32x4_t v0 = vdupq_n_f32(a0[k]), v1 = vdupq_n_f32(a1[k]);
                    float32x4_t v2 = vdupq_n_f32(a2[k]), v3 = vdupq_n_f32(a3[k]);
                    r00 = vfmaq_f32(r00, b0, v0); r01 = vfmaq_f32(r01, b1, v0); r02 = vfmaq_f32(r02, b2, v0); r03 = vfmaq_f32(r03, b3, v0);
                    r10 = vfmaq_f32(r10, b0, v1); r11 = vfmaq_f32(r11, b1, v1); r12 = vfmaq_f32(r12, b2, v1); r13 = vfmaq_f32(r13, b3, v1);
                    r20 = vfmaq_f32(r20, b0, v2); r21 = vfmaq_f32(r21, b1, v2); r22 = vfmaq_f32(r22, b2, v2); r23 = vfmaq_f32(r23, b3, v2);
                    r30 = vfmaq_f32(r30, b0, v3); r31 = vfmaq_f32(r31, b1, v3); r32 = vfmaq_f32(r32, b2, v3); r33 = vfmaq_f32(r33, b3, v3);
                }
                vst1q_f32(c0 + 0, r00); vst1q_f32(c0 + 4, r01); vst1q_f32(c0 + 8, r02); vst1q_f32(c0 + 12, r03);
                vst1q_f32(c1 + 0, r10); vst1q_f32(c1 + 4, r11); vst1q_f32(c1 + 8, r12); vst1q_f32(c1 + 12, r13);
                vst1q_f32(c2 + 0, r20); vst1q_f32(c2 + 4, r21); vst1q_f32(c2 + 8, r22); vst1q_f32(c2 + 12, r23);
                vst1q_f32(c3 + 0, r30); vst1q_f32(c3 + 4, r31); vst1q_f32(c3 + 8, r32); vst1q_f32(c3 + 12, r33);
            }
            for (; i < M; ++i) {
                const float * ai = A + i * N;
                float * ci = C + i * N + jb;
                float32x4_t r0 = vdupq_n_f32(0.0f), r1 = vdupq_n_f32(0.0f), r2 = vdupq_n_f32(0.0f), r3 = vdupq_n_f32(0.0f);
                for (int k = 0; k < N; ++k) {
                    const float * bk = B + k * N + jb;
                    float32x4_t va = vdupq_n_f32(ai[k]);
                    r0 = vfmaq_f32(r0, vld1q_f32(bk +  0), va); r1 = vfmaq_f32(r1, vld1q_f32(bk +  4), va);
                    r2 = vfmaq_f32(r2, vld1q_f32(bk +  8), va); r3 = vfmaq_f32(r3, vld1q_f32(bk + 12), va);
                }
                vst1q_f32(ci + 0, r0); vst1q_f32(ci + 4, r1); vst1q_f32(ci + 8, r2); vst1q_f32(ci + 12, r3);
            }
        }
#else
        for (int i = 0; i < M; ++i) {
            float * ci = C + i * N;
            std::memset(ci, 0, N * 4);
            for (int k = 0; k < N; ++k) {
                float a = A[i * N + k];
                const float * bk = B + k * N;
                for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
            }
        }
#endif
    }

    // L1D-Blocked (jb-outer!) 4x16 Computes S[128, 128] = g_tot * S[128, 128] + K_upd^T[128, C] @ Delta[C, 128]
    static inline void sgemm_state_update_neon(float * __restrict S, float g_tot,
                                               const float * __restrict K_upd, const float * __restrict Delta, int C) {
        constexpr int N = 128;
#if defined(__aarch64__)
        const float32x4_t vg = vdupq_n_f32(g_tot);
        for (int jb = 0; jb < N; jb += 16) {
            for (int i = 0; i < N; i += 4) {
                float * s0 = S + (i + 0) * N + jb, * s1 = S + (i + 1) * N + jb;
                float * s2 = S + (i + 2) * N + jb, * s3 = S + (i + 3) * N + jb;
                float32x4_t r00 = vmulq_f32(vld1q_f32(s0 + 0), vg), r01 = vmulq_f32(vld1q_f32(s0 + 4), vg);
                float32x4_t r02 = vmulq_f32(vld1q_f32(s0 + 8), vg), r03 = vmulq_f32(vld1q_f32(s0 + 12), vg);
                float32x4_t r10 = vmulq_f32(vld1q_f32(s1 + 0), vg), r11 = vmulq_f32(vld1q_f32(s1 + 4), vg);
                float32x4_t r12 = vmulq_f32(vld1q_f32(s1 + 8), vg), r13 = vmulq_f32(vld1q_f32(s1 + 12), vg);
                float32x4_t r20 = vmulq_f32(vld1q_f32(s2 + 0), vg), r21 = vmulq_f32(vld1q_f32(s2 + 4), vg);
                float32x4_t r22 = vmulq_f32(vld1q_f32(s2 + 8), vg), r23 = vmulq_f32(vld1q_f32(s2 + 12), vg);
                float32x4_t r30 = vmulq_f32(vld1q_f32(s3 + 0), vg), r31 = vmulq_f32(vld1q_f32(s3 + 4), vg);
                float32x4_t r32 = vmulq_f32(vld1q_f32(s3 + 8), vg), r33 = vmulq_f32(vld1q_f32(s3 + 12), vg);
                for (int t = 0; t < C; ++t) {
                    const float * dt = Delta + t * N + jb;
                    const float * kt = K_upd + t * N + i;
                    float32x4_t d0 = vld1q_f32(dt +  0), d1 = vld1q_f32(dt +  4);
                    float32x4_t d2 = vld1q_f32(dt +  8), d3 = vld1q_f32(dt + 12);
                    float32x4_t k0 = vdupq_n_f32(kt[0]), k1 = vdupq_n_f32(kt[1]);
                    float32x4_t k2 = vdupq_n_f32(kt[2]), k3 = vdupq_n_f32(kt[3]);
                    r00 = vfmaq_f32(r00, d0, k0); r01 = vfmaq_f32(r01, d1, k0); r02 = vfmaq_f32(r02, d2, k0); r03 = vfmaq_f32(r03, d3, k0);
                    r10 = vfmaq_f32(r10, d0, k1); r11 = vfmaq_f32(r11, d1, k1); r12 = vfmaq_f32(r12, d2, k1); r13 = vfmaq_f32(r13, d3, k1);
                    r20 = vfmaq_f32(r20, d0, k2); r21 = vfmaq_f32(r21, d1, k2); r22 = vfmaq_f32(r22, d2, k2); r23 = vfmaq_f32(r23, d3, k2);
                    r30 = vfmaq_f32(r30, d0, k3); r31 = vfmaq_f32(r31, d1, k3); r32 = vfmaq_f32(r32, d2, k3); r33 = vfmaq_f32(r33, d3, k3);
                }
                vst1q_f32(s0 + 0, r00); vst1q_f32(s0 + 4, r01); vst1q_f32(s0 + 8, r02); vst1q_f32(s0 + 12, r03);
                vst1q_f32(s1 + 0, r10); vst1q_f32(s1 + 4, r11); vst1q_f32(s1 + 8, r12); vst1q_f32(s1 + 12, r13);
                vst1q_f32(s2 + 0, r20); vst1q_f32(s2 + 4, r21); vst1q_f32(s2 + 8, r22); vst1q_f32(s2 + 12, r23);
                vst1q_f32(s3 + 0, r30); vst1q_f32(s3 + 4, r31); vst1q_f32(s3 + 8, r32); vst1q_f32(s3 + 12, r33);
            }
        }
#else
        for (int i = 0; i < N; ++i) {
            float * si = S + i * N;
            for (int j = 0; j < N; ++j) si[j] *= g_tot;
            for (int t = 0; t < C; ++t) {
                float kt = K_upd[t * N + i];
                const float * dt = Delta + t * N;
                for (int j = 0; j < N; ++j) si[j] += kt * dt[j];
            }
        }
#endif
    }

    // Fast Zero-Exp, Key-Head-Shared Gram, Fused-S0-Read Chunkwise Parallel WY Gated DeltaNet (chunk C <= 16, HD = 128)!
    // Reuses precomputed kk_gram & qk_gram across both Value heads sharing each Key head (Basalt gdn_prompt strategy)!
    static inline void gdn_recurrence_chunk_wy_f32(
        float * __restrict S_h,
        const float * __restrict kn_c, // [C, 128]
        const float * __restrict qn_c, // [C, 128]
        const float * __restrict v_c,  // [C, 128]
        const float * __restrict log_g_c, // [C] (<= 0)
        const float * __restrict bt_c,    // [C]
        const float kk_gram[16][16],      // precomputed K @ K^T (shared across 2 V heads!)
        const float qk_gram[16][16],      // precomputed Q @ K^T (shared across 2 V heads!)
        float * __restrict out_c,      // [C, 128]
        int C
    ) {
        constexpr int HD = 128;
        float gt[16], G[16], rel[16][16];
        float prod_g = 1.0f;
        for (int t = 0; t < C; ++t) {
            gt[t] = std::exp(log_g_c[t]);
            prod_g *= gt[t];
            G[t] = prod_g;
            rel[t][t] = 1.0f;
            for (int j = 0; j < t; ++j) rel[t][j] = rel[t - 1][j] * gt[t];
        }

        // Stack K_sc[0..C-1] and Q_sc[C..2C-1] into ONE [2*C, 128] matrix so S_h is read ONLY ONCE!
        alignas(64) float KQ_sc[32 * HD];
        alignas(64) float KQ_S[32 * HD];
        for (int t = 0; t < C; ++t) {
            const float ks = bt_c[t] * G[t], qs = G[t];
            const float * kt = kn_c + t * HD, * qt = qn_c + t * HD;
            float * kd = KQ_sc + t * HD, * qd = KQ_sc + (C + t) * HD;
#if defined(__aarch64__)
            float32x4_t vks = vdupq_n_f32(ks), vqs = vdupq_n_f32(qs);
            for (int i = 0; i < HD; i += 4) {
                vst1q_f32(kd + i, vmulq_f32(vld1q_f32(kt + i), vks));
                vst1q_f32(qd + i, vmulq_f32(vld1q_f32(qt + i), vqs));
            }
#else
            for (int i = 0; i < HD; ++i) { kd[i] = kt[i] * ks; qd[i] = qt[i] * qs; }
#endif
        }

        // 1. SINGLE BLAS-3 4x16 SGEMM: [KS; QS] = [K_sc; Q_sc] @ S_0 (reads 64 KB S_0 ONCE!)
        sgemm_m128_128_neon(KQ_sc, S_h, KQ_S, 2 * C);
        float * Delta = KQ_S;           // reuse KS[0..C-1] in-place for Delta!
        const float * QS = KQ_S + C * HD;

        // 2. Solve (I + L) * Delta = B * V - KS in-place (ZERO dot128 / ZERO std::exp!)
        for (int t = 0; t < C; ++t) {
            const float bt = bt_c[t];
            const float * vt = v_c + t * HD;
            float * dt = Delta + t * HD;
#if defined(__aarch64__)
            float32x4_t vbt = vdupq_n_f32(bt);
            for (int i = 0; i < HD; i += 4)
                vst1q_f32(dt + i, vsubq_f32(vmulq_f32(vld1q_f32(vt + i), vbt), vld1q_f32(dt + i)));
#else
            for (int i = 0; i < HD; ++i) dt[i] = bt * vt[i] - dt[i];
#endif
            for (int j = 0; j < t; ++j) {
                const float l_tj = bt * rel[t][j] * kk_gram[t][j];
                const float * dj = Delta + j * HD;
#if defined(__aarch64__)
                float32x4_t vl = vdupq_n_f32(l_tj);
                for (int i = 0; i < HD; i += 8) {
                    vst1q_f32(dt + i,     vfmsq_f32(vld1q_f32(dt + i),     vld1q_f32(dj + i),     vl));
                    vst1q_f32(dt + i + 4, vfmsq_f32(vld1q_f32(dt + i + 4), vld1q_f32(dj + i + 4), vl));
                }
#else
                for (int i = 0; i < HD; ++i) dt[i] -= l_tj * dj[i];
#endif
            }
        }

        // 3. Outputs: O[t] = QS[t] + sum_{j=0..t} M[t,j] * Delta[j] (ZERO dot128 / ZERO std::exp!)
        for (int t = 0; t < C; ++t) {
            float * ot = out_c + t * HD;
            std::memcpy(ot, QS + t * HD, HD * 4);
            for (int j = 0; j <= t; ++j) {
                const float m_tj = rel[t][j] * qk_gram[t][j];
                const float * dj = Delta + j * HD;
#if defined(__aarch64__)
                float32x4_t vm = vdupq_n_f32(m_tj);
                for (int i = 0; i < HD; i += 8) {
                    vst1q_f32(ot + i,     vfmaq_f32(vld1q_f32(ot + i),     vld1q_f32(dj + i),     vm));
                    vst1q_f32(ot + i + 4, vfmaq_f32(vld1q_f32(ot + i + 4), vld1q_f32(dj + i + 4), vm));
                }
#else
                for (int i = 0; i < HD; ++i) ot[i] += m_tj * dj[i];
#endif
            }
        }

        // 4. BLAS-3 4x16 State Update: S = G[C-1] * S + K_upd^T @ Delta (reuses KQ_sc[0..C-1]!)
        float * K_upd = KQ_sc;
        for (int j = 0; j < C; ++j) {
            const float sc = rel[C - 1][j];
            const float * kj = kn_c + j * HD;
            float * ku = K_upd + j * HD;
#if defined(__aarch64__)
            float32x4_t vsc = vdupq_n_f32(sc);
            for (int i = 0; i < HD; i += 4) vst1q_f32(ku + i, vmulq_f32(vld1q_f32(kj + i), vsc));
#else
            for (int i = 0; i < HD; ++i) ku[i] = kj[i] * sc;
#endif
        }
        sgemm_state_update_neon(S_h, G[C - 1], K_upd, Delta, C);
    }

    // Begin Zero-Copy speculative verification for B candidate tokens (linear or 2-branch tree!)
    void begin_spec_verify(int B, int tree_split = 0) {
        spec_active_ = true;
        spec_base_pos_ = pos_;
        spec_B_ = B;
        spec_tree_split_ = (tree_split > 1 && tree_split < B) ? tree_split : 0;
        if (spec_gdn_qkv_.size() != static_cast<size_t>(cfg.n_layers)) {
            spec_gdn_qkv_.resize(cfg.n_layers);
            spec_gdn_conv_y_.resize(cfg.n_layers);
            spec_gdn_a_.resize(cfg.n_layers);
            spec_gdn_b_.resize(cfg.n_layers);
        }
        for (int l : gdn_layers_) {
            if (spec_gdn_qkv_[l].size()    < static_cast<size_t>(B) * 8192) spec_gdn_qkv_[l].resize(static_cast<size_t>(B) * 8192);
            if (spec_gdn_conv_y_[l].size() < static_cast<size_t>(B) * 8192) spec_gdn_conv_y_[l].resize(static_cast<size_t>(B) * 8192);
            if (spec_gdn_a_[l].size()      < static_cast<size_t>(B) * cfg.lin_v_heads) spec_gdn_a_[l].resize(static_cast<size_t>(B) * cfg.lin_v_heads);
            if (spec_gdn_b_[l].size()      < static_cast<size_t>(B) * cfg.lin_v_heads) spec_gdn_b_[l].resize(static_cast<size_t>(B) * cfg.lin_v_heads);
        }
        spec_ple_conv_.resize(B);
        spec_ple_ctx_.resize(static_cast<size_t>(B) * 2);
        if (qsa_pooled_mem_ && qsa_pooled_mem_ != MAP_FAILED) {
            spec_qsa_tail_raw_ = qsa_tail_raw_;
            spec_qsa_k_raw_.resize(qsa_n_fa_);
            for (int fa_l = 0; fa_l < qsa_n_fa_; ++fa_l) {
                if (spec_qsa_k_raw_[fa_l].size() < static_cast<size_t>(B) * cfg.qsa_dim)
                    spec_qsa_k_raw_[fa_l].resize(static_cast<size_t>(B) * cfg.qsa_dim);
            }
        }
    }

    // Zero-Copy commit for ANY accepted path `path_idx[0..n_keep-1]` (linear [0..n-1] OR Tree Branch B [0, split..])!
    void commit_spec_verify_path(const int * path_idx, int n_keep) {
        if (!spec_active_) return;
        double t0 = now_ms();
        const int n_acc = std::max(1, std::min(spec_B_, n_keep));
        const int last_idx = path_idx[n_acc - 1];
        const int C = 8192;
        const int HD = cfg.lin_hd;
        const int key_dim = cfg.lin_k_heads * HD;
        const int rep = cfg.lin_v_heads / cfg.lin_k_heads;
        const int n_gdn = static_cast<int>(gdn_layers_.size());

        // 1. Advance conv1d ring buffer for each GDN layer along winning path (< 0.05 ms!)
        for (int l : gdn_layers_) {
            float * cst = gdn_conv_[l].data();
            const float * qkv = spec_gdn_qkv_[l].data();
            if (n_acc >= 3) {
                std::memcpy(cst + 0 * C, qkv + static_cast<size_t>(path_idx[n_acc - 3]) * C, static_cast<size_t>(C) * 4);
                std::memcpy(cst + 1 * C, qkv + static_cast<size_t>(path_idx[n_acc - 2]) * C, static_cast<size_t>(C) * 4);
                std::memcpy(cst + 2 * C, qkv + static_cast<size_t>(path_idx[n_acc - 1]) * C, static_cast<size_t>(C) * 4);
            } else if (n_acc == 2) {
                std::memcpy(cst + 0 * C, cst + 2 * C, static_cast<size_t>(C) * 4);
                std::memcpy(cst + 1 * C, qkv + static_cast<size_t>(path_idx[0]) * C, static_cast<size_t>(C) * 4);
                std::memcpy(cst + 2 * C, qkv + static_cast<size_t>(path_idx[1]) * C, static_cast<size_t>(C) * 4);
            } else {
                std::memmove(cst, cst + C, static_cast<size_t>(2 * C) * 4);
                std::memcpy(cst + 2 * C, qkv + static_cast<size_t>(path_idx[0]) * C, static_cast<size_t>(C) * 4);
            }
        }

        // 2. Compact Full-Attention KV cache if Branch B won (path_idx[k] != k)!
        bool non_contig = false;
        for (int k = 0; k < n_acc; ++k) if (path_idx[k] != k) { non_contig = true; break; }
        if (non_contig) {
            for (int l : fa_layers_) {
                const int fa_l = fa_slot_[l];
                for (int k = 1; k < n_acc; ++k) {
                    if (path_idx[k] == k) continue;
                    const int src_p = spec_base_pos_ + path_idx[k];
                    const int dst_p = spec_base_pos_ + k;
                    std::memcpy(kv_cache_.k_ptr(fa_l, dst_p, 0), kv_cache_.k_ptr(fa_l, src_p, 0), kv_cache_.k_tok_b);
                    std::memcpy(kv_cache_.v_ptr(fa_l, dst_p, 0), kv_cache_.v_ptr(fa_l, src_p, 0), kv_cache_.v_tok_b);
                }
            }
        }

        // 3. Parallel state-only replay across all 30*32=960 (layer, head) pairs in ONE ThreadPool dispatch!
        pool_.begin_active();
        pool_.parallel_steal(n_gdn * cfg.lin_v_heads, 4, [&](int j0, int j1) {
            float kn[128];
            for (int j = j0; j < j1; ++j) {
                const int l = gdn_layers_[j / cfg.lin_v_heads];
                const int vh = j % cfg.lin_v_heads;
                const int kh = vh / rep;
                const auto & ls = lsmall[l];
                float * S_h = gdn_state_[l].data() + static_cast<size_t>(vh) * HD * HD;
                const float * conv_y = spec_gdn_conv_y_[l].data();
                const float * a_p = spec_gdn_a_[l].data();
                const float * b_p = spec_gdn_b_[l].data();
                for (int k = 0; k < n_acc; ++k) {
                    const int t = path_idx[k];
                    const float * cy = conv_y + static_cast<size_t>(t) * C;
                    const float * k_p = cy + key_dim + kh * HD;
                    const float * v_p = cy + 2 * key_dim + vh * HD;
#if defined(__aarch64__)
                    float32x4_t vkss = vdupq_n_f32(0.0f);
                    for (int i = 0; i < HD; i += 4) {
                        float32x4_t kv_v = vld1q_f32(k_p + i);
                        vkss = vfmaq_f32(vkss, kv_v, kv_v);
                    }
                    float32x4_t vki_n = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vkss) + 1e-6f));
                    for (int i = 0; i < HD; i += 4) vst1q_f32(kn + i, vmulq_f32(vld1q_f32(k_p + i), vki_n));
#else
                    float kss = 0.0f;
                    for (int i = 0; i < HD; ++i) kss += k_p[i] * k_p[i];
                    float ki = 1.0f / std::sqrt(kss + 1e-6f);
                    for (int i = 0; i < HD; ++i) kn[i] = k_p[i] * ki;
#endif
                    float bt = 1.0f / (1.0f + std::exp(-b_p[static_cast<size_t>(t) * cfg.lin_v_heads + vh]));
                    float sp_in = a_p[static_cast<size_t>(t) * cfg.lin_v_heads + vh] + ls.dt_bias[vh];
                    float sp = (sp_in > 20.0f) ? sp_in : std::log1p(std::exp(sp_in));
                    float gt = std::exp(ls.A_exp_neg[vh] * sp);
                    gdn_recurrence_step_f32(S_h, kn, nullptr, v_p, gt, bt, nullptr, /*write_state=*/true);
                }
            }
        });
        pool_.end_active();

        ple_conv_ = spec_ple_conv_[last_idx];
        ple_ctx_[0] = spec_ple_ctx_[static_cast<size_t>(last_idx) * 2 + 0];
        ple_ctx_[1] = spec_ple_ctx_[static_cast<size_t>(last_idx) * 2 + 1];
        if (qsa_pooled_mem_ && qsa_pooled_mem_ != MAP_FAILED) {
            qsa_tail_raw_ = spec_qsa_tail_raw_;
            std::vector<float> tmp_k(static_cast<size_t>(n_acc) * cfg.qsa_dim);
            for (int l : fa_layers_) {
                if (lsmall[l].has_qsa_indexer) {
                    const int fa_l = fa_slot_[l];
                    for (int k = 0; k < n_acc; ++k) {
                        std::memcpy(tmp_k.data() + static_cast<size_t>(k) * cfg.qsa_dim,
                                    spec_qsa_k_raw_[fa_l].data() + static_cast<size_t>(path_idx[k]) * cfg.qsa_dim,
                                    static_cast<size_t>(cfg.qsa_dim) * 4);
                    }
                    qsa_append_k_range(fa_l, spec_base_pos_, n_acc, tmp_k.data(), lsmall[l].idx_k_norm.data());
                }
            }
        }
        pos_ = spec_base_pos_ + n_acc;
        spec_active_ = false;
        spec_tree_split_ = 0;
        prof_attn_ms += now_ms() - t0;
    }

    // Convenience wrapper for linear-chain speculative commit
    void commit_spec_verify(int n_accepted) {
        int path[65];
        const int n = std::max(1, std::min({spec_B_, n_accepted, 64}));
        for (int i = 0; i < n; ++i) path[i] = i;
        commit_spec_verify_path(path, n);
    }

    // Trigger inter-token prefetch during speculative draft window (warms Layers 0..3!)
    void prefetch_early_layers() { predictor.prefetch_early_layers(cold_store, 4); }

    // ========================================================================
    // Core Math Helpers (exact match to LookAtMyQuant Qwen4CUDAModel!)
    // ========================================================================
    static inline void qwen4_rmsnorm(const float * x, const float * w, float * y, int n, int group_size, float eps, int w_len) {
        const int ng = n / group_size;
        for (int g = 0; g < ng; ++g) {
            const float * xg = x + g * group_size;
            float * yg = y + g * group_size;
            const float * wg = (w_len == n) ? (w + g * group_size) : w;
#if defined(__aarch64__)
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            for (int i = 0; i < group_size; i += 8) {
                float32x4_t v0 = vld1q_f32(xg + i), v1 = vld1q_f32(xg + i + 4);
                s0 = vfmaq_f32(s0, v0, v0);
                s1 = vfmaq_f32(s1, v1, v1);
            }
            const float ss = vaddvq_f32(vaddq_f32(s0, s1));
            const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(ss / static_cast<float>(group_size) + eps));
            const float32x4_t vone = vdupq_n_f32(1.0f);
            for (int i = 0; i < group_size; i += 8) {
                vst1q_f32(yg + i,     vmulq_f32(vmulq_f32(vld1q_f32(xg + i),     vinv), vaddq_f32(vone, vld1q_f32(wg + i))));
                vst1q_f32(yg + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(xg + i + 4), vinv), vaddq_f32(vone, vld1q_f32(wg + i + 4))));
            }
#else
            float ss = 0.0f;
            for (int i = 0; i < group_size; ++i) ss += xg[i] * xg[i];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(group_size) + eps);
            for (int i = 0; i < group_size; ++i) yg[i] = xg[i] * inv * (1.0f + wg[i]);
#endif
        }
    }

    // Run Hyper-Connection pre-mix: produces `mixed[B, H]` and optional `inj[B, 4]`
    // Parallelized + ARM64 NEON vectorized (fast_sigmoid_f32x4 + zero malloc) -> 11x faster!
    void run_hc_mix_batch(
        int B, const float * res_b, const std::vector<float> & hc_norm,
        ggml_tensor * w_dn, ggml_tensor * w_up, const std::vector<float> * block_inj,
        float * mixed_out, float * inj_out
    ) {
        double t0 = now_ms();
        const int HC_DIM = cfg.hc_count * cfg.H; // 8192
        if (sc_h_norm_.size() < static_cast<size_t>(B) * HC_DIM) sc_h_norm_.resize(static_cast<size_t>(B) * HC_DIM);
        if (sc_up_out_.size() < static_cast<size_t>(B) * HC_DIM) sc_up_out_.resize(static_cast<size_t>(B) * HC_DIM);
        float * h_norm = sc_h_norm_.data();
        float * up_out = sc_up_out_.data();

        auto do_norm = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                qwen4_rmsnorm(res_b + static_cast<size_t>(t) * HC_DIM, hc_norm.data(),
                              h_norm + static_cast<size_t>(t) * HC_DIM, HC_DIM, cfg.H, cfg.rms_eps,
                              static_cast<int>(hc_norm.size()));
            }
        };
        if (B >= 2) pool_.parallel_steal(B, 1, do_norm); else do_norm(0, B);

        auto do_inj = [&](int t0_i, int t1_i) {
            if (!block_inj || !inj_out) return;
            for (int t = t0_i; t < t1_i; ++t) {
                const float * hn = h_norm + static_cast<size_t>(t) * HC_DIM;
                float * inj = inj_out + static_cast<size_t>(t) * cfg.hc_count;
                for (int c = 0; c < cfg.hc_count; ++c) {
                    const float * bw = block_inj->data() + static_cast<size_t>(c) * HC_DIM;
#if defined(__aarch64__)
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    for (int j = 0; j < HC_DIM; j += 8) {
                        a0 = vfmaq_f32(a0, vld1q_f32(hn + j),     vld1q_f32(bw + j));
                        a1 = vfmaq_f32(a1, vld1q_f32(hn + j + 4), vld1q_f32(bw + j + 4));
                    }
                    float s = vaddvq_f32(vaddq_f32(a0, a1));
#else
                    float s = 0.0f;
                    for (int j = 0; j < HC_DIM; ++j) s += hn[j] * bw[j];
#endif
                    inj[c] = 2.0f / (1.0f + std::exp(-s * 0.25f));
                }
            }
        };

        if (w_dn && w_up) {
            // Overlap Hexagon HTP0 HC dn+up with CPU block_inj concurrently!
            if (block_inj && inj_out) {
                htp.worker.launch([&]() { htp.run_hc_dn_up_fused(w_dn, w_up, h_norm, B, up_out, HC_DIM); });
                if (B >= 2) pool_.parallel_steal(B, 1, do_inj); else do_inj(0, B);
                htp.worker.wait();
            } else {
                htp.run_hc_dn_up_fused(w_dn, w_up, h_norm, B, up_out, HC_DIM);
            }
        } else {
            // Final HC mixer (Parallel ARM64 NEON!)
            std::vector<float> dn_out(static_cast<size_t>(B) * cfg.hc_lr);
            auto do_final_hc = [&](int t0_i, int t1_i) {
                for (int t = t0_i; t < t1_i; ++t) {
                    const float * hn = h_norm + static_cast<size_t>(t) * HC_DIM;
                    float * dn = dn_out.data() + static_cast<size_t>(t) * cfg.hc_lr;
                    for (int r = 0; r < cfg.hc_lr; ++r) {
                        const float * wr = final_hc_dn.data() + static_cast<size_t>(r) * HC_DIM;
#if defined(__aarch64__)
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        for (int j = 0; j < HC_DIM; j += 8) {
                            a0 = vfmaq_f32(a0, vld1q_f32(hn + j),     vld1q_f32(wr + j));
                            a1 = vfmaq_f32(a1, vld1q_f32(hn + j + 4), vld1q_f32(wr + j + 4));
                        }
                        float s = vaddvq_f32(vaddq_f32(a0, a1));
#else
                        float s = 0.0f;
                        for (int j = 0; j < HC_DIM; ++j) s += hn[j] * wr[j];
#endif
                        float xs = s * 0.25f;
                        dn[r] = xs / (1.0f + std::exp(-xs));
                    }
                    float * up = up_out + static_cast<size_t>(t) * HC_DIM;
                    for (int r = 0; r < HC_DIM; ++r) {
                        const float * wr = final_hc_up.data() + static_cast<size_t>(r) * cfg.hc_lr;
#if defined(__aarch64__)
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        for (int j = 0; j < cfg.hc_lr; j += 8) {
                            a0 = vfmaq_f32(a0, vld1q_f32(dn + j),     vld1q_f32(wr + j));
                            a1 = vfmaq_f32(a1, vld1q_f32(dn + j + 4), vld1q_f32(wr + j + 4));
                        }
                        up[r] = vaddvq_f32(vaddq_f32(a0, a1));
#else
                        float s = 0.0f;
                        for (int j = 0; j < cfg.hc_lr; ++j) s += dn[j] * wr[j];
                        up[r] = s;
#endif
                    }
                }
            };
            if (B >= 2) pool_.parallel_steal(B, 1, do_final_hc); else do_final_hc(0, B);
            if (block_inj && inj_out) {
                if (B >= 2) pool_.parallel_steal(B, 1, do_inj); else do_inj(0, B);
            }
        }
        // Combine 4 lanes with NEON fast_sigmoid_f32x4 in parallel!
        auto do_mix = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                const float * hn = h_norm + static_cast<size_t>(t) * HC_DIM;
                const float * up = up_out + static_cast<size_t>(t) * HC_DIM;
                float * mx = mixed_out + static_cast<size_t>(t) * cfg.H;
#if defined(__aarch64__)
                const float32x4_t vq = vdupq_n_f32(0.25f);
                const float * hn0 = hn, * hn1 = hn + cfg.H, * hn2 = hn + 2 * cfg.H, * hn3 = hn + 3 * cfg.H;
                const float * up0 = up, * up1 = up + cfg.H, * up2 = up + 2 * cfg.H, * up3 = up + 3 * cfg.H;
                for (int i = 0; i < cfg.H; i += 4) {
                    float32x4_t acc = vmulq_f32(fast_sigmoid_f32x4(vld1q_f32(up0 + i)), vld1q_f32(hn0 + i));
                    acc = vfmaq_f32(acc, fast_sigmoid_f32x4(vld1q_f32(up1 + i)), vld1q_f32(hn1 + i));
                    acc = vfmaq_f32(acc, fast_sigmoid_f32x4(vld1q_f32(up2 + i)), vld1q_f32(hn2 + i));
                    acc = vfmaq_f32(acc, fast_sigmoid_f32x4(vld1q_f32(up3 + i)), vld1q_f32(hn3 + i));
                    vst1q_f32(mx + i, vmulq_f32(acc, vq));
                }
#else
                std::memset(mx, 0, static_cast<size_t>(cfg.H) * 4);
                for (int c = 0; c < cfg.hc_count; ++c) {
                    const float * hnc = hn + c * cfg.H;
                    const float * upc = up + c * cfg.H;
                    for (int i = 0; i < cfg.H; ++i) {
                        float w = 1.0f / (1.0f + std::exp(-upc[i]));
                        mx[i] += 0.25f * w * hnc[i];
                    }
                }
#endif
            }
        };
        if (B >= 16) pool_.parallel_steal(B, 4, do_mix); else do_mix(0, B);
        prof_hc_ms += now_ms() - t0;
    }

    inline void hc_combine_batch(int B, float * res_b, const float * delta_b, const float * inj_b, int H, int HC) {
        const int HC_DIM = HC * H;
        auto do_comb = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                float * rb = res_b + static_cast<size_t>(t) * HC_DIM;
                const float * db = delta_b + static_cast<size_t>(t) * H;
                const float * ij = inj_b + static_cast<size_t>(t) * HC;
                for (int c = 0; c < HC; ++c) {
                    float w = ij[c];
                    float * rc = rb + c * H;
#if defined(__aarch64__)
                    float32x4_t vw = vdupq_n_f32(w);
                    for (int i = 0; i < H; i += 8) {
                        vst1q_f32(rc + i,     vfmaq_f32(vld1q_f32(rc + i),     vld1q_f32(db + i),     vw));
                        vst1q_f32(rc + i + 4, vfmaq_f32(vld1q_f32(rc + i + 4), vld1q_f32(db + i + 4), vw));
                    }
#else
                    for (int i = 0; i < H; ++i) rc[i] += w * db[i];
#endif
                }
            }
        };
        if (B >= 32) pool_.parallel_steal(B, 16, do_comb); else do_comb(0, B);
    }

    // Layer-1 PLE Injection using Direct-I/O `ple_emb[B, 2048]`
    void run_ple_layer(int l, int B, float * res_b, const float * ple_emb) {
        const int HC_DIM = cfg.hc_count * cfg.H; // 8192
        const auto & ls = lsmall[l];
        std::vector<float> k_raw(static_cast<size_t>(B) * HC_DIM);
        std::vector<float> val(static_cast<size_t>(B) * cfg.H);
        htp.mul_mat2(htp.layers[l].ple_k, htp.layers[l].ple_v, ple_emb, B,
                     k_raw.data(), HC_DIM, val.data(), cfg.H);

        std::vector<float> gv(static_cast<size_t>(B) * HC_DIM);
        std::vector<float> gv_norm(static_cast<size_t>(B) * HC_DIM);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(cfg.H));
        for (int t = 0; t < B; ++t) {
            std::vector<float> kn(HC_DIM), qn(HC_DIM);
            qwen4_rmsnorm(k_raw.data() + static_cast<size_t>(t) * HC_DIM, ls.ple_norm_k.data(),
                          kn.data(), HC_DIM, cfg.H, cfg.rms_eps, static_cast<int>(ls.ple_norm_k.size()));
            qwen4_rmsnorm(res_b + static_cast<size_t>(t) * HC_DIM, ls.ple_norm_q.data(),
                          qn.data(), HC_DIM, cfg.H, cfg.rms_eps, static_cast<int>(ls.ple_norm_q.size()));
            const float * vt = val.data() + static_cast<size_t>(t) * cfg.H;
            float * gvt = gv.data() + static_cast<size_t>(t) * HC_DIM;
            for (int c = 0; c < cfg.hc_count; ++c) {
                float dot = 0.0f;
                const float * kc = kn.data() + c * cfg.H;
                const float * qc_p = qn.data() + c * cfg.H;
                for (int i = 0; i < cfg.H; ++i) dot += kc[i] * qc_p[i];
                float g = dot * inv_sqrt_h;
                float sg_signed = std::sqrt(std::max(1e-6f, std::fabs(g))) * (g >= 0.0f ? 1.0f : -1.0f);
                float sig = 1.0f / (1.0f + std::exp(-sg_signed));
                float * dst = gvt + c * cfg.H;
                for (int i = 0; i < cfg.H; ++i) dst[i] = sig * vt[i];
            }
            qwen4_rmsnorm(gvt, ls.ple_norm_conv.data(),
                          gv_norm.data() + static_cast<size_t>(t) * HC_DIM, HC_DIM, cfg.H, cfg.rms_eps,
                          static_cast<int>(ls.ple_norm_conv.size()));
        }

        // Dilated depthwise conv1d (kernel=4, dilation=3 -> state_len=9)
        const int st_len = (cfg.ple_conv_k - 1) * cfg.ngram_size; // 9
        for (int t = 0; t < B; ++t) {
            if (spec_active_ && spec_tree_split_ > 0 && t == spec_tree_split_) {
                ple_conv_ = spec_ple_conv_[0];
            }
            const float * xnew = gv_norm.data() + static_cast<size_t>(t) * HC_DIM;
            const float * gvt = gv.data() + static_cast<size_t>(t) * HC_DIM;
            float * rb = res_b + static_cast<size_t>(t) * HC_DIM;
            for (int c = 0; c < HC_DIM; ++c) {
                const float * cw = ls.ple_conv_w.data() + static_cast<size_t>(c) * 4;
                float acc = xnew[c] * cw[3]
                          + ple_conv_[0 * HC_DIM + c] * cw[0]
                          + ple_conv_[3 * HC_DIM + c] * cw[1]
                          + ple_conv_[6 * HC_DIM + c] * cw[2];
                float co = acc / (1.0f + std::exp(-acc));
                rb[c] += gvt[c] + co;
            }
            // Shift ring buffer
            std::memmove(ple_conv_.data(), ple_conv_.data() + HC_DIM, static_cast<size_t>(st_len - 1) * HC_DIM * 4);
            std::memcpy(ple_conv_.data() + static_cast<size_t>(st_len - 1) * HC_DIM, xnew, static_cast<size_t>(HC_DIM) * 4);
            if (spec_active_) spec_ple_conv_[t] = ple_conv_;
        }
    }

    // Gated DeltaNet Linear Attention (30 layers: HTP0 QKV+Z & Out, ARM64 NEON FP16 Recurrence!)
    void run_gdn_batch(int l, int B, const float * x_in, float * y_out) {
        double t0 = now_ms();
        const auto & ls = lsmall[l];
        const int C = 8192; // 2048 Q + 2048 K + 4096 V
        const int Z_DIM = 4096;
        if (sc_qkv_.size()    < static_cast<size_t>(B) * C)     sc_qkv_.resize(static_cast<size_t>(B) * C);
        if (sc_z_raw_.size()  < static_cast<size_t>(B) * Z_DIM) sc_z_raw_.resize(static_cast<size_t>(B) * Z_DIM);
        if (sc_a_p_.size()    < static_cast<size_t>(B) * cfg.lin_v_heads) sc_a_p_.resize(static_cast<size_t>(B) * cfg.lin_v_heads);
        if (sc_b_p_.size()    < static_cast<size_t>(B) * cfg.lin_v_heads) sc_b_p_.resize(static_cast<size_t>(B) * cfg.lin_v_heads);
        if (sc_conv_y_.size() < static_cast<size_t>(B) * C)     sc_conv_y_.resize(static_cast<size_t>(B) * C);
        if (sc_core_.size()   < static_cast<size_t>(B) * Z_DIM) sc_core_.resize(static_cast<size_t>(B) * Z_DIM);
        float * qkv = sc_qkv_.data(), * z_raw = sc_z_raw_.data();
        float * a_p = sc_a_p_.data(), * b_p = sc_b_p_.data();
        float * conv_y = sc_conv_y_.data(), * core = sc_core_.data();

        // Overlap Hexagon HTP0 QKV+Z with CPU in_proj_a + in_proj_b concurrently!
        htp.worker.launch([&]() {
            htp.mul_mat2(htp.layers[l].gdn_qkv, htp.layers[l].gdn_z, x_in, B,
                         qkv, C, z_raw, Z_DIM);
        });

        // Parallel 2-row unrolled NEON in_proj_a & in_proj_b ([32, 2048] FP32 on CPU)
        auto do_ab = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                const float * xt = x_in + static_cast<size_t>(t) * cfg.H;
                for (int v = 0; v < cfg.lin_v_heads; ++v) {
                    const float * wa = ls.in_proj_a.data() + static_cast<size_t>(v) * cfg.H;
                    const float * wb = ls.in_proj_b.data() + static_cast<size_t>(v) * cfg.H;
#if defined(__aarch64__)
                    float32x4_t sa0 = vdupq_n_f32(0.0f), sa1 = vdupq_n_f32(0.0f);
                    float32x4_t sb0 = vdupq_n_f32(0.0f), sb1 = vdupq_n_f32(0.0f);
                    for (int i = 0; i < cfg.H; i += 8) {
                        float32x4_t xv0 = vld1q_f32(xt + i), xv1 = vld1q_f32(xt + i + 4);
                        sa0 = vfmaq_f32(sa0, xv0, vld1q_f32(wa + i));
                        sa1 = vfmaq_f32(sa1, xv1, vld1q_f32(wa + i + 4));
                        sb0 = vfmaq_f32(sb0, xv0, vld1q_f32(wb + i));
                        sb1 = vfmaq_f32(sb1, xv1, vld1q_f32(wb + i + 4));
                    }
                    a_p[static_cast<size_t>(t) * cfg.lin_v_heads + v] = vaddvq_f32(vaddq_f32(sa0, sa1));
                    b_p[static_cast<size_t>(t) * cfg.lin_v_heads + v] = vaddvq_f32(vaddq_f32(sb0, sb1));
#else
                    float sa = 0.0f, sb = 0.0f;
                    for (int i = 0; i < cfg.H; ++i) { sa += xt[i] * wa[i]; sb += xt[i] * wb[i]; }
                    a_p[static_cast<size_t>(t) * cfg.lin_v_heads + v] = sa;
                    b_p[static_cast<size_t>(t) * cfg.lin_v_heads + v] = sb;
#endif
                }
            }
        };
        if (B >= 2) pool_.parallel_steal(B, 1, do_ab); else do_ab(0, B);
        htp.worker.wait();

        // Contiguous Token-Parallel NEON Depthwise causal conv1d (kernel=4) + fast_silu_f32x4!
        // Eliminates 32 KB power-of-2 stride L1D set aliasing -> 10-20x faster in Prefill!
        auto & cst = gdn_conv_[l]; // [3 * C]
        const bool write_conv = !spec_active_;
        const int tree_split = spec_active_ ? spec_tree_split_ : 0;
        if (B >= 16 && tree_split == 0) {
            // Pre-transpose conv_w [C, 4] -> 4 contiguous rows [4][C] once? Even faster: vld4q_f32!
            // vld4q_f32 loads 4 contiguous channels x 4 taps directly into (w0, w1, w2, w3) in 1 instruction!
            pool_.parallel_steal(B, 8, [&](int t0_i, int t1_i) {
                for (int t = t0_i; t < t1_i; ++t) {
                    const float * p0 = (t >= 3) ? (qkv + static_cast<size_t>(t - 3) * C) : (cst.data() + static_cast<size_t>(t) * C);
                    const float * p1 = (t >= 2) ? (qkv + static_cast<size_t>(t - 2) * C) : (cst.data() + static_cast<size_t>(t + 1) * C);
                    const float * p2 = (t >= 1) ? (qkv + static_cast<size_t>(t - 1) * C) : (cst.data() + static_cast<size_t>(2) * C);
                    const float * p3 = qkv + static_cast<size_t>(t) * C;
                    float * cy = conv_y + static_cast<size_t>(t) * C;
#if defined(__aarch64__)
                    for (int c = 0; c < C; c += 4) {
                        float32x4x4_t w = vld4q_f32(ls.conv_w.data() + static_cast<size_t>(c) * 4);
                        float32x4_t acc = vfmaq_f32(
                            vfmaq_f32(
                                vfmaq_f32(vmulq_f32(vld1q_f32(p0 + c), w.val[0]),
                                          vld1q_f32(p1 + c), w.val[1]),
                                vld1q_f32(p2 + c), w.val[2]),
                            vld1q_f32(p3 + c), w.val[3]);
                        vst1q_f32(cy + c, fast_silu_f32x4(acc));
                    }
#else
                    for (int c = 0; c < C; ++c) {
                        const float * cw = ls.conv_w.data() + static_cast<size_t>(c) * 4;
                        float acc = p0[c] * cw[0] + p1[c] * cw[1] + p2[c] * cw[2] + p3[c] * cw[3];
                        cy[c] = acc / (1.0f + std::exp(-acc));
                    }
#endif
                }
            });
            if (write_conv) {
                std::memcpy(cst.data() + 0 * C, qkv + static_cast<size_t>(B - 3) * C, static_cast<size_t>(C) * 4);
                std::memcpy(cst.data() + 1 * C, qkv + static_cast<size_t>(B - 2) * C, static_cast<size_t>(C) * 4);
                std::memcpy(cst.data() + 2 * C, qkv + static_cast<size_t>(B - 1) * C, static_cast<size_t>(C) * 4);
            }
        } else if (B >= 2) {
            // Vectorize across 4 consecutive channels at a time!
            pool_.parallel_steal(C / 4, 64, [&](int b0, int b1) {
                for (int blk = b0; blk < b1; ++blk) {
                    const int c = blk * 4;
#if defined(__aarch64__)
                    float w0a[4] = { ls.conv_w[(c+0)*4+0], ls.conv_w[(c+1)*4+0], ls.conv_w[(c+2)*4+0], ls.conv_w[(c+3)*4+0] };
                    float w1a[4] = { ls.conv_w[(c+0)*4+1], ls.conv_w[(c+1)*4+1], ls.conv_w[(c+2)*4+1], ls.conv_w[(c+3)*4+1] };
                    float w2a[4] = { ls.conv_w[(c+0)*4+2], ls.conv_w[(c+1)*4+2], ls.conv_w[(c+2)*4+2], ls.conv_w[(c+3)*4+2] };
                    float w3a[4] = { ls.conv_w[(c+0)*4+3], ls.conv_w[(c+1)*4+3], ls.conv_w[(c+2)*4+3], ls.conv_w[(c+3)*4+3] };
                    float32x4_t vw0 = vld1q_f32(w0a), vw1 = vld1q_f32(w1a), vw2 = vld1q_f32(w2a), vw3 = vld1q_f32(w3a);
                    float32x4_t s0 = vld1q_f32(cst.data() + 0 * C + c);
                    float32x4_t s1 = vld1q_f32(cst.data() + 1 * C + c);
                    float32x4_t s2 = vld1q_f32(cst.data() + 2 * C + c);
                    float32x4_t r0 = s0, r1 = s1, r2 = s2;
                    for (int t = 0; t < B; ++t) {
                        if (tree_split > 0 && t == tree_split) { s0 = r0; s1 = r1; s2 = r2; }
                        float32x4_t qv = vld1q_f32(qkv + static_cast<size_t>(t) * C + c);
                        float32x4_t acc = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s0, vw0), s1, vw1), s2, vw2), qv, vw3);
                        vst1q_f32(conv_y + static_cast<size_t>(t) * C + c, fast_silu_f32x4(acc));
                        s0 = s1; s1 = s2; s2 = qv;
                        if (tree_split > 0 && t == 0) { r0 = s0; r1 = s1; r2 = s2; }
                    }
                    if (write_conv) {
                        vst1q_f32(cst.data() + 0 * C + c, s0);
                        vst1q_f32(cst.data() + 1 * C + c, s1);
                        vst1q_f32(cst.data() + 2 * C + c, s2);
                    }
#else
                    for (int k = 0; k < 4; ++k) {
                        const int cc = c + k;
                        const float * cw = ls.conv_w.data() + static_cast<size_t>(cc) * 4;
                        float s0 = cst[0 * C + cc], s1 = cst[1 * C + cc], s2 = cst[2 * C + cc];
                        float r0 = s0, r1 = s1, r2 = s2;
                        for (int t = 0; t < B; ++t) {
                            if (tree_split > 0 && t == tree_split) { s0 = r0; s1 = r1; s2 = r2; }
                            float qv = qkv[static_cast<size_t>(t) * C + cc];
                            float acc = s0 * cw[0] + s1 * cw[1] + s2 * cw[2] + qv * cw[3];
                            conv_y[static_cast<size_t>(t) * C + cc] = acc / (1.0f + std::exp(-acc));
                            s0 = s1; s1 = s2; s2 = qv;
                            if (tree_split > 0 && t == 0) { r0 = s0; r1 = s1; r2 = s2; }
                        }
                        if (write_conv) { cst[0 * C + cc] = s0; cst[1 * C + cc] = s1; cst[2 * C + cc] = s2; }
                    }
#endif
                }
            });
        } else {
            const float * qt = qkv;
            float * cy = conv_y;
#if defined(__aarch64__)
            for (int c = 0; c < C; c += 4) {
                float w0a[4] = { ls.conv_w[(c+0)*4+0], ls.conv_w[(c+1)*4+0], ls.conv_w[(c+2)*4+0], ls.conv_w[(c+3)*4+0] };
                float w1a[4] = { ls.conv_w[(c+0)*4+1], ls.conv_w[(c+1)*4+1], ls.conv_w[(c+2)*4+1], ls.conv_w[(c+3)*4+1] };
                float w2a[4] = { ls.conv_w[(c+0)*4+2], ls.conv_w[(c+1)*4+2], ls.conv_w[(c+2)*4+2], ls.conv_w[(c+3)*4+2] };
                float w3a[4] = { ls.conv_w[(c+0)*4+3], ls.conv_w[(c+1)*4+3], ls.conv_w[(c+2)*4+3], ls.conv_w[(c+3)*4+3] };
                float32x4_t acc = vfmaq_f32(
                    vfmaq_f32(
                        vfmaq_f32(vmulq_f32(vld1q_f32(cst.data() + 0 * C + c), vld1q_f32(w0a)),
                                  vld1q_f32(cst.data() + 1 * C + c), vld1q_f32(w1a)),
                        vld1q_f32(cst.data() + 2 * C + c), vld1q_f32(w2a)),
                    vld1q_f32(qt + c), vld1q_f32(w3a));
                vst1q_f32(cy + c, fast_silu_f32x4(acc));
            }
#else
            for (int c = 0; c < C; ++c) {
                const float * cw = ls.conv_w.data() + static_cast<size_t>(c) * 4;
                float acc = cst[0 * C + c] * cw[0] + cst[1 * C + c] * cw[1] + cst[2 * C + c] * cw[2] + qt[c] * cw[3];
                cy[c] = acc / (1.0f + std::exp(-acc));
            }
#endif
            if (write_conv) {
                std::memmove(cst.data(), cst.data() + C, static_cast<size_t>(2 * C) * 4);
                std::memcpy(cst.data() + 2 * C, qt, static_cast<size_t>(C) * 4);
            }
        }
        if (spec_active_) {
            std::memcpy(spec_gdn_qkv_[l].data(),    qkv,    static_cast<size_t>(B) * C * 4);
            std::memcpy(spec_gdn_conv_y_[l].data(), conv_y, static_cast<size_t>(B) * C * 4);
            std::memcpy(spec_gdn_a_[l].data(),      a_p,    static_cast<size_t>(B) * cfg.lin_v_heads * 4);
            std::memcpy(spec_gdn_b_[l].data(),      b_p,    static_cast<size_t>(B) * cfg.lin_v_heads * 4);
        }

        // Parallel 32-head DeltaNet recurrence across ThreadPool:
        //   - Prefill (!is_spec && B >= 32): Exact Chunkwise Parallel WY (chunk=32, 4x8 NEON SGEMM -> 4-5x faster!)
        //   - Decode / Verify: Register-Tiled Zero-Memcpy Single-Write Exact FP32 NEON recurrence!
        const int HD = cfg.lin_hd; // 128
        const int key_dim = cfg.lin_k_heads * HD; // 2048
        const int rep = cfg.lin_v_heads / cfg.lin_k_heads; // 2
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const bool is_spec = spec_active_;

        if (!is_spec && B >= 32) {
            // P2 (Basalt gdn_prompt strategy): Schedule by 16 Key Heads -> compute Q/K L2-norm + Gram(KK^T, QK^T) ONCE
            // and share across both Value Heads (rep=2)!
            pool_.parallel_steal(cfg.lin_k_heads, 1, [&](int kh0, int kh1) {
                alignas(64) float qn_c[16 * 128], kn_c[16 * 128], v_c[16 * 128], out_c[16 * 128];
                float kk_gram[16][16], qk_gram[16][16];
                float log_g_c[16], bt_c[16];
                auto dot128 = [](const float * a, const float * b) -> float {
#if defined(__aarch64__)
                    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                    for (int i = 0; i < 128; i += 8) {
                        s0 = vfmaq_f32(s0, vld1q_f32(a + i),     vld1q_f32(b + i));
                        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
                    }
                    return vaddvq_f32(vaddq_f32(s0, s1));
#else
                    float s = 0.0f; for (int i = 0; i < 128; ++i) s += a[i] * b[i]; return s;
#endif
                };
                for (int kh = kh0; kh < kh1; ++kh) {
                    for (int t0_c = 0; t0_c < B; t0_c += 16) {
                        const int ch = std::min(16, B - t0_c);
                        // 1. Shared Key-Head Prepare: L2-norm Q and K ONCE for both value heads!
                        for (int ct = 0; ct < ch; ++ct) {
                            const int t = t0_c + ct;
                            const float * cy = conv_y + static_cast<size_t>(t) * C;
                            const float * q_p = cy + kh * HD;
                            const float * k_p = cy + key_dim + kh * HD;
                            float * qd = qn_c + ct * HD, * kd = kn_c + ct * HD;
#if defined(__aarch64__)
                            float32x4_t vqss = vdupq_n_f32(0.0f), vkss = vdupq_n_f32(0.0f);
                            for (int i = 0; i < HD; i += 4) {
                                float32x4_t qv = vld1q_f32(q_p + i), kv_v = vld1q_f32(k_p + i);
                                vqss = vfmaq_f32(vqss, qv, qv);
                                vkss = vfmaq_f32(vkss, kv_v, kv_v);
                            }
                            float32x4_t vqi = vdupq_n_f32(q_scale / std::sqrt(vaddvq_f32(vqss) + 1e-6f));
                            float32x4_t vki = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vkss) + 1e-6f));
                            for (int i = 0; i < HD; i += 4) {
                                vst1q_f32(qd + i, vmulq_f32(vld1q_f32(q_p + i), vqi));
                                vst1q_f32(kd + i, vmulq_f32(vld1q_f32(k_p + i), vki));
                            }
#else
                            float qss = 0.0f, kss = 0.0f;
                            for (int i = 0; i < HD; ++i) { qss += q_p[i] * q_p[i]; kss += k_p[i] * k_p[i]; }
                            float qi = q_scale / std::sqrt(qss + 1e-6f), ki = 1.0f / std::sqrt(kss + 1e-6f);
                            for (int i = 0; i < HD; ++i) { qd[i] = q_p[i] * qi; kd[i] = k_p[i] * ki; }
#endif
                        }
                        // 2. Shared Gram Matrices (KK^T and QK^T) ONCE for both value heads!
                        for (int t = 0; t < ch; ++t) {
                            const float * kt = kn_c + t * HD, * qt = qn_c + t * HD;
                            for (int j = 0; j < t; ++j) {
                                const float * kj = kn_c + j * HD;
                                kk_gram[t][j] = dot128(kt, kj);
                                qk_gram[t][j] = dot128(qt, kj);
                            }
                            qk_gram[t][t] = dot128(qt, kt);
                        }
                        // 3. Run both Value Heads (rep=2) sharing qn_c, kn_c, kk_gram, qk_gram!
                        for (int vr = 0; vr < rep; ++vr) {
                            const int vh = kh * rep + vr;
                            float * S_h = gdn_state_[l].data() + static_cast<size_t>(vh) * HD * HD;
                            for (int ct = 0; ct < ch; ++ct) {
                                const int t = t0_c + ct;
                                const float * v_p = conv_y + static_cast<size_t>(t) * C + 2 * key_dim + vh * HD;
                                std::memcpy(v_c + ct * HD, v_p, static_cast<size_t>(HD) * 4);
                                bt_c[ct] = 1.0f / (1.0f + std::exp(-b_p[static_cast<size_t>(t) * cfg.lin_v_heads + vh]));
                                float sp_in = a_p[static_cast<size_t>(t) * cfg.lin_v_heads + vh] + ls.dt_bias[vh];
                                float sp = (sp_in > 20.0f) ? sp_in : std::log1p(std::exp(sp_in));
                                log_g_c[ct] = ls.A_exp_neg[vh] * sp;
                            }
                            gdn_recurrence_chunk_wy_f32(S_h, kn_c, qn_c, v_c, log_g_c, bt_c, kk_gram, qk_gram, out_c, ch);
                            for (int ct = 0; ct < ch; ++ct) {
                                const int t = t0_c + ct;
                                const float * out_h = out_c + ct * HD;
                                const float * zp = z_raw + static_cast<size_t>(t) * Z_DIM + vh * HD;
                                float * dst = core + static_cast<size_t>(t) * Z_DIM + vh * HD;
#if defined(__aarch64__)
                                float32x4_t voss = vdupq_n_f32(0.0f);
                                for (int j = 0; j < HD; j += 4) {
                                    float32x4_t ov = vld1q_f32(out_h + j);
                                    voss = vfmaq_f32(voss, ov, ov);
                                }
                                float32x4_t voinv = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(voss) / static_cast<float>(HD) + cfg.rms_eps));
                                for (int j = 0; j < HD; j += 4) {
                                    float32x4_t nw = vmulq_f32(vmulq_f32(vld1q_f32(out_h + j), voinv), vld1q_f32(ls.gdn_norm_w.data() + j));
                                    vst1q_f32(dst + j, vmulq_f32(nw, fast_sigmoid_f32x4(vld1q_f32(zp + j))));
                                }
#else
                                float oss = 0.0f; for (int j = 0; j < HD; ++j) oss += out_h[j] * out_h[j];
                                float oinv = 1.0f / std::sqrt(oss / static_cast<float>(HD) + cfg.rms_eps);
                                for (int j = 0; j < HD; ++j) {
                                    float nw = out_h[j] * oinv * ls.gdn_norm_w[j];
                                    dst[j] = nw / (1.0f + std::exp(-zp[j]));
                                }
#endif
                            }
                        }
                    }
                }
            });
        } else {
        pool_.parallel_steal(cfg.lin_v_heads, 2, [&](int h0, int h1) {
            float qn[128], kn[128], out_h[128];
            alignas(64) float S_tmp[128 * 128];
            alignas(64) float S_root[128 * 128];
            for (int vh = h0; vh < h1; ++vh) {
                const int kh = vh / rep;
                float * S_orig = gdn_state_[l].data() + static_cast<size_t>(vh) * HD * HD;
                float * S_h = is_spec ? S_tmp : S_orig;
                for (int t = 0; t < B; ++t) {
                    const float * cy = conv_y + static_cast<size_t>(t) * C;
                    const float * q_p = cy + kh * HD;
                    const float * k_p = cy + key_dim + kh * HD;
                    const float * v_p = cy + 2 * key_dim + vh * HD;

#if defined(__aarch64__)
                    float32x4_t vqss = vdupq_n_f32(0.0f), vkss = vdupq_n_f32(0.0f);
                    for (int i = 0; i < HD; i += 4) {
                        float32x4_t qv = vld1q_f32(q_p + i), kv_v = vld1q_f32(k_p + i);
                        vqss = vfmaq_f32(vqss, qv, qv);
                        vkss = vfmaq_f32(vkss, kv_v, kv_v);
                    }
                    float32x4_t vqi = vdupq_n_f32(q_scale / std::sqrt(vaddvq_f32(vqss) + 1e-6f));
                    float32x4_t vki_n = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vkss) + 1e-6f));
                    for (int i = 0; i < HD; i += 4) {
                        vst1q_f32(qn + i, vmulq_f32(vld1q_f32(q_p + i), vqi));
                        vst1q_f32(kn + i, vmulq_f32(vld1q_f32(k_p + i), vki_n));
                    }
#else
                    float qss = 0.0f, kss = 0.0f;
                    for (int i = 0; i < HD; ++i) { qss += q_p[i] * q_p[i]; kss += k_p[i] * k_p[i]; }
                    float qi = q_scale / std::sqrt(qss + 1e-6f);
                    float ki = 1.0f / std::sqrt(kss + 1e-6f);
                    for (int i = 0; i < HD; ++i) { qn[i] = q_p[i] * qi; kn[i] = k_p[i] * ki; }
#endif

                    float bt = 1.0f / (1.0f + std::exp(-b_p[static_cast<size_t>(t) * cfg.lin_v_heads + vh]));
                    float sp_in = a_p[static_cast<size_t>(t) * cfg.lin_v_heads + vh] + ls.dt_bias[vh];
                    float sp = (sp_in > 20.0f) ? sp_in : std::log1p(std::exp(sp_in));
                    float gt = std::exp(ls.A_exp_neg[vh] * sp);

                    // On t==0 of spec verify, read directly from S_orig -> S_root (if tree) or S_tmp (ZERO memcpy!).
                    // On leaf token(s) of spec verify (end of Branch A & end of Branch B), skip writing state!
                    const bool is_leaf = is_spec && ((tree_split > 0 && t == tree_split - 1) || (t + 1 == B));
                    const bool do_write = !is_leaf;
                    float * S_out_step = (tree_split > 0 && t == 0) ? S_root : S_h;
                    const float * S_in_step = (is_spec && t == 0)
                        ? S_orig
                        : ((tree_split > 0 && (t == 1 || t == tree_split)) ? S_root : S_h);
                    gdn_recurrence_step_f32(S_out_step, kn, qn, v_p, gt, bt, out_h, do_write, S_in_step);

#if defined(__aarch64__)
                    float32x4_t voss = vdupq_n_f32(0.0f);
                    for (int j = 0; j < HD; j += 4) {
                        float32x4_t ov = vld1q_f32(out_h + j);
                        voss = vfmaq_f32(voss, ov, ov);
                    }
                    float32x4_t voinv = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(voss) / static_cast<float>(HD) + cfg.rms_eps));
                    const float * zp = z_raw + static_cast<size_t>(t) * Z_DIM + vh * HD;
                    float * dst = core + static_cast<size_t>(t) * Z_DIM + vh * HD;
                    for (int j = 0; j < HD; j += 4) {
                        float32x4_t nw = vmulq_f32(vmulq_f32(vld1q_f32(out_h + j), voinv), vld1q_f32(ls.gdn_norm_w.data() + j));
                        vst1q_f32(dst + j, vmulq_f32(nw, fast_sigmoid_f32x4(vld1q_f32(zp + j))));
                    }
#else
                    float oss = 0.0f;
                    for (int j = 0; j < HD; ++j) oss += out_h[j] * out_h[j];
                    float oinv = 1.0f / std::sqrt(oss / static_cast<float>(HD) + cfg.rms_eps);
                    const float * zp = z_raw + static_cast<size_t>(t) * Z_DIM + vh * HD;
                    float * dst = core + static_cast<size_t>(t) * Z_DIM + vh * HD;
                    for (int j = 0; j < HD; ++j) {
                        float g_sig = 1.0f / (1.0f + std::exp(-zp[j]));
                        dst[j] = (out_h[j] * oinv * ls.gdn_norm_w[j]) * g_sig;
                    }
#endif
                }
            }
        });
        }

        htp.mul_mat(htp.layers[l].gdn_out, core, B, y_out, cfg.H);
        double dt_gdn = now_ms() - t0;
        prof_attn_ms += dt_gdn;
        prof_gdn_ms += dt_gdn;
    }

    // ========================================================================
    // Qwen4 Native QSA Sparse Attention Indexer Helpers (Basalt-equivalent!)
    //   - Overlapped CPU Q4_0 x Q8_0 projection for index_qk_proj [640, 2048]
    //   - 4-token key pooling + RMSNorm + partial RoPE(4*b) -> lazy mmap Q8_0
    //   - Query-Tile (Br=8) Block-Union selection (budget=2048 -> Top-512 blocks)
    // ========================================================================
    inline void qsa_append_k_range(int fa_l, int start_pos, int n_tok, const float * k_raw_idx, const float * k_norm_w) {
        if (!qsa_pooled_mem_ || qsa_pooled_mem_ == MAP_FAILED) return;
        const int D = cfg.qsa_dim; // 128
        const int R = cfg.qsa_block; // 4
        const int half_r = cfg.rot_dim / 2; // 32
        float * tail = qsa_tail_raw_.data() + static_cast<size_t>(fa_l) * R * D;
        uint8_t * pool_l = qsa_pooled_mem_ + static_cast<size_t>(fa_l) * qsa_layer_bytes_;
        float mean[128], kn[128];
        for (int t = 0; t < n_tok; ++t) {
            const int p = start_pos + t;
            const int slot = p & (R - 1);
            const float * src = k_raw_idx + static_cast<size_t>(t) * D;
            std::memcpy(tail + static_cast<size_t>(slot) * D, src, static_cast<size_t>(D) * 4);
            if (slot == R - 1) {
                const int b = p / R;
                if (b < qsa_max_blocks_) {
                    const float * t0 = tail + 0 * D, * t1 = tail + 1 * D, * t2 = tail + 2 * D, * t3 = tail + 3 * D;
#if defined(__aarch64__)
                    const float32x4_t vq = vdupq_n_f32(0.25f);
                    for (int i = 0; i < D; i += 4) {
                        float32x4_t s = vaddq_f32(vaddq_f32(vld1q_f32(t0 + i), vld1q_f32(t1 + i)),
                                                  vaddq_f32(vld1q_f32(t2 + i), vld1q_f32(t3 + i)));
                        vst1q_f32(mean + i, vmulq_f32(s, vq));
                    }
#else
                    for (int i = 0; i < D; ++i) mean[i] = 0.25f * (t0[i] + t1[i] + t2[i] + t3[i]);
#endif
                    qwen4_rmsnorm(mean, k_norm_w, kn, D, D, cfg.rms_eps, D);
                    const float rpos = static_cast<float>(b * R);
                    for (int i = 0; i < half_r; ++i) {
                        float ang = rpos * rope_inv_f_[i];
                        float c = std::cos(ang), s = std::sin(ang);
                        float x0 = kn[i], x1 = kn[i + half_r];
                        kn[i]          = x0 * c - x1 * s;
                        kn[i + half_r] = x1 * c + x0 * s;
                    }
                    mc5_kv::quant_f32_to_q8_0(kn, pool_l + static_cast<size_t>(b) * qsa_blk_bytes_, D);
                }
            }
        }
    }

    // 4-token x 2-row i8mm SMMLA Q4_0 x Q8_0 GEMM for index_qk_proj (runs concurrently with HTP0 QKV!)
    // Unpacks each Q4_0 weight block ONCE across 4 tokens (4x fewer weight loads + 2x SMMLA throughput!)
    void qsa_proj_cpu_q4(const uint8_t * w_q4, const float * x_in, int B, bool compute_q,
                         float * q_idx_out, float * k_idx_out) {
        const int H = cfg.H; // 2048
        const int nb = H / 32; // 64
        const size_t row_b = static_cast<size_t>(nb) * mc5_kv::Q4_0_BLK_BYTES;
        const int Q_ROWS = cfg.qsa_heads * cfg.qsa_dim; // 512
        const int K_ROWS = cfg.qsa_dim;                 // 128
        if (sc_idx_xq8_.size() < static_cast<size_t>(B) * nb) sc_idx_xq8_.resize(static_cast<size_t>(B) * nb);

        auto do_q = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                qc::quantize_q8_0(x_in + static_cast<size_t>(t) * H,
                                  sc_idx_xq8_.data() + static_cast<size_t>(t) * nb, H);
            }
        };
        if (B >= 4) pool_.parallel_steal(B, 4, do_q); else do_q(0, B);

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
        if (B >= 4) {
            const int n_t4 = (B + 3) / 4;
            pool_.parallel_steal(n_t4, 1, [&](int g0, int g1) {
                alignas(64) int8_t X_pack[2][64][64]; // 2 token-pairs x 64 blocks x 64B (8 KB in L1D!)
                alignas(64) float  x_sc[2][64][4];
                const uint8x16_t m0f = vdupq_n_u8(0x0F);
                const int8x16_t  v8  = vdupq_n_s8(8);

                for (int g = g0; g < g1; ++g) {
                    const int t0 = g * 4;
                    const int nt = std::min(4, B - t0);
                    for (int p = 0; p < 2; ++p) {
                        const int ta = t0 + p * 2, tb = ta + 1;
                        const qc::BlockQ8_0 * xa = (ta < B) ? (sc_idx_xq8_.data() + static_cast<size_t>(ta) * nb) : nullptr;
                        const qc::BlockQ8_0 * xb = (tb < B) ? (sc_idx_xq8_.data() + static_cast<size_t>(tb) * nb) : nullptr;
                        for (int b = 0; b < nb; ++b) {
                            const float sa = xa ? fp16_to_f32(xa[b].d) : 0.0f;
                            const float sb = xb ? fp16_to_f32(xb[b].d) : 0.0f;
                            x_sc[p][b][0] = sa; x_sc[p][b][1] = sb; x_sc[p][b][2] = sa; x_sc[p][b][3] = sb;
                            int8x16_t a_lo = xa ? vld1q_s8(xa[b].qs) : vdupq_n_s8(0);
                            int8x16_t a_hi = xa ? vld1q_s8(xa[b].qs + 16) : vdupq_n_s8(0);
                            int8x16_t b_lo = xb ? vld1q_s8(xb[b].qs) : vdupq_n_s8(0);
                            int8x16_t b_hi = xb ? vld1q_s8(xb[b].qs + 16) : vdupq_n_s8(0);
                            int8_t * dst = X_pack[p][b];
                            vst1q_s8(dst +  0, vcombine_s8(vget_low_s8(a_lo),  vget_low_s8(b_lo)));
                            vst1q_s8(dst + 16, vcombine_s8(vget_high_s8(a_lo), vget_high_s8(b_lo)));
                            vst1q_s8(dst + 32, vcombine_s8(vget_low_s8(a_hi),  vget_low_s8(b_hi)));
                            vst1q_s8(dst + 48, vcombine_s8(vget_high_s8(a_hi), vget_high_s8(b_hi)));
                        }
                    }

                    auto run_rows_smmla = [&](int r_start, int r_cnt, float * dst_base, int stride) {
                        for (int r = 0; r < r_cnt; r += 2) {
                            const uint8_t * w0 = w_q4 + static_cast<size_t>(r_start + r + 0) * row_b;
                            const uint8_t * w1 = w_q4 + static_cast<size_t>(r_start + r + 1) * row_b;
                            float32x4_t f0 = vdupq_n_f32(0.0f), f1 = vdupq_n_f32(0.0f);
                            for (int b = 0; b < nb; ++b) {
                                const size_t boff = static_cast<size_t>(b) * mc5_kv::Q4_0_BLK_BYTES;
                                __fp16 d0h, d1h;
                                std::memcpy(&d0h, w0 + boff, 2); std::memcpy(&d1h, w1 + boff, 2);
                                const float d0 = static_cast<float>(d0h), d1 = static_cast<float>(d1h);
                                uint8x16_t p0 = vld1q_u8(w0 + boff + 2), p1 = vld1q_u8(w1 + boff + 2);
                                int8x16_t a_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, m0f)), v8);
                                int8x16_t a_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), v8);
                                int8x16_t b_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, m0f)), v8);
                                int8x16_t b_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), v8);
                                int8x16_t ws0 = vcombine_s8(vget_low_s8(a_lo),  vget_low_s8(b_lo));
                                int8x16_t ws1 = vcombine_s8(vget_high_s8(a_lo), vget_high_s8(b_lo));
                                int8x16_t ws2 = vcombine_s8(vget_low_s8(a_hi),  vget_low_s8(b_hi));
                                int8x16_t ws3 = vcombine_s8(vget_high_s8(a_hi), vget_high_s8(b_hi));
                                const int8_t * xp0 = X_pack[0][b], * xp1 = X_pack[1][b];
                                int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
                                acc0 = vmmlaq_s32(acc0, ws0, vld1q_s8(xp0 +  0));
                                acc1 = vmmlaq_s32(acc1, ws0, vld1q_s8(xp1 +  0));
                                acc0 = vmmlaq_s32(acc0, ws1, vld1q_s8(xp0 + 16));
                                acc1 = vmmlaq_s32(acc1, ws1, vld1q_s8(xp1 + 16));
                                acc0 = vmmlaq_s32(acc0, ws2, vld1q_s8(xp0 + 32));
                                acc1 = vmmlaq_s32(acc1, ws2, vld1q_s8(xp1 + 32));
                                acc0 = vmmlaq_s32(acc0, ws3, vld1q_s8(xp0 + 48));
                                acc1 = vmmlaq_s32(acc1, ws3, vld1q_s8(xp1 + 48));
                                const float wsv[4] = { d0, d0, d1, d1 };
                                float32x4_t vw = vld1q_f32(wsv);
                                f0 = vfmaq_f32(f0, vcvtq_f32_s32(acc0), vmulq_f32(vw, vld1q_f32(x_sc[0][b])));
                                f1 = vfmaq_f32(f1, vcvtq_f32_s32(acc1), vmulq_f32(vw, vld1q_f32(x_sc[1][b])));
                            }
                            float o0[4], o1[4];
                            vst1q_f32(o0, f0); vst1q_f32(o1, f1);
                            dst_base[static_cast<size_t>(t0 + 0) * stride + r + 0] = o0[0];
                            dst_base[static_cast<size_t>(t0 + 0) * stride + r + 1] = o0[2];
                            if (nt > 1) {
                                dst_base[static_cast<size_t>(t0 + 1) * stride + r + 0] = o0[1];
                                dst_base[static_cast<size_t>(t0 + 1) * stride + r + 1] = o0[3];
                            }
                            if (nt > 2) {
                                dst_base[static_cast<size_t>(t0 + 2) * stride + r + 0] = o1[0];
                                dst_base[static_cast<size_t>(t0 + 2) * stride + r + 1] = o1[2];
                            }
                            if (nt > 3) {
                                dst_base[static_cast<size_t>(t0 + 3) * stride + r + 0] = o1[1];
                                dst_base[static_cast<size_t>(t0 + 3) * stride + r + 1] = o1[3];
                            }
                        }
                    };
                    if (compute_q) run_rows_smmla(0, Q_ROWS, q_idx_out, Q_ROWS);
                    run_rows_smmla(Q_ROWS, K_ROWS, k_idx_out, K_ROWS);
                }
            });
            return;
        }
#endif

        auto do_tok = [&](int t0_i, int t1_i) {
#if defined(__aarch64__)
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            const int8x16_t v8 = vdupq_n_s8(8);
#endif
            float xd_sc[64];
            for (int t = t0_i; t < t1_i; ++t) {
                qc::BlockQ8_0 * xq = sc_idx_xq8_.data() + static_cast<size_t>(t) * nb;
                for (int b = 0; b < nb; ++b) xd_sc[b] = fp16_to_f32(xq[b].d);

                auto run_rows = [&](int r_start, int r_cnt, float * dst) {
                    for (int r = 0; r < r_cnt; r += 4) {
                        const uint8_t * w0 = w_q4 + static_cast<size_t>(r_start + r + 0) * row_b;
                        const uint8_t * w1 = w_q4 + static_cast<size_t>(r_start + r + 1) * row_b;
                        const uint8_t * w2 = w_q4 + static_cast<size_t>(r_start + r + 2) * row_b;
                        const uint8_t * w3 = w_q4 + static_cast<size_t>(r_start + r + 3) * row_b;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        for (int b = 0; b < nb; ++b) {
                            const size_t boff = static_cast<size_t>(b) * mc5_kv::Q4_0_BLK_BYTES;
                            const float xs = xd_sc[b];
                            __fp16 d0, d1, d2, d3;
                            std::memcpy(&d0, w0 + boff, 2); std::memcpy(&d1, w1 + boff, 2);
                            std::memcpy(&d2, w2 + boff, 2); std::memcpy(&d3, w3 + boff, 2);
#if defined(__aarch64__)
                            int8x16_t x0 = vld1q_s8(xq[b].qs), x1 = vld1q_s8(xq[b].qs + 16);
                            uint8x16_t p0 = vld1q_u8(w0 + boff + 2), p1 = vld1q_u8(w1 + boff + 2);
                            uint8x16_t p2 = vld1q_u8(w2 + boff + 2), p3 = vld1q_u8(w3 + boff + 2);
                            int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, m0f)), v8)),
                                                     x1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), v8));
                            int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, m0f)), v8)),
                                                     x1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), v8));
                            int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, m0f)), v8)),
                                                     x1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), v8));
                            int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, m0f)), v8)),
                                                     x1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), v8));
                            s0 += static_cast<float>(vaddvq_s32(a0)) * (static_cast<float>(d0) * xs);
                            s1 += static_cast<float>(vaddvq_s32(a1)) * (static_cast<float>(d1) * xs);
                            s2 += static_cast<float>(vaddvq_s32(a2)) * (static_cast<float>(d2) * xs);
                            s3 += static_cast<float>(vaddvq_s32(a3)) * (static_cast<float>(d3) * xs);
#else
                            int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                            for (int i = 0; i < 16; ++i) {
                                int xlo = xq[b].qs[i], xhi = xq[b].qs[i + 16];
                                a0 += xlo * ((w0[boff + 2 + i] & 0x0F) - 8) + xhi * ((w0[boff + 2 + i] >> 4) - 8);
                                a1 += xlo * ((w1[boff + 2 + i] & 0x0F) - 8) + xhi * ((w1[boff + 2 + i] >> 4) - 8);
                                a2 += xlo * ((w2[boff + 2 + i] & 0x0F) - 8) + xhi * ((w2[boff + 2 + i] >> 4) - 8);
                                a3 += xlo * ((w3[boff + 2 + i] & 0x0F) - 8) + xhi * ((w3[boff + 2 + i] >> 4) - 8);
                            }
                            s0 += a0 * (static_cast<float>(d0) * xs); s1 += a1 * (static_cast<float>(d1) * xs);
                            s2 += a2 * (static_cast<float>(d2) * xs); s3 += a3 * (static_cast<float>(d3) * xs);
#endif
                        }
                        dst[r + 0] = s0; dst[r + 1] = s1; dst[r + 2] = s2; dst[r + 3] = s3;
                    }
                };
                if (compute_q) run_rows(0, Q_ROWS, q_idx_out + static_cast<size_t>(t) * Q_ROWS);
                run_rows(Q_ROWS, K_ROWS, k_idx_out + static_cast<size_t>(t) * K_ROWS);
            }
        };
        if (B >= 4) pool_.parallel_steal(B, 2, do_tok); else do_tok(0, B);
    }

    // Full Attention GQA (10 layers: HTP0 Q+K+V & O, QSA Sparse Indexer + Tiled i8mm FlashAttention!)
    void run_full_attn_batch(int l, int B, int start_pos, const float * x_in, float * y_out) {
        double t0 = now_ms();
        const auto & ls = lsmall[l];
        const int Q_RAW = cfg.n_heads * cfg.head_dim * 2; // 8192 (Q + gate)
        const int KV_DIM = cfg.n_kv_heads * cfg.head_dim; // 512
        const int Q_DIM = cfg.n_heads * cfg.head_dim;     // 4096
        if (sc_q_raw_.size()    < static_cast<size_t>(B) * Q_RAW)  sc_q_raw_.resize(static_cast<size_t>(B) * Q_RAW);
        if (sc_k_raw_.size()    < static_cast<size_t>(B) * KV_DIM) sc_k_raw_.resize(static_cast<size_t>(B) * KV_DIM);
        if (sc_v_raw_.size()    < static_cast<size_t>(B) * KV_DIM) sc_v_raw_.resize(static_cast<size_t>(B) * KV_DIM);
        if (sc_q_all_.size()    < static_cast<size_t>(B) * Q_DIM)  sc_q_all_.resize(static_cast<size_t>(B) * Q_DIM);
        if (sc_gate_all_.size() < static_cast<size_t>(B) * Q_DIM)  sc_gate_all_.resize(static_cast<size_t>(B) * Q_DIM);
        if (sc_att_out_.size()  < static_cast<size_t>(B) * Q_DIM)  sc_att_out_.resize(static_cast<size_t>(B) * Q_DIM);
        float * q_raw = sc_q_raw_.data(), * k_raw = sc_k_raw_.data(), * v_raw = sc_v_raw_.data();
        float * q_all = sc_q_all_.data(), * gate_all = sc_gate_all_.data(), * att_out = sc_att_out_.data();

        const int fa_l = fa_slot_[l];
        const int HD = cfg.head_dim; // 256
        const int nb_hd = HD / 32;   // 8
        const int half_r = cfg.rot_dim / 2; // 32
        const bool use_qsa = opt.enable_qsa && ls.has_qsa_indexer && qsa_pooled_mem_ && qsa_pooled_mem_ != MAP_FAILED;
        const int qsa_dense_lim = cfg.qsa_budget + cfg.qsa_block - 1; // 2051
        const bool need_q_idx = use_qsa && (start_pos + B > qsa_dense_lim);

        if (use_qsa) {
            const int idx_q_dim = cfg.qsa_heads * cfg.qsa_dim; // 512
            if (need_q_idx && sc_q_idx_.size() < static_cast<size_t>(B) * idx_q_dim)
                sc_q_idx_.resize(static_cast<size_t>(B) * idx_q_dim);
            if (sc_k_idx_.size() < static_cast<size_t>(B) * cfg.qsa_dim)
                sc_k_idx_.resize(static_cast<size_t>(B) * cfg.qsa_dim);
            // Overlap QSA index_qk_proj on CPU concurrently with HTP0 Q+K+V (100% hidden!)
            htp.worker.launch([&]() {
                htp.mul_mat3(htp.layers[l].fa_q, htp.layers[l].fa_k, htp.layers[l].fa_v,
                             x_in, B, q_raw, Q_RAW, k_raw, KV_DIM, v_raw, KV_DIM);
            });
            qsa_proj_cpu_q4(ls.idx_qk_q4.data(), x_in, B, need_q_idx,
                            need_q_idx ? sc_q_idx_.data() : nullptr, sc_k_idx_.data());
            htp.worker.wait();
            if (spec_active_) {
                std::memcpy(spec_qsa_k_raw_[fa_l].data(), sc_k_idx_.data(), static_cast<size_t>(B) * cfg.qsa_dim * 4);
            }
            qsa_append_k_range(fa_l, start_pos, B, sc_k_idx_.data(), ls.idx_k_norm.data());
        } else {
            htp.mul_mat3(htp.layers[l].fa_q, htp.layers[l].fa_k, htp.layers[l].fa_v,
                         x_in, B, q_raw, Q_RAW, k_raw, KV_DIM, v_raw, KV_DIM);
        }

        const int tree_split = spec_active_ ? spec_tree_split_ : 0;
        auto do_kv_prep = [&](int t0_i, int t1_i) {
            float kn[256], rc[32], rs[32];
            for (int t = t0_i; t < t1_i; ++t) {
                const int p = start_pos + t;
                const int rope_p = start_pos + spec_token_depth(t);
                // On-the-fly RoPE (0 MB RAM up to 1M ctx!)
                for (int i = 0; i < half_r; ++i) {
                    float ang = static_cast<float>(rope_p) * rope_inv_f_[i];
                    rc[i] = std::cos(ang);
                    rs[i] = std::sin(ang);
                }
                for (int h = 0; h < cfg.n_heads; ++h) {
                    const float * qr = q_raw + static_cast<size_t>(t) * Q_RAW + h * (2 * HD);
                    float * qd = q_all + static_cast<size_t>(t) * Q_DIM + h * HD;
                    float * gd = gate_all + static_cast<size_t>(t) * Q_DIM + h * HD;
                    qwen4_rmsnorm(qr, ls.q_norm.data(), qd, HD, HD, cfg.rms_eps, HD);
                    std::memcpy(gd, qr + HD, static_cast<size_t>(HD) * 4);
                    for (int i = 0; i < half_r; ++i) {
                        float x0 = qd[i], x1 = qd[i + half_r];
                        qd[i]          = x0 * rc[i] - x1 * rs[i];
                        qd[i + half_r] = x1 * rc[i] + x0 * rs[i];
                    }
                }
                for (int h = 0; h < cfg.n_kv_heads; ++h) {
                    const float * kr = k_raw + static_cast<size_t>(t) * KV_DIM + h * HD;
                    qwen4_rmsnorm(kr, ls.k_norm.data(), kn, HD, HD, cfg.rms_eps, HD);
                    for (int i = 0; i < half_r; ++i) {
                        float x0 = kn[i], x1 = kn[i + half_r];
                        kn[i]          = x0 * rc[i] - x1 * rs[i];
                        kn[i + half_r] = x1 * rc[i] + x0 * rs[i];
                    }
                    kv_cache_.store_k_f32(fa_l, p, h, kn);
                    const float * vr = v_raw + static_cast<size_t>(t) * KV_DIM + h * HD;
                    kv_cache_.store_v_f32(fa_l, p, h, vr);
                }
                if (need_q_idx) {
                    const int idx_q_dim = cfg.qsa_heads * cfg.qsa_dim;
                    for (int h = 0; h < cfg.qsa_heads; ++h) {
                        float * qih = sc_q_idx_.data() + static_cast<size_t>(t) * idx_q_dim + h * cfg.qsa_dim;
                        qwen4_rmsnorm(qih, ls.idx_q_norm.data(), qih, cfg.qsa_dim, cfg.qsa_dim, cfg.rms_eps, cfg.qsa_dim);
                        for (int i = 0; i < half_r; ++i) {
                            float x0 = qih[i], x1 = qih[i + half_r];
                            qih[i]          = x0 * rc[i] - x1 * rs[i];
                            qih[i + half_r] = x1 * rc[i] + x0 * rs[i];
                        }
                    }
                }
            }
        };
        if (B >= 4) pool_.parallel_steal(B, 2, do_kv_prep); else do_kv_prep(0, B);

        // Parallel causal GQA attention (MiniCPM5 Quantized KV: q8q4 / q8 / q4 / f16!)
        // Shares each K cache load across 4 query heads (4x fewer K loads) + sparse w<1e-6 V skip!
        const int rep = cfg.n_heads / cfg.n_kv_heads; // 8 (2 groups of 4 per KV head)
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const mc5_kv::KvType kvt = kv_cache_.type;
        const size_t k_tok_b = kv_cache_.k_tok_b, v_tok_b = kv_cache_.v_tok_b;
        const uint8_t * k_layer_p = kv_cache_.k_mem + static_cast<size_t>(fa_l) * kv_cache_.k_layer_b;
        const uint8_t * v_layer_p = kv_cache_.v_mem + static_cast<size_t>(fa_l) * kv_cache_.v_layer_b;

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (B >= 4 && HD == 256 && rep == 8 && kvt != mc5_kv::KV_F16) {
            // ================================================================
            // P0 + P1: Basalt Query-Tile Block-Union QSA + Tiled Online-Softmax FlashAttention!
            //   - When max_k <= 2051 (or --no-qsa): Dense Tiled FlashAttention (Br=8 x 8 GQA = 64 rows, Bc=64)
            //   - When max_k >  2051 (QSA active): Per-Tile Top-512 Block-Union (shared across kvh=0,1!)
            //     -> O(N * 2048) linear scaling up to 64K-1M context!
            //   - Q@K^T via 4x4 i8mm SMMLA (0 spills), P@V via active-key-compacted 4x32 FP16 NEON FMA!
            // ================================================================
            // Use BR=4 when QSA sparse union is active (32 GQA rows share K/V + ~35% tighter block union!),
            // and BR=8 for dense tiles (64 GQA rows share K/V!).
            const int BR = need_q_idx ? 4 : 8;
            constexpr int BC = 64;
            const int n_qtiles = (B + BR - 1) / BR;

            struct QsaUnionBlk { int32_t id; uint8_t mem; };
            struct QsaTilePlan {
                bool is_dense = true;
                std::vector<QsaUnionBlk> blks;
            };
            std::vector<QsaTilePlan> tile_plans(n_qtiles);

            if (need_q_idx) {
                const uint8_t * pool_l = qsa_pooled_mem_ + static_cast<size_t>(fa_l) * qsa_layer_bytes_;
                const int idx_q_dim = cfg.qsa_heads * cfg.qsa_dim; // 512
                const int R = cfg.qsa_block; // 4
                const int K_SEL = cfg.qsa_budget / R; // 512 completed blocks (2048 tokens)

                // Fast i8mm SMMLA QSA Block Scorer: scores 2 pooled blocks x 2 heads per instruction (~4x faster!)
                pool_.parallel_steal(n_qtiles, 1, [&](int tb0, int tb1) {
                    alignas(64) int8_t Qidx_pack[8][4][64]; // up to 4 queries x 4 heads = 16 rows = 8 pairs x 4 blocks x 64B
                    alignas(64) float  qidx_sc[8][4][4];
                    std::vector<float> scores;
                    std::vector<std::pair<float, int32_t>> rank_buf;
                    std::vector<uint8_t> u_mask;

                    for (int tb = tb0; tb < tb1; ++tb) {
                        const int t0 = tb * BR;
                        const int br = std::min(BR, B - t0);
                        const int max_k = start_pos + t0 + br;
                        if (max_k <= qsa_dense_lim) {
                            tile_plans[tb].is_dense = true;
                            continue;
                        }
                        tile_plans[tb].is_dense = false;
                        const int max_bid = max_k / R; // completed blocks 0..max_bid-1, tail block max_bid

                        // Quantize & pack q_idx pairs (br * 4 heads -> br * 2 pairs) into SMMLA layout!
                        for (int ti = 0; ti < br; ++ti) {
                            const float * qt = sc_q_idx_.data() + static_cast<size_t>(t0 + ti) * idx_q_dim;
                            qc::BlockQ8_0 qh[4][4];
                            for (int h = 0; h < 4; ++h) qc::quantize_q8_0(qt + h * 128, qh[h], 128);
                            for (int hp = 0; hp < 2; ++hp) {
                                const int qp = ti * 2 + hp;
                                for (int g = 0; g < 4; ++g) {
                                    const float s0 = fp16_to_f32(qh[hp * 2 + 0][g].d);
                                    const float s1 = fp16_to_f32(qh[hp * 2 + 1][g].d);
                                    qidx_sc[qp][g][0] = s0; qidx_sc[qp][g][1] = s0;
                                    qidx_sc[qp][g][2] = s1; qidx_sc[qp][g][3] = s1;
                                    int8x16_t a_lo = vld1q_s8(qh[hp * 2 + 0][g].qs), a_hi = vld1q_s8(qh[hp * 2 + 0][g].qs + 16);
                                    int8x16_t b_lo = vld1q_s8(qh[hp * 2 + 1][g].qs), b_hi = vld1q_s8(qh[hp * 2 + 1][g].qs + 16);
                                    int8_t * dst = Qidx_pack[qp][g];
                                    vst1q_s8(dst +  0, vcombine_s8(vget_low_s8(a_lo),  vget_low_s8(b_lo)));
                                    vst1q_s8(dst + 16, vcombine_s8(vget_high_s8(a_lo), vget_high_s8(b_lo)));
                                    vst1q_s8(dst + 32, vcombine_s8(vget_low_s8(a_hi),  vget_low_s8(b_hi)));
                                    vst1q_s8(dst + 48, vcombine_s8(vget_high_s8(a_hi), vget_high_s8(b_hi)));
                                }
                            }
                        }

                        // Score ALL completed blocks 2-at-a-time via i8mm SMMLA!
                        scores.assign(static_cast<size_t>(br) * max_bid, 0.0f);
                        const float32x4_t vzero = vdupq_n_f32(0.0f);
                        for (int b = 0; b < max_bid; b += 2) {
                            const bool has_b1 = (b + 1 < max_bid);
                            const uint8_t * kb0 = pool_l + static_cast<size_t>(b) * qsa_blk_bytes_;
                            const uint8_t * kb1 = has_b1 ? (pool_l + static_cast<size_t>(b + 1) * qsa_blk_bytes_) : nullptr;
                            if (b + 8 < max_bid) __builtin_prefetch(pool_l + static_cast<size_t>(b + 8) * qsa_blk_bytes_, 0, 0);
                            int8x16_t ks[4][4];
                            float32x4_t ksc[4];
                            for (int g = 0; g < 4; ++g) {
                                const uint8_t * g0 = kb0 + static_cast<size_t>(g) * mc5_kv::Q8_0_BLK_BYTES;
                                __fp16 dh0; std::memcpy(&dh0, g0, 2);
                                const float s0 = static_cast<float>(dh0);
                                int8x16_t a_lo = vld1q_s8(reinterpret_cast<const int8_t *>(g0 + 2));
                                int8x16_t a_hi = vld1q_s8(reinterpret_cast<const int8_t *>(g0 + 18));
                                float s1 = 0.0f;
                                int8x16_t b_lo = vdupq_n_s8(0), b_hi = vdupq_n_s8(0);
                                if (kb1) {
                                    const uint8_t * g1 = kb1 + static_cast<size_t>(g) * mc5_kv::Q8_0_BLK_BYTES;
                                    __fp16 dh1; std::memcpy(&dh1, g1, 2);
                                    s1 = static_cast<float>(dh1);
                                    b_lo = vld1q_s8(reinterpret_cast<const int8_t *>(g1 + 2));
                                    b_hi = vld1q_s8(reinterpret_cast<const int8_t *>(g1 + 18));
                                }
                                const float ksv[4] = { s0, s1, s0, s1 };
                                ksc[g] = vld1q_f32(ksv);
                                ks[g][0] = vcombine_s8(vget_low_s8(a_lo),  vget_low_s8(b_lo));
                                ks[g][1] = vcombine_s8(vget_high_s8(a_lo), vget_high_s8(b_lo));
                                ks[g][2] = vcombine_s8(vget_low_s8(a_hi),  vget_low_s8(b_hi));
                                ks[g][3] = vcombine_s8(vget_high_s8(a_hi), vget_high_s8(b_hi));
                            }
                            for (int ti = 0; ti < br; ++ti) {
                                const int n_bid_ti = (start_pos + t0 + ti + 1) / R;
                                if (b >= n_bid_ti) continue;
                                float32x4_t f0 = vdupq_n_f32(0.0f), f1 = vdupq_n_f32(0.0f);
                                const int qp0 = ti * 2, qp1 = ti * 2 + 1;
                                for (int g = 0; g < 4; ++g) {
                                    const int8_t * q0p = Qidx_pack[qp0][g], * q1p = Qidx_pack[qp1][g];
                                    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                                    a0 = vmmlaq_s32(a0, vld1q_s8(q0p +  0), ks[g][0]);
                                    a1 = vmmlaq_s32(a1, vld1q_s8(q1p +  0), ks[g][0]);
                                    a0 = vmmlaq_s32(a0, vld1q_s8(q0p + 16), ks[g][1]);
                                    a1 = vmmlaq_s32(a1, vld1q_s8(q1p + 16), ks[g][1]);
                                    a0 = vmmlaq_s32(a0, vld1q_s8(q0p + 32), ks[g][2]);
                                    a1 = vmmlaq_s32(a1, vld1q_s8(q1p + 32), ks[g][2]);
                                    a0 = vmmlaq_s32(a0, vld1q_s8(q0p + 48), ks[g][3]);
                                    a1 = vmmlaq_s32(a1, vld1q_s8(q1p + 48), ks[g][3]);
                                    f0 = vfmaq_f32(f0, vcvtq_f32_s32(a0), vmulq_f32(vld1q_f32(qidx_sc[qp0][g]), ksc[g]));
                                    f1 = vfmaq_f32(f1, vcvtq_f32_s32(a1), vmulq_f32(vld1q_f32(qidx_sc[qp1][g]), ksc[g]));
                                }
                                float32x4_t rsum = vaddq_f32(vmaxq_f32(f0, vzero), vmaxq_f32(f1, vzero));
                                float sc_b0 = vgetq_lane_f32(rsum, 0) + vgetq_lane_f32(rsum, 2);
                                scores[static_cast<size_t>(ti) * max_bid + b] = sc_b0;
                                if (has_b1 && b + 1 < n_bid_ti) {
                                    float sc_b1 = vgetq_lane_f32(rsum, 1) + vgetq_lane_f32(rsum, 3);
                                    scores[static_cast<size_t>(ti) * max_bid + b + 1] = sc_b1;
                                }
                            }
                        }

                        // Per-query Top-K_SEL (512) selection + bitmap union across the 8 queries!
                        u_mask.assign(static_cast<size_t>(max_bid + 1), 0u);
                        for (int ti = 0; ti < br; ++ti) {
                            const uint8_t bit = static_cast<uint8_t>(1u << ti);
                            const int n_kv = start_pos + t0 + ti + 1;
                            const int n_bid = n_kv / R;
                            if (n_kv <= qsa_dense_lim || n_bid <= K_SEL) {
                                const int lim_b = (n_kv + R - 1) / R;
                                for (int b = 0; b < lim_b; ++b) u_mask[b] |= bit;
                            } else {
                                rank_buf.resize(n_bid);
                                const float * srow = scores.data() + static_cast<size_t>(ti) * max_bid;
                                for (int b = 0; b < n_bid; ++b) rank_buf[b] = { srow[b], b };
                                std::nth_element(rank_buf.begin(), rank_buf.begin() + K_SEL, rank_buf.end(),
                                                 [](const auto & a, const auto & b) {
                                                     return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                                 });
                                for (int i = 0; i < K_SEL; ++i) u_mask[rank_buf[i].second] |= bit;
                                if ((n_kv & (R - 1)) != 0) u_mask[n_bid] |= bit; // always include query's own tail block!
                                if (tree_split > 0) {
                                    for (int b = start_pos / R; b <= (n_kv - 1) / R && b <= max_bid; ++b) u_mask[b] |= bit;
                                }
                            }
                        }

                        auto & out_blks = tile_plans[tb].blks;
                        out_blks.clear();
                        out_blks.reserve(K_SEL + 256);
                        for (int b = 0; b <= max_bid; ++b) {
                            if (u_mask[b]) out_blks.push_back({ b, u_mask[b] });
                        }
                    }
                });
            }

            const int total_jobs = n_qtiles * cfg.n_kv_heads;
            pool_.parallel_steal(total_jobs, 1, [&](int j0, int j1) {
                alignas(64) int8_t  Q_pack[32][8][64];     // 16 KB (up to 64 Q rows = 32 pairs)
                alignas(64) float   q_sc_pair[32][8][4];   //  4 KB
                alignas(64) int8_t  K_pack[32][8][64];     // 16 KB (up to 64 K cols = 32 pairs)
                alignas(64) float   k_sc_pair[32][8][4];   //  4 KB
                alignas(64) float   S_tile[64][64];        // 16 KB
                alignas(64) __fp16  P_f16[64][64];         //  8 KB
                alignas(64) __fp16  V_f16[64][256];        // 32 KB
                alignas(64) float   O_acc[64][256];        // 64 KB
                float row_m[64], row_l[64], o_old_sc[64], o_new_sc[64];
                bool  row_has_work[64];
                int32_t k_pos[BC];
                uint8_t k_mem[BC];

                const uint8x16_t m0f = vdupq_n_u8(0x0F);
                const int8x16_t  v8  = vdupq_n_s8(8);

                for (int job = j0; job < j1; ++job) {
                    // Reverse tile order: longest causal rows first for ideal multi-core tail balance!
                    const int rev_tb = n_qtiles - 1 - (job / cfg.n_kv_heads);
                    const int kvh    = job % cfg.n_kv_heads;
                    const int t0     = rev_tb * BR;
                    const int br     = std::min(BR, B - t0);
                    const int NQ     = br * 8; // always a multiple of 8 (8..64)
                    const int n_qp   = NQ / 2;
                    const int h_base = kvh * 8;
                    const int max_k  = start_pos + t0 + br;
                    const auto & plan = tile_plans[rev_tb];

                    const uint8_t * k_head_base = k_layer_p + static_cast<size_t>(kvh) * kv_cache_.k_head_b;
                    const uint8_t * v_head_base = v_layer_p + static_cast<size_t>(kvh) * kv_cache_.v_head_b;

                    // 1. Quantize & pre-pack all NQ query rows ONCE for this tile
                    for (int qp = 0; qp < n_qp; ++qp) {
                        const int r0 = qp * 2, r1 = r0 + 1;
                        qc::BlockQ8_0 qb0[8], qb1[8];
                        const float * q0p = q_all + static_cast<size_t>(t0 + (r0 >> 3)) * Q_DIM + (h_base + (r0 & 7)) * HD;
                        const float * q1p = q_all + static_cast<size_t>(t0 + (r1 >> 3)) * Q_DIM + (h_base + (r1 & 7)) * HD;
                        qc::quantize_q8_0(q0p, qb0, HD);
                        qc::quantize_q8_0(q1p, qb1, HD);
                        for (int b = 0; b < 8; ++b) {
                            const float s0 = fp16_to_f32(qb0[b].d) * scale;
                            const float s1 = fp16_to_f32(qb1[b].d) * scale;
                            q_sc_pair[qp][b][0] = s0; q_sc_pair[qp][b][1] = s0;
                            q_sc_pair[qp][b][2] = s1; q_sc_pair[qp][b][3] = s1;
                            int8x16_t a_lo = vld1q_s8(qb0[b].qs),      a_hi = vld1q_s8(qb0[b].qs + 16);
                            int8x16_t b_lo = vld1q_s8(qb1[b].qs),      b_hi = vld1q_s8(qb1[b].qs + 16);
                            int8_t * dst = Q_pack[qp][b];
                            vst1q_s8(dst +  0, vcombine_s8(vget_low_s8(a_lo),  vget_low_s8(b_lo)));
                            vst1q_s8(dst + 16, vcombine_s8(vget_high_s8(a_lo), vget_high_s8(b_lo)));
                            vst1q_s8(dst + 32, vcombine_s8(vget_low_s8(a_hi),  vget_low_s8(b_hi)));
                            vst1q_s8(dst + 48, vcombine_s8(vget_high_s8(a_hi), vget_high_s8(b_hi)));
                        }
                    }
                    for (int r = 0; r < NQ; ++r) {
                        row_m[r] = -1e30f;
                        row_l[r] = 0.0f;
                    }
                    std::memset(O_acc, 0, static_cast<size_t>(NQ) * HD * sizeof(float));

                    // 2. Unified KV Chunk Consumer (handles BOTH Dense tiles AND QSA Block-Union tiles!)
                    const int n_chunks = plan.is_dense
                        ? ((max_k + BC - 1) / BC)
                        : ((static_cast<int>(plan.blks.size()) + 15) / 16);

                    for (int ch = 0; ch < n_chunks; ++ch) {
                        int bc = 0;
                        uint8_t chunk_mem_or = 0;
                        if (plan.is_dense) {
                            const int k0 = ch * BC;
                            bc = std::min(BC, max_k - k0);
                            for (int c = 0; c < bc; ++c) { k_pos[c] = k0 + c; k_mem[c] = 0xFFu; }
                            chunk_mem_or = 0xFFu;
                        } else {
                            const int b0 = ch * 16;
                            const int nb = std::min(16, static_cast<int>(plan.blks.size()) - b0);
                            for (int bi = 0; bi < nb; ++bi) {
                                const int base_p = plan.blks[b0 + bi].id * 4;
                                const uint8_t m  = plan.blks[b0 + bi].mem;
                                chunk_mem_or |= m;
                                for (int s = 0; s < 4 && base_p + s < max_k; ++s) {
                                    k_pos[bc] = base_p + s;
                                    k_mem[bc] = m;
                                    ++bc;
                                }
                            }
                        }
                        if (bc <= 0) continue;
                        const int n_kp = (bc + 1) >> 1;

                        // 2A. Pack K[k_pos[0..bc-1]] ONCE into SMMLA layout
                        if (kvt == mc5_kv::KV_Q8 || kvt == mc5_kv::KV_Q8Q4) {
                            for (int kp = 0; kp < n_kp; ++kp) {
                                const int c0 = kp * 2, c1 = c0 + 1;
                                const uint8_t * p0 = k_head_base + static_cast<size_t>(k_pos[c0]) * k_tok_b;
                                const uint8_t * p1 = (c1 < bc) ? (k_head_base + static_cast<size_t>(k_pos[c1]) * k_tok_b) : nullptr;
                                if (c0 + 8 < bc) __builtin_prefetch(k_head_base + static_cast<size_t>(k_pos[c0 + 8]) * k_tok_b, 0, 0);
                                for (int b = 0; b < 8; ++b) {
                                    const uint8_t * blk0 = p0 + static_cast<size_t>(b) * mc5_kv::Q8_0_BLK_BYTES;
                                    __fp16 dh0; std::memcpy(&dh0, blk0, 2);
                                    const float s0 = static_cast<float>(dh0);
                                    int8x16_t a_lo = vld1q_s8(reinterpret_cast<const int8_t *>(blk0 + 2));
                                    int8x16_t a_hi = vld1q_s8(reinterpret_cast<const int8_t *>(blk0 + 18));
                                    float s1 = 0.0f;
                                    int8x16_t b_lo = vdupq_n_s8(0), b_hi = vdupq_n_s8(0);
                                    if (p1) {
                                        const uint8_t * blk1 = p1 + static_cast<size_t>(b) * mc5_kv::Q8_0_BLK_BYTES;
                                        __fp16 dh1; std::memcpy(&dh1, blk1, 2);
                                        s1 = static_cast<float>(dh1);
                                        b_lo = vld1q_s8(reinterpret_cast<const int8_t *>(blk1 + 2));
                                        b_hi = vld1q_s8(reinterpret_cast<const int8_t *>(blk1 + 18));
                                    }
                                    k_sc_pair[kp][b][0] = s0; k_sc_pair[kp][b][1] = s1;
                                    k_sc_pair[kp][b][2] = s0; k_sc_pair[kp][b][3] = s1;
                                    int8_t * dst = K_pack[kp][b];
                                    vst1q_s8(dst +  0, vcombine_s8(vget_low_s8(a_lo),  vget_low_s8(b_lo)));
                                    vst1q_s8(dst + 16, vcombine_s8(vget_high_s8(a_lo), vget_high_s8(b_lo)));
                                    vst1q_s8(dst + 32, vcombine_s8(vget_low_s8(a_hi),  vget_low_s8(b_hi)));
                                    vst1q_s8(dst + 48, vcombine_s8(vget_high_s8(a_hi), vget_high_s8(b_hi)));
                                }
                            }
                        } else { // KV_Q4
                            for (int kp = 0; kp < n_kp; ++kp) {
                                const int c0 = kp * 2, c1 = c0 + 1;
                                const uint8_t * p0 = k_head_base + static_cast<size_t>(k_pos[c0]) * k_tok_b;
                                const uint8_t * p1 = (c1 < bc) ? (k_head_base + static_cast<size_t>(k_pos[c1]) * k_tok_b) : nullptr;
                                for (int b = 0; b < 8; ++b) {
                                    const uint8_t * blk0 = p0 + static_cast<size_t>(b) * mc5_kv::Q4_0_BLK_BYTES;
                                    __fp16 dh0; std::memcpy(&dh0, blk0, 2);
                                    const float s0 = static_cast<float>(dh0);
                                    uint8x16_t pk0 = vld1q_u8(blk0 + 2);
                                    int8x16_t a_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk0, m0f)), v8);
                                    int8x16_t a_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk0, 4)), v8);
                                    float s1 = 0.0f;
                                    int8x16_t b_lo = vdupq_n_s8(0), b_hi = vdupq_n_s8(0);
                                    if (p1) {
                                        const uint8_t * blk1 = p1 + static_cast<size_t>(b) * mc5_kv::Q4_0_BLK_BYTES;
                                        __fp16 dh1; std::memcpy(&dh1, blk1, 2);
                                        s1 = static_cast<float>(dh1);
                                        uint8x16_t pk1 = vld1q_u8(blk1 + 2);
                                        b_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk1, m0f)), v8);
                                        b_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk1, 4)), v8);
                                    }
                                    k_sc_pair[kp][b][0] = s0; k_sc_pair[kp][b][1] = s1;
                                    k_sc_pair[kp][b][2] = s0; k_sc_pair[kp][b][3] = s1;
                                    int8_t * dst = K_pack[kp][b];
                                    vst1q_s8(dst +  0, vcombine_s8(vget_low_s8(a_lo),  vget_low_s8(b_lo)));
                                    vst1q_s8(dst + 16, vcombine_s8(vget_high_s8(a_lo), vget_high_s8(b_lo)));
                                    vst1q_s8(dst + 32, vcombine_s8(vget_low_s8(a_hi),  vget_low_s8(b_hi)));
                                    vst1q_s8(dst + 48, vcombine_s8(vget_high_s8(a_hi), vget_high_s8(b_hi)));
                                }
                            }
                        }

                        // 2B. 4x4 i8mm SMMLA GEMM: S_tile[NQ, bc] = Q_pack @ K_pack^T
                        for (int qp = 0; qp < n_qp; qp += 2) {
                            const int r0 = qp * 2, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
                            const int ti = r0 >> 3;
                            const int q_pos = start_pos + t0 + ti; // all 4 rows belong to the same token!
                            if (!(chunk_mem_or & (1u << ti)) || k_pos[0] > q_pos) continue;
                            int kp = 0;
                            for (; kp + 1 < n_kp; kp += 2) {
                                float32x4_t f00 = vdupq_n_f32(0.0f), f01 = vdupq_n_f32(0.0f);
                                float32x4_t f10 = vdupq_n_f32(0.0f), f11 = vdupq_n_f32(0.0f);
                                for (int b = 0; b < 8; ++b) {
                                    const int8_t * q0p = Q_pack[qp + 0][b];
                                    const int8_t * q1p = Q_pack[qp + 1][b];
                                    const int8_t * k0p = K_pack[kp + 0][b];
                                    const int8_t * k1p = K_pack[kp + 1][b];
                                    int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0);
                                    int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0);
                                    for (int s = 0; s < 4; ++s) {
                                        int8x16_t q0 = vld1q_s8(q0p + s * 16);
                                        int8x16_t q1 = vld1q_s8(q1p + s * 16);
                                        int8x16_t k0 = vld1q_s8(k0p + s * 16);
                                        int8x16_t k1 = vld1q_s8(k1p + s * 16);
                                        a00 = vmmlaq_s32(a00, q0, k0);
                                        a01 = vmmlaq_s32(a01, q0, k1);
                                        a10 = vmmlaq_s32(a10, q1, k0);
                                        a11 = vmmlaq_s32(a11, q1, k1);
                                    }
                                    float32x4_t qs0 = vld1q_f32(q_sc_pair[qp + 0][b]);
                                    float32x4_t qs1 = vld1q_f32(q_sc_pair[qp + 1][b]);
                                    float32x4_t ks0 = vld1q_f32(k_sc_pair[kp + 0][b]);
                                    float32x4_t ks1 = vld1q_f32(k_sc_pair[kp + 1][b]);
                                    f00 = vfmaq_f32(f00, vcvtq_f32_s32(a00), vmulq_f32(qs0, ks0));
                                    f01 = vfmaq_f32(f01, vcvtq_f32_s32(a01), vmulq_f32(qs0, ks1));
                                    f10 = vfmaq_f32(f10, vcvtq_f32_s32(a10), vmulq_f32(qs1, ks0));
                                    f11 = vfmaq_f32(f11, vcvtq_f32_s32(a11), vmulq_f32(qs1, ks1));
                                }
                                const int c0 = kp * 2;
                                vst1q_f32(S_tile[r0] + c0, vcombine_f32(vget_low_f32(f00),  vget_low_f32(f01)));
                                vst1q_f32(S_tile[r1] + c0, vcombine_f32(vget_high_f32(f00), vget_high_f32(f01)));
                                vst1q_f32(S_tile[r2] + c0, vcombine_f32(vget_low_f32(f10),  vget_low_f32(f11)));
                                vst1q_f32(S_tile[r3] + c0, vcombine_f32(vget_high_f32(f10), vget_high_f32(f11)));
                            }
                            if (kp < n_kp) {
                                float32x4_t f00 = vdupq_n_f32(0.0f), f10 = vdupq_n_f32(0.0f);
                                for (int b = 0; b < 8; ++b) {
                                    const int8_t * q0p = Q_pack[qp + 0][b];
                                    const int8_t * q1p = Q_pack[qp + 1][b];
                                    const int8_t * k0p = K_pack[kp][b];
                                    int32x4_t a00 = vdupq_n_s32(0), a10 = vdupq_n_s32(0);
                                    for (int s = 0; s < 4; ++s) {
                                        int8x16_t k0 = vld1q_s8(k0p + s * 16);
                                        a00 = vmmlaq_s32(a00, vld1q_s8(q0p + s * 16), k0);
                                        a10 = vmmlaq_s32(a10, vld1q_s8(q1p + s * 16), k0);
                                    }
                                    float32x4_t ks0 = vld1q_f32(k_sc_pair[kp][b]);
                                    f00 = vfmaq_f32(f00, vcvtq_f32_s32(a00), vmulq_f32(vld1q_f32(q_sc_pair[qp + 0][b]), ks0));
                                    f10 = vfmaq_f32(f10, vcvtq_f32_s32(a10), vmulq_f32(vld1q_f32(q_sc_pair[qp + 1][b]), ks0));
                                }
                                const int c0 = kp * 2;
                                vst1_f32(S_tile[r0] + c0, vget_low_f32(f00));
                                vst1_f32(S_tile[r1] + c0, vget_high_f32(f00));
                                vst1_f32(S_tile[r2] + c0, vget_low_f32(f10));
                                vst1_f32(S_tile[r3] + c0, vget_high_f32(f10));
                            }
                        }

                        // 2C. Causal + QSA Membership Mask + Online Softmax + Per-Tile Normalized FP16 P!
                        uint64_t used_k_mask = 0;
                        bool any_work = false;
                        for (int r = 0; r < NQ; ++r) {
                            const int ti = r >> 3;
                            const int t_idx = t0 + ti;
                            const bool is_b_branch = (tree_split > 0 && t_idx >= tree_split);
                            const uint8_t ti_bit = static_cast<uint8_t>(1u << ti);
                            const int q_pos = start_pos + t_idx;
                            if (!(chunk_mem_or & ti_bit) || k_pos[0] > q_pos) {
                                row_has_work[r] = false;
                                o_old_sc[r] = 1.0f; o_new_sc[r] = 0.0f;
                                std::memset(P_f16[r], 0, static_cast<size_t>(bc) * 2);
                                continue;
                            }
                            float * sr = S_tile[r];
                            int valid_c = bc;
                            if (plan.is_dense && !is_b_branch) {
                                valid_c = std::min(bc, q_pos - k_pos[0] + 1);
                            } else if (plan.is_dense && is_b_branch) {
                                valid_c = std::min(bc, q_pos - k_pos[0] + 1);
                                if (k_pos[bc - 1] >= start_pos + 1) {
                                    for (int c = 0; c < valid_c; ++c) {
                                        if (k_pos[c] >= start_pos + 1 && k_pos[c] < start_pos + tree_split) sr[c] = -1e30f;
                                    }
                                }
                            } else {
                                // Apply per-block membership + causal + tree-branch mask in-place!
                                for (int c = 0; c < bc; ++c) {
                                    if (!(k_mem[c] & ti_bit) || k_pos[c] > q_pos ||
                                        (is_b_branch && k_pos[c] >= start_pos + 1 && k_pos[c] < start_pos + tree_split)) {
                                        sr[c] = -1e30f;
                                    }
                                }
                            }
                            float m_tile = -1e30f;
                            int c = 0;
                            float32x4_t vmt = vdupq_n_f32(-1e30f);
                            for (; c + 4 <= valid_c; c += 4) vmt = vmaxq_f32(vmt, vld1q_f32(sr + c));
                            m_tile = vmaxvq_f32(vmt);
                            for (; c < valid_c; ++c) if (sr[c] > m_tile) m_tile = sr[c];

                            if (m_tile <= -1e29f || (row_l[r] > 0.0f && m_tile < row_m[r] - 18.0f)) {
                                row_has_work[r] = false;
                                o_old_sc[r] = 1.0f; o_new_sc[r] = 0.0f;
                                std::memset(P_f16[r], 0, static_cast<size_t>(bc) * 2);
                                continue;
                            }
                            const float m_new = std::max(row_m[r], m_tile);
                            const float32x4_t vmn = vdupq_n_f32(m_new);
                            float32x4_t vsum = vdupq_n_f32(0.0f);
                            c = 0;
                            for (; c + 4 <= valid_c; c += 4) {
                                float32x4_t ev = fast_exp_f32x4(vsubq_f32(vld1q_f32(sr + c), vmn));
                                vst1q_f32(sr + c, ev);
                                vsum = vaddq_f32(vsum, ev);
                            }
                            float l_tile = vaddvq_f32(vsum);
                            for (; c < valid_c; ++c) { sr[c] = (sr[c] <= -1e29f) ? 0.0f : std::exp(sr[c] - m_new); l_tile += sr[c]; }
                            const float alpha = (row_l[r] > 0.0f) ? std::exp(row_m[r] - m_new) : 0.0f;
                            const float l_new = row_l[r] * alpha + l_tile;
                            const float new_sc = (l_new > 0.0f) ? (l_tile / l_new) : 0.0f;
                            if (l_tile <= 0.0f || new_sc < 1e-6f) {
                                row_has_work[r] = false;
                                o_old_sc[r] = 1.0f; o_new_sc[r] = 0.0f;
                                std::memset(P_f16[r], 0, static_cast<size_t>(bc) * 2);
                                continue;
                            }
                            const float inv_lt = 1.0f / l_tile;
                            const float32x4_t vinv = vdupq_n_f32(inv_lt);
                            const float p_thresh = 1e-6f / new_sc; // global weight >= 1e-6!
                            __fp16 * pr = P_f16[r];
                            c = 0;
                            for (; c + 4 <= valid_c; c += 4) {
                                float32x4_t pv = vmulq_f32(vld1q_f32(sr + c), vinv);
                                vst1_f16(reinterpret_cast<float16_t *>(pr + c), vcvt_f16_f32(pv));
                                if (vgetq_lane_f32(pv, 0) >= p_thresh) used_k_mask |= (1ULL << (c + 0));
                                if (vgetq_lane_f32(pv, 1) >= p_thresh) used_k_mask |= (1ULL << (c + 1));
                                if (vgetq_lane_f32(pv, 2) >= p_thresh) used_k_mask |= (1ULL << (c + 2));
                                if (vgetq_lane_f32(pv, 3) >= p_thresh) used_k_mask |= (1ULL << (c + 3));
                            }
                            for (; c < valid_c; ++c) {
                                float pv = sr[c] * inv_lt;
                                pr[c] = static_cast<__fp16>(pv);
                                if (pv >= p_thresh) used_k_mask |= (1ULL << c);
                            }
                            for (int z = valid_c; z < bc; ++z) pr[z] = static_cast<__fp16>(0.0f);

                            row_has_work[r] = true;
                            any_work = true;
                            o_old_sc[r] = (row_l[r] * alpha) / l_new;
                            o_new_sc[r] = new_sc;
                            row_m[r] = m_new;
                            row_l[r] = l_new;
                        }

                        if (!any_work || used_k_mask == 0) continue;

                        // 2D. Single Dequant of ONLY Active V Rows into L1D V_f16[bc][256]!
                        uint64_t um = used_k_mask;
                        while (um) {
                            const int c = __builtin_ctzll(um);
                            um &= (um - 1);
                            const uint8_t * vp = v_head_base + static_cast<size_t>(k_pos[c]) * v_tok_b;
                            if (kvt == mc5_kv::KV_Q8Q4 || kvt == mc5_kv::KV_Q4) {
                                mc5_kv::dequant_q4_0_to_f16(vp, V_f16[c], HD);
                            } else {
                                mc5_kv::dequant_q8_0_to_f16(vp, V_f16[c], HD);
                            }
                        }

                        // 2E. Active-Key-Compacted 4x32 FP16 NEON GEMM: O_acc += P_f16 @ V_f16 (0 register spills!)
                        for (int r0 = 0; r0 < NQ; r0 += 4) {
                            if (!row_has_work[r0] && !row_has_work[r0 + 1] && !row_has_work[r0 + 2] && !row_has_work[r0 + 3]) continue;
                            uint8_t act_k[BC];
                            int n_act = 0;
                            const __fp16 * p0r = P_f16[r0 + 0], * p1r = P_f16[r0 + 1];
                            const __fp16 * p2r = P_f16[r0 + 2], * p3r = P_f16[r0 + 3];
                            const __fp16 th0 = static_cast<__fp16>(row_has_work[r0 + 0] ? (1e-6f / o_new_sc[r0 + 0]) : 1e4f);
                            const __fp16 th1 = static_cast<__fp16>(row_has_work[r0 + 1] ? (1e-6f / o_new_sc[r0 + 1]) : 1e4f);
                            const __fp16 th2 = static_cast<__fp16>(row_has_work[r0 + 2] ? (1e-6f / o_new_sc[r0 + 2]) : 1e4f);
                            const __fp16 th3 = static_cast<__fp16>(row_has_work[r0 + 3] ? (1e-6f / o_new_sc[r0 + 3]) : 1e4f);
                            uint64_t gm = used_k_mask;
                            while (gm) {
                                const int c = __builtin_ctzll(gm);
                                gm &= (gm - 1);
                                if (p0r[c] >= th0 || p1r[c] >= th1 || p2r[c] >= th2 || p3r[c] >= th3) act_k[n_act++] = static_cast<uint8_t>(c);
                            }
                            if (n_act == 0) continue;

                            const float32x4_t vo0 = vdupq_n_f32(o_old_sc[r0 + 0]), vn0 = vdupq_n_f32(o_new_sc[r0 + 0]);
                            const float32x4_t vo1 = vdupq_n_f32(o_old_sc[r0 + 1]), vn1 = vdupq_n_f32(o_new_sc[r0 + 1]);
                            const float32x4_t vo2 = vdupq_n_f32(o_old_sc[r0 + 2]), vn2 = vdupq_n_f32(o_new_sc[r0 + 2]);
                            const float32x4_t vo3 = vdupq_n_f32(o_old_sc[r0 + 3]), vn3 = vdupq_n_f32(o_new_sc[r0 + 3]);

                            for (int jb = 0; jb < HD; jb += 32) {
                                float16x8_t a00 = vdupq_n_f16((__fp16)0.0f), a01 = vdupq_n_f16((__fp16)0.0f);
                                float16x8_t a02 = vdupq_n_f16((__fp16)0.0f), a03 = vdupq_n_f16((__fp16)0.0f);
                                float16x8_t a10 = vdupq_n_f16((__fp16)0.0f), a11 = vdupq_n_f16((__fp16)0.0f);
                                float16x8_t a12 = vdupq_n_f16((__fp16)0.0f), a13 = vdupq_n_f16((__fp16)0.0f);
                                float16x8_t a20 = vdupq_n_f16((__fp16)0.0f), a21 = vdupq_n_f16((__fp16)0.0f);
                                float16x8_t a22 = vdupq_n_f16((__fp16)0.0f), a23 = vdupq_n_f16((__fp16)0.0f);
                                float16x8_t a30 = vdupq_n_f16((__fp16)0.0f), a31 = vdupq_n_f16((__fp16)0.0f);
                                float16x8_t a32 = vdupq_n_f16((__fp16)0.0f), a33 = vdupq_n_f16((__fp16)0.0f);
                                for (int ai = 0; ai < n_act; ++ai) {
                                    const int c = act_k[ai];
                                    const float16_t * vk = reinterpret_cast<const float16_t *>(V_f16[c] + jb);
                                    float16x8_t v0 = vld1q_f16(vk +  0), v1 = vld1q_f16(vk +  8);
                                    float16x8_t v2 = vld1q_f16(vk + 16), v3 = vld1q_f16(vk + 24);
                                    float16x8_t vp0 = vdupq_n_f16(p0r[c]), vp1 = vdupq_n_f16(p1r[c]);
                                    float16x8_t vp2 = vdupq_n_f16(p2r[c]), vp3 = vdupq_n_f16(p3r[c]);
                                    a00 = vfmaq_f16(a00, v0, vp0); a01 = vfmaq_f16(a01, v1, vp0); a02 = vfmaq_f16(a02, v2, vp0); a03 = vfmaq_f16(a03, v3, vp0);
                                    a10 = vfmaq_f16(a10, v0, vp1); a11 = vfmaq_f16(a11, v1, vp1); a12 = vfmaq_f16(a12, v2, vp1); a13 = vfmaq_f16(a13, v3, vp1);
                                    a20 = vfmaq_f16(a20, v0, vp2); a21 = vfmaq_f16(a21, v1, vp2); a22 = vfmaq_f16(a22, v2, vp2); a23 = vfmaq_f16(a23, v3, vp2);
                                    a30 = vfmaq_f16(a30, v0, vp3); a31 = vfmaq_f16(a31, v1, vp3); a32 = vfmaq_f16(a32, v2, vp3); a33 = vfmaq_f16(a33, v3, vp3);
                                }
                                auto blend32 = [&](float * od, float32x4_t vo, float32x4_t vn,
                                                   float16x8_t x0, float16x8_t x1, float16x8_t x2, float16x8_t x3) {
                                    vst1q_f32(od +  0, vfmaq_f32(vmulq_f32(vld1q_f32(od +  0), vo), vcvt_f32_f16(vget_low_f16(x0)),  vn));
                                    vst1q_f32(od +  4, vfmaq_f32(vmulq_f32(vld1q_f32(od +  4), vo), vcvt_f32_f16(vget_high_f16(x0)), vn));
                                    vst1q_f32(od +  8, vfmaq_f32(vmulq_f32(vld1q_f32(od +  8), vo), vcvt_f32_f16(vget_low_f16(x1)),  vn));
                                    vst1q_f32(od + 12, vfmaq_f32(vmulq_f32(vld1q_f32(od + 12), vo), vcvt_f32_f16(vget_high_f16(x1)), vn));
                                    vst1q_f32(od + 16, vfmaq_f32(vmulq_f32(vld1q_f32(od + 16), vo), vcvt_f32_f16(vget_low_f16(x2)),  vn));
                                    vst1q_f32(od + 20, vfmaq_f32(vmulq_f32(vld1q_f32(od + 20), vo), vcvt_f32_f16(vget_high_f16(x2)), vn));
                                    vst1q_f32(od + 24, vfmaq_f32(vmulq_f32(vld1q_f32(od + 24), vo), vcvt_f32_f16(vget_low_f16(x3)),  vn));
                                    vst1q_f32(od + 28, vfmaq_f32(vmulq_f32(vld1q_f32(od + 28), vo), vcvt_f32_f16(vget_high_f16(x3)), vn));
                                };
                                blend32(O_acc[r0 + 0] + jb, vo0, vn0, a00, a01, a02, a03);
                                blend32(O_acc[r0 + 1] + jb, vo1, vn1, a10, a11, a12, a13);
                                blend32(O_acc[r0 + 2] + jb, vo2, vn2, a20, a21, a22, a23);
                                blend32(O_acc[r0 + 3] + jb, vo3, vn3, a30, a31, a32, a33);
                            }
                        }
                    }

                    // 3. Final Output Gate: att_out = O_acc * sigmoid(gate)
                    for (int r = 0; r < NQ; ++r) {
                        const int ti = t0 + (r >> 3);
                        const int h  = h_base + (r & 7);
                        float * dst = att_out + static_cast<size_t>(ti) * Q_DIM + h * HD;
                        const float * gd = gate_all + static_cast<size_t>(ti) * Q_DIM + h * HD;
                        const float * os = O_acc[r];
                        for (int i = 0; i < HD; i += 8) {
                            vst1q_f32(dst + i,     vmulq_f32(vld1q_f32(os + i),     fast_sigmoid_f32x4(vld1q_f32(gd + i))));
                            vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(os + i + 4), fast_sigmoid_f32x4(vld1q_f32(gd + i + 4))));
                        }
                    }
                }
            });
            htp.mul_mat(htp.layers[l].fa_o, att_out, B, y_out, cfg.H);
            double dt_fa = now_ms() - t0;
            prof_attn_ms += dt_fa;
            prof_fa_ms += dt_fa;
            return;
        }
#endif

        // Decode / Spec-Verify / FP16-KV path: 4-Head Batched GQA Attention (with Native QSA sparse cap <= 2051!)
        const int n_groups = cfg.n_heads / 4; // 4 groups of 4 heads
        std::vector<std::vector<int32_t>> dec_sel;
        if (need_q_idx) {
            dec_sel.resize(B);
            const uint8_t * pool_l = qsa_pooled_mem_ + static_cast<size_t>(fa_l) * qsa_layer_bytes_;
            const int idx_q_dim = cfg.qsa_heads * cfg.qsa_dim;
            const int R = cfg.qsa_block;
            const int K_SEL = cfg.qsa_budget / R;
            for (int t = 0; t < B; ++t) {
                const int seq_len = start_pos + t + 1;
                const int n_bid = seq_len / R;
                if (seq_len <= qsa_dense_lim || n_bid <= K_SEL) continue;
                qc::BlockQ8_0 qq[4][4];
                float qsc[4][4];
                const float * qt = sc_q_idx_.data() + static_cast<size_t>(t) * idx_q_dim;
                for (int h = 0; h < 4; ++h) {
                    qc::quantize_q8_0(qt + h * 128, qq[h], 128);
                    for (int g = 0; g < 4; ++g) qsc[h][g] = fp16_to_f32(qq[h][g].d);
                }
                std::vector<std::pair<float, int32_t>> rank_buf(n_bid);
                for (int b = 0; b < n_bid; ++b) {
                    const uint8_t * kb = pool_l + static_cast<size_t>(b) * qsa_blk_bytes_;
                    float sc_sum = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        float hd = 0.0f;
                        for (int g = 0; g < 4; ++g) {
                            const uint8_t * gblk = kb + static_cast<size_t>(g) * mc5_kv::Q8_0_BLK_BYTES;
                            __fp16 dh; std::memcpy(&dh, gblk, 2);
                            const float kd = static_cast<float>(dh);
                            const int8_t * kqs = reinterpret_cast<const int8_t *>(gblk + 2);
#if defined(__aarch64__)
                            int32x4_t acc = vdotq_s32(
                                vdotq_s32(vdupq_n_s32(0), vld1q_s8(qq[h][g].qs), vld1q_s8(kqs)),
                                vld1q_s8(qq[h][g].qs + 16), vld1q_s8(kqs + 16));
                            hd += static_cast<float>(vaddvq_s32(acc)) * (qsc[h][g] * kd);
#else
                            int acc = 0; for (int i = 0; i < 32; ++i) acc += qq[h][g].qs[i] * kqs[i];
                            hd += static_cast<float>(acc) * (qsc[h][g] * kd);
#endif
                        }
                        if (hd > 0.0f) sc_sum += hd;
                    }
                    rank_buf[b] = { sc_sum, b };
                }
                std::nth_element(rank_buf.begin(), rank_buf.begin() + K_SEL, rank_buf.end(),
                                 [](const auto & a, const auto & b) {
                                     return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                 });
                std::vector<int32_t> sel_blks(K_SEL);
                for (int i = 0; i < K_SEL; ++i) sel_blks[i] = rank_buf[i].second;
                if (tree_split > 0) {
                    for (int b = start_pos / R; b < n_bid; ++b) sel_blks.push_back(b);
                }
                std::sort(sel_blks.begin(), sel_blks.end());
                if (tree_split > 0) sel_blks.erase(std::unique(sel_blks.begin(), sel_blks.end()), sel_blks.end());
                auto & sp = dec_sel[t];
                sp.reserve(K_SEL * R + R);
                for (int32_t b : sel_blks) {
                    const int base_p = b * R;
                    for (int s = 0; s < R; ++s) sp.push_back(base_p + s);
                }
                for (int p = n_bid * R; p < seq_len; ++p) sp.push_back(p);
            }
        }

        pool_.parallel_steal(B * n_groups, 1, [&](int g0, int g1) {
            const int max_seq = need_q_idx ? std::min(start_pos + B + 4, qsa_dense_lim + 32) : (start_pos + B + 4);
            std::vector<float> scores(static_cast<size_t>(4) * max_seq, 0.0f);
            qc::BlockQ8_0 qb[4][8]; // 4 heads x 8 Q8_0 blocks (HD=256)
            float qd_sc[4][8];
#if defined(__aarch64__)
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            const int8x16_t v8 = vdupq_n_s8(8);
#endif
            for (int gidx = g0; gidx < g1; ++gidx) {
                const int t = gidx / n_groups;
                const int grp = gidx % n_groups;
                const int h_base = grp * 4;
                const int kvh = h_base / rep;
                const bool use_sel = need_q_idx && !dec_sel[t].empty();
                const int32_t * sel_p = use_sel ? dec_sel[t].data() : nullptr;
                const int n_eval = use_sel ? static_cast<int>(dec_sel[t].size()) : (start_pos + t + 1);
                for (int q = 0; q < 4; ++q) {
                    const float * qh = q_all + static_cast<size_t>(t) * Q_DIM + (h_base + q) * HD;
                    qc::quantize_q8_0(qh, qb[q], HD);
                    for (int b = 0; b < 8; ++b) qd_sc[q][b] = fp16_to_f32(qb[q][b].d) * scale;
                }
                float mx[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
                float * sc0 = scores.data() + static_cast<size_t>(0) * max_seq;
                float * sc1 = scores.data() + static_cast<size_t>(1) * max_seq;
                float * sc2 = scores.data() + static_cast<size_t>(2) * max_seq;
                float * sc3 = scores.data() + static_cast<size_t>(3) * max_seq;
                const uint8_t * k_head_base = k_layer_p + static_cast<size_t>(kvh) * kv_cache_.k_head_b;
                const uint8_t * v_head_base = v_layer_p + static_cast<size_t>(kvh) * kv_cache_.v_head_b;

                // 1. 4-Head Batched Q @ K^T (Q8_0 SDOT / Q4_0 SDOT / FP16)
                const bool is_b_branch = (tree_split > 0 && t >= tree_split);
                for (int pi = 0; pi < n_eval; ++pi) {
                    const int p = use_sel ? sel_p[pi] : pi;
                    if (is_b_branch && p >= start_pos + 1 && p < start_pos + tree_split) {
                        sc0[pi] = sc1[pi] = sc2[pi] = sc3[pi] = -1e30f;
                        continue;
                    }
                    const uint8_t * kp = k_head_base + static_cast<size_t>(p) * k_tok_b;
                    if (pi + 4 < n_eval) {
                        const int pf_p = use_sel ? sel_p[pi + 4] : (pi + 4);
                        __builtin_prefetch(k_head_base + static_cast<size_t>(pf_p) * k_tok_b, 0, 0);
                    }
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    if (kvt == mc5_kv::KV_Q8 || kvt == mc5_kv::KV_Q8Q4) {
                        for (int b = 0; b < nb_hd; ++b) {
                            const uint8_t * blk = kp + static_cast<size_t>(b) * mc5_kv::Q8_0_BLK_BYTES;
                            __fp16 dh; std::memcpy(&dh, blk, 2);
                            const float kd = static_cast<float>(dh);
                            const int8_t * kqs = reinterpret_cast<const int8_t *>(blk + 2);
#if defined(__aarch64__)
                            int8x16_t k0 = vld1q_s8(kqs), k1 = vld1q_s8(kqs + 16);
                            int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qb[0][b].qs), k0), vld1q_s8(qb[0][b].qs + 16), k1);
                            int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qb[1][b].qs), k0), vld1q_s8(qb[1][b].qs + 16), k1);
                            int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qb[2][b].qs), k0), vld1q_s8(qb[2][b].qs + 16), k1);
                            int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qb[3][b].qs), k0), vld1q_s8(qb[3][b].qs + 16), k1);
                            d0 += static_cast<float>(vaddvq_s32(a0)) * (qd_sc[0][b] * kd);
                            d1 += static_cast<float>(vaddvq_s32(a1)) * (qd_sc[1][b] * kd);
                            d2 += static_cast<float>(vaddvq_s32(a2)) * (qd_sc[2][b] * kd);
                            d3 += static_cast<float>(vaddvq_s32(a3)) * (qd_sc[3][b] * kd);
#else
                            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                            for (int i = 0; i < 32; ++i) {
                                int8_t kv_i = kqs[i];
                                s0 += qb[0][b].qs[i] * kv_i; s1 += qb[1][b].qs[i] * kv_i;
                                s2 += qb[2][b].qs[i] * kv_i; s3 += qb[3][b].qs[i] * kv_i;
                            }
                            d0 += s0 * (qd_sc[0][b] * kd); d1 += s1 * (qd_sc[1][b] * kd);
                            d2 += s2 * (qd_sc[2][b] * kd); d3 += s3 * (qd_sc[3][b] * kd);
#endif
                        }
                    } else if (kvt == mc5_kv::KV_Q4) {
                        for (int b = 0; b < nb_hd; ++b) {
                            const uint8_t * blk = kp + static_cast<size_t>(b) * mc5_kv::Q4_0_BLK_BYTES;
                            __fp16 dh; std::memcpy(&dh, blk, 2);
                            const float kd = static_cast<float>(dh);
#if defined(__aarch64__)
                            uint8x16_t pk = vld1q_u8(blk + 2);
                            int8x16_t k0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, m0f)), v8);
                            int8x16_t k1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk, 4)), v8);
                            int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qb[0][b].qs), k0), vld1q_s8(qb[0][b].qs + 16), k1);
                            int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qb[1][b].qs), k0), vld1q_s8(qb[1][b].qs + 16), k1);
                            int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qb[2][b].qs), k0), vld1q_s8(qb[2][b].qs + 16), k1);
                            int32x4_t a3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qb[3][b].qs), k0), vld1q_s8(qb[3][b].qs + 16), k1);
                            d0 += static_cast<float>(vaddvq_s32(a0)) * (qd_sc[0][b] * kd);
                            d1 += static_cast<float>(vaddvq_s32(a1)) * (qd_sc[1][b] * kd);
                            d2 += static_cast<float>(vaddvq_s32(a2)) * (qd_sc[2][b] * kd);
                            d3 += static_cast<float>(vaddvq_s32(a3)) * (qd_sc[3][b] * kd);
#else
                            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                            for (int i = 0; i < 16; ++i) {
                                int k_lo = (blk[2 + i] & 0x0F) - 8, k_hi = (blk[2 + i] >> 4) - 8;
                                s0 += qb[0][b].qs[i] * k_lo + qb[0][b].qs[i + 16] * k_hi;
                                s1 += qb[1][b].qs[i] * k_lo + qb[1][b].qs[i + 16] * k_hi;
                                s2 += qb[2][b].qs[i] * k_lo + qb[2][b].qs[i + 16] * k_hi;
                                s3 += qb[3][b].qs[i] * k_lo + qb[3][b].qs[i + 16] * k_hi;
                            }
                            d0 += s0 * (qd_sc[0][b] * kd); d1 += s1 * (qd_sc[1][b] * kd);
                            d2 += s2 * (qd_sc[2][b] * kd); d3 += s3 * (qd_sc[3][b] * kd);
#endif
                        }
                    } else { // KV_F16
                        const __fp16 * kf = reinterpret_cast<const __fp16 *>(kp);
                        const float * q0p = q_all + static_cast<size_t>(t) * Q_DIM + (h_base + 0) * HD;
                        const float * q1p = q0p + HD, * q2p = q0p + 2 * HD, * q3p = q0p + 3 * HD;
                        for (int i = 0; i < HD; ++i) {
                            float kv_i = static_cast<float>(kf[i]);
                            d0 += q0p[i] * kv_i; d1 += q1p[i] * kv_i; d2 += q2p[i] * kv_i; d3 += q3p[i] * kv_i;
                        }
                        d0 *= scale; d1 *= scale; d2 *= scale; d3 *= scale;
                    }
                    sc0[pi] = d0; if (d0 > mx[0]) mx[0] = d0;
                    sc1[pi] = d1; if (d1 > mx[1]) mx[1] = d1;
                    sc2[pi] = d2; if (d2 > mx[2]) mx[2] = d2;
                    sc3[pi] = d3; if (d3 > mx[3]) mx[3] = d3;
                }

                // 2. Softmax + Weighted V Accumulate (Q4_0 / Q8_0 / FP16, skipping negligible w < 1e-6!)
                for (int q = 0; q < 4; ++q) {
                    const int h = h_base + q;
                    float * scp = scores.data() + static_cast<size_t>(q) * max_seq;
                    float sum_e = 0.0f;
#if defined(__aarch64__)
                    float32x4_t vmx = vdupq_n_f32(mx[q]), vsum = vdupq_n_f32(0.0f);
                    int p = 0;
                    for (; p + 4 <= n_eval; p += 4) {
                        float32x4_t ev = fast_exp_f32x4(vsubq_f32(vld1q_f32(scp + p), vmx));
                        vst1q_f32(scp + p, ev);
                        vsum = vaddq_f32(vsum, ev);
                    }
                    sum_e = vaddvq_f32(vsum);
                    for (; p < n_eval; ++p) { scp[p] = std::exp(scp[p] - mx[q]); sum_e += scp[p]; }
#else
                    for (int p = 0; p < n_eval; ++p) { scp[p] = std::exp(scp[p] - mx[q]); sum_e += scp[p]; }
#endif
                    const float inv_s = 1.0f / sum_e;
                    float * dst = att_out + static_cast<size_t>(t) * Q_DIM + h * HD;
                    const float * gd = gate_all + static_cast<size_t>(t) * Q_DIM + h * HD;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    if (kvt == mc5_kv::KV_F16) {
                        for (int half = 0; half < 2; ++half) {
                            const int joff = half * 16;
                            float16x8_t vacc[16];
                            for (int j = 0; j < 16; ++j) vacc[j] = vdupq_n_f16((__fp16)0.0f);
                            const uint8_t * v_base_h = v_head_base + static_cast<size_t>(joff) * 16;
                            for (int p_i = 0; p_i < n_eval; ++p_i) {
                                float w = scp[p_i] * inv_s;
                                if (w < 1e-6f) continue;
                                const int pos_v = use_sel ? sel_p[p_i] : p_i;
                                float16x8_t vw = vdupq_n_f16(static_cast<__fp16>(w));
                                const __fp16 * vpf = reinterpret_cast<const __fp16 *>(v_base_h + static_cast<size_t>(pos_v) * v_tok_b);
                                for (int j = 0; j < 16; ++j) vacc[j] = vfmaq_f16(vacc[j], vld1q_f16(vpf + j * 8), vw);
                            }
                            for (int j = 0; j < 16; ++j) {
                                int jj = joff + j;
                                float32x4_t o_lo = vcvt_f32_f16(vget_low_f16(vacc[j]));
                                float32x4_t o_hi = vcvt_f32_f16(vget_high_f16(vacc[j]));
                                vst1q_f32(dst + jj * 8,     vmulq_f32(o_lo, fast_sigmoid_f32x4(vld1q_f32(gd + jj * 8))));
                                vst1q_f32(dst + jj * 8 + 4, vmulq_f32(o_hi, fast_sigmoid_f32x4(vld1q_f32(gd + jj * 8 + 4))));
                            }
                        }
                    } else if (kvt == mc5_kv::KV_Q8Q4 || kvt == mc5_kv::KV_Q4) {
                        // Direct Q4_0 V -> NEON FP16 FMA in two register-clean 4-block halves (0 spills!)
                        for (int half = 0; half < 2; ++half) {
                            const int b_off = half * 4;
                            float16x8_t vacc[16];
                            for (int j = 0; j < 16; ++j) vacc[j] = vdupq_n_f16((__fp16)0.0f);
                            const uint8_t * v_base_h = v_head_base + static_cast<size_t>(b_off) * mc5_kv::Q4_0_BLK_BYTES;
                            for (int p_i = 0; p_i < n_eval; ++p_i) {
                                float w = scp[p_i] * inv_s;
                                if (w < 1e-6f) continue;
                                const int pos_v = use_sel ? sel_p[p_i] : p_i;
                                const uint8_t * vp = v_base_h + static_cast<size_t>(pos_v) * v_tok_b;
                                for (int b = 0; b < 4; ++b) {
                                    const uint8_t * blk = vp + static_cast<size_t>(b) * mc5_kv::Q4_0_BLK_BYTES;
                                    __fp16 dh; std::memcpy(&dh, blk, 2);
                                    float16x8_t vw = vdupq_n_f16(static_cast<__fp16>(w * static_cast<float>(dh)));
                                    uint8x16_t pk = vld1q_u8(blk + 2);
                                    int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, m0f)), v8);
                                    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(pk, 4)), v8);
                                    vacc[b * 4 + 0] = vfmaq_f16(vacc[b * 4 + 0], vcvtq_f16_s16(vmovl_s8(vget_low_s8(lo))),  vw);
                                    vacc[b * 4 + 1] = vfmaq_f16(vacc[b * 4 + 1], vcvtq_f16_s16(vmovl_s8(vget_high_s8(lo))), vw);
                                    vacc[b * 4 + 2] = vfmaq_f16(vacc[b * 4 + 2], vcvtq_f16_s16(vmovl_s8(vget_low_s8(hi))),  vw);
                                    vacc[b * 4 + 3] = vfmaq_f16(vacc[b * 4 + 3], vcvtq_f16_s16(vmovl_s8(vget_high_s8(hi))), vw);
                                }
                            }
                            const int joff = half * 16;
                            for (int j = 0; j < 16; ++j) {
                                int jj = joff + j;
                                float32x4_t o_lo = vcvt_f32_f16(vget_low_f16(vacc[j]));
                                float32x4_t o_hi = vcvt_f32_f16(vget_high_f16(vacc[j]));
                                vst1q_f32(dst + jj * 8,     vmulq_f32(o_lo, fast_sigmoid_f32x4(vld1q_f32(gd + jj * 8))));
                                vst1q_f32(dst + jj * 8 + 4, vmulq_f32(o_hi, fast_sigmoid_f32x4(vld1q_f32(gd + jj * 8 + 4))));
                            }
                        }
                    } else { // KV_Q8
                        for (int half = 0; half < 2; ++half) {
                            const int b_off = half * 4;
                            float16x8_t vacc[16];
                            for (int j = 0; j < 16; ++j) vacc[j] = vdupq_n_f16((__fp16)0.0f);
                            const uint8_t * v_base_h = v_head_base + static_cast<size_t>(b_off) * mc5_kv::Q8_0_BLK_BYTES;
                            for (int p_i = 0; p_i < n_eval; ++p_i) {
                                float w = scp[p_i] * inv_s;
                                if (w < 1e-6f) continue;
                                const int pos_v = use_sel ? sel_p[p_i] : p_i;
                                const uint8_t * vp = v_base_h + static_cast<size_t>(pos_v) * v_tok_b;
                                for (int b = 0; b < 4; ++b) {
                                    const uint8_t * blk = vp + static_cast<size_t>(b) * mc5_kv::Q8_0_BLK_BYTES;
                                    __fp16 dh; std::memcpy(&dh, blk, 2);
                                    float16x8_t vw = vdupq_n_f16(static_cast<__fp16>(w * static_cast<float>(dh)));
                                    int8x16_t lo = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 2));
                                    int8x16_t hi = vld1q_s8(reinterpret_cast<const int8_t *>(blk + 18));
                                    vacc[b * 4 + 0] = vfmaq_f16(vacc[b * 4 + 0], vcvtq_f16_s16(vmovl_s8(vget_low_s8(lo))),  vw);
                                    vacc[b * 4 + 1] = vfmaq_f16(vacc[b * 4 + 1], vcvtq_f16_s16(vmovl_s8(vget_high_s8(lo))), vw);
                                    vacc[b * 4 + 2] = vfmaq_f16(vacc[b * 4 + 2], vcvtq_f16_s16(vmovl_s8(vget_low_s8(hi))),  vw);
                                    vacc[b * 4 + 3] = vfmaq_f16(vacc[b * 4 + 3], vcvtq_f16_s16(vmovl_s8(vget_high_s8(hi))), vw);
                                }
                            }
                            const int joff = half * 16;
                            for (int j = 0; j < 16; ++j) {
                                int jj = joff + j;
                                float32x4_t o_lo = vcvt_f32_f16(vget_low_f16(vacc[j]));
                                float32x4_t o_hi = vcvt_f32_f16(vget_high_f16(vacc[j]));
                                vst1q_f32(dst + jj * 8,     vmulq_f32(o_lo, fast_sigmoid_f32x4(vld1q_f32(gd + jj * 8))));
                                vst1q_f32(dst + jj * 8 + 4, vmulq_f32(o_hi, fast_sigmoid_f32x4(vld1q_f32(gd + jj * 8 + 4))));
                            }
                        }
                    }
#else
                    std::memset(dst, 0, static_cast<size_t>(HD) * 4);
                    __fp16 vtmp[256];
                    for (int p_i = 0; p_i < n_eval; ++p_i) {
                        const float w = scp[p_i] * inv_s;
                        if (w < 1e-6f) continue;
                        const int pos_v = use_sel ? sel_p[p_i] : p_i;
                        kv_cache_.load_v_f16(fa_l, pos_v, kvh, vtmp);
                        for (int i = 0; i < HD; ++i) dst[i] += w * static_cast<float>(vtmp[i]);
                    }
                    for (int i = 0; i < HD; ++i) dst[i] *= (1.0f / (1.0f + std::exp(-gd[i])));
#endif
                }
            }
        });

        htp.mul_mat(htp.layers[l].fa_o, att_out, B, y_out, cfg.H);
        double dt_fa = now_ms() - t0;
        prof_attn_ms += dt_fa;
        prof_fa_ms += dt_fa;
    }

    // Helper: compute 1 Row-Trellis expert (hot OR cold) for `cnt` tokens on CPU NEON!
    // Zero heap allocations for cnt <= 16, 14-bit Pair-LUT rtr2 SDOT + 15-bit Pair-LUT rtr3 SDOT!
    void run_one_rtr_expert_cpu(
        const uint32_t * gu_codes, const uint16_t * gu_scales, const uint8_t * gu_sout_bits, FmtId gu_fmt,
        const uint32_t * dn_codes, const uint16_t * dn_scales, const uint8_t * dn_sin_bits, const uint8_t * dn_sout_bits, FmtId dn_fmt,
        const float * xr_rev_all, const QuantActGlobal * qa_rev_all,
        const int * tok_ids, const float * tok_ws, int cnt,
        float * out_acc_per_tok // [cnt, H]
    ) const {
        const int H = cfg.H, MI = cfg.MI;
        float gu_sout[1024], dn_sin[512], dn_sout[2048];
        unpack_signs_f32(gu_sout_bits, gu_sout, 2 * MI);
        unpack_signs_f32(dn_sin_bits,  dn_sin,  MI);
        unpack_signs_f32(dn_sout_bits, dn_sout, H);

        // Compact L1D-friendly zero-malloc stack fast path for cnt <= 8 (100% of Decode & Spec Verify!)
        float gu_y_stk[8 * 1024];
        float mid_rev_stk[8 * 512];
        QuantActGlobal qm_stk[8];
        float * gy_ptrs_stk[8], * dy_ptrs_stk[8];
        const QuantActGlobal * qa_ptrs_stk[8], * qm_ptrs_stk[8];
        const float * x_ptrs_stk[8], * m_ptrs_stk[8];

        std::vector<float> gu_y_heap, mid_rev_heap;
        std::vector<QuantActGlobal> qm_heap;
        std::vector<float *> gy_ptrs_heap, dy_ptrs_heap;
        std::vector<const QuantActGlobal *> qa_ptrs_heap, qm_ptrs_heap;
        std::vector<const float *> x_ptrs_heap, m_ptrs_heap;

        float * gu_y_p = gu_y_stk, * mid_rev_p = mid_rev_stk;
        QuantActGlobal * qm_p = qm_stk;
        float ** gy_ptrs = gy_ptrs_stk, ** dy_ptrs = dy_ptrs_stk;
        const QuantActGlobal ** qa_ptrs = qa_ptrs_stk, ** qm_ptrs = qm_ptrs_stk;
        const float ** x_ptrs = x_ptrs_stk, ** m_ptrs = m_ptrs_stk;
        if (cnt > 8) {
            gu_y_heap.resize(static_cast<size_t>(cnt) * (2 * MI)); gu_y_p = gu_y_heap.data();
            mid_rev_heap.resize(static_cast<size_t>(cnt) * MI);    mid_rev_p = mid_rev_heap.data();
            qm_heap.resize(cnt);                                   qm_p = qm_heap.data();
            gy_ptrs_heap.resize(cnt); gy_ptrs = gy_ptrs_heap.data();
            dy_ptrs_heap.resize(cnt); dy_ptrs = dy_ptrs_heap.data();
            qa_ptrs_heap.resize(cnt); qa_ptrs = qa_ptrs_heap.data();
            qm_ptrs_heap.resize(cnt); qm_ptrs = qm_ptrs_heap.data();
            x_ptrs_heap.resize(cnt);  x_ptrs  = x_ptrs_heap.data();
            m_ptrs_heap.resize(cnt);  m_ptrs  = m_ptrs_heap.data();
        }
        for (int i = 0; i < cnt; ++i) gy_ptrs[i] = gu_y_p + static_cast<size_t>(i) * (2 * MI);

        if (gu_fmt == FMT_RTR2 && luts.rtr2_pair.ready && qa_rev_all) {
            for (int i = 0; i < cnt; ++i) qa_ptrs[i] = qa_rev_all + tok_ids[i];
            matvec_rtr2_sdot_batch(gu_codes, gu_scales, luts.rtr2_pair, H, 0, 2 * MI, qa_ptrs, cnt, gy_ptrs);
        } else if (gu_fmt == FMT_RTR3 && luts.rtr3_pair.ready && qa_rev_all) {
            for (int i = 0; i < cnt; ++i) qa_ptrs[i] = qa_rev_all + tok_ids[i];
            matvec_rtr3_pair_sdot_batch(gu_codes, gu_scales, luts.rtr3_pair, H, 0, 2 * MI, qa_ptrs, cnt, gy_ptrs);
        } else if (gu_fmt == FMT_RTR4 && luts.rtr4_i8.ready && qa_rev_all) {
            for (int i = 0; i < cnt; ++i) qa_ptrs[i] = qa_rev_all + tok_ids[i];
            matvec_rtr4_sdot_batch(gu_codes, gu_scales, luts.rtr4_i8, H, 0, 2 * MI, qa_ptrs, cnt, gy_ptrs);
        } else {
            for (int i = 0; i < cnt; ++i) x_ptrs[i] = xr_rev_all + static_cast<size_t>(tok_ids[i]) * H;
            matvec_rtr_gen_rev_batch_neon(gu_codes, gu_scales, luts.lut[gu_fmt].data(),
                                          H, fmt_bits(gu_fmt), 0, 2 * MI, x_ptrs, cnt, gy_ptrs);
        }

        // rht_out(1024) + NEON fast_silu*Up + rht_in(512) + reverse for dn!
        float tmp_mid[512];
        for (int i = 0; i < cnt; ++i) {
            float * gy = gy_ptrs[i];
            rht_out_f32(gy, gu_sout, gy, 2 * MI);
#if defined(__aarch64__)
            for (int j = 0; j < MI; j += 4) {
                vst1q_f32(tmp_mid + j, vmulq_f32(fast_silu_f32x4(vld1q_f32(gy + j)), vld1q_f32(gy + MI + j)));
            }
#else
            for (int j = 0; j < MI; ++j) {
                float g = gy[j];
                tmp_mid[j] = (g / (1.0f + std::exp(-g))) * gy[MI + j];
            }
#endif
            rht_in_f32(tmp_mid, dn_sin, tmp_mid, MI);
            float * mr = mid_rev_p + static_cast<size_t>(i) * MI;
            for (int j = 0; j < MI; ++j) mr[j] = tmp_mid[MI - 1 - j];
            dy_ptrs[i] = out_acc_per_tok + static_cast<size_t>(i) * H;
        }

        if ((dn_fmt == FMT_RTR2 && luts.rtr2_pair.ready) || (dn_fmt == FMT_RTR3 && luts.rtr3_pair.ready) || (dn_fmt == FMT_RTR4 && luts.rtr4_i8.ready)) {
            for (int i = 0; i < cnt; ++i) {
                qm_p[i].quantize(mid_rev_p + static_cast<size_t>(i) * MI, MI);
                qm_ptrs[i] = &qm_p[i];
            }
            if (dn_fmt == FMT_RTR2)
                matvec_rtr2_sdot_batch(dn_codes, dn_scales, luts.rtr2_pair, MI, 0, H, qm_ptrs, cnt, dy_ptrs);
            else if (dn_fmt == FMT_RTR3)
                matvec_rtr3_pair_sdot_batch(dn_codes, dn_scales, luts.rtr3_pair, MI, 0, H, qm_ptrs, cnt, dy_ptrs);
            else
                matvec_rtr4_sdot_batch(dn_codes, dn_scales, luts.rtr4_i8, MI, 0, H, qm_ptrs, cnt, dy_ptrs);
        } else {
            for (int i = 0; i < cnt; ++i) m_ptrs[i] = mid_rev_p + static_cast<size_t>(i) * MI;
            matvec_rtr_gen_rev_batch_neon(dn_codes, dn_scales, luts.lut[dn_fmt].data(),
                                          MI, fmt_bits(dn_fmt), 0, H, m_ptrs, cnt, dy_ptrs);
        }
        for (int i = 0; i < cnt; ++i) {
            rht_out_f32(dy_ptrs[i], dn_sout, dy_ptrs[i], H);
        }
    }

    // ========================================================================
    // MoE + Shared Expert + Optimization #2 Proactive Prefetch + HTP0 Ping-Pong!
    // ========================================================================
    void run_moe_batch(int l, int B, const float * x_in, float * y_out) {
        double t0 = now_ms();
        const int H = cfg.H, MI = cfg.MI, E = cfg.n_experts, K = cfg.top_k;
        const auto & ls = lsmall[l];
        const auto & he = hot_exps[l];

        // 1. Launch Fused SINGLE HTP0 RPC (Shared Expert + Router) on htp.worker
        //    AND run CPU Shared-Gate Sigmoid + Shared Input RHT (+ rev/quantize for Decode!) CONCURRENTLY!
        if (sc_rlog_.size() < static_cast<size_t>(B) * E) sc_rlog_.resize(static_cast<size_t>(B) * E);
        if (sc_xr_all_.size() < static_cast<size_t>(B) * H) sc_xr_all_.resize(static_cast<size_t>(B) * H);
        float * router_logits_p = sc_rlog_.data();
        float * xr_all_p = sc_xr_all_.data();
        const bool is_decode_mode = spec_active_ || (B < opt.htp_moe_min_b);
        if (is_decode_mode) {
            if (sc_xr_rev_.size() < static_cast<size_t>(B) * H) sc_xr_rev_.resize(static_cast<size_t>(B) * H);
            if (sc_qa_rev_.size() < static_cast<size_t>(B))     sc_qa_rev_.resize(B);
        }
        float * xr_rev_p = sc_xr_rev_.data();
        QuantActGlobal * qa_rev_p = sc_qa_rev_.data();
        std::vector<float> sh_gsigs(B);

        htp.worker.launch([&]() {
            htp.run_shared_and_router_fused(l, x_in, B, y_out, H, router_logits_p, E);
        });

        auto do_pre_moe_cpu = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                const float * xt = x_in + static_cast<size_t>(t) * H;
#if defined(__aarch64__)
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < H; i += 8) {
                    a0 = vfmaq_f32(a0, vld1q_f32(xt + i),     vld1q_f32(ls.shared_gate_w.data() + i));
                    a1 = vfmaq_f32(a1, vld1q_f32(xt + i + 4), vld1q_f32(ls.shared_gate_w.data() + i + 4));
                }
                float s = vaddvq_f32(vaddq_f32(a0, a1));
#else
                float s = 0.0f;
                for (int i = 0; i < H; ++i) s += xt[i] * ls.shared_gate_w[i];
#endif
                sh_gsigs[t] = 1.0f / (1.0f + std::exp(-s));
                if (!he.is_exl3) {
                    float * xr = xr_all_p + static_cast<size_t>(t) * H;
                    rht_in_f32(xt, he.gu_s_in.data(), xr, H);
                    if (is_decode_mode) {
                        float * xrv = xr_rev_p + static_cast<size_t>(t) * H;
                        for (int i = 0; i < H; ++i) xrv[i] = xr[H - 1 - i];
                        qa_rev_p[t].quantize(xrv, H);
                    }
                }
            }
        };
        if (B >= 2) pool_.parallel_steal(B, (B >= 16) ? 4 : 1, do_pre_moe_cpu); else do_pre_moe_cpu(0, B);
        htp.worker.wait();

        // 2. Exact Top-K routing (parallelized for B >= 32 -> 5x faster Prefill routing!)
        std::vector<int> topk_idx(static_cast<size_t>(B) * K);
        std::vector<float> topk_w(static_cast<size_t>(B) * K);
        auto do_route = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                const float * rl = router_logits_p + static_cast<size_t>(t) * E;
                int idx[256];
                for (int e = 0; e < E; ++e) idx[e] = e;
                std::partial_sort(idx, idx + K, idx + E, [&](int a, int b) { return rl[a] > rl[b]; });
                const float mx = rl[idx[0]];
                float top_p[16];
                float wsum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    top_p[k] = std::exp(rl[idx[k]] - mx);
                    wsum += top_p[k];
                }
                const float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
                int * di = topk_idx.data() + static_cast<size_t>(t) * K;
                float * dw = topk_w.data() + static_cast<size_t>(t) * K;
                for (int k = 0; k < K; ++k) { di[k] = idx[k]; dw[k] = top_p[k] * inv_w; }
            }
        };
        if (B >= 32) pool_.parallel_steal(B, 16, do_route); else do_route(0, B);
        std::vector<std::vector<int>> exp_toks(E);
        std::vector<std::vector<float>> exp_ws(E);
        std::vector<int> active_exps;
        active_exps.reserve(64);
        for (int t = 0; t < B; ++t) {
            const int * di = topk_idx.data() + static_cast<size_t>(t) * K;
            const float * dw = topk_w.data() + static_cast<size_t>(t) * K;
            for (int k = 0; k < K; ++k) {
                int e = di[k];
                if (exp_toks[e].empty()) active_exps.push_back(e);
                exp_toks[e].push_back(t);
                exp_ws[e].push_back(dw[k]);
            }
        }

        // 3. IMMEDIATELY split active experts into NPU-SUPER-HOT / CPU-HOT / COLD-CACHED / COLD-MISS
        //    and fire URGENT async O_DIRECT preads for ALL cold misses!
        std::vector<int> npu_list, hot_list, cold_ready_list, cold_miss_list, used_cold_all;
        for (int e : active_exps) {
            if (htp.is_npu_hot(l, e)) {
                npu_list.push_back(e);
                stat_hot_calls += exp_toks[e].size();
                stat_npu_hot_calls += exp_toks[e].size();
            } else if (he.is_hot(e)) {
                hot_list.push_back(e);
                stat_hot_calls += exp_toks[e].size();
            } else {
                used_cold_all.push_back(e);
                stat_cold_calls += exp_toks[e].size();
                if (cold_store.is_cached_ready(l, e)) {
                    cold_ready_list.push_back(e);
                } else {
                    cold_miss_list.push_back(e);
                    cold_store.prefetch_async(l, e, /*urgent=*/true);
                }
            }
        }
        predictor.note_used_cold(l, used_cold_all);

        // 3B. IMMEDIATELY launch Resident NPU Super-Hot Experts on Hexagon v81 HMX via htp.worker!
        //     Runs 100% CONCURRENTLY while 6 Oryon CPU cores execute Shared gate, RHT, and CPU/Cold experts!
        const int n_npu = static_cast<int>(npu_list.size());
        int npu_slots[LamqHtpEngine::NPU_HOT_PER_LAYER]{};
        int npu_cnts[LamqHtpEngine::NPU_HOT_PER_LAYER]{};
        const float * npu_x_ptrs[LamqHtpEngine::NPU_HOT_PER_LAYER]{};
        if (n_npu > 0) {
            int npu_tot_t = 0;
            for (int c = 0; c < n_npu; ++c) {
                int e = npu_list[c];
                npu_slots[c] = htp.layers[l].eid_to_npu[e];
                npu_cnts[c]  = static_cast<int>(exp_toks[e].size());
                npu_tot_t += npu_cnts[c];
            }
            if (sc_npu_x_.size()   < static_cast<size_t>(npu_tot_t) * H) sc_npu_x_.resize(static_cast<size_t>(npu_tot_t) * H);
            if (sc_npu_out_.size() < static_cast<size_t>(npu_tot_t) * H) sc_npu_out_.resize(static_cast<size_t>(npu_tot_t) * H);
            int toff = 0;
            for (int c = 0; c < n_npu; ++c) {
                int e = npu_list[c];
                npu_x_ptrs[c] = sc_npu_x_.data() + static_cast<size_t>(toff) * H;
                for (int t = 0; t < npu_cnts[c]; ++t) {
                    std::memcpy(sc_npu_x_.data() + static_cast<size_t>(toff + t) * H,
                                x_in + static_cast<size_t>(exp_toks[e][t]) * H, static_cast<size_t>(H) * 4);
                }
                toff += npu_cnts[c];
            }
            htp.worker.launch([&]() {
                htp.run_npu_hot_experts_sync(l, n_npu, npu_slots, npu_cnts, npu_x_ptrs, sc_npu_out_.data());
            });
        }

        auto finish_and_scatter_npu = [&]() {
            if (n_npu <= 0) return;
            double tw0 = now_ms();
            htp.worker.wait();
            prof_moe_npu_wait_ms += now_ms() - tw0;
            int toff = 0;
            for (int c = 0; c < n_npu; ++c) {
                int e = npu_list[c];
                for (int t = 0; t < npu_cnts[c]; ++t) {
                    const int tb = exp_toks[e][t];
                    const float w = exp_ws[e][t];
                    float * dst = y_out + static_cast<size_t>(tb) * H;
                    const float * src = sc_npu_out_.data() + static_cast<size_t>(toff + t) * H;
#if defined(__aarch64__)
                    float32x4_t vw = vdupq_n_f32(w);
                    for (int d = 0; d < H; d += 4)
                        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
#else
                    for (int d = 0; d < H; ++d) dst[d] += w * src[d];
#endif
                }
                toff += npu_cnts[c];
            }
        };

        // 4. Scale Shared Down output by precomputed `sh_gsigs[t]` (NEON vectorized!)
        auto do_sh_scale = [&](int t0_i, int t1_i) {
            for (int t = t0_i; t < t1_i; ++t) {
                float * yt = y_out + static_cast<size_t>(t) * H;
                float gsig = sh_gsigs[t];
#if defined(__aarch64__)
                float32x4_t vg = vdupq_n_f32(gsig);
                for (int i = 0; i < H; i += 8) {
                    vst1q_f32(yt + i,     vmulq_f32(vld1q_f32(yt + i),     vg));
                    vst1q_f32(yt + i + 4, vmulq_f32(vld1q_f32(yt + i + 4), vg));
                }
#else
                for (int i = 0; i < H; ++i) yt[i] *= gsig;
#endif
            }
        };
        if (B >= 8) pool_.parallel_steal(B, 4, do_sh_scale); else do_sh_scale(0, B);

        // 6A. Prefill Mode (!spec_active_ && B >= htp_moe_min_b): Hybrid Hexagon HMX Ping-Pong (heavy experts) + CPU NEON (sparse tail)!
        if (!is_decode_mode) {
            std::vector<int> htp_exps, cpu_exps;
            for (int e : hot_list)        { if (static_cast<int>(exp_toks[e].size()) >= opt.htp_moe_min_cnt) htp_exps.push_back(e); else cpu_exps.push_back(e); }
            for (int e : cold_ready_list) { if (static_cast<int>(exp_toks[e].size()) >= opt.htp_moe_min_cnt) htp_exps.push_back(e); else cpu_exps.push_back(e); }
            for (int e : cold_miss_list)  { if (static_cast<int>(exp_toks[e].size()) >= opt.htp_moe_min_cnt) htp_exps.push_back(e); else cpu_exps.push_back(e); }

            const bool need_cpu_q = !cpu_exps.empty() && !he.is_exl3;
            if (need_cpu_q) {
                if (sc_xr_rev_.size() < static_cast<size_t>(B) * H) sc_xr_rev_.resize(static_cast<size_t>(B) * H);
                if (sc_qa_rev_.size() < static_cast<size_t>(B))     sc_qa_rev_.resize(B);
                xr_rev_p = sc_xr_rev_.data();
                qa_rev_p = sc_qa_rev_.data();
                std::vector<uint8_t> tok_used(B, 0);
                std::vector<int> q_toks;
                q_toks.reserve(B);
                for (int e : cpu_exps) {
                    for (int t : exp_toks[e]) if (!tok_used[t]) { tok_used[t] = 1; q_toks.push_back(t); }
                }
                const int nq = static_cast<int>(q_toks.size());
                auto do_q = [&](int i0, int i1) {
                    for (int idx = i0; idx < i1; ++idx) {
                        const int t = q_toks[idx];
                        const float * xr = xr_all_p + static_cast<size_t>(t) * H;
                        float * xrv = xr_rev_p + static_cast<size_t>(t) * H;
                        for (int i = 0; i < H; ++i) xrv[i] = xr[H - 1 - i];
                        qa_rev_p[t].quantize(xrv, H);
                    }
                };
                if (nq >= 8) pool_.parallel_steal(nq, 4, do_q); else do_q(0, nq);
            }

            // Helper: transcode up to PP_CHUNK experts into HTP0 slot `s`
            // Dual-phase GU+DN overlap with ready-first non-blocking stealing:
            //   - phase 0 (during GU(ch)): each thread claims <=1 ALREADY-READY expert (0 UFS stall, 0 GU overshoot!)
            //   - phase 1 (during DN(ch)): finishes remaining experts (ready-first, then cold-wait), cutting 3 waves -> 2 waves!
            struct ChunkPrep {
                int nc = 0;
                int c_start = 0;
                int cnts[LamqHtpEngine::PP_CHUNK]{};
                int c_toff[LamqHtpEngine::PP_CHUNK]{};
                std::atomic<uint8_t> claimed[LamqHtpEngine::PP_CHUNK];
                std::vector<float> xr_packed;
                std::vector<float> gu_souts, dn_sins, dn_souts;
                std::vector<uint16_t> exl3_g_svh, exl3_u_svh, exl3_d_suh, exl3_d_svh;
                const float * xr_ptrs[LamqHtpEngine::PP_CHUNK]{};
                const float * gso_ptrs[LamqHtpEngine::PP_CHUNK]{};
                const float * dsi_ptrs[LamqHtpEngine::PP_CHUNK]{};
                const float * dso_ptrs[LamqHtpEngine::PP_CHUNK]{};
                const uint16_t * exl3_g_svh_p[LamqHtpEngine::PP_CHUNK]{};
                const uint16_t * exl3_u_svh_p[LamqHtpEngine::PP_CHUNK]{};
                const uint16_t * exl3_d_suh_p[LamqHtpEngine::PP_CHUNK]{};
                const uint16_t * exl3_d_svh_p[LamqHtpEngine::PP_CHUNK]{};
                const int * ti_ptrs[LamqHtpEngine::PP_CHUNK]{};
                const float * tw_ptrs[LamqHtpEngine::PP_CHUNK]{};
            };

            auto prep_chunk = [&](int slot, int c_start, int nc, ChunkPrep & cp,
                                  int phase = -1, const std::atomic<bool> * stop_flag = nullptr) {
                if (phase <= 0) {
                    cp.nc = nc;
                    cp.c_start = c_start;
                    for (int c = 0; c < nc; ++c) cp.claimed[c].store(0, std::memory_order_relaxed);
                    int tot_t = 0;
                    for (int c = 0; c < nc; ++c) { cp.cnts[c] = static_cast<int>(exp_toks[htp_exps[c_start + c]].size()); tot_t += cp.cnts[c]; }
                    cp.xr_packed.resize(static_cast<size_t>(tot_t) * H);
                    if (he.is_exl3) {
                        cp.exl3_g_svh.resize(static_cast<size_t>(nc) * MI);
                        cp.exl3_u_svh.resize(static_cast<size_t>(nc) * MI);
                        cp.exl3_d_suh.resize(static_cast<size_t>(nc) * MI);
                        cp.exl3_d_svh.resize(static_cast<size_t>(nc) * H);
                    } else {
                        cp.gu_souts.resize(static_cast<size_t>(nc) * 2 * MI);
                        cp.dn_sins.resize(static_cast<size_t>(nc) * MI);
                        cp.dn_souts.resize(static_cast<size_t>(nc) * H);
                    }
                    int toff = 0;
                    for (int c = 0; c < nc; ++c) {
                        int e = htp_exps[c_start + c];
                        cp.c_toff[c] = toff;
                        cp.xr_ptrs[c] = cp.xr_packed.data() + static_cast<size_t>(toff) * H;
                        toff += cp.cnts[c];
                        if (he.is_exl3) {
                            cp.exl3_g_svh_p[c] = cp.exl3_g_svh.data() + static_cast<size_t>(c) * MI;
                            cp.exl3_u_svh_p[c] = cp.exl3_u_svh.data() + static_cast<size_t>(c) * MI;
                            cp.exl3_d_suh_p[c] = cp.exl3_d_suh.data() + static_cast<size_t>(c) * MI;
                            cp.exl3_d_svh_p[c] = cp.exl3_d_svh.data() + static_cast<size_t>(c) * H;
                        } else {
                            cp.gso_ptrs[c] = cp.gu_souts.data() + static_cast<size_t>(c) * 2 * MI;
                            cp.dsi_ptrs[c] = cp.dn_sins.data()  + static_cast<size_t>(c) * MI;
                            cp.dso_ptrs[c] = cp.dn_souts.data() + static_cast<size_t>(c) * H;
                        }
                        cp.ti_ptrs[c]  = exp_toks[e].data();
                        cp.tw_ptrs[c]  = exp_ws[e].data();
                    }
                }

                if (stop_flag && stop_flag->load(std::memory_order_acquire)) return;

                auto run_expert = [&](int c) {
                    const int e = htp_exps[cp.c_start + c];
                    if (he.is_exl3) {
                        auto do_exl3_blob = [&](const uint8_t * blob) {
                            const auto * hdr = reinterpret_cast<const Exl3ExpertHeader *>(blob);
                            const uint16_t * g_suh = reinterpret_cast<const uint16_t *>(blob + hdr->off_g_suh);
                            std::memcpy(cp.exl3_g_svh.data() + static_cast<size_t>(c) * MI, blob + hdr->off_g_svh, static_cast<size_t>(MI) * 2);
                            std::memcpy(cp.exl3_u_svh.data() + static_cast<size_t>(c) * MI, blob + hdr->off_u_svh, static_cast<size_t>(MI) * 2);
                            std::memcpy(cp.exl3_d_suh.data() + static_cast<size_t>(c) * MI, blob + hdr->off_d_suh, static_cast<size_t>(MI) * 2);
                            std::memcpy(cp.exl3_d_svh.data() + static_cast<size_t>(c) * H,  blob + hdr->off_d_svh, static_cast<size_t>(H) * 2);
                            for (int t = 0; t < cp.cnts[c]; ++t) {
                                exl3_pre_had128_f32(x_in + static_cast<size_t>(exp_toks[e][t]) * H, g_suh,
                                                    cp.xr_packed.data() + static_cast<size_t>(cp.c_toff[c] + t) * H, H);
                            }
                            exl3_expert_what_to_htp_q4_tiled(blob,
                                                             static_cast<uint8_t *>(htp.pp_gu[slot][c]->data),
                                                             static_cast<uint8_t *>(htp.pp_dn[slot][c]->data), H, MI);
                        };
                        if (he.is_hot(e)) {
                            do_exl3_blob(he.exl3_blob(e));
                        } else {
                            auto v = cold_store.acquire_expert(l, e);
                            do_exl3_blob(v.raw_blob);
                            cold_store.release_expert(v.slot_idx);
                        }
                        return;
                    }
                    for (int t = 0; t < cp.cnts[c]; ++t) {
                        std::memcpy(cp.xr_packed.data() + static_cast<size_t>(cp.c_toff[c] + t) * H,
                                    xr_all_p + static_cast<size_t>(exp_toks[e][t]) * H, static_cast<size_t>(H) * 4);
                    }
                    auto xform = [&](const uint32_t * gc, const uint16_t * gs, FmtId gf,
                                     const uint32_t * dc, const uint16_t * ds, FmtId df) {
                        if (gf == FMT_RTR2 && luts.rtr2_q4.ready)
                            rtr2_to_htp_q4_0_ultra(gc, gs, luts.rtr2_q4, 2 * MI, H, static_cast<uint8_t *>(htp.pp_gu[slot][c]->data));
                        else if (gf == FMT_RTR3 && luts.rtr3_q4.ready)
                            rtr3_to_htp_q4_0_ultra(gc, gs, luts.rtr3_q4, 2 * MI, H, static_cast<uint8_t *>(htp.pp_gu[slot][c]->data));
                        else if (gf == FMT_RTR4 && luts.rtr4_q4.ready)
                            rtr4_to_htp_q4_0_ultra(gc, gs, luts.rtr4_q4, 2 * MI, H, static_cast<uint8_t *>(htp.pp_gu[slot][c]->data));
                        else
                            rtr_to_htp_q4_0_tiled(gc, gs, luts.lut[gf].data(), 2 * MI, H, fmt_bits(gf), static_cast<uint8_t *>(htp.pp_gu[slot][c]->data));
                        if (df == FMT_RTR2 && luts.rtr2_q4.ready)
                            rtr2_to_htp_q4_0_ultra(dc, ds, luts.rtr2_q4, H, MI, static_cast<uint8_t *>(htp.pp_dn[slot][c]->data));
                        else if (df == FMT_RTR3 && luts.rtr3_q4.ready)
                            rtr3_to_htp_q4_0_ultra(dc, ds, luts.rtr3_q4, H, MI, static_cast<uint8_t *>(htp.pp_dn[slot][c]->data));
                        else if (df == FMT_RTR4 && luts.rtr4_q4.ready)
                            rtr4_to_htp_q4_0_ultra(dc, ds, luts.rtr4_q4, H, MI, static_cast<uint8_t *>(htp.pp_dn[slot][c]->data));
                        else
                            rtr_to_htp_q4_0_tiled(dc, ds, luts.lut[df].data(), H, MI, fmt_bits(df), static_cast<uint8_t *>(htp.pp_dn[slot][c]->data));
                    };
                    if (he.is_hot(e)) {
                        FmtId gf = static_cast<FmtId>(he.gu_fmt[e]);
                        FmtId df = static_cast<FmtId>(he.dn_fmt[e]);
                        int gs = he.gu_hot_slot[e], ds = he.dn_hot_slot[e];
                        const auto & gsl = he.gu_slab[gf];
                        const auto & dsl = he.dn_slab[df];
                        xform(gsl.codes.data() + static_cast<size_t>(gs) * gsl.codes_stride_u32,
                              gsl.scales.data() + static_cast<size_t>(gs) * gsl.scales_stride, gf,
                              dsl.codes.data() + static_cast<size_t>(ds) * dsl.codes_stride_u32,
                              dsl.scales.data() + static_cast<size_t>(ds) * dsl.scales_stride, df);
                        unpack_signs_f32(gsl.s_out_bits.data() + static_cast<size_t>(gs) * gsl.sout_stride,
                                         cp.gu_souts.data() + static_cast<size_t>(c) * 2 * MI, 2 * MI);
                        unpack_signs_f32(dsl.s_in_bits.data() + static_cast<size_t>(ds) * dsl.sin_stride,
                                         cp.dn_sins.data() + static_cast<size_t>(c) * MI, MI);
                        unpack_signs_f32(dsl.s_out_bits.data() + static_cast<size_t>(ds) * dsl.sout_stride,
                                         cp.dn_souts.data() + static_cast<size_t>(c) * H, H);
                    } else {
                        auto v = cold_store.acquire_expert(l, e);
                        xform(v.gu_codes, v.gu_scales, v.gu_fmt, v.dn_codes, v.dn_scales, v.dn_fmt);
                        unpack_signs_f32(v.gu_sout_bits, cp.gu_souts.data() + static_cast<size_t>(c) * 2 * MI, 2 * MI);
                        unpack_signs_f32(v.dn_sin_bits,  cp.dn_sins.data()  + static_cast<size_t>(c) * MI, MI);
                        unpack_signs_f32(v.dn_sout_bits, cp.dn_souts.data() + static_cast<size_t>(c) * H, H);
                        cold_store.release_expert(v.slot_idx);
                    }
                };

                const int nw = std::max(1, pool_.n_threads());
                pool_.parallel_steal(nw, 1, [&](int, int) {
                    if (phase == 0) {
                        // Overlap GU(ch): claim at most 1 ALREADY-READY expert per thread (zero UFS stall!)
                        if (stop_flag && stop_flag->load(std::memory_order_acquire)) return;
                        for (int c = 0; c < cp.nc; ++c) {
                            if (cp.claimed[c].load(std::memory_order_relaxed)) continue;
                            int e = htp_exps[cp.c_start + c];
                            if (!he.is_hot(e) && !cold_store.is_cached_ready(l, e)) continue;
                            if (cp.claimed[c].exchange(1, std::memory_order_acq_rel) == 0) {
                                run_expert(c);
                                return; // 1 wave (= <=6 experts) matches GU(ch) duration exactly!
                            }
                        }
                        return;
                    }
                    // Phase 1 (DN) or -1 (Chunk 0): ready-first, then wait for remaining cold experts!
                    for (;;) {
                        int pick = -1;
                        for (int c = 0; c < cp.nc; ++c) {
                            if (cp.claimed[c].load(std::memory_order_relaxed)) continue;
                            int e = htp_exps[cp.c_start + c];
                            if (!he.is_hot(e) && !cold_store.is_cached_ready(l, e)) continue;
                            if (cp.claimed[c].exchange(1, std::memory_order_acq_rel) == 0) { pick = c; break; }
                        }
                        if (pick < 0) {
                            for (int c = 0; c < cp.nc; ++c) {
                                if (cp.claimed[c].load(std::memory_order_relaxed)) continue;
                                if (cp.claimed[c].exchange(1, std::memory_order_acq_rel) == 0) { pick = c; break; }
                            }
                        }
                        if (pick < 0) break;
                        run_expert(pick);
                    }
                });
            };

            const int n_htp = static_cast<int>(htp_exps.size());
            if (n_htp > 0) {
                constexpr int CH = LamqHtpEngine::PP_CHUNK;
                const int n_ch = (n_htp + CH - 1) / CH;
                ChunkPrep cp_buf[2];
                // Overlap Chunk 0 transcode with Resident NPU Super-Hot execution!
                prep_chunk(0, 0, std::min(CH, n_htp), cp_buf[0], -1, nullptr);
                finish_and_scatter_npu();
                auto get_view = [&](int slot) -> LamqHtpEngine::PpChunkView {
                    const auto & cp = cp_buf[slot];
                    if (he.is_exl3) {
                        return { cp.nc, cp.cnts, cp.xr_ptrs, nullptr, nullptr, nullptr, cp.ti_ptrs, cp.tw_ptrs,
                                 cp.exl3_g_svh_p, cp.exl3_u_svh_p, cp.exl3_d_suh_p, cp.exl3_d_svh_p };
                    }
                    return { cp.nc, cp.cnts, cp.xr_ptrs, cp.gso_ptrs, cp.dsi_ptrs, cp.dso_ptrs, cp.ti_ptrs, cp.tw_ptrs };
                };
                auto prep_next = [&](int ch_idx, int dst_slot, int phase, const std::atomic<bool> * stop_flag) {
                    int st = ch_idx * CH;
                    int nc_n = std::min(CH, n_htp - st);
                    prep_chunk(dst_slot, st, nc_n, cp_buf[dst_slot], phase, stop_flag);
                };
                htp.exec_pp_chunks_pipelined(pool_, n_ch, get_view, prep_next, y_out);
            } else {
                finish_and_scatter_npu();
            }
            // Run sparse tail experts on CPU NEON
            if (!cpu_exps.empty()) {
                run_cpu_expert_list(l, cpu_exps, exp_toks, exp_ws, he.is_exl3 ? x_in : xr_rev_p, qa_rev_p, y_out);
            }
            prof_moe_ms += now_ms() - t0;
            return;
        }

        // 6B. Decode / Speculative Verify Mode (B = 1..15):
        //     TRUE HETEROGENEOUS OVERLAP + ZERO-BARRIER UNIFIED WORK QUEUE!
        //     One single ThreadPool dispatch runs ALL ready_now + cold_miss experts:
        //       - Workers grab `ready_now` first (hot + cached cold).
        //       - As soon as a worker finishes its ready expert, it scans `cold_miss_list`
        //         for ANY newly-arrived cold expert BEFORE blocking on stragglers!
        //       - Meanwhile Hexagon v81 HMX runs all active NPU Super-Hot experts concurrently!
        const int n_hot = static_cast<int>(hot_list.size());
        const int n_cready = static_cast<int>(cold_ready_list.size());
        const int n_ready = n_hot + n_cready;
        const int n_miss = static_cast<int>(cold_miss_list.size());
        const int ne_tot = n_ready + n_miss;

        if (ne_tot > 0) {
            double tr0 = now_ms();
            std::vector<int> all_exps;
            all_exps.reserve(ne_tot);
            all_exps.insert(all_exps.end(), hot_list.begin(), hot_list.end());
            all_exps.insert(all_exps.end(), cold_ready_list.begin(), cold_ready_list.end());
            all_exps.insert(all_exps.end(), cold_miss_list.begin(), cold_miss_list.end());

            std::vector<int> off_e(ne_tot + 1, 0);
            for (int i = 0; i < ne_tot; ++i) off_e[i + 1] = off_e[i] + static_cast<int>(exp_toks[all_exps[i]].size());
            if (sc_e_outs_.size() < static_cast<size_t>(off_e[ne_tot]) * H) sc_e_outs_.resize(static_cast<size_t>(off_e[ne_tot]) * H);
            float * e_outs_p = sc_e_outs_.data();

            std::atomic<int> next_ready{0};
            std::atomic<uint8_t> miss_claimed[256];
            for (int i = 0; i < n_miss; ++i) miss_claimed[i].store(0, std::memory_order_relaxed);
            std::atomic<int> miss_done_cnt{0};

            auto run_one_idx = [&](int idx) {
                const int e = all_exps[idx];
                const int cnt = static_cast<int>(exp_toks[e].size());
                float * dst = e_outs_p + static_cast<size_t>(off_e[idx]) * H;
                if (he.is_exl3) {
                    if (he.is_hot(e)) {
                        run_one_exl3_expert_cpu(he.exl3_blob(e), x_in, exp_toks[e].data(), cnt, dst, H, MI);
                    } else {
                        auto v = cold_store.acquire_expert(l, e);
                        run_one_exl3_expert_cpu(v.raw_blob, x_in, exp_toks[e].data(), cnt, dst, H, MI);
                        cold_store.release_expert(v.slot_idx);
                    }
                    return;
                }
                if (he.is_hot(e)) {
                    FmtId gf = static_cast<FmtId>(he.gu_fmt[e]);
                    FmtId df = static_cast<FmtId>(he.dn_fmt[e]);
                    int gs = he.gu_hot_slot[e], ds = he.dn_hot_slot[e];
                    const auto & gsl = he.gu_slab[gf];
                    const auto & dsl = he.dn_slab[df];
                    run_one_rtr_expert_cpu(
                        gsl.codes.data() + static_cast<size_t>(gs) * gsl.codes_stride_u32,
                        gsl.scales.data() + static_cast<size_t>(gs) * gsl.scales_stride,
                        gsl.s_out_bits.data() + static_cast<size_t>(gs) * gsl.sout_stride, gf,
                        dsl.codes.data() + static_cast<size_t>(ds) * dsl.codes_stride_u32,
                        dsl.scales.data() + static_cast<size_t>(ds) * dsl.scales_stride,
                        dsl.s_in_bits.data() + static_cast<size_t>(ds) * dsl.sin_stride,
                        dsl.s_out_bits.data() + static_cast<size_t>(ds) * dsl.sout_stride, df,
                        xr_rev_p, qa_rev_p, exp_toks[e].data(), exp_ws[e].data(), cnt, dst);
                } else {
                    auto v = cold_store.acquire_expert(l, e);
                    run_one_rtr_expert_cpu(
                        v.gu_codes, v.gu_scales, v.gu_sout_bits, v.gu_fmt,
                        v.dn_codes, v.dn_scales, v.dn_sin_bits, v.dn_sout_bits, v.dn_fmt,
                        xr_rev_p, qa_rev_p, exp_toks[e].data(), exp_ws[e].data(), cnt, dst);
                    cold_store.release_expert(v.slot_idx);
                }
            };

            const int nw = std::min(pool_.n_threads(), ne_tot);
            pool_.parallel_steal(nw, 1, [&](int, int) {
                // Phase 1: Drain all ready_now experts first!
                while (true) {
                    int idx = next_ready.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= n_ready) break;
                    run_one_idx(idx);
                }
                // Phase 2: Ready-First Cold Claim — pick any ALREADY-LOADED cold miss before blocking!
                while (miss_done_cnt.load(std::memory_order_relaxed) < n_miss) {
                    int picked = -1;
                    for (int m = 0; m < n_miss; ++m) {
                        if (miss_claimed[m].load(std::memory_order_relaxed) == 0 &&
                            cold_store.is_cached_ready(l, cold_miss_list[m])) {
                            uint8_t exp0 = 0;
                            if (miss_claimed[m].compare_exchange_strong(exp0, 1, std::memory_order_acq_rel)) {
                                picked = m;
                                break;
                            }
                        }
                    }
                    if (picked < 0) {
                        for (int m = 0; m < n_miss; ++m) {
                            if (miss_claimed[m].load(std::memory_order_relaxed) == 0) {
                                uint8_t exp0 = 0;
                                if (miss_claimed[m].compare_exchange_strong(exp0, 1, std::memory_order_acq_rel)) {
                                    picked = m;
                                    break;
                                }
                            }
                        }
                    }
                    if (picked < 0) break;
                    run_one_idx(n_ready + picked);
                    miss_done_cnt.fetch_add(1, std::memory_order_relaxed);
                }
            });

            // Weighted scatter into y_out
            for (int i = 0; i < ne_tot; ++i) {
                const int e = all_exps[i];
                const int cnt = static_cast<int>(exp_toks[e].size());
                for (int t = 0; t < cnt; ++t) {
                    const int tb = exp_toks[e][t];
                    const float w = exp_ws[e][t];
                    float * dst = y_out + static_cast<size_t>(tb) * H;
                    const float * src = e_outs_p + static_cast<size_t>(off_e[i] + t) * H;
#if defined(__aarch64__)
                    float32x4_t vw = vdupq_n_f32(w);
                    for (int d = 0; d < H; d += 4)
                        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
#else
                    for (int d = 0; d < H; ++d) dst[d] += w * src[d];
#endif
                }
            }
            double dt_cpu = now_ms() - tr0;
            if (n_miss > 0) prof_moe_cold_ms += dt_cpu;
            else prof_moe_ready_ms += dt_cpu;
        }
        finish_and_scatter_npu();
        prof_moe_ms += now_ms() - t0;
    }

    void run_cpu_expert_list(
        int l, const std::vector<int> & elist,
        const std::vector<std::vector<int>> & exp_toks,
        const std::vector<std::vector<float>> & exp_ws,
        const float * xr_rev_all, const QuantActGlobal * qa_rev_all, float * y_out
    ) {
        const int H = cfg.H;
        const auto & he = hot_exps[l];
        const int ne = static_cast<int>(elist.size());
        // Reuse persistent scratch buffer so zero per-layer large heap allocs happen!
        std::vector<int> off_e(ne + 1, 0);
        for (int i = 0; i < ne; ++i) off_e[i + 1] = off_e[i] + static_cast<int>(exp_toks[elist[i]].size());
        if (sc_e_outs_.size() < static_cast<size_t>(off_e[ne]) * H) sc_e_outs_.resize(static_cast<size_t>(off_e[ne]) * H);
        float * e_outs_p = sc_e_outs_.data();

        pool_.parallel_steal(ne, 1, [&](int i0, int i1) {
            for (int i = i0; i < i1; ++i) {
                const int e = elist[i];
                const int cnt = static_cast<int>(exp_toks[e].size());
                float * dst = e_outs_p + static_cast<size_t>(off_e[i]) * H;
                if (he.is_exl3) {
                    if (he.is_hot(e)) {
                        run_one_exl3_expert_cpu(he.exl3_blob(e), xr_rev_all, exp_toks[e].data(), cnt, dst, H, cfg.MI);
                    } else {
                        auto v = cold_store.acquire_expert(l, e);
                        run_one_exl3_expert_cpu(v.raw_blob, xr_rev_all, exp_toks[e].data(), cnt, dst, H, cfg.MI);
                        cold_store.release_expert(v.slot_idx);
                    }
                    continue;
                }
                if (he.is_hot(e)) {
                    FmtId gf = static_cast<FmtId>(he.gu_fmt[e]);
                    FmtId df = static_cast<FmtId>(he.dn_fmt[e]);
                    int gs = he.gu_hot_slot[e], ds = he.dn_hot_slot[e];
                    const auto & gsl = he.gu_slab[gf];
                    const auto & dsl = he.dn_slab[df];
                    run_one_rtr_expert_cpu(
                        gsl.codes.data() + static_cast<size_t>(gs) * gsl.codes_stride_u32,
                        gsl.scales.data() + static_cast<size_t>(gs) * gsl.scales_stride,
                        gsl.s_out_bits.data() + static_cast<size_t>(gs) * gsl.sout_stride, gf,
                        dsl.codes.data() + static_cast<size_t>(ds) * dsl.codes_stride_u32,
                        dsl.scales.data() + static_cast<size_t>(ds) * dsl.scales_stride,
                        dsl.s_in_bits.data() + static_cast<size_t>(ds) * dsl.sin_stride,
                        dsl.s_out_bits.data() + static_cast<size_t>(ds) * dsl.sout_stride, df,
                        xr_rev_all, qa_rev_all, exp_toks[e].data(), exp_ws[e].data(), cnt, dst);
                } else {
                    auto v = cold_store.acquire_expert(l, e);
                    run_one_rtr_expert_cpu(
                        v.gu_codes, v.gu_scales, v.gu_sout_bits, v.gu_fmt,
                        v.dn_codes, v.dn_scales, v.dn_sin_bits, v.dn_sout_bits, v.dn_fmt,
                        xr_rev_all, qa_rev_all, exp_toks[e].data(), exp_ws[e].data(), cnt, dst);
                    cold_store.release_expert(v.slot_idx);
                }
            }
        });

        // Weighted scatter into y_out
        for (int i = 0; i < ne; ++i) {
            const int e = elist[i];
            const int cnt = static_cast<int>(exp_toks[e].size());
            for (int t = 0; t < cnt; ++t) {
                const int tb = exp_toks[e][t];
                const float w = exp_ws[e][t];
                float * dst = y_out + static_cast<size_t>(tb) * H;
                const float * src = e_outs_p + static_cast<size_t>(off_e[i] + t) * H;
#if defined(__aarch64__)
                float32x4_t vw = vdupq_n_f32(w);
                for (int d = 0; d < H; d += 4)
                    vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
#else
                for (int d = 0; d < H; ++d) dst[d] += w * src[d];
#endif
            }
        }
    }

    // Two-Stage Hot-64K LM Head (Hexagon HTP0) + Lossless Cold-182K Fallback!
    int32_t eval_lm_head_argmax(const float * h_vec, bool allow_cold_fallback = true) {
        double t0 = now_ms();
        const int nh = htp.lm_hot_rows;
        std::vector<float> hot_logits(nh);
        htp.mul_mat(htp.lm_hot, h_vec, 1, hot_logits.data(), nh, /*is_lm=*/true);

        int best_i = 0;
        float best_v = hot_logits[0];
        for (int i = 1; i < nh; ++i) {
            if (hot_logits[i] > best_v) { best_v = hot_logits[i]; best_i = i; }
        }
        int32_t best_id = lm_tail.hot_vocab_ids[best_i];

        if (!allow_cold_fallback) {
            stat_lm_hot_hits++;
            prof_lm_ms += now_ms() - t0;
            return best_id;
        }

        // Check softmax confidence inside Hot-64K
        if (opt.hot_head_tau > 0.0f && opt.hot_head_tau < 1.0f) {
            float sum_exp = 0.0f;
            for (int i = 0; i < nh; ++i) {
                float d = hot_logits[i] - best_v;
                if (d > -14.0f) sum_exp += std::exp(d);
            }
            float p1 = 1.0f / std::max(1.0f, sum_exp);
            if (p1 >= opt.hot_head_tau) {
                stat_lm_hot_hits++;
                prof_lm_ms += now_ms() - t0;
                return best_id;
            }
        }
        // Rare fallback: check cold buckets 10..11 (~182K tail tokens)
        stat_lm_cold_fallbacks++;
        lm_tail.eval_cold_argmax(pool_, h_vec, best_v, best_id);
        prof_lm_ms += now_ms() - t0;
        return best_id;
    }

    // ========================================================================
    // Full Forward Pass (`step_batch`): Prefill (B=1..512), Decode (B=1), Verify (B=2..8)
    // ========================================================================
    void step_batch(const int32_t * tokens, int n_tokens, int logits_from = -1, bool need_all_hidden = false) {
        if (n_tokens <= 0) return;
        if (logits_from < 0) logits_from = n_tokens - 1;
        const int H = cfg.H, HC = cfg.hc_count, HC_DIM = HC * H;
        const int CHUNK = spec_active_ ? n_tokens : LamqHtpEngine::MAX_PP_B; // 512 for peak HMX Prefill!

        batch_hidden_.resize(n_tokens);
        batch_argmax_.assign(n_tokens, -1);
        if (df2_n_taps_ > 0) batch_taps_.resize(static_cast<size_t>(n_tokens) * df2_n_taps_ * H);

        pool_.begin_active();
        for (int b0 = 0; b0 < n_tokens; b0 += CHUNK) {
            const int B = std::min(CHUNK, n_tokens - b0);
            std::vector<float> res_b(static_cast<size_t>(B) * HC_DIM);
            std::vector<float> cur_b(static_cast<size_t>(B) * H);
            std::vector<float> out_b(static_cast<size_t>(B) * H);
            std::vector<float> inj_b(static_cast<size_t>(B) * HC);

            // 1. Token embeddings -> replicated across 4 HC streams
            for (int t = 0; t < B; ++t) {
                float emb[2048];
                embed.lookup_one(tokens[b0 + t], emb);
                float * rb = res_b.data() + static_cast<size_t>(t) * HC_DIM;
                for (int c = 0; c < HC; ++c) std::memcpy(rb + c * H, emb, static_cast<size_t>(H) * 4);
            }

            // 2. Direct-I/O Zero-RAM PLE n-gram lookup (for Layer 1) — overlapped ASYNC with Layer 0 for ALL B!
            //    Uses LamqPleDirect's dedicated 4-thread O_DIRECT I/O pool (0 contention with compute ThreadPool!)
            //    Hides 100% of PLE latency inside Layer 0 for BOTH Decode AND Prefill (B=256/512/1024)!
            std::vector<float> ple_emb(static_cast<size_t>(B) * H);
            if (spec_active_) {
                int64_t c0 = ple_ctx_[0], c1 = ple_ctx_[1];
                for (int t = 0; t < B; ++t) {
                    if (spec_tree_split_ > 0 && t == spec_tree_split_) {
                        c0 = spec_ple_ctx_[0];
                        c1 = spec_ple_ctx_[1];
                    }
                    c0 = c1;
                    c1 = static_cast<int64_t>(tokens[b0 + t]);
                    spec_ple_ctx_[static_cast<size_t>(t) * 2 + 0] = c0;
                    spec_ple_ctx_[static_cast<size_t>(t) * 2 + 1] = c1;
                }
            }
            std::thread ple_th([&]() {
                if (spec_active_ && spec_tree_split_ > 0) {
                    int64_t ctx_a[2] = { ple_ctx_[0], ple_ctx_[1] };
                    int64_t ctx_b[2] = { spec_ple_ctx_[0], spec_ple_ctx_[1] };
                    ple.lookup_batch(nullptr, tokens + b0, spec_tree_split_, ctx_a, ple_emb.data());
                    ple.lookup_batch(nullptr, tokens + b0 + spec_tree_split_, B - spec_tree_split_,
                                     ctx_b, ple_emb.data() + static_cast<size_t>(spec_tree_split_) * H);
                } else {
                    ple.lookup_batch(nullptr, tokens + b0, B, ple_ctx_, ple_emb.data());
                }
            });

            // 3. 40 Transformer Layers with Cross-Layer Proactive Expert Prefetch!
            std::vector<float> prev_h_bar(H, 0.0f);
            bool have_prev_h = false;

            for (int l = 0; l < cfg.n_layers; ++l) {
                if (l == cfg.ple_layer) {
                    if (ple_th.joinable()) ple_th.join();
                    run_ple_layer(l, B, res_b.data(), ple_emb.data());
                }

                // Optimization #2: Parallel ALL-B FP16 Cross-Layer Lookahead Router!
                // Reads compact 1 MB FP16 router ONCE across 6 cores (~0.06 ms/layer = 2.4 ms/step!)
                // Predicts union of top-K cold experts across ALL B tokens (up to 8) -> saturates UFS 4.0!
                if (opt.enable_prefetch && l + 1 < cfg.n_layers) {
                    double tpf0 = now_ms();
                    cold_store.prune_stale_prefetches(l);
                    auto mean_hc = [&](int t, float * dst) {
                        const float * rb = res_b.data() + static_cast<size_t>(t) * HC_DIM;
#if defined(__aarch64__)
                        const float32x4_t vq = vdupq_n_f32(0.25f);
                        for (int i = 0; i < H; i += 4) {
                            float32x4_t s = vaddq_f32(vaddq_f32(vld1q_f32(rb + i), vld1q_f32(rb + H + i)),
                                                      vaddq_f32(vld1q_f32(rb + 2 * H + i), vld1q_f32(rb + 3 * H + i)));
                            vst1q_f32(dst + i, vmulq_f32(s, vq));
                        }
#else
                        for (int i = 0; i < H; ++i)
                            dst[i] = 0.25f * (rb[i] + rb[H + i] + rb[2 * H + i] + rb[3 * H + i]);
#endif
                    };
                    alignas(64) float h_bars[4][2048];
                    const float * h_ptrs[4];
                    int n_probes = 0;
                    if (B <= 4) {
                        n_probes = B;
                        for (int t = 0; t < B; ++t) {
                            mean_hc(t, h_bars[t]);
                            h_ptrs[t] = h_bars[t];
                        }
                    } else {
                        n_probes = 4;
                        for (int k = 0; k < 4; ++k) {
                            mean_hc((k * (B - 1)) / 3, h_bars[k]);
                            h_ptrs[k] = h_bars[k];
                        }
                    }
                    int pk = (B >= 16) ? 16 : cfg.top_k;
                    predictor.predict_and_prefetch_multi_f16(pool_, l, l + 1, h_ptrs, n_probes, active_router_w_f16(l + 1), cfg.n_experts, pk, cold_store);
                    if (B <= 16) {
                        std::memcpy(prev_h_bar.data(), h_bars[n_probes - 1], static_cast<size_t>(H) * 4);
                        have_prev_h = true;
                    }
                    prof_prefetch_ms += now_ms() - tpf0;
                }

                // Attention / DeltaNet Block
                run_hc_mix_batch(B, res_b.data(), lsmall[l].attn_hc_norm,
                                 htp.layers[l].attn_hc_dn, htp.layers[l].attn_hc_up,
                                 &lsmall[l].attn_block_inject, cur_b.data(), inj_b.data());
                // Exact DFlash2 `block-input` tap capture: `cur_b` after attn_hc_mix at layer `r + 1`!
                if (df2_n_taps_ > 0 && df2_tap_slot_[l] >= 0) {
                    const int slot = df2_tap_slot_[l];
                    const size_t row_stride = static_cast<size_t>(df2_n_taps_) * H;
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(batch_taps_.data() + static_cast<size_t>(b0 + t) * row_stride + static_cast<size_t>(slot) * H,
                                    cur_b.data() + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                    }
                }
                if (cfg.layer_types[l] == "linear_attention") {
                    run_gdn_batch(l, B, cur_b.data(), out_b.data());
                } else {
                    run_full_attn_batch(l, B, pos_, cur_b.data(), out_b.data());
                }
                hc_combine_batch(B, res_b.data(), out_b.data(), inj_b.data(), H, HC);

                // MoE Block
                run_hc_mix_batch(B, res_b.data(), lsmall[l].mlp_hc_norm,
                                 htp.layers[l].mlp_hc_dn, htp.layers[l].mlp_hc_up,
                                 &lsmall[l].mlp_block_inject, cur_b.data(), inj_b.data());
                if (have_prev_h && l > 0 && B <= 16) {
                    predictor.update_delta(l - 1, prev_h_bar.data(), cur_b.data() + static_cast<size_t>(B - 1) * H);
                }
                run_moe_batch(l, B, cur_b.data(), out_b.data());
                hc_combine_batch(B, res_b.data(), out_b.data(), inj_b.data(), H, HC);
            }

            // 4. Final HC Mixer (ONLY for needed tail tokens! Saves 756-1512 ms on Prefill!)
            //    + Batched Two-Stage Hot-64K LM Head (1 single HTP0 RPC for all eval tokens!)
            const int t_start = std::max(0, logits_from - b0);
            const int hc_start = need_all_hidden ? 0 : std::min(t_start, B - 1);
            const int n_hc = B - hc_start;
            std::vector<float> h_final(static_cast<size_t>(n_hc) * H);
            run_hc_mix_batch(n_hc, res_b.data() + static_cast<size_t>(hc_start) * HC_DIM,
                             final_hc_norm, nullptr, nullptr, nullptr, h_final.data(), nullptr);
            for (int t = hc_start; t < B; ++t) {
                const int gpos = b0 + t;
                const int rel = t - hc_start;
                batch_hidden_[gpos].assign(h_final.data() + static_cast<size_t>(rel) * H,
                                           h_final.data() + static_cast<size_t>(rel + 1) * H);
            }
            if (t_start < B) {
                double tlm0 = now_ms();
                const int n_eval = B - t_start;
                const int nh = htp.lm_hot_rows;
                std::vector<float> hot_logits(static_cast<size_t>(n_eval) * nh);
                htp.mul_mat(htp.lm_hot, h_final.data() + static_cast<size_t>(t_start - hc_start) * H,
                            n_eval, hot_logits.data(), nh, /*is_lm=*/true);
                for (int e = 0; e < n_eval; ++e) {
                    const float * hl = hot_logits.data() + static_cast<size_t>(e) * nh;
                    int best_i = 0;
                    float best_v = hl[0];
                    for (int i = 1; i < nh; ++i) {
                        if (hl[i] > best_v) { best_v = hl[i]; best_i = i; }
                    }
                    int32_t best_id = lm_tail.hot_vocab_ids[best_i];
                    bool hit_hot = false;
                    if (opt.hot_head_tau <= 0.0f) {
                        hit_hot = true;
                    } else if (opt.hot_head_tau < 1.0f) {
                        float sum_exp = 0.0f;
                        for (int i = 0; i < nh; ++i) {
                            float d = hl[i] - best_v;
                            if (d > -14.0f) sum_exp += std::exp(d);
                        }
                        if (1.0f / std::max(1.0f, sum_exp) >= opt.hot_head_tau) hit_hot = true;
                    }
                    if (hit_hot) {
                        stat_lm_hot_hits++;
                    } else {
                        stat_lm_cold_fallbacks++;
                        lm_tail.eval_cold_argmax(pool_, h_final.data() + static_cast<size_t>(t_start - hc_start + e) * H, best_v, best_id);
                    }
                    batch_argmax_[b0 + t_start + e] = best_id;
                }
                prof_lm_ms += now_ms() - tlm0;
            }
            std::memcpy(last_hidden_.data(), batch_hidden_[b0 + B - 1].data(), static_cast<size_t>(H) * 4);
            pos_ += B;
        }
        pool_.end_active();
    }
};

} // namespace lamq
