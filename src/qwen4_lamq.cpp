// ============================================================================
// SnapMoE × LookAtMyQuant Qwen4-35B-A3B (3.5-10.6GB) Native CLI & Benchmark
//
// Features:
//   - Hexagon v81 HMX NPU (40L Dense + Switchable stock/fast Router + Hot-64K
//     LM Head + 2x32 Double-Buffered Ping-Pong MoE Prefill)
//   - Optimization #1: O_DIRECT Zero-RAM 6.88 GB N-Gram PLE (`lamq_ple_direct.h`)
//   - Optimization #2: Cross-Layer Lookahead Router + Online Residual-Shift EMA +
//     4-Worker Async O_DIRECT Pre-Loader + 256 MB Fixed Slab LRU Cache
//   - Speculative Decoding: LookAtMyQuant 51.9 MB 4-Bit Eagle-3 (`--drafter`)
//     AND/OR Tarkh 212 MB DFlash2 (`--dflash2`) + SuffixDrafterV5!
// ============================================================================
#include "bpe.hpp"
#include "gguf.hpp"
#include "lamq_http_server.h"
#include "lamq_spec_policy.h"
#include "pool.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_lamq_engine.h"
#include "speculate.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

static size_t read_status_kb(const char * key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    size_t klen = std::strlen(key);
    while (std::getline(f, line)) {
        if (line.compare(0, klen, key) == 0) {
            return static_cast<size_t>(std::strtoull(line.c_str() + klen, nullptr, 10));
        }
    }
    return 0;
}

static long read_majflt() {
    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_majflt;
}

static void pin_mid_cores() {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c <= 5; ++c) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s --dir <lamq_3.5gb_dir> --tok-gguf <qwen4.gguf> [options]\n"
            "  Engine   : --htp-lib ./lib --cache /data/local/tmp/npu-fast/lamq_dense_q4.bin\n"
            "             --router-mode stock|fast (default: fast) --threads 6 [--mid-cores]\n"
            "  Prefetch : --cold-cache-mb 256 --io-threads 4 [--no-prefetch]\n"
            "             --htp-moe-b 16 --htp-moe-min-cnt 4 --hot-head-tau 0.90\n"
            "  SpecDec  : --drafter <lamq_drafter_dir> (51.9 MB Eagle-3) --spec-k 3\n"
            "             --dflash2 <qwen4-dflash2-q4.pack> (212 MB DFlash2) --draft-conf 0.50 --df2-vocab 32768\n"
            "             --lookup-max-t 32 [--no-policy] [--no-tree] [--no-dyn-vocab]\n"
            "  Run      : -p <prompt> [--chat] [--think] [-n 128] [-c 4096] [--bench-pp 256]\n"
            "  Serve    : --serve [--host 127.0.0.1] [--port 18081] [--alias qwen4-35b-a3b] [--no-sys-ckpt]\n",
            argv[0]);
        return 1;
    }

    std::string model_dir, tok_gguf, drafter_dir, dflash2_path;
    std::string htp_lib = "./lib", cache_path = "/data/local/tmp/npu-fast/lamq_dense_q4.bin";
    std::string router_mode = "fast", kv_type = "q8q4";
    std::string host = "127.0.0.1", alias = "qwen4-35b-a3b";
    std::string prompt = "Write a clean Python quicksort function with type hints and a short example.";
    int threads = 6, n_gen = 128, max_ctx = 4096, bench_pp = 0, bench_pp_real = 0, port = 18081;
    int cold_cache_mb = 256, io_threads = 4, htp_moe_b = 16, htp_moe_min_cnt = 4;
    int spec_k = 0, df2_vocab = 32768, lookup_max_t = 32, idle_unload_sec = 300;
    float draft_conf = 0.50f, hot_head_tau = 0.15f;
    bool use_chat = false, use_think = false, mid_cores = false, enable_prefetch = true, enable_qsa = true;
    bool enable_policy = true, enable_tree = true, enable_dyn_vocab = true;
    bool serve_mode = false, enable_sys_ckpt = true;
    bool spec_k_set = false, build_cache_only = false;

    for (int i = 1; i < argc; ++i) {
        if      (!std::strcmp(argv[i], "--dir") && i + 1 < argc) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--tok-gguf") && i + 1 < argc) tok_gguf = argv[++i];
        else if (!std::strcmp(argv[i], "--drafter") && i + 1 < argc) drafter_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--dflash2") && i + 1 < argc) dflash2_path = argv[++i];
        else if (!std::strcmp(argv[i], "--htp-lib") && i + 1 < argc) htp_lib = argv[++i];
        else if (!std::strcmp(argv[i], "--cache") && i + 1 < argc) cache_path = argv[++i];
        else if (!std::strcmp(argv[i], "--router-mode") && i + 1 < argc) router_mode = argv[++i];
        else if (!std::strcmp(argv[i], "--kv-type") && i + 1 < argc) kv_type = argv[++i];
        else if (!std::strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!std::strcmp(argv[i], "-n") && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-c") && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--cold-cache-mb") && i + 1 < argc) cold_cache_mb = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--io-threads") && i + 1 < argc) io_threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--htp-moe-b") && i + 1 < argc) htp_moe_b = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--htp-moe-min-cnt") && i + 1 < argc) htp_moe_min_cnt = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--hot-head-tau") && i + 1 < argc) hot_head_tau = std::strtof(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--spec-k") && i + 1 < argc) { spec_k = std::atoi(argv[++i]); spec_k_set = true; }
        else if (!std::strcmp(argv[i], "--draft-conf") && i + 1 < argc) draft_conf = std::strtof(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--df2-vocab") && i + 1 < argc) df2_vocab = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--lookup-max-t") && i + 1 < argc) lookup_max_t = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bench-pp") && i + 1 < argc) bench_pp = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bench-pp-real") && i + 1 < argc) bench_pp_real = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--chat")) use_chat = true;
        else if (!std::strcmp(argv[i], "--think")) use_think = true;
        else if (!std::strcmp(argv[i], "--mid-cores")) mid_cores = true;
        else if (!std::strcmp(argv[i], "--no-prefetch")) enable_prefetch = false;
        else if (!std::strcmp(argv[i], "--no-qsa")) enable_qsa = false;
        else if (!std::strcmp(argv[i], "--no-policy")) enable_policy = false;
        else if (!std::strcmp(argv[i], "--no-tree")) enable_tree = false;
        else if (!std::strcmp(argv[i], "--no-dyn-vocab")) enable_dyn_vocab = false;
        else if (!std::strcmp(argv[i], "--serve")) serve_mode = true;
        else if (!std::strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!std::strcmp(argv[i], "--port") && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--alias") && i + 1 < argc) alias = argv[++i];
        else if (!std::strcmp(argv[i], "--idle-unload-sec") && i + 1 < argc) idle_unload_sec = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--no-sys-ckpt")) enable_sys_ckpt = false;
        else if (!std::strcmp(argv[i], "--build-cache-only")) build_cache_only = true;
    }

    if (model_dir.empty() || tok_gguf.empty()) {
        std::fprintf(stderr, "Missing --dir or --tok-gguf\n");
        return 1;
    }
    if (mid_cores) pin_mid_cores();

    using Clock = std::chrono::steady_clock;
    auto t_load0 = Clock::now();

    qc::ThreadPool pool(threads);
    lamq::Qwen4LamqEngine eng(pool);
    lamq::Qwen4LamqEngine::RunOptions ropt;
    ropt.htp_lib = htp_lib;
    ropt.cache_path = cache_path;
    ropt.router_mode = router_mode;
    ropt.kv_type = kv_type;
    ropt.max_ctx = max_ctx;
    ropt.cold_cache_mb = cold_cache_mb;
    ropt.io_threads = io_threads;
    ropt.htp_moe_min_b = htp_moe_b;
    ropt.htp_moe_min_cnt = htp_moe_min_cnt;
    ropt.hot_head_tau = hot_head_tau;
    ropt.enable_prefetch = enable_prefetch;
    ropt.enable_qsa = enable_qsa;
    ropt.build_cache_only = build_cache_only;

    if (!eng.init(model_dir, ropt)) {
        std::fprintf(stderr, "Failed to init Qwen4LamqEngine from %s\n", model_dir.c_str());
        return 1;
    }
    if (build_cache_only) {
        size_t rss_mb = read_status_kb("VmRSS:") / 1024;
        size_t swap_mb = read_status_kb("VmSwap:") / 1024;
        double dsp_mb = eng.htp.dsp_total_bytes / 1048576.0;
        std::printf("[build-cache] VmRSS=%zuMB Swap=%zuMB DSP=%.0fMB TotalPhys=%.0fMB\n",
                    rss_mb, swap_mb, dsp_mb, rss_mb + dsp_mb);

        // 1. Exact Layer-0 Parity Check vs NumPy Golden Reference (token 9707)
        {
            auto l2 = [](const float * p, int n) { double s = 0; for (int i = 0; i < n; ++i) s += (double)p[i]*p[i]; return std::sqrt(s); };
            float emb[2048];
            eng.embed.lookup_one(9707, emb);
            std::printf("[parity] embed(9707) norm=%.6f first6=[%.5f %.5f %.5f %.5f %.5f %.5f]\n",
                        l2(emb, 2048), emb[0], emb[1], emb[2], emb[3], emb[4], emb[5]);
            std::vector<float> h(8192), mixed(2048), inj(4), a_out(2048), m_in(2048), minj(4), sh_out(2048), rlog(256);
            for (int c = 0; c < 4; ++c) std::memcpy(h.data() + c * 2048, emb, 2048 * 4);
            pool.begin_active();
            eng.run_hc_mix_batch(1, h.data(), eng.lsmall[0].attn_hc_norm,
                eng.htp.layers[0].attn_hc_dn, eng.htp.layers[0].attn_hc_up,
                &eng.lsmall[0].attn_block_inject, mixed.data(), inj.data());
            std::printf("[parity] L0 attn_hc norm=%.6f first6=[%.5f %.5f %.5f %.5f %.5f %.5f] inj=[%.5f %.5f %.5f %.5f]\n",
                        l2(mixed.data(), 2048), mixed[0], mixed[1], mixed[2], mixed[3], mixed[4], mixed[5],
                        inj[0], inj[1], inj[2], inj[3]);
            eng.run_gdn_batch(0, 1, mixed.data(), a_out.data());
            std::printf("[parity] L0 gdn a_out norm=%.6f first6=[%.5f %.5f %.5f %.5f %.5f %.5f]\n",
                        l2(a_out.data(), 2048), a_out[0], a_out[1], a_out[2], a_out[3], a_out[4], a_out[5]);
            eng.hc_combine_batch(1, h.data(), a_out.data(), inj.data(), 2048, 4);
            eng.run_hc_mix_batch(1, h.data(), eng.lsmall[0].mlp_hc_norm,
                eng.htp.layers[0].mlp_hc_dn, eng.htp.layers[0].mlp_hc_up,
                &eng.lsmall[0].mlp_block_inject, m_in.data(), minj.data());
            eng.htp.run_shared_and_router_fused(0, m_in.data(), 1, sh_out.data(), 2048, rlog.data(), 256);
            float sg = 0.0f; for (int i = 0; i < 2048; ++i) sg += m_in[i] * eng.lsmall[0].shared_gate_w[i];
            float gsig = 1.0f / (1.0f + std::exp(-sg));
            for (int i = 0; i < 2048; ++i) sh_out[i] *= gsig;
            int ridx[256]; for (int i = 0; i < 256; ++i) ridx[i] = i;
            std::partial_sort(ridx, ridx + 8, ridx + 256, [&](int a, int b) { return rlog[a] > rlog[b]; });
            std::printf("[parity] L0 mlp_in norm=%.6f top8=[%d %d %d %d %d %d %d %d] sh_out norm=%.6f first6=[%.5f %.5f %.5f %.5f %.5f %.5f]\n",
                        l2(m_in.data(), 2048), ridx[0], ridx[1], ridx[2], ridx[3], ridx[4], ridx[5], ridx[6], ridx[7],
                        l2(sh_out.data(), 2048), sh_out[0], sh_out[1], sh_out[2], sh_out[3], sh_out[4], sh_out[5]);
            pool.end_active();
            eng.reset_state();
        }

        // 1B. Exact Numerical Parity Check: Chunkwise Parallel WY GDN vs Sequential GDN (C=16)!
        {
            constexpr int C = 16, HD = 128;
            std::vector<float> S_seq(HD * HD), S_wy(HD * HD), kn(C * HD), qn(C * HD), vv(C * HD);
            std::vector<float> out_seq(C * HD), out_wy(C * HD), log_g(C), bt(C);
            uint32_t rng = 1234567u;
            auto rf = [&]() { rng = rng * 1664525u + 1013904223u; return ((int32_t)(rng >> 8) / 8388608.0f) - 1.0f; };
            for (int i = 0; i < HD * HD; ++i) S_seq[i] = S_wy[i] = rf() * 0.1f;
            for (int t = 0; t < C; ++t) {
                float ks = 0, qs = 0;
                for (int i = 0; i < HD; ++i) { kn[t*HD+i] = rf(); qn[t*HD+i] = rf(); vv[t*HD+i] = rf() * 0.5f; ks += kn[t*HD+i]*kn[t*HD+i]; qs += qn[t*HD+i]*qn[t*HD+i]; }
                for (int i = 0; i < HD; ++i) { kn[t*HD+i] /= std::sqrt(ks); qn[t*HD+i] /= std::sqrt(qs) * std::sqrt((float)HD); }
                log_g[t] = -0.05f - 0.15f * std::fabs(rf());
                bt[t] = 0.2f + 0.6f * std::fabs(rf());
                eng.gdn_recurrence_step_f32(S_seq.data(), kn.data() + t*HD, qn.data() + t*HD, vv.data() + t*HD,
                                            std::exp(log_g[t]), bt[t], out_seq.data() + t*HD, true);
            }
            float kk_g[16][16]{}, qk_g[16][16]{};
            for (int t = 0; t < C; ++t) {
                for (int j = 0; j <= t; ++j) {
                    float sk = 0, sq = 0;
                    for (int i = 0; i < HD; ++i) { sk += kn[t*HD+i]*kn[j*HD+i]; sq += qn[t*HD+i]*kn[j*HD+i]; }
                    kk_g[t][j] = sk; qk_g[t][j] = sq;
                }
            }
            eng.gdn_recurrence_chunk_wy_f32(S_wy.data(), kn.data(), qn.data(), vv.data(), log_g.data(), bt.data(), kk_g, qk_g, out_wy.data(), C);
            float max_o = 0, max_s = 0;
            for (int i = 0; i < C * HD; ++i) max_o = std::max(max_o, std::fabs(out_seq[i] - out_wy[i]));
            for (int i = 0; i < HD * HD; ++i) max_s = std::max(max_s, std::fabs(S_seq[i] - S_wy[i]));
            std::printf("[wy-gdn-parity] C=32 max_out_err=%.2e max_state_err=%.2e\n", max_o, max_s);
        }

        // 2. 40-Layer Stage-by-Stage Performance Breakdown (B=1, B=6, B=256, B=512, B=1024)!
        auto bench_B = [&](int B, bool run_pp_moe) {
            eng.reset_state();
            eng.reset_profile();
            std::vector<float> res_b((size_t)B * 8192, 0.02f), cur_b((size_t)B * 2048), out_b((size_t)B * 2048), inj_b((size_t)B * 4);
            std::vector<float> rlog((size_t)B * 256);
            auto t_all0 = Clock::now();
            double t_hc = 0, t_gdn = 0, t_fa = 0, t_shr = 0, t_moe = 0, t_lm = 0;
            pool.begin_active();
            for (int l = 0; l < 40; ++l) {
                double t0 = eng.now_ms();
                eng.run_hc_mix_batch(B, res_b.data(), eng.lsmall[l].attn_hc_norm,
                    eng.htp.layers[l].attn_hc_dn, eng.htp.layers[l].attn_hc_up,
                    &eng.lsmall[l].attn_block_inject, cur_b.data(), inj_b.data());
                t_hc += eng.now_ms() - t0;

                t0 = eng.now_ms();
                if (eng.cfg.layer_types[l] == "linear_attention") {
                    eng.run_gdn_batch(l, B, cur_b.data(), out_b.data());
                    t_gdn += eng.now_ms() - t0;
                } else {
                    eng.run_full_attn_batch(l, B, 0, cur_b.data(), out_b.data());
                    t_fa += eng.now_ms() - t0;
                }
                eng.hc_combine_batch(B, res_b.data(), out_b.data(), inj_b.data(), 2048, 4);

                t0 = eng.now_ms();
                eng.run_hc_mix_batch(B, res_b.data(), eng.lsmall[l].mlp_hc_norm,
                    eng.htp.layers[l].mlp_hc_dn, eng.htp.layers[l].mlp_hc_up,
                    &eng.lsmall[l].mlp_block_inject, cur_b.data(), inj_b.data());
                t_hc += eng.now_ms() - t0;

                t0 = eng.now_ms();
                eng.htp.run_shared_and_router_fused(l, cur_b.data(), B, out_b.data(), 2048, rlog.data(), 256);
                t_shr += eng.now_ms() - t0;

                // Realistic hot-only MoE simulation (8 experts/tok across Layer l's resident hot experts!)
                if (run_pp_moe) {
                    t0 = eng.now_ms();
                    const auto & he = eng.hot_exps[l];
                    std::vector<int> hot_ids;
                    for (int e = 0; e < 256; ++e) if (he.is_hot(e)) hot_ids.push_back(e);
                    int n_hot = (int)hot_ids.size();
                    std::vector<std::vector<int>> exp_toks(256);
                    std::vector<std::vector<float>> exp_ws(256);
                    for (int t = 0; t < B; ++t) {
                        for (int k = 0; k < 8; ++k) {
                            int e = hot_ids[(t * 8 + k) % n_hot];
                            exp_toks[e].push_back(t);
                            exp_ws[e].push_back(0.125f);
                        }
                    }
                    std::vector<float> xr_all((size_t)B * 2048), xr_rev((size_t)B * 2048);
                    std::vector<lamq::QuantActGlobal> qa(B);
                    auto do_r = [&](int i0, int i1) {
                        for (int t = i0; t < i1; ++t) {
                            lamq::rht_in_f32(cur_b.data() + (size_t)t * 2048, he.gu_s_in.data(), xr_all.data() + (size_t)t * 2048, 2048);
                            if (B < 32) {
                                for (int j = 0; j < 2048; ++j) xr_rev[(size_t)t * 2048 + j] = xr_all[(size_t)t * 2048 + 2047 - j];
                                qa[t].quantize(xr_rev.data() + (size_t)t * 2048, 2048);
                            }
                        }
                    };
                    if (B >= 8) pool.parallel_steal(B, 4, do_r); else do_r(0, B);
                    if (B >= 32) {
                        // Simulate realistic 64 active experts (2 chunks of 32) via HTP0 Ping-Pong!
                        constexpr int CH = lamq::LamqHtpEngine::PP_CHUNK;
                        int nc = std::min(CH, n_hot);
                        int cnts[CH];
                        std::vector<float> gso((size_t)nc * 1024), dsi((size_t)nc * 512), dso((size_t)nc * 2048);
                        std::vector<float> xr_p;
                        int tot_t = 0;
                        for (int c = 0; c < nc; ++c) { cnts[c] = (int)exp_toks[hot_ids[c]].size(); tot_t += cnts[c]; }
                        xr_p.resize((size_t)tot_t * 2048);
                        const float * xr_ptrs[CH], * gso_ptrs[CH], * dsi_ptrs[CH], * dso_ptrs[CH], * tw_ptrs[CH];
                        const int * ti_ptrs[CH];
                        int toff = 0;
                        for (int c = 0; c < nc; ++c) {
                            int e = hot_ids[c];
                            xr_ptrs[c] = xr_p.data() + (size_t)toff * 2048;
                            for (int t = 0; t < cnts[c]; ++t) std::memcpy(xr_p.data() + (size_t)(toff + t) * 2048, xr_all.data() + (size_t)exp_toks[e][t] * 2048, 2048 * 4);
                            toff += cnts[c];
                            gso_ptrs[c] = gso.data() + (size_t)c * 1024;
                            dsi_ptrs[c] = dsi.data() + (size_t)c * 512;
                            dso_ptrs[c] = dso.data() + (size_t)c * 2048;
                            ti_ptrs[c]  = exp_toks[e].data();
                            tw_ptrs[c]  = exp_ws[e].data();
                        }
                        auto transcode = [&](int slot) {
                            pool.parallel_steal(nc, 1, [&](int i0, int i1) {
                                for (int c = i0; c < i1; ++c) {
                                    int e = hot_ids[c];
                                    lamq::FmtId gf = (lamq::FmtId)he.gu_fmt[e], df = (lamq::FmtId)he.dn_fmt[e];
                                    int gs = he.gu_hot_slot[e], ds = he.dn_hot_slot[e];
                                    const auto & gsl = he.gu_slab[gf]; const auto & dsl = he.dn_slab[df];
                                    if (gf == lamq::FMT_RTR2) lamq::rtr2_to_htp_q4_0_ultra(gsl.codes.data() + (size_t)gs * gsl.codes_stride_u32, gsl.scales.data() + (size_t)gs * gsl.scales_stride, eng.luts.rtr2_q4, 1024, 2048, (uint8_t*)eng.htp.pp_gu[slot][c]->data);
                                    else if (gf == lamq::FMT_RTR3) lamq::rtr3_to_htp_q4_0_ultra(gsl.codes.data() + (size_t)gs * gsl.codes_stride_u32, gsl.scales.data() + (size_t)gs * gsl.scales_stride, eng.luts.rtr3_q4, 1024, 2048, (uint8_t*)eng.htp.pp_gu[slot][c]->data);
                                    else if (gf == lamq::FMT_RTR4) lamq::rtr4_to_htp_q4_0_ultra(gsl.codes.data() + (size_t)gs * gsl.codes_stride_u32, gsl.scales.data() + (size_t)gs * gsl.scales_stride, eng.luts.rtr4_q4, 1024, 2048, (uint8_t*)eng.htp.pp_gu[slot][c]->data);
                                    else lamq::rtr_to_htp_q4_0_tiled(gsl.codes.data() + (size_t)gs * gsl.codes_stride_u32, gsl.scales.data() + (size_t)gs * gsl.scales_stride, eng.luts.lut[gf].data(), 1024, 2048, lamq::fmt_bits(gf), (uint8_t*)eng.htp.pp_gu[slot][c]->data);
                                    if (df == lamq::FMT_RTR2) lamq::rtr2_to_htp_q4_0_ultra(dsl.codes.data() + (size_t)ds * dsl.codes_stride_u32, dsl.scales.data() + (size_t)ds * dsl.scales_stride, eng.luts.rtr2_q4, 2048, 512, (uint8_t*)eng.htp.pp_dn[slot][c]->data);
                                    else if (df == lamq::FMT_RTR3) lamq::rtr3_to_htp_q4_0_ultra(dsl.codes.data() + (size_t)ds * dsl.codes_stride_u32, dsl.scales.data() + (size_t)ds * dsl.scales_stride, eng.luts.rtr3_q4, 2048, 512, (uint8_t*)eng.htp.pp_dn[slot][c]->data);
                                    else if (df == lamq::FMT_RTR4) lamq::rtr4_to_htp_q4_0_ultra(dsl.codes.data() + (size_t)ds * dsl.codes_stride_u32, dsl.scales.data() + (size_t)ds * dsl.scales_stride, eng.luts.rtr4_q4, 2048, 512, (uint8_t*)eng.htp.pp_dn[slot][c]->data);
                                    else lamq::rtr_to_htp_q4_0_tiled(dsl.codes.data() + (size_t)ds * dsl.codes_stride_u32, dsl.scales.data() + (size_t)ds * dsl.scales_stride, eng.luts.lut[df].data(), 2048, 512, lamq::fmt_bits(df), (uint8_t*)eng.htp.pp_dn[slot][c]->data);
                                    lamq::unpack_signs_f32(gsl.s_out_bits.data() + (size_t)gs * gsl.sout_stride, gso.data() + (size_t)c * 1024, 1024);
                                    lamq::unpack_signs_f32(dsl.s_in_bits.data() + (size_t)ds * dsl.sin_stride, dsi.data() + (size_t)c * 512, 512);
                                    lamq::unpack_signs_f32(dsl.s_out_bits.data() + (size_t)ds * dsl.sout_stride, dso.data() + (size_t)c * 2048, 2048);
                                }
                            });
                        };
                        transcode(0);
                        auto gv = [&](int) -> lamq::LamqHtpEngine::PpChunkView {
                            return { nc, cnts, xr_ptrs, gso_ptrs, dsi_ptrs, dso_ptrs, ti_ptrs, tw_ptrs };
                        };
                        auto pn = [&](int, int slot, int phase, const std::atomic<bool> *) { if (phase != 0) transcode(slot); };
                        eng.htp.exec_pp_chunks_pipelined(pool, 2, gv, pn, out_b.data());
                    } else {
                        std::vector<int> active;
                        for (int e : hot_ids) if (!exp_toks[e].empty()) active.push_back(e);
                        eng.run_cpu_expert_list(l, active, exp_toks, exp_ws, xr_rev.data(), qa.data(), out_b.data());
                    }
                    t_moe += eng.now_ms() - t0;
                }
            }
            double t0 = eng.now_ms();
            eng.eval_lm_head_argmax(cur_b.data());
            t_lm = eng.now_ms() - t0;
            pool.end_active();
            double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_all0).count();
            std::printf("[stage-bench B=%3d] TOTAL=%7.1f ms (%6.1f tok/s) | HC=%6.1f GDN=%6.1f FA=%5.1f Sh+Rt=%5.1f MoE=%6.1f LM=%4.1f | HTP(dense=%.1f moe=%.1f [gu=%.1f mid=%.1f dn=%.1f out=%.1f])\n",
                        B, tot_ms, B * 1000.0 / tot_ms, t_hc, t_gdn, t_fa, t_shr, t_moe, t_lm,
                        eng.htp.p_dense_ms, eng.htp.p_moe_ms,
                        eng.htp.p_pp_gu_ms, eng.htp.p_pp_mid_ms, eng.htp.p_pp_dn_ms, eng.htp.p_pp_out_ms);
            std::fflush(stdout);
        };
        if (eng.hot_exps[0].is_exl3) {
            std::printf("[build-cache] Native EXL3 cache build complete!\n");
            return 0;
        }
        // Verify rtr2_ultra & rtr3_ultra parity vs CPU!
        {
            const int B_t = 16;
            std::vector<float> x_in(B_t * 2048);
            for (size_t i = 0; i < x_in.size(); ++i) x_in[i] = std::sin(i * 0.017f) * 0.5f;
            const auto & he = eng.hot_exps[0];
            std::vector<float> xr(B_t * 2048), xrv(B_t * 2048);
            std::vector<lamq::QuantActGlobal> qa(B_t);
            for (int t = 0; t < B_t; ++t) {
                lamq::rht_in_f32(x_in.data() + t * 2048, he.gu_s_in.data(), xr.data() + t * 2048, 2048);
                for (int i = 0; i < 2048; ++i) xrv[t * 2048 + i] = xr[t * 2048 + 2047 - i];
                qa[t].quantize(xrv.data() + t * 2048, 2048);
            }
            std::vector<int> tids(B_t); std::vector<float> tws(B_t, 1.0f);
            for (int t = 0; t < B_t; ++t) tids[t] = t;
            pool.begin_active();
            for (int want_f : { (int)lamq::FMT_RTR2, (int)lamq::FMT_RTR3 }) {
                int e0 = -1;
                for (int e = 0; e < 256; ++e) if (he.is_hot(e) && he.gu_fmt[e] == want_f && he.dn_fmt[e] == want_f) { e0 = e; break; }
                if (e0 < 0) continue;
                int gs = he.gu_hot_slot[e0], ds = he.dn_hot_slot[e0];
                const auto & gsl = he.gu_slab[want_f]; const auto & dsl = he.dn_slab[want_f];
                std::vector<float> y_cpu(B_t * 2048, 0.0f), y_htp(B_t * 2048, 0.0f);
                eng.run_one_rtr_expert_cpu(gsl.codes.data() + (size_t)gs * gsl.codes_stride_u32, gsl.scales.data() + (size_t)gs * gsl.scales_stride,
                    gsl.s_out_bits.data() + (size_t)gs * gsl.sout_stride, (lamq::FmtId)want_f,
                    dsl.codes.data() + (size_t)ds * dsl.codes_stride_u32, dsl.scales.data() + (size_t)ds * dsl.scales_stride,
                    dsl.s_in_bits.data() + (size_t)ds * dsl.sin_stride, dsl.s_out_bits.data() + (size_t)ds * dsl.sout_stride, (lamq::FmtId)want_f,
                    xrv.data(), qa.data(), tids.data(), tws.data(), B_t, y_cpu.data());
                if (want_f == lamq::FMT_RTR2) {
                    lamq::rtr2_to_htp_q4_0_ultra(gsl.codes.data() + (size_t)gs * gsl.codes_stride_u32, gsl.scales.data() + (size_t)gs * gsl.scales_stride, eng.luts.rtr2_q4, 1024, 2048, (uint8_t*)eng.htp.pp_gu[0][0]->data);
                    lamq::rtr2_to_htp_q4_0_ultra(dsl.codes.data() + (size_t)ds * dsl.codes_stride_u32, dsl.scales.data() + (size_t)ds * dsl.scales_stride, eng.luts.rtr2_q4, 2048, 512, (uint8_t*)eng.htp.pp_dn[0][0]->data);
                } else {
                    lamq::rtr3_to_htp_q4_0_ultra(gsl.codes.data() + (size_t)gs * gsl.codes_stride_u32, gsl.scales.data() + (size_t)gs * gsl.scales_stride, eng.luts.rtr3_q4, 1024, 2048, (uint8_t*)eng.htp.pp_gu[0][0]->data);
                    lamq::rtr3_to_htp_q4_0_ultra(dsl.codes.data() + (size_t)ds * dsl.codes_stride_u32, dsl.scales.data() + (size_t)ds * dsl.scales_stride, eng.luts.rtr3_q4, 2048, 512, (uint8_t*)eng.htp.pp_dn[0][0]->data);
                }
                float gso[1024], dsi[512], dso[2048];
                lamq::unpack_signs_f32(gsl.s_out_bits.data() + (size_t)gs * gsl.sout_stride, gso, 1024);
                lamq::unpack_signs_f32(dsl.s_in_bits.data() + (size_t)ds * dsl.sin_stride, dsi, 512);
                lamq::unpack_signs_f32(dsl.s_out_bits.data() + (size_t)ds * dsl.sout_stride, dso, 2048);
                int cnts[1] = {B_t};
                const float * xr_p[1] = {xr.data()}, * gso_p[1] = {gso}, * dsi_p[1] = {dsi}, * dso_p[1] = {dso}, * tw_p[1] = {tws.data()};
                const int * ti_p[1] = {tids.data()};
                eng.htp.exec_pp_chunk_rtr(pool, 0, 1, cnts, xr_p, gso_p, dsi_p, dso_p, ti_p, tw_p, y_htp.data(), nullptr);
                double dot = 0, n1 = 0, n2 = 0;
                for (size_t i = 0; i < y_cpu.size(); ++i) { dot += y_cpu[i] * y_htp[i]; n1 += y_cpu[i] * y_cpu[i]; n2 += y_htp[i] * y_htp[i]; }
                std::printf("[ultra-q4-parity] rtr%d Expert %d: cos=%.6f\n", want_f + 1, e0, dot / std::sqrt(n1 * n2));
            }
            pool.end_active();
        }
        bench_B(1, true); // warmup
        bench_B(1, true); // steady-state Decode B=1
        bench_B(6, true); // steady-state Verify B=6
        bench_B(256, true);
        bench_B(512, true);
        bench_B(1024, true);
        return 0;
    }

    // Load exact Qwen4 BPE tokenizer (and optionally bind DFlash2 tensors from GGUF without loading GGUF weights!)
    qc::GgufFile gguf;
    gguf.open(tok_gguf);
    qc::BpeTokenizer tok;
    tok.load(gguf);

    lamq::LamqEagleDrafter eagle;
    qc::Qwen4Dflash2Drafter df2;
    if (!dflash2_path.empty()) {
        if (!spec_k_set) spec_k = 7;
        if (spec_k > 0) {
            const auto * te = gguf.find("token_embd.weight");
            const auto * ow = gguf.find("output.weight");
            if (te && ow && df2.load(dflash2_path, te, ow, pool, df2_vocab)) {
                eng.set_df2_taps(df2.tap_layers());
                std::printf("[lamq-df2] Loaded DFlash2 %s (B=%d, spec_k=%d, conf=%.2f, vocab=%d)\n",
                            dflash2_path.c_str(), df2.block_size(), spec_k, draft_conf, df2.draft_vocab());
            }
        }
    } else if (!drafter_dir.empty()) {
        if (!spec_k_set) spec_k = 3;
        if (spec_k > 0) eagle.load(drafter_dir, eng.luts, pool, max_ctx);
    }

    double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
    size_t rss_mb = read_status_kb("VmRSS:") / 1024;
    size_t anon_mb = read_status_kb("RssAnon:") / 1024;
    size_t swap_mb = read_status_kb("VmSwap:") / 1024;
    double dsp_mb = eng.htp.dsp_total_bytes / 1048576.0;
    std::printf("[snapmoe-lamq] Ready in %.2fs | router=%s | prefetch=%d (cache=%dMB io=%dT O_DIRECT=%d) | PLE_O_DIRECT=%d | Eagle=%d DF2=%d | VmRSS=%zuMB (Anon=%zuMB Swap=%zuMB) | DSP=%.0fMB | TotalPhys=%.0fMB\n",
                load_s, router_mode.c_str(), enable_prefetch ? 1 : 0, cold_cache_mb, io_threads,
                eng.cold_store.using_o_direct ? 1 : 0, eng.ple.using_o_direct ? 1 : 0,
                eagle.ready ? 1 : 0, df2.loaded() ? 1 : 0,
                rss_mb, anon_mb, swap_mb, dsp_mb, rss_mb + dsp_mb);
    std::fflush(stdout);

    auto print_telemetry = [&]() {
        uint64_t hc = eng.stat_hot_calls, cc = eng.stat_cold_calls;
        uint64_t lru_h = eng.cold_store.stat_lru_hits.load();
        uint64_t pf_h  = eng.cold_store.stat_prefetch_hits.load();
        uint64_t pf_i  = eng.cold_store.stat_prefetch_issued.load();
        uint64_t pf_u  = eng.cold_store.stat_prefetch_useful.load();
        uint64_t dr    = eng.cold_store.stat_disk_reads.load();
        double   dmb   = eng.cold_store.stat_disk_bytes.load() / 1048576.0;
        std::printf("[telemetry] hot=%.1f%% (npu_hot=%.1f%%, %llu/%llu) | cold_lru_hit=%llu (prefetch_hit=%llu, pf_useful=%llu/%llu=%.1f%%) | cold_io=%llu reads (%.1fMB) stall=%.0fms | ple_direct=%.1fms (%llu reads, %.1fKB)\n",
                    100.0 * hc / std::max<uint64_t>(1, hc + cc),
                    100.0 * eng.stat_npu_hot_calls / std::max<uint64_t>(1, hc + cc),
                    static_cast<unsigned long long>(hc), static_cast<unsigned long long>(hc + cc),
                    static_cast<unsigned long long>(lru_h), static_cast<unsigned long long>(pf_h),
                    static_cast<unsigned long long>(pf_u), static_cast<unsigned long long>(pf_i),
                    100.0 * pf_u / std::max<uint64_t>(1, pf_i),
                    static_cast<unsigned long long>(dr), dmb, eng.cold_store.stat_stall_ms,
                    eng.ple.total_ms, static_cast<unsigned long long>(eng.ple.disk_reads.load()),
                    eng.ple.disk_bytes.load() / 1024.0);
        std::printf("[profile] htp_dense=%.0fms htp_npu_hot=%.0fms htp_moe=%.0fms (gu=%.0f mid=%.0f dn=%.0f out=%.0f) htp_lm=%.0fms | attn=%.0fms (gdn=%.0f fa=%.0f) moe=%.0fms (ready=%.0f cold=%.0f npu_w=%.0f) hc=%.0fms lm=%.0fms pf=%.0fms (hot_lm=%llu/%llu)\n",
                    eng.htp.p_dense_ms, eng.htp.p_npu_hot_ms, eng.htp.p_moe_ms,
                    eng.htp.p_pp_gu_ms, eng.htp.p_pp_mid_ms, eng.htp.p_pp_dn_ms, eng.htp.p_pp_out_ms, eng.htp.p_lm_ms,
                    eng.prof_attn_ms, eng.prof_gdn_ms, eng.prof_fa_ms, eng.prof_moe_ms, eng.prof_moe_ready_ms, eng.prof_moe_cold_ms, eng.prof_moe_npu_wait_ms,
                    eng.prof_hc_ms, eng.prof_lm_ms, eng.prof_prefetch_ms,
                    static_cast<unsigned long long>(eng.stat_lm_hot_hits),
                    static_cast<unsigned long long>(eng.stat_lm_hot_hits + eng.stat_lm_cold_fallbacks));
    };

    if (bench_pp > 0 || bench_pp_real > 0) {
        const int pp_n = (bench_pp_real > 0) ? bench_pp_real : bench_pp;
        std::vector<int32_t> p;
        if (bench_pp_real > 0) {
            const std::string doc =
                "<|im_start|>user\nAnalyze the following Python implementation of an asynchronous ring buffer, "
                "explain its memory ordering guarantees, identify potential edge cases under high concurrency, "
                "and suggest concrete performance optimizations for ARM64 mobile processors.\n\n"
                "```python\n"
                "from typing import Generic, TypeVar, Optional, List\n"
                "T = TypeVar('T')\n\n"
                "class RingBuffer(Generic[T]):\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        self.capacity = capacity\n"
                "        self.buf: List[Optional[T]] = [None] * capacity\n"
                "        self.head = 0\n"
                "        self.tail = 0\n"
                "        self.size = 0\n\n"
                "    def push(self, item: T) -> bool:\n"
                "        if self.size == self.capacity:\n"
                "            return False\n"
                "        self.buf[self.tail] = item\n"
                "        self.tail = (self.tail + 1) % self.capacity\n"
                "        self.size += 1\n"
                "        return True\n\n"
                "    def pop(self) -> Optional[T]:\n"
                "        if self.size == 0:\n"
                "            return None\n"
                "        item = self.buf[self.head]\n"
                "        self.buf[self.head] = None\n"
                "        self.head = (self.head + 1) % self.capacity\n"
                "        self.size -= 1\n"
                "        return item\n"
                "```\n\n"
                "In addition, consider how a hybrid Mixture-of-Experts language model with Gated DeltaNet "
                "linear attention and full grouped-query attention schedules expert weights between LPDDR5X RAM, "
                "Hexagon HMX NPU local memory, and UFS 4.0 flash storage using direct I/O without polluting the "
                "operating system page cache. Provide mathematical formulas for bandwidth utilization and latency.\n";
            std::vector<int32_t> base_toks = tok.encode(doc);
            p.reserve(pp_n);
            while (static_cast<int>(p.size()) < pp_n) {
                for (int32_t id : base_toks) {
                    p.push_back(id);
                    if (static_cast<int>(p.size()) >= pp_n) break;
                }
            }
        } else {
            p.resize(pp_n);
            for (int i = 0; i < pp_n; ++i) p[i] = 100 + (i * 137) % 10000;
        }
        for (int r = 0; r < 2; ++r) {
            eng.reset_state();
            eng.reset_profile();
            long f0 = read_majflt();
            auto t0 = Clock::now();
            eng.step_batch(p.data(), pp_n, pp_n - 1);
            double dt = std::chrono::duration<double>(Clock::now() - t0).count();
            long f1 = read_majflt();
            size_t r_mb = read_status_kb("VmRSS:") / 1024;
            size_t s_mb = read_status_kb("VmSwap:") / 1024;
            std::printf("[bench-pp%s] run %d: %d tok in %.3fs = %.2f tok/s | VmRSS=%zuMB Swap=%zuMB TotalPhys=%.0fMB majflt=%ld\n",
                        bench_pp_real > 0 ? "-real" : "",
                        r + 1, pp_n, dt, pp_n / std::max(1e-6, dt), r_mb, s_mb, r_mb + dsp_mb, f1 - f0);
            print_telemetry();
            std::fflush(stdout);
        }
        return 0;
    }

    if (serve_mode) {
        lamq::LamqHttpServer::Config scfg;
        scfg.host = host;
        scfg.port = port;
        scfg.alias = alias;
        scfg.spec_k = spec_k;
        scfg.lookup_max_t = lookup_max_t;
        scfg.draft_conf = draft_conf;
        scfg.enable_policy = enable_policy;
        scfg.enable_tree = enable_tree;
        scfg.enable_dyn_vocab = enable_dyn_vocab;
        scfg.default_think = use_think;
        scfg.enable_sys_ckpt = enable_sys_ckpt && (cold_cache_mb >= 512);
        scfg.idle_unload_sec = idle_unload_sec;
        const bool had_df2 = df2.loaded();
        scfg.on_standby_unload = [&]() {
            if (df2.loaded()) df2.unload();
        };
        scfg.on_standby_reload = [&]() -> bool {
            if (had_df2 && !dflash2_path.empty()) {
                const auto * te = gguf.find("token_embd.weight");
                const auto * ow = gguf.find("output.weight");
                if (te && ow && df2.load(dflash2_path, te, ow, pool, df2_vocab)) {
                    eng.set_df2_taps(df2.tap_layers());
                }
            }
            return true;
        };
        lamq::LamqHttpServer server(eng, tok, pool, had_df2 ? &df2 : nullptr, scfg);
        return server.run();
    }

    // Standard Chat / Generation
    std::string full_prompt = prompt;
    if (use_chat) {
        full_prompt = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        if (use_think) full_prompt += "<think>\n";
        else           full_prompt += "<think>\n\n</think>\n\n";
    }
    std::vector<int32_t> prompt_ids = tok.encode(full_prompt);
    if (prompt_ids.empty()) prompt_ids = {785, 3974, 13876};
    const int P = static_cast<int>(prompt_ids.size());

    eng.reset_state();
    eng.reset_profile();
    qc::SuffixDrafterV5 suffix;
    if (df2.loaded()) df2.reset();
    if (eagle.ready) eagle.reset();

    long f0 = read_majflt();
    auto tp0 = Clock::now();
    eng.step_batch(prompt_ids.data(), P, P - 1, /*need_all_hidden=*/eagle.ready);
    if (df2.loaded()) {
        df2.clear_dynamic_tokens();
        if (enable_dyn_vocab) df2.add_dynamic_tokens(prompt_ids.data(), P);
        pool.begin_active();
        df2.update_context(eng.batch_taps().data(), P, 0);
        pool.end_active();
    }
    if (eagle.ready) {
        pool.begin_active();
        std::vector<float> emb(eng.cfg.H), h_tmp(eng.cfg.H);
        for (int i = 0; i + 1 < P; ++i) {
            eng.embed.lookup_one(prompt_ids[i + 1], emb.data());
            eagle.step(pool, emb.data(), eng.batch_hidden()[i].data(), h_tmp.data());
        }
        pool.end_active();
    }
    double pp_s = std::chrono::duration<double>(Clock::now() - tp0).count();
    long f1 = read_majflt();

    int32_t next_id = eng.batch_argmax()[P - 1];
    std::vector<float> cur_h = eng.last_hidden();
    std::vector<int32_t> gen_ids = { next_id };

    std::printf("[prefill] %d tok in %.3fs = %.2f tok/s | VmRSS=%zuMB TotalPhys=%.0fMB majflt=%ld\n",
                P, pp_s, P / std::max(1e-6, pp_s),
                read_status_kb("VmRSS:") / 1024, read_status_kb("VmRSS:") / 1024 + dsp_mb, f1 - f0);
    std::printf("\n--- OUTPUT ---\n");
    {
        std::string s = tok.decode_piece(next_id);
        std::fwrite(s.data(), 1, s.size(), stdout);
        std::fflush(stdout);
    }

    auto is_eos = [&](int32_t id) {
        return id == eng.cfg.eos_id || id == 248044 || id == 248046 || id == 151645;
    };

    eng.reset_profile();
    auto td0 = Clock::now();
    int total_drafted = 0, total_accepted = 0, verify_steps = 0, plain_steps = 0;
    double draft_ms = 0.0, verify_ms = 0.0;
    const bool use_spec = (spec_k > 0) && (df2.loaded() || eagle.ready || lookup_max_t > 0);
    const bool use_policy = enable_policy && df2.loaded();
    LamqDraftPolicy policy(cold_cache_mb, enable_tree && df2.loaded(),
                           std::max(8, std::min(LamqDraftPolicy::kMaxT, lookup_max_t + 1)));
    std::vector<int32_t> hist = prompt_ids;
    if (enable_dyn_vocab && df2.loaded()) df2.add_dynamic_tokens(&next_id, 1);

    while (static_cast<int>(gen_ids.size()) < n_gen && !is_eos(next_id)) {
        if (!use_spec) {
            eng.step_batch(&next_id, 1, 0);
            hist.push_back(next_id);
            next_id = eng.batch_argmax()[0];
            gen_ids.push_back(next_id);
            if (!is_eos(next_id)) {
                std::string s = tok.decode_piece(next_id);
                std::fwrite(s.data(), 1, s.size(), stdout);
                std::fflush(stdout);
            }
            plain_steps++;
            continue;
        }

        const int base_pos = eng.pos();
        const int rem = n_gen - static_cast<int>(gen_ids.size());
        int32_t cand[65];
        cand[0] = next_id;
        int n_draft = 0;
        int tree_split = 0;
        bool used_suffix = false;
        int lk_mlen = 0;
        double step_draft_ms = 0.0;
        decltype(df2)::TreeProposal tp;
        LamqDraftPolicy::Decision dec;

        // Overlap Layer 0..3 cold expert prefetch with speculative drafting window!
        eng.prefetch_early_layers();

        if (use_policy && rem > 1) {
            // Basalt-style Cost-Aware Online-Calibrated 3-Way Arbitration:
            //   Single-Chain DFlash2 vs 2-Branch Tree DFlash2 vs 4-Bucket Suffix Lookup!
            int32_t lk_buf[64];
            int s_n = 0;
            if (lookup_max_t > 0) {
                const int max_lookup = std::min({LamqDraftPolicy::kMaxT - 1, lookup_max_t, rem - 1});
                s_n = suffix.propose(hist, next_id, max_lookup, lk_buf, &lk_mlen, 3);
            }
            const bool strong_lookup = (s_n >= 6 && lk_mlen >= 12);
            const int k_try = std::min({df2.max_drafts(), spec_k, rem - 1});
            if (!strong_lookup && k_try > 0) {
                auto tdr0 = Clock::now();
                pool.begin_active();
                df2.draft_tree(next_id, base_pos, k_try, tp, enable_tree ? 3 : 0);
                pool.end_active();
                step_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                draft_ms += step_draft_ms;
            }
            const int max_df2_B = std::min({df2.max_drafts() + 1, spec_k + 1, rem, 8});
            dec = policy.choose(
                strong_lookup ? nullptr : tp.probs_a, strong_lookup ? 0 : tp.n_a,
                strong_lookup ? nullptr : tp.probs_b, strong_lookup ? 0 : tp.n_b,
                s_n, lk_mlen, max_df2_B);

            if (dec.mode == LamqDraftPolicy::Mode::Lookup && dec.n_a > 0) {
                n_draft = dec.n_a;
                for (int i = 0; i < n_draft; ++i) cand[1 + i] = lk_buf[i];
                used_suffix = true;
            } else if (dec.mode == LamqDraftPolicy::Mode::Df2Chain && dec.n_a > 0) {
                n_draft = dec.n_a;
                for (int i = 0; i < n_draft; ++i) cand[1 + i] = tp.toks_a[i];
            } else if (dec.mode == LamqDraftPolicy::Mode::Df2Tree && dec.n_a > 0 && dec.n_b > 0) {
                tree_split = 1 + dec.n_a;
                n_draft = dec.n_a + dec.n_b;
                for (int i = 0; i < dec.n_a; ++i) cand[1 + i] = tp.toks_a[i];
                for (int i = 0; i < dec.n_b; ++i) cand[tree_split + i] = tp.toks_b[i];
            }
        } else {
            // Legacy static-threshold / Eagle-3 / lookup-only path
            if (lookup_max_t > 0 && rem > 1) {
                const int max_lookup = std::min({63, lookup_max_t, rem - 1});
                int mlen = 0;
                const int s_n = suffix.propose(hist, next_id, max_lookup, cand + 1, &mlen, 3);
                if (s_n > 0 && (!(df2.loaded() || eagle.ready) || (mlen >= 4 && s_n >= 4))) {
                    n_draft = s_n;
                    used_suffix = true;
                    lk_mlen = mlen;
                }
            }
            if (n_draft == 0 && df2.loaded() && rem > 1) {
                const int k_try = std::min({df2.max_drafts(), spec_k, rem - 1});
                auto tdr0 = Clock::now();
                pool.begin_active();
                n_draft = df2.draft(next_id, base_pos, k_try, cand + 1, nullptr, draft_conf);
                pool.end_active();
                step_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                draft_ms += step_draft_ms;
            } else if (n_draft == 0 && eagle.ready && rem > 1) {
                const int k_try = std::min({spec_k, rem - 1, 8});
                auto tdr0 = Clock::now();
                const int e_base = eagle.seen;
                std::vector<float> emb(eng.cfg.H), h_in = cur_h, h_out(eng.cfg.H);
                int32_t tok_in = next_id;
                pool.begin_active();
                for (int k = 0; k < k_try; ++k) {
                    eng.embed.lookup_one(tok_in, emb.data());
                    eagle.step(pool, emb.data(), h_in.data(), h_out.data());
                    int32_t d = eng.eval_lm_head_argmax(h_out.data(), /*allow_cold=*/false);
                    cand[1 + n_draft++] = d;
                    tok_in = d;
                    h_in = h_out;
                }
                pool.end_active();
                eagle.truncate(e_base); // will replay accepted tokens cleanly after verify!
                step_draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
                draft_ms += step_draft_ms;
            }
        }

        if (n_draft == 0) {
            auto tp1 = Clock::now();
            eng.step_batch(&next_id, 1, 0);
            double plain_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp1).count();
            if (use_policy) policy.observe_cost(1, plain_ms, 0.0);
            if (df2.loaded()) { pool.begin_active(); df2.update_context(eng.batch_taps().data(), 1, base_pos); pool.end_active(); }
            if (eagle.ready) {
                pool.begin_active();
                std::vector<float> emb(eng.cfg.H), h_tmp(eng.cfg.H);
                eng.embed.lookup_one(next_id, emb.data());
                eagle.step(pool, emb.data(), cur_h.data(), h_tmp.data());
                pool.end_active();
            }
            cur_h = eng.last_hidden();
            hist.push_back(next_id);
            next_id = eng.batch_argmax()[0];
            gen_ids.push_back(next_id);
            if (enable_dyn_vocab && df2.loaded()) df2.add_dynamic_tokens(&next_id, 1);
            if (!is_eos(next_id)) {
                std::string s = tok.decode_piece(next_id);
                std::fwrite(s.data(), 1, s.size(), stdout);
                std::fflush(stdout);
            }
            plain_steps++;
            continue;
        }

        const int B = 1 + n_draft;
        total_drafted += n_draft;
        auto tv0 = Clock::now();
        eng.begin_spec_verify(B, tree_split);
        eng.step_batch(cand, B, 0);
        double step_verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
        verify_ms += step_verify_ms;
        hist.push_back(next_id);
        verify_steps++;

        int path_idx[65];
        int path_len = 0;
        path_idx[path_len++] = 0;
        int n_acc = 0;
        int32_t bonus = -1;
        bool hit_eos = false;
        bool won_b = false;

        const int32_t pred0 = eng.batch_argmax()[0];
        if (tree_split > 0 && pred0 == cand[tree_split]) {
            // Branch B won at root! Walk Branch B: cand[tree_split .. B-1]
            won_b = true;
            const int n_b = B - tree_split;
            for (int j = 0; j < n_b; ++j) {
                int32_t tok_acc = cand[tree_split + j];
                n_acc++;
                total_accepted++;
                path_idx[path_len++] = tree_split + j;
                hist.push_back(tok_acc);
                if (enable_dyn_vocab && df2.loaded()) df2.add_dynamic_tokens(&tok_acc, 1);
                if (static_cast<int>(gen_ids.size()) < n_gen) {
                    gen_ids.push_back(tok_acc);
                    if (is_eos(tok_acc)) { hit_eos = true; bonus = tok_acc; break; }
                    std::string s = tok.decode_piece(tok_acc);
                    std::fwrite(s.data(), 1, s.size(), stdout);
                }
                int32_t pred_next = eng.batch_argmax()[tree_split + j];
                if (j + 1 < n_b && pred_next == cand[tree_split + j + 1]) {
                    continue;
                } else {
                    bonus = pred_next;
                    break;
                }
            }
        } else {
            // Linear verify OR Branch A walk (cand[1 .. n_main])
            const int n_main = (tree_split > 0) ? (tree_split - 1) : n_draft;
            for (int j = 0; j < n_main; ++j) {
                int32_t pred = eng.batch_argmax()[j];
                if (pred == cand[j + 1]) {
                    n_acc++;
                    total_accepted++;
                    path_idx[path_len++] = j + 1;
                    hist.push_back(pred);
                    if (enable_dyn_vocab && df2.loaded()) df2.add_dynamic_tokens(&pred, 1);
                    if (static_cast<int>(gen_ids.size()) < n_gen) {
                        gen_ids.push_back(pred);
                        if (is_eos(pred)) { hit_eos = true; bonus = pred; break; }
                        std::string s = tok.decode_piece(pred);
                        std::fwrite(s.data(), 1, s.size(), stdout);
                    }
                } else {
                    bonus = pred;
                    break;
                }
            }
            if (!hit_eos && bonus < 0) bonus = eng.batch_argmax()[n_main];
        }

        if (!hit_eos) {
            if (enable_dyn_vocab && df2.loaded()) df2.add_dynamic_tokens(&bonus, 1);
            if (static_cast<int>(gen_ids.size()) < n_gen) {
                gen_ids.push_back(bonus);
                if (!is_eos(bonus)) {
                    std::string s = tok.decode_piece(bonus);
                    std::fwrite(s.data(), 1, s.size(), stdout);
                }
            }
        }
        std::fflush(stdout);

        eng.commit_spec_verify_path(path_idx, path_len);
        if (df2.loaded()) {
            if (won_b) {
                const size_t tap_stride = eng.batch_taps().size() / static_cast<size_t>(B);
                std::vector<float> taps_keep(static_cast<size_t>(path_len) * tap_stride);
                for (int k = 0; k < path_len; ++k) {
                    std::memcpy(taps_keep.data() + static_cast<size_t>(k) * tap_stride,
                                eng.batch_taps().data() + static_cast<size_t>(path_idx[k]) * tap_stride,
                                tap_stride * sizeof(float));
                }
                pool.begin_active();
                df2.update_context(taps_keep.data(), path_len, base_pos);
                pool.end_active();
            } else {
                pool.begin_active();
                df2.update_context(eng.batch_taps().data(), path_len, base_pos);
                pool.end_active();
            }
        }
        if (eagle.ready) {
            pool.begin_active();
            std::vector<float> emb(eng.cfg.H), h_tmp(eng.cfg.H);
            eng.embed.lookup_one(cand[0], emb.data());
            eagle.step(pool, emb.data(), cur_h.data(), h_tmp.data());
            for (int j = 0; j < n_acc; ++j) {
                eng.embed.lookup_one(cand[path_idx[j + 1]], emb.data());
                eagle.step(pool, emb.data(), eng.batch_hidden()[path_idx[j]].data(), h_tmp.data());
            }
            pool.end_active();
        }
        cur_h = eng.batch_hidden()[path_idx[path_len - 1]];
        if (use_policy) {
            if (dec.mode == LamqDraftPolicy::Mode::Df2Tree) {
                policy.observe_df2_tree(tp.probs_a, dec.n_a, tp.probs_b, dec.n_b, won_b, n_acc, step_verify_ms, step_draft_ms);
            } else if (dec.mode == LamqDraftPolicy::Mode::Df2Chain) {
                policy.observe_df2_chain(tp.probs_a, dec.n_a, n_acc, step_verify_ms, step_draft_ms);
            } else if (dec.mode == LamqDraftPolicy::Mode::Lookup) {
                policy.observe_lookup(dec.n_a, lk_mlen, n_acc, step_verify_ms);
            }
        }
        suffix.note_accept(used_suffix ? n_acc : 0);
        next_id = bonus;
    }

    double td_s = std::chrono::duration<double>(Clock::now() - td0).count();
    long f2 = read_majflt();
    int dec_toks = std::max(1, static_cast<int>(gen_ids.size()) - 1);
    size_t r_mb = read_status_kb("VmRSS:") / 1024;
    size_t a_mb = read_status_kb("RssAnon:") / 1024;
    size_t s_mb = read_status_kb("VmSwap:") / 1024;
    std::printf("\n--- END ---\n");
    std::printf("[decode] %d tok in %.3fs = %.2f tok/s | VmRSS=%zuMB (Anon=%zuMB Swap=%zuMB) | DSP=%.0fMB | TotalPhys=%.0fMB | majflt=%ld\n",
                dec_toks, td_s, dec_toks / std::max(1e-6, td_s),
                r_mb, a_mb, s_mb, dsp_mb, r_mb + dsp_mb, f2 - f1);
    if (verify_steps > 0) {
        std::printf("[spec] verify=%d plain=%d | drafted=%d accepted=%d (acc=%.1f%%, avg=%.2f tok/step) | draft=%.0fms verify=%.0fms\n",
                    verify_steps, plain_steps, total_drafted, total_accepted,
                    100.0 * total_accepted / std::max(1, total_drafted),
                    (double)(total_accepted + verify_steps) / std::max(1, verify_steps),
                    draft_ms, verify_ms);
        if (use_policy) {
            std::printf("[spec-policy] chain=%d tree=%d (b_wins=%d) lookup=%d | dyn_vocab=%d | draft_ema=%.1fms scale=%.1fms\n",
                        policy.stat_chain_picks, policy.stat_tree_picks, policy.stat_tree_b_wins,
                        policy.stat_lookup_picks, df2.dynamic_vocab_size(),
                        policy.draft_ms_ema_, policy.scale_);
        }
    }
    print_telemetry();
    return 0;
}
