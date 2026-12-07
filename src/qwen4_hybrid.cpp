// ============================================================================
// SnapMoE Qwen4-35B-A3B Tri-Engine (Hexagon v81 HMX NPU + Adreno 840 GPU
// OpenCL + Oryon Gen 3 CPU) with Strict 4 GB RAM Governor + DFlash2 + Suffix
// ============================================================================
#include "bpe.hpp"
#include "gguf.hpp"
#include "qwen4_engine_hybrid.h"
#include "qwen4_http_server.hpp"
#include "pool.hpp"
#include "qwen4_dflash2.hpp"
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

static size_t read_status_kb(const char *key) {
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

static void pin_process_mid_cores() {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c <= 5; ++c) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static std::string read_file_text(const char *path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: %s -m <qwen4.gguf> [options]\n"
            "  Mode     : --mode cpu|npu|npu-gpu (default: npu-gpu) [--htp-lib ./lib]\n"
            "  Memory   : --ram-mb 2500 (pinned MoE MB; 3600 = full 40L in host RAM; 0 = pure mmap)\n"
            "             [--total-cap-mb 4096] [--evict-streamed] [--ple-cache-mb 0] [--k8v4|--k8v8]\n"
            "  Tuning   : [--threads 6] [--mid-cores] [--htp-dense-b 4] [--htp-moe-b 16]\n"
            "             [--npu-moe-frac 1.0] [--gpu-dec-frac 0.35] [--hot-head-tau 0.90]\n"
            "  SpecDec  : [--dflash2 qwen4-dflash2-q4.pack] [--draft-tap block-input|output]\n"
            "             [--spec-k 7] [--draft-conf 0.35] [--df2-vocab 32768] [--lookup-max-t 32]\n"
            "  Run      : [-p <prompt>|-f <file>] [--chat] [-n 128] [-c 8192]\n"
            "             [--bench-pp 256] [--test-parity] [--serve --host 127.0.0.1 --port 18081]\n",
            argv[0]);
        return 1;
    }

    std::string model_path, dflash2_path, prompt = "Write a clean Python quicksort function with an example.", prompt_file;
    std::string mode = "npu-gpu", htp_lib = "./lib", host = "127.0.0.1", alias = "qwen4-35b-a3b", draft_tap = "block-input";
    int threads = 6, n_gen = 128, max_ctx = 8192, bench_pp = 0, port = 18081;
    int ram_mb = 2500, total_cap_mb = 0, htp_dense_b = 4, htp_moe_b = 16, ple_cache_mb = 0;
    int spec_k = 7, df2_vocab = 32768, lookup_max_t = 32;
    float npu_moe_frac = 1.0f, gpu_dec_frac = 0.35f, draft_conf = 0.35f, hot_head_tau = 0.90f;
    bool use_chat = false, mid_cores = false, test_parity = false, serve_mode = false;
    bool kv_k8v4 = true, evict_streamed = false, pack_dense = false;

    for (int i = 1; i < argc; ++i) {
        if      (!std::strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!std::strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!std::strcmp(argv[i], "-f") && i + 1 < argc) prompt_file = argv[++i];
        else if (!std::strcmp(argv[i], "-n") && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-c") && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!std::strcmp(argv[i], "--htp-lib") && i + 1 < argc) htp_lib = argv[++i];
        else if (!std::strcmp(argv[i], "--ram-mb") && i + 1 < argc) ram_mb = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--total-cap-mb") && i + 1 < argc) total_cap_mb = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--htp-dense-b") && i + 1 < argc) htp_dense_b = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--htp-moe-b") && i + 1 < argc) htp_moe_b = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--npu-moe-frac") && i + 1 < argc) npu_moe_frac = std::strtof(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--gpu-dec-frac") && i + 1 < argc) gpu_dec_frac = std::strtof(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--dflash2") && i + 1 < argc) dflash2_path = argv[++i];
        else if (!std::strcmp(argv[i], "--draft-tap") && i + 1 < argc) draft_tap = argv[++i];
        else if (!std::strcmp(argv[i], "--spec-k") && i + 1 < argc) spec_k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--draft-conf") && i + 1 < argc) draft_conf = std::strtof(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--df2-vocab") && i + 1 < argc) df2_vocab = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--lookup-max-t") && i + 1 < argc) lookup_max_t = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--hot-head-tau") && i + 1 < argc) hot_head_tau = std::strtof(argv[++i], nullptr);
        else if (!std::strcmp(argv[i], "--ple-cache-mb") && i + 1 < argc) ple_cache_mb = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bench-pp") && i + 1 < argc) bench_pp = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!std::strcmp(argv[i], "--port") && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--alias") && i + 1 < argc) alias = argv[++i];
        else if (!std::strcmp(argv[i], "--chat")) use_chat = true;
        else if (!std::strcmp(argv[i], "--mid-cores")) mid_cores = true;
        else if (!std::strcmp(argv[i], "--test-parity")) test_parity = true;
        else if (!std::strcmp(argv[i], "--serve")) serve_mode = true;
        else if (!std::strcmp(argv[i], "--k8v8")) kv_k8v4 = false;
        else if (!std::strcmp(argv[i], "--k8v4")) kv_k8v4 = true;
        else if (!std::strcmp(argv[i], "--evict-streamed")) evict_streamed = true;
        else if (!std::strcmp(argv[i], "--no-evict-streamed")) evict_streamed = false;
        else if (!std::strcmp(argv[i], "--pack-dense")) pack_dense = true;
    }

    if (model_path.empty()) { std::fprintf(stderr, "Missing -m <qwen4.gguf>\n"); return 1; }
    if (!prompt_file.empty()) prompt = read_file_text(prompt_file.c_str());
    if (mid_cores) pin_process_mid_cores();

    using Clock = std::chrono::steady_clock;
    auto t_load0 = Clock::now();

    qc::GgufFile gguf;
    gguf.open(model_path);

    qc::EngineOptions opts;
    opts.max_ctx = max_ctx;
    opts.kv_k8v4 = kv_k8v4;
    opts.ple_cache_mib = ple_cache_mb;
    opts.hot_head_tau = hot_head_tau;
    opts.lookup_max_t = lookup_max_t;
    // Never duplicate 950 MB dense weights in CPU PackedQ4_0 when HTP0 NPU holds them!
    opts.pack_dense = (mode == "cpu") ? pack_dense : false;
    opts.pack_lm_head = false;
    opts.use_adreno_prefill = false;

    qc::ThreadPool pool(threads);
    qc::Qwen4ExpEngine eng(gguf, pool, opts);

    qc::Qwen4ExpEngine::HybridConfig hcfg;
    hcfg.use_htp = (mode == "npu" || mode == "npu-gpu");
    hcfg.use_gpu = (mode == "npu-gpu");
    hcfg.htp_lib = htp_lib;
    hcfg.ram_mb = ram_mb;
    hcfg.total_cap_mb = total_cap_mb;
    hcfg.htp_dense_min_b = htp_dense_b;
    hcfg.htp_moe_min_b = htp_moe_b;
    hcfg.npu_moe_frac = npu_moe_frac;
    hcfg.gpu_dec_frac = gpu_dec_frac;
    hcfg.evict_streamed = evict_streamed;
    eng.init_hybrid(hcfg);

    qc::BpeTokenizer tok;
    tok.load(gguf);

    qc::Qwen4Dflash2Drafter df2;
    if (!dflash2_path.empty() && spec_k > 0) {
        auto td0 = Clock::now();
        if (df2.load(dflash2_path, eng.tok_embd_tensor(), eng.output_tensor(), pool, df2_vocab)) {
            const bool blk_in = (draft_tap == "block-input" || draft_tap == "block_input" || draft_tap == "block");
            eng.set_df2_taps(df2.tap_layers(), blk_in);
            double d_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
            std::printf("[qwen4-df2] Loaded %s in %.1f ms (B=%d, spec_k=%d, conf=%.2f, tap=%s, vocab=%d, prepack=%d)\n",
                        dflash2_path.c_str(), d_ms, df2.block_size(), spec_k, draft_conf,
                        blk_in ? "block-input" : "output", df2.draft_vocab(), df2.prepacked() ? 1 : 0);
        }
    }

    double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
    size_t rss_mb = read_status_kb("VmRSS:") / 1024;
    size_t anon_mb = read_status_kb("RssAnon:") / 1024;
    size_t swap_mb = read_status_kb("VmSwap:") / 1024;
    double dsp_mb = eng.dsp_bytes() / 1048576.0;
    std::printf("[snapmoe-qwen4] Ready in %.2fs | mode=%s | HTP=%d(%.0fMB) CL=%d | pin=%d/%dL | DF2=%d | lookup=%d | VmRSS=%zuMB (Anon=%zuMB Swap=%zuMB) | TotalPhys=%.0fMB\n",
                load_s, mode.c_str(), eng.htp_ready() ? 1 : 0, dsp_mb, eng.cl_ready() ? 1 : 0,
                eng.pinned_layers(), eng.config().n_layer, df2.loaded() ? 1 : 0, lookup_max_t,
                rss_mb, anon_mb, swap_mb, rss_mb + dsp_mb);
    std::fflush(stdout);

    if (test_parity) {
        // Exact numerical parity check: compare NPU/GPU hybrid logits against pure CPU reference!
        std::vector<int32_t> seq = {785, 3974, 13876, 39185, 34208, 916, 11, 220};
        eng.reset_state();
        eng.step_batch(seq.data(), static_cast<int>(seq.size()), 0);
        auto got_logits = eng.batch_logits();

        // Compare against pure CPU step_batch on a fresh CPU-only instance
        qc::EngineOptions copts = opts;
        copts.pack_dense = false;
        qc::Qwen4ExpEngine ref_eng(gguf, pool, copts);
        ref_eng.reset_state();
        ref_eng.step_batch(seq.data(), static_cast<int>(seq.size()), 0);
        auto ref_logits = ref_eng.batch_logits();

        float max_diff = 0.0f;
        int top1_match = 0;
        for (size_t i = 0; i < seq.size(); ++i) {
            int rt = ref_eng.argmax_vec(ref_logits[i]);
            int gt = eng.argmax_vec(got_logits[i]);
            if (rt == gt) top1_match++;
            float md = 0.0f;
            for (size_t v = 0; v < ref_logits[i].size(); ++v) {
                if (ref_logits[i][v] > -1e20f && got_logits[i][v] > -1e20f)
                    md = std::max(md, std::fabs(ref_logits[i][v] - got_logits[i][v]));
            }
            max_diff = std::max(max_diff, md);
            std::printf("  [parity] pos=%zu: ref_top=%d got_top=%d max_abs_diff=%.5f\n", i, rt, gt, md);
        }
        std::printf("[parity] SUMMARY: %d/%zu Top-1 match | max_abs_diff=%.5f\n", top1_match, seq.size(), max_diff);
        return (top1_match == (int)seq.size()) ? 0 : 1;
    }

    if (serve_mode) {
        qc::QuantaHttpServer<qc::Qwen4ExpEngine> server(
            eng, tok, alias, max_ctx, "", "", nullptr, &pool,
            spec_k, 0.0f, nullptr, lookup_max_t,
            df2.loaded() ? &df2 : nullptr, draft_conf);
        return server.run(host, port);
    }

    if (bench_pp > 0) {
        std::vector<int32_t> p(static_cast<size_t>(bench_pp));
        for (int i = 0; i < bench_pp; ++i) p[i] = 100 + (i * 137) % 10000;
        for (int r = 0; r < 2; ++r) {
            eng.reset_state();
            eng.reset_hybrid_profile();
            long f0 = read_majflt();
            auto t0 = Clock::now();
            eng.step_batch(p.data(), bench_pp, bench_pp - 1);
            double dt = std::chrono::duration<double>(Clock::now() - t0).count();
            long f1 = read_majflt();
            size_t r_mb = read_status_kb("VmRSS:") / 1024;
            size_t s_mb = read_status_kb("VmSwap:") / 1024;
            std::printf("[bench-pp] run %d: %d tok in %.3fs = %.2f tok/s (htp_dense=%.0fms htp_moe=%.0fms htp_lm=%.0fms) | VmRSS=%zuMB Swap=%zuMB TotalPhys=%.0fMB majflt=%ld\n",
                        r + 1, bench_pp, dt, bench_pp / std::max(1e-6, dt),
                        eng.htp_dense_ms(), eng.htp_moe_ms(), eng.htp_lm_ms(),
                        r_mb, s_mb, r_mb + dsp_mb, f1 - f0);
            std::fflush(stdout);
        }
        return 0;
    }

    // Standard generation with DFlash2 + SuffixDrafterV5!
    std::string full_prompt = use_chat
        ? ("<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        : prompt;
    std::vector<int32_t> prompt_ids = tok.encode(full_prompt);
    if (prompt_ids.empty()) prompt_ids = {785, 3974, 13876};
    const int P = static_cast<int>(prompt_ids.size());

    eng.reset_state();
    eng.reset_hybrid_profile();
    qc::SuffixDrafterV5 suffix;
    if (df2.loaded()) df2.reset();

    long f0 = read_majflt();
    auto tp0 = Clock::now();
    eng.step_batch(prompt_ids.data(), P, P - 1);
    if (df2.loaded()) df2.update_context(eng.batch_taps().data(), P, 0);
    double pp_s = std::chrono::duration<double>(Clock::now() - tp0).count();
    long f1 = read_majflt();

    int32_t next_id = eng.argmax_logit();
    std::vector<int32_t> gen_ids;
    gen_ids.push_back(next_id);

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
        return id == eng.config().ple_eos_token_id || id == 248044 || id == 248046 || id == 151645;
    };

    eng.reset_hybrid_profile();
    auto td0 = Clock::now();
    int total_drafted = 0, total_accepted = 0, verify_steps = 0, plain_steps = 0, suffix_rds = 0, df2_rds = 0;
    double df2_draft_ms = 0.0, df2_ctx_ms = 0.0, verify_ms = 0.0;
    const bool use_spec = (spec_k > 0) && (df2.loaded() || lookup_max_t > 0);
    std::vector<int32_t> hist = prompt_ids;

    while (static_cast<int>(gen_ids.size()) < n_gen && !is_eos(next_id)) {
        if (!use_spec) {
            eng.step(next_id, true);
            hist.push_back(next_id);
            next_id = eng.argmax_logit();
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
        bool used_suffix = false;

        if (lookup_max_t > 0 && rem > 1) {
            const int max_lookup = std::min({63, lookup_max_t, rem - 1});
            int mlen = 0;
            const int s_n = suffix.propose(hist, next_id, max_lookup, cand + 1, &mlen, 3);
            if (s_n > 0 && (!df2.loaded() || (mlen >= 4 && s_n >= 4))) {
                n_draft = s_n;
                used_suffix = true;
                ++suffix_rds;
            }
        }
        if (n_draft == 0 && df2.loaded() && rem > 1) {
            const int k_try = std::min({df2.max_drafts(), spec_k, rem - 1});
            auto tdr0 = Clock::now();
            n_draft = df2.draft(next_id, base_pos, k_try, cand + 1, nullptr, draft_conf);
            df2_draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdr0).count();
            if (n_draft > 0) ++df2_rds;
        }

        if (n_draft == 0) {
            eng.step(next_id, true);
            if (df2.loaded()) {
                auto tc0 = Clock::now();
                df2.update_context(eng.last_tap().data(), 1, base_pos);
                df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
            }
            hist.push_back(next_id);
            next_id = eng.argmax_logit();
            gen_ids.push_back(next_id);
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
        eng.begin_spec_verify(B);
        eng.step_batch(cand, B, 0);
        verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
        hist.push_back(next_id);
        verify_steps++;

        int n_acc = 0;
        int32_t bonus = -1;
        bool hit_eos = false;
        for (int j = 0; j < n_draft; ++j) {
            int32_t pred = eng.argmax_vec(eng.batch_logits()[j]);
            if (pred == cand[j + 1]) {
                n_acc++;
                total_accepted++;
                hist.push_back(pred);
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
        if (!hit_eos) {
            if (bonus < 0) bonus = eng.argmax_vec(eng.batch_logits()[n_draft]);
            if (static_cast<int>(gen_ids.size()) < n_gen) {
                gen_ids.push_back(bonus);
                if (!is_eos(bonus)) {
                    std::string s = tok.decode_piece(bonus);
                    std::fwrite(s.data(), 1, s.size(), stdout);
                }
            }
        }
        std::fflush(stdout);

        auto tc_v = Clock::now();
        eng.commit_spec_verify(1 + n_acc);
        verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc_v).count();
        if (df2.loaded()) {
            auto tc0 = Clock::now();
            df2.update_context(eng.batch_taps().data(), 1 + n_acc, base_pos);
            df2_ctx_ms += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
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
    std::printf("[decode] %d tok in %.3fs = %.2f tok/s | VmRSS=%zuMB (Anon=%zuMB Swap=%zuMB) | TotalPhys=%.0fMB | majflt=%ld\n",
                dec_toks, td_s, dec_toks / std::max(1e-6, td_s),
                r_mb, a_mb, s_mb, r_mb + dsp_mb, f2 - f1);
    if (verify_steps > 0) {
        std::printf("[spec] verify=%d (df2=%d suffix=%d) plain=%d | drafted=%d accepted=%d (acc=%.1f%%, avg=%.2f tok/step) | df2_draft=%.0fms df2_ctx=%.0fms verify=%.0fms | htp_dense=%.0fms htp_moe=%.0fms htp_lm=%.0fms\n",
                    verify_steps, df2_rds, suffix_rds, plain_steps, total_drafted, total_accepted,
                    100.0 * total_accepted / std::max(1, total_drafted),
                    (double)(total_accepted + verify_steps) / std::max(1, verify_steps),
                    df2_draft_ms, df2_ctx_ms, verify_ms, eng.htp_dense_ms(), eng.htp_moe_ms(), eng.htp_lm_ms());
    }
    return 0;
}
