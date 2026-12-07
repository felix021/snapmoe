#pragma once

#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "inkling2.hpp"
#include "kernels.hpp"
#include "pool.hpp"
#include "qwen4_htp.h"
#include "qwen4_opencl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace qc {

struct Qwen4ExpConfig {
    int n_layer = 40;
    int n_embd = 2048;
    int n_head = 16;
    int n_head_kv = 2;
    int n_head_dim = 256;
    int n_rot = 64;
    int n_ff_exp = 512;
    int n_ff_shexp = 512;
    int n_expert = 128;
    int n_expert_used = 8;
    int hc_count = 4;
    int hc_lr = 256;
    int ssm_d_state = 128;
    int ssm_n_group = 16;
    int ssm_dt_rank = 32;
    int ssm_conv_k = 4;
    int n_vocab = 248320;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;

    // PLE n-gram hash table (TENSOR_READ_LAZY via direct pread -> 0 MB RAM!)
    bool has_ple = false;
    int ple_layer = -1;
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_n_heads = 16;
    int ple_head_dim = 128;
    int ple_conv_k = 4;
    int32_t ple_eos_token_id = 248044;
    std::vector<uint64_t> ple_mults;
    std::vector<uint64_t> ple_offsets;
    std::vector<uint64_t> ple_vsizes;

    std::vector<bool> is_recr; // true = Gated DeltaNet linear attention, false = full attention
};

struct Qwen4Layer {
    bool is_recr = true;
    bool is_ple = false;

    // Hyper-connections (attn & ffn)
    const TensorInfo * hc_attn_norm = nullptr;
    const TensorInfo * hc_attn_up = nullptr;
    const TensorInfo * hc_attn_down_inject = nullptr;
    const TensorInfo * hc_attn_down = nullptr;
    const TensorInfo * hc_attn_inject = nullptr;

    const TensorInfo * hc_ffn_norm = nullptr;
    const TensorInfo * hc_ffn_up = nullptr;
    const TensorInfo * hc_ffn_down_inject = nullptr;
    const TensorInfo * hc_ffn_down = nullptr;
    const TensorInfo * hc_ffn_inject = nullptr;

    // Gated DeltaNet (linear attention)
    const TensorInfo * wqkv_z = nullptr;
    const TensorInfo * ssm_conv1d = nullptr;
    const TensorInfo * ssm_dt = nullptr;
    const TensorInfo * ssm_a = nullptr;
    const TensorInfo * ssm_beta_alpha = nullptr;
    const TensorInfo * ssm_norm = nullptr;
    const TensorInfo * ssm_out = nullptr;

    // Full Attention (QSA / GQA with interleaved Q+Gate)
    const TensorInfo * wq = nullptr;
    const TensorInfo * wk = nullptr;
    const TensorInfo * wv = nullptr;
    const TensorInfo * wo = nullptr;
    const TensorInfo * q_norm = nullptr;
    const TensorInfo * k_norm = nullptr;

    // PLE projections (layer 1 only)
    const TensorInfo * ple_key = nullptr;
    const TensorInfo * ple_value = nullptr;
    const TensorInfo * ple_norm_key = nullptr;
    const TensorInfo * ple_norm_query = nullptr;
    const TensorInfo * ple_norm_conv = nullptr;
    const TensorInfo * ple_conv1d = nullptr;

    // MoE + Shared Expert
    const TensorInfo * ffn_gate_inp = nullptr;
    const TensorInfo * ffn_gate_exps = nullptr;
    const TensorInfo * ffn_up_exps = nullptr;
    const TensorInfo * ffn_down_exps = nullptr;
    const TensorInfo * ffn_gate_inp_shexp = nullptr;
    const TensorInfo * ffn_gate_shexp = nullptr;
    const TensorInfo * ffn_up_shexp = nullptr;
    const TensorInfo * ffn_down_shexp = nullptr;
};

class Qwen4ExpEngine {
public:
    Qwen4ExpEngine(const GgufFile & gguf, ThreadPool & pool, const EngineOptions & opts)
        : gguf_(gguf), pool_(pool), opts_(opts) {
        load_config();
        load_tensors();
        init_buffers();
        if (gguf_.has_prepacked_q4_4r()) {
            attach_prepacked_q4_weights();
        } else if (opts_.pack_dense) {
            pack_dense_q4_weights();
        }
        // Reclaim cold [65536..248039] tail (~200 MiB) of output.weight from OS page cache when Hot-64K head is active!
        if (opts_.hot_head_tau > 0.0f && output_ && output_ != tok_embd_ && cfg_.n_vocab > 65536) {
            const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            const size_t rs = output_->row_bytes();
            const size_t hot_off = static_cast<size_t>(65536) * rs;
            const size_t sp_off  = static_cast<size_t>(std::min(cfg_.n_vocab, 248040)) * rs;
            if (sp_off > hot_off + 2 * ps) {
                const uintptr_t a0 = (reinterpret_cast<uintptr_t>(output_->data) + hot_off + ps - 1) & ~(ps - 1);
                const uintptr_t a1 = (reinterpret_cast<uintptr_t>(output_->data) + sp_off) & ~(ps - 1);
                if (a1 > a0) {
                    const size_t clen = a1 - a0;
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                    if (gguf_.fd() >= 0) {
                        const off_t foff = static_cast<off_t>(gguf_.tensor_file_offset(*output_) + (a0 - reinterpret_cast<uintptr_t>(output_->data)));
                        ::posix_fadvise(gguf_.fd(), foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                    }
#endif
                }
            }
        }
    }

    ~Qwen4ExpEngine() {
        for (auto & kv : packed_q4_) {
            if (kv.second.vk_uma.buf) vk_.free_uma(kv.second.vk_uma);
        }
    }

    bool adreno_active() const { return adreno_uma_count_ > 0; }
    bool prepacked_q4() const { return prepacked_q4_active_; }
    struct HybridConfig {
        bool use_htp = false;
        bool use_gpu = false;
        std::string htp_lib = "./lib";
        int ram_mb = 2500;           // anti-evict MoE RAM budget (MB); 0 = pure mmap
        int total_cap_mb = 0;        // strict VmRSS+DSP watermark cap (MB); 0 = disabled
        int htp_dense_min_b = 4;     // min B to dispatch Dense projections to Hexagon HTP0
        int htp_moe_min_b = 16;      // min B to dispatch Ping-Pong MoE to Hexagon HTP0
        float npu_moe_frac = 1.0f;   // Prefill MoE share on NPU vs Adreno GPU
        float gpu_dec_frac = 0.35f;  // Decode/Verify MoE share on Adreno GPU vs CPU
        bool evict_streamed = false; // Force MADV_DONTNEED tail layers immediately after use
    };

    static size_t read_self_rss_mb() {
        FILE * f = std::fopen("/proc/self/statm", "r");
        if (!f) return 0;
        unsigned long sz = 0, rss = 0;
        if (std::fscanf(f, "%lu %lu", &sz, &rss) != 2) rss = 0;
        std::fclose(f);
        return (static_cast<size_t>(rss) * 4096ull) / (1024ull * 1024ull);
    }

    void maybe_enforce_ram_cap(bool is_prefill, int just_finished_layer = -1) {
        if (hcfg_.total_cap_mb <= 0 || pin_layers_ >= cfg_.n_layer) return;
        const size_t rss_mb = read_self_rss_mb();
        const size_t dsp_mb = htp_.dsp_total_bytes / (1024ull * 1024ull);
        const size_t margin = is_prefill ? 140 : 96;
        if (rss_mb + dsp_mb + margin <= static_cast<size_t>(hcfg_.total_cap_mb)) return;
        if (is_prefill && just_finished_layer >= pin_layers_) {
            const auto & ly = layers_[just_finished_layer];
            gguf_.drop_tensor_page_cache(*ly.ffn_gate_exps);
            gguf_.drop_tensor_page_cache(*ly.ffn_up_exps);
            gguf_.drop_tensor_page_cache(*ly.ffn_down_exps);
            // If still above watermark, sweep earlier unpinned layers too
            if (read_self_rss_mb() + dsp_mb + 64 > static_cast<size_t>(hcfg_.total_cap_mb)) {
                for (int k = pin_layers_; k < just_finished_layer; ++k) {
                    gguf_.drop_tensor_page_cache(*layers_[k].ffn_gate_exps);
                    gguf_.drop_tensor_page_cache(*layers_[k].ffn_up_exps);
                    gguf_.drop_tensor_page_cache(*layers_[k].ffn_down_exps);
                }
            }
            return;
        }
        // Decode/Verify watermark sweep: evict half of the unpinned tail in rotating order
        // so hot experts in the other half stay warm while staying strictly under total_cap_mb!
        const int n_tail = cfg_.n_layer - pin_layers_;
        const int half = std::max(1, (n_tail + 1) / 2);
        for (int i = 0; i < half; ++i) {
            int l = pin_layers_ + ((evict_cursor_ + i) % n_tail);
            gguf_.drop_tensor_page_cache(*layers_[l].ffn_gate_exps);
            gguf_.drop_tensor_page_cache(*layers_[l].ffn_up_exps);
            gguf_.drop_tensor_page_cache(*layers_[l].ffn_down_exps);
        }
        evict_cursor_ = (evict_cursor_ + half) % n_tail;
    }

    bool init_hybrid(const HybridConfig & hc) {
        hcfg_ = hc;
        moe_g_ptr_.resize(cfg_.n_layer);
        moe_u_ptr_.resize(cfg_.n_layer);
        moe_d_ptr_.resize(cfg_.n_layer);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            moe_g_ptr_[l] = layers_[l].ffn_gate_exps->data;
            moe_u_ptr_[l] = layers_[l].ffn_up_exps->data;
            moe_d_ptr_[l] = layers_[l].ffn_down_exps->data;
        }

        // 1. Initialize Hexagon v81 HMX NPU (uploads ALL 40L Dense + F16 Router + Hot-64K LM Head + PingPong)
        if (hcfg_.use_htp) {
            htp_.init(hcfg_.htp_lib.c_str(), const_cast<GgufFile &>(gguf_), pool_,
                      cfg_.n_layer, cfg_.n_embd, cfg_.n_ff_exp, cfg_.n_expert, output_, 65536);
        }

        // 2. Initialize Adreno 840 OpenCL FIRST so pinned MoE layers allocate into TRUE zero-copy shared UMA!
        bool cl_ok = false;
        if (hcfg_.use_gpu) {
            cl_ok = cl_.init(cfg_.n_layer, cfg_.n_embd, cfg_.n_ff_exp, 2048);
            if (cl_ok) gpu_worker_.start();
        }

        // 3. Anti-Evict MoE Layer Pinner under strict RAM cap (0 MB GPU duplication via CL_MEM_ALLOC_HOST_PTR UMA!)
        pin_layers_ = 0;
        if (hcfg_.ram_mb > 0 && gguf_.fd() >= 0) {
            const size_t lbytes = layers_[0].ffn_gate_exps->total_bytes()
                                + layers_[0].ffn_up_exps->total_bytes()
                                + layers_[0].ffn_down_exps->total_bytes();
            const size_t budget = static_cast<size_t>(hcfg_.ram_mb) * 1024ull * 1024ull;
            pin_layers_ = std::min(cfg_.n_layer, static_cast<int>(budget / std::max<size_t>(1, lbytes)));
            pinned_moe_.resize(pin_layers_);
            const int fd = gguf_.fd();
            int uma_cnt = 0;
            pool_.begin_active();
            for (int l = 0; l < pin_layers_; ++l) {
                const auto & ly = layers_[l];
                const size_t gb = ly.ffn_gate_exps->total_bytes();
                const size_t ub = ly.ffn_up_exps->total_bytes();
                const size_t db = ly.ffn_down_exps->total_bytes();
                uint8_t * gp_w = nullptr, * up_w = nullptr, * dp_w = nullptr;
                bool use_uma = cl_ok && cl_.alloc_uma_layer(l, gb, ub, db, gp_w, up_w, dp_w);
                if (!use_uma) {
                    pinned_moe_[l].resize(gb + ub + db);
                    gp_w = pinned_moe_[l].data();
                    up_w = gp_w + gb;
                    dp_w = up_w + ub;
                }
                const off_t goff = static_cast<off_t>(gguf_.tensor_file_offset(*ly.ffn_gate_exps));
                const off_t uoff = static_cast<off_t>(gguf_.tensor_file_offset(*ly.ffn_up_exps));
                const off_t doff = static_cast<off_t>(gguf_.tensor_file_offset(*ly.ffn_down_exps));
                auto pread_all = [&](uint8_t * p, size_t n, off_t o) {
                    size_t done = 0;
                    while (done < n) {
                        ssize_t r = ::pread(fd, p + done, n - done, o + static_cast<off_t>(done));
                        if (r <= 0) break;
                        done += static_cast<size_t>(r);
                    }
                };
                pool_.parallel_steal(3, 1, [&](int s0, int s1) {
                    for (int s = s0; s < s1; ++s) {
                        if (s == 0) pread_all(gp_w, gb, goff);
                        else if (s == 1) pread_all(up_w, ub, uoff);
                        else             pread_all(dp_w, db, doff);
                    }
                });
                if (use_uma) {
                    cl_.commit_uma_layer(l, gb, ub, db, moe_g_ptr_[l], moe_u_ptr_[l], moe_d_ptr_[l]);
                    uma_cnt++;
                } else {
                    moe_g_ptr_[l] = gp_w;
                    moe_u_ptr_[l] = up_w;
                    moe_d_ptr_[l] = dp_w;
                }
                // Evict duplicate file page cache immediately!
                gguf_.drop_tensor_page_cache(*ly.ffn_gate_exps);
                gguf_.drop_tensor_page_cache(*ly.ffn_up_exps);
                gguf_.drop_tensor_page_cache(*ly.ffn_down_exps);
            }
            pool_.end_active();
            std::printf("[qwen4-ram] Pinned %d/%d MoE layers (%.1f MB, %dL zero-copy GPU UMA) into anti-evict RAM (tail %dL streamed from UFS)\n",
                        pin_layers_, cfg_.n_layer, (pin_layers_ * lbytes) / 1048576.0, uma_cnt, cfg_.n_layer - pin_layers_);
        }
        return true;
    }

    size_t dsp_bytes() const { return htp_.dsp_total_bytes; }
    bool htp_ready() const { return htp_.ready; }
    bool cl_ready() const { return cl_.ready; }
    int pinned_layers() const { return pin_layers_; }
    void reset_hybrid_profile() { htp_.reset_prof(); }
    double htp_dense_ms() const { return htp_.p_dense_ms; }
    double htp_moe_ms() const { return htp_.p_moe_htp_ms; }
    double htp_lm_ms() const { return htp_.p_lm_ms; }

    int packed_q4_count() const { return static_cast<int>(packed_q4_.size()); }

    const Qwen4ExpConfig & config() const { return cfg_; }
    int pos() const { return pos_; }
    const TensorInfo * tok_embd_tensor() const { return tok_embd_; }
    const TensorInfo * output_tensor() const { return output_; }
    const std::vector<float> & logits() const { return logits_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<float> & last_res_hc() const { return res_hc_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<std::vector<float>> & batch_res_hc() const { return batch_res_hc_; }
    const std::vector<std::vector<float>> & chunk_hidden() const { return batch_hidden_; }
    const std::vector<int32_t> & tok_history() const { return tok_history_; }
    const StepProfile & profile() const { return prof_; }
    void reset_profile() { prof_ = {}; }

    // Wave 9: DFlash2 Tap Capture Hooks (output = mean(res_hc) after layer r; block-input = cur_b at layer r+1)
    void set_df2_taps(const std::vector<int> & req_layers, bool block_input = false) {
        df2_tap_slot_.assign(cfg_.n_layer, -1);
        df2_tap_block_input_ = block_input;
        df2_n_taps_ = 0;
        for (int r : req_layers) {
            const int l = block_input ? (r + 1) : r;
            if (l >= 0 && l < cfg_.n_layer) {
                df2_tap_slot_[l] = df2_n_taps_++;
            }
        }
        last_tap_.assign(static_cast<size_t>(df2_n_taps_) * cfg_.n_embd, 0.0f);
    }
    int df2_n_taps() const { return df2_n_taps_; }
    const std::vector<float> & last_tap() const { return last_tap_; }
    const std::vector<float> & batch_taps() const { return batch_taps_; } // flat [n_tokens][df2_n_taps * n_embd]

    // Wave 8: Zero-60MB-Copy Speculative Verification (0 MB snapshot memcpy + -63 MiB RAM saved!)
    // During spec_recording_, run_deltanet_batch evaluates all B tokens against thread-local 64 KB S_tmp
    // without mutating ssm_state_ or ssm_conv_state_. commit_spec_verify(n_acc) then advances both states
    // in-place ONCE for only the n_acc accepted tokens in a single parallel barrier.
    void begin_spec_verify(int B) {
        spec_recording_ = true;
        spec_B_ = B;
        spec_pos_ = pos_;
        spec_tok_len_ = tok_history_.size();
        spec_ple_hist_pos_ = ple_hist_pos_;
        if (cfg_.has_ple) spec_ple_hist_ = ple_conv_hist_;
        spec_rec_conv_.resize(cfg_.n_layer);
        spec_rec_kv_.resize(cfg_.n_layer);
        spec_rec_ba_.resize(cfg_.n_layer);
    }

    void commit_spec_verify(int n_acc) {
        if (!spec_recording_) return;
        spec_recording_ = false;
        n_acc = std::max(0, std::min(n_acc, spec_B_));
        pos_ = spec_pos_ + n_acc;
        tok_history_.resize(spec_tok_len_ + static_cast<size_t>(n_acc));
        if (cfg_.has_ple) {
            ple_conv_hist_ = spec_ple_hist_;
            ple_hist_pos_ = spec_ple_hist_pos_;
            const int HC_DIM = cfg_.hc_count * cfg_.n_embd;
            const int ring_len = (cfg_.ple_conv_k - 1) * cfg_.ple_ngram_size + 1;
            for (int t = 0; t < n_acc; ++t) {
                const int slot = ple_hist_pos_ % ring_len;
                std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(slot) * HC_DIM,
                            spec_rec_ple_.data() + static_cast<size_t>(t) * HC_DIM, HC_DIM * sizeof(float));
                ple_hist_pos_ += 1;
            }
        }
        if (n_acc <= 0) return;
        // Wave 8: Zero-60MB-Copy + State-Only DeltaNet commit (0 conv1d/SiLU/L2-norm recompute, 0 dot_q/RMSNorm/sigmoid!)
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int kv_dim = k_dim + v_dim;
        const int K = cfg_.ssm_conv_k;
        const int H_conv = K - 1;
        pool_.begin_active();
        pool_.parallel_steal(cfg_.n_layer, 1, [&](int l0, int l1) {
            for (int l = l0; l < l1; ++l) {
                if (!cfg_.is_recr[l]) continue;
                const auto & ly = layers_[l];
                // 1. Shift conv1d history directly from the last min(n_acc, K-1) raw inputs (O(3) instead of O(n_acc)!)
                float * cstate = ssm_conv_state_[l].data();
                const float * raw_c = spec_rec_conv_[l].data();
                const int take = std::min(n_acc, H_conv);
                const int keep = H_conv - take;
                const int t_start = n_acc - take;
                for (int ch = 0; ch < c_dim; ++ch) {
                    float * h = cstate + ch * H_conv;
                    for (int k = 0; k < keep; ++k) h[k] = h[k + take];
                    for (int k = 0; k < take; ++k) h[keep + k] = raw_c[static_cast<size_t>(t_start + k) * c_dim + ch];
                }
                // 2. State-only DeltaNet rank-1 update across all nv heads using ALREADY-normalized (k, v)
                const float * kv_b   = spec_rec_kv_[l].data();
                const float * ba_b   = spec_rec_ba_[l].data();
                const float * ssm_a  = reinterpret_cast<const float *>(ly.ssm_a->data);
                const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
                for (int hv = 0; hv < nv; ++hv) {
                    const int hk = hv % nk;
                    SsmElem * S = ssm_state_[l].data() + static_cast<size_t>(hv) * dk * dk;
                    for (int t = 0; t < n_acc; ++t) {
                        const float * kv = kv_b + static_cast<size_t>(t) * kv_dim;
                        const float * ba = ba_b + static_cast<size_t>(t) * 2 * nv;
                        deltanet_state_only(
                            dk, S,
                            kv + hk * dk, kv + k_dim + hv * dk,
                            sigmoid_f(ba[hv]),
                            std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])));
                    }
                }
            }
        });
        pool_.end_active();
    }

    void reset_state() {
        pos_ = 0;
        spec_recording_ = false;
        tok_history_.clear();
        for (auto & s : ssm_conv_state_) std::fill(s.begin(), s.end(), 0.0f);
        for (auto & s : ssm_state_) std::fill(s.begin(), s.end(), static_cast<SsmElem>(0.0f));
        std::fill(ple_conv_hist_.begin(), ple_conv_hist_.end(), 0.0f);
        ple_hist_pos_ = 0;
#if !defined(__APPLE__)
        // Evict one-shot buffered PLE pages from kernel page cache ONCE per new session (0 overhead during decode!)
        if (cfg_.has_ple && ple_table_ && gguf_.fd() >= 0) {
            ::posix_fadvise(gguf_.fd(), static_cast<off_t>(ple_file_off_),
                            static_cast<off_t>(ple_table_->total_bytes()), POSIX_FADV_DONTNEED);
        }
#endif
    }

    void restore_batch_step(int step_idx) {
        if (spec_recording_) commit_spec_verify(step_idx + 1);
    }
    bool save_slot(const std::string & /*path*/, const std::vector<int32_t> & /*tokens*/) const { return false; }
    bool restore_slot(const std::string & /*path*/, std::vector<int32_t> & /*tokens*/) { return false; }

    int32_t argmax_vec(const std::vector<float> & v) const {
        return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
    }
    int32_t argmax_logit() const { return argmax_vec(logits_); }

    // Ultra-fast single-token decode step (Zero-LUT Q2_0/Q1_0 NEON + Fused Single-Pass DeltaNet + Zero-RAM pread PLE!)
    void step(int32_t token_id, bool compute_logits = true) {
        using Clock = std::chrono::steady_clock;
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        pool_.begin_active();

        // 1. Token embedding -> broadcast across HC streams
        dequant_row(*tok_embd_, token_id, buf_emb_.data());
        for (int c = 0; c < HC; ++c) {
            std::memcpy(res_hc_.data() + c * H, buf_emb_.data(), H * sizeof(float));
        }

        // Precompute PLE row indices & direct pread() from flash (0 MB RAM!)
        if (cfg_.has_ple) {
            read_ple_embedding_pread(token_id, ple_emb_.data());
        }
        tok_history_.push_back(token_id);

        // 2. 40 Layers (30 Gated DeltaNet + 10 Full GQA Attention)
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & ly = layers_[l];
            if (ly.is_ple && cfg_.has_ple) {
                run_ple_block(ly, ple_emb_.data(), res_hc_.data());
            }

            // Attention Hyper-Connection pre-mix
            auto t0 = Clock::now();
            float attn_inj[8];
            run_hc_mix(res_hc_.data(), ly.hc_attn_norm, ly.hc_attn_down_inject, ly.hc_attn_down,
                       ly.hc_attn_inject, ly.hc_attn_up, cur_.data(), attn_inj);
            prof_.ctrl_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                std::memcpy(last_tap_.data() + static_cast<size_t>(df2_tap_slot_[l]) * H, cur_.data(), static_cast<size_t>(H) * sizeof(float));
            }

            // Token Mixer
            auto t1 = Clock::now();
            if (ly.is_recr) {
                run_deltanet_step(l, ly, cur_.data(), block_out_.data());
            } else {
                run_full_attn_step(l, ly, cur_.data(), block_out_.data());
            }
            prof_.attn_core_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();

            // Attention Hyper-Connection combine
            hc_combine_inplace(res_hc_.data(), block_out_.data(), attn_inj);

            // MoE Hyper-Connection pre-mix
            auto t2 = Clock::now();
            float ffn_inj[8];
            run_hc_mix(res_hc_.data(), ly.hc_ffn_norm, ly.hc_ffn_down_inject, ly.hc_ffn_down,
                       ly.hc_ffn_inject, ly.hc_ffn_up, cur_.data(), ffn_inj);
            prof_.ctrl_ms += std::chrono::duration<double, std::milli>(Clock::now() - t2).count();

            // MoE + Shared Expert
            run_moe_step(l, ly, cur_.data(), block_out_.data());

            // Optional hard eviction of unpinned tail layer (if explicitly requested)
            if (hcfg_.evict_streamed && hcfg_.ram_mb > 0 && l >= pin_layers_) {
                gguf_.drop_tensor_page_cache(*ly.ffn_gate_exps);
                gguf_.drop_tensor_page_cache(*ly.ffn_up_exps);
                gguf_.drop_tensor_page_cache(*ly.ffn_down_exps);
            }

            // MoE Hyper-Connection combine
            hc_combine_inplace(res_hc_.data(), block_out_.data(), ffn_inj);
            if (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                float * dst = last_tap_.data() + static_cast<size_t>(df2_tap_slot_[l]) * H;
                const float inv_hc = 1.0f / static_cast<float>(HC);
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < HC; ++c) s += res_hc_[static_cast<size_t>(c) * H + i];
                    dst[i] = s * inv_hc;
                }
            }
        }

        // 3. Final HC Head + LM Head (supports optional Two-Stage Hot-32K fast path via --hot-head-tau!)
        auto t_h = Clock::now();
        run_hc_mix(res_hc_.data(), hc_head_norm_, nullptr, hc_head_down_, nullptr, hc_head_up_, last_hidden_.data(), nullptr);
        if (compute_logits) {
            compute_lm_head(last_hidden_.data(), logits_.data());
        }
        prof_.lm_head_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_h).count();
        prof_.tokens += 1;
        pos_ += 1;
        pool_.end_active();
        maybe_enforce_ram_cap(false);
    }

    // Ultra-Fast Batched Prefill (Token-Sorted Grouped MoE GEMM using ARMv8.6 i8mm SMMLA!)
    void step_batch(const int32_t * tokens, int n_tokens, int logits_from = -1, bool save_all_res_hc = false) {
        if (n_tokens <= 0) return;
        if (logits_from < 0) logits_from = n_tokens - 1;
        if (n_tokens == 1 && !spec_recording_) {
            step(tokens[0], logits_from == 0);
            if (batch_logits_.size() < 1) batch_logits_.resize(1);
            if (batch_hidden_.size() < 1) batch_hidden_.resize(1);
            if (batch_res_hc_.size() < 1) batch_res_hc_.resize(1);
            if (logits_from == 0) {
                batch_logits_[0].resize(logits_.size());
                std::memcpy(batch_logits_[0].data(), logits_.data(), logits_.size() * sizeof(float));
            }
            batch_hidden_[0].resize(last_hidden_.size());
            std::memcpy(batch_hidden_[0].data(), last_hidden_.data(), last_hidden_.size() * sizeof(float));
            batch_res_hc_[0].resize(res_hc_.size());
            std::memcpy(batch_res_hc_[0].data(), res_hc_.data(), res_hc_.size() * sizeof(float));
            if (df2_n_taps_ > 0) {
                batch_taps_.resize(last_tap_.size());
                std::memcpy(batch_taps_.data(), last_tap_.data(), last_tap_.size() * sizeof(float));
            }
            return;
        }

        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        // During speculative verification, never split across chunks so spec_rec_* covers all n_tokens cleanly!
        const int max_htp_chunk = (hcfg_.total_cap_mb > 0 && hcfg_.total_cap_mb <= 4096) ? 128 : 256;
        const int CHUNK = spec_recording_ ? n_tokens : (htp_.ready ? max_htp_chunk : ((adreno_uma_count_ > 0) ? 64 : 32));
        ba_.ensure(std::min(n_tokens, CHUNK), cfg_, pool_.n_threads());
        pool_.begin_active();

        if (batch_logits_.size() < static_cast<size_t>(n_tokens)) batch_logits_.resize(static_cast<size_t>(n_tokens));
        if (batch_hidden_.size() < static_cast<size_t>(n_tokens)) batch_hidden_.resize(static_cast<size_t>(n_tokens));
        if (batch_res_hc_.size() < static_cast<size_t>(n_tokens)) batch_res_hc_.resize(static_cast<size_t>(n_tokens));
        if (df2_n_taps_ > 0) {
            const size_t need = static_cast<size_t>(n_tokens) * static_cast<size_t>(df2_n_taps_) * H;
            if (batch_taps_.size() < need) batch_taps_.resize(need);
        }

        for (int b0 = 0; b0 < n_tokens; b0 += CHUNK) {
            const int B = std::min(CHUNK, n_tokens - b0);
            float * res_b = ba_.res_b.data();
            float * cur_b = ba_.cur_b.data();
            float * out_b = ba_.out_b.data();
            float * ple_b = ba_.ple_b.data();
            float * inj_b = ba_.inj_b.data();

            // 1. Embeddings + Cache/Parallel-UFS PLE lookup for all B tokens (ZERO heap allocs!)
            const size_t hist_base = tok_history_.size();
            for (int t = 0; t < B; ++t) {
                const int32_t tid = tokens[b0 + t];
                dequant_row(*tok_embd_, tid, buf_emb_.data());
                for (int c = 0; c < HC; ++c) {
                    std::memcpy(res_b + static_cast<size_t>(t) * HC_DIM + c * H, buf_emb_.data(), H * sizeof(float));
                }
                tok_history_.push_back(tid);
            }
            if (cfg_.has_ple) {
                read_ple_batch_cached(tokens + b0, B, hist_base, ple_b);
            }

            // 2. Layers 0..39
            for (int l = 0; l < cfg_.n_layer; ++l) {
                const auto & ly = layers_[l];
                if (ly.is_ple && cfg_.has_ple) {
                    run_ple_batch(ly, B, ple_b, res_b);
                }

                // Attn HC pre-mix (Batched Q8_0/Q4_0 i8mm SMMLA, zero malloc!)
                run_hc_mix_batch(B, res_b, ly.hc_attn_norm, ly.hc_attn_down_inject,
                                 ly.hc_attn_down, ly.hc_attn_inject, ly.hc_attn_up,
                                 cur_b, inj_b);
                if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                    const int slot = df2_tap_slot_[l];
                    const size_t row_stride = static_cast<size_t>(df2_n_taps_) * H;
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(batch_taps_.data() + static_cast<size_t>(b0 + t) * row_stride + static_cast<size_t>(slot) * H,
                                    cur_b + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                    }
                }

                // Token mixer (Batched Fused DeltaNet & Online GQA-4 FlashAttention!)
                if (ly.is_recr) {
                    run_deltanet_batch(l, ly, B, cur_b, out_b);
                } else {
                    run_full_attn_batch(l, ly, B, cur_b, out_b);
                }

                auto do_comb1 = [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        hc_combine_inplace(res_b + static_cast<size_t>(t) * HC_DIM, out_b + static_cast<size_t>(t) * H, inj_b + static_cast<size_t>(t) * HC);
                    }
                };
                if (B >= 8) pool_.parallel_steal(B, 4, do_comb1);
                else do_comb1(0, B);

                // MoE HC pre-mix (Batched Q8_0/Q4_0 i8mm SMMLA, zero malloc!)
                run_hc_mix_batch(B, res_b, ly.hc_ffn_norm, ly.hc_ffn_down_inject,
                                 ly.hc_ffn_down, ly.hc_ffn_inject, ly.hc_ffn_up,
                                 cur_b, inj_b);

                // Async 2-layer-ahead UFS readahead ONLY during large Prefill (B >= 16, where all 96 experts run!)
                // Never WILLNEED 85 MB/layer during small B=2..8 speculative verify!
                if (B >= 16 && l + 2 < cfg_.n_layer && (l + 2) >= pin_layers_ && gguf_.fd() >= 0) {
                    const auto & nl = layers_[l + 2];
                    ::posix_fadvise(gguf_.fd(), static_cast<off_t>(gguf_.tensor_file_offset(*nl.ffn_gate_exps)),
                                    static_cast<off_t>(nl.ffn_gate_exps->total_bytes()), POSIX_FADV_WILLNEED);
                    ::posix_fadvise(gguf_.fd(), static_cast<off_t>(gguf_.tensor_file_offset(*nl.ffn_up_exps)),
                                    static_cast<off_t>(nl.ffn_up_exps->total_bytes()), POSIX_FADV_WILLNEED);
                    ::posix_fadvise(gguf_.fd(), static_cast<off_t>(gguf_.tensor_file_offset(*nl.ffn_down_exps)),
                                    static_cast<off_t>(nl.ffn_down_exps->total_bytes()), POSIX_FADV_WILLNEED);
                }

                // Token-Sorted Grouped MoE GEMM + Hexagon v81 HMX NPU + Adreno 840 GPU Tri-Engine!
                run_moe_batch_grouped(l, ly, B, cur_b, out_b);

                // Strict 4 GB cap: smart watermark eviction during Prefill (or forced eviction if requested)
                if (l >= pin_layers_) {
                    if (hcfg_.evict_streamed && hcfg_.ram_mb > 0) {
                        gguf_.drop_tensor_page_cache(*ly.ffn_gate_exps);
                        gguf_.drop_tensor_page_cache(*ly.ffn_up_exps);
                        gguf_.drop_tensor_page_cache(*ly.ffn_down_exps);
                    } else if (B >= 16) {
                        maybe_enforce_ram_cap(true, l);
                    }
                }

                auto do_comb2 = [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        hc_combine_inplace(res_b + static_cast<size_t>(t) * HC_DIM, out_b + static_cast<size_t>(t) * H, inj_b + static_cast<size_t>(t) * HC);
                    }
                };
                if (B >= 8) pool_.parallel_steal(B, 4, do_comb2);
                else do_comb2(0, B);

                if (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                    const int slot = df2_tap_slot_[l];
                    const size_t row_stride = static_cast<size_t>(df2_n_taps_) * H;
                    const float inv_hc = 1.0f / static_cast<float>(HC);
                    for (int t = 0; t < B; ++t) {
                        const float * rb = res_b + static_cast<size_t>(t) * HC_DIM;
                        float * dst = batch_taps_.data() + static_cast<size_t>(b0 + t) * row_stride + static_cast<size_t>(slot) * H;
                        for (int i = 0; i < H; ++i) {
                            float s = 0.0f;
                            for (int c = 0; c < HC; ++c) s += rb[static_cast<size_t>(c) * H + i];
                            dst[i] = s * inv_hc;
                        }
                    }
                }
            }

            // 3. Final head for requested tokens (save res_hc_ for native MTP drafter + BATCHED lm_head -> reads output.weight ONCE!)
            ba_.logit_gpos.clear();
            ba_.head_h_batch.clear();
            for (int t = 0; t < B; ++t) {
                const int gpos = b0 + t;
                if (save_all_res_hc || gpos >= logits_from || gpos == n_tokens - 1) {
                    batch_res_hc_[gpos].resize(HC_DIM);
                    std::memcpy(batch_res_hc_[gpos].data(), res_b + static_cast<size_t>(t) * HC_DIM, HC_DIM * sizeof(float));
                }
                if (gpos >= logits_from || gpos == n_tokens - 1) {
                    if (gpos == n_tokens - 1) {
                        std::memcpy(res_hc_.data(), res_b + static_cast<size_t>(t) * HC_DIM, HC_DIM * sizeof(float));
                    }
                    run_hc_mix(res_b + static_cast<size_t>(t) * HC_DIM, hc_head_norm_, nullptr, hc_head_down_,
                               nullptr, hc_head_up_, last_hidden_.data(), nullptr);
                    batch_hidden_[gpos].resize(last_hidden_.size());
                    std::memcpy(batch_hidden_[gpos].data(), last_hidden_.data(), last_hidden_.size() * sizeof(float));
                    if (gpos >= logits_from) {
                        ba_.logit_gpos.push_back(gpos);
                        ba_.head_h_batch.insert(ba_.head_h_batch.end(), last_hidden_.begin(), last_hidden_.end());
                    }
                }
            }
            if (!ba_.logit_gpos.empty()) {
                const int nb_l = static_cast<int>(ba_.logit_gpos.size());
                if (nb_l == 1) {
                    compute_lm_head(ba_.head_h_batch.data(), logits_.data());
                    auto & dst = batch_logits_[ba_.logit_gpos[0]];
                    dst.resize(logits_.size());
                    std::memcpy(dst.data(), logits_.data(), logits_.size() * sizeof(float));
                } else {
                    for (int gpos : ba_.logit_gpos) batch_logits_[gpos].resize(cfg_.n_vocab);
                    ba_.y_ptrs.resize(nb_l);
                    for (int i = 0; i < nb_l; ++i) ba_.y_ptrs[i] = batch_logits_[ba_.logit_gpos[i]].data();
                    compute_lm_head_batch(nb_l, ba_.head_h_batch.data(), ba_.y_ptrs.data());
                    std::memcpy(logits_.data(), batch_logits_[ba_.logit_gpos.back()].data(), logits_.size() * sizeof(float));
                }
            }
            pos_ += B;
        }
        pool_.end_active();
        maybe_enforce_ram_cap(false);
    }

private:
    const GgufFile & gguf_;
    ThreadPool & pool_;
    EngineOptions opts_;
    Qwen4ExpConfig cfg_;
    StepProfile prof_;
    int pos_ = 0;

    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_ = nullptr;
    const TensorInfo * hc_head_norm_ = nullptr;
    const TensorInfo * hc_head_down_ = nullptr;
    const TensorInfo * hc_head_up_ = nullptr;
    const TensorInfo * ple_table_ = nullptr;
    size_t ple_file_off_ = 0;
    size_t ple_row_bytes_ = 0;

    std::vector<Qwen4Layer> layers_;
    std::vector<int> full_attn_idx_; // maps layer l -> 0..9 full-attn KV slot

    // Recurrent states (30 linear layers)
    // Wave 9: Native ARMv8.2 FP16 DeltaNet state (60 MiB -> 30 MiB, 32 KB/head fits 100% in L1D 64 KB, 2x less BW!)
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    using SsmElem = __fp16;
#else
    using SsmElem = float;
#endif
    std::vector<std::vector<float>> ssm_conv_state_;   // [30][conv_k-1, c_dim]
    std::vector<std::vector<SsmElem>> ssm_state_;      // [30][nv, dv, dv] transposed S[j][i]
    std::vector<float> ple_conv_hist_;                 // [ple_hist, hc_dim] ring buffer
    int ple_hist_pos_ = 0;
    std::vector<int32_t> tok_history_;
    // Wave 9: DFlash2 tap capture state (zero overhead when df2_n_taps_ == 0)
    int df2_n_taps_ = 0;
    bool df2_tap_block_input_ = false;
    int evict_cursor_ = 0;
    std::vector<int> df2_tap_slot_;
    std::vector<float> last_tap_;
    std::vector<float> batch_taps_;

    // Wave 8: Hybrid KV Cache for the 10 full attention layers (Q8_0 K exact + Q8_0 or Q4_0 V via --kv-k8v4!)
    struct KvCacheQ8 {
        int max_ctx = 0;
        int n_kv = 0;
        int d_head = 0;
        int n_blk = 0;
        bool v_q4 = false;
        std::vector<BlockQ8_0> k;  // [max_ctx, n_kv, d_head/32]
        std::vector<BlockQ8_0> v;  // used when !v_q4
        std::vector<BlockQ4_0> v4; // used when v_q4 (K8V4: -38% KV RAM & bandwidth!)
        void init(int ctx, int nkv, int dh, bool use_k8v4 = false) {
            max_ctx = ctx; n_kv = nkv; d_head = dh; n_blk = dh / 32; v_q4 = use_k8v4;
            k.resize(static_cast<size_t>(ctx) * nkv * n_blk);
            if (v_q4) {
                v.clear();
                v4.resize(static_cast<size_t>(ctx) * nkv * n_blk);
            } else {
                v4.clear();
                v.resize(static_cast<size_t>(ctx) * nkv * n_blk);
            }
        }
        BlockQ8_0 * k_ptr(int pos, int h) { return k.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        BlockQ8_0 * v_ptr(int pos, int h) { return v.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        BlockQ4_0 * v4_ptr(int pos, int h) { return v4.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
    };
    std::vector<KvCacheQ8> kv_caches_;

    // Wave 8: Direct-Mapped RAM Row Cache for Lazy Flash PLE Table (85-95% hits -> 0 flash syscalls!)
    struct PleRowCache {
        static constexpr uint64_t kEmpty = ~0ull;
        struct Slot {
            uint64_t row = kEmpty;
            uint8_t data[72]; // holds Q2_0 (36B) or Q4_0 (72B) PLE row
        };
        std::vector<Slot> slots;
        uint64_t mask = 0;
        size_t row_bytes = 0;
        void init(int mib, size_t rb) {
            row_bytes = rb;
            if (mib <= 0 || rb == 0 || rb > sizeof(Slot::data)) {
                slots.clear(); mask = 0; return;
            }
            const size_t budget = static_cast<size_t>(mib) * 1048576ull;
            size_t n = 1024;
            while (n * 2 * sizeof(Slot) <= budget) n <<= 1;
            slots.assign(n, Slot{});
            mask = static_cast<uint64_t>(n - 1);
        }
        bool enabled() const { return !slots.empty(); }
        static inline uint64_t mix(uint64_t r) {
            r ^= r >> 33; r *= 0xff51afd7ed558ccdull; r ^= r >> 33;
            return r;
        }
        bool lookup(uint64_t row, uint8_t * dst) const {
            if (slots.empty()) return false;
            const Slot & s = slots[mix(row) & mask];
            if (s.row != row) return false;
            std::memcpy(dst, s.data, row_bytes);
            return true;
        }
        void insert(uint64_t row, const uint8_t * src) {
            if (slots.empty()) return;
            Slot & s = slots[mix(row) & mask];
            s.row = row;
            std::memcpy(s.data, src, row_bytes);
        }
    };
    PleRowCache ple_cache_;

    // Wave 8: Zero-Malloc Persistent Batch Arena (eliminates >400 std::vector heap allocs per verify/prefill!)
    struct BatchArena {
        int cap_B = 0;
        std::vector<float> res_b, cur_b, out_b, ple_b, inj_b;
        std::vector<float> ple_key_b, ple_val_b;
        std::vector<float> xn_b, lo_b, li_b, gate_b;
        std::vector<float> qkvz_b, ba_b, y_b;
        std::vector<float> q_b, k_b, v_b, aout_b, c_all, s_all;
        std::vector<float> sg_b, su_b, so_b;
        std::vector<float> head_h_batch;
        std::vector<int> logit_gpos;
        std::vector<const float *> xf_ptrs;
        std::vector<float *> y_ptrs, y2_ptrs, y3_ptrs, vk_y_ptrs;
        std::vector<BlockQ8_0> b_q8;
        std::vector<BlockQ8_K> b_q8k;
        std::vector<PreQ8_0_32> b_pre32;
        std::vector<PreQ8_0_64> b_pre64;
        std::vector<const BlockQ8_0 *> q8_ptrs;
        std::vector<const BlockQ8_K *> q8k_ptrs;
        std::vector<const PreQ8_0_32 *> pre32_ptrs;
        std::vector<const PreQ8_0_64 *> pre64_ptrs;
        // Flat zero-malloc MoE grouped buffers (indexed by packed slot 0..B*K-1!)
        std::vector<BlockQ8_0> all_q8;
        std::vector<PreQ8_0_64> all_pre;
        std::vector<int> exp_counts, exp_offsets, active_exps;
        std::vector<int> bkt_tok;
        std::vector<float> bkt_w;
        std::vector<float> moe_tg, moe_tu, moe_out;
        std::vector<PreQ8_0_64> moe_mid_pre;
        std::vector<const PreQ8_0_64 *> moe_in_ptrs, moe_mid_ptrs;
        std::vector<const BlockQ8_0 *> moe_in_q8_ptrs, moe_mid_q8_ptrs;
        std::vector<float *> moe_g_dsts, moe_u_dsts, moe_y_dsts;
        std::vector<BlockQ8_0> moe_mq8;
        // Thread-local 32KB (FP16) / 64KB (FP32) S_tmp scratch for Zero-60MB-Copy speculative DeltaNet
        std::vector<SsmElem> spec_s_tmp;
        // PLE batch miss scratch
        std::vector<uint64_t> ple_rows;
        std::vector<uint8_t> ple_raw;
        std::vector<int> ple_misses;

        void ensure(int B, const Qwen4ExpConfig & cfg, int /*n_threads*/) {
            if (B <= cap_B) return;
            cap_B = B;
            const int H = cfg.n_embd;
            const int HC = cfg.hc_count;
            const int HC_DIM = HC * H;
            const int LR = cfg.hc_lr;
            const int dk = cfg.ssm_d_state;
            const int nk = cfg.ssm_n_group;
            const int nv = cfg.ssm_dt_rank;
            const int k_dim = nk * dk;
            const int v_dim = nv * dk;
            const int qkvz_dim = 2 * k_dim + 2 * v_dim;
            const int q_dim = cfg.n_head * cfg.n_head_dim * 2;
            const int kv_dim = cfg.n_head_kv * cfg.n_head_dim;
            const int o_dim = cfg.n_head * cfg.n_head_dim;
            const int max_k = std::max({HC_DIM, q_dim, o_dim, 2 * k_dim + v_dim});
            const int K = cfg.n_expert_used;
            const int MI = cfg.n_ff_exp;
            const int SI = cfg.n_ff_shexp;
            const int BK = B * K;

            res_b.resize(static_cast<size_t>(B) * HC_DIM);
            cur_b.resize(static_cast<size_t>(B) * H);
            out_b.resize(static_cast<size_t>(B) * H);
            if (cfg.has_ple) {
                ple_b.resize(static_cast<size_t>(B) * H);
                ple_key_b.resize(static_cast<size_t>(B) * HC_DIM);
                ple_val_b.resize(static_cast<size_t>(B) * H);
                ple_rows.resize(static_cast<size_t>(B) * cfg.ple_n_heads);
                ple_raw.resize(static_cast<size_t>(B) * cfg.ple_n_heads * 72u);
                ple_misses.reserve(static_cast<size_t>(B) * cfg.ple_n_heads);
            }
            inj_b.resize(static_cast<size_t>(B) * HC);
            xn_b.resize(static_cast<size_t>(B) * HC_DIM);
            lo_b.resize(static_cast<size_t>(B) * LR);
            li_b.resize(static_cast<size_t>(B) * (LR + HC));
            gate_b.resize(static_cast<size_t>(B) * HC_DIM);
            qkvz_b.resize(static_cast<size_t>(B) * qkvz_dim);
            ba_b.resize(static_cast<size_t>(B) * 2 * nv);
            y_b.resize(static_cast<size_t>(B) * v_dim);
            q_b.resize(static_cast<size_t>(B) * q_dim);
            k_b.resize(static_cast<size_t>(B) * kv_dim);
            v_b.resize(static_cast<size_t>(B) * kv_dim);
            aout_b.resize(static_cast<size_t>(B) * o_dim);
            c_all.resize(static_cast<size_t>(B) * (cfg.n_rot / 2));
            s_all.resize(static_cast<size_t>(B) * (cfg.n_rot / 2));
            sg_b.resize(static_cast<size_t>(B) * SI);
            su_b.resize(static_cast<size_t>(B) * SI);
            so_b.resize(static_cast<size_t>(B) * H);
            head_h_batch.reserve(static_cast<size_t>(B) * H);
            logit_gpos.reserve(B);
            xf_ptrs.resize(B);
            y_ptrs.resize(B);
            y2_ptrs.resize(B);
            y3_ptrs.resize(B);
            vk_y_ptrs.resize(B);
            b_q8.resize(static_cast<size_t>(B) * (max_k / 32 + 2));
            b_q8k.resize(static_cast<size_t>(B) * (max_k / 256 + 2));
            b_pre32.resize(static_cast<size_t>(B) * (max_k / 32 + 2));
            b_pre64.resize(static_cast<size_t>(B) * (max_k / 64 + 2));
            q8_ptrs.resize(B);
            q8k_ptrs.resize(B);
            pre32_ptrs.resize(B);
            pre64_ptrs.resize(B);
            all_q8.resize(static_cast<size_t>(B) * (H / 32));
            all_pre.resize(static_cast<size_t>(B) * (H / 64));
            exp_counts.resize(cfg.n_expert);
            exp_offsets.resize(cfg.n_expert + 1);
            active_exps.reserve(cfg.n_expert);
            bkt_tok.resize(BK);
            bkt_w.resize(BK);
            moe_tg.resize(static_cast<size_t>(BK) * MI);
            moe_tu.resize(static_cast<size_t>(BK) * MI);
            moe_out.resize(static_cast<size_t>(BK) * H);
            moe_mid_pre.resize(static_cast<size_t>(BK) * (MI / 64));
            moe_in_ptrs.resize(BK);
            moe_mid_ptrs.resize(BK);
            moe_in_q8_ptrs.resize(BK);
            moe_mid_q8_ptrs.resize(BK);
            moe_g_dsts.resize(BK);
            moe_u_dsts.resize(BK);
            moe_y_dsts.resize(BK);
            moe_mq8.resize(static_cast<size_t>(BK) * (MI / 32 + 2));
            spec_s_tmp.resize(static_cast<size_t>(nv) * dk * dk); // 2 MiB total vs 60 MiB old snapshot!
        }
    };
    BatchArena ba_;

    // Pre-computed RoPE cos/sin table for n_rot/2 frequencies
    std::vector<float> rope_inv_freq_;

    // Scratch buffers (ZERO malloc/free during decode!)
    std::vector<float> buf_emb_, res_hc_, cur_, block_out_, last_hidden_, logits_, ple_emb_;
    std::vector<float> ple_key_buf_, ple_val_buf_, ple_qry_buf_, ple_gated_buf_, ple_normed_buf_;
    std::vector<float> hc_xn_, hc_lo_inj_, hc_gate_;
    std::vector<float> qkvz_buf_, ba_buf_, ssm_y_all_, attn_q_full_, attn_k_, attn_v_, attn_out_;
    std::vector<float> router_logits_, exp_outs_;
    std::vector<std::vector<float>> exp_tg_, exp_tu_, exp_tmid_;
    std::vector<std::vector<BlockQ8_0>> exp_mq8_;
    std::vector<std::vector<BlockQ8_K>> exp_mq8k_;
    std::vector<std::vector<PreQ8_0_64>> exp_mpre_;
    std::vector<float> sh_gate_, sh_up_, sh_out_;
    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<PreQ8_0_32> x_pre32_;
    std::vector<PreQ8_0_64> x_pre64_;
    std::vector<std::vector<float>> batch_logits_, batch_hidden_, batch_res_hc_;

    // Zero-60MB-Copy Speculative verification recording state (NO 60 MiB spec_ssm_state_ duplicate!)
    bool spec_recording_ = false;
    int spec_B_ = 0, spec_pos_ = 0, spec_ple_hist_pos_ = 0;
    size_t spec_tok_len_ = 0;
    std::vector<float> spec_ple_hist_, spec_rec_ple_;
    std::vector<std::vector<float>> spec_rec_conv_, spec_rec_kv_, spec_rec_ba_;

    // Wave 7: Zero-Extra-RAM PackedQ4_0 (1-stream 65.5 GB/s CPU NEON) + Zero-Copy Adreno 750 Vulkan UMA (531 GF/s prefill!)
    struct PackedQ4Slot {
        PackedQ4_0 packed;
        AdrenoVk::Buf vk_uma;
    };
    AdrenoVk vk_;
    std::unordered_map<const TensorInfo *, PackedQ4Slot> packed_q4_;
    int adreno_uma_count_ = 0;
    bool prepacked_q4_active_ = false;

    // SnapMoE Hybrid Tri-Engine (Hexagon v81 HMX NPU + Adreno 840 GPU OpenCL + 4 GB Anti-Evict RAM Governor)
    HybridConfig hcfg_;
    qwen4_htp::Qwen4HtpEngine htp_;
    qwen4_cl::Qwen4OpenCLEngine cl_;
    qwen4_htp::AsyncWorker gpu_worker_;
    int pin_layers_ = 0;
    std::vector<std::vector<uint8_t>> pinned_moe_;
    std::vector<const uint8_t *> moe_g_ptr_, moe_u_ptr_, moe_d_ptr_;
    std::vector<float> gpu_moe_acc_, batch_rlogits_;

    inline const PackedQ4Slot * find_packed_q4(const TensorInfo * t) const {
        if (!t || packed_q4_.empty()) return nullptr;
        auto it = packed_q4_.find(t);
        return (it != packed_q4_.end()) ? &it->second : nullptr;
    }

    // Wave 9: Pre-packed TileQ4_0_4r dense weight loader!
    // - With --no-pack-dense: Zero-RAM attach_external directly to read-only GGUF mmap (0 MiB RssAnon, 0.06s load).
    // - Default (pack_dense=true): fast memcpy of ALREADY-packed tiles into RssAnon + drop_tensor_page_cache()
    //   (~0.1s vs 2.5s online packing, moving 949 MiB OUT of Android's capped ~3.15 GiB Active(file) cache!).
    void attach_prepacked_q4_weights() {
        if (opts_.pack_dense && opts_.use_adreno_prefill) {
            vk_.init();
        }
        for (const auto & [name, t] : gguf_.tensors()) {
            if (!GgufFile::is_prepack_q4_4r_target(name, t)) continue;
            const int rows = static_cast<int>(t.ne[1]);
            const int cols = static_cast<int>(t.ne[0]);
            auto & slot = packed_q4_[&t];
            if (!opts_.pack_dense) {
                slot.packed.attach_external(const_cast<uint8_t *>(t.data), rows, cols, 32);
            } else {
                const size_t bytes = PackedQ4_0::required_bytes(rows, cols, 32);
                const bool try_vk = opts_.use_adreno_prefill && vk_.unified_uma() &&
                                    ((rows & 3) == 0) && (static_cast<size_t>(rows) * cols >= 2048u * 512u);
                if (try_vk && vk_.alloc_uma(bytes, slot.vk_uma, /*prefer_cached=*/true) && slot.vk_uma.mapped) {
                    slot.packed.attach_external(slot.vk_uma.mapped, rows, cols, 32);
                    ++adreno_uma_count_;
                } else {
                    slot.packed.allocate(rows, cols, 32);
                }
                std::memcpy(slot.packed.tiles, t.data, bytes);
                gguf_.drop_tensor_page_cache(t);
            }
        }
        prepacked_q4_active_ = !packed_q4_.empty();
        // If user also explicitly asked to pack lm_head (and hot_head didn't disable it), pack output.weight too
        if (opts_.pack_dense && opts_.pack_lm_head && output_ && output_->type == TensorType::Q4_0) {
            pool_.begin_active();
            pack_one_q4(output_, false);
            pool_.end_active();
        }
    }

    void pack_one_q4(const TensorInfo * src, bool allow_vk_uma) {
        if (!src || src->type != TensorType::Q4_0) return;
        const int rows = static_cast<int>(src->ne[1]);
        const int cols = static_cast<int>(src->ne[0]);
        if (rows < 4 || (cols & 31) != 0) return;
        auto & slot = packed_q4_[src];
        const size_t bytes = PackedQ4_0::required_bytes(rows, cols, 32);
        const bool try_vk = allow_vk_uma && opts_.use_adreno_prefill && vk_.unified_uma() &&
                            ((rows & 3) == 0) && (static_cast<size_t>(rows) * cols >= 2048u * 512u);
        if (try_vk && vk_.alloc_uma(bytes, slot.vk_uma, /*prefer_cached=*/true) && slot.vk_uma.mapped) {
            slot.packed.attach_external(slot.vk_uma.mapped, rows, cols, 32);
            ++adreno_uma_count_;
        } else {
            slot.packed.allocate(rows, cols, 32);
        }
        const int n_groups = (rows + 3) / 4;
        pool_.parallel_steal(n_groups, 16, [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g) slot.packed.pack_row_group(*src, g * 4);
        });
        if (slot.vk_uma.mapped) vk_.flush_uma(slot.vk_uma);
        gguf_.drop_tensor_page_cache(*src);
    }

    void pack_dense_q4_weights() {
        std::vector<std::pair<const TensorInfo *, bool>> list;
        auto add = [&](const TensorInfo * t, bool allow_vk) {
            if (t && t->type == TensorType::Q4_0) list.emplace_back(t, allow_vk);
        };
        for (const auto & ly : layers_) {
            add(ly.hc_attn_down_inject, true);
            add(ly.hc_attn_down,        false);
            add(ly.hc_attn_up,          true);
            add(ly.hc_ffn_down_inject,  true);
            add(ly.hc_ffn_down,         false);
            add(ly.hc_ffn_up,           true);
            if (ly.is_recr) {
                add(ly.wqkv_z,         true);
                add(ly.ssm_beta_alpha, false);
                add(ly.ssm_out,        true);
            } else {
                add(ly.wq, true);
                add(ly.wk, false);
                add(ly.wv, false);
                add(ly.wo, true);
            }
            if (ly.is_ple) {
                add(ly.ple_key,   false);
                add(ly.ple_value, false);
            }
            add(ly.ffn_gate_shexp, true);
            add(ly.ffn_up_shexp,   true);
            add(ly.ffn_down_shexp, true);
        }
        add(hc_head_down_, false);
        add(hc_head_up_,   false);
        if (opts_.pack_lm_head) add(output_, false); // CPU PackedQ4_0 (avoids huge 272 MiB single VkBuffer)
        if (list.empty()) return;

        if (opts_.use_adreno_prefill) vk_.init();
        packed_q4_.reserve(list.size() * 2);
        pool_.begin_active();
        for (const auto & item : list) pack_one_q4(item.first, item.second);
        pool_.end_active();
    }

    static inline float silu_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return x;
        return x / (1.0f + std::exp(-x));
    }
    static inline float sigmoid_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return 1.0f;
        return 1.0f / (1.0f + std::exp(-x));
    }
    static inline float softplus_f(float x) {
        if (x >  20.0f) return x;
        if (x < -80.0f) return 0.0f;
        return std::log1p(std::exp(x));
    }

    void load_config() {
        const std::string p = "qwen4exp.";
        cfg_.n_layer        = static_cast<int>(gguf_.get_u32(p + "block_count", 40));
        cfg_.n_embd         = static_cast<int>(gguf_.get_u32(p + "embedding_length", 2048));
        cfg_.n_head         = static_cast<int>(gguf_.get_u32(p + "attention.head_count", 16));
        cfg_.n_head_kv      = static_cast<int>(gguf_.get_u32(p + "attention.head_count_kv", 2));
        cfg_.n_head_dim     = static_cast<int>(gguf_.get_u32(p + "attention.key_length", 256));
        cfg_.n_rot          = static_cast<int>(gguf_.get_u32(p + "rope.dimension_count", 64));
        cfg_.n_ff_exp       = static_cast<int>(gguf_.get_u32(p + "expert_feed_forward_length", 512));
        cfg_.n_ff_shexp     = static_cast<int>(gguf_.get_u32(p + "expert_shared_feed_forward_length", 512));
        cfg_.n_expert       = static_cast<int>(gguf_.get_u32(p + "expert_count", 256));
        cfg_.n_expert_used  = static_cast<int>(gguf_.get_u32(p + "expert_used_count", 8));
        if (opts_.override_k > 0) cfg_.n_expert_used = opts_.override_k;
        cfg_.hc_count       = static_cast<int>(gguf_.get_u32(p + "hyper_connection.count",
                                               gguf_.get_u32(p + "hc_count", 4)));
        cfg_.hc_lr          = static_cast<int>(gguf_.get_u32(p + "hyper_connection.low_rank",
                                               gguf_.get_u32(p + "hc_low_rank", 256)));
        cfg_.ssm_d_state    = static_cast<int>(gguf_.get_u32(p + "ssm.state_size", 128));
        cfg_.ssm_n_group    = static_cast<int>(gguf_.get_u32(p + "ssm.group_count", 16));
        cfg_.ssm_dt_rank    = static_cast<int>(gguf_.get_u32(p + "ssm.time_step_rank", 32));
        cfg_.ssm_conv_k     = static_cast<int>(gguf_.get_u32(p + "ssm.conv_kernel", 4));
        cfg_.rms_eps        = gguf_.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.rope_theta     = gguf_.get_f32(p + "rope.freq_base", 10000000.0f);

        // Recurrent layer mask
        cfg_.is_recr.assign(cfg_.n_layer, true);
        int full_interval = static_cast<int>(gguf_.get_u32(p + "full_attention_interval", 4));
        if (const auto * rec_kv = gguf_.get_kv(p + "attention.recurrent_layers")) {
            if (rec_kv->arr_b.size() >= static_cast<size_t>(cfg_.n_layer)) {
                for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = rec_kv->arr_b[l];
            } else {
                for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = ((l + 1) % full_interval != 0);
            }
        } else {
            for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = ((l + 1) % full_interval != 0);
        }

        // PLE metadata (supports both canonical qwen4exp.ple.* and underscore fallback)
        const auto * ple_kv = gguf_.get_kv(p + "ple.layers");
        if (!ple_kv) ple_kv = gguf_.get_kv(p + "ple_layers");
        if (ple_kv && !ple_kv->arr_i.empty()) {
            cfg_.has_ple = true;
            cfg_.ple_layer = static_cast<int>(ple_kv->arr_i[0]);
            cfg_.ple_ngram_size = static_cast<int>(gguf_.get_u32(p + "ple.ngram_size",
                                                   gguf_.get_u32(p + "ple_ngram_size", 3)));
            cfg_.ple_heads_per_ngram = static_cast<int>(gguf_.get_u32(p + "ple.heads_per_ngram",
                                                        gguf_.get_u32(p + "ple_heads_per_ngram", 8)));
            cfg_.ple_n_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
            cfg_.ple_head_dim = static_cast<int>(gguf_.get_u32(p + "embedding_length_per_layer_input", 128));
            cfg_.ple_conv_k = static_cast<int>(gguf_.get_u32(p + "ple.conv_kernel",
                                               gguf_.get_u32(p + "ple_conv_kernel", 4)));
            cfg_.ple_eos_token_id = static_cast<int32_t>(gguf_.get_u32(p + "ple.eos_token_id",
                                                         gguf_.get_u32(p + "ple_eos_token_id", 248044)));
            const auto * mk = gguf_.get_kv(p + "ple.layer_multipliers");
            if (!mk) mk = gguf_.get_kv(p + "ple_layer_multipliers");
            if (mk) {
                for (auto v : mk->arr_i) cfg_.ple_mults.push_back(static_cast<uint64_t>(v));
            }
            const auto * ok = gguf_.get_kv(p + "ple.head_offsets");
            if (!ok) ok = gguf_.get_kv(p + "ple_head_offsets");
            if (ok) {
                for (auto v : ok->arr_i) cfg_.ple_offsets.push_back(static_cast<uint64_t>(v));
            }
            const auto * vk = gguf_.get_kv(p + "ple.head_vocab_sizes");
            if (!vk) vk = gguf_.get_kv(p + "ple_head_vocab_sizes");
            if (vk) {
                for (auto v : vk->arr_i) cfg_.ple_vsizes.push_back(static_cast<uint64_t>(v));
            }
            if (cfg_.ple_mults.size() < static_cast<size_t>(cfg_.ple_ngram_size) ||
                cfg_.ple_offsets.size() < static_cast<size_t>(cfg_.ple_n_heads) ||
                cfg_.ple_vsizes.size() < static_cast<size_t>(cfg_.ple_n_heads)) {
                cfg_.has_ple = false;
            }
        }
    }

    void load_tensors() {
        tok_embd_ = &gguf_.require("token_embd.weight");
        cfg_.n_vocab = static_cast<int>(tok_embd_->ne[1]);
        output_ = gguf_.find("output.weight");
        if (!output_) output_ = tok_embd_;
        hc_head_norm_ = &gguf_.require("output_hc_norm.weight");
        hc_head_down_ = &gguf_.require("output_hc_down.weight");
        hc_head_up_   = &gguf_.require("output_hc_up.weight");

        if (cfg_.has_ple) {
            ple_table_ = gguf_.find("per_layer_token_embd.weight");
            if (ple_table_) {
                ple_file_off_ = gguf_.tensor_file_offset(*ple_table_);
                ple_row_bytes_ = ple_table_->row_bytes();
                ple_cache_.init(opts_.ple_cache_mib, ple_row_bytes_);
            } else {
                cfg_.has_ple = false;
            }
        }

        layers_.resize(cfg_.n_layer);
        full_attn_idx_.assign(cfg_.n_layer, -1);
        int n_full = 0;

        for (int l = 0; l < cfg_.n_layer; ++l) {
            auto & ly = layers_[l];
            std::string p = "blk." + std::to_string(l) + ".";
            ly.is_recr = cfg_.is_recr[l];
            ly.is_ple = (cfg_.has_ple && l == cfg_.ple_layer);

            ly.hc_attn_norm        = &gguf_.require(p + "hc_attn_norm.weight");
            ly.hc_attn_up          = &gguf_.require(p + "hc_attn_up.weight");
            ly.hc_attn_down_inject = gguf_.find(p + "hc_attn_down_inject.weight");
            if (!ly.hc_attn_down_inject) {
                ly.hc_attn_down   = &gguf_.require(p + "hc_attn_down.weight");
                ly.hc_attn_inject = &gguf_.require(p + "hc_attn_inject.weight");
            }
            ly.hc_ffn_norm        = &gguf_.require(p + "hc_ffn_norm.weight");
            ly.hc_ffn_up          = &gguf_.require(p + "hc_ffn_up.weight");
            ly.hc_ffn_down_inject = gguf_.find(p + "hc_ffn_down_inject.weight");
            if (!ly.hc_ffn_down_inject) {
                ly.hc_ffn_down   = &gguf_.require(p + "hc_ffn_down.weight");
                ly.hc_ffn_inject = &gguf_.require(p + "hc_ffn_inject.weight");
            }

            if (ly.is_recr) {
                ly.wqkv_z         = &gguf_.require(p + "attn_qkv_gate.weight");
                ly.ssm_conv1d     = &gguf_.require(p + "ssm_conv1d.weight");
                ly.ssm_dt         = &gguf_.require(p + "ssm_dt.bias");
                ly.ssm_a          = &gguf_.require(p + "ssm_a");
                ly.ssm_beta_alpha = &gguf_.require(p + "ssm_beta_alpha.weight");
                ly.ssm_norm       = &gguf_.require(p + "ssm_norm.weight");
                ly.ssm_out        = &gguf_.require(p + "ssm_out.weight");
            } else {
                full_attn_idx_[l] = n_full++;
                ly.wq     = &gguf_.require(p + "attn_q.weight");
                ly.wk     = &gguf_.require(p + "attn_k.weight");
                ly.wv     = &gguf_.require(p + "attn_v.weight");
                ly.wo     = &gguf_.require(p + "attn_output.weight");
                ly.q_norm = &gguf_.require(p + "attn_q_norm.weight");
                ly.k_norm = &gguf_.require(p + "attn_k_norm.weight");
            }

            if (ly.is_ple) {
                ly.ple_key        = &gguf_.require(p + "ple_key.weight");
                ly.ple_value      = &gguf_.require(p + "ple_value.weight");
                ly.ple_norm_key   = &gguf_.require(p + "ple_norm_key.weight");
                ly.ple_norm_query = &gguf_.require(p + "ple_norm_query.weight");
                ly.ple_norm_conv  = &gguf_.require(p + "ple_norm_conv.weight");
                ly.ple_conv1d     = &gguf_.require(p + "ple_conv1d.weight");
            }

            ly.ffn_gate_inp       = &gguf_.require(p + "ffn_gate_inp.weight");
            ly.ffn_gate_exps      = &gguf_.require(p + "ffn_gate_exps.weight");
            ly.ffn_up_exps        = &gguf_.require(p + "ffn_up_exps.weight");
            ly.ffn_down_exps      = &gguf_.require(p + "ffn_down_exps.weight");
            ly.ffn_gate_inp_shexp = gguf_.find(p + "ffn_gate_inp_shexp.weight");
            ly.ffn_gate_shexp     = gguf_.find(p + "ffn_gate_shexp.weight");
            ly.ffn_up_shexp       = gguf_.find(p + "ffn_up_shexp.weight");
            ly.ffn_down_shexp     = gguf_.find(p + "ffn_down_shexp.weight");
        }
        // Sync actual expert count from tensor dims
        cfg_.n_expert = static_cast<int>(layers_[0].ffn_gate_inp->ne[1]);
        kv_caches_.resize(n_full);
        for (int i = 0; i < n_full; ++i) kv_caches_[i].init(opts_.max_ctx, cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_k8v4);
    }

    void init_buffers() {
        const int H = cfg_.n_embd;
        const int HC_DIM = cfg_.hc_count * H;
        const int k_dim = cfg_.ssm_n_group * cfg_.ssm_d_state;
        const int v_dim = cfg_.ssm_dt_rank * cfg_.ssm_d_state;
        const int c_dim = 2 * k_dim + v_dim;

        ssm_conv_state_.resize(cfg_.n_layer);
        ssm_state_.resize(cfg_.n_layer);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            if (cfg_.is_recr[l]) {
                ssm_conv_state_[l].assign(static_cast<size_t>(cfg_.ssm_conv_k - 1) * c_dim, 0.0f);
                ssm_state_[l].assign(static_cast<size_t>(cfg_.ssm_dt_rank) * cfg_.ssm_d_state * cfg_.ssm_d_state, static_cast<SsmElem>(0.0f));
            }
        }
        if (cfg_.has_ple) {
            const int hist = (cfg_.ple_conv_k - 1) * cfg_.ple_ngram_size;
            ple_conv_hist_.assign(static_cast<size_t>(hist + 1) * HC_DIM, 0.0f);
            ple_emb_.resize(H);
        }

        rope_inv_freq_.resize(cfg_.n_rot / 2);
        for (int i = 0; i < cfg_.n_rot / 2; ++i) {
            rope_inv_freq_[i] = 1.0f / std::pow(cfg_.rope_theta, (2.0f * i) / cfg_.n_rot);
        }

        buf_emb_.resize(H);
        res_hc_.resize(HC_DIM);
        cur_.resize(H);
        block_out_.resize(H);
        last_hidden_.resize(H);
        logits_.resize(cfg_.n_vocab);
        ple_key_buf_.resize(HC_DIM);
        ple_val_buf_.resize(H);
        ple_qry_buf_.resize(HC_DIM);
        ple_gated_buf_.resize(HC_DIM);
        ple_normed_buf_.resize(HC_DIM);
        hc_xn_.resize(HC_DIM);
        hc_lo_inj_.resize(cfg_.hc_lr + cfg_.hc_count);
        hc_gate_.resize(HC_DIM);
        qkvz_buf_.resize(c_dim + v_dim);
        ba_buf_.resize(2 * cfg_.ssm_dt_rank);
        ssm_y_all_.resize(v_dim);
        attn_q_full_.resize(cfg_.n_head * cfg_.n_head_dim * 2);
        attn_k_.resize(cfg_.n_head_kv * cfg_.n_head_dim);
        attn_v_.resize(cfg_.n_head_kv * cfg_.n_head_dim);
        attn_out_.resize(cfg_.n_head * cfg_.n_head_dim);
        router_logits_.resize(cfg_.n_expert);
        const int K = cfg_.n_expert_used;
        const int MI = cfg_.n_ff_exp;
        exp_outs_.resize(static_cast<size_t>(K) * H);
        exp_tg_.assign(K, std::vector<float>(MI));
        exp_tu_.assign(K, std::vector<float>(MI));
        exp_tmid_.assign(K, std::vector<float>(MI));
        exp_mq8_.assign(K, std::vector<BlockQ8_0>(MI / 32 + 2));
        exp_mq8k_.assign(K, std::vector<BlockQ8_K>(MI / 256 + 2));
        exp_mpre_.assign(K, std::vector<PreQ8_0_64>(MI / 64 + 2));
        sh_gate_.resize(cfg_.n_ff_shexp);
        sh_up_.resize(cfg_.n_ff_shexp);
        sh_out_.resize(H);

        const int max_k = std::max({HC_DIM, c_dim, cfg_.n_head * cfg_.n_head_dim});
        x_q8_.resize(max_k / 32 + 4);
        x_q8k_.resize(max_k / 256 + 4);
        x_pre32_.resize(max_k / 32 + 4);
        x_pre64_.resize(max_k / 64 + 4);
    }

    static inline bool needs_q8k(TensorType t) {
        return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K ||
               t == TensorType::IQ2_XXS || t == TensorType::IQ2_XS || t == TensorType::IQ1_S ||
               t == TensorType::IQ1_M;
    }

    void quantize_input(const float * x, int k, TensorType t) {
        if (t == TensorType::F32) return;
        if (needs_q8k(t)) {
            quantize_q8_K(x, x_q8k_.data(), k);
        } else {
            quantize_q8_0(x, x_q8_.data(), k);
            if (t == TensorType::Q2_0) prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), k);
            else if (t == TensorType::Q4_0 || t == TensorType::Q8_0) prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), k);
        }
    }

    void matvec_parallel(const TensorInfo & w, const float * x, float * dst) {
        if (htp_.ready && hcfg_.htp_dense_min_b <= 1) {
            if (const auto * hw = htp_.find(&w)) {
                htp_.run_linear(hw, 1, x, hw->K, dst, hw->M);
                return;
            }
        }
        const int k = static_cast<int>(w.ne[0]);
        const int m = static_cast<int>(w.ne[1]);
        const size_t rs = w.row_bytes();
        quantize_input(x, k, w.type);
        const PackedQ4Slot * pslot = (w.type == TensorType::Q4_0) ? find_packed_q4(&w) : nullptr;
        const int grain = (m >= 65536) ? 256 : ((m >= 1024) ? 64 : 16);
        pool_.parallel_steal(m, grain, [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre(pslot->packed, r0, r1, x_pre32_.data(), dst);
            } else if (w.type == TensorType::Q2_0) {
                matvec_q2_0_pre(w.data, rs, k, r0, r1, x_pre64_.data(), dst);
            } else if (w.type == TensorType::Q4_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = w.data + r * rs;
                    dot_q4_0_pre_4r(k, dst + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(k, w.data + r * rs, x_q8_.data());
            } else if (w.type == TensorType::Q8_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = w.data + r * rs;
                    dot_q8_0_pre_4r(k, dst + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) dst[r] = dot_q8_0_q8_0_1r(k, w.data + r * rs, x_q8_.data());
            } else {
                matvec_rows(w.type, w.data, rs, k, r0, r1, x, x_q8_.data(), x_q8k_.data(), dst);
            }
        });
    }

    // Batched LM Head across B tokens (ZERO malloc via ba_ + fast_exp_neg + reads output.weight ONCE!)
    void compute_lm_head_batch(int B, const float * H_in, float * const * y_ptrs) {
        const int V = cfg_.n_vocab;
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();
        const bool use_q8k = needs_q8k(output_->type);
        const bool use_f32 = (output_->type == TensorType::F32);
        const bool use_pre32 = (output_->type == TensorType::Q4_0 || output_->type == TensorType::Q8_0);
        batch_prepare_x(B, H_in, k, k, output_->type);
        const PackedQ4Slot * pslot = (output_->type == TensorType::Q4_0) ? find_packed_q4(output_) : nullptr;
        auto run_sub = [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
            } else if (use_pre32) {
                matvec_rows_pre32_batch(output_->type, output_->data, rs, k, r0, r1,
                                        ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, y_ptrs);
            } else {
                matvec_rows_batch(output_->type, output_->data, rs, k, r0, r1,
                                  use_f32 ? ba_.xf_ptrs.data() : nullptr,
                                  (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                                  use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                                  B, y_ptrs);
            }
        };
        auto run_range = [&](int start_r, int count_r) {
            if (count_r <= 0) return;
            pool_.parallel_steal(count_r, 256, [&](int o0, int o1) {
                run_sub(start_r + o0, start_r + o1);
            });
        };
        if (opts_.hot_head_tau <= 0.0f || V <= 65536) {
            run_range(0, V);
            return;
        }
        const int hot_n = 65536;
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        if (htp_.ready && B >= hcfg_.htp_dense_min_b && htp_.lm_hot) {
            htp_.run_lm_head_hot(B, H_in, y_ptrs);
        } else {
            run_range(0, hot_n);
            if (sp_end > sp_start) run_sub(sp_start, sp_end);
        }
        // Per-token selective cold fallback: only compute 215K cold rows for unconfident tokens!
        const float * uc_xf[68];
        const BlockQ8_0 * uc_q8[68];
        const BlockQ8_K * uc_q8k[68];
        const PreQ8_0_32 * uc_pre32[68];
        float * uc_y[68];
        int n_uc = 0;
        for (int t = 0; t < B; ++t) {
            float * d = y_ptrs[t];
            float m1 = -1e30f, m2 = -1e30f;
            for (int i = 0; i < hot_n; ++i) { float v = d[i]; if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v; }
            for (int i = sp_start; i < sp_end; ++i) { float v = d[i]; if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v; }
            bool ok = false;
            if (opts_.hot_head_tau >= 1.0f) ok = ((m1 - m2) >= opts_.hot_head_tau);
            else {
                float se = 0.0f;
                for (int i = 0; i < hot_n; ++i) se += fast_exp_neg(d[i] - m1);
                for (int i = sp_start; i < sp_end; ++i) se += fast_exp_neg(d[i] - m1);
                ok = ((1.0f / se) >= opts_.hot_head_tau);
            }
            if (ok) {
                for (int i = hot_n; i < sp_start; ++i) d[i] = -1e30f;
                for (int i = sp_end; i < V; ++i) d[i] = -1e30f;
            } else if (n_uc < 68) {
                uc_xf[n_uc]    = ba_.xf_ptrs[t];
                uc_q8[n_uc]    = ba_.q8_ptrs[t];
                uc_q8k[n_uc]   = ba_.q8k_ptrs[t];
                uc_pre32[n_uc] = ba_.pre32_ptrs[t];
                uc_y[n_uc]     = d;
                ++n_uc;
            }
        }
        if (n_uc == 0) return;
        auto run_uc = [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, uc_pre32, n_uc, uc_y);
            } else if (use_pre32) {
                matvec_rows_pre32_batch(output_->type, output_->data, rs, k, r0, r1, uc_pre32, uc_q8, n_uc, uc_y);
            } else {
                matvec_rows_batch(output_->type, output_->data, rs, k, r0, r1,
                                  use_f32 ? uc_xf : nullptr,
                                  (!use_f32 && !use_q8k) ? uc_q8 : nullptr,
                                  use_q8k ? uc_q8k : nullptr,
                                  n_uc, uc_y);
            }
        };
        if (sp_start > hot_n) {
            pool_.parallel_steal(sp_start - hot_n, 256, [&](int o0, int o1) { run_uc(hot_n + o0, hot_n + o1); });
        }
        if (V > sp_end) {
            pool_.parallel_steal(V - sp_end, 256, [&](int o0, int o1) { run_uc(sp_end + o0, sp_end + o1); });
        }
    }

    // Two-Stage Hot-64K LM Head (0 extra RAM! Evaluates top 64K BPE + special tokens first -> skips 74% / ~200 MiB of output.weight when confident!)
    void compute_lm_head(const float * h, float * dst) {
        const int V = cfg_.n_vocab;
        if (opts_.hot_head_tau <= 0.0f || V <= 65536) {
            matvec_parallel(*output_, h, dst);
            return;
        }
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();
        const int hot_n = 65536;
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        quantize_input(h, k, output_->type);

        // Stage 1: Hot 32K BPE tokens + Qwen4 special tokens (~36 MB in Q4_0 / 46 MB in Q5_K!)
        const PackedQ4Slot * pslot = (output_->type == TensorType::Q4_0) ? find_packed_q4(output_) : nullptr;
        auto lm_rows = [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre(pslot->packed, r0, r1, x_pre32_.data(), dst);
            } else if (output_->type == TensorType::Q2_0) {
                matvec_q2_0_pre(output_->data, rs, k, r0, r1, x_pre64_.data(), dst);
            } else if (output_->type == TensorType::Q4_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = output_->data + r * rs;
                    dot_q4_0_pre_4r(k, dst + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(k, output_->data + r * rs, x_q8_.data());
            } else {
                matvec_rows(output_->type, output_->data, rs, k, r0, r1, h, x_q8_.data(), x_q8k_.data(), dst);
            }
        };
        if (htp_.ready && hcfg_.htp_dense_min_b <= 1 && htp_.lm_hot) {
            float * y0[1] = { dst };
            htp_.run_lm_head_hot(1, h, y0);
        } else {
            pool_.parallel_steal(hot_n, 256, [&](int r0, int r1) { lm_rows(r0, r1); });
            if (sp_end > sp_start) lm_rows(sp_start, sp_end);
        }

        // Check confidence: Top-1 vs Top-2 margin >= hot_head_tau (or softmax mass >= hot_head_tau if tau < 1.0)
        float m1 = -1e30f, m2 = -1e30f;
        auto scan_range = [&](int a, int b) {
            for (int i = a; i < b; ++i) {
                const float v = dst[i];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
        };
        scan_range(0, hot_n);
        if (sp_end > sp_start) scan_range(sp_start, sp_end);

        bool confident = false;
        if (opts_.hot_head_tau >= 1.0f) {
            confident = ((m1 - m2) >= opts_.hot_head_tau);
        } else {
            // Softmax probability check over hot set
            float sum_e = 0.0f;
            for (int i = 0; i < hot_n; ++i) sum_e += fast_exp_neg(dst[i] - m1);
            for (int i = sp_start; i < sp_end; ++i) sum_e += fast_exp_neg(dst[i] - m1);
            confident = ((1.0f / sum_e) >= opts_.hot_head_tau);
        }
        if (confident) {
            // Fill skipped cold logits with -1e30f so argmax / sampling ignores them cleanly
            for (int i = hot_n; i < sp_start; ++i) dst[i] = -1e30f;
            for (int i = sp_end; i < V; ++i) dst[i] = -1e30f;
            return;
        }

        // Stage 2: Exact fallback on remaining cold rows!
        if (sp_start > hot_n) {
            pool_.parallel_steal(sp_start - hot_n, 256, [&](int o0, int o1) {
                lm_rows(hot_n + o0, hot_n + o1);
            });
        }
        if (V > sp_end) {
            pool_.parallel_steal(V - sp_end, 256, [&](int o0, int o1) {
                lm_rows(sp_end + o0, sp_end + o1);
            });
        }
    }

    // Wave 8/9: Zero-Malloc Quantize-Once helper into persistent BatchArena `ba_` (including PreQ8_0_64 i8mm for Q2_0!)
    void batch_prepare_x(int B, const float * X, int x_stride, int k, TensorType wt) {
        const bool use_q8k = needs_q8k(wt);
        const bool use_f32 = (wt == TensorType::F32);
        const bool use_pre32 = (wt == TensorType::Q4_0 || wt == TensorType::Q8_0);
        const bool use_pre64 = (wt == TensorType::Q2_0);
        for (int t = 0; t < B; ++t) {
            ba_.xf_ptrs[t] = X + static_cast<size_t>(t) * x_stride;
            ba_.q8_ptrs[t] = nullptr;
            ba_.q8k_ptrs[t] = nullptr;
            ba_.pre32_ptrs[t] = nullptr;
            ba_.pre64_ptrs[t] = nullptr;
        }
        if (!use_f32 && !use_q8k) {
            const int nb = k / 32;
            const int nb64 = k / 64;
            auto do_q = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    BlockQ8_0 * qptr = ba_.b_q8.data() + static_cast<size_t>(t) * nb;
                    quantize_q8_0(ba_.xf_ptrs[t], qptr, k);
                    ba_.q8_ptrs[t] = qptr;
                    if (use_pre32) {
                        PreQ8_0_32 * pptr = ba_.b_pre32.data() + static_cast<size_t>(t) * nb;
                        prepare_q8_0_32(qptr, pptr, k);
                        ba_.pre32_ptrs[t] = pptr;
                    } else if (use_pre64) {
                        PreQ8_0_64 * p64 = ba_.b_pre64.data() + static_cast<size_t>(t) * nb64;
                        prepare_q8_0_64(qptr, p64, k);
                        ba_.pre64_ptrs[t] = p64;
                    }
                }
            };
            if (B >= 8) pool_.parallel_steal(B, 4, do_q);
            else do_q(0, B);
        } else if (use_q8k) {
            const int nb = k / 256;
            auto do_qk = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    BlockQ8_K * qptr = ba_.b_q8k.data() + static_cast<size_t>(t) * nb;
                    quantize_q8_K(ba_.xf_ptrs[t], qptr, k);
                    ba_.q8k_ptrs[t] = qptr;
                }
            };
            if (B >= 8) pool_.parallel_steal(B, 4, do_qk);
            else do_qk(0, B);
        }
    }

    inline void batch_dispatch_sub(const TensorInfo & w, const PackedQ4Slot * pslot, int B,
                                   int r0, int r1, float * const * y_ptrs) const {
        const int k = static_cast<int>(w.ne[0]);
        const size_t rs = w.row_bytes();
        const bool use_q8k = needs_q8k(w.type);
        const bool use_f32 = (w.type == TensorType::F32);
        const bool use_pre32 = (w.type == TensorType::Q4_0 || w.type == TensorType::Q8_0);
        if (pslot) {
            matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
        } else if (w.type == TensorType::Q2_0) {
            matvec_q2_0_pre_batch(w.data, rs, k, r0, r1, ba_.pre64_ptrs.data(), B, y_ptrs);
        } else if (use_pre32) {
            matvec_rows_pre32_batch(w.type, w.data, rs, k, r0, r1,
                                    ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, y_ptrs);
        } else {
            matvec_rows_batch(w.type, w.data, rs, k, r0, r1,
                              use_f32 ? ba_.xf_ptrs.data() : nullptr,
                              (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                              use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                              B, y_ptrs);
        }
    }

    // Batched dense projection across B tokens (Zero-Malloc ba_ + Zero-Copy Adreno 750 Vulkan UMA -> PackedQ4_0 i8mm -> PreQ8_0_32!)
    void matvec_batch_parallel(const TensorInfo & w, int B, const float * X, int x_stride, float * Y, int y_stride, bool allow_vk = true) {
        if (B == 1) { matvec_parallel(w, X, Y); return; }
        if (htp_.ready && B >= hcfg_.htp_dense_min_b) {
            if (const auto * hw = htp_.find(&w)) {
                htp_.run_linear(hw, B, X, x_stride, Y, y_stride);
                return;
            }
        }
        const int k = static_cast<int>(w.ne[0]);
        const int m = static_cast<int>(w.ne[1]);
        const PackedQ4Slot * pslot = (w.type == TensorType::Q4_0) ? find_packed_q4(&w) : nullptr;
        for (int t = 0; t < B; ++t) {
            ba_.xf_ptrs[t] = X + static_cast<size_t>(t) * x_stride;
            ba_.y_ptrs[t]  = Y + static_cast<size_t>(t) * y_stride;
        }
        // Adreno 750 Zero-Copy Vulkan UMA fast path: 530.9 GF/s (2.07x faster than CPU NEON for B>=8!)
        if (allow_vk && pslot && pslot->vk_uma.buf && B >= 8 && B <= 64 && (m & 3) == 0) {
            if (vk_.gemm_packed_q4(pslot->vk_uma, static_cast<uint32_t>(m), static_cast<uint32_t>(k),
                                   ba_.xf_ptrs.data(), B, ba_.y_ptrs.data())) {
                return;
            }
        }
        batch_prepare_x(B, X, x_stride, k, w.type);
        const int grain = (m >= 256) ? 64 : 16;
        pool_.parallel_steal(m, grain, [&](int r0, int r1) {
            batch_dispatch_sub(w, pslot, B, r0, r1, ba_.y_ptrs.data());
        });
    }

    // Wave 8: Quantize-Once + Single-Barrier Fused Pair Projection (e.g. wqkv_z+beta_alpha, sh_gate+sh_up!)
    // Also supports heterogeneous (Q8_0/Q4_0 + F32) pairs like wqkv_z (Q8_0) + ssm_beta_alpha (F32)!
    void matvec_batch_pair_fused(const TensorInfo & w1, const TensorInfo & w2, int B,
                                 const float * X, int x_stride,
                                 float * Y1, int y1_stride, float * Y2, int y2_stride, bool allow_vk = true) {
        if (htp_.ready && B >= hcfg_.htp_dense_min_b) {
            const auto * hw1 = htp_.find(&w1);
            const auto * hw2 = htp_.find(&w2);
            if (hw1 && hw2 && hw1->K == hw2->K) {
                htp_.run_pair(hw1, hw2, B, X, x_stride, Y1, y1_stride, Y2, y2_stride);
                return;
            }
        }
        const int k = static_cast<int>(w1.ne[0]);
        const int m1 = static_cast<int>(w1.ne[1]);
        const int m2 = static_cast<int>(w2.ne[1]);
        const PackedQ4Slot * ps1 = (w1.type == TensorType::Q4_0) ? find_packed_q4(&w1) : nullptr;
        const PackedQ4Slot * ps2 = (w2.type == TensorType::Q4_0) ? find_packed_q4(&w2) : nullptr;
        // If Adreno Vulkan UMA handles w1 on B>=8, overlap w1 on GPU with w2 on CPU (allow_vk=false + separate vk_y_ptrs!)
        if (allow_vk && ps1 && ps1->vk_uma.buf && B >= 8 && B <= 64 && (m1 & 3) == 0) {
            for (int t = 0; t < B; ++t) {
                ba_.xf_ptrs[t]   = X + static_cast<size_t>(t) * x_stride;
                ba_.vk_y_ptrs[t] = Y1 + static_cast<size_t>(t) * y1_stride;
            }
            if (vk_.gemm_packed_q4_submit(ps1->vk_uma, static_cast<uint32_t>(m1), static_cast<uint32_t>(k),
                                          ba_.xf_ptrs.data(), B)) {
                matvec_batch_parallel(w2, B, X, x_stride, Y2, y2_stride, /*allow_vk=*/false);
                vk_.gemm_packed_q4_wait(static_cast<uint32_t>(m1), B, ba_.vk_y_ptrs.data());
                return;
            }
        }
        if (w1.type != w2.type && w2.type != TensorType::F32) {
            matvec_batch_parallel(w1, B, X, x_stride, Y1, y1_stride, allow_vk);
            matvec_batch_parallel(w2, B, X, x_stride, Y2, y2_stride, allow_vk);
            return;
        }
        batch_prepare_x(B, X, x_stride, k, w1.type);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Y1 + static_cast<size_t>(t) * y1_stride;
            ba_.y2_ptrs[t] = Y2 + static_cast<size_t>(t) * y2_stride;
        }
        pool_.parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
            if (r0 < m1) batch_dispatch_sub(w1, ps1, B, r0, std::min(r1, m1), ba_.y_ptrs.data());
            if (r1 > m1) batch_dispatch_sub(w2, ps2, B, std::max(0, r0 - m1), r1 - m1, ba_.y2_ptrs.data());
        });
    }

    // Wave 8: Quantize-Once + Single-Barrier Fused Triple Q+K+V Projection (+ Async Adreno Q overlapped with CPU K+V!)
    void matvec_batch_qkv_fused(const TensorInfo & wq, const TensorInfo & wk, const TensorInfo & wv, int B,
                                const float * X, int x_stride,
                                float * Yq, int yq_stride, float * Yk, int yk_stride, float * Yv, int yv_stride) {
        if (htp_.ready && B >= hcfg_.htp_dense_min_b) {
            const auto * hwq = htp_.find(&wq);
            const auto * hwk = htp_.find(&wk);
            const auto * hwv = htp_.find(&wv);
            if (hwq && hwk && hwv) {
                htp_.run_qkv(hwq, hwk, hwv, B, X, x_stride, Yq, yq_stride, Yk, yk_stride, Yv, yv_stride);
                return;
            }
        }
        const int k = static_cast<int>(wq.ne[0]);
        const int mq = static_cast<int>(wq.ne[1]);
        const int mk = static_cast<int>(wk.ne[1]);
        const int mv = static_cast<int>(wv.ne[1]);
        const PackedQ4Slot * psq = (wq.type == TensorType::Q4_0) ? find_packed_q4(&wq) : nullptr;
        const PackedQ4Slot * psk = (wk.type == TensorType::Q4_0) ? find_packed_q4(&wk) : nullptr;
        const PackedQ4Slot * psv = (wv.type == TensorType::Q4_0) ? find_packed_q4(&wv) : nullptr;
        // Async Adreno 750 Vulkan overlap: run huge wq on GPU while 6 CPU cores compute wk + wv simultaneously!
        if (psq && psq->vk_uma.buf && B >= 8 && B <= 64 && (mq & 3) == 0) {
            for (int t = 0; t < B; ++t) {
                ba_.xf_ptrs[t]   = X + static_cast<size_t>(t) * x_stride;
                ba_.vk_y_ptrs[t] = Yq + static_cast<size_t>(t) * yq_stride;
            }
            if (vk_.gemm_packed_q4_submit(psq->vk_uma, static_cast<uint32_t>(mq), static_cast<uint32_t>(k),
                                          ba_.xf_ptrs.data(), B)) {
                matvec_batch_pair_fused(wk, wv, B, X, x_stride, Yk, yk_stride, Yv, yv_stride, /*allow_vk=*/false);
                vk_.gemm_packed_q4_wait(static_cast<uint32_t>(mq), B, ba_.vk_y_ptrs.data());
                return;
            }
        }
        if (wq.type != wk.type || wq.type != wv.type) {
            matvec_batch_parallel(wq, B, X, x_stride, Yq, yq_stride);
            matvec_batch_parallel(wk, B, X, x_stride, Yk, yk_stride);
            matvec_batch_parallel(wv, B, X, x_stride, Yv, yv_stride);
            return;
        }
        batch_prepare_x(B, X, x_stride, k, wq.type);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Yq + static_cast<size_t>(t) * yq_stride;
            ba_.y2_ptrs[t] = Yk + static_cast<size_t>(t) * yk_stride;
            ba_.y3_ptrs[t] = Yv + static_cast<size_t>(t) * yv_stride;
        }
        pool_.parallel_steal(mq + mk + mv, 64, [&](int r0, int r1) {
            if (r0 < mq) batch_dispatch_sub(wq, psq, B, r0, std::min(r1, mq), ba_.y_ptrs.data());
            if (r1 > mq && r0 < mq + mk) batch_dispatch_sub(wk, psk, B, std::max(0, r0 - mq), std::min(r1 - mq, mk), ba_.y2_ptrs.data());
            if (r1 > mq + mk) batch_dispatch_sub(wv, psv, B, std::max(0, r0 - mq - mk), r1 - mq - mk, ba_.y3_ptrs.data());
        });
    }

    // Fast exact ARM64 NEON exp / sigmoid / silu (relative error < 3e-7, eliminates >1M scalar libm expf/token!)
#if defined(__aarch64__)
    static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
        const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        const float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
        // Minimax degree-5 polynomial for exp(r) on [-ln2/2, ln2/2]
        float32x4_t p = vdupq_n_f32(1.3888889e-3f);
        p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
        return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
    }

    static inline float32x4_t neon_sigmoid_f32x4(float32x4_t x) {
        const float32x4_t one = vdupq_n_f32(1.0f);
        return vdivq_f32(one, vaddq_f32(one, neon_exp_f32x4(vnegq_f32(x))));
    }

    static inline float32x4_t neon_silu_f32x4(float32x4_t x) {
        return vmulq_f32(x, neon_sigmoid_f32x4(x));
    }
#endif

    static inline void rmsnorm_1d(const float * x, const float * __restrict w,
                                  float * out, int n, float eps) {
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            float32x4_t a0 = vld1q_f32(x + i +  0), a1 = vld1q_f32(x + i +  4);
            float32x4_t a2 = vld1q_f32(x + i +  8), a3 = vld1q_f32(x + i + 12);
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / n + eps);
        const float32x4_t vinv = vdupq_n_f32(inv);
        i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(out + i +  0, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  0), vinv), vld1q_f32(w + i +  0)));
            vst1q_f32(out + i +  4, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  4), vinv), vld1q_f32(w + i +  4)));
            vst1q_f32(out + i +  8, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  8), vinv), vld1q_f32(w + i +  8)));
            vst1q_f32(out + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
        }
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#else
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / n + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
    }

    // Wave 8: Cached Direct pread() PLE lookup (16 MiB RAM cache hits -> 0 syscalls; misses read 36B/72B from UFS!)
    void read_ple_embedding_pread(int32_t token_id, float * out_emb) {
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        const int32_t eos = cfg_.ple_eos_token_id;
        int64_t ctx[8];
        ctx[0] = token_id;
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut && static_cast<int>(tok_history_.size()) >= s) {
                t = tok_history_[tok_history_.size() - s];
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        uint8_t raw_row[256]; // ple_row_bytes_ is 36B (Q2_0) or 72B (Q4_0)
        const int fd = gguf_.fd();
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg_.ple_mults[0];
            for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg_.ple_mults[j];
            const int base_h = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base_h + g;
                const uint64_t row = (mixed % cfg_.ple_vsizes[h]) + cfg_.ple_offsets[h];
                bool ok = ple_cache_.lookup(row, raw_row);
                if (!ok) {
                    const off_t off = static_cast<off_t>(ple_file_off_ + row * ple_row_bytes_);
                    const ssize_t got = ::pread(fd, raw_row, ple_row_bytes_, off);
                    ok = (got == static_cast<ssize_t>(ple_row_bytes_));
                    if (ok) ple_cache_.insert(row, raw_row);
                }
                if (ok) {
                    dequant_row_raw(ple_table_->type, raw_row, cfg_.ple_head_dim, out_emb + h * cfg_.ple_head_dim);
                } else {
                    std::memset(out_emb + h * cfg_.ple_head_dim, 0, cfg_.ple_head_dim * sizeof(float));
                }
            }
        }
    }

    // Wave 8: Parallel Batch PLE Lookup (cache hits in L2 + concurrent pread() misses across threadpool -> UFS QD=32!)
    void read_ple_batch_cached(const int32_t * tokens, int B, size_t hist_base, float * ple_b) {
        const int H = cfg_.n_embd;
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        const int nh = cfg_.ple_n_heads;
        const int hd = cfg_.ple_head_dim;
        const int32_t eos = cfg_.ple_eos_token_id;
        const size_t rb = ple_row_bytes_;

        ba_.ple_misses.clear();
        for (int t = 0; t < B; ++t) {
            int64_t ctx[8];
            ctx[0] = tokens[t];
            bool cut = false;
            const size_t cur_hist_len = hist_base + static_cast<size_t>(t);
            for (int s = 1; s < n_gram; ++s) {
                int32_t tok = -1;
                if (!cut && cur_hist_len >= static_cast<size_t>(s)) {
                    tok = tok_history_[cur_hist_len - static_cast<size_t>(s)];
                }
                cut = cut || tok < 0 || tok == eos;
                ctx[s] = cut ? eos : tok;
            }
            for (int n = 2; n <= n_gram; ++n) {
                uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg_.ple_mults[0];
                for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg_.ple_mults[j];
                const int base_h = (n - 2) * per_gram;
                for (int g = 0; g < per_gram; ++g) {
                    const int h = base_h + g;
                    const int idx = t * nh + h;
                    const uint64_t row = (mixed % cfg_.ple_vsizes[h]) + cfg_.ple_offsets[h];
                    ba_.ple_rows[idx] = row;
                    uint8_t * raw_dst = ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u;
                    if (!ple_cache_.lookup(row, raw_dst)) {
                        ba_.ple_misses.push_back(idx);
                    }
                }
            }
        }
        const int n_miss = static_cast<int>(ba_.ple_misses.size());
        if (n_miss > 0) {
            const int fd = gguf_.fd();
            auto fetch_miss = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    const int idx = ba_.ple_misses[m];
                    const uint64_t row = ba_.ple_rows[idx];
                    uint8_t * raw_dst = ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u;
                    const off_t off = static_cast<off_t>(ple_file_off_ + row * rb);
                    if (::pread(fd, raw_dst, rb, off) != static_cast<ssize_t>(rb)) {
                        ba_.ple_rows[idx] = PleRowCache::kEmpty;
                    }
                }
            };
            if (n_miss >= 8) pool_.parallel_steal(n_miss, 4, fetch_miss);
            else fetch_miss(0, n_miss);
            for (int m = 0; m < n_miss; ++m) {
                const int idx = ba_.ple_misses[m];
                const uint64_t row = ba_.ple_rows[idx];
                if (row != PleRowCache::kEmpty) {
                    ple_cache_.insert(row, ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u);
                }
            }
        }
        auto do_deq = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * out_emb = ple_b + static_cast<size_t>(t) * H;
                for (int h = 0; h < nh; ++h) {
                    const int idx = t * nh + h;
                    if (ba_.ple_rows[idx] != PleRowCache::kEmpty) {
                        dequant_row_raw(ple_table_->type, ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u,
                                        hd, out_emb + h * hd);
                    } else {
                        std::memset(out_emb + h * hd, 0, static_cast<size_t>(hd) * sizeof(float));
                    }
                }
            }
        };
        if (B >= 8) pool_.parallel_steal(B, 4, do_deq);
        else do_deq(0, B);
    }

    // Exact PLE block at layer 1 (zero-malloc! signed-sqrt sigmoid gate + dilated depthwise conv1d + silu)
    void run_ple_block(const Qwen4Layer & ly, const float * emb, float * res_hc) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        auto & key = ple_key_buf_;
        auto & val = ple_val_buf_;
        auto & qry = ple_qry_buf_;
        auto & gated = ple_gated_buf_;
        auto & normed = ple_normed_buf_;
        matvec_parallel(*ly.ple_key, emb, key.data());
        matvec_parallel(*ly.ple_value, emb, val.data());

        const float * wk = reinterpret_cast<const float *>(ly.ple_norm_key->data);
        const float * wq = reinterpret_cast<const float *>(ly.ple_norm_query->data);
        const float * wc = reinterpret_cast<const float *>(ly.ple_norm_conv->data);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(key.data() + c * H, wk + c * H, key.data() + c * H, H, cfg_.rms_eps);
            rmsnorm_1d(res_hc + c * H,     wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
            float s = 0.0f;
            for (int i = 0; i < H; ++i) s += key[c * H + i] * qry[c * H + i];
            s *= inv_sqrt_h;
            const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
            for (int i = 0; i < H; ++i) gated[c * H + i] = val[i] * g;
            rmsnorm_1d(gated.data() + c * H, wc + c * H, normed.data() + c * H, H, cfg_.rms_eps);
        }

        // Dilated depthwise causal conv (kern=4, dil=3 -> ring buffer of size hist+1 = 10)
        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;
        const int cur_slot = ple_hist_pos_ % ring_len;
        std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed.data(), HC_DIM * sizeof(float));

        const float * wconv = reinterpret_cast<const float *>(ly.ple_conv1d->data);
        for (int ch = 0; ch < HC_DIM; ++ch) {
            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                const int back = (kern - 1 - k) * dil;
                if (ple_hist_pos_ >= back) {
                    const int slot = (ple_hist_pos_ - back) % ring_len;
                    acc += wconv[ch * kern + k] * ple_conv_hist_[static_cast<size_t>(slot) * HC_DIM + ch];
                }
            }
            res_hc[ch] += gated[ch] + silu_f(acc);
        }
        ple_hist_pos_ += 1;
    }

    // Batched PLE block at layer 1 (Zero-Malloc ba_ + Fused Quantize-Once ple_key + ple_value!)
    void run_ple_batch(const Qwen4Layer & ly, int B, const float * emb_b, float * res_b) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        float * key_b = ba_.ple_key_b.data();
        float * val_b = ba_.ple_val_b.data();
        matvec_batch_pair_fused(*ly.ple_key, *ly.ple_value, B, emb_b, H, key_b, HC_DIM, val_b, H);

        const float * wk = reinterpret_cast<const float *>(ly.ple_norm_key->data);
        const float * wq = reinterpret_cast<const float *>(ly.ple_norm_query->data);
        const float * wc = reinterpret_cast<const float *>(ly.ple_norm_conv->data);
        const float * wconv = reinterpret_cast<const float *>(ly.ple_conv1d->data);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;

        if (spec_recording_) spec_rec_ple_.resize(static_cast<size_t>(B) * HC_DIM);
        for (int t = 0; t < B; ++t) {
            float * key = key_b + static_cast<size_t>(t) * HC_DIM;
            const float * val = val_b + static_cast<size_t>(t) * H;
            float * res_hc = res_b + static_cast<size_t>(t) * HC_DIM;
            auto & qry = ple_qry_buf_;
            auto & gated = ple_gated_buf_;
            auto & normed = ple_normed_buf_;
            for (int c = 0; c < HC; ++c) {
                rmsnorm_1d(key + c * H,    wk + c * H, key + c * H,        H, cfg_.rms_eps);
                rmsnorm_1d(res_hc + c * H, wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
                float s = 0.0f;
                for (int i = 0; i < H; ++i) s += key[c * H + i] * qry[c * H + i];
                s *= inv_sqrt_h;
                const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
                const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
                for (int i = 0; i < H; ++i) gated[c * H + i] = val[i] * g;
                rmsnorm_1d(gated.data() + c * H, wc + c * H, normed.data() + c * H, H, cfg_.rms_eps);
            }
            if (spec_recording_) {
                std::memcpy(spec_rec_ple_.data() + static_cast<size_t>(t) * HC_DIM, normed.data(), HC_DIM * sizeof(float));
            }
            const int cur_slot = ple_hist_pos_ % ring_len;
            std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed.data(), HC_DIM * sizeof(float));
            for (int ch = 0; ch < HC_DIM; ++ch) {
                float acc = 0.0f;
                for (int k = 0; k < kern; ++k) {
                    const int back = (kern - 1 - k) * dil;
                    if (ple_hist_pos_ >= back) {
                        const int slot = (ple_hist_pos_ - back) % ring_len;
                        acc += wconv[ch * kern + k] * ple_conv_hist_[static_cast<size_t>(slot) * HC_DIM + ch];
                    }
                }
                res_hc[ch] += gated[ch] + silu_f(acc);
            }
            ple_hist_pos_ += 1;
        }
    }

    // Fused Hyper-Connection Pre-Mix
    void run_hc_mix(const float * res_hc, const TensorInfo * w_norm, const TensorInfo * w_down_inj,
                    const TensorInfo * w_down, const TensorInfo * w_inj, const TensorInfo * w_up,
                    float * out_mixed, float * out_inj) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(res_hc + c * H, wn + c * H, hc_xn_.data() + c * H, H, cfg_.rms_eps);
        }
        if (w_down_inj) {
            matvec_parallel(*w_down_inj, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < cfg_.hc_lr; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj) {
                for (int c = 0; c < HC; ++c) out_inj[c] = hc_lo_inj_[cfg_.hc_lr + c] * inv_hc;
            }
        } else {
            matvec_parallel(*w_down, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < cfg_.hc_lr; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj && w_inj) {
                matvec_parallel(*w_inj, hc_xn_.data(), out_inj);
                for (int c = 0; c < HC; ++c) out_inj[c] *= inv_hc;
            }
        }
        matvec_parallel(*w_up, hc_lo_inj_.data(), hc_gate_.data());
#if defined(__aarch64__)
        if (HC == 4) {
            const float * x0 = hc_xn_.data() + 0 * H, * x1 = hc_xn_.data() + 1 * H;
            const float * x2 = hc_xn_.data() + 2 * H, * x3 = hc_xn_.data() + 3 * H;
            const float * g0 = hc_gate_.data() + 0 * H, * g1 = hc_gate_.data() + 1 * H;
            const float * g2 = hc_gate_.data() + 2 * H, * g3 = hc_gate_.data() + 3 * H;
            const float32x4_t v_inv = vdupq_n_f32(inv_hc);
            for (int i = 0; i < H; i += 4) {
                float32x4_t s = vmulq_f32(vld1q_f32(x0 + i), neon_sigmoid_f32x4(vld1q_f32(g0 + i)));
                s = vfmaq_f32(s, vld1q_f32(x1 + i), neon_sigmoid_f32x4(vld1q_f32(g1 + i)));
                s = vfmaq_f32(s, vld1q_f32(x2 + i), neon_sigmoid_f32x4(vld1q_f32(g2 + i)));
                s = vfmaq_f32(s, vld1q_f32(x3 + i), neon_sigmoid_f32x4(vld1q_f32(g3 + i)));
                vst1q_f32(out_mixed + i, vmulq_f32(s, v_inv));
            }
        } else {
            for (int i = 0; i < H; ++i) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += hc_xn_[c * H + i] * sigmoid_f(hc_gate_[c * H + i]);
                out_mixed[i] = s * inv_hc;
            }
        }
#else
        for (int i = 0; i < H; ++i) {
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) {
                const int idx = c * H + i;
                s += hc_xn_[idx] * sigmoid_f(hc_gate_[idx]);
            }
            out_mixed[i] = s * inv_hc;
        }
#endif
    }

    void hc_combine_inplace(float * __restrict res_hc, const float * __restrict block_out, const float * __restrict inj) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
#if defined(__aarch64__)
        if (HC == 4) {
            const float32x4_t w0 = vdupq_n_f32(2.0f * sigmoid_f(inj[0]));
            const float32x4_t w1 = vdupq_n_f32(2.0f * sigmoid_f(inj[1]));
            const float32x4_t w2 = vdupq_n_f32(2.0f * sigmoid_f(inj[2]));
            const float32x4_t w3 = vdupq_n_f32(2.0f * sigmoid_f(inj[3]));
            float * d0 = res_hc + 0 * H, * d1 = res_hc + 1 * H;
            float * d2 = res_hc + 2 * H, * d3 = res_hc + 3 * H;
            for (int i = 0; i < H; i += 4) {
                const float32x4_t b = vld1q_f32(block_out + i);
                vst1q_f32(d0 + i, vfmaq_f32(vld1q_f32(d0 + i), b, w0));
                vst1q_f32(d1 + i, vfmaq_f32(vld1q_f32(d1 + i), b, w1));
                vst1q_f32(d2 + i, vfmaq_f32(vld1q_f32(d2 + i), b, w2));
                vst1q_f32(d3 + i, vfmaq_f32(vld1q_f32(d3 + i), b, w3));
            }
            return;
        }
#endif
        for (int c = 0; c < HC; ++c) {
            const float w = 2.0f * sigmoid_f(inj[c]);
            float * dst = res_hc + c * H;
            for (int i = 0; i < H; ++i) dst[i] += block_out[i] * w;
        }
    }

    // Batched Hyper-Connection Pre-Mix (Zero-Malloc ba_ + PreQ8_0_32 i8mm SMMLA + 6-core NEON norm, SiLU & gated sum!)
    void run_hc_mix_batch(int B, const float * res_b, const TensorInfo * w_norm, const TensorInfo * w_down_inj,
                          const TensorInfo * w_down, const TensorInfo * w_inj, const TensorInfo * w_up,
                          float * out_mixed_b, float * out_inj_b) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        const int LR = cfg_.hc_lr;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);

        float * xn_b = ba_.xn_b.data();
        auto do_norm = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                for (int c = 0; c < HC; ++c) {
                    rmsnorm_1d(res_b + static_cast<size_t>(t) * HC_DIM + c * H, wn + c * H,
                               xn_b + static_cast<size_t>(t) * HC_DIM + c * H, H, cfg_.rms_eps);
                }
            }
        };
        if (B >= 6) pool_.parallel_steal(B, 2, [&](int a, int b) { do_norm(a, b); });
        else do_norm(0, B);

        float * lo_b = ba_.lo_b.data();
        if (w_down_inj) {
            float * li_b = ba_.li_b.data();
            matvec_batch_parallel(*w_down_inj, B, xn_b, HC_DIM, li_b, LR + HC);
            for (int t = 0; t < B; ++t) {
                const float * src = li_b + static_cast<size_t>(t) * (LR + HC);
                float * lo = lo_b + static_cast<size_t>(t) * LR;
#if defined(__aarch64__)
                const float32x4_t vi = vdupq_n_f32(inv_hc);
                int i = 0;
                for (; i + 3 < LR; i += 4) vst1q_f32(lo + i, neon_silu_f32x4(vmulq_f32(vld1q_f32(src + i), vi)));
                for (; i < LR; ++i) lo[i] = silu_f(src[i] * inv_hc);
#else
                for (int i = 0; i < LR; ++i) lo[i] = silu_f(src[i] * inv_hc);
#endif
                if (out_inj_b) {
                    for (int c = 0; c < HC; ++c) out_inj_b[t * HC + c] = src[LR + c] * inv_hc;
                }
            }
        } else {
            matvec_batch_parallel(*w_down, B, xn_b, HC_DIM, lo_b, LR);
            const int n_lo = B * LR;
#if defined(__aarch64__)
            const float32x4_t vi = vdupq_n_f32(inv_hc);
            int i = 0;
            for (; i + 3 < n_lo; i += 4) vst1q_f32(lo_b + i, neon_silu_f32x4(vmulq_f32(vld1q_f32(lo_b + i), vi)));
            for (; i < n_lo; ++i) lo_b[i] = silu_f(lo_b[i] * inv_hc);
#else
            for (int i = 0; i < n_lo; ++i) lo_b[i] = silu_f(lo_b[i] * inv_hc);
#endif
            if (out_inj_b && w_inj) {
                matvec_batch_parallel(*w_inj, B, xn_b, HC_DIM, out_inj_b, HC);
                for (int i = 0; i < B * HC; ++i) out_inj_b[i] *= inv_hc;
            }
        }
        float * gate_b = ba_.gate_b.data();
        matvec_batch_parallel(*w_up, B, lo_b, LR, gate_b, HC_DIM);
        auto do_mix = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const float * xn = xn_b + static_cast<size_t>(t) * HC_DIM;
                const float * gt = gate_b + static_cast<size_t>(t) * HC_DIM;
                float * om = out_mixed_b + static_cast<size_t>(t) * H;
#if defined(__aarch64__)
                if (HC == 4) {
                    const float32x4_t v_inv = vdupq_n_f32(inv_hc);
                    for (int i = 0; i < H; i += 4) {
                        float32x4_t s = vmulq_f32(vld1q_f32(xn + 0 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 0 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 1 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 1 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 2 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 2 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 3 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 3 * H + i)));
                        vst1q_f32(om + i, vmulq_f32(s, v_inv));
                    }
                    continue;
                }
#endif
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < HC; ++c) s += xn[c * H + i] * sigmoid_f(gt[c * H + i]);
                    om[i] = s * inv_hc;
                }
            }
        };
        if (B >= 6) pool_.parallel_steal(B, 2, [&](int a, int b) { do_mix(a, b); });
        else do_mix(0, B);
    }

    // Wave 9: State-Only DeltaNet rank-1 update (ARMv8.2 native FP16 state -> 32 KB/head fits 100% in L1D, 2x less BW!)
    static inline void deltanet_state_only(int dk, SsmElem * __restrict S,
                                           const float * __restrict kh, const float * __restrict vh,
                                           float beta, float decay) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            __fp16 * srow = S + j * dk;
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                const float16x8_t h01 = vld1q_f16(srow + i + 0);
                const float16x8_t h23 = vld1q_f16(srow + i + 8);
                dk0 = vfmaq_f32(dk0, vcvt_f32_f16(vget_low_f16(h01)),  vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vcvt_f32_f16(vget_high_f16(h01)), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vcvt_f32_f16(vget_low_f16(h23)),  vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vcvt_f32_f16(vget_high_f16(h23)), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            for (int i = 0; i < dk; i += 16) {
                const float16x8_t h01 = vld1q_f16(srow + i + 0);
                const float16x8_t h23 = vld1q_f16(srow + i + 8);
                const float32x4_t s0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h01)),  v_dec), v_dj, vld1q_f32(kh + i +  0));
                const float32x4_t s1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h01)), v_dec), v_dj, vld1q_f32(kh + i +  4));
                const float32x4_t s2 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h23)),  v_dec), v_dj, vld1q_f32(kh + i +  8));
                const float32x4_t s3 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h23)), v_dec), v_dj, vld1q_f32(kh + i + 12));
                vst1q_f16(srow + i + 0, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                vst1q_f16(srow + i + 8, vcombine_f16(vcvt_f16_f32(s2), vcvt_f16_f32(s3)));
            }
        }
#elif defined(__aarch64__)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                dk0 = vfmaq_f32(dk0, vld1q_f32(srow + i +  0), vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vld1q_f32(srow + i +  4), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vld1q_f32(srow + i +  8), vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vld1q_f32(srow + i + 12), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            for (int i = 0; i < dk; i += 16) {
                vst1q_f32(srow + i +  0, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0)));
                vst1q_f32(srow + i +  4, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4)));
                vst1q_f32(srow + i +  8, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8)));
                vst1q_f32(srow + i + 12, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12)));
            }
        }
#else
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float dot_k = 0.0f;
            for (int i = 0; i < dk; ++i) dot_k += srow[i] * kh[i];
            const float dj = (vh[j] - dot_k * decay) * beta;
            for (int i = 0; i < dk; ++i) srow[i] = srow[i] * decay + dj * kh[i];
        }
#endif
    }

    // Wave 9: Explicit ARMv8.2 FP16-State Single-Store Fused DeltaNet head step (32 KB/head L1D-resident, FP32 math!)
    static inline void deltanet_head_fused(int dk, SsmElem * __restrict S,
                                           const float * __restrict qh, const float * __restrict kh,
                                           const float * __restrict vh, const float * __restrict zh,
                                           const float * __restrict ssm_nw,
                                           float beta, float decay, float scale, float rms_eps,
                                           float * __restrict yh) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            __fp16 * srow = S + j * dk;
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                const float16x8_t h01 = vld1q_f16(srow + i + 0);
                const float16x8_t h23 = vld1q_f16(srow + i + 8);
                dk0 = vfmaq_f32(dk0, vcvt_f32_f16(vget_low_f16(h01)),  vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vcvt_f32_f16(vget_high_f16(h01)), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vcvt_f32_f16(vget_low_f16(h23)),  vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vcvt_f32_f16(vget_high_f16(h23)), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
            float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                const float16x8_t h01 = vld1q_f16(srow + i + 0);
                const float16x8_t h23 = vld1q_f16(srow + i + 8);
                const float32x4_t s0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h01)),  v_dec), v_dj, vld1q_f32(kh + i +  0));
                const float32x4_t s1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h01)), v_dec), v_dj, vld1q_f32(kh + i +  4));
                const float32x4_t s2 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h23)),  v_dec), v_dj, vld1q_f32(kh + i +  8));
                const float32x4_t s3 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h23)), v_dec), v_dj, vld1q_f32(kh + i + 12));
                vst1q_f16(srow + i + 0, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                vst1q_f16(srow + i + 8, vcombine_f16(vcvt_f16_f32(s2), vcvt_f16_f32(s3)));
                dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
                dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
                dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
                dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
            }
            yh[j] = vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) * scale;
        }
        float32x4_t ss0 = vdupq_n_f32(0), ss1 = vdupq_n_f32(0);
        for (int j = 0; j < dk; j += 8) {
            float32x4_t y0 = vld1q_f32(yh + j + 0), y1 = vld1q_f32(yh + j + 4);
            ss0 = vfmaq_f32(ss0, y0, y0); ss1 = vfmaq_f32(ss1, y1, y1);
        }
        const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vaddq_f32(ss0, ss1)) / dk + rms_eps));
        for (int j = 0; j < dk; j += 4) {
            float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + j), vinv), vld1q_f32(ssm_nw + j));
            vst1q_f32(yh + j, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + j))));
        }
#elif defined(__aarch64__)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            // Pass 1: READ-ONLY dot(srow, kh) -> ZERO stores, ZERO store-to-load forwarding stalls!
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                dk0 = vfmaq_f32(dk0, vld1q_f32(srow + i +  0), vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vld1q_f32(srow + i +  4), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vld1q_f32(srow + i +  8), vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vld1q_f32(srow + i + 12), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            // Pass 2: Fused decay + rank-1 update + SINGLE store + output dot_q!
            float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
            float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0));
                float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4));
                float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8));
                float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12));
                vst1q_f32(srow + i +  0, s0); vst1q_f32(srow + i +  4, s1);
                vst1q_f32(srow + i +  8, s2); vst1q_f32(srow + i + 12, s3);
                dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
                dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
                dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
                dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
            }
            yh[j] = vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) * scale;
        }
        float32x4_t ss0 = vdupq_n_f32(0), ss1 = vdupq_n_f32(0);
        for (int j = 0; j < dk; j += 8) {
            float32x4_t y0 = vld1q_f32(yh + j + 0), y1 = vld1q_f32(yh + j + 4);
            ss0 = vfmaq_f32(ss0, y0, y0); ss1 = vfmaq_f32(ss1, y1, y1);
        }
        const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vaddq_f32(ss0, ss1)) / dk + rms_eps));
        for (int j = 0; j < dk; j += 4) {
            float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + j), vinv), vld1q_f32(ssm_nw + j));
            vst1q_f32(yh + j, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + j))));
        }
#else
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float dot_k = 0.0f;
            for (int i = 0; i < dk; ++i) {
                const float sv = srow[i] * decay;
                srow[i] = sv;
                dot_k += sv * kh[i];
            }
            const float dj = (vh[j] - dot_k) * beta;
            float dot_q = 0.0f;
            for (int i = 0; i < dk; ++i) {
                const float sv = srow[i] + dj * kh[i];
                srow[i] = sv;
                dot_q += sv * qh[i];
            }
            yh[j] = dot_q * scale;
        }
        float ss = 0.0f;
        for (int j = 0; j < dk; ++j) ss += yh[j] * yh[j];
        const float inv = 1.0f / std::sqrt(ss / dk + rms_eps);
        for (int j = 0; j < dk; ++j) yh[j] = yh[j] * inv * ssm_nw[j] * sigmoid_f(zh[j]);
#endif
    }

    // Fused Single-Pass Gated DeltaNet (Single-barrier wqkv_z+beta_alpha + NEON conv1d+silu + 1-store DeltaNet!)
    void run_deltanet_step(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        // Fused single-quantization + single-barrier wqkv_z + ssm_beta_alpha dispatch (supports F32 beta_alpha too!)
        if (htp_.ready && hcfg_.htp_dense_min_b <= 1 && htp_.find(ly.wqkv_z) && htp_.find(ly.ssm_beta_alpha)) {
            const auto * hw1 = htp_.find(ly.wqkv_z);
            const auto * hw2 = htp_.find(ly.ssm_beta_alpha);
            htp_.run_pair(hw1, hw2, 1, x, hw1->K, qkvz_buf_.data(), hw1->M, ba_buf_.data(), hw2->M);
        } else if ((ly.wqkv_z->type == TensorType::Q4_0 || ly.wqkv_z->type == TensorType::Q8_0) &&
            (ly.ssm_beta_alpha->type == ly.wqkv_z->type || ly.ssm_beta_alpha->type == TensorType::F32)) {
            const int k_in = static_cast<int>(ly.wqkv_z->ne[0]);
            const int m1 = static_cast<int>(ly.wqkv_z->ne[1]);
            const int m2 = static_cast<int>(ly.ssm_beta_alpha->ne[1]);
            const size_t rs1 = ly.wqkv_z->row_bytes(), rs2 = ly.ssm_beta_alpha->row_bytes();
            const TensorType wt = ly.wqkv_z->type;
            const TensorType wt2 = ly.ssm_beta_alpha->type;
            quantize_input(x, k_in, wt);
            const PackedQ4Slot * ps1 = (wt == TensorType::Q4_0) ? find_packed_q4(ly.wqkv_z) : nullptr;
            const PackedQ4Slot * ps2 = (wt2 == TensorType::Q4_0) ? find_packed_q4(ly.ssm_beta_alpha) : nullptr;
            auto mv_dn = [&](const TensorInfo * t, TensorType tt, const PackedQ4Slot * ps, size_t rs, int r0, int r1, float * d) {
                if (ps) {
                    matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                    return;
                }
                if (tt == TensorType::F32) {
                    matvec_rows(TensorType::F32, t->data, rs, k_in, r0, r1, x, nullptr, nullptr, d);
                    return;
                }
                int r = r0;
                if (tt == TensorType::Q4_0) {
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = t->data + r * rs;
                        dot_q4_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                } else {
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = t->data + r * rs;
                        dot_q8_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) d[r] = dot_q8_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                }
            };
            pool_.parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
                if (r0 < m1) mv_dn(ly.wqkv_z, wt, ps1, rs1, r0, std::min(r1, m1), qkvz_buf_.data());
                if (r1 > m1) mv_dn(ly.ssm_beta_alpha, wt2, ps2, rs2, std::max(0, r0 - m1), r1 - m1, ba_buf_.data());
            });
        } else {
            matvec_parallel(*ly.wqkv_z, x, qkvz_buf_.data());
            matvec_parallel(*ly.ssm_beta_alpha, x, ba_buf_.data());
        }

        float * cstate = ssm_conv_state_[l].data();
        const float * wconv = reinterpret_cast<const float *>(ly.ssm_conv1d->data);
        for (int ch = 0; ch < c_dim; ++ch) {
            const float cur_v = qkvz_buf_[ch];
            float * h = cstate + ch * (K - 1);
            float acc = wconv[ch * K + (K - 1)] * cur_v;
            for (int k = 0; k < K - 1; ++k) acc += wconv[ch * K + k] * h[k];
            for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
            h[K - 2] = cur_v;
            qkvz_buf_[ch] = acc;
        }
#if defined(__aarch64__)
        for (int ch = 0; ch < c_dim; ch += 4) {
            vst1q_f32(qkvz_buf_.data() + ch, neon_silu_f32x4(vld1q_f32(qkvz_buf_.data() + ch)));
        }
#else
        for (int ch = 0; ch < c_dim; ++ch) qkvz_buf_[ch] = silu_f(qkvz_buf_[ch]);
#endif

        float * q_base = qkvz_buf_.data();
        float * k_base = qkvz_buf_.data() + k_dim;
        float * v_base = qkvz_buf_.data() + 2 * k_dim;
        const float * z_base = qkvz_buf_.data() + c_dim;
        for (int h = 0; h < nk; ++h) {
            float * qh = q_base + h * dk;
            float * kh = k_base + h * dk;
            float sq = 0.0f, sk = 0.0f;
            for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
            const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
            const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
            for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
        }

        const float * ssm_a = reinterpret_cast<const float *>(ly.ssm_a->data);
        const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
        const float * ssm_nw = reinterpret_cast<const float *>(ly.ssm_norm->data);
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

        pool_.parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv % nk;
                deltanet_head_fused(
                    dk, ssm_state_[l].data() + static_cast<size_t>(hv) * dk * dk,
                    q_base + hk * dk, k_base + hk * dk, v_base + hv * dk, z_base + hv * dk,
                    ssm_nw, sigmoid_f(ba_buf_[hv]),
                    std::exp(ssm_a[hv] * softplus_f(ba_buf_[nv + hv] + ssm_dt[hv])),
                    scale, cfg_.rms_eps, ssm_y_all_.data() + hv * dk);
            }
        });

        matvec_parallel(*ly.ssm_out, ssm_y_all_.data(), out);
    }

    // Wave 8 Batched DeltaNet: Zero-Malloc ba_ + Fused Pair Projection + Zero-60MB-Copy Speculative Read-Only Mode!
    void run_deltanet_batch(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int qkvz_dim = c_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        float * qkvz_b = ba_.qkvz_b.data();
        float * ba_b   = ba_.ba_b.data();
        float * y_b    = ba_.y_b.data();

        matvec_batch_pair_fused(*ly.wqkv_z, *ly.ssm_beta_alpha, B, cur_b, H, qkvz_b, qkvz_dim, ba_b, 2 * nv);
        if (spec_recording_) {
            spec_rec_conv_[l].resize(static_cast<size_t>(B) * c_dim);
            for (int t = 0; t < B; ++t) {
                std::memcpy(spec_rec_conv_[l].data() + static_cast<size_t>(t) * c_dim,
                            qkvz_b + static_cast<size_t>(t) * qkvz_dim, static_cast<size_t>(c_dim) * sizeof(float));
            }
            spec_rec_ba_[l].resize(static_cast<size_t>(B) * 2 * nv);
            std::memcpy(spec_rec_ba_[l].data(), ba_b, static_cast<size_t>(B) * 2 * nv * sizeof(float));
        }

        // Conv1d + NEON SiLU + L2-norm across B tokens (6-core parallelized across channels!)
        // In spec_recording_ mode, shift history in a local stack register so ssm_conv_state_[l] is untouched!
        float * cstate = ssm_conv_state_[l].data();
        const float * wconv = reinterpret_cast<const float *>(ly.ssm_conv1d->data);
        const bool ro_spec = spec_recording_;
        auto do_conv = [&](int ch0, int ch1) {
            if (!ro_spec) {
                for (int t = 0; t < B; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    for (int ch = ch0; ch < ch1; ++ch) {
                        const float cur_v = qkv[ch];
                        float * h = cstate + ch * (K - 1);
                        float acc = wconv[ch * K + (K - 1)] * cur_v;
                        for (int k = 0; k < K - 1; ++k) acc += wconv[ch * K + k] * h[k];
                        for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
                        h[K - 2] = cur_v;
                        qkv[ch] = acc;
                    }
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            } else {
                for (int ch = ch0; ch < ch1; ++ch) {
                    float h[8];
                    const float * src_h = cstate + ch * (K - 1);
                    for (int k = 0; k < K - 1; ++k) h[k] = src_h[k];
                    const float * wc = wconv + ch * K;
                    for (int t = 0; t < B; ++t) {
                        float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                        const float cur_v = qkv[ch];
                        float acc = wc[K - 1] * cur_v;
                        for (int k = 0; k < K - 1; ++k) acc += wc[k] * h[k];
                        for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
                        h[K - 2] = cur_v;
                        qkv[ch] = acc;
                    }
                }
                for (int t = 0; t < B; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            }
        };
        if (B >= 4) pool_.parallel_steal(c_dim, 256, [&](int a, int b) { do_conv(a, b); });
        else do_conv(0, c_dim);
        for (int t = 0; t < B; ++t) {
            float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
            for (int h = 0; h < nk; ++h) {
                float * qh = qkv + h * dk;
                float * kh = qkv + k_dim + h * dk;
                float sq = 0.0f, sk = 0.0f;
                for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
                const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
                for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
            }
        }
        if (ro_spec) {
            // Save ALREADY post-conv1d+SiLU+L2-norm (k, v) only -> zero conv1d/SiLU/L2-norm recompute on commit!
            const int kv_dim = k_dim + v_dim;
            spec_rec_kv_[l].resize(static_cast<size_t>(B) * kv_dim);
            for (int t = 0; t < B; ++t) {
                std::memcpy(spec_rec_kv_[l].data() + static_cast<size_t>(t) * kv_dim,
                            qkvz_b + static_cast<size_t>(t) * qkvz_dim + k_dim, static_cast<size_t>(kv_dim) * sizeof(float));
            }
        }

        const float * ssm_a = reinterpret_cast<const float *>(ly.ssm_a->data);
        const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
        const float * ssm_nw = reinterpret_cast<const float *>(ly.ssm_norm->data);
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

        // Parallelize across the 32 independent V-heads: each thread runs all B tokens while S stays HOT in L1D!
        // In spec_recording_ mode, copy each 32 KB (FP16) head state into ba_.spec_s_tmp so ssm_state_[l] is UNTOUCHED!
        pool_.parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv % nk;
                const size_t head_elems = static_cast<size_t>(dk) * dk;
                SsmElem * S_perm = ssm_state_[l].data() + static_cast<size_t>(hv) * head_elems;
                SsmElem * S = S_perm;
                if (ro_spec) {
                    S = ba_.spec_s_tmp.data() + static_cast<size_t>(hv) * head_elems;
                    std::memcpy(S, S_perm, head_elems * sizeof(SsmElem));
                }
                for (int t = 0; t < B; ++t) {
                    const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                    deltanet_head_fused(
                        dk, S,
                        qkv + hk * dk, qkv + k_dim + hk * dk, qkv + 2 * k_dim + hv * dk, qkv + c_dim + hv * dk,
                        ssm_nw, sigmoid_f(ba[hv]),
                        std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])),
                        scale, cfg_.rms_eps, y_b + static_cast<size_t>(t) * v_dim + hv * dk);
                }
            }
        });

        matvec_batch_parallel(*ly.ssm_out, B, y_b, v_dim, out_b, H);
    }

    // Full GQA Attention (16Q / 2KV, Q8_0 KV Cache, NeoX Partial RoPE 64/256, Sigmoid Output Gate!)
    void run_full_attn_step(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int nrot = cfg_.n_rot;
        const int half = nrot / 2;
        const int kv_idx = full_attn_idx_[l];
        auto & kv = kv_caches_[kv_idx];

        // Fused single-quantization + single-barrier Q+K+V dispatch (PreQ8_0_32 for Q4_0/Q8_0!)
        const int mq = static_cast<int>(ly.wq->ne[1]);
        const int mk = static_cast<int>(ly.wk->ne[1]);
        const int mv = static_cast<int>(ly.wv->ne[1]);
        const int k_in = static_cast<int>(ly.wq->ne[0]);
        if (htp_.ready && hcfg_.htp_dense_min_b <= 1 && htp_.find(ly.wq) && htp_.find(ly.wk) && htp_.find(ly.wv)) {
            const auto * hwq = htp_.find(ly.wq);
            const auto * hwk = htp_.find(ly.wk);
            const auto * hwv = htp_.find(ly.wv);
            htp_.run_qkv(hwq, hwk, hwv, 1, x, hwq->K, attn_q_full_.data(), hwq->M, attn_k_.data(), hwk->M, attn_v_.data(), hwv->M);
        } else if (ly.wq->type == ly.wk->type && ly.wq->type == ly.wv->type) {
            quantize_input(x, k_in, ly.wq->type);
            const size_t rsq = ly.wq->row_bytes(), rsk = ly.wk->row_bytes(), rsv = ly.wv->row_bytes();
            const int total = mq + mk + mv;
            const PackedQ4Slot * psq = (ly.wq->type == TensorType::Q4_0) ? find_packed_q4(ly.wq) : nullptr;
            const PackedQ4Slot * psk = (ly.wk->type == TensorType::Q4_0) ? find_packed_q4(ly.wk) : nullptr;
            const PackedQ4Slot * psv = (ly.wv->type == TensorType::Q4_0) ? find_packed_q4(ly.wv) : nullptr;
            auto mv_sub = [&](const TensorInfo * t, const PackedQ4Slot * ps, size_t rs, int r0, int r1, float * d) {
                if (ps) {
                    matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                    return;
                }
                if (t->type == TensorType::Q2_0) {
                    matvec_q2_0_pre(t->data, rs, k_in, r0, r1, x_pre64_.data(), d);
                } else if (t->type == TensorType::Q4_0) {
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = t->data + r * rs;
                        dot_q4_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                } else {
                    matvec_rows(t->type, t->data, rs, k_in, r0, r1, x, x_q8_.data(), x_q8k_.data(), d);
                }
            };
            pool_.parallel_steal(total, 64, [&](int r0, int r1) {
                if (r0 < mq) mv_sub(ly.wq, psq, rsq, r0, std::min(r1, mq), attn_q_full_.data());
                if (r1 > mq && r0 < mq + mk) mv_sub(ly.wk, psk, rsk, std::max(0, r0 - mq), std::min(r1 - mq, mk), attn_k_.data());
                if (r1 > mq + mk) mv_sub(ly.wv, psv, rsv, std::max(0, r0 - mq - mk), std::min(r1 - mq - mk, mv), attn_v_.data());
            });
        } else {
            matvec_parallel(*ly.wq, x, attn_q_full_.data());
            matvec_parallel(*ly.wk, x, attn_k_.data());
            matvec_parallel(*ly.wv, x, attn_v_.data());
        }

        const float * qnw = reinterpret_cast<const float *>(ly.q_norm->data);
        const float * knw = reinterpret_cast<const float *>(ly.k_norm->data);

        // Precompute cos/sin for current position
        float c_tab[64], s_tab[64];
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(pos_) * rope_inv_freq_[i];
            c_tab[i] = std::cos(ang);
            s_tab[i] = std::sin(ang);
        }

        // Normalize & RoPE K, then store Q8_0 K & (Q8_0 or Q4_0 K8V4) V into KV cache
        for (int hk = 0; hk < nkv; ++hk) {
            float * kh = attn_k_.data() + hk * dh;
            rmsnorm_1d(kh, knw, kh, dh, cfg_.rms_eps);
            for (int i = 0; i < half; ++i) {
                const float x0 = kh[i], x1 = kh[i + half];
                kh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                kh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
            }
            quantize_q8_0(kh, kv.k_ptr(pos_, hk), dh);
            if (kv.v_q4) quantize_q4_0(attn_v_.data() + hk * dh, kv.v4_ptr(pos_, hk), dh);
            else         quantize_q8_0(attn_v_.data() + hk * dh, kv.v_ptr(pos_, hk),  dh);
        }

        const int seq_len = pos_ + 1;
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;

        // Wave 8: Online Single-Pass Fused GQA-4x SDOT FlashAttention (4x fewer KV loads, 0 attn_scores_ RAM, K8V4!)
        if ((gqa & 3) == 0 && dh <= 256) {
            const int n_groups = nh / 4;
            pool_.parallel_steal(n_groups, 1, [&](int g0, int g1) {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                alignas(64) float acc[4][256];
                for (int gr = g0; gr < g1; ++gr) {
                    const int hbase = gr * 4;
                    const int hk = hbase / gqa;
                    const float * gh[4];
                    for (int q = 0; q < 4; ++q) {
                        float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                        gh[q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                            qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                        }
                        quantize_q8_0(qh, qq[q], dh);
                        for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                        std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                    }
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int t = 0; t < seq_len; ++t) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(t, hk), qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (kv.v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v4_ptr(t, hk), w[0], w[1], w[2], w[3]);
                        else         accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v_ptr(t, hk),  w[0], w[1], w[2], w[3]);
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        float * oh = attn_out_.data() + (hbase + q) * dh;
#if defined(__aarch64__)
                        const float32x4_t vi = vdupq_n_f32(inv_e);
                        for (int i = 0; i < dh; i += 4) {
                            vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                        }
#else
                        for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                    }
                }
            });
        } else {
            pool_.parallel_steal(nh, 2, [&](int h0, int h1) {
                std::vector<float> acc(dh);
                for (int h = h0; h < h1; ++h) {
                    float * qh = attn_q_full_.data() + h * (2 * dh);
                    const float * gh = qh + dh;
                    rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                        qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                    }
                    const int hk = h / gqa;
                    float m = -1e30f, se = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (int t = 0; t < seq_len; ++t) {
                        const float sc = dot_q8_0_f32_1r(dh, kv.k_ptr(t, hk), qh) * scale;
                        float w = 0.0f;
                        if (sc > m) {
                            const float rs = fast_exp_neg(m - sc);
                            se = se * rs + 1.0f;
                            for (int i = 0; i < dh; ++i) acc[i] *= rs;
                            m = sc; w = 1.0f;
                        } else if (sc > m - 14.0f) {
                            w = fast_exp_neg(sc - m);
                            se += w;
                        }
                        if (w > 0.0f) {
                            if (kv.v_q4) accum_q4_0_v(acc.data(), kv.v4_ptr(t, hk), dh, w);
                            else         accum_q8_0_v(acc.data(), kv.v_ptr(t, hk),  dh, w);
                        }
                    }
                    const float inv_e = 1.0f / std::max(se, 1e-12f);
                    float * oh = attn_out_.data() + h * dh;
                    for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
                }
            });
        }

        matvec_parallel(*ly.wo, attn_out_.data(), out);
    }

    // Wave 8 Batched Full GQA Attention: Zero-Malloc ba_ + Fused QKV + Online GQA-4x SDOT FlashAttention + K8V4!
    void run_full_attn_batch(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int nrot = cfg_.n_rot;
        const int half = nrot / 2;
        const int q_dim = nh * dh * 2;
        const int kv_dim = nkv * dh;
        const int o_dim = nh * dh;
        const int kv_idx = full_attn_idx_[l];
        auto & kv = kv_caches_[kv_idx];

        float * q_b    = ba_.q_b.data();
        float * k_b    = ba_.k_b.data();
        float * v_b    = ba_.v_b.data();
        float * aout_b = ba_.aout_b.data();
        float * c_all  = ba_.c_all.data();
        float * s_all  = ba_.s_all.data();

        matvec_batch_qkv_fused(*ly.wq, *ly.wk, *ly.wv, B, cur_b, H, q_b, q_dim, k_b, kv_dim, v_b, kv_dim);

        const float * qnw = reinterpret_cast<const float *>(ly.q_norm->data);
        const float * knw = reinterpret_cast<const float *>(ly.k_norm->data);
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;

        // 1. Precompute cos/sin for all B positions & populate Q8_0 K + (Q8_0 or Q4_0 K8V4) V cache
        for (int t = 0; t < B; ++t) {
            const int p = pos_ + t;
            float * ct = c_all + static_cast<size_t>(t) * half;
            float * st = s_all + static_cast<size_t>(t) * half;
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(p) * rope_inv_freq_[i];
                ct[i] = std::cos(ang);
                st[i] = std::sin(ang);
            }
            for (int hk = 0; hk < nkv; ++hk) {
                float * kh = k_b + static_cast<size_t>(t) * kv_dim + hk * dh;
                rmsnorm_1d(kh, knw, kh, dh, cfg_.rms_eps);
                for (int i = 0; i < half; ++i) {
                    const float x0 = kh[i], x1 = kh[i + half];
                    kh[i]        = x0 * ct[i] - x1 * st[i];
                    kh[i + half] = x0 * st[i] + x1 * ct[i];
                }
                quantize_q8_0(kh, kv.k_ptr(p, hk), dh);
                const float * vh = v_b + static_cast<size_t>(t) * kv_dim + hk * dh;
                if (kv.v_q4) quantize_q4_0(vh, kv.v4_ptr(p, hk), dh);
                else         quantize_q8_0(vh, kv.v_ptr(p, hk),  dh);
            }
        }

        // 2. Online Single-Pass Fused GQA-4x SDOT FlashAttention across all B causal tokens!
        if ((gqa & 3) == 0 && dh <= 256) {
            const int n_groups = nh / 4;
            pool_.parallel_steal(n_groups, 1, [&](int g0, int g1) {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                alignas(64) float acc[4][256];
                for (int gr = g0; gr < g1; ++gr) {
                    const int hbase = gr * 4;
                    const int hk = hbase / gqa;
                    for (int t = 0; t < B; ++t) {
                        const int p = pos_ + t;
                        const float * ct = c_all + static_cast<size_t>(t) * half;
                        const float * st = s_all + static_cast<size_t>(t) * half;
                        const float * gh[4];
                        for (int q = 0; q < 4; ++q) {
                            float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                            gh[q] = qh + dh;
                            rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                            for (int i = 0; i < half; ++i) {
                                const float x0 = qh[i], x1 = qh[i + half];
                                qh[i]        = x0 * ct[i] - x1 * st[i];
                                qh[i + half] = x0 * st[i] + x1 * ct[i];
                            }
                            quantize_q8_0(qh, qq[q], dh);
                            for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                            std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        }
                        const int seq_len = p + 1;
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int s = 0; s < seq_len; ++s) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(s, hk), qq[0], qq[1], qq[2], qq[3],
                                                dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (kv.v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v4_ptr(s, hk), w[0], w[1], w[2], w[3]);
                            else         accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v_ptr(s, hk),  w[0], w[1], w[2], w[3]);
                        }
                        for (int q = 0; q < 4; ++q) {
                            const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                            float * oh = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
#if defined(__aarch64__)
                            const float32x4_t vi = vdupq_n_f32(inv_e);
                            for (int i = 0; i < dh; i += 4) {
                                vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                            }
#else
                            for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                        }
                    }
                }
            });
        } else {
            pool_.parallel_steal(nh, 2, [&](int h0, int h1) {
                std::vector<float> acc(dh);
                for (int h = h0; h < h1; ++h) {
                    const int hk = h / gqa;
                    for (int t = 0; t < B; ++t) {
                        const int p = pos_ + t;
                        const float * ct = c_all + static_cast<size_t>(t) * half;
                        const float * st = s_all + static_cast<size_t>(t) * half;
                        float * qh = q_b + static_cast<size_t>(t) * q_dim + h * (2 * dh);
                        const float * gh = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * ct[i] - x1 * st[i];
                            qh[i + half] = x0 * st[i] + x1 * ct[i];
                        }
                        const int seq_len = p + 1;
                        float m = -1e30f, se = 0.0f;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        for (int s = 0; s < seq_len; ++s) {
                            const float sc = dot_q8_0_f32_1r(dh, kv.k_ptr(s, hk), qh) * scale;
                            float w = 0.0f;
                            if (sc > m) {
                                const float rs = fast_exp_neg(m - sc);
                                se = se * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[i] *= rs;
                                m = sc; w = 1.0f;
                            } else if (sc > m - 14.0f) {
                                w = fast_exp_neg(sc - m);
                                se += w;
                            }
                            if (w > 0.0f) {
                                if (kv.v_q4) accum_q4_0_v(acc.data(), kv.v4_ptr(s, hk), dh, w);
                                else         accum_q8_0_v(acc.data(), kv.v_ptr(s, hk),  dh, w);
                            }
                        }
                        const float inv_e = 1.0f / std::max(se, 1e-12f);
                        float * oh = aout_b + static_cast<size_t>(t) * o_dim + h * dh;
                        for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
                    }
                }
            });
        }

        matvec_batch_parallel(*ly.wo, B, aout_b, o_dim, out_b, H);
    }

    // Ultra-Fast MoE + Shared Expert (Decode: Zero-LUT PreQ8_0_64 8-row Q2_0 & Q1_0!)
    void run_moe_step(int l, const Qwen4Layer & ly, const float * x, float * out) {
        using Clock = std::chrono::steady_clock;
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        const uint8_t * g_base = moe_g_ptr_.empty() ? ly.ffn_gate_exps->data : moe_g_ptr_[l];
        const uint8_t * u_base = moe_u_ptr_.empty() ? ly.ffn_up_exps->data   : moe_u_ptr_[l];
        const uint8_t * d_base = moe_d_ptr_.empty() ? ly.ffn_down_exps->data : moe_d_ptr_[l];

        auto tr0 = Clock::now();
        // Router (F32 -> tiny [E, H], fast!)
        matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, ly.ffn_gate_inp->row_bytes(), H,
                    0, E, x, nullptr, nullptr, router_logits_.data());
        float max_l = *std::max_element(router_logits_.begin(), router_logits_.end());
        float sum_e = 0.0f;
        for (int e = 0; e < E; ++e) { router_logits_[e] = fast_exp_neg(router_logits_[e] - max_l); sum_e += router_logits_[e]; }
        for (int e = 0; e < E; ++e) router_logits_[e] /= sum_e;

        int top_e[16];
        float top_w[16];
        for (int k = 0; k < K; ++k) {
            int best = 0;
            float bv = -1.0f;
            for (int e = 0; e < E; ++e) {
                if (router_logits_[e] > bv) { bv = router_logits_[e]; best = e; }
            }
            top_e[k] = best;
            top_w[k] = bv;
            router_logits_[best] = -2.0f;
        }
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += top_w[k];
        float inv_ws = 1.0f / std::max(wsum, 1e-12f);
        for (int k = 0; k < K; ++k) top_w[k] *= inv_ws;
        int K_act = K;
        if (opts_.moe_drop_thresh > 0.0f) {
            const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
            while (K_act > k_min && top_w[K_act - 1] < opts_.moe_drop_thresh) --K_act;
            if (K_act < K) {
                float w2 = 0.0f;
                for (int k = 0; k < K_act; ++k) w2 += top_w[k];
                const float inv2 = 1.0f / std::max(w2, 1e-12f);
                for (int k = 0; k < K_act; ++k) top_w[k] *= inv2;
            }
        }
        prof_.router_ms += std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();

        // Quantize input x ONCE for all active experts + shared expert!
        quantize_q8_0(x, x_q8_.data(), H);
        if (ly.ffn_gate_exps->type == TensorType::Q2_0) prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), H);
        if (needs_q8k(ly.ffn_gate_exps->type)) quantize_q8_K(x, x_q8k_.data(), H);

        std::memset(out, 0, H * sizeof(float));
        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();

        auto tm0 = Clock::now();
        // Concurrent Adreno 840 GPU + 6x Oryon CPU split on B=1 Decode when GPU is enabled!
        int k_gpu = 0;
        if (cl_.layer_ready(l) && hcfg_.use_gpu && hcfg_.gpu_dec_frac > 0.01f &&
            ly.ffn_gate_exps->type == TensorType::Q2_0 && ly.ffn_down_exps->type == TensorType::Q2_0 && K_act >= 2) {
            k_gpu = std::max(1, std::min(K_act, static_cast<int>(std::round(K_act * hcfg_.gpu_dec_frac))));
        }
        const int k_cpu = K_act - k_gpu;
        int gpu_eids[16];
        int gpu_off[128]{};
        int gpu_tok[16]{};
        float gpu_w[16]{};
        if (k_gpu > 0) {
            if (gpu_moe_acc_.size() < static_cast<size_t>(H)) gpu_moe_acc_.resize(H);
            std::memset(gpu_moe_acc_.data(), 0, static_cast<size_t>(H) * 4);
            // Build mini CSR for GPU experts
            std::vector<int> e_off(E + 1, 0);
            for (int k = 0; k < k_gpu; ++k) {
                int e = top_e[k_cpu + k];
                gpu_eids[k] = e;
                e_off[e] = k;
                e_off[e + 1] = k + 1; // Note: only valid if eids distinct (always true for top-k!)
            }
            // Safe explicit per-expert offset table (handles adjacent expert IDs cleanly!)
            std::vector<int> g_offsets(E + 1, 0);
            int cur_o = 0;
            int g_tok_arr[16]{};
            float g_w_arr[16]{};
            for (int e = 0; e < E; ++e) {
                g_offsets[e] = cur_o;
                for (int k = 0; k < k_gpu; ++k) {
                    if (top_e[k_cpu + k] == e) {
                        g_tok_arr[cur_o] = 0;
                        g_w_arr[cur_o] = top_w[k_cpu + k];
                        cur_o++;
                    }
                }
            }
            g_offsets[E] = cur_o;
            gpu_worker_.launch([this, l, g_slice, u_slice, d_slice, k_gpu, gpu_eids, g_offsets, g_tok_arr, g_w_arr]() mutable {
                cl_.run_experts_q2(l, g_slice, u_slice, d_slice, gpu_eids, k_gpu,
                                   g_offsets.data(), g_tok_arr, g_w_arr, x_q8_.data(), gpu_moe_acc_.data(), 1);
            });
        }

        // Run CPU active experts concurrently with Adreno 840 GPU!
        if (k_cpu > 0) {
            pool_.parallel_steal(k_cpu, 1, [&](int k0, int k1) {
                for (int k = k0; k < k1; ++k) {
                    auto & tg = exp_tg_[k];
                    auto & tu = exp_tu_[k];
                    auto & tmid = exp_tmid_[k];
                    auto & mq8 = exp_mq8_[k];
                    auto & mq8k = exp_mq8k_[k];
                    auto & mpre = exp_mpre_[k];
                    const int eid = top_e[k];
                    const uint8_t * gp = g_base + static_cast<size_t>(eid) * g_slice;
                    const uint8_t * up = u_base + static_cast<size_t>(eid) * u_slice;
                    const uint8_t * dp = d_base + static_cast<size_t>(eid) * d_slice;

                    if (ly.ffn_gate_exps->type == TensorType::Q2_0) {
                        matvec_q2_0_pre(gp, g_rs, H, 0, MI, x_pre64_.data(), tg.data());
                        matvec_q2_0_pre(up, u_rs, H, 0, MI, x_pre64_.data(), tu.data());
                    } else {
                        matvec_rows(ly.ffn_gate_exps->type, gp, g_rs, H, 0, MI, x, x_q8_.data(), x_q8k_.data(), tg.data());
                        matvec_rows(ly.ffn_up_exps->type,   up, u_rs, H, 0, MI, x, x_q8_.data(), x_q8k_.data(), tu.data());
                    }
#if defined(__aarch64__)
                    for (int i = 0; i < MI; i += 4) {
                        vst1q_f32(tmid.data() + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(tg.data() + i)), vld1q_f32(tu.data() + i)));
                    }
#else
                    for (int i = 0; i < MI; ++i) tmid[i] = silu_f(tg[i]) * tu[i];
#endif

                    float * ydst = exp_outs_.data() + static_cast<size_t>(k) * H;
                    if (ly.ffn_down_exps->type == TensorType::Q2_0) {
                        quantize_q8_0(tmid.data(), mq8.data(), MI);
                        prepare_q8_0_64(mq8.data(), mpre.data(), MI);
                        matvec_q2_0_pre(dp, d_rs, MI, 0, H, mpre.data(), ydst);
                    } else {
                        if (needs_q8k(ly.ffn_down_exps->type)) quantize_q8_K(tmid.data(), mq8k.data(), MI);
                        else quantize_q8_0(tmid.data(), mq8.data(), MI);
                        matvec_rows(ly.ffn_down_exps->type, dp, d_rs, MI, 0, H, tmid.data(), mq8.data(), mq8k.data(), ydst);
                    }
                }
            });
            for (int k = 0; k < k_cpu; ++k) {
                const float wk = top_w[k];
                const float * y = exp_outs_.data() + static_cast<size_t>(k) * H;
                for (int i = 0; i < H; ++i) out[i] += y[i] * wk;
            }
        }
        if (k_gpu > 0) {
            gpu_worker_.wait();
            for (int i = 0; i < H; ++i) out[i] += gpu_moe_acc_[i];
        }
        prof_.moe_gate_up_ms += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
        prof_.experts_used += K_act;
        prof_.experts_total += E;

        // Shared Expert (HTP0 when htp_dense_min_b <= 1, else CPU)
        if (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp) {
            const int SI = cfg_.n_ff_shexp;
            float sh_g = 1.0f;
            if (ly.ffn_gate_inp_shexp) {
                const float * wg = reinterpret_cast<const float *>(ly.ffn_gate_inp_shexp->data);
                float d = 0.0f;
                for (int i = 0; i < H; ++i) d += wg[i] * x[i];
                sh_g = sigmoid_f(d);
            }
            if (htp_.ready && hcfg_.htp_dense_min_b <= 1 && htp_.sh_g[l]) {
                htp_.run_shared_and_router(l, 1, x, sh_out_.data(), router_logits_.data(), false);
                for (int i = 0; i < H; ++i) out[i] += sh_out_[i] * sh_g;
                return;
            }
            if ((ly.ffn_gate_shexp->type == TensorType::Q8_0 || ly.ffn_gate_shexp->type == TensorType::Q4_0) &&
                ly.ffn_gate_shexp->type == ly.ffn_up_shexp->type) {
                prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), H);
                const TensorType st = ly.ffn_gate_shexp->type;
                const size_t rsg = ly.ffn_gate_shexp->row_bytes();
                const size_t rsu = ly.ffn_up_shexp->row_bytes();
                const PackedQ4Slot * psg = (st == TensorType::Q4_0) ? find_packed_q4(ly.ffn_gate_shexp) : nullptr;
                const PackedQ4Slot * psu = (st == TensorType::Q4_0) ? find_packed_q4(ly.ffn_up_shexp) : nullptr;
                auto sh_sub = [&](const TensorInfo * t, const PackedQ4Slot * ps, size_t rs, int r0, int r1, float * d) {
                    if (ps) {
                        matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                        return;
                    }
                    int r = r0;
                    if (st == TensorType::Q4_0) {
                        for (; r + 3 < r1; r += 4) {
                            const uint8_t * p = t->data + r * rs;
                            dot_q4_0_pre_4r(H, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                        }
                        for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(H, t->data + r * rs, x_q8_.data());
                    } else {
                        for (; r + 3 < r1; r += 4) {
                            const uint8_t * p = t->data + r * rs;
                            dot_q8_0_pre_4r(H, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                        }
                        for (; r < r1; ++r) d[r] = dot_q8_0_q8_0_1r(H, t->data + r * rs, x_q8_.data());
                    }
                };
                pool_.parallel_steal(2 * SI, 32, [&](int r0, int r1) {
                    if (r0 < SI) sh_sub(ly.ffn_gate_shexp, psg, rsg, r0, std::min(r1, SI), sh_gate_.data());
                    if (r1 > SI) sh_sub(ly.ffn_up_shexp, psu, rsu, std::max(0, r0 - SI), r1 - SI, sh_up_.data());
                });
            } else {
                matvec_parallel(*ly.ffn_gate_shexp, x, sh_gate_.data());
                matvec_parallel(*ly.ffn_up_shexp, x, sh_up_.data());
            }
            for (int i = 0; i < SI; ++i) sh_gate_[i] = silu_f(sh_gate_[i]) * sh_up_[i];
            matvec_parallel(*ly.ffn_down_shexp, sh_gate_.data(), sh_out_.data());
            for (int i = 0; i < H; ++i) out[i] += sh_out_[i] * sh_g;
        }
    }

    // SnapMoE Tri-Engine Batched MoE: Hexagon v81 HMX Ping-Pong (Prefill) + Adreno 840 GPU OpenCL + 6x Oryon CPU i8mm!
    void run_moe_batch_grouped(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const auto gt = ly.ffn_gate_exps->type;
        const auto ut = ly.ffn_up_exps->type;
        const auto dt = ly.ffn_down_exps->type;
        auto is_fast_moe = [](TensorType t) { return t == TensorType::Q2_0 || t == TensorType::Q1_0; };
        if (!is_fast_moe(gt) || !is_fast_moe(ut) || !is_fast_moe(dt)) {
            for (int t = 0; t < B; ++t) run_moe_step(l, ly, cur_b + static_cast<size_t>(t) * cfg_.n_embd, out_b + static_cast<size_t>(t) * cfg_.n_embd);
            return;
        }
        const bool gu_q2 = (gt == TensorType::Q2_0);
        const bool dn_q2 = (dt == TensorType::Q2_0);

        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        const uint8_t * g_base = moe_g_ptr_.empty() ? ly.ffn_gate_exps->data : moe_g_ptr_[l];
        const uint8_t * u_base = moe_u_ptr_.empty() ? ly.ffn_up_exps->data   : moe_u_ptr_[l];
        const uint8_t * d_base = moe_d_ptr_.empty() ? ly.ffn_down_exps->data : moe_d_ptr_[l];
        std::memset(out_b, 0, static_cast<size_t>(B) * H * sizeof(float));

        const bool has_shexp = (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp);
        const int SI = cfg_.n_ff_shexp;
        float * sg_b = ba_.sg_b.data();
        float * su_b = ba_.su_b.data();
        float * so_b = ba_.so_b.data();

        // Fused Shared Expert + F16 Router on Hexagon v81 HMX when HTP0 handles this batch!
        const bool use_htp_moe = (htp_.ready && B >= hcfg_.htp_moe_min_b && gu_q2 && dn_q2);
        const bool use_htp_sh_r = (htp_.ready && has_shexp && B >= hcfg_.htp_dense_min_b && htp_.sh_g[l] && htp_.routers[l]);
        bool sh_done_on_htp = false;
        if (use_htp_sh_r) {
            if (batch_rlogits_.size() < static_cast<size_t>(B) * E) batch_rlogits_.resize(static_cast<size_t>(B) * E);
            sh_done_on_htp = htp_.run_shared_and_router(l, B, cur_b, so_b, batch_rlogits_.data(), use_htp_moe);
        }

        // 1. Route all B tokens + build counting-sort buckets (dynamic vector supports up to B=512!)
        BlockQ8_0 * all_q8 = ba_.all_q8.data();
        PreQ8_0_64 * all_pre = ba_.all_pre.data();
        std::fill(ba_.exp_counts.begin(), ba_.exp_counts.begin() + E, 0);
        std::vector<int> top_e_all(static_cast<size_t>(B) * K);
        std::vector<float> top_w_all(static_cast<size_t>(B) * K);
        std::vector<int> top_k_act(B);

        const bool need_cpu_q8 = !use_htp_moe || (cl_.ready && hcfg_.use_gpu && hcfg_.npu_moe_frac < 0.999f);
        if (need_cpu_q8) {
            auto do_q = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    const float * x = cur_b + static_cast<size_t>(t) * H;
                    BlockQ8_0 * q8_t = all_q8 + static_cast<size_t>(t) * (H / 32);
                    quantize_q8_0(x, q8_t, H);
                    if (!use_htp_moe && gu_q2) prepare_q8_0_64(q8_t, all_pre + static_cast<size_t>(t) * (H / 64), H);
                }
            };
            if (B >= 8) pool_.parallel_steal(B, 4, do_q);
            else do_q(0, B);
        }

        for (int t = 0; t < B; ++t) {
            const float * x = cur_b + static_cast<size_t>(t) * H;
            if (sh_done_on_htp) {
                std::memcpy(router_logits_.data(), batch_rlogits_.data() + static_cast<size_t>(t) * E, static_cast<size_t>(E) * 4);
            } else {
                matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, ly.ffn_gate_inp->row_bytes(), H,
                            0, E, x, nullptr, nullptr, router_logits_.data());
            }
            float mx = router_logits_[0];
            for (int e = 1; e < E; ++e) if (router_logits_[e] > mx) mx = router_logits_[e];
            float se = 0.0f;
            for (int e = 0; e < E; ++e) { router_logits_[e] = fast_exp_neg(router_logits_[e] - mx); se += router_logits_[e]; }
            const float inv_se = 1.0f / std::max(se, 1e-12f);
            for (int e = 0; e < E; ++e) router_logits_[e] *= inv_se;

            int * te = top_e_all.data() + t * K;
            float * tw = top_w_all.data() + t * K;
            float ws = 0.0f;
            for (int k = 0; k < K; ++k) {
                int best = 0; float bv = -1.0f;
                for (int e = 0; e < E; ++e) if (router_logits_[e] > bv) { bv = router_logits_[e]; best = e; }
                te[k] = best; tw[k] = bv; ws += bv; router_logits_[best] = -2.0f;
            }
            const float inv_ws = 1.0f / std::max(ws, 1e-12f);
            for (int k = 0; k < K; ++k) tw[k] *= inv_ws;
            int ka = K;
            if (opts_.moe_drop_thresh > 0.0f) {
                const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
                while (ka > k_min && tw[ka - 1] < opts_.moe_drop_thresh) --ka;
                if (ka < K) {
                    float w2 = 0.0f;
                    for (int k = 0; k < ka; ++k) w2 += tw[k];
                    const float inv2 = 1.0f / std::max(w2, 1e-12f);
                    for (int k = 0; k < ka; ++k) tw[k] *= inv2;
                }
            }
            top_k_act[t] = ka;
            for (int k = 0; k < ka; ++k) ba_.exp_counts[te[k]] += 1;
        }

        // Prefix-sum counting sort into flat ba_.bkt_tok / ba_.bkt_w
        ba_.active_exps.clear();
        int running = 0;
        for (int e = 0; e < E; ++e) {
            ba_.exp_offsets[e] = running;
            if (ba_.exp_counts[e] > 0) ba_.active_exps.push_back(e);
            running += ba_.exp_counts[e];
            ba_.exp_counts[e] = ba_.exp_offsets[e];
        }
        ba_.exp_offsets[E] = running;
        std::vector<int> tok_slot(static_cast<size_t>(B) * K);
        for (int t = 0; t < B; ++t) {
            const int * te = top_e_all.data() + t * K;
            const float * tw = top_w_all.data() + t * K;
            const int ka = top_k_act[t];
            for (int k = 0; k < ka; ++k) {
                const int pos = ba_.exp_counts[te[k]]++;
                ba_.bkt_tok[pos] = t;
                ba_.bkt_w[pos] = tw[k];
                tok_slot[t * K + k] = pos;
            }
        }

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const int n_act = static_cast<int>(ba_.active_exps.size());

        // 2A. Prefill (B >= htp_moe_min_b): Hexagon v81 HMX Ping-Pong || Adreno 840 GPU OpenCL!
        if (use_htp_moe && n_act > 0) {
            int n_npu = (cl_.layer_ready(l) && hcfg_.use_gpu && hcfg_.npu_moe_frac < 0.999f)
                ? std::max(1, std::min(n_act, static_cast<int>(std::round(n_act * hcfg_.npu_moe_frac))))
                : n_act;
            int n_gpu = n_act - n_npu;
            bool gpu_launched = false;
            if (n_gpu > 0) {
                if (gpu_moe_acc_.size() < static_cast<size_t>(B) * H) gpu_moe_acc_.resize(static_cast<size_t>(B) * H);
                std::memset(gpu_moe_acc_.data(), 0, static_cast<size_t>(B) * H * 4);
                gpu_worker_.launch([&]() {
                    cl_.run_experts_q2(l, g_slice, u_slice, d_slice,
                                       ba_.active_exps.data() + n_npu, n_gpu,
                                       ba_.exp_offsets.data(), ba_.bkt_tok.data(), ba_.bkt_w.data(),
                                       all_q8, gpu_moe_acc_.data(), B);
                });
                gpu_launched = true;
            }

            // Double-buffered HTP0 Ping-Pong (3 chunks x 32 experts = 96 experts!)
            constexpr int CH = qwen4_htp::Qwen4HtpEngine::PP_CHUNK;
            int n_chunks = (n_npu + CH - 1) / CH;
            int nc0 = std::min(CH, n_npu);
            htp_.fill_pp_chunk_q2(pool_, 0, g_base, u_base, d_base, g_slice, u_slice, d_slice, ba_.active_exps.data(), nc0);
            qwen4_htp::PendingScatter ps_cur{}, ps_nxt{};
            for (int c = 0; c < n_chunks; ++c) {
                int cur = c & 1, nxt = 1 - cur;
                int c_start = c * CH;
                int nc = std::min(CH, n_npu - c_start);
                int nxt_start = (c + 1) * CH;
                int nc_nxt = (c + 1 < n_chunks) ? std::min(CH, n_npu - nxt_start) : 0;
                htp_.exec_pp_chunk_pipelined(
                    pool_, cur, nc, ba_.active_exps.data() + c_start,
                    ba_.exp_offsets.data(), ba_.bkt_tok.data(), ba_.bkt_w.data(),
                    out_b, B, ps_cur, ps_nxt,
                    [&]() {
                        if (nc_nxt > 0) {
                            htp_.fill_pp_chunk_q2(pool_, nxt, g_base, u_base, d_base, g_slice, u_slice, d_slice,
                                                  ba_.active_exps.data() + nxt_start, nc_nxt);
                        }
                    });
                ps_cur = ps_nxt;
            }
            htp_.finish_scatter(pool_, ps_cur, ba_.exp_offsets.data(), ba_.bkt_tok.data(), ba_.bkt_w.data(), out_b, B);

            if (gpu_launched) {
                gpu_worker_.wait();
                const float * ga = gpu_moe_acc_.data();
                for (int i = 0; i < B * H; i += 4)
                    vst1q_f32(out_b + i, vaddq_f32(vld1q_f32(out_b + i), vld1q_f32(ga + i)));
            }
        } else {
            // 2B. Verify / Small-Batch: Concurrent Adreno 840 GPU OpenCL + 6x Oryon CPU i8mm!
            int n_gpu = 0;
            if (cl_.layer_ready(l) && hcfg_.use_gpu && hcfg_.gpu_dec_frac > 0.01f && gu_q2 && dn_q2 && n_act >= 2) {
                if (hcfg_.gpu_dec_frac >= 0.99f) {
                    n_gpu = n_act;
                } else {
                    n_gpu = std::max(1, std::min(n_act - 1, static_cast<int>(std::round(n_act * hcfg_.gpu_dec_frac))));
                }
            }
            const int n_cpu = n_act - n_gpu;
            bool gpu_launched = false;
            if (n_gpu > 0) {
                if (gpu_moe_acc_.size() < static_cast<size_t>(B) * H) gpu_moe_acc_.resize(static_cast<size_t>(B) * H);
                std::memset(gpu_moe_acc_.data(), 0, static_cast<size_t>(B) * H * 4);
                gpu_worker_.launch([&]() {
                    cl_.run_experts_q2(l, g_slice, u_slice, d_slice,
                                       ba_.active_exps.data() + n_cpu, n_gpu,
                                       ba_.exp_offsets.data(), ba_.bkt_tok.data(), ba_.bkt_w.data(),
                                       all_q8, gpu_moe_acc_.data(), B);
                });
                gpu_launched = true;
            }

            const int mq8_stride = MI / 32 + 2;
            if (n_cpu > 0) pool_.parallel_steal(n_cpu, 1, [&](int a0, int a1) {
                for (int ai = a0; ai < a1; ++ai) {
                    const int eid = ba_.active_exps[ai];
                    const int off = ba_.exp_offsets[eid];
                    const int nb_tok = ba_.exp_offsets[eid + 1] - off;

                    const uint8_t * gp = g_base + static_cast<size_t>(eid) * g_slice;
                    const uint8_t * up = u_base + static_cast<size_t>(eid) * u_slice;
                    const uint8_t * dp = d_base + static_cast<size_t>(eid) * d_slice;

                    const PreQ8_0_64 ** in_ptrs  = ba_.moe_in_ptrs.data()  + off;
                    const PreQ8_0_64 ** mid_ptrs = ba_.moe_mid_ptrs.data() + off;
                    const BlockQ8_0 ** in_q8     = ba_.moe_in_q8_ptrs.data()  + off;
                    const BlockQ8_0 ** mid_q8    = ba_.moe_mid_q8_ptrs.data() + off;
                    float ** g_dsts = ba_.moe_g_dsts.data() + off;
                    float ** u_dsts = ba_.moe_u_dsts.data() + off;
                    float ** y_dsts = ba_.moe_y_dsts.data() + off;

                    for (int i = 0; i < nb_tok; ++i) {
                        const int slot = off + i;
                        in_ptrs[i]  = all_pre + static_cast<size_t>(ba_.bkt_tok[slot]) * (H / 64);
                        in_q8[i]    = all_q8  + static_cast<size_t>(ba_.bkt_tok[slot]) * (H / 32);
                        g_dsts[i]   = ba_.moe_tg.data()  + static_cast<size_t>(slot) * MI;
                        u_dsts[i]   = ba_.moe_tu.data()  + static_cast<size_t>(slot) * MI;
                        y_dsts[i]   = ba_.moe_out.data() + static_cast<size_t>(slot) * H;
                        mid_ptrs[i] = ba_.moe_mid_pre.data() + static_cast<size_t>(slot) * (MI / 64);
                        mid_q8[i]   = ba_.moe_mq8.data() + static_cast<size_t>(slot) * mq8_stride;
                    }

                    if (gu_q2) {
                        matvec_q2_0_pre_batch(gp, g_rs, H, 0, MI, in_ptrs, nb_tok, g_dsts);
                        matvec_q2_0_pre_batch(up, u_rs, H, 0, MI, in_ptrs, nb_tok, u_dsts);
                    } else {
                        matvec_rows_batch(gt, gp, g_rs, H, 0, MI, nullptr, in_q8, nullptr, nb_tok, g_dsts);
                        matvec_rows_batch(ut, up, u_rs, H, 0, MI, nullptr, in_q8, nullptr, nb_tok, u_dsts);
                    }
                    for (int i = 0; i < nb_tok; ++i) {
                        float * tg = g_dsts[i];
                        const float * tu = u_dsts[i];
#if defined(__aarch64__)
                        for (int m = 0; m < MI; m += 4) {
                            vst1q_f32(tg + m, vmulq_f32(neon_silu_f32x4(vld1q_f32(tg + m)), vld1q_f32(tu + m)));
                        }
#else
                        for (int m = 0; m < MI; ++m) tg[m] = silu_f(tg[m]) * tu[m];
#endif
                        BlockQ8_0 * mq8 = ba_.moe_mq8.data() + static_cast<size_t>(off + i) * mq8_stride;
                        quantize_q8_0(tg, mq8, MI);
                        if (dn_q2) prepare_q8_0_64(mq8, ba_.moe_mid_pre.data() + static_cast<size_t>(off + i) * (MI / 64), MI);
                    }
                    if (dn_q2) {
                        matvec_q2_0_pre_batch(dp, d_rs, MI, 0, H, mid_ptrs, nb_tok, y_dsts);
                    } else {
                        matvec_rows_batch(dt, dp, d_rs, MI, 0, H, nullptr, mid_q8, nullptr, nb_tok, y_dsts);
                    }
                }
            });

            // Scatter CPU experts
            for (int ai = 0; ai < n_cpu; ++ai) {
                const int eid = ba_.active_exps[ai];
                const int off = ba_.exp_offsets[eid];
                const int nb_tok = ba_.exp_offsets[eid + 1] - off;
                for (int i = 0; i < nb_tok; ++i) {
                    const int slot = off + i;
                    const int t = ba_.bkt_tok[slot];
                    const float w = ba_.bkt_w[slot];
                    float * dst = out_b + static_cast<size_t>(t) * H;
                    const float * src = ba_.moe_out.data() + static_cast<size_t>(slot) * H;
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (int j = 0; j < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(src + j), vw));
                }
            }

            if (gpu_launched) {
                gpu_worker_.wait();
                const float * ga = gpu_moe_acc_.data();
                for (int i = 0; i < B * H; i += 4)
                    vst1q_f32(out_b + i, vaddq_f32(vld1q_f32(out_b + i), vld1q_f32(ga + i)));
            }
        }

        // 3. Batched Shared Expert (skip compute if already fused on HTP0!)
        if (has_shexp) {
            if (!sh_done_on_htp) {
                matvec_batch_pair_fused(*ly.ffn_gate_shexp, *ly.ffn_up_shexp, B, cur_b, H, sg_b, SI, su_b, SI);
                const int n_sh = B * SI;
#if defined(__aarch64__)
                int i = 0;
                for (; i + 3 < n_sh; i += 4) vst1q_f32(sg_b + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(sg_b + i)), vld1q_f32(su_b + i)));
                for (; i < n_sh; ++i) sg_b[i] = silu_f(sg_b[i]) * su_b[i];
#else
                for (int i = 0; i < n_sh; ++i) sg_b[i] = silu_f(sg_b[i]) * su_b[i];
#endif
                matvec_batch_parallel(*ly.ffn_down_shexp, B, sg_b, SI, so_b, H);
            }
            for (int t = 0; t < B; ++t) {
                float sh_g = 1.0f;
                if (ly.ffn_gate_inp_shexp) {
                    const float * wg = reinterpret_cast<const float *>(ly.ffn_gate_inp_shexp->data);
                    const float * x = cur_b + static_cast<size_t>(t) * H;
                    float d = 0.0f;
                    for (int j = 0; j < H; ++j) d += wg[j] * x[j];
                    sh_g = sigmoid_f(d);
                }
                const float * so = so_b + static_cast<size_t>(t) * H;
                float * dst = out_b + static_cast<size_t>(t) * H;
#if defined(__aarch64__)
                const float32x4_t vg = vdupq_n_f32(sh_g);
                for (int j = 0; j < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(so + j), vg));
#else
                for (int j = 0; j < H; ++j) dst[j] += so[j] * sh_g;
#endif
            }
        }
    }
};

} // namespace qc
