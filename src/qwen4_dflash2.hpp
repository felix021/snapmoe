#pragma once

#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qc {

// ============================================================================
// Wave 9: Native ARM64 i8mm Qwen4 DFlash2 Parallel Block Drafter (DF2P v1)
//
// Reads Strata's 213 MiB `qwen4-dflash2-q4.pack` (5 dense Qwen3 layers +
// dynamic 2-tap grouped conv + sliding 2048-token ring KV + rank-256 Q4_0/BF16
// candidate selector). Generates up to 7 draft tokens IN ONE PARALLEL PASS
// (B=8 via ARMv8.6 i8mm SMMLA 4x4 tiles, sharing Qwen4's tok_embd & Hot-32K
// output.weight -> ~160 MiB net RAM vs 1.1 GiB MTP!).
// ============================================================================

class Qwen4Dflash2Drafter {
public:
    static constexpr int kRing = 2064;
    static constexpr int kMaxRows = 8;
    static constexpr int kMaxDrafts = 7;
    static constexpr int kTopK = 16;

    ~Qwen4Dflash2Drafter() { unload(); }

    void unload() {
        if (mmap_ptr_ && mmap_ptr_ != MAP_FAILED) {
            ::munmap(mmap_ptr_, mmap_size_);
            mmap_ptr_ = nullptr;
            mmap_size_ = 0;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        loaded_ = false;
    }

    bool load(const std::string & path, const TensorInfo * tok_embd, const TensorInfo * output_w,
              ThreadPool & pool, int draft_vocab = 131072) {
        unload();
        if (!tok_embd || !output_w) return false;
        pool_ = &pool;
        tok_embd_ = tok_embd;
        output_w_ = output_w;

        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            std::fprintf(stderr, "dflash2: cannot open %s\n", path.c_str());
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || st.st_size < 4096) {
            unload();
            return false;
        }
        mmap_size_ = static_cast<size_t>(st.st_size);
        mmap_ptr_ = ::mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mmap_ptr_ == MAP_FAILED) {
            mmap_ptr_ = nullptr;
            unload();
            return false;
        }
        const uint8_t * base = static_cast<const uint8_t *>(mmap_ptr_);
        if (std::memcmp(base, "DF2P", 4) != 0) {
            std::fprintf(stderr, "dflash2: %s is not a DF2P pack\n", path.c_str());
            unload();
            return false;
        }
        uint32_t ver = 0, idx_len = 0;
        std::memcpy(&ver, base + 4, 4);
        std::memcpy(&idx_len, base + 8, 4);
        if (ver != 1 || 12ull + idx_len > mmap_size_) {
            std::fprintf(stderr, "dflash2: unsupported DF2P version %u\n", ver);
            unload();
            return false;
        }
        data_base_ = base + 12 + idx_len;
        // Detect optional 32-byte "Q4PACK4R" footer for Zero-RAM pre-packed TileQ4_0_4r direct mmap!
        prepacked_ = false;
        size_t data_end_off = mmap_size_;
        if (mmap_size_ > 12ull + idx_len + sizeof(GgufFile::PrepackFooter)) {
            GgufFile::PrepackFooter ft {};
            std::memcpy(&ft, base + mmap_size_ - sizeof(ft), sizeof(ft));
            if (std::memcmp(ft.magic, "Q4PACK4R", 8) == 0 && ft.version == 1 &&
                ft.magic_tail == 0x51345041434B3452ull &&
                ft.orig_size == mmap_size_ - sizeof(ft)) {
                prepacked_ = true;
                data_end_off = static_cast<size_t>(ft.orig_size);
            }
        }
        const size_t data_avail = data_end_off - (12 + idx_len);

        // Parse text index
        taps_.clear();
        tensors_.clear();
        std::string idx_str(reinterpret_cast<const char *>(base + 12), idx_len);
        std::istringstream iss(idx_str);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] == ' ') continue;
            std::istringstream ls(line);
            std::string tag;
            ls >> tag;
            if (tag == "end") break;
            if (tag == "cfg") {
                std::string k, v;
                ls >> k >> v;
                if (k == "hidden") H_ = std::atoi(v.c_str());
                else if (k == "layers") L_ = std::atoi(v.c_str());
                else if (k == "heads") NH_ = std::atoi(v.c_str());
                else if (k == "kv_heads") NKV_ = std::atoi(v.c_str());
                else if (k == "head_dim") HD_ = std::atoi(v.c_str());
                else if (k == "inter") I_ = std::atoi(v.c_str());
                else if (k == "window") window_ = std::atoi(v.c_str());
                else if (k == "rope_theta") rope_theta_ = static_cast<float>(std::atof(v.c_str()));
                else if (k == "eps") eps_ = static_cast<float>(std::atof(v.c_str()));
                else if (k == "block") block_size_ = std::atoi(v.c_str());
                else if (k == "conv_group") group_ = std::atoi(v.c_str());
                else if (k == "mask_token") mask_token_ = std::atoi(v.c_str());
                else if (k == "rank") rank_ = std::atoi(v.c_str());
                else if (k == "top_k") top_k_ = std::atoi(v.c_str());
                else if (k == "vocab") vocab_ = std::atoi(v.c_str());
                else if (k == "taps") {
                    std::istringstream ts(v);
                    std::string item;
                    while (std::getline(ts, item, ',')) {
                        if (!item.empty()) taps_.push_back(std::atoi(item.c_str()));
                    }
                }
            } else if (tag == "t") {
                PackTensor pt;
                ls >> pt.name >> pt.dtype >> pt.rows >> pt.cols >> pt.offset >> pt.bytes;
                if (pt.offset + pt.bytes > data_avail) {
                    std::fprintf(stderr, "dflash2: truncated tensor %s\n", pt.name.c_str());
                    unload();
                    return false;
                }
                pt.ptr = data_base_ + pt.offset;
                tensors_[pt.name] = pt;
            }
        }

        if (H_ <= 0 || L_ <= 0 || L_ > 8 || block_size_ > kMaxRows || taps_.empty() || HD_ != 128) {
            std::fprintf(stderr, "dflash2: invalid pack geometry H=%d L=%d B=%d HD=%d\n", H_, L_, block_size_, HD_);
            unload();
            return false;
        }
        vocab_ = std::min(vocab_ > 0 ? vocab_ : static_cast<int>(output_w_->ne[1]),
                          static_cast<int>(output_w_->ne[1]));
        draft_vocab_ = (draft_vocab > 0 && draft_vocab < vocab_) ? draft_vocab : vocab_;

        // Bind all active Q4_0 dense matrices: Zero-RAM attach_external when pre-packed, else pack into RAM + evict file cache!
        pool_->begin_active();
        const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        auto pack_mat = [&](const std::string & name, PackedQ4_0 & dst) -> bool {
            auto it = tensors_.find(name);
            if (it == tensors_.end() || it->second.dtype != "q4_0") return false;
            const auto & pt = it->second;
            if (prepacked_ && pt.rows >= 4 && (pt.rows & 3) == 0 && pt.cols >= 32 && (pt.cols & 31) == 0) {
                // Zero-RAM direct mmap attach of pre-packed TileQ4_0_4r (0 MiB RssAnon, 0.001s load!)
                dst.attach_external(const_cast<uint8_t *>(pt.ptr), pt.rows, pt.cols, 32);
                return true;
            }
            dst.allocate(pt.rows, pt.cols, 32);
            TensorInfo ti;
            ti.ne[0] = pt.cols; ti.ne[1] = pt.rows; ti.type = TensorType::Q4_0; ti.data = pt.ptr;
            const int ng = (pt.rows + 3) / 4;
            pool_->parallel_steal(ng, 16, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) dst.pack_row_group(ti, g * 4);
            });
            // Immediately release this tensor's raw file pages so it is NEVER duplicated in page cache!
            const uintptr_t a0 = (reinterpret_cast<uintptr_t>(pt.ptr) + ps - 1) & ~(ps - 1);
            const uintptr_t a1 = (reinterpret_cast<uintptr_t>(pt.ptr + pt.bytes)) & ~(ps - 1);
            if (a1 > a0) {
                const size_t clen = a1 - a0;
                ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                const off_t foff = static_cast<off_t>(a0 - reinterpret_cast<uintptr_t>(mmap_ptr_));
                ::posix_fadvise(fd_, foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
#endif
            }
            return true;
        };
        auto req_f32 = [&](const std::string & name) -> const float * {
            auto it = tensors_.find(name);
            return (it != tensors_.end() && it->second.dtype == "f32")
                ? reinterpret_cast<const float *>(it->second.ptr) : nullptr;
        };

        bool ok = pack_mat("fc.weight", p_fc_);
        hidden_norm_ = req_f32("hidden_norm.weight");
        final_norm_  = req_f32("norm.weight");
        ok = ok && hidden_norm_ && final_norm_;
        layers_.resize(L_);
        for (int l = 0; ok && l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto & ly = layers_[l];
            ok = ok && pack_mat(p + "self_attn.q_proj.weight", ly.wq)
                    && pack_mat(p + "self_attn.k_proj.weight", ly.wk)
                    && pack_mat(p + "self_attn.v_proj.weight", ly.wv)
                    && pack_mat(p + "self_attn.o_proj.weight", ly.wo)
                    && pack_mat(p + "mlp.gate_proj.weight", ly.wgate)
                    && pack_mat(p + "mlp.up_proj.weight", ly.wup)
                    && pack_mat(p + "mlp.down_proj.weight", ly.wdown)
                    && pack_mat(p + "attention_conv.kernel_projection.weight", ly.akp)
                    && pack_mat(p + "mlp_conv.kernel_projection.weight", ly.mkp);
            ly.input_ln = req_f32(p + "input_layernorm.weight");
            ly.post_ln  = req_f32(p + "post_attention_layernorm.weight");
            ly.q_norm   = req_f32(p + "self_attn.q_norm.weight");
            ly.k_norm   = req_f32(p + "self_attn.k_norm.weight");
            ly.base_a   = req_f32(p + "attention_conv.base_kernel");
            ly.base_m   = req_f32(p + "mlp_conv.base_kernel");
            ok = ok && ly.input_ln && ly.post_ln && ly.q_norm && ly.k_norm && ly.base_a && ly.base_m;
        }
        ok = ok && pack_mat("candidate_selector.hidden_projection.weight", p_sel_proj_);
        auto it_pred = tensors_.find("candidate_selector.predecessor_codebook");
        auto it_succ = tensors_.find("candidate_selector.successor_codebook");
        if (it_pred == tensors_.end() || it_succ == tensors_.end()) ok = false;
        else {
            pred_cb_ = it_pred->second.ptr;
            succ_cb_ = it_succ->second.ptr;
            sel_cb_q4_ = (it_pred->second.dtype == "q4_0");
        }
        pool_->end_active();
        if (!ok) {
            std::fprintf(stderr, "dflash2: failed to bind/pack DF2P tensors\n");
            unload();
            return false;
        }

        // Disable Linux 128KB kernel readahead on the 71 MiB random-access selector codebooks!
        auto advise_cb_random = [&](const PackTensor & pt) {
            const uintptr_t a0 = reinterpret_cast<uintptr_t>(pt.ptr) & ~(ps - 1);
            const uintptr_t a1 = (reinterpret_cast<uintptr_t>(pt.ptr + pt.bytes) + ps - 1) & ~(ps - 1);
            if (a1 > a0) {
                const size_t clen = a1 - a0;
                ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
#if !defined(__APPLE__)
                const off_t foff = static_cast<off_t>(a0 - reinterpret_cast<uintptr_t>(mmap_ptr_));
                ::posix_fadvise(fd_, foff, static_cast<off_t>(clen), POSIX_FADV_RANDOM);
#endif
            }
        };
        advise_cb_random(it_pred->second);
        advise_cb_random(it_succ->second);

        // Precompute RoPE inv_freq for HD=128 + cache mask token embedding ONCE!
        rope_inv_.resize(HD_ / 2);
        for (int i = 0; i < HD_ / 2; ++i) {
            rope_inv_[i] = 1.0 / std::pow(static_cast<double>(rope_theta_), (2.0 * i) / static_cast<double>(HD_));
        }
        mask_emb_.resize(H_);
        dequant_row(*tok_embd_, mask_token_, mask_emb_.data());

        // Allocate sliding ring KV cache (FP16 on ARMv8.2 = 10.5 MiB total, exact!) + zero-malloc scratch buffers
        const size_t ring_elems = static_cast<size_t>(NKV_) * kRing * HD_;
        kring_.resize(L_);
        vring_.resize(L_);
        for (int l = 0; l < L_; ++l) {
            kring_[l].assign(ring_elems, static_cast<RingElem>(0.0f));
            vring_[l].assign(ring_elems, static_cast<RingElem>(0.0f));
        }
        ring_pos_.assign(kRing, -1);

        const int B = block_size_;
        const int tap_k = static_cast<int>(taps_.size()) * H_;
        const int max_k = std::max({tap_k, I_, H_});
        const int max_ctx_chunk = 32;
        const int max_b = std::max(B, max_ctx_chunk);
        const int dyn_cols = 4 * (H_ / group_);

        h_buf_.resize(static_cast<size_t>(B) * H_);
        xn_buf_.resize(static_cast<size_t>(B) * H_);
        xc_buf_.resize(static_cast<size_t>(B) * H_);
        fn_buf_.resize(static_cast<size_t>(B) * H_);
        dyn_buf_.resize(static_cast<size_t>(B) * dyn_cols);
        q_buf_.resize(static_cast<size_t>(B) * NH_ * HD_);
        k_buf_.resize(static_cast<size_t>(B) * NKV_ * HD_);
        v_buf_.resize(static_cast<size_t>(B) * NKV_ * HD_);
        ao_buf_.resize(static_cast<size_t>(B) * NH_ * HD_);
        o_buf_.resize(static_cast<size_t>(B) * H_);
        gate_buf_.resize(static_cast<size_t>(B) * I_);
        up_buf_.resize(static_cast<size_t>(B) * I_);
        mlp_buf_.resize(static_cast<size_t>(B) * H_);
        hsel_buf_.resize(static_cast<size_t>(kMaxDrafts) * rank_);

        ctx_fcy_.resize(static_cast<size_t>(max_ctx_chunk) * H_);
        ctx_kc_.resize(static_cast<size_t>(max_ctx_chunk) * NKV_ * HD_);
        ctx_vc_.resize(static_cast<size_t>(max_ctx_chunk) * NKV_ * HD_);

        b_q8_.resize(static_cast<size_t>(max_b) * (max_k / 32 + 2));
        b_pre32_.resize(static_cast<size_t>(max_b) * (max_k / 32 + 2));
        b_q8k_.resize(static_cast<size_t>(kMaxDrafts) * (H_ / 256 + 2));
        q8_ptrs_.resize(max_b);
        pre32_ptrs_.resize(max_b);
        q8k_ptrs_.resize(kMaxDrafts);
        xf_ptrs_.resize(max_b);
        y_ptrs_.resize(max_b);
        y2_ptrs_.resize(max_b);
        y3_ptrs_.resize(max_b);

        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    bool prepacked() const { return prepacked_; }
    const std::vector<int> & tap_layers() const { return taps_; }
    int block_size() const { return block_size_; }
    int max_drafts() const { return std::min(kMaxDrafts, block_size_ - 1); }
    int n_taps() const { return static_cast<int>(taps_.size()); }
    int draft_vocab() const { return draft_vocab_; }

    // Reversible Zero-RAM in-place TileQ4_0_4r repack/unpack for DF2P packs (all dense q4_0 matrices except *_codebook)
    static int repack_inplace(const std::string & path, bool unpack) {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        int fd = ::open(path.c_str(), O_RDWR);
        if (fd < 0) { std::perror("open DF2P O_RDWR"); return 1; }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 4096) { ::close(fd); return 1; }
        const size_t fsize = static_cast<size_t>(st.st_size);
        uint8_t hdr[12];
        if (::pread(fd, hdr, 12, 0) != 12 || std::memcmp(hdr, "DF2P", 4) != 0) {
            std::fprintf(stderr, "dflash2 repack: %s is not a DF2P file\n", path.c_str());
            ::close(fd); return 1;
        }
        uint32_t ver = 0, idx_len = 0;
        std::memcpy(&ver, hdr + 4, 4);
        std::memcpy(&idx_len, hdr + 8, 4);
        if (ver != 1 || 12ull + idx_len > fsize) { ::close(fd); return 1; }
        bool already_packed = false;
        if (fsize > 12ull + idx_len + sizeof(GgufFile::PrepackFooter)) {
            GgufFile::PrepackFooter ft {};
            if (::pread(fd, &ft, sizeof(ft), static_cast<off_t>(fsize - sizeof(ft))) == static_cast<ssize_t>(sizeof(ft)) &&
                std::memcmp(ft.magic, "Q4PACK4R", 8) == 0 && ft.version == 1 &&
                ft.magic_tail == 0x51345041434B3452ull && ft.orig_size == fsize - sizeof(ft)) {
                already_packed = true;
            }
        }
        if (!unpack && already_packed) {
            std::printf("quanta_core: DF2P %s is ALREADY pre-packed TileQ4_0_4r.\n", path.c_str());
            ::close(fd); return 0;
        }
        if (unpack && !already_packed) {
            std::printf("quanta_core: DF2P %s is NOT pre-packed.\n", path.c_str());
            ::close(fd); return 0;
        }
        std::string idx_str(idx_len, '\0');
        if (::pread(fd, idx_str.data(), idx_len, 12) != static_cast<ssize_t>(idx_len)) { ::close(fd); return 1; }
        struct Job { size_t foff; int rows; int cols; size_t row_bytes; };
        std::vector<Job> jobs;
        std::istringstream iss(idx_str);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] != 't') continue;
            std::istringstream ls(line);
            std::string tag, name, dtype;
            int rows = 0, cols = 0;
            size_t off = 0, bytes = 0;
            ls >> tag >> name >> dtype >> rows >> cols >> off >> bytes;
            if (tag != "t" || dtype != "q4_0") continue;
            if (name.find("_codebook") != std::string::npos) continue;
            if (rows < 4 || (rows & 3) != 0 || cols < 32 || (cols & 31) != 0) continue;
            const size_t rb = static_cast<size_t>(cols / 32) * sizeof(BlockQ4_0);
            if (static_cast<size_t>(rows) * rb != bytes) continue;
            jobs.push_back({12ull + idx_len + off, rows, cols, rb});
        }
        std::vector<uint8_t> buf;
        std::vector<TileQ4_0_4r> tmp_p;
        std::vector<uint8_t> tmp_u;
        size_t total_bytes = 0;
        for (const auto & j : jobs) {
            const size_t gbytes = 4 * j.row_bytes;
            buf.resize(gbytes);
            for (int r = 0; r < j.rows; r += 4) {
                const off_t off = static_cast<off_t>(j.foff + static_cast<size_t>(r) * j.row_bytes);
                if (::pread(fd, buf.data(), gbytes, off) != static_cast<ssize_t>(gbytes)) { ::close(fd); return 1; }
                if (!unpack) PackedQ4_0::pack_4rows_inplace(buf.data(), j.cols, tmp_p);
                else         PackedQ4_0::unpack_4rows_inplace(buf.data(), j.cols, tmp_u);
                if (::pwrite(fd, buf.data(), gbytes, off) != static_cast<ssize_t>(gbytes)) { ::close(fd); return 1; }
            }
            total_bytes += static_cast<size_t>(j.rows) * j.row_bytes;
        }
        if (!unpack) {
            GgufFile::PrepackFooter ft {};
            std::memcpy(ft.magic, "Q4PACK4R", 8);
            ft.version = 1;
            ft.n_tensors = static_cast<uint32_t>(jobs.size());
            ft.orig_size = static_cast<uint64_t>(fsize);
            ft.magic_tail = 0x51345041434B3452ull;
            if (::pwrite(fd, &ft, sizeof(ft), static_cast<off_t>(fsize)) != static_cast<ssize_t>(sizeof(ft))) { ::close(fd); return 1; }
        } else {
            if (::ftruncate(fd, static_cast<off_t>(fsize - sizeof(GgufFile::PrepackFooter))) != 0) { ::close(fd); return 1; }
        }
        ::fsync(fd);
        ::close(fd);
        double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("quanta_core: DF2P %s %zu Q4_0 tensors (%.2f MiB) in-place in %.2fs (0 extra RAM, +32B footer)\n",
                    !unpack ? "PRE-PACKED TileQ4_0_4r" : "UNPACKED back to standard DF2P",
                    jobs.size(), total_bytes / 1048576.0, dt);
        return 0;
    }

    void reset() {
        std::fill(ring_pos_.begin(), ring_pos_.end(), -1);
        ring_hi_ = 0;
        clear_dynamic_tokens();
    }

    // Dynamic Prompt + History Vocab Injection: injects rare Chinese / code / symbol tokens
    // outside Hot-32K into DFlash2's Draft Head at ~0 extra cost (<0.05 ms)!
    void clear_dynamic_tokens() {
        dyn_vocab_.clear();
        if (!dyn_seen_.empty()) std::fill(dyn_seen_.begin(), dyn_seen_.end(), 0);
    }

    void add_dynamic_tokens(const int32_t * ids, int n) {
        if (!loaded_ || !ids || n <= 0) return;
        if (static_cast<int>(dyn_seen_.size()) != vocab_) dyn_seen_.assign(vocab_, 0);
        const int sp_start = std::max(draft_vocab_, std::min(vocab_, 248040));
        const int sp_end   = std::min(vocab_, 248076);
        constexpr size_t kMaxDynVocab = 2048;
        for (int i = 0; i < n && dyn_vocab_.size() < kMaxDynVocab; ++i) {
            const int32_t id = ids[i];
            if (id < draft_vocab_ || id >= vocab_) continue;
            if (id >= sp_start && id < sp_end) continue;
            if (!dyn_seen_[id]) {
                dyn_seen_[id] = 1;
                dyn_vocab_.push_back(id);
            }
        }
    }

    int dynamic_vocab_size() const { return static_cast<int>(dyn_vocab_.size()); }

    // Truncate logical context above `new_pos` (slots remain tagged; invalidating >= new_pos ensures exact rewind!)
    void truncate(int new_pos) {
        for (int s = 0; s < kRing; ++s) {
            if (ring_pos_[s] >= new_pos) ring_pos_[s] = -1;
        }
        ring_hi_ = std::min(ring_hi_, new_pos);
    }

    // Feed target model tap rows [n_rows][n_taps * H] at positions [pos0 .. pos0 + n_rows - 1] into the 5-layer KV ring!
    void update_context(const float * taps, int n_rows, int pos0) {
        if (!loaded_ || n_rows <= 0) return;
        const int tap_k = static_cast<int>(taps_.size()) * H_;
        const int kv_dim = NKV_ * HD_;
        // Skip rows older than sliding window when prefilling very long prompts
        int start = 0;
        if (n_rows > window_) start = n_rows - window_;

        pool_->begin_active();
        for (int off = start; off < n_rows; off += 32) {
            const int B = std::min(32, n_rows - off);
            const float * src = taps + static_cast<size_t>(off) * tap_k;

            // 1. fc.weight [2048 x 10240] @ taps[B] -> ctx_fcy_[B][2048]
            quant_prepare_pre32(src, tap_k, tap_k, B);
            for (int r = 0; r < B; ++r) y_ptrs_[r] = ctx_fcy_.data() + static_cast<size_t>(r) * H_;
            pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
                matvec_packed_q4_0_pre_batch(p_fc_, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
            });

            // 2. hidden_norm -> quantize ONCE for all 5 layers' k_proj + v_proj!
            for (int r = 0; r < B; ++r) {
                float * row = ctx_fcy_.data() + static_cast<size_t>(r) * H_;
                rmsnorm_1d(row, hidden_norm_, row, H_, eps_);
            }
            quant_prepare_pre32(ctx_fcy_.data(), H_, H_, B);

            // Precompute cos/sin for all B context positions
            alignas(64) float ct[32][64], st[32][64];
            for (int r = 0; r < B; ++r) {
                const int p = pos0 + off + r;
                compute_rope_cs(p, ct[r], st[r]);
            }

            // 3. Per-layer fused k_proj + v_proj -> k_norm + NeoX RoPE -> sliding ring write
            for (int r = 0; r < B; ++r) {
                y_ptrs_[r]  = ctx_kc_.data() + static_cast<size_t>(r) * kv_dim;
                y2_ptrs_[r] = ctx_vc_.data() + static_cast<size_t>(r) * kv_dim;
            }
            for (int l = 0; l < L_; ++l) {
                const auto & ly = layers_[l];
                pool_->parallel_steal(2 * kv_dim, 32, [&](int r0, int r1) {
                    if (r0 < kv_dim) matvec_packed_q4_0_pre_batch(ly.wk, r0, std::min(r1, kv_dim), pre32_ptrs_.data(), B, y_ptrs_.data());
                    if (r1 > kv_dim) matvec_packed_q4_0_pre_batch(ly.wv, std::max(0, r0 - kv_dim), r1 - kv_dim, pre32_ptrs_.data(), B, y2_ptrs_.data());
                });
                for (int r = 0; r < B; ++r) {
                    const int p = pos0 + off + r;
                    const int slot = p % kRing;
                    for (int h = 0; h < NKV_; ++h) {
                        float * kh = ctx_kc_.data() + (static_cast<size_t>(r) * NKV_ + h) * HD_;
                        const float * vh = ctx_vc_.data() + (static_cast<size_t>(r) * NKV_ + h) * HD_;
                        rmsnorm_1d(kh, ly.k_norm, kh, HD_, eps_);
                        apply_rope_neox(kh, ct[r], st[r], HD_);
                        RingElem * kdst = kring_[l].data() + (static_cast<size_t>(h) * kRing + slot) * HD_;
                        RingElem * vdst = vring_[l].data() + (static_cast<size_t>(h) * kRing + slot) * HD_;
                        store_ring_vec(kdst, kh, HD_);
                        store_ring_vec(vdst, vh, HD_);
                    }
                    if (l == L_ - 1) ring_pos_[slot] = p;
                }
            }
            ring_hi_ = std::max(ring_hi_, pos0 + off + B);
        }
        pool_->end_active();
    }

    struct TreeProposal {
        int n_a = 0;
        int32_t toks_a[kMaxDrafts]{};
        float   probs_a[kMaxDrafts]{};
        int n_b = 0;
        int32_t toks_b[kMaxDrafts]{};
        float   probs_b[kMaxDrafts]{};
    };

    // Parallel block draft + 2-branch tree candidate walk (ZERO extra forward passes!):
    // Returns full Chain A (up to max_nd) and alternative Branch B (rooted at top-2 of pos 0, up to max_b).
    void draft_tree(int32_t anchor_tok, int anchor_pos, int max_nd, TreeProposal & out, int max_b = 3) {
        out = TreeProposal{};
        if (!loaded_ || max_nd <= 0) return;
        const int B = block_size_; // 8
        const int nd = std::min(max_nd, B - 1);
        float topval[kMaxDrafts][kTopK];
        int32_t toptok[kMaxDrafts][kTopK];
        run_draft_backbone_and_head(anchor_tok, anchor_pos, nd, topval, toptok);

        alignas(64) float pred_row[256];
        alignas(64) float succ_row[256];
        alignas(64) float vp[256];
        auto score_step = [&](int i, int32_t prev_tok, int & bj1, float & p1, int & bj2, float & p2) {
            load_cb_row(pred_cb_, prev_tok, pred_row);
            const float * hi = hsel_buf_.data() + static_cast<size_t>(i) * rank_;
            for (int d = 0; d < rank_; ++d) vp[d] = pred_row[d] * hi[d];
            float sc[kTopK];
            bj1 = 0; bj2 = -1;
            float bv1 = -1e30f, bv2 = -1e30f;
            for (int j = 0; j < kTopK; ++j) {
                load_cb_row(succ_cb_, toptok[i][j], succ_row);
                float dot = 0.0f;
#if defined(__aarch64__)
                float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                for (int d = 0; d < rank_; d += 16) {
                    a0 = vfmaq_f32(a0, vld1q_f32(succ_row + d +  0), vld1q_f32(vp + d +  0));
                    a1 = vfmaq_f32(a1, vld1q_f32(succ_row + d +  4), vld1q_f32(vp + d +  4));
                    a2 = vfmaq_f32(a2, vld1q_f32(succ_row + d +  8), vld1q_f32(vp + d +  8));
                    a3 = vfmaq_f32(a3, vld1q_f32(succ_row + d + 12), vld1q_f32(vp + d + 12));
                }
                dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
                for (int d = 0; d < rank_; ++d) dot += succ_row[d] * vp[d];
#endif
                sc[j] = topval[i][j] + dot;
                if (sc[j] > bv1) {
                    bv2 = bv1; bj2 = bj1;
                    bv1 = sc[j]; bj1 = j;
                } else if (sc[j] > bv2) {
                    bv2 = sc[j]; bj2 = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < kTopK; ++j) z += fast_exp_neg(sc[j] - bv1);
            const float inv_z = 1.0f / std::max(z, 1e-12f);
            p1 = inv_z;
            p2 = (bj2 >= 0) ? (fast_exp_neg(bv2 - bv1) * inv_z) : 0.0f;
        };

        // Step 0: get both Top-1 (Branch A root) and Top-2 (Branch B root)
        int j1 = 0, j2 = -1;
        float p1 = 0.0f, p2 = 0.0f;
        score_step(0, anchor_tok, j1, p1, j2, p2);

        // Walk Branch A (positions 0 .. nd - 1)
        out.toks_a[0] = toptok[0][j1];
        out.probs_a[0] = p1;
        out.n_a = 1;
        int32_t prev = out.toks_a[0];
        for (int i = 1; i < nd; ++i) {
            int ja = 0, jb_u = -1;
            float pa = 0.0f, pb_u = 0.0f;
            score_step(i, prev, ja, pa, jb_u, pb_u);
            out.toks_a[out.n_a] = toptok[i][ja];
            out.probs_a[out.n_a] = pa;
            ++out.n_a;
            prev = toptok[i][ja];
        }

        // Walk Branch B (only when Top-1 is genuinely uncertain and runner-up is strong: p1 <= 0.65 && p2 >= 0.18)
        const int nb_lim = std::min(nd, max_b);
        if (j2 >= 0 && p1 <= 0.65f && p2 >= 0.18f && nb_lim > 0 && toptok[0][j2] != out.toks_a[0]) {
            out.toks_b[0] = toptok[0][j2];
            out.probs_b[0] = p2;
            out.n_b = 1;
            int32_t prev_b = out.toks_b[0];
            for (int i = 1; i < nb_lim; ++i) {
                int jb = 0, ju = -1;
                float pb = 0.0f, pu = 0.0f;
                score_step(i, prev_b, jb, pb, ju, pu);
                out.toks_b[out.n_b] = toptok[i][jb];
                out.probs_b[out.n_b] = pb;
                ++out.n_b;
                prev_b = toptok[i][jb];
            }
        }
    }

    // Parallel block draft: runs ONE 5-layer B=8 forward pass and produces `n_drafts` (1..7) tokens + confidences!
    int draft(int32_t anchor_tok, int anchor_pos, int n_drafts, int32_t * out_toks,
              float * out_probs = nullptr, float conf_thresh = 0.0f) {
        if (!loaded_ || n_drafts <= 0) return 0;
        TreeProposal tp;
        draft_tree(anchor_tok, anchor_pos, n_drafts, tp, /*max_b=*/0);
        int produced = 0;
        for (int i = 0; i < tp.n_a; ++i) {
            if (i > 0 && conf_thresh > 0.0f && tp.probs_a[i] < conf_thresh) break;
            out_toks[produced] = tp.toks_a[i];
            if (out_probs) out_probs[produced] = tp.probs_a[i];
            ++produced;
        }
        return produced;
    }

private:
    void run_draft_backbone_and_head(int32_t anchor_tok, int anchor_pos, int nd,
                                     float topval[kMaxDrafts][kTopK], int32_t toptok[kMaxDrafts][kTopK]) {
        const int B = block_size_; // 8
        const int dyn_cols = 4 * (H_ / group_);
        const int dyn_half = dyn_cols / 2;
        const int q_dim = NH_ * HD_;
        const int kv_dim = NKV_ * HD_;

        pool_->begin_active();

        // 1. Embed block [anchor_tok, MASK, MASK, ..., MASK] + input_layernorm(layer 0)
        dequant_row(*tok_embd_, anchor_tok, h_buf_.data());
        for (int b = 1; b < B; ++b) {
            std::memcpy(h_buf_.data() + static_cast<size_t>(b) * H_, mask_emb_.data(), static_cast<size_t>(H_) * sizeof(float));
        }
        for (int b = 0; b < B; ++b) {
            rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, layers_[0].input_ln,
                       xn_buf_.data() + static_cast<size_t>(b) * H_, H_, eps_);
        }

        // Precompute RoPE tables for the 8 block positions [anchor_pos .. anchor_pos + 7]
        alignas(64) float ct_blk[kMaxRows][64], st_blk[kMaxRows][64];
        for (int b = 0; b < B; ++b) compute_rope_cs(anchor_pos + b, ct_blk[b], st_blk[b]);

        // 2. Five dense Qwen3 + dynamic 2-tap conv layers (all B=8 rows in parallel via i8mm SMMLA!)
        for (int l = 0; l < L_; ++l) {
            const auto & ly = layers_[l];

            // 2a. Attention dynamic 2-tap conv kernel projection + conv
            quant_prepare_pre32(xn_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = dyn_buf_.data() + static_cast<size_t>(b) * dyn_cols;
            pool_->parallel_steal(dyn_cols, 32, [&](int r0, int r1) {
                matvec_packed_q4_0_pre_batch(ly.akp, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
            });
            run_conv2(xn_buf_.data(), dyn_buf_.data(), dyn_cols, ly.base_a, nullptr, xc_buf_.data(), B);

            // 2b. Fused Q + K + V projection (1 quantize + 1 barrier across 2560 rows x 8 tokens!)
            quant_prepare_pre32(xc_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) {
                y_ptrs_[b]  = q_buf_.data() + static_cast<size_t>(b) * q_dim;
                y2_ptrs_[b] = k_buf_.data() + static_cast<size_t>(b) * kv_dim;
                y3_ptrs_[b] = v_buf_.data() + static_cast<size_t>(b) * kv_dim;
            }
            pool_->parallel_steal(q_dim + 2 * kv_dim, 64, [&](int r0, int r1) {
                if (r0 < q_dim) matvec_packed_q4_0_pre_batch(ly.wq, r0, std::min(r1, q_dim), pre32_ptrs_.data(), B, y_ptrs_.data());
                const int kv0 = std::max(0, r0 - q_dim), kv1 = std::min(kv_dim, r1 - q_dim);
                if (kv0 < kv1) matvec_packed_q4_0_pre_batch(ly.wk, kv0, kv1, pre32_ptrs_.data(), B, y2_ptrs_.data());
                const int vv0 = std::max(0, r0 - q_dim - kv_dim), vv1 = std::min(kv_dim, r1 - q_dim - kv_dim);
                if (vv0 < vv1) matvec_packed_q4_0_pre_batch(ly.wv, vv0, vv1, pre32_ptrs_.data(), B, y3_ptrs_.data());
            });

            // 2c. Q/K RMSNorm + NeoX RoPE
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < NH_; ++h) {
                    float * qh = q_buf_.data() + (static_cast<size_t>(b) * NH_ + h) * HD_;
                    rmsnorm_1d(qh, ly.q_norm, qh, HD_, eps_);
                    apply_rope_neox(qh, ct_blk[b], st_blk[b], HD_);
                }
                for (int h = 0; h < NKV_; ++h) {
                    float * kh = k_buf_.data() + (static_cast<size_t>(b) * NKV_ + h) * HD_;
                    rmsnorm_1d(kh, ly.k_norm, kh, HD_, eps_);
                    apply_rope_neox(kh, ct_blk[b], st_blk[b], HD_);
                }
            }

            // 2d. Sliding Context + Bidirectional Block Attention (parallelized across 16 Q heads!)
            run_block_attention(l, anchor_pos, B);

            // 2e. Output projection + finish attention conv + residual + post_attention_layernorm
            quant_prepare_pre32(ao_buf_.data(), q_dim, q_dim, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = o_buf_.data() + static_cast<size_t>(b) * H_;
            pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
                matvec_packed_q4_0_pre_batch(ly.wo, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
            });
            run_conv2(o_buf_.data(), dyn_buf_.data() + dyn_half, dyn_cols, ly.base_a + 2 * H_, h_buf_.data(), h_buf_.data(), B);
            for (int b = 0; b < B; ++b) {
                rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, ly.post_ln,
                           xn_buf_.data() + static_cast<size_t>(b) * H_, H_, eps_);
            }

            // 2f. MLP dynamic 2-tap conv
            quant_prepare_pre32(xn_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = dyn_buf_.data() + static_cast<size_t>(b) * dyn_cols;
            pool_->parallel_steal(dyn_cols, 32, [&](int r0, int r1) {
                matvec_packed_q4_0_pre_batch(ly.mkp, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
            });
            run_conv2(xn_buf_.data(), dyn_buf_.data(), dyn_cols, ly.base_m, nullptr, xc_buf_.data(), B);

            // 2g. Fused MLP gate_proj + up_proj (1 quantize + 1 barrier across 12288 rows x 8 tokens!)
            quant_prepare_pre32(xc_buf_.data(), H_, H_, B);
            for (int b = 0; b < B; ++b) {
                y_ptrs_[b]  = gate_buf_.data() + static_cast<size_t>(b) * I_;
                y2_ptrs_[b] = up_buf_.data()   + static_cast<size_t>(b) * I_;
            }
            pool_->parallel_steal(2 * I_, 64, [&](int r0, int r1) {
                if (r0 < I_) matvec_packed_q4_0_pre_batch(ly.wgate, r0, std::min(r1, I_), pre32_ptrs_.data(), B, y_ptrs_.data());
                if (r1 > I_) matvec_packed_q4_0_pre_batch(ly.wup, std::max(0, r0 - I_), r1 - I_, pre32_ptrs_.data(), B, y2_ptrs_.data());
            });

            // 2h. SwiGLU + down_proj + finish MLP conv + residual + next norm
            const int total_i = B * I_;
#if defined(__aarch64__)
            int ii = 0;
            for (; ii + 3 < total_i; ii += 4) {
                vst1q_f32(gate_buf_.data() + ii, vmulq_f32(neon_silu_f32x4(vld1q_f32(gate_buf_.data() + ii)), vld1q_f32(up_buf_.data() + ii)));
            }
            for (; ii < total_i; ++ii) gate_buf_[ii] = silu_f(gate_buf_[ii]) * up_buf_[ii];
#else
            for (int ii = 0; ii < total_i; ++ii) gate_buf_[ii] = silu_f(gate_buf_[ii]) * up_buf_[ii];
#endif
            quant_prepare_pre32(gate_buf_.data(), I_, I_, B);
            for (int b = 0; b < B; ++b) y_ptrs_[b] = mlp_buf_.data() + static_cast<size_t>(b) * H_;
            pool_->parallel_steal(H_, 64, [&](int r0, int r1) {
                matvec_packed_q4_0_pre_batch(ly.wdown, r0, r1, pre32_ptrs_.data(), B, y_ptrs_.data());
            });
            run_conv2(mlp_buf_.data(), dyn_buf_.data() + dyn_half, dyn_cols, ly.base_m + 2 * H_, h_buf_.data(), h_buf_.data(), B);
            const float * next_ln = (l + 1 < L_) ? layers_[l + 1].input_ln : final_norm_;
            float * next_dst = (l + 1 < L_) ? xn_buf_.data() : fn_buf_.data();
            for (int b = 0; b < B; ++b) {
                rmsnorm_1d(h_buf_.data() + static_cast<size_t>(b) * H_, next_ln,
                           next_dst + static_cast<size_t>(b) * H_, H_, eps_);
            }
        }

        // 3. Draft Head (rows 1..nd -> streaming Top-16 over Hot-32K + special tokens, ZERO 7 MiB logits buffer!)
        //    + Candidate Selector projection hsel = hidden_projection @ fn[1..nd]
        const float * fn_d = fn_buf_.data() + H_; // skip row 0 (anchor)!
        quant_prepare_pre32(fn_d, H_, H_, nd);
        for (int i = 0; i < nd; ++i) y_ptrs_[i] = hsel_buf_.data() + static_cast<size_t>(i) * rank_;
        pool_->parallel_steal(rank_, 32, [&](int r0, int r1) {
            matvec_packed_q4_0_pre_batch(p_sel_proj_, r0, r1, pre32_ptrs_.data(), nd, y_ptrs_.data());
        });

        compute_draft_head_topk(fn_d, nd, topval, toptok);

        pool_->end_active();
    }

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    using RingElem = __fp16;
#else
    using RingElem = float;
#endif

    struct PackTensor {
        std::string name;
        std::string dtype;
        int rows = 0;
        int cols = 0;
        size_t offset = 0;
        size_t bytes = 0;
        const uint8_t * ptr = nullptr;
    };

    struct Df2Layer {
        PackedQ4_0 wq, wk, wv, wo;
        PackedQ4_0 wgate, wup, wdown;
        PackedQ4_0 akp, mkp;
        const float * input_ln = nullptr;
        const float * post_ln = nullptr;
        const float * q_norm = nullptr;
        const float * k_norm = nullptr;
        const float * base_a = nullptr; // [4][H]
        const float * base_m = nullptr; // [4][H]
    };

    int fd_ = -1;
    void * mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    const uint8_t * data_base_ = nullptr;
    bool loaded_ = false;
    bool prepacked_ = false;

    ThreadPool * pool_ = nullptr;
    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_w_ = nullptr;

    int H_ = 2048, L_ = 5, NH_ = 16, NKV_ = 2, HD_ = 128, I_ = 6144;
    int window_ = 2048, block_size_ = 8, group_ = 16, mask_token_ = 248077;
    int rank_ = 256, top_k_ = 16, vocab_ = 248320, draft_vocab_ = 32768;
    float rope_theta_ = 10000000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    std::vector<int32_t> dyn_vocab_;
    std::vector<uint8_t> dyn_seen_;
    std::unordered_map<std::string, PackTensor> tensors_;

    PackedQ4_0 p_fc_;
    PackedQ4_0 p_sel_proj_;
    const float * hidden_norm_ = nullptr;
    const float * final_norm_ = nullptr;
    const uint8_t * pred_cb_ = nullptr;
    const uint8_t * succ_cb_ = nullptr;
    bool sel_cb_q4_ = true;
    std::vector<Df2Layer> layers_;

    std::vector<double> rope_inv_;
    std::vector<float> mask_emb_;

    std::vector<std::vector<RingElem>> kring_; // [L][NKV * kRing * HD]
    std::vector<std::vector<RingElem>> vring_; // [L][NKV * kRing * HD]
    std::vector<int> ring_pos_;
    int ring_hi_ = 0;

    // Zero-malloc persistent scratch buffers
    std::vector<float> h_buf_, xn_buf_, xc_buf_, fn_buf_, dyn_buf_;
    std::vector<float> q_buf_, k_buf_, v_buf_, ao_buf_, o_buf_;
    std::vector<float> gate_buf_, up_buf_, mlp_buf_, hsel_buf_;
    std::vector<float> ctx_fcy_, ctx_kc_, ctx_vc_;
    std::vector<BlockQ8_0> b_q8_;
    std::vector<PreQ8_0_32> b_pre32_;
    std::vector<BlockQ8_K> b_q8k_;
    std::vector<const BlockQ8_0 *> q8_ptrs_;
    std::vector<const PreQ8_0_32 *> pre32_ptrs_;
    std::vector<const BlockQ8_K *> q8k_ptrs_;
    std::vector<const float *> xf_ptrs_;
    struct TileTop {
        float v[kMaxDrafts][kTopK];
        int32_t t[kMaxDrafts][kTopK];
    };
    std::vector<TileTop> partials_;
    std::vector<float *> y_ptrs_, y2_ptrs_, y3_ptrs_;

    static inline float silu_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return x;
        return x / (1.0f + std::exp(-x));
    }

#if defined(__aarch64__)
    static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
        const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        const float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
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
    static inline float32x4_t neon_silu_f32x4(float32x4_t x) {
        const float32x4_t one = vdupq_n_f32(1.0f);
        return vmulq_f32(x, vdivq_f32(one, vaddq_f32(one, neon_exp_f32x4(vnegq_f32(x)))));
    }
#endif

    static inline void rmsnorm_1d(const float * x, const float * __restrict w, float * out, int n, float eps) {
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

    inline void compute_rope_cs(int pos, float * ct, float * st) const {
        const int half = HD_ / 2;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        for (int i = 0; i < half; ++i) {
            double ang = static_cast<double>(pos) * rope_inv_[i];
            ang -= kTwoPi * std::rint(ang / kTwoPi);
            ct[i] = std::cos(static_cast<float>(ang));
            st[i] = std::sin(static_cast<float>(ang));
        }
    }

    static inline void apply_rope_neox(float * x, const float * ct, const float * st, int hd) {
        const int half = hd / 2;
        for (int i = 0; i < half; ++i) {
            const float x0 = x[i], x1 = x[i + half];
            x[i]        = x0 * ct[i] - x1 * st[i];
            x[i + half] = x1 * ct[i] + x0 * st[i];
        }
    }

    static inline void store_ring_vec(RingElem * dst, const float * src, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        for (int i = 0; i < n; i += 8) {
            vst1q_f16(dst + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)), vcvt_f16_f32(vld1q_f32(src + i + 4))));
        }
#else
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
#endif
    }

    static inline float dot_ring_f32(const RingElem * k, const float * q, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
        for (int i = 0; i < n; i += 16) {
            const float16x8_t h01 = vld1q_f16(k + i + 0);
            const float16x8_t h23 = vld1q_f16(k + i + 8);
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h01)),  vld1q_f32(q + i +  0));
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h01)), vld1q_f32(q + i +  4));
            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h23)),  vld1q_f32(q + i +  8));
            a3 = vfmaq_f32(a3, vcvt_f32_f16(vget_high_f16(h23)), vld1q_f32(q + i + 12));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += static_cast<float>(k[i]) * q[i];
        return s;
#endif
    }

    static inline void accum_ring_f32(float * acc, const RingElem * v, float w, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t vw = vdupq_n_f32(w);
        for (int i = 0; i < n; i += 16) {
            const float16x8_t h01 = vld1q_f16(v + i + 0);
            const float16x8_t h23 = vld1q_f16(v + i + 8);
            vst1q_f32(acc + i +  0, vfmaq_f32(vld1q_f32(acc + i +  0), vcvt_f32_f16(vget_low_f16(h01)),  vw));
            vst1q_f32(acc + i +  4, vfmaq_f32(vld1q_f32(acc + i +  4), vcvt_f32_f16(vget_high_f16(h01)), vw));
            vst1q_f32(acc + i +  8, vfmaq_f32(vld1q_f32(acc + i +  8), vcvt_f32_f16(vget_low_f16(h23)),  vw));
            vst1q_f32(acc + i + 12, vfmaq_f32(vld1q_f32(acc + i + 12), vcvt_f32_f16(vget_high_f16(h23)), vw));
        }
#else
        for (int i = 0; i < n; ++i) acc[i] += static_cast<float>(v[i]) * w;
#endif
    }

    void quant_prepare_pre32(const float * X, int stride, int k, int B) {
        const int nb = k / 32;
        auto work = [&](int b0, int b1) {
            for (int b = b0; b < b1; ++b) {
                BlockQ8_0 * q = b_q8_.data() + static_cast<size_t>(b) * nb;
                PreQ8_0_32 * p = b_pre32_.data() + static_cast<size_t>(b) * nb;
                quantize_q8_0(X + static_cast<size_t>(b) * stride, q, k);
                prepare_q8_0_32(q, p, k);
                q8_ptrs_[b] = q;
                pre32_ptrs_[b] = p;
            }
        };
        if (B >= 4) pool_->parallel_steal(B, 2, work);
        else work(0, B);
    }

    // Grouped dynamic 2-tap causal block conv: out[b][c] = (resid ? resid[b][c] : 0) + sum_{o=0..1,b-o>=0} (base[o*H+c] + dyn[b][o*G+c/group]) * x[b-o][c]
    void run_conv2(const float * x, const float * dyn, int dyn_stride, const float * base,
                   const float * resid, float * out, int B) const {
        const int H = H_;
        const int G = H / group_;
        const float * base0 = base;
        const float * base1 = base + H;
        for (int b = B - 1; b >= 0; --b) {
            const float * x0 = x + static_cast<size_t>(b) * H;
            const float * x1 = (b > 0) ? (x + static_cast<size_t>(b - 1) * H) : nullptr;
            const float * d0 = dyn + static_cast<size_t>(b) * dyn_stride;
            const float * d1 = d0 + G;
            const float * rs = resid ? (resid + static_cast<size_t>(b) * H) : nullptr;
            float * dst = out + static_cast<size_t>(b) * H;
            for (int g = 0; g < G; ++g) {
                const float dg0 = d0[g];
                const float dg1 = x1 ? d1[g] : 0.0f;
                const int c0 = g * group_;
                for (int j = 0; j < group_; ++j) {
                    const int c = c0 + j;
                    float acc = (base0[c] + dg0) * x0[c];
                    if (x1) acc += (base1[c] + dg1) * x1[c];
                    dst[c] = rs ? (rs[c] + acc) : acc;
                }
            }
        }
    }

    void run_block_attention(int l, int anchor_pos, int B) {
        const int nh = NH_, nkv = NKV_, hd = HD_;
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const int lo = std::max(0, anchor_pos - (window_ - 1));
        const int nctx = anchor_pos - lo;
        const RingElem * kr = kring_[l].data();
        const RingElem * vr = vring_[l].data();

        // Parallelize across all 16 Q heads (6 cores -> ~2-3 heads/core, all B=8 rows share the ring scan!)
        pool_->parallel_steal(nh, 2, [&](int h0, int h1) {
            alignas(64) float acc[kMaxRows][128];
            float m[kMaxRows], se[kMaxRows];
            for (int h = h0; h < h1; ++h) {
                const int kvh = h / gqa;
                const RingElem * kr_h = kr + static_cast<size_t>(kvh) * kRing * hd;
                const RingElem * vr_h = vr + static_cast<size_t>(kvh) * kRing * hd;
                for (int b = 0; b < B; ++b) {
                    m[b] = -1e30f;
                    se[b] = 0.0f;
                    std::memset(acc[b], 0, static_cast<size_t>(hd) * sizeof(float));
                }
                const float * qptrs[kMaxRows];
                for (int b = 0; b < B; ++b) qptrs[b] = q_buf_.data() + (static_cast<size_t>(b) * nh + h) * hd;

                // 1. Sliding context ring [lo .. anchor_pos - 1]
                for (int k = 0; k < nctx; ++k) {
                    const int jpos = lo + k;
                    const int slot = jpos % kRing;
                    if (ring_pos_[slot] != jpos) continue;
                    const RingElem * kp = kr_h + static_cast<size_t>(slot) * hd;
                    const RingElem * vp = vr_h + static_cast<size_t>(slot) * hd;
                    for (int b = 0; b < B; ++b) {
                        if (jpos <= anchor_pos + b - window_) continue;
                        const float sc = dot_ring_f32(kp, qptrs[b], hd) * scale;
                        float w = 0.0f;
                        if (sc > m[b]) {
                            const float rs = fast_exp_neg(m[b] - sc);
                            se[b] = se[b] * rs + 1.0f;
                            for (int d = 0; d < hd; ++d) acc[b][d] *= rs;
                            m[b] = sc; w = 1.0f;
                        } else if (sc > m[b] - 14.0f) {
                            w = fast_exp_neg(sc - m[b]);
                            se[b] += w;
                        }
                        if (w > 0.0f) accum_ring_f32(acc[b], vp, w, hd);
                    }
                }

                // 2. Bidirectional block keys [0 .. B-1]
                for (int kb = 0; kb < B; ++kb) {
                    const float * kp = k_buf_.data() + (static_cast<size_t>(kb) * nkv + kvh) * hd;
                    const float * vp = v_buf_.data() + (static_cast<size_t>(kb) * nkv + kvh) * hd;
                    for (int b = 0; b < B; ++b) {
                        float dot = 0.0f;
#if defined(__aarch64__)
                        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                        for (int d = 0; d < hd; d += 16) {
                            a0 = vfmaq_f32(a0, vld1q_f32(kp + d +  0), vld1q_f32(qptrs[b] + d +  0));
                            a1 = vfmaq_f32(a1, vld1q_f32(kp + d +  4), vld1q_f32(qptrs[b] + d +  4));
                            a2 = vfmaq_f32(a2, vld1q_f32(kp + d +  8), vld1q_f32(qptrs[b] + d +  8));
                            a3 = vfmaq_f32(a3, vld1q_f32(kp + d + 12), vld1q_f32(qptrs[b] + d + 12));
                        }
                        dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
                        for (int d = 0; d < hd; ++d) dot += kp[d] * qptrs[b][d];
#endif
                        const float sc = dot * scale;
                        float w = 0.0f;
                        if (sc > m[b]) {
                            const float rs = fast_exp_neg(m[b] - sc);
                            se[b] = se[b] * rs + 1.0f;
                            for (int d = 0; d < hd; ++d) acc[b][d] *= rs;
                            m[b] = sc; w = 1.0f;
                        } else if (sc > m[b] - 14.0f) {
                            w = fast_exp_neg(sc - m[b]);
                            se[b] += w;
                        }
                        if (w > 0.0f) {
#if defined(__aarch64__)
                            const float32x4_t vw = vdupq_n_f32(w);
                            for (int d = 0; d < hd; d += 4) vst1q_f32(acc[b] + d, vfmaq_f32(vld1q_f32(acc[b] + d), vld1q_f32(vp + d), vw));
#else
                            for (int d = 0; d < hd; ++d) acc[b][d] += vp[d] * w;
#endif
                        }
                    }
                }

                for (int b = 0; b < B; ++b) {
                    const float inv_e = 1.0f / std::max(se[b], 1e-12f);
                    float * oh = ao_buf_.data() + (static_cast<size_t>(b) * nh + h) * hd;
                    for (int d = 0; d < hd; ++d) oh[d] = acc[b][d] * inv_e;
                }
            }
        });
    }

    // Streaming Top-16 draft head over Hot-32K + Qwen4 special tokens [248040..248076] (0 extra logits RAM!)
    void compute_draft_head_topk(const float * fn_d, int nd,
                                 float topval[kMaxDrafts][kTopK], int32_t toptok[kMaxDrafts][kTopK]) {
        const TensorType wt = output_w_->type;
        const size_t rs = output_w_->row_bytes();
        const int k = static_cast<int>(output_w_->ne[0]);
        const bool use_q8k = (wt == TensorType::Q2_K || wt == TensorType::Q3_K || wt == TensorType::Q4_K ||
                              wt == TensorType::Q5_K || wt == TensorType::Q6_K);
        const bool use_f32 = (wt == TensorType::F32);
        const bool use_pre32 = (wt == TensorType::Q4_0 || wt == TensorType::Q8_0);

        for (int i = 0; i < nd; ++i) {
            xf_ptrs_[i] = fn_d + static_cast<size_t>(i) * H_;
            if (use_q8k) {
                BlockQ8_K * qk = b_q8k_.data() + static_cast<size_t>(i) * (k / 256);
                quantize_q8_K(xf_ptrs_[i], qk, k);
                q8k_ptrs_[i] = qk;
            }
        }

        // Partition into chunks of 512 rows -> each chunk computes logits in L1 stack [nd][512] and tracks Top-16!
        const int hot_n = draft_vocab_;
        const int sp_start = std::max(hot_n, std::min(vocab_, 248040));
        const int sp_end   = std::min(vocab_, 248076);
        constexpr int kTile = 512;
        const int n_tiles = (hot_n + kTile - 1) / kTile + (sp_end > sp_start ? 1 : 0);

        if (partials_.size() < static_cast<size_t>(n_tiles)) partials_.resize(static_cast<size_t>(n_tiles));
        auto & partials = partials_;

        auto insert_topk = [](float * vs, int32_t * ts, float val, int32_t tok) {
            if (val <= vs[kTopK - 1]) return;
            int pos = kTopK - 1;
            while (pos > 0 && val > vs[pos - 1]) {
                vs[pos] = vs[pos - 1];
                ts[pos] = ts[pos - 1];
                --pos;
            }
            vs[pos] = val;
            ts[pos] = tok;
        };

        pool_->parallel_steal(n_tiles, 4, [&](int t0, int t1) {
            alignas(64) float lbuf[kMaxDrafts][kTile];
            float * dsts[kMaxDrafts];
            for (int i = 0; i < nd; ++i) dsts[i] = lbuf[i];
            for (int ti = t0; ti < t1; ++ti) {
                int r0 = 0, r1 = 0;
                if (ti < (hot_n + kTile - 1) / kTile) {
                    r0 = ti * kTile;
                    r1 = std::min(hot_n, r0 + kTile);
                } else {
                    r0 = sp_start;
                    r1 = sp_end;
                }
                const int cnt = r1 - r0;
                // Compute rows [r0..r1) into lbuf[i][0..cnt) by shifting base pointer by r0 * rs!
                const uint8_t * base_p = output_w_->data + static_cast<size_t>(r0) * rs;
                if (use_pre32) {
                    matvec_rows_pre32_batch(wt, base_p, rs, k, 0, cnt, pre32_ptrs_.data(), q8_ptrs_.data(), nd, dsts);
                } else {
                    matvec_rows_batch(wt, base_p, rs, k, 0, cnt,
                                      use_f32 ? xf_ptrs_.data() : nullptr,
                                      (!use_f32 && !use_q8k) ? q8_ptrs_.data() : nullptr,
                                      use_q8k ? q8k_ptrs_.data() : nullptr,
                                      nd, dsts);
                }
                auto & out = partials[ti];
                for (int i = 0; i < nd; ++i) {
                    for (int j = 0; j < kTopK; ++j) { out.v[i][j] = -1e30f; out.t[i][j] = 0; }
                    for (int r = 0; r < cnt; ++r) {
                        insert_topk(out.v[i], out.t[i], lbuf[i][r], r0 + r);
                    }
                }
            }
        });

        for (int i = 0; i < nd; ++i) {
            for (int j = 0; j < kTopK; ++j) { topval[i][j] = -1e30f; toptok[i][j] = 0; }
            for (int ti = 0; ti < n_tiles; ++ti) {
                for (int j = 0; j < kTopK; ++j) {
                    insert_topk(topval[i], toptok[i], partials[ti].v[i][j], partials[ti].t[i][j]);
                }
            }
        }

        // Dynamic Prompt + History Vocab Injection: score rare Chinese / code / symbol tokens outside Hot-32K!
        if (!dyn_vocab_.empty()) {
            const int n_dyn = static_cast<int>(dyn_vocab_.size());
            float row_out[kMaxDrafts];
            float * rdsts[kMaxDrafts];
            for (int i = 0; i < nd; ++i) rdsts[i] = &row_out[i];
            for (int di = 0; di < n_dyn; ++di) {
                const int32_t tok_id = dyn_vocab_[di];
                const uint8_t * rp = output_w_->data + static_cast<size_t>(tok_id) * rs;
                if (use_pre32) {
                    matvec_rows_pre32_batch(wt, rp, rs, k, 0, 1, pre32_ptrs_.data(), q8_ptrs_.data(), nd, rdsts);
                } else {
                    matvec_rows_batch(wt, rp, rs, k, 0, 1,
                                      use_f32 ? xf_ptrs_.data() : nullptr,
                                      (!use_f32 && !use_q8k) ? q8_ptrs_.data() : nullptr,
                                      use_q8k ? q8k_ptrs_.data() : nullptr,
                                      nd, rdsts);
                }
                for (int i = 0; i < nd; ++i) {
                    insert_topk(topval[i], toptok[i], row_out[i], tok_id);
                }
            }
        }
    }

    inline void load_cb_row(const uint8_t * cb, int32_t tok_id, float * dst) const {
        if (tok_id < 0 || tok_id >= vocab_) {
            std::memset(dst, 0, static_cast<size_t>(rank_) * sizeof(float));
            return;
        }
        if (sel_cb_q4_) {
            const int nb = rank_ / 32;
            const BlockQ4_0 * blks = reinterpret_cast<const BlockQ4_0 *>(
                cb + static_cast<size_t>(tok_id) * static_cast<size_t>(nb) * sizeof(BlockQ4_0));
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = blks[b].qs[j];
                    dst[b * 32 + j]      = static_cast<float>((byte & 0xF) - 8) * d;
                    dst[b * 32 + j + 16] = static_cast<float>((byte >> 4)  - 8) * d;
                }
            }
        } else {
            const uint16_t * row = reinterpret_cast<const uint16_t *>(cb) + static_cast<size_t>(tok_id) * rank_;
            for (int d = 0; d < rank_; ++d) {
                uint32_t u = static_cast<uint32_t>(row[d]) << 16;
                float f;
                std::memcpy(&f, &u, 4);
                dst[d] = f;
            }
        }
    }
};

} // namespace qc
