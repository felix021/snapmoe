#pragma once
// ============================================================================
// SnapMoE LookAtMyQuant Optimization #1:
// True Direct-I/O (O_DIRECT) Zero-RAM 6.88 GB N-Gram PLE Table Reader
//
// Zero OS page-cache bloat & zero 160 MB `bucket_ids` mmap:
//   - Keeps ONLY `block_prefix` (~3.3 MB) + 10 KB bucket means/signs in RAM!
//   - Opens `ple_ngram_index.bin` and `ple_ngram.bin` with `O_RDONLY | O_DIRECT`
//     (automatic fallback to `pread` + `POSIX_FADV_DONTNEED` if FS rejects O_DIRECT).
//   - Deduplicates (2-gram x 8 + 3-gram x 8) hash IDs across batch B, reads the
//     exact 4 KB `bucket_ids` page via aligned O_DIRECT pread, then dispatches all
//     cold `ple_ngram.bin` row reads in parallel across ThreadPool!
// ============================================================================
#include "lamq_codec.h"
#include "pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace lamq {

struct PleBucketMeta {
    FmtId fmt = FMT_ZERO;
    int row_bytes = 0;
    int64_t rows = 0;
    int64_t byte_offset = 0;
    std::vector<float> s_in;
    std::vector<float> mean;
};

struct LamqPleDirect {
    bool ready = false;
    bool using_o_direct = false;
    int idx_fd = -1;
    int bin_fd = -1;
    int64_t num_rows = 0;
    int dim = 128;
    int block_rows = 4096;
    int n_buckets = 0;
    int n_blocks = 0;

    std::vector<PleBucketMeta> buckets;
    std::vector<uint32_t> block_prefix; // [n_blocks * n_buckets] (~3.3 MB only!)
    const LamqLuts * luts = nullptr;

    // Hash parameters from steering.safetensors (Layer 1)
    std::vector<int64_t> mult;    // [ngram_size]
    std::vector<int64_t> vsizes;  // [(ngram_size - 1) * heads_per_ngram]
    std::vector<int64_t> offsets; // [(ngram_size - 1) * heads_per_ngram]
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t eos_token_id = 248044;

    // Telemetry
    std::atomic<uint64_t> total_lookups{0};
    std::atomic<uint64_t> disk_reads{0};
    std::atomic<uint64_t> disk_bytes{0};
    double total_ms = 0.0;

    // Dedicated 4-thread persistent I/O pool for async Layer-0 overlap (0 contention with compute ThreadPool!)
    static constexpr int PLE_IO_THREADS = 4;
    std::vector<std::thread> io_workers_;
    std::mutex io_mu_;
    std::condition_variable io_cv_;
    std::condition_variable io_done_cv_;
    bool io_stop_ = false;
    std::function<void(int, int)> io_fn_;
    int io_total_ = 0;
    std::atomic<int> io_next_{0};
    int io_gen_ = 0;
    int io_active_ = 0;

    void start_io_pool() {
        stop_io_pool();
        io_stop_ = false;
        io_gen_ = 0;
        io_active_ = 0;
        for (int t = 0; t < PLE_IO_THREADS; ++t) {
            io_workers_.emplace_back([this]() {
                int my_gen = 0;
                while (true) {
                    std::function<void(int, int)> fn;
                    int tot = 0;
                    {
                        std::unique_lock<std::mutex> lk(io_mu_);
                        io_cv_.wait(lk, [&]() { return io_stop_ || io_gen_ != my_gen; });
                        if (io_stop_) return;
                        my_gen = io_gen_;
                        fn = io_fn_;
                        tot = io_total_;
                    }
                    while (true) {
                        int idx = io_next_.fetch_add(2, std::memory_order_relaxed);
                        if (idx >= tot) break;
                        fn(idx, std::min(tot, idx + 2));
                    }
                    {
                        std::lock_guard<std::mutex> lk(io_mu_);
                        if (--io_active_ == 0) io_done_cv_.notify_one();
                    }
                }
            });
        }
    }

    void stop_io_pool() {
        if (io_workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            io_stop_ = true;
        }
        io_cv_.notify_all();
        for (auto & th : io_workers_) if (th.joinable()) th.join();
        io_workers_.clear();
    }

    void run_on_io_pool(int U, const std::function<void(int, int)> & fn) {
        if (io_workers_.empty() || U < 4) { fn(0, U); return; }
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            io_fn_ = fn;
            io_total_ = U;
            io_next_.store(0, std::memory_order_relaxed);
            io_active_ = static_cast<int>(io_workers_.size());
            io_gen_++;
        }
        io_cv_.notify_all();
        std::unique_lock<std::mutex> lk(io_mu_);
        io_done_cv_.wait(lk, [&]() { return io_active_ == 0; });
    }

    ~LamqPleDirect() { close(); }

    void close() {
        stop_io_pool();
        if (idx_fd >= 0) { ::close(idx_fd); idx_fd = -1; }
        if (bin_fd >= 0) { ::close(bin_fd); bin_fd = -1; }
        ready = false;
    }

    static int open_direct_or_fallback(const std::string & path, bool & got_direct) {
        got_direct = false;
#ifdef O_DIRECT
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            // Verify a 4KB-aligned direct pread actually succeeds on this FS
            void * probe = nullptr;
            if (::posix_memalign(&probe, 4096, 4096) == 0 && probe) {
                ssize_t r = ::pread(fd, probe, 4096, 0);
                std::free(probe);
                if (r > 0) {
                    got_direct = true;
                    return fd;
                }
            }
            ::close(fd);
        }
#endif
        int fd2 = ::open(path.c_str(), O_RDONLY);
        if (fd2 >= 0) {
            ::posix_fadvise(fd2, 0, 0, POSIX_FADV_RANDOM);
        }
        return fd2;
    }

    bool init(const std::string & model_dir, const LamqLuts & luts_ref,
              const SafeTensorsFile & steering, int ple_layer_idx, int64_t eos_id) {
        close();
        luts = &luts_ref;
        eos_token_id = eos_id;

        std::string meta_json_path = model_dir + "/ple_ngram_meta.json";
        JVal meta = JsonParser::parse_file(meta_json_path);
        num_rows = meta.at("num_rows").as_i64();
        dim = meta.at("dim").as_int(128);
        block_rows = meta.at("block_rows").as_int(4096);
        n_buckets = meta.at("n_buckets").as_int();
        n_blocks = static_cast<int>((num_rows + block_rows - 1) / block_rows);

        const auto & barr = meta.at("buckets").arr;
        buckets.resize(barr.size());
        for (size_t i = 0; i < barr.size(); ++i) {
            const auto & bm = barr[i];
            buckets[i].fmt = parse_fmt(bm.at("fmt").as_str());
            buckets[i].row_bytes = bm.has("row_bytes") ? bm.at("row_bytes").as_int(0) : 0;
            buckets[i].rows = bm.has("rows") ? bm.at("rows").as_i64(0) : 0;
            buckets[i].byte_offset = bm.has("byte_offset") ? bm.at("byte_offset").as_i64(0) : 0;
        }

        // Load tiny ~10 KB per-bucket signs & mean vectors
        SafeTensorsFile meta_st;
        if (!meta_st.open(model_dir + "/ple_ngram_meta.safetensors")) return false;
        for (const auto & kv : meta_st.tensors) {
            const std::string & k = kv.first;
            if (k.size() < 3 || k[0] != 'b') continue;
            size_t dot = k.find('.');
            if (dot == std::string::npos) continue;
            int kb = std::atoi(k.substr(1, dot - 1).c_str());
            if (kb < 0 || kb >= static_cast<int>(buckets.size())) continue;
            if (k.compare(dot, 5, ".s_in") == 0) {
                tensor_to_f32(kv.second, buckets[kb].s_in);
            } else if (k.compare(dot, 5, ".mean") == 0) {
                tensor_to_f32(kv.second, buckets[kb].mean);
            }
        }
        meta_st.close();

        // Load hash parameters from steering.safetensors
        std::string pref = "model.language_model.layers." + std::to_string(ple_layer_idx) + ".ple.ple_embedding.";
        auto load_i64_vec = [&](const std::string & name, std::vector<int64_t> & dst) {
            const STTensor & t = steering.get(name);
            size_t n = t.numel();
            dst.resize(n);
            if (t.dtype == "I64") std::memcpy(dst.data(), t.ptr, n * 8);
            else if (t.dtype == "I32") {
                const int32_t * p = reinterpret_cast<const int32_t *>(t.ptr);
                for (size_t i = 0; i < n; ++i) dst[i] = p[i];
            }
        };
        load_i64_vec(pref + "layer_multipliers", mult);
        load_i64_vec(pref + "ngram_heads_vocab_sizes", vsizes);
        load_i64_vec(pref + "ngram_heads_offsets", offsets);

        // Read ONLY block_prefix (~3.3 MB) from ple_ngram_index.bin, then drop its page cache!
        std::string idx_path = model_dir + "/ple_ngram_index.bin";
        int tmp_fd = ::open(idx_path.c_str(), O_RDONLY);
        if (tmp_fd < 0) return false;
        size_t prefix_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(n_buckets) * sizeof(uint32_t);
        block_prefix.resize(static_cast<size_t>(n_blocks) * static_cast<size_t>(n_buckets));
        size_t done = 0;
        while (done < prefix_bytes) {
            ssize_t r = ::pread(tmp_fd, reinterpret_cast<uint8_t *>(block_prefix.data()) + done,
                                prefix_bytes - done, static_cast<off_t>(num_rows + done));
            if (r <= 0) { ::close(tmp_fd); return false; }
            done += static_cast<size_t>(r);
        }
        ::posix_fadvise(tmp_fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(tmp_fd);

        // Open BOTH index & data files with O_DIRECT (0 MB page cache!)
        bool d1 = false, d2 = false;
        idx_fd = open_direct_or_fallback(idx_path, d1);
        bin_fd = open_direct_or_fallback(model_dir + "/ple_ngram.bin", d2);
        if (idx_fd < 0 || bin_fd < 0) { close(); return false; }
        using_o_direct = (d1 && d2);
        start_io_pool();
        ready = true;
        std::printf("[lamq-ple] Direct-I/O Zero-RAM PLE ready! rows=%lld dim=%d buckets=%d | RAM=%.2f MB (0 MB mmap) | O_DIRECT=%d\n",
                    static_cast<long long>(num_rows), dim, n_buckets,
                    prefix_bytes / 1048576.0, using_o_direct ? 1 : 0);
        return true;
    }

    // Exact 64-bit signed modulo matching PyTorch torch.remainder / Python % for positive divisor
    static inline int64_t py_mod(int64_t a, int64_t m) {
        int64_t r = a % m;
        return (r < 0) ? (r + m) : r;
    }

    // Compute exact Qwen4 n-gram row IDs for `tokens[0..T-1]` given `prev_ctx[0..ngram_size-2]`
    void compute_ngram_ids(
        const int32_t * tokens, int T, int64_t * prev_ctx, int64_t * out_ids
    ) const {
        const int ctx_len = ngram_size - 1;
        const int S = ctx_len + T;
        const int n_heads_tot = ctx_len * heads_per_ngram; // 16
        std::vector<int64_t> hist(S);
        for (int i = 0; i < ctx_len; ++i) hist[i] = prev_ctx[i];
        for (int i = 0; i < T; ++i) hist[ctx_len + i] = static_cast<int64_t>(tokens[i]);
        for (int i = 0; i < ctx_len; ++i) prev_ctx[i] = hist[S - ctx_len + i];

        // Segment start tracking (reset after EOS)
        std::vector<int> pos_in_seg(S);
        int last_eos = -1;
        for (int i = 0; i < S; ++i) {
            int seg_start = last_eos + 1;
            pos_in_seg[i] = i - seg_start;
            if (hist[i] == eos_token_id) last_eos = i;
        }

        for (int t = 0; t < T; ++t) {
            const int p = ctx_len + t;
            int64_t sh[4];
            sh[0] = hist[p];
            for (int s = 1; s < ngram_size; ++s) {
                sh[s] = (pos_in_seg[p] >= s && p - s >= 0) ? hist[p - s] : eos_token_id;
            }
            int64_t * dst = out_ids + static_cast<size_t>(t) * n_heads_tot;
            for (int ng = 2; ng <= ngram_size; ++ng) {
                const int s_idx = (ng - 2) * heads_per_ngram;
                int64_t mixed = sh[0] * mult[0];
                for (int pi = 1; pi < ng; ++pi) {
                    mixed ^= (sh[pi] * mult[pi]);
                }
                for (int h = 0; h < heads_per_ngram; ++h) {
                    const int idx = s_idx + h;
                    dst[idx] = py_mod(mixed, vsizes[idx]) + offsets[idx];
                }
            }
        }
    }

    // Aligned direct-I/O helper: reads `[off, off + len)` into `dst` with ZERO page-cache retention!
    inline void pread_direct(int fd, void * dst, size_t len, off_t off, uint8_t * aligned_buf) const {
        if (using_o_direct) {
            off_t a_off = off & ~static_cast<off_t>(4095);
            size_t head = static_cast<size_t>(off - a_off);
            size_t a_len = (head + len + 4095) & ~static_cast<size_t>(4095);
            ssize_t r = ::pread(fd, aligned_buf, a_len, a_off);
            if (r > static_cast<ssize_t>(head)) {
                size_t avail = std::min(len, static_cast<size_t>(r) - head);
                std::memcpy(dst, aligned_buf + head, avail);
            }
        } else {
            ssize_t r = ::pread(fd, dst, len, off);
            (void)r;
            ::posix_fadvise(fd, off & ~static_cast<off_t>(4095), static_cast<off_t>((len + 8191) & ~4095ull), POSIX_FADV_DONTNEED);
        }
    }

    // Lookup [T, 16] row IDs -> out_emb[T, 2048] FP32 using parallel (or single-thread if pool==nullptr) O_DIRECT preads!
    void lookup_batch(qc::ThreadPool * pool, const int32_t * tokens, int T, int64_t * prev_ctx, float * out_emb) {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        const int n_heads_tot = (ngram_size - 1) * heads_per_ngram; // 16
        const int N = T * n_heads_tot;
        std::vector<int64_t> row_ids(N);
        compute_ngram_ids(tokens, T, prev_ctx, row_ids.data());

        // Deduplicate row_ids within batch
        std::vector<int64_t> uniq;
        std::vector<int> inv(N);
        uniq.reserve(N);
        std::unordered_map<int64_t, int> seen;
        seen.reserve(N * 2);
        for (int i = 0; i < N; ++i) {
            auto it = seen.find(row_ids[i]);
            if (it != seen.end()) {
                inv[i] = it->second;
            } else {
                int uid = static_cast<int>(uniq.size());
                seen.emplace(row_ids[i], uid);
                uniq.push_back(row_ids[i]);
                inv[i] = uid;
            }
        }
        const int U = static_cast<int>(uniq.size());
        total_lookups.fetch_add(U, std::memory_order_relaxed);

        std::vector<float> uniq_out(static_cast<size_t>(U) * dim, 0.0f);
        std::atomic<uint64_t> reads_local{0}, bytes_local{0};
        // Sort lookup order by row_id when U >= 128 so consecutive lookups hit the SAME 4KB idx_page!
        std::vector<int> ord(U);
        for (int i = 0; i < U; ++i) ord[i] = i;
        if (U >= 128) {
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return uniq[a] < uniq[b]; });
        }

        // Parallel O_DIRECT lookup + decode across ThreadPool!
        // Each thread uses its own stack/aligned 8 KB bounce buffer + 1-page idx cache (ZERO heap contention!)
        auto worker = [&](int u0, int u1) {
            alignas(4096) uint8_t idx_page[4096];
            alignas(4096) uint8_t bin_buf[8192];
            uint8_t row_raw[512];
            int64_t last_bi = -1;
            for (int oi = u0; oi < u1; ++oi) {
                const int u = ord[oi];
                const int64_t r_id = uniq[u];
                const int64_t bi = r_id >> 12; // / 4096
                const int in_blk = static_cast<int>(r_id & 4095);
                // 1. Direct-I/O 4KB read of exact bucket_ids page (cached if same 4KB page!)
                if (bi != last_bi) {
                    pread_direct(idx_fd, idx_page, 4096, static_cast<off_t>(bi * 4096), idx_page);
                    last_bi = bi;
                }
                const int kb = idx_page[in_blk];
                const auto & bm = buckets[kb];
                float * dst = uniq_out.data() + static_cast<size_t>(u) * dim;

                if (bm.fmt == FMT_ZERO) {
                    std::memset(dst, 0, static_cast<size_t>(dim) * 4);
                    continue;
                }
                if (bm.fmt == FMT_MEAN) {
                    std::memcpy(dst, bm.mean.data(), static_cast<size_t>(dim) * 4);
                    continue;
                }

                // Count matching bucket entries before in_blk in this 4KB page
                int prev = 0;
                for (int j = 0; j < in_blk; ++j) prev += (idx_page[j] == kb);
                const uint32_t loc = block_prefix[static_cast<size_t>(bi) * n_buckets + kb] + static_cast<uint32_t>(prev);

                // 2. Direct-I/O read of exact packed row in ple_ngram.bin
                const off_t row_off = static_cast<off_t>(bm.byte_offset) + static_cast<off_t>(loc) * bm.row_bytes;
                pread_direct(bin_fd, row_raw, static_cast<size_t>(bm.row_bytes), row_off, bin_buf);
                reads_local.fetch_add(1, std::memory_order_relaxed);
                bytes_local.fetch_add(static_cast<uint64_t>(bm.row_bytes), std::memory_order_relaxed);

                // 3. Decode row + inverse FWHT + s_in
                if (bm.fmt == FMT_FP16) {
                    // NOTE: codec.py decode_bf16_bytes_np -> stored as BF16!
                    const uint16_t * p = reinterpret_cast<const uint16_t *>(row_raw);
                    for (int d = 0; d < dim; ++d) dst[d] = bf16_to_f32(p[d]);
                } else {
                    uint16_t sc_h = 0;
                    std::memcpy(&sc_h, row_raw + bm.row_bytes - 2, 2);
                    const float sc = fp16_to_f32(sc_h);
                    const int k = fmt_bits(bm.fmt);
                    if (fmt_is_trellis(bm.fmt)) {
                        decode_trellis_row_f32(reinterpret_cast<const uint32_t *>(row_raw), sc,
                                               luts->lut[bm.fmt].data(), dst, dim, k);
                    } else {
                        decode_lm_row_f32(row_raw, sc, luts->lut[bm.fmt].data(), dst, dim, k);
                    }
                    rht_out_f32(dst, bm.s_in.data(), dst, dim);
                }
            }
        };

        if (pool && U >= 4) pool->parallel_steal(U, 1, worker);
        else if (!pool && U >= 4) run_on_io_pool(U, worker);
        else worker(0, U);

        // Gather into [T, n_heads_tot * dim = 2048]
        for (int i = 0; i < N; ++i) {
            std::memcpy(out_emb + static_cast<size_t>(i) * dim,
                        uniq_out.data() + static_cast<size_t>(inv[i]) * dim,
                        static_cast<size_t>(dim) * 4);
        }
        disk_reads.fetch_add(reads_local.load(std::memory_order_relaxed), std::memory_order_relaxed);
        disk_bytes.fetch_add(bytes_local.load(std::memory_order_relaxed), std::memory_order_relaxed);
        total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
};

} // namespace lamq
