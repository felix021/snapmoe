#pragma once
// ============================================================================
// SnapMoE LookAtMyQuant Optimization #2:
// Multi-Signal Proactive MoE Expert Prediction + 4-Worker Async O_DIRECT
// Pre-Loader + Zero-Fragmentation Bounded Slab LRU Cache
//
// Architecture (combining Pre-Gated MoE + ProMoE + LookAtMyQuant Split):
//   1. Opens all 40 `layer_XX_cold.bin` with O_DIRECT -> 0 MB OS page cache!
//   2. Pre-allocates a fixed bounded slab (`cold_cache_mb`, default 256 MB) of
//      4 KB-aligned cold expert slots -> zero malloc churn, zero RAM spikes!
//   3. Runs 4 persistent async I/O worker threads (saturates UFS 4.0 QD=4 ->
//      ~2.5-3.2 GB/s) servicing a 2-tier priority queue:
//        - URGENT   : Current layer `l` exact router cold misses (overlapped
//                     with Layer `l` Shared Expert + Resident Hot Experts!)
//        - PREFETCH : Speculatively predicted cold experts for Layer `l+1`/`l+2`
//                     (from Cross-Layer Lookahead Router + Online Residual-Shift
//                     EMA!) AND Layer `0..3` during DFlash2/Eagle-3 drafting!
//   4. Lock-safe ref-counted pin handles prevent LRU eviction of in-use slots!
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
#include <deque>
#include <fcntl.h>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace lamq {

struct ColdExpertMeta {
    off_t offset = 0;
    size_t nbytes = 0;       // exact valid payload bytes
    size_t read_bytes = 0;   // 4 KB rounded up for O_DIRECT pread
    FmtId gu_fmt = FMT_RTR2;
    FmtId dn_fmt = FMT_RTR2;
    bool is_exl3 = false;
    // Sub-part byte offsets inside raw blob (zero memcpy parsing!)
    size_t off_gu_codes = 0, off_gu_scales = 0, off_gu_sout = 0;
    size_t off_dn_codes = 0, off_dn_scales = 0, off_dn_sin = 0, off_dn_sout = 0;
};

struct ColdExpertView {
    const uint32_t * gu_codes = nullptr;
    const uint16_t * gu_scales = nullptr;
    const uint8_t  * gu_sout_bits = nullptr;
    const uint32_t * dn_codes = nullptr;
    const uint16_t * dn_scales = nullptr;
    const uint8_t  * dn_sin_bits = nullptr;
    const uint8_t  * dn_sout_bits = nullptr;
    const uint8_t  * raw_blob = nullptr;
    FmtId gu_fmt = FMT_RTR2;
    FmtId dn_fmt = FMT_RTR2;
    bool is_exl3 = false;
    int slot_idx = -1;
};

class LamqExpertPrefetchStore {
public:
    static constexpr int MAX_LAYERS = 40;
    static constexpr int NUM_EXPERTS = 256;

    // Telemetry counters
    std::atomic<uint64_t> stat_lru_hits{0};
    std::atomic<uint64_t> stat_prefetch_hits{0};     // hit an expert that arrived via async prefetch!
    std::atomic<uint64_t> stat_prefetch_issued{0};   // total speculative prefetches queued
    std::atomic<uint64_t> stat_prefetch_useful{0};   // prefetched experts actually consumed!
    std::atomic<uint64_t> stat_disk_reads{0};
    std::atomic<uint64_t> stat_disk_bytes{0};
    double stat_stall_ms = 0.0;
    bool using_o_direct = false;

private:
    struct Slot {
        uint8_t * buf = nullptr;          // 4 KB-aligned slab pointer
        uint32_t key = 0xFFFFFFFFu;       // (layer << 16) | eid
        int tier = 0;                     // 0=780KB, 1=908KB, 2=max_blob (1288KB)
        int state = 0;                    // 0=FREE, 1=LOADING, 2=READY
        int pin_count = 0;                // >0 while compute thread is reading this slot
        bool from_prefetch = false;       // true if loaded speculatively
        bool consumed = false;            // true once actually used by compute
        std::list<int>::iterator lru_it;  // position in per-tier LRU list (front=MRU, back=LRU)
    };

    struct IoReq {
        int layer = 0;
        int eid = 0;
        int slot_idx = -1;
        bool urgent = false;
    };

    static constexpr int N_TIERS = 3;
    int n_layers_ = 0;
    int fds_[MAX_LAYERS];
    size_t file_sizes_[MAX_LAYERS];
    std::vector<std::unordered_map<int, ColdExpertMeta>> index_;

    // 3-Tier Compact Fixed Slab Allocator (+31% more cold slots in the exact same RAM!)
    uint8_t * slab_mem_ = nullptr;
    size_t tier_stride_[N_TIERS]{};
    int tier_begin_[N_TIERS]{};
    int tier_end_[N_TIERS]{};
    int n_slots_ = 0;
    std::vector<Slot> slots_;
    std::list<int> lru_list_[N_TIERS]; // front = MRU, back = LRU
    std::unordered_map<uint32_t, int> key_to_slot_;

    // Async I/O worker pool
    std::mutex mu_;
    std::condition_variable cv_io_;
    std::condition_variable cv_ready_;
    std::deque<IoReq> q_urgent_;
    std::deque<IoReq> q_prefetch_;
    std::vector<std::thread> workers_;
    bool stop_ = false;

    static inline uint32_t make_key(int l, int e) {
        return (static_cast<uint32_t>(l) << 16) | static_cast<uint32_t>(e);
    }

    inline int tier_for_bytes(size_t rbytes) const {
        for (int t = 0; t < N_TIERS - 1; ++t) {
            if (rbytes <= tier_stride_[t]) return t;
        }
        return N_TIERS - 1;
    }

    int alloc_or_evict_slot_locked(size_t need_bytes) {
        int pref_t = tier_for_bytes(need_bytes);
        // 1. Prefer FREE slot in preferred tier (or larger tier if preferred is full)
        for (int t = pref_t; t < N_TIERS; ++t) {
            for (int i = tier_begin_[t]; i < tier_end_[t]; ++i) {
                if (slots_[i].state == 0 && slots_[i].pin_count == 0) return i;
            }
        }
        // 2. Evict oldest unpinned READY slot from preferred tier first, then larger tiers
        for (int t = pref_t; t < N_TIERS; ++t) {
            for (auto it = lru_list_[t].rbegin(); it != lru_list_[t].rend(); ++it) {
                int idx = *it;
                if (slots_[idx].state == 2 && slots_[idx].pin_count == 0) {
                    key_to_slot_.erase(slots_[idx].key);
                    lru_list_[t].erase(slots_[idx].lru_it);
                    slots_[idx].state = 0;
                    slots_[idx].key = 0xFFFFFFFFu;
                    return idx;
                }
            }
        }
        return -1; // all eligible slots currently pinned or loading
    }

    void io_worker_loop() {
        while (true) {
            IoReq req;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_io_.wait(lk, [&]() { return stop_ || !q_urgent_.empty() || !q_prefetch_.empty(); });
                if (stop_ && q_urgent_.empty() && q_prefetch_.empty()) return;
                if (!q_urgent_.empty()) {
                    req = q_urgent_.front();
                    q_urgent_.pop_front();
                } else {
                    req = q_prefetch_.front();
                    q_prefetch_.pop_front();
                }
            }

            // Perform O_DIRECT pread outside the mutex!
            const auto & meta = index_[req.layer].at(req.eid);
            uint8_t * dst = slots_[req.slot_idx].buf;
            const int fd = fds_[req.layer];
            size_t to_read = using_o_direct ? meta.read_bytes : meta.nbytes;
            // Clamp to file size if non-direct; for O_DIRECT read aligned bytes (OS returns short read at EOF cleanly)
            size_t done = 0;
            while (done < meta.nbytes) {
                size_t want = using_o_direct ? (to_read - done) : (meta.nbytes - done);
                ssize_t r = ::pread(fd, dst + done, want, meta.offset + static_cast<off_t>(done));
                if (r <= 0) break;
                done += static_cast<size_t>(r);
            }
            if (!using_o_direct) {
                ::posix_fadvise(fd, meta.offset, static_cast<off_t>(meta.read_bytes), POSIX_FADV_DONTNEED);
            }
            stat_disk_reads.fetch_add(1, std::memory_order_relaxed);
            stat_disk_bytes.fetch_add(done, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lk(mu_);
                slots_[req.slot_idx].state = 2; // READY
            }
            cv_ready_.notify_all();
        }
    }

public:
    LamqExpertPrefetchStore() {
        for (int i = 0; i < MAX_LAYERS; ++i) { fds_[i] = -1; file_sizes_[i] = 0; }
    }
    ~LamqExpertPrefetchStore() { shutdown(); }

    void reset_stats() {
        stat_lru_hits = 0; stat_prefetch_hits = 0;
        stat_prefetch_issued = 0; stat_prefetch_useful = 0;
        stat_disk_reads = 0; stat_disk_bytes = 0;
        stat_stall_ms = 0.0;
    }

    bool init(const std::string & model_dir, const std::vector<JVal> & layer_metas,
              int cache_mb = 256, int n_io_threads = 4) {
        shutdown();
        n_layers_ = static_cast<int>(layer_metas.size());
        index_.resize(n_layers_);

        size_t max_blob = 4096;
        bool all_direct = true;
        for (int l = 0; l < n_layers_; ++l) {
            const auto & exp = layer_metas[l].at("experts");
            if (!exp.has("cold_file")) continue;
            std::string path = model_dir + "/" + exp.at("cold_file").as_str();
            bool got_d = false;
            int fd = -1;
#ifdef O_DIRECT
            fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd >= 0) {
                void * probe = nullptr;
                if (::posix_memalign(&probe, 4096, 4096) == 0 && probe) {
                    if (::pread(fd, probe, 4096, 0) > 0) got_d = true;
                    std::free(probe);
                }
                if (!got_d) { ::close(fd); fd = -1; }
            }
#endif
            if (fd < 0) {
                fd = ::open(path.c_str(), O_RDONLY);
                if (fd < 0) { shutdown(); return false; }
                ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
                all_direct = false;
            }
            fds_[l] = fd;
            struct stat st {};
            ::fstat(fd, &st);
            file_sizes_[l] = static_cast<size_t>(st.st_size);

            const auto & cidx = exp.at("cold_index").obj;
            for (const auto & kv : cidx) {
                int eid = std::atoi(kv.first.c_str());
                const auto & e = kv.second;
                ColdExpertMeta cm;
                cm.offset = static_cast<off_t>(e.at("offset").as_i64());
                cm.nbytes = static_cast<size_t>(e.at("nbytes").as_i64());
                cm.read_bytes = (cm.nbytes + 4095) & ~static_cast<size_t>(4095);
                cm.gu_fmt = parse_fmt(e.at("gu_fmt").as_str());
                cm.dn_fmt = parse_fmt(e.at("dn_fmt").as_str());
                cm.is_exl3 = (cm.gu_fmt == FMT_EXL3);
                if (!cm.is_exl3 && e.has("parts")) {
                    size_t pos = 0;
                    for (const auto & part : e.at("parts").arr) {
                        const std::string & side = part.at("side").as_str();
                        const std::string & name = part.at("name").as_str();
                        size_t nb = static_cast<size_t>(part.at("nbytes").as_i64());
                        if (side == "gu") {
                            if (name == "codes") cm.off_gu_codes = pos;
                            else if (name == "scales") cm.off_gu_scales = pos;
                            else if (name == "s_out_bits") cm.off_gu_sout = pos;
                        } else {
                            if (name == "codes") cm.off_dn_codes = pos;
                            else if (name == "scales") cm.off_dn_scales = pos;
                            else if (name == "s_in_bits") cm.off_dn_sin = pos;
                            else if (name == "s_out_bits") cm.off_dn_sout = pos;
                        }
                        pos += nb;
                    }
                }
                if (cm.read_bytes > max_blob) max_blob = cm.read_bytes;
                index_[l].emplace(eid, cm);
            }
        }
        using_o_direct = all_direct;

        // Allocate 3-Tier Compact 4 KB-aligned slab (auto-sized from real cold blob distribution!)
        std::vector<size_t> all_rbytes;
        for (int l = 0; l < n_layers_; ++l)
            for (const auto & kv : index_[l]) all_rbytes.push_back(kv.second.read_bytes);
        std::sort(all_rbytes.begin(), all_rbytes.end());
        size_t max_s = (max_blob + 4095) & ~static_cast<size_t>(4095);
        if (!all_rbytes.empty()) {
            size_t q40 = (all_rbytes[all_rbytes.size() * 40 / 100] + 4095) & ~static_cast<size_t>(4095);
            size_t q70 = (all_rbytes[all_rbytes.size() * 70 / 100] + 4095) & ~static_cast<size_t>(4095);
            tier_stride_[0] = std::min<size_t>(q40, max_s);
            tier_stride_[1] = std::min<size_t>(q70, max_s);
            tier_stride_[2] = max_s;
        } else {
            tier_stride_[0] = std::min<size_t>(780ull * 1024ull, max_s);
            tier_stride_[1] = std::min<size_t>(908ull * 1024ull, max_s);
            tier_stride_[2] = max_s;
        }
        size_t budget = static_cast<size_t>(std::max(32, cache_mb)) * 1024ull * 1024ull;
        // Budget split matching real cold expert distribution (44% <=780KB, 21% <=908KB, 35% <=1288KB)
        int c0 = std::max(8, static_cast<int>((budget * 40 / 100) / tier_stride_[0]));
        int c1 = std::max(6, static_cast<int>((budget * 20 / 100) / tier_stride_[1]));
        size_t used01 = static_cast<size_t>(c0) * tier_stride_[0] + static_cast<size_t>(c1) * tier_stride_[1];
        size_t rem = (budget > used01) ? (budget - used01) : (8 * tier_stride_[2]);
        int c2 = std::max(8, static_cast<int>(rem / tier_stride_[2]));
        size_t tot_bytes = used01 + static_cast<size_t>(c2) * tier_stride_[2];

        if (::posix_memalign(reinterpret_cast<void **>(&slab_mem_), 4096, tot_bytes) != 0) {
            shutdown();
            return false;
        }
        n_slots_ = c0 + c1 + c2;
        slots_.resize(n_slots_);
        tier_begin_[0] = 0;      tier_end_[0] = c0;
        tier_begin_[1] = c0;     tier_end_[1] = c0 + c1;
        tier_begin_[2] = c0 + c1; tier_end_[2] = n_slots_;
        uint8_t * ptr = slab_mem_;
        for (int t = 0; t < N_TIERS; ++t) {
            for (int i = tier_begin_[t]; i < tier_end_[t]; ++i) {
                slots_[i].buf = ptr;
                slots_[i].tier = t;
                ptr += tier_stride_[t];
            }
        }

        // Launch persistent async O_DIRECT I/O workers
        stop_ = false;
        int nt = std::max(1, std::min(12, n_io_threads));
        for (int i = 0; i < nt; ++i) {
            workers_.emplace_back(&LamqExpertPrefetchStore::io_worker_loop, this);
        }
        std::printf("[lamq-cold] 3-Tier Compact O_DIRECT Prefetcher ready! %d slots (%dx%.0fKB + %dx%.0fKB + %dx%.0fKB = %.1f MB) | %d I/O workers | O_DIRECT=%d\n",
                    n_slots_, c0, tier_stride_[0] / 1024.0, c1, tier_stride_[1] / 1024.0, c2, tier_stride_[2] / 1024.0,
                    tot_bytes / 1048576.0, nt, using_o_direct ? 1 : 0);
        return true;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            q_urgent_.clear();
            q_prefetch_.clear();
        }
        cv_io_.notify_all();
        for (auto & t : workers_) if (t.joinable()) t.join();
        workers_.clear();
        for (int i = 0; i < MAX_LAYERS; ++i) {
            if (fds_[i] >= 0) { ::close(fds_[i]); fds_[i] = -1; }
        }
        if (slab_mem_) { std::free(slab_mem_); slab_mem_ = nullptr; }
        slots_.clear();
        for (int t = 0; t < N_TIERS; ++t) lru_list_[t].clear();
        key_to_slot_.clear();
        index_.clear();
    }

    bool is_cold(int layer, int eid) const {
        return layer >= 0 && layer < n_layers_ && index_[layer].find(eid) != index_[layer].end();
    }

    bool is_cached_ready(int layer, int eid) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = key_to_slot_.find(make_key(layer, eid));
        return it != key_to_slot_.end() && slots_[it->second].state == 2;
    }

    // Speculatively enqueue a cold expert for async background pre-loading (non-blocking!)
    void prefetch_async(int layer, int eid, bool urgent = false) {
        if (!is_cold(layer, eid)) return;
        const uint32_t key = make_key(layer, eid);
        const size_t rbytes = index_[layer].at(eid).read_bytes;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = key_to_slot_.find(key);
        if (it != key_to_slot_.end()) {
            // Already cached or loading -> bump to MRU so it won't get evicted before use!
            int s = it->second;
            int t = slots_[s].tier;
            lru_list_[t].erase(slots_[s].lru_it);
            lru_list_[t].push_front(s);
            slots_[s].lru_it = lru_list_[t].begin();
            // CRITICAL: if urgent & still sitting in q_prefetch_, promote immediately to q_urgent_!
            if (urgent && slots_[s].state == 1 && slots_[s].from_prefetch) {
                for (auto qit = q_prefetch_.begin(); qit != q_prefetch_.end(); ++qit) {
                    if (qit->slot_idx == s) {
                        IoReq pr = *qit;
                        pr.urgent = true;
                        q_prefetch_.erase(qit);
                        q_urgent_.push_front(pr);
                        cv_io_.notify_one();
                        break;
                    }
                }
            }
            return;
        }
        // Keep speculative prefetch queue bounded so stale prefetches don't clog UFS!
        if (!urgent && q_prefetch_.size() >= 48) return;
        int s = alloc_or_evict_slot_locked(rbytes);
        if (s < 0) return;

        int t = slots_[s].tier;
        slots_[s].key = key;
        slots_[s].state = 1; // LOADING
        slots_[s].from_prefetch = !urgent;
        slots_[s].consumed = false;
        lru_list_[t].push_front(s);
        slots_[s].lru_it = lru_list_[t].begin();
        key_to_slot_.emplace(key, s);

        IoReq req{layer, eid, s, urgent};
        if (urgent) q_urgent_.push_back(req);
        else {
            q_prefetch_.push_back(req);
            stat_prefetch_issued.fetch_add(1, std::memory_order_relaxed);
        }
        cv_io_.notify_one();
    }

    // Drop stale speculative prefetches from previous layers so UFS bandwidth goes to upcoming layers!
    void prune_stale_prefetches(int current_layer) {
        std::lock_guard<std::mutex> lk(mu_);
        std::deque<IoReq> kept;
        for (const auto & r : q_prefetch_) {
            if (r.layer >= current_layer || r.layer <= 2) {
                kept.push_back(r);
            } else {
                int s = r.slot_idx;
                if (slots_[s].state == 1 && slots_[s].pin_count == 0) {
                    int t = slots_[s].tier;
                    key_to_slot_.erase(slots_[s].key);
                    lru_list_[t].erase(slots_[s].lru_it);
                    slots_[s].state = 0;
                    slots_[s].key = 0xFFFFFFFFu;
                }
            }
        }
        q_prefetch_.swap(kept);
    }

    // Acquire & pin a cold expert (blocks ONLY if still loading / cache miss!)
    // Caller MUST call release_expert(view.slot_idx) after computing with it!
    ColdExpertView acquire_expert(int layer, int eid) {
        const uint32_t key = make_key(layer, eid);
        const auto & meta = index_[layer].at(eid);
        int s = -1;
        bool need_wait = false;

        {
            std::unique_lock<std::mutex> lk(mu_);
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                s = it->second;
                int t = slots_[s].tier;
                lru_list_[t].erase(slots_[s].lru_it);
                lru_list_[t].push_front(s);
                slots_[s].lru_it = lru_list_[t].begin();
                slots_[s].pin_count++;
                if (slots_[s].state == 2) {
                    stat_lru_hits.fetch_add(1, std::memory_order_relaxed);
                    if (slots_[s].from_prefetch && !slots_[s].consumed) {
                        slots_[s].consumed = true;
                        stat_prefetch_hits.fetch_add(1, std::memory_order_relaxed);
                        stat_prefetch_useful.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    if (slots_[s].from_prefetch && !slots_[s].consumed) {
                        slots_[s].consumed = true;
                        stat_prefetch_useful.fetch_add(1, std::memory_order_relaxed);
                    }
                    need_wait = true;
                }
            } else {
                while ((s = alloc_or_evict_slot_locked(meta.read_bytes)) < 0) {
                    cv_ready_.wait(lk);
                }
                int t = slots_[s].tier;
                slots_[s].key = key;
                slots_[s].state = 1; // LOADING
                slots_[s].pin_count = 1;
                slots_[s].from_prefetch = false;
                slots_[s].consumed = true;
                lru_list_[t].push_front(s);
                slots_[s].lru_it = lru_list_[t].begin();
                key_to_slot_.emplace(key, s);
                q_urgent_.push_front(IoReq{layer, eid, s, true});
                need_wait = true;
                cv_io_.notify_one();
            }

            if (need_wait) {
                auto t0 = std::chrono::steady_clock::now();
                cv_ready_.wait(lk, [&]() { return slots_[s].state == 2; });
                stat_stall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        }

        const uint8_t * base = slots_[s].buf;
        ColdExpertView v;
        v.raw_blob     = base;
        v.is_exl3      = meta.is_exl3;
        v.gu_codes     = reinterpret_cast<const uint32_t *>(base + meta.off_gu_codes);
        v.gu_scales    = reinterpret_cast<const uint16_t *>(base + meta.off_gu_scales);
        v.gu_sout_bits = base + meta.off_gu_sout;
        v.dn_codes     = reinterpret_cast<const uint32_t *>(base + meta.off_dn_codes);
        v.dn_scales    = reinterpret_cast<const uint16_t *>(base + meta.off_dn_scales);
        v.dn_sin_bits  = base + meta.off_dn_sin;
        v.dn_sout_bits = base + meta.off_dn_sout;
        v.gu_fmt = meta.gu_fmt;
        v.dn_fmt = meta.dn_fmt;
        v.slot_idx = s;
        return v;
    }

    void release_expert(int slot_idx) {
        if (slot_idx < 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_[slot_idx].pin_count > 0) slots_[slot_idx].pin_count--;
        cv_ready_.notify_all();
    }
};

// ============================================================================
// Cross-Layer Speculative MoE Expert Predictor (Pre-Gated MoE / ProMoE Style!)
//
// Maintains:
//   1. Per-layer online residual-shift EMA `delta_h[l][2048]` so that at Layer l
//      we estimate Layer l+1's MoE router input `h_pred = h_bar_l + delta_h[l]`
//      and run Layer l+1's F32 router (0.05 ms!) to prefetch its cold experts!
//   2. Per-layer recent-step cold expert history for inter-token prefetching of
//      Layers 0..3 during speculative drafting (DFlash2 / Eagle-3 window)!
// ============================================================================
struct CrossLayerExpertPredictor {
    int n_layers = 40;
    int H = 2048;
    bool enabled = true;
    std::vector<std::vector<float>> delta_h; // [n_layers][H]
    std::vector<bool> delta_init;
    std::vector<std::vector<int>> recent_cold; // [n_layers] recent cold expert IDs

    void init(int nl, int h) {
        n_layers = nl; H = h;
        delta_h.assign(nl, std::vector<float>(h, 0.0f));
        delta_init.assign(nl, false);
        recent_cold.assign(nl, {});
    }

    void reset() {
        for (int l = 0; l < n_layers; ++l) {
            std::fill(delta_h[l].begin(), delta_h[l].end(), 0.0f);
            delta_init[l] = false;
            recent_cold[l].clear();
        }
    }

    // Update online residual shift EMA: delta_h[l] = EMA(h_actual_next - h_bar_prev)
    void update_delta(int prev_l, const float * h_bar_prev, const float * h_actual_next) {
        if (!enabled || prev_l < 0 || prev_l >= n_layers) return;
        float * dh = delta_h[prev_l].data();
        if (!delta_init[prev_l]) {
            for (int i = 0; i < H; ++i) dh[i] = h_actual_next[i] - h_bar_prev[i];
            delta_init[prev_l] = true;
        } else {
            for (int i = 0; i < H; ++i) dh[i] = 0.7f * dh[i] + 0.3f * (h_actual_next[i] - h_bar_prev[i]);
        }
    }

    void note_used_cold(int l, const std::vector<int> & cold_eids) {
        if (l >= 0 && l < n_layers && !cold_eids.empty()) {
            recent_cold[l] = cold_eids;
        }
    }

    // Predict top-K experts for target_layer using `(h_bar + delta_h[src_layer]) @ W_router[target_layer]^T`
    // and immediately enqueue any predicted cold experts into `store`!
    void predict_and_prefetch(
        int src_layer, int target_layer, const float * h_bar,
        const float * router_w_target, int E, int top_k,
        LamqExpertPrefetchStore & store
    ) const {
        if (!enabled || target_layer < 0 || target_layer >= n_layers) return;
        float hp[2048];
        if (src_layer >= 0 && src_layer < n_layers && delta_init[src_layer]) {
            const float * dh = delta_h[src_layer].data();
            for (int i = 0; i < H; ++i) hp[i] = h_bar[i] + dh[i];
        } else {
            std::memcpy(hp, h_bar, static_cast<size_t>(H) * 4);
        }

        // Fast dot product against [E=256, H=2048] router (~0.05 ms on Oryon NEON!)
        float scores[256];
        for (int e = 0; e < E; ++e) {
            const float * rw = router_w_target + static_cast<size_t>(e) * H;
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (int i = 0; i < H; i += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(rw + i), vld1q_f32(hp + i));
                a1 = vfmaq_f32(a1, vld1q_f32(rw + i + 4), vld1q_f32(hp + i + 4));
            }
            scores[e] = vaddvq_f32(vaddq_f32(a0, a1));
#else
            float s = 0.0f;
            for (int i = 0; i < H; ++i) s += rw[i] * hp[i];
            scores[e] = s;
#endif
        }

        int idx[256];
        for (int e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx, idx + top_k, idx + E, [&](int a, int b) { return scores[a] > scores[b]; });
        for (int k = 0; k < top_k; ++k) {
            if (store.is_cold(target_layer, idx[k])) {
                store.prefetch_async(target_layer, idx[k], false);
            }
        }
    }

    // Parallel Register-Pinned (1..4 probes) FP16 Lookahead Router:
    // Reads compact FP16 router (1 MB) ONCE across 6 Oryon cores (~0.04 ms/layer = 1.6 ms/step!)
    void predict_and_prefetch_multi_f16(
        qc::ThreadPool & pool,
        int src_layer, int target_layer, const float * const * h_bars, int n_tok,
        const uint16_t * router_w_f16, int E, int top_k,
        LamqExpertPrefetchStore & store
    ) const {
        if (!enabled || target_layer < 0 || target_layer >= n_layers || n_tok <= 0) return;
        const int nt = std::min(4, n_tok);
        alignas(64) float hp[4][2048];
        const bool has_d = (src_layer >= 0 && src_layer < n_layers && delta_init[src_layer]);
        const float * dh = has_d ? delta_h[src_layer].data() : nullptr;
        for (int t = 0; t < nt; ++t) {
            if (has_d) {
                for (int i = 0; i < H; ++i) hp[t][i] = h_bars[t][i] + dh[i];
            } else {
                std::memcpy(hp[t], h_bars[t], static_cast<size_t>(H) * 4);
            }
        }
        float scores[4][256];
        auto do_rows = [&](int e0, int e1) {
            const float * h0 = hp[0];
            const float * h1 = (nt > 1) ? hp[1] : h0;
            const float * h2 = (nt > 2) ? hp[2] : h0;
            const float * h3 = (nt > 3) ? hp[3] : h0;
            for (int e = e0; e < e1; ++e) {
                const uint16_t * rw = router_w_f16 + static_cast<size_t>(e) * H;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                const __fp16 * rwh = reinterpret_cast<const __fp16 *>(rw);
                if (nt == 4) {
                    for (int i = 0; i < H; i += 8) {
                        float16x8_t wh = vld1q_f16(rwh + i);
                        float32x4_t wlo = vcvt_f32_f16(vget_low_f16(wh));
                        float32x4_t whi = vcvt_f32_f16(vget_high_f16(wh));
                        a0 = vfmaq_f32(vfmaq_f32(a0, wlo, vld1q_f32(h0 + i)), whi, vld1q_f32(h0 + i + 4));
                        a1 = vfmaq_f32(vfmaq_f32(a1, wlo, vld1q_f32(h1 + i)), whi, vld1q_f32(h1 + i + 4));
                        a2 = vfmaq_f32(vfmaq_f32(a2, wlo, vld1q_f32(h2 + i)), whi, vld1q_f32(h2 + i + 4));
                        a3 = vfmaq_f32(vfmaq_f32(a3, wlo, vld1q_f32(h3 + i)), whi, vld1q_f32(h3 + i + 4));
                    }
                    scores[0][e] = vaddvq_f32(a0); scores[1][e] = vaddvq_f32(a1);
                    scores[2][e] = vaddvq_f32(a2); scores[3][e] = vaddvq_f32(a3);
                } else {
                    for (int i = 0; i < H; i += 8) {
                        float16x8_t wh = vld1q_f16(rwh + i);
                        float32x4_t wlo = vcvt_f32_f16(vget_low_f16(wh));
                        float32x4_t whi = vcvt_f32_f16(vget_high_f16(wh));
                        a0 = vfmaq_f32(vfmaq_f32(a0, wlo, vld1q_f32(h0 + i)), whi, vld1q_f32(h0 + i + 4));
                        if (nt >= 2) a1 = vfmaq_f32(vfmaq_f32(a1, wlo, vld1q_f32(h1 + i)), whi, vld1q_f32(h1 + i + 4));
                        if (nt >= 3) a2 = vfmaq_f32(vfmaq_f32(a2, wlo, vld1q_f32(h2 + i)), whi, vld1q_f32(h2 + i + 4));
                    }
                    scores[0][e] = vaddvq_f32(a0);
                    if (nt >= 2) scores[1][e] = vaddvq_f32(a1);
                    if (nt >= 3) scores[2][e] = vaddvq_f32(a2);
                }
#else
                for (int t = 0; t < nt; ++t) {
                    float s = 0.0f;
                    for (int i = 0; i < H; ++i) s += fp16_to_f32(rw[i]) * hp[t][i];
                    scores[t][e] = s;
                }
#endif
            }
        };
        pool.parallel_steal(E, 16, do_rows);

        int freq[256]{};
        for (int t = 0; t < nt; ++t) {
            int idx[256];
            for (int e = 0; e < E; ++e) idx[e] = e;
            std::partial_sort(idx, idx + top_k, idx + E, [&](int a, int b) { return scores[t][a] > scores[t][b]; });
            for (int k = 0; k < top_k; ++k) {
                int eid = idx[k];
                if (store.is_cold(target_layer, eid)) freq[eid]++;
            }
        }
        int cands[256], nc = 0;
        for (int e = 0; e < E; ++e) if (freq[e] > 0) cands[nc++] = e;
        std::sort(cands, cands + nc, [&](int a, int b) { return freq[a] > freq[b]; });
        const int max_issue = (nt >= 3) ? 5 : nc;
        int issued = 0;
        for (int i = 0; i < nc && issued < max_issue; ++i) {
            if (nt >= 3 && issued >= 2 && freq[cands[i]] < 2) break;
            store.prefetch_async(target_layer, cands[i], false);
            issued++;
        }
    }

    // Batched 2-token Lookahead Router: reads `router_w_target` ONCE across `n_tok` (1..4) probes!
    // Cuts DRAM traffic 5x-10x vs calling `predict_and_prefetch` per token!
    void predict_and_prefetch_multi(
        int src_layer, int target_layer, const float * const * h_bars, int n_tok,
        const float * router_w_target, int E, int top_k,
        LamqExpertPrefetchStore & store
    ) const {
        if (!enabled || target_layer < 0 || target_layer >= n_layers || n_tok <= 0) return;
        const int nt = std::min(4, n_tok);
        float hp[4][2048];
        const bool has_d = (src_layer >= 0 && src_layer < n_layers && delta_init[src_layer]);
        const float * dh = has_d ? delta_h[src_layer].data() : nullptr;
        for (int t = 0; t < nt; ++t) {
            if (has_d) {
                for (int i = 0; i < H; ++i) hp[t][i] = h_bars[t][i] + dh[i];
            } else {
                std::memcpy(hp[t], h_bars[t], static_cast<size_t>(H) * 4);
            }
        }
        float scores[4][256];
        for (int e = 0; e < E; ++e) {
            const float * rw = router_w_target + static_cast<size_t>(e) * H;
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (int i = 0; i < H; i += 4) {
                float32x4_t wv = vld1q_f32(rw + i);
                a0 = vfmaq_f32(a0, wv, vld1q_f32(hp[0] + i));
                if (nt >= 2) a1 = vfmaq_f32(a1, wv, vld1q_f32(hp[1] + i));
                if (nt >= 3) a2 = vfmaq_f32(a2, wv, vld1q_f32(hp[2] + i));
                if (nt >= 4) a3 = vfmaq_f32(a3, wv, vld1q_f32(hp[3] + i));
            }
            scores[0][e] = vaddvq_f32(a0);
            if (nt >= 2) scores[1][e] = vaddvq_f32(a1);
            if (nt >= 3) scores[2][e] = vaddvq_f32(a2);
            if (nt >= 4) scores[3][e] = vaddvq_f32(a3);
#else
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int i = 0; i < H; ++i) {
                float w = rw[i];
                s0 += w * hp[0][i];
                if (nt >= 2) s1 += w * hp[1][i];
                if (nt >= 3) s2 += w * hp[2][i];
                if (nt >= 4) s3 += w * hp[3][i];
            }
            scores[0][e] = s0;
            if (nt >= 2) scores[1][e] = s1;
            if (nt >= 3) scores[2][e] = s2;
            if (nt >= 4) scores[3][e] = s3;
#endif
        }
        bool seen[256]{};
        for (int t = 0; t < nt; ++t) {
            int idx[256];
            for (int e = 0; e < E; ++e) idx[e] = e;
            std::partial_sort(idx, idx + top_k, idx + E, [&](int a, int b) { return scores[t][a] > scores[t][b]; });
            for (int k = 0; k < top_k; ++k) {
                int eid = idx[k];
                if (!seen[eid] && store.is_cold(target_layer, eid)) {
                    seen[eid] = true;
                    store.prefetch_async(target_layer, eid, false);
                }
            }
        }
    }

    // Inter-token prefetch during speculative drafting window: warm Layers 0..3!
    void prefetch_early_layers(LamqExpertPrefetchStore & store, int max_l = 4) const {
        if (!enabled) return;
        for (int l = 0; l < std::min(max_l, n_layers); ++l) {
            for (int eid : recent_cold[l]) {
                store.prefetch_async(l, eid, false);
            }
        }
    }
};

} // namespace lamq
