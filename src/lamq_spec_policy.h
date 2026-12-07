#pragma once
// ============================================================================
// Basalt-style Cost-Aware Online-Calibrated Speculative Draft Policy
//
// Adapts Basalt's `src/spec/draft_policy.cpp` to mobile UFS-offloaded MoE:
//   1. 8-bin Bayesian online calibration of DFlash2 confidence `chance_rate(p)`
//   2. Online per-window-size verify cost model `cost_ms(B)` (auto-adapts to
//      4 GB steep UFS-miss slope vs 6 GB/8 GB resident-RAM flat slope!)
//   3. Unified 3-way E[tokens]/ms arbitration across:
//        - Single-Chain DFlash2 (B = 2..8)
//        - 2-Branch Tree DFlash2 (B = 3..8, root splits into top-1 & top-2!)
//        - Suffix Lookup (4 match-length buckets, B = 2..16)
// ============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

struct LamqDraftPolicy {
    static constexpr int kMaxT = 16;       // max verify batch size B = 1 + n_draft
    static constexpr int kBuckets = 4;     // Suffix match-length buckets
    static constexpr int kChanceBins = 9;  // 8 edges -> 9 bins

    static constexpr float kChanceEdge[kChanceBins - 1] = {
        0.30f, 0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 0.98f, 0.995f
    };
    static constexpr double kPriorQ[kBuckets] = { 0.72, 0.86, 0.92, 0.96 };
    static constexpr double kPriorN = 4.0;
    static constexpr double kChancePriorN = 8.0;
    static constexpr double kChanceDecay = 0.98;
    static constexpr double kLookupDecay = 0.97;
    static constexpr double kScaleAlpha = 0.20;
    static constexpr double kCostAlpha = 0.12;
    static constexpr double kBasePrior = 3.0;
    static constexpr long   kStale = 64;

    enum class Mode : int { Plain = 0, Df2Chain = 1, Df2Tree = 2, Lookup = 3 };

    struct Decision {
        Mode mode = Mode::Plain;
        int  n_a = 0;         // main chain drafts (or lookup drafts)
        int  n_b = 0;         // alt branch drafts (only for Df2Tree)
        double exp_tok = 1.0;
        double est_rate = 0.0;
    };

    int max_t_ = 16;
    bool enable_tree_ = true;
    double shape_[kMaxT + 1]{};
    double base_[kMaxT + 1]{};
    double base_n_[kMaxT + 1]{};
    long   seen_[kMaxT + 1]{};
    double scale_ = 0.0;
    double draft_ms_ema_ = 12.0; // DFlash2 B=8 forward overhead (~10-15 ms on Oryon)
    long   round_ = 0;

    // 8-bin confidence calibration
    double c_ok_[kChanceBins]{};
    double c_n_[kChanceBins]{};
    double b0_ok_ = 0.0, b0_n_ = 0.0; // dedicated Branch-B root calibration (p2 overestimates full-vocab prob)

    // 4-bucket suffix lookup stats
    double lk_ok_[kBuckets]{};
    double lk_bad_[kBuckets]{};

    // Telemetry
    int stat_chain_picks = 0, stat_tree_picks = 0, stat_tree_b_wins = 0, stat_lookup_picks = 0;

    explicit LamqDraftPolicy(int cold_cache_mb = 416, bool enable_tree = true, int max_t = 16)
        : max_t_(std::clamp(max_t, 2, kMaxT)), enable_tree_(enable_tree) {
        // Estimate off-RAM slope: 4 GB (416 MB cache) has steeper UFS miss growth (~0.26/tok),
        // 6 GB+ (>=1800 MB cache) stays mostly in RAM (~0.15/tok).
        const double w_ufs = std::clamp((1800.0 - static_cast<double>(cold_cache_mb)) / 1400.0, 0.0, 1.0);
        const double slope = 0.15 * (1.0 - w_ufs) + 0.26 * w_ufs;
        shape_[0] = 0.0;
        shape_[1] = 1.0;
        for (int t = 2; t <= kMaxT; ++t) {
            // Slight diminishing slope at larger B due to expert sharing across tokens
            shape_[t] = 1.0 + slope * std::pow(static_cast<double>(t - 1), 0.90);
        }
        reset();
    }

    void reset() {
        for (int t = 0; t <= kMaxT; ++t) { base_[t] = shape_[t]; base_n_[t] = 0.0; seen_[t] = -1000; }
        scale_ = 0.0;
        round_ = 0;
        for (int b = 0; b < kChanceBins; ++b) { c_ok_[b] = 0.0; c_n_[b] = 0.0; }
        b0_ok_ = 0.0; b0_n_ = 0.0;
        for (int b = 0; b < kBuckets; ++b) { lk_ok_[b] = 0.0; lk_bad_[b] = 0.0; }
        stat_chain_picks = stat_tree_picks = stat_tree_b_wins = stat_lookup_picks = 0;
    }

    static inline int bucket(int match) { return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3; }

    static inline int chance_bin(float p) {
        int b = 0;
        while (b < kChanceBins - 1 && p >= kChanceEdge[b]) ++b;
        return b;
    }

    inline double chance_rate(float p) const {
        const int b = chance_bin(p);
        const double c = std::clamp(static_cast<double>(p), 0.01, 0.995);
        return (c_ok_[b] + kChancePriorN * c) / (c_n_[b] + kChancePriorN);
    }

    inline double lookup_rate(int match) const {
        const int b = bucket(match);
        return (lk_ok_[b] + kPriorN * kPriorQ[b]) / (lk_ok_[b] + lk_bad_[b] + kPriorN);
    }

    inline bool recent(int t) const { return base_n_[t] > 0.0 && (round_ - seen_[t]) <= kStale; }

    double base_from(int t, bool lately) const {
        int lo = 0, hi = 0, below = 0;
        for (int u = 1; u <= kMaxT; ++u) {
            if (u == t || base_n_[u] <= 0.0 || (lately && !recent(u))) continue;
            if (u < t) { below = lo; lo = u; }
            else if (hi == 0) hi = u;
        }
        if (lo > 0 && hi > 0) return base_[lo] + (base_[hi] - base_[lo]) * static_cast<double>(t - lo) / static_cast<double>(hi - lo);
        if (lo > 0 && below > 0) return base_[lo] + std::max(0.0, (base_[lo] - base_[below]) / static_cast<double>(lo - below)) * static_cast<double>(t - lo);
        if (lo > 0) return base_[lo] * shape_[t] / shape_[lo];
        if (hi > 0) return base_[hi] * shape_[t] / shape_[hi];
        return -1.0;
    }

    double base(int t) const {
        if (recent(t)) return base_[t];
        for (bool lately : { true, false }) {
            double b = base_from(t, lately);
            if (b > 0.0) return b;
        }
        return shape_[t];
    }

    double cost_ms(int t) const {
        t = std::clamp(t, 1, kMaxT);
        return (scale_ > 0.0 ? scale_ : 100.0) * base(t);
    }

    double expected_branch(const float * probs, int k) const {
        double e = 0.0, run = 1.0;
        for (int i = 0; i < k; ++i) {
            run *= chance_rate(probs[i]);
            e += run;
        }
        return e;
    }

    // Choose optimal verify plan: Single-Chain DFlash2 vs 2-Branch Tree DFlash2 vs Suffix Lookup!
    Decision choose(
        const float * probs_a, int max_a,
        const float * probs_b, int max_b,
        int lookup_k, int lookup_match,
        int max_df2_B = 8
    ) const {
        Decision best;
        best.mode = Mode::Plain;
        best.exp_tok = 1.0;
        best.est_rate = 1.0 / cost_ms(1);

        const double df2_oh = (scale_ > 0.0) ? draft_ms_ema_ : 0.0;

        // 1. Evaluate all Single-Chain DFlash2 lengths ka = 1..max_a
        Decision best_chain = best;
        const int a_lim = std::min(max_a, std::min(max_df2_B - 1, max_t_ - 1));
        for (int ka = 1; ka <= a_lim; ++ka) {
            const double e = 1.0 + expected_branch(probs_a, ka);
            const double rate = e / (cost_ms(1 + ka) + df2_oh);
            if (rate > best_chain.est_rate) {
                best_chain = Decision{ Mode::Df2Chain, ka, 0, e, rate };
            }
        }
        best = best_chain;

        // 2. Evaluate 2-Branch Tree DFlash2 (ka main + kb alt <= max_df2_B - 1)
        if (enable_tree_ && probs_b && max_b > 0 && a_lim >= 1) {
            Decision best_tree;
            best_tree.est_rate = 0.0;
            // Calibrated Branch-B root discount (p2 from Top-16 softmax slightly overestimates true alt win rate)
            const double b0_scale = (b0_ok_ + 6.0 * 0.72) / (b0_n_ + 6.0);
            const int b_lim = std::min(max_b, max_df2_B - 2);
            for (int kb = 1; kb <= b_lim; ++kb) {
                const double eb = b0_scale * expected_branch(probs_b, kb);
                const int ka_max = std::min(a_lim, max_df2_B - 1 - kb);
                for (int ka = 1; ka <= ka_max; ++ka) {
                    const double e = 1.0 + expected_branch(probs_a, ka) + eb;
                    const double rate = e / (cost_ms(1 + ka + kb) + df2_oh);
                    if (rate > best_tree.est_rate) {
                        best_tree = Decision{ Mode::Df2Tree, ka, kb, e, rate };
                    }
                }
            }
            // Require a 4% net throughput margin before spending extra cold-expert MoE verify slots on Branch B
            if (best_tree.est_rate > best.est_rate * 1.04) {
                best = best_tree;
            }
        }

        // 3. Evaluate Suffix Lookup (0 draft overhead!)
        if (lookup_k > 0) {
            const double q = lookup_rate(lookup_match);
            const int lk_lim = std::min(lookup_k, max_t_ - 1);
            double e = 1.0, qi = 1.0;
            Decision best_lk;
            best_lk.est_rate = 0.0;
            for (int k = 1; k <= lk_lim; ++k) {
                qi *= q;
                e += qi;
                const double rate = e / cost_ms(1 + k);
                if (rate > best_lk.est_rate) {
                    best_lk = Decision{ Mode::Lookup, k, 0, e, rate };
                }
            }
            if (best_lk.est_rate > best.est_rate * 1.02) {
                best = best_lk;
            }
        }
        return best;
    }

    void observe_cost(int B, double verify_ms, double draft_ms = 0.0) {
        B = std::clamp(B, 1, kMaxT);
        ++round_;
        if (draft_ms > 0.0) draft_ms_ema_ = 0.85 * draft_ms_ema_ + 0.15 * draft_ms;
        if (verify_ms > 0.0) {
            if (scale_ <= 0.0) scale_ = verify_ms / shape_[B];
            if (!recent(B)) {
                base_[B] = base(B);
                base_n_[B] = kBasePrior;
            }
            scale_ += kScaleAlpha * (verify_ms / base_[B] - scale_);
            const double w = std::max(kCostAlpha, 1.0 / (base_n_[B] + 1.0));
            base_[B] = (1.0 - w) * base_[B] + w * (verify_ms / scale_);
            base_n_[B] += 1.0;
            seen_[B] = round_;
        }
    }

    void observe_bin(float p, bool ok) {
        const int b = chance_bin(p);
        c_ok_[b] = kChanceDecay * c_ok_[b] + (ok ? 1.0 : 0.0);
        c_n_[b]  = kChanceDecay * c_n_[b]  + 1.0;
    }

    void observe_df2_chain(const float * probs_a, int n_a, int accepted, double verify_ms, double draft_ms) {
        stat_chain_picks++;
        observe_cost(1 + n_a, verify_ms, draft_ms);
        const int seen = std::min(n_a, accepted + 1);
        for (int i = 0; i < seen; ++i) observe_bin(probs_a[i], i < accepted);
    }

    void observe_df2_tree(const float * probs_a, int n_a, const float * probs_b, int n_b,
                          bool won_b, int accepted, double verify_ms, double draft_ms) {
        stat_tree_picks++;
        if (won_b) stat_tree_b_wins++;
        observe_cost(1 + n_a + n_b, verify_ms, draft_ms);
        if (!won_b) {
            // Branch A tested (pos 0..min(n_a, accepted+1)-1); Branch B root did not win
            const int seen_a = std::min(n_a, accepted + 1);
            for (int i = 0; i < seen_a; ++i) observe_bin(probs_a[i], i < accepted);
            if (n_b > 0) {
                b0_ok_ = kChanceDecay * b0_ok_;
                b0_n_  = kChanceDecay * b0_n_ + std::max(0.05, chance_rate(probs_b[0]));
            }
        } else {
            // Branch A pos 0 failed; Branch B accepted `accepted >= 1` tokens!
            if (n_a > 0) observe_bin(probs_a[0], false);
            if (n_b > 0) {
                b0_ok_ = kChanceDecay * b0_ok_ + 1.0;
                b0_n_  = kChanceDecay * b0_n_ + std::max(0.05, chance_rate(probs_b[0]));
            }
            const int seen_b = std::min(n_b, accepted + 1);
            for (int i = 1; i < seen_b; ++i) observe_bin(probs_b[i], i < accepted);
        }
    }

    void observe_lookup(int n_lk, int match, int accepted, double verify_ms) {
        stat_lookup_picks++;
        observe_cost(1 + n_lk, verify_ms, 0.0);
        const int b = bucket(match);
        lk_ok_[b]  = kLookupDecay * lk_ok_[b]  + static_cast<double>(accepted);
        lk_bad_[b] = kLookupDecay * lk_bad_[b] + (accepted < n_lk ? 1.0 : 0.0);
    }
};
