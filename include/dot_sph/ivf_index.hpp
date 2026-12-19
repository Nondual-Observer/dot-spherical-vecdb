// include/dot_sph/ivf_index.hpp
// =============================================================================
// Native C++17 Spherical IVF Engine (`SVDB3IVF`) with:
//   1. Per-Cluster Local Polar-Cone (`Local-APL`, Theorem 3(a)(ii) Unbiased Scale
//      + Zero-Byte 4-Bit & Bridge 09 E8-240 Orthogonal Cancellation).
//   2. Balanced Empty-Split Spherical K-Means + Streaming Auto-Train Buffer (32K).
//   3. Dual-Mode Search Planner:
//        * `nq < 16` or filtered : Query-Major `dot_sph4_i8_4x` (sub-ms 1q latency
//          + automatic `< 2%` selectivity bitset-first scan for 100% filter recall).
//        * `nq >= 16` unfiltered : List-Major CSR Bucketing + `dot_sph4_2v_4q`
//          Zero-Unpack SDOT Micro-GEMM (>30,000 QPS on 1M x 768d DRAM!).
//   4. Thread-safe (`RwMutex`), 64-bit external IDs, `remove_ids` tombstones,
//      zero-copy `mmap` read-only views, and seamless legacy `SVDBIVF2` loader.
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#pragma once

#include "codec.hpp"
#include "core.hpp"
#include "io_mmap.hpp"
#include "paley.hpp"
#include "simd_kernels.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_set>
#include <vector>

namespace dot_sph {

struct IvfCand {
    float score;
    int32_t id;
    int32_t p_idx; // probe slot [0..probe_eff-1] for zero-byte Local-APL / Global-APL E8 cancellation
    int32_t slot;  // in-cluster slot index for O(1) Global-APL `packed4` Gram-Schmidt orthogonalization
};

inline bool is_better_ivf_cand(const IvfCand& a, const IvfCand& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    return a.id < b.id;
}

struct IvfWorstOnTopCmp {
    bool operator()(const IvfCand& a, const IvfCand& b) const noexcept {
        return is_better_ivf_cand(a, b);
    }
};

using IvfQueue = std::priority_queue<IvfCand, std::vector<IvfCand>, IvfWorstOnTopCmp>;

inline void push_ivf_cand(IvfQueue& pq, int32_t top_k, float sc, int32_t id, int32_t p_idx = -1, int32_t slot = -1) {
    if (top_k <= 0 || std::isnan(sc)) return;
    IvfCand c{sc, id, p_idx, slot};
    if (static_cast<int32_t>(pq.size()) < top_k) {
        pq.push(c);
    } else if (is_better_ivf_cand(c, pq.top())) {
        pq.pop();
        pq.push(c);
    }
}

class IvfIndex {
public:
    struct MutableList {
        std::vector<int32_t>  ids;
        std::vector<uint8_t>  packed4;
        std::vector<uint16_t> alpha4;
        std::vector<uint16_t> beta_apl;
        std::vector<uint8_t>  packed1;
        std::vector<uint16_t> alpha1;
    };

    struct ClusterSpan {
        const int32_t*  ids     = nullptr;
        const uint8_t*  packed4 = nullptr;
        const uint16_t* alpha4  = nullptr;
        const uint16_t* beta    = nullptr;
        const uint8_t*  packed1 = nullptr;
        const uint16_t* alpha1  = nullptr;
        int32_t         len     = 0;
    };

    PaleyPlan plan;
    Metric metric = Metric::kCosine;
    uint32_t flags = kFlagUseApl | kFlagLocalApl;
    int32_t nlist = 256;
    int32_t kmeans_iters = 12;
    int32_t auto_train_threshold = 32768;
    float mips_norm_scale = 1.0f;
    int32_t ntotal = 0;
    bool is_readonly_view = false;

    std::vector<float> mu_pole;          // [eff_dim] only if Global-APL (`use_apl() && !use_local_apl()`)
    DualStore<float> centroids_rot;      // [nlist_eff * eff_dim]
    DualStore<uint8_t> e8_codes;         // [ntotal * nb1]
    DualStore<uint16_t> e8_alpha;        // [ntotal]
    DualStore<uint16_t> fp16_all;        // [ntotal * eff_dim]
    DualStore<int64_t> ext_ids;          // [ntotal] optional custom 64-bit IDs
    DualStore<uint64_t> deleted_bits;    // [ceil(ntotal/64)] optional tombstones

    // Flattened CSR representation for `SVDB3IVF` & zero-copy `mmap` views
    bool is_csr_flat = false;
    DualStore<int32_t>  csr_offsets;     // [nlist + 1]
    DualStore<int32_t>  csr_ids;         // [ntotal]
    DualStore<uint8_t>  csr_packed4;     // [ntotal * half]
    DualStore<uint16_t> csr_alpha4;      // [ntotal]
    DualStore<uint16_t> csr_beta_apl;    // [ntotal]
    DualStore<uint8_t>  csr_packed1;     // [ntotal * nb1]
    DualStore<uint16_t> csr_alpha1;      // [ntotal]

    // Dynamic per-cluster buckets during mutable `add_*`
    std::vector<MutableList> lists;

    std::shared_ptr<MmapRegion> mmap_owner;

    IvfIndex() = default;

    bool use_apl() const noexcept       { return (flags & kFlagUseApl)   != 0u; }
    bool use_local_apl() const noexcept { return (flags & kFlagLocalApl) != 0u; }
    bool has_1bit() const noexcept      { return (flags & kFlagHas1Bit)  != 0u; }
    bool has_e8() const noexcept        { return (flags & kFlagHasE8)    != 0u; }
    bool has_fp16() const noexcept      { return (flags & kFlagHasFp16)  != 0u; }
    bool is_trained() const noexcept    { return !centroids_rot.empty(); }
    int32_t total_vectors() const noexcept { return ntotal + staging_count_; }

    int32_t total_vectors_safe() const noexcept { ReadLock lk(rw_mtx_); return ntotal + staging_count_; }
    int32_t nlist_safe() const noexcept         { ReadLock lk(rw_mtx_); return nlist; }
    int32_t raw_dim_safe() const noexcept       { ReadLock lk(rw_mtx_); return plan.raw_dim; }
    int32_t eff_dim_safe() const noexcept       { ReadLock lk(rw_mtx_); return plan.eff_dim; }
    uint32_t flags_safe() const noexcept        { ReadLock lk(rw_mtx_); return flags; }
    uint32_t seed_safe() const noexcept         { ReadLock lk(rw_mtx_); return plan.seed; }
    uint32_t sign_mode_safe() const noexcept    { ReadLock lk(rw_mtx_); return static_cast<uint32_t>(plan.sign_mode); }
    bool is_trained_safe() const noexcept       { ReadLock lk(rw_mtx_); return !centroids_rot.empty(); }
    bool is_readonly_safe() const noexcept      { ReadLock lk(rw_mtx_); return is_readonly_view; }
    bool has_custom_ext_ids_safe() const noexcept {
        ReadLock lk(rw_mtx_);
        return !ext_ids.empty() || !staging_ids_.empty();
    }
    void set_auto_train_threshold_safe(int32_t v) noexcept {
        WriteLock lk(rw_mtx_);
        auto_train_threshold = std::max<int32_t>(64, v);
    }

    Status init(
        int32_t raw_dim,
        int32_t in_nlist = 256,
        Metric m = Metric::kCosine,
        uint32_t fl = kFlagUseApl | kFlagLocalApl,
        uint32_t seed = 20261204u,
        SignMode sm = SignMode::kSplitMix64
    ) {
        WriteLock lk(rw_mtx_);
        if (raw_dim <= 0 || in_nlist <= 0 || in_nlist > kMaxNlist) return Status::kErrInvalidArg;
        clear_unlocked();
        if (!plan.init(raw_dim, seed, sm)) return Status::kErrInvalidArg;
        nlist = in_nlist;
        metric = m;
        flags = fl;
        if (m == Metric::kMips) flags |= kFlagMips;
        else flags &= ~static_cast<uint32_t>(kFlagMips);
        lists.resize(static_cast<size_t>(nlist));
        return Status::kOk;
    }

    Status set_custom_signs(const float* sign_flip_in, const float* seam_signs_in = nullptr) {
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        if (ntotal > 0 || staging_count_ > 0 || is_trained() || !sign_flip_in || plan.eff_dim <= 0) {
            return Status::kErrInvalidArg;
        }
        if (!plan.set_custom_signs(sign_flip_in, seam_signs_in)) return Status::kErrInvalidArg;
        flags |= kFlagCustomSigns;
        return Status::kOk;
    }

    uint64_t ram_bytes() const noexcept {
        ReadLock lk(rw_mtx_);
        uint64_t total = centroids_rot.byte_size()
                       + e8_codes.byte_size() + e8_alpha.byte_size()
                       + fp16_all.byte_size() + ext_ids.byte_size() + deleted_bits.byte_size()
                       + mu_pole.size() * sizeof(float)
                       + staging_raw_.size() * sizeof(float) + staging_ids_.size() * sizeof(int64_t);
        if (is_csr_flat) {
            total += csr_offsets.byte_size() + csr_ids.byte_size()
                   + csr_packed4.byte_size() + csr_alpha4.byte_size() + csr_beta_apl.byte_size()
                   + csr_packed1.byte_size() + csr_alpha1.byte_size();
        } else {
            for (const auto& L : lists) {
                total += L.ids.size() * sizeof(int32_t)
                       + L.packed4.size() * sizeof(uint8_t)
                       + L.alpha4.size() * sizeof(uint16_t)
                       + L.beta_apl.size() * sizeof(uint16_t)
                       + L.packed1.size() * sizeof(uint8_t)
                       + L.alpha1.size() * sizeof(uint16_t);
            }
        }
        return total;
    }

    // Train coarse spherical centroids directly from raw vectors [N, raw_dim]
    Status train_raw(const float* X_raw, int32_t N, int32_t n_iters = 12, int32_t n_threads = 4) {
        if (!X_raw || N <= 0) return Status::kErrInvalidArg;
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        if (plan.eff_dim <= 0 || ntotal > 0 || staging_count_ > 0) return Status::kErrInvalidArg;
        return train_raw_unlocked(X_raw, N, n_iters, n_threads);
    }

    // Add raw vectors [N, raw_dim]; auto-buffers & auto-trains if `!is_trained()`!
    Status add_raw(const float* X_raw, const int64_t* ids, int32_t N, int32_t n_threads = 4) {
        if (!X_raw || N <= 0) return Status::kErrInvalidArg;
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        if (plan.eff_dim <= 0) return Status::kErrInvalidArg;

        if (!is_trained()) {
            const int32_t rdim = plan.raw_dim;
            if (staging_count_ > INT32_MAX - N) return Status::kErrOutOfMem;
            const size_t old_s = static_cast<size_t>(staging_count_);
            const size_t new_s = old_s + static_cast<size_t>(N);
            const bool had_s_ids = !staging_ids_.empty();
            try {
                staging_raw_.resize(new_s * static_cast<size_t>(rdim));
                std::memcpy(staging_raw_.data() + old_s * static_cast<size_t>(rdim), X_raw, static_cast<size_t>(N) * rdim * sizeof(float));
                if (ids != nullptr || had_s_ids) {
                    if (!had_s_ids && old_s > 0) {
                        staging_ids_.resize(old_s);
                        for (size_t i = 0; i < old_s; ++i) staging_ids_[i] = static_cast<int64_t>(i);
                    }
                    staging_ids_.resize(new_s);
                    if (ids != nullptr) {
                        std::memcpy(staging_ids_.data() + old_s, ids, static_cast<size_t>(N) * sizeof(int64_t));
                    } else {
                        for (size_t i = old_s; i < new_s; ++i) staging_ids_[i] = static_cast<int64_t>(i);
                    }
                }
            } catch (const std::bad_alloc&) {
                staging_raw_.resize(old_s * static_cast<size_t>(rdim));
                if (had_s_ids) staging_ids_.resize(old_s);
                else staging_ids_.clear();
                return Status::kErrOutOfMem;
            } catch (...) {
                staging_raw_.resize(old_s * static_cast<size_t>(rdim));
                if (had_s_ids) staging_ids_.resize(old_s);
                else staging_ids_.clear();
                throw;
            }
            staging_count_ = static_cast<int32_t>(new_s);
            has_staging_.store(true, std::memory_order_release);
            if (staging_count_ >= auto_train_threshold) {
                return flush_staging_unlocked(n_threads);
            }
            return Status::kOk;
        }

        return add_raw_trained_unlocked(X_raw, ids, N, n_threads);
    }

    // Explicitly flush any pending auto-train staging buffer
    Status flush(int32_t n_threads = 4) {
        if (!has_staging_.load(std::memory_order_acquire)) return Status::kOk;
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        return flush_staging_unlocked(n_threads);
    }

    Status remove_ids(const int64_t* target_ids, int32_t n_ids, int32_t* out_removed = nullptr) {
        if (out_removed) *out_removed = 0;
        if (!target_ids || n_ids < 0) return Status::kErrInvalidArg;
        if (n_ids == 0) return Status::kOk;
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        if (has_staging_.load(std::memory_order_relaxed)) {
            Status st = flush_staging_unlocked(4);
            if (st != Status::kOk) return st;
        }
        if (ntotal <= 0) return Status::kOk;

        const size_t n_words = (static_cast<size_t>(ntotal) + 63u) >> 6;
        if (deleted_bits.empty()) deleted_bits.resize(n_words, 0ULL);
        uint64_t* del = deleted_bits.mutable_data();
        int32_t removed = 0;

        if (ext_ids.empty()) {
            for (int32_t k = 0; k < n_ids; ++k) {
                int64_t id = target_ids[k];
                if (id >= 0 && id < static_cast<int64_t>(ntotal)) {
                    size_t w = static_cast<size_t>(id) >> 6;
                    uint64_t m = 1ULL << (static_cast<uint32_t>(id) & 63u);
                    if ((del[w] & m) == 0ULL) { del[w] |= m; ++removed; }
                }
            }
        } else {
            if (ext_ids.size() < static_cast<size_t>(ntotal)) {
                return Status::kErrCorrupt;
            }
            const int64_t* eid = ext_ids.data();
            const int32_t lim = ntotal;
            if (n_ids > 16) {
                try {
                    std::unordered_set<int64_t> id_set(target_ids, target_ids + n_ids);
                    for (int32_t i = 0; i < lim; ++i) {
                        if (id_set.find(eid[i]) != id_set.end()) {
                            size_t w = static_cast<size_t>(i) >> 6;
                            uint64_t m = 1ULL << (static_cast<uint32_t>(i) & 63u);
                            if ((del[w] & m) == 0ULL) { del[w] |= m; ++removed; }
                        }
                    }
                } catch (const std::bad_alloc&) {
                    return Status::kErrOutOfMem;
                }
            } else {
                for (int32_t i = 0; i < lim; ++i) {
                    for (int32_t k = 0; k < n_ids; ++k) {
                        if (eid[i] == target_ids[k]) {
                            size_t w = static_cast<size_t>(i) >> 6;
                            uint64_t m = 1ULL << (static_cast<uint32_t>(i) & 63u);
                            if ((del[w] & m) == 0ULL) { del[w] |= m; ++removed; }
                            break;
                        }
                    }
                }
            }
        }
        if (out_removed) *out_removed = removed;
        return Status::kOk;
    }

    Status search_raw(
        const float* Q_raw,         // [nq, raw_dim]
        int32_t nq,
        int32_t top_k,
        int32_t nprobe,
        int32_t prefilter_1bit_m,
        int32_t rerank_k,
        const uint64_t* allow_bits,
        size_t allow_words,
        int32_t n_threads,
        int64_t* out_ids,           // [nq, top_k]
        float* out_scores           // [nq, top_k]
    ) {
        if (!Q_raw || !out_ids || !out_scores || nq <= 0 || top_k <= 0) {
            return Status::kErrInvalidArg;
        }
        // Re-check staging under ReadLock so search never observes an unflushed staging window.
        ReadLock lk(rw_mtx_, std::defer_lock);
        while (true) {
            if (has_staging_.load(std::memory_order_acquire)) {
                WriteLock wlk(rw_mtx_);
                if (!is_readonly_view && has_staging_.load(std::memory_order_relaxed)) {
                    Status st = flush_staging_unlocked(std::max<int32_t>(1, n_threads));
                    if (st != Status::kOk) return st;
                }
            }
            lk.lock();
            if (!is_readonly_view && has_staging_.load(std::memory_order_relaxed)) {
                lk.unlock();
                continue;
            }
            break;
        }
        if (ntotal <= 0 || centroids_rot.empty() || nlist <= 0) {
            for (int64_t i = 0; i < static_cast<int64_t>(nq) * top_k; ++i) {
                out_ids[i] = -1;
                out_scores[i] = -std::numeric_limits<float>::infinity();
            }
            return Status::kOk;
        }

        BitsetView bv{
            allow_bits,
            allow_words,
            deleted_bits.empty() ? nullptr : deleted_bits.data(),
            deleted_bits.size()
        };

        const bool do_1b = (prefilter_1bit_m > 0) && has_1bit();
        const int32_t probe_req = std::max<int32_t>(1, std::min<int32_t>(nprobe, nlist));

        // High-throughput List-Major 2v x 4q Micro-GEMM batch planner for unfiltered nq >= 16!
        if (nq >= 16 && !bv.has_filter() && !do_1b) {
            search_batch_list_major_unlocked(
                Q_raw, nq, top_k, probe_req, rerank_k, n_threads, out_ids, out_scores
            );
            return Status::kOk;
        }

        // Selectivity estimator: if filter leaves < 2% of DB (or < 8 * pool_k), probe all lists
        // while testing bitset FIRST (`0.3 ms` bit-check -> 100% exact Local-APL recall!).
        int32_t probe_eff = probe_req;
        if (bv.has_filter()) {
            const int32_t active_cnt = bv.count_allowed(ntotal);
            if (active_cnt == 0) {
                for (int64_t i = 0; i < static_cast<int64_t>(nq) * top_k; ++i) {
                    out_ids[i] = -1;
                    out_scores[i] = -std::numeric_limits<float>::infinity();
                }
                return Status::kOk;
            }
            const int32_t pool_est = std::max<int32_t>(top_k, rerank_k);
            if (active_cnt <= std::max<int32_t>(pool_est * 8, ntotal / 50)) {
                probe_eff = nlist;
            }
        }

        if (nq == 1) {
            PreparedQueryScratch qs;
            std::vector<ScoreIdx> c_scores;
            search_single_query_major_unlocked(
                Q_raw, top_k, probe_eff, prefilter_1bit_m, rerank_k,
                bv, n_threads, qs, c_scores, out_ids, out_scores
            );
            return Status::kOk;
        }

        const int32_t T = (n_threads <= 1) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), nq);
        ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            const int32_t q0 = static_cast<int32_t>((static_cast<int64_t>(nq) * t) / T);
            const int32_t q1 = static_cast<int32_t>((static_cast<int64_t>(nq) * (t + 1)) / T);
            PreparedQueryScratch qs;
            std::vector<ScoreIdx> c_scores;
            for (int32_t q = q0; q < q1; ++q) {
                search_single_query_major_unlocked(
                    Q_raw + static_cast<size_t>(q) * plan.raw_dim,
                    top_k, probe_eff, prefilter_1bit_m, rerank_k, bv, 1, qs, c_scores,
                    out_ids + static_cast<size_t>(q) * top_k,
                    out_scores + static_cast<size_t>(q) * top_k
                );
            }
        });
        return Status::kOk;
    }

    // Low-level pre-rotated interfaces for 100% legacy C-ABI compatibility
    void train_rotated(const float* train_rot, int32_t n_train, int32_t n_iters, uint32_t seed, int32_t n_threads) {
        WriteLock lk(rw_mtx_);
        if (is_readonly_view || !train_rot || n_train <= 0 || plan.eff_dim <= 0 || ntotal > 0 || staging_count_ > 0) return;
        train_centroids_rotated_unlocked(train_rot, n_train, n_iters, seed, n_threads);
    }

    void add_rotated_global(
        const float* y_rot, const uint8_t* p4, const uint16_t* a4, const uint16_t* b_apl,
        const uint8_t* p1, const uint16_t* a1, const uint8_t* e8_c, const uint16_t* e8_a,
        const uint16_t* raw_fp16, int32_t N, int32_t n_threads
    ) {
        WriteLock lk(rw_mtx_);
        if (is_readonly_view || !y_rot || !p4 || !a4 || N <= 0 || ntotal > INT32_MAX - N || centroids_rot.empty()) return;
        if (use_local_apl()) return;
        if (use_apl() && !b_apl) return;
        if (has_1bit() && (!p1 || !a1)) return;
        if (has_e8() && (!e8_c || !e8_a)) return;
        if (has_fp16() && !raw_fp16) return;
        if (has_e8()) {
            const size_t e8_len = static_cast<size_t>(N) * static_cast<size_t>(plan.eff_dim >> 3);
            for (size_t i = 0; i < e8_len; ++i) {
                if (e8_c[i] >= 240u) return; // guard against OOB on E8 240-root LUT
            }
        }
        ensure_mutable_lists_unlocked();
        append_prerotated_global_unlocked(y_rot, p4, a4, b_apl, p1, a1, e8_c, e8_a, raw_fp16, nullptr, N, n_threads);
    }

    void add_rotated_local_apl(
        const float* y_rot, const float* s_scale, const uint16_t* raw_fp16, int32_t N, int32_t n_threads
    ) {
        WriteLock lk(rw_mtx_);
        if (is_readonly_view || !use_local_apl() || !y_rot || !s_scale || N <= 0 || ntotal > INT32_MAX - N || centroids_rot.empty()) return;
        if (has_fp16() && !raw_fp16) return;
        ensure_mutable_lists_unlocked();
        append_rotated_local_apl_unlocked(y_rot, s_scale, raw_fp16, nullptr, N, n_threads);
    }

    void search_prerotated_one(
        const float* q_rot, const uint8_t* q_p1, const float* q_raw,
        float bq_f32, float rq_perp, int32_t nprobe, int32_t top_k,
        int32_t prefilter_1bit_m, int32_t rerank_k, int32_t n_threads,
        int32_t* out_idx32, float* out_scores
    ) const {
        if (!q_rot || !out_idx32 || !out_scores || top_k <= 0) return;
        ReadLock lk(rw_mtx_);
        if (ntotal <= 0 || centroids_rot.empty() || nlist <= 0) {
            for (int32_t k = 0; k < top_k; ++k) {
                out_idx32[k] = -1;
                out_scores[k] = -std::numeric_limits<float>::infinity();
            }
            return;
        }
        const int32_t edim = plan.eff_dim;
        const int32_t half = edim >> 1;
        std::vector<int8_t> q_lo(static_cast<size_t>(half)), q_hi(static_cast<size_t>(half));
        float q_scale = 1.0f;
        prepare_query_i8_split(q_rot, edim, q_lo.data(), q_hi.data(), q_scale);

        const float rq_clean = std::isfinite(rq_perp) ? rq_perp : 1.0f;
        float q_amp_1b = 0.0f;
        if ((prefilter_1bit_m > 0) && has_1bit() && (q_p1 != nullptr || use_local_apl())) {
            float l1 = 0.0f;
            for (int32_t j = 0; j < edim; ++j) l1 += std::fabs(q_rot[j]);
            q_amp_1b = rq_clean * 1.5707963267948966f * l1;
        }

        std::vector<ScoreIdx> c_scores;
        BitsetView empty_bv{};
        std::vector<int64_t> ids64(static_cast<size_t>(top_k));
        search_core_one_unlocked(
            q_rot, q_lo.data(), q_hi.data(), q_p1, q_raw, q_scale,
            std::isfinite(bq_f32) ? bq_f32 : 0.0f,
            rq_clean, q_amp_1b,
            1.0f, // legacy Python wrapper multiplies by mips_norm_scale itself!
            std::max<int32_t>(1, std::min<int32_t>(nprobe, nlist)),
            top_k, prefilter_1bit_m, rerank_k, empty_bv, n_threads,
            c_scores, ids64.data(), out_scores, true
        );
        for (int32_t k = 0; k < top_k; ++k) out_idx32[k] = static_cast<int32_t>(ids64[static_cast<size_t>(k)]);
    }

    Status save(const char* path) {
        if (!path || path[0] == '\0') return Status::kErrInvalidArg;
        if (has_staging_.load(std::memory_order_acquire)) {
            WriteLock wlk(rw_mtx_);
            if (!is_readonly_view && has_staging_.load(std::memory_order_relaxed)) {
                Status st = flush_staging_unlocked(4);
                if (st != Status::kOk) return st;
            }
        }

        ReadLock lk(rw_mtx_);
        Svdb3Header hdr{};
        std::memcpy(hdr.magic, "SVDB3IVF", 8);
        hdr.raw_dim = plan.raw_dim;
        hdr.eff_dim = plan.eff_dim;
        hdr.ntotal  = ntotal;
        hdr.flags   = flags;
        hdr.param1  = nlist;
        hdr.param4  = static_cast<int32_t>(plan.seed);
        hdr.mips_norm_scale = mips_norm_scale;
        hdr.sign_mode = static_cast<uint32_t>(plan.sign_mode);

        // Build contiguous CSR payload for 64B-aligned `SVDB3IVF` (zero-copy `mmap` ready!)
        std::vector<int32_t> tmp_off;
        std::vector<int32_t> tmp_ids;
        std::vector<uint8_t> tmp_p4;
        std::vector<uint16_t> tmp_a4;
        std::vector<uint16_t> tmp_beta;
        std::vector<uint8_t> tmp_p1;
        std::vector<uint16_t> tmp_a1;

        Svdb3Writer w;
        if (plan.sign_mode == SignMode::kCustom) {
            w.add_vec(kSecSignFlip, plan.sign_flip);
            w.add_vec(kSecSeamSigns, plan.seam_signs);
        }
        if (use_apl() && !use_local_apl() && !mu_pole.empty()) {
            w.add_vec(kSecMuPole, mu_pole);
        }
        if (!centroids_rot.empty()) w.add_store(kSecCentroids, centroids_rot);

        if (is_csr_flat) {
            w.add_store(kSecListOffsets, csr_offsets);
            w.add_store(kSecListIds,     csr_ids);
            w.add_store(kSecPacked4,     csr_packed4);
            w.add_store(kSecAlpha4,      csr_alpha4);
            if (use_apl() || use_local_apl()) w.add_store(kSecBetaApl, csr_beta_apl);
            if (has_1bit()) { w.add_store(kSecPacked1, csr_packed1); w.add_store(kSecAlpha1, csr_alpha1); }
        } else if (ntotal > 0) {
            const size_t nt = static_cast<size_t>(ntotal);
            const size_t hd = static_cast<size_t>(plan.eff_dim >> 1);
            const size_t nb = static_cast<size_t>(plan.eff_dim >> 3);
            tmp_off.resize(static_cast<size_t>(nlist) + 1, 0);
            tmp_ids.reserve(nt);
            tmp_p4.reserve(nt * hd);
            tmp_a4.reserve(nt);
            if (use_apl() || use_local_apl()) tmp_beta.reserve(nt);
            if (has_1bit()) { tmp_p1.reserve(nt * nb); tmp_a1.reserve(nt); }

            int32_t cur = 0;
            for (int32_t c = 0; c < nlist; ++c) {
                tmp_off[static_cast<size_t>(c)] = cur;
                const auto& L = lists[static_cast<size_t>(c)];
                cur += static_cast<int32_t>(L.ids.size());
                tmp_ids.insert(tmp_ids.end(), L.ids.begin(), L.ids.end());
                tmp_p4.insert(tmp_p4.end(), L.packed4.begin(), L.packed4.end());
                tmp_a4.insert(tmp_a4.end(), L.alpha4.begin(), L.alpha4.end());
                if (use_apl() || use_local_apl()) tmp_beta.insert(tmp_beta.end(), L.beta_apl.begin(), L.beta_apl.end());
                if (has_1bit()) {
                    tmp_p1.insert(tmp_p1.end(), L.packed1.begin(), L.packed1.end());
                    tmp_a1.insert(tmp_a1.end(), L.alpha1.begin(), L.alpha1.end());
                }
            }
            tmp_off[static_cast<size_t>(nlist)] = cur;

            w.add_vec(kSecListOffsets, tmp_off);
            w.add_vec(kSecListIds,     tmp_ids);
            w.add_vec(kSecPacked4,     tmp_p4);
            w.add_vec(kSecAlpha4,      tmp_a4);
            if (use_apl() || use_local_apl()) w.add_vec(kSecBetaApl, tmp_beta);
            if (has_1bit()) { w.add_vec(kSecPacked1, tmp_p1); w.add_vec(kSecAlpha1, tmp_a1); }
        }

        if (has_e8())   { w.add_store(kSecE8Codes, e8_codes); w.add_store(kSecE8Alpha, e8_alpha); }
        if (has_fp16()) w.add_store(kSecFp16Raw, fp16_all);
        if (!ext_ids.empty()) w.add_store(kSecExtIds, ext_ids);
        if (!deleted_bits.empty()) w.add_store(kSecDeletedBits, deleted_bits);

        return w.write_atomic(path, hdr);
    }

    Status load(const char* path) { return open_file(path, false, true); }
    Status view_mmap(const char* path, bool verify_crc = true) { return open_file(path, true, verify_crc); }

private:
    mutable RwMutex rw_mtx_;
    std::atomic<bool> has_staging_{false};
    int32_t staging_count_ = 0;
    float mips_max_norm_ = 0.0f;
    std::vector<float> staging_raw_;
    std::vector<int64_t> staging_ids_;

    void clear_unlocked() noexcept {
        plan = PaleyPlan{};
        ntotal = 0;
        is_readonly_view = false;
        is_csr_flat = false;
        mips_norm_scale = 1.0f;
        mips_max_norm_ = 0.0f;
        mu_pole.clear();
        centroids_rot.clear();
        e8_codes.clear(); e8_alpha.clear(); fp16_all.clear();
        ext_ids.clear(); deleted_bits.clear();
        csr_offsets.clear(); csr_ids.clear();
        csr_packed4.clear(); csr_alpha4.clear(); csr_beta_apl.clear();
        csr_packed1.clear(); csr_alpha1.clear();
        lists.clear();
        staging_count_ = 0;
        staging_raw_.clear();
        staging_ids_.clear();
        has_staging_.store(false, std::memory_order_relaxed);
        mmap_owner.reset();
    }

    inline int64_t map_ext_id(int32_t internal_id, bool force_internal = false) const noexcept {
        if (internal_id < 0 || internal_id >= ntotal) return -1;
        const size_t u = static_cast<size_t>(internal_id);
        if (force_internal || ext_ids.empty() || u >= ext_ids.size()) return static_cast<int64_t>(internal_id);
        return ext_ids[u];
    }

    inline ClusterSpan cluster_span(int32_t c) const noexcept {
        ClusterSpan sp;
        if (is_csr_flat) {
            const int32_t o0 = csr_offsets[static_cast<size_t>(c)];
            const int32_t o1 = csr_offsets[static_cast<size_t>(c + 1)];
            sp.len = o1 - o0;
            if (sp.len <= 0) return sp;
            const size_t off = static_cast<size_t>(o0);
            const size_t hd  = static_cast<size_t>(plan.eff_dim >> 1);
            const size_t nb  = static_cast<size_t>(plan.eff_dim >> 3);
            sp.ids     = csr_ids.data() + off;
            sp.packed4 = csr_packed4.data() + off * hd;
            sp.alpha4  = csr_alpha4.data() + off;
            sp.beta    = (use_apl() || use_local_apl()) ? (csr_beta_apl.data() + off) : nullptr;
            sp.packed1 = has_1bit() ? (csr_packed1.data() + off * nb) : nullptr;
            sp.alpha1  = has_1bit() ? (csr_alpha1.data()  + off) : nullptr;
        } else {
            const auto& L = lists[static_cast<size_t>(c)];
            sp.len = static_cast<int32_t>(L.ids.size());
            if (sp.len <= 0) return sp;
            sp.ids     = L.ids.data();
            sp.packed4 = L.packed4.data();
            sp.alpha4  = L.alpha4.data();
            sp.beta    = (use_apl() || use_local_apl()) ? L.beta_apl.data() : nullptr;
            sp.packed1 = has_1bit() ? L.packed1.data() : nullptr;
            sp.alpha1  = has_1bit() ? L.alpha1.data()  : nullptr;
        }
        return sp;
    }

    void ensure_mutable_lists_unlocked() {
        if (!is_csr_flat) {
            if (static_cast<int32_t>(lists.size()) != nlist) lists.resize(static_cast<size_t>(nlist));
            return;
        }
        lists.assign(static_cast<size_t>(nlist), MutableList{});
        const size_t hd = static_cast<size_t>(plan.eff_dim >> 1);
        const size_t nb = static_cast<size_t>(plan.eff_dim >> 3);
        for (int32_t c = 0; c < nlist; ++c) {
            ClusterSpan sp = cluster_span(c);
            if (sp.len <= 0) continue;
            auto& L = lists[static_cast<size_t>(c)];
            const size_t n = static_cast<size_t>(sp.len);
            L.ids.assign(sp.ids, sp.ids + n);
            L.packed4.assign(sp.packed4, sp.packed4 + n * hd);
            L.alpha4.assign(sp.alpha4, sp.alpha4 + n);
            if (sp.beta) L.beta_apl.assign(sp.beta, sp.beta + n);
            if (sp.packed1 && sp.alpha1) {
                L.packed1.assign(sp.packed1, sp.packed1 + n * nb);
                L.alpha1.assign(sp.alpha1, sp.alpha1 + n);
            }
        }
        csr_offsets.clear(); csr_ids.clear();
        csr_packed4.clear(); csr_alpha4.clear(); csr_beta_apl.clear();
        csr_packed1.clear(); csr_alpha1.clear();
        is_csr_flat = false;
    }

    Status flush_staging_unlocked(int32_t n_threads) {
        if (staging_count_ <= 0) {
            has_staging_.store(false, std::memory_order_release);
            return Status::kOk;
        }
        const bool was_trained = is_trained();
        const int32_t old_nlist = nlist;
        const float old_mips_scale = mips_norm_scale;
        const float old_mips_max   = mips_max_norm_;
        std::vector<float> old_mu_pole;
        if (!was_trained && !mu_pole.empty()) {
            try {
                old_mu_pole = mu_pole;
            } catch (const std::bad_alloc&) {
                return Status::kErrOutOfMem;
            }
        }

        std::vector<float> raw_buf = std::move(staging_raw_);
        std::vector<int64_t> id_buf = std::move(staging_ids_);
        const int32_t cnt = staging_count_;
        staging_count_ = 0;
        has_staging_.store(false, std::memory_order_release);

        auto restore_staging = [&]() noexcept {
            if (!was_trained) {
                nlist = old_nlist;
                centroids_rot.clear();
                lists.clear();
                mu_pole = std::move(old_mu_pole);
                mips_norm_scale = old_mips_scale;
                mips_max_norm_  = old_mips_max;
            }
            staging_raw_ = std::move(raw_buf);
            staging_ids_ = std::move(id_buf);
            staging_count_ = cnt;
            has_staging_.store(true, std::memory_order_release);
        };

        try {
            if (!is_trained()) {
                Status st = train_raw_unlocked(raw_buf.data(), cnt, kmeans_iters, n_threads);
                if (st != Status::kOk) {
                    restore_staging();
                    return st;
                }
            }
            Status st = add_raw_trained_unlocked(
                raw_buf.data(), id_buf.empty() ? nullptr : id_buf.data(), cnt, n_threads
            );
            if (st != Status::kOk) {
                restore_staging();
                return st;
            }
        } catch (const std::bad_alloc&) {
            restore_staging();
            return Status::kErrOutOfMem;
        } catch (...) {
            restore_staging();
            throw;
        }
        staging_raw_.shrink_to_fit();
        staging_ids_.shrink_to_fit();
        return Status::kOk;
    }

    Status train_raw_unlocked(const float* X_raw, int32_t N, int32_t n_iters, int32_t n_threads) {
        const int32_t rdim = plan.raw_dim;
        const int32_t edim = plan.eff_dim;
        const int32_t old_nlist = nlist;
        const float old_mips_scale = mips_norm_scale;
        const float old_mips_max   = mips_max_norm_;
        const bool old_had_pole    = !mu_pole.empty();

        try {
            if (ntotal == 0) {
                mips_norm_scale = (metric == Metric::kMips) ? compute_mips_norm_scale(X_raw, N, rdim) : 1.0f;
                if (use_apl() && !use_local_apl() && mu_pole.empty()) {
                    compute_apl_pole_raw(X_raw, N, rdim, edim, mu_pole);
                }
            }

            // Subsample up to 65,536 training vectors deterministically
            const int32_t max_train = 65536;
            const int32_t n_sub = std::min<int32_t>(N, max_train);
            std::vector<float> train_rot(static_cast<size_t>(n_sub) * edim, 0.0f);

            const int32_t T = (n_threads <= 1 || n_sub < 256) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), n_sub);
            const bool global_apl = use_apl() && !use_local_apl() && !mu_pole.empty();

            ThreadPool::instance().parallel_for(T, [&](int32_t t) {
                const int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(n_sub) * t) / T);
                const int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(n_sub) * (t + 1)) / T);
                std::vector<float> x_u(static_cast<size_t>(edim), 0.0f);
                std::vector<float> scratch(static_cast<size_t>(edim), 0.0f);
                for (int32_t i = i0; i < i1; ++i) {
                    const size_t src_idx = (n_sub == N)
                        ? static_cast<size_t>(i)
                        : static_cast<size_t>((static_cast<uint64_t>(i) * static_cast<uint64_t>(N)) / static_cast<uint64_t>(n_sub));
                    const float* row = X_raw + src_idx * static_cast<size_t>(rdim);
                    double n2 = 0.0;
                    for (int32_t j = 0; j < rdim; ++j) {
                        float v = std::isfinite(row[j]) ? row[j] : 0.0f;
                        x_u[static_cast<size_t>(j)] = v;
                        n2 += static_cast<double>(v) * v;
                    }
                    if (edim > rdim) std::memset(x_u.data() + rdim, 0, static_cast<size_t>(edim - rdim) * sizeof(float));
                    if (n2 > 1e-24) {
                        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
                        for (int32_t j = 0; j < rdim; ++j) x_u[static_cast<size_t>(j)] *= inv;
                        if (global_apl) {
                            double b = 0.0;
                            for (int32_t j = 0; j < rdim; ++j) b += static_cast<double>(x_u[static_cast<size_t>(j)]) * mu_pole[static_cast<size_t>(j)];
                            float bf = static_cast<float>(std::max(-1.0, std::min(1.0, b)));
                            double u2 = 0.0;
                            for (int32_t j = 0; j < edim; ++j) {
                                x_u[static_cast<size_t>(j)] -= bf * mu_pole[static_cast<size_t>(j)];
                                u2 += static_cast<double>(x_u[static_cast<size_t>(j)]) * x_u[static_cast<size_t>(j)];
                            }
                            if (u2 > 1e-24) {
                                float inv_u = static_cast<float>(1.0 / std::sqrt(u2));
                                for (int32_t j = 0; j < edim; ++j) x_u[static_cast<size_t>(j)] *= inv_u;
                            } else {
                                std::fill(x_u.begin(), x_u.end(), 0.0f);
                            }
                        }
                        plan.transform_padded_with_scratch(
                            x_u.data(),
                            train_rot.data() + static_cast<size_t>(i) * edim,
                            scratch.data()
                        );
                    }
                }
            });

            train_centroids_rotated_unlocked(train_rot.data(), n_sub, n_iters, plan.seed, n_threads);
        } catch (const std::bad_alloc&) {
            nlist = old_nlist;
            centroids_rot.clear();
            lists.clear();
            if (!old_had_pole) mu_pole.clear();
            mips_norm_scale = old_mips_scale;
            mips_max_norm_  = old_mips_max;
            return Status::kErrOutOfMem;
        } catch (...) {
            nlist = old_nlist;
            centroids_rot.clear();
            lists.clear();
            if (!old_had_pole) mu_pole.clear();
            mips_norm_scale = old_mips_scale;
            mips_max_norm_  = old_mips_max;
            throw;
        }
        return Status::kOk;
    }

    void train_centroids_rotated_unlocked(
        const float* train_rot, int32_t n_train, int32_t n_iters, uint32_t seed, int32_t n_threads
    ) {
        const int32_t D = plan.eff_dim;
        const int32_t C = std::min<int32_t>(nlist, n_train);
        nlist = C;
        centroids_rot.resize(static_cast<size_t>(C) * D, 0.0f);
        lists.assign(static_cast<size_t>(C), MutableList{});
        is_csr_flat = false;

        std::vector<uint32_t> perm(static_cast<size_t>(n_train));
        for (int32_t i = 0; i < n_train; ++i) perm[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
        uint64_t rng = (static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ULL) | 1ULL;
        for (int32_t i = 0; i < C; ++i) {
            rng = splitmix64(rng);
            int32_t j = i + static_cast<int32_t>(rng % static_cast<uint64_t>(n_train - i));
            std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
            const float* src = train_rot + static_cast<size_t>(perm[static_cast<size_t>(i)]) * D;
            float* dst = centroids_rot.mutable_data() + static_cast<size_t>(i) * D;
            float n2 = dot_fp32(src, src, D);
            float inv = (std::isfinite(n2) && n2 > 1e-20f) ? (1.0f / std::sqrt(n2)) : 0.0f;
            for (int32_t k = 0; k < D; ++k) dst[k] = std::isfinite(src[k]) ? (src[k] * inv) : 0.0f;
        }

        const int32_t T = (n_threads <= 1 || n_train < 512) ? 1 : std::min<int32_t>(n_threads, 16);
        std::vector<std::vector<float>> t_sums(static_cast<size_t>(T), std::vector<float>(static_cast<size_t>(C) * D, 0.0f));
        std::vector<std::vector<int32_t>> t_cnts(static_cast<size_t>(T), std::vector<int32_t>(static_cast<size_t>(C), 0));
        std::vector<int32_t> total_cnts(static_cast<size_t>(C), 0);

        for (int32_t it = 0; it < std::max<int32_t>(1, n_iters); ++it) {
            ThreadPool::instance().parallel_for(T, [&](int32_t t) {
                auto& lsum = t_sums[static_cast<size_t>(t)];
                auto& lcnt = t_cnts[static_cast<size_t>(t)];
                std::fill(lsum.begin(), lsum.end(), 0.0f);
                std::fill(lcnt.begin(), lcnt.end(), 0);

                const int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(n_train) * t) / T);
                const int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(n_train) * (t + 1)) / T);
                const float* c_base = centroids_rot.data();
                for (int32_t i = i0; i < i1; ++i) {
                    const float* x = train_rot + static_cast<size_t>(i) * D;
                    int32_t best_c = 0;
                    float best_s = -std::numeric_limits<float>::infinity();
                    int32_t c = 0;
                    for (; c + 4 <= C; c += 4) {
                        float s0, s1, s2, s3;
                        dot_fp32_4x(
                            c_base + static_cast<size_t>(c + 0) * D,
                            c_base + static_cast<size_t>(c + 1) * D,
                            c_base + static_cast<size_t>(c + 2) * D,
                            c_base + static_cast<size_t>(c + 3) * D,
                            x, D, s0, s1, s2, s3
                        );
                        if (s0 > best_s) { best_s = s0; best_c = c + 0; }
                        if (s1 > best_s) { best_s = s1; best_c = c + 1; }
                        if (s2 > best_s) { best_s = s2; best_c = c + 2; }
                        if (s3 > best_s) { best_s = s3; best_c = c + 3; }
                    }
                    for (; c < C; ++c) {
                        float s = dot_fp32(c_base + static_cast<size_t>(c) * D, x, D);
                        if (s > best_s) { best_s = s; best_c = c; }
                    }
                    lcnt[static_cast<size_t>(best_c)] += 1;
                    float* dst = lsum.data() + static_cast<size_t>(best_c) * D;
                    for (int32_t k = 0; k < D; ++k) {
                        if (std::isfinite(x[k])) dst[k] += x[k];
                    }
                }
            });

            for (int32_t c = 0; c < C; ++c) {
                float* dst = centroids_rot.mutable_data() + static_cast<size_t>(c) * D;
                int32_t cnt = 0;
                for (int32_t k = 0; k < D; ++k) dst[k] = 0.0f;
                for (int32_t t = 0; t < T; ++t) {
                    cnt += t_cnts[static_cast<size_t>(t)][static_cast<size_t>(c)];
                    const float* ls = t_sums[static_cast<size_t>(t)].data() + static_cast<size_t>(c) * D;
                    for (int32_t k = 0; k < D; ++k) dst[k] += ls[k];
                }
                total_cnts[static_cast<size_t>(c)] = cnt;
                if (cnt > 0) {
                    float n2 = dot_fp32(dst, dst, D);
                    float inv = (std::isfinite(n2) && n2 > 1e-20f) ? (1.0f / std::sqrt(n2)) : 0.0f;
                    for (int32_t k = 0; k < D; ++k) dst[k] *= inv;
                }
            }

            // FAISS-style empty-cluster largest-cluster splitting
            const float eps_mag = 1e-3f / std::sqrt(static_cast<float>(D));
            for (int32_t c = 0; c < C; ++c) {
                if (total_cnts[static_cast<size_t>(c)] > 0) continue;
                int32_t big = 0;
                for (int32_t k = 1; k < C; ++k) {
                    if (total_cnts[static_cast<size_t>(k)] > total_cnts[static_cast<size_t>(big)]) big = k;
                }
                if (total_cnts[static_cast<size_t>(big)] >= 2) {
                    float* dst_c = centroids_rot.mutable_data() + static_cast<size_t>(c) * D;
                    float* dst_b = centroids_rot.mutable_data() + static_cast<size_t>(big) * D;
                    uint64_t h = splitmix64(static_cast<uint64_t>(seed) ^ (static_cast<uint64_t>(it) << 24)
                               ^ static_cast<uint64_t>(c) * 0x9E3779B97F4A7C15ULL);
                    for (int32_t j = 0; j < D; ++j) {
                        if ((j & 63) == 0) h = splitmix64(h);
                        float d_eps = (((h >> (j & 63)) & 1ULL) != 0ULL) ? eps_mag : -eps_mag;
                        float base = dst_b[j];
                        dst_b[j] = base + d_eps;
                        dst_c[j] = base - d_eps;
                    }
                    float nb = dot_fp32(dst_b, dst_b, D);
                    float nc = dot_fp32(dst_c, dst_c, D);
                    float inv_b = (std::isfinite(nb) && nb > 1e-20f) ? (1.0f / std::sqrt(nb)) : 0.0f;
                    float inv_c = (std::isfinite(nc) && nc > 1e-20f) ? (1.0f / std::sqrt(nc)) : 0.0f;
                    for (int32_t j = 0; j < D; ++j) { dst_b[j] *= inv_b; dst_c[j] *= inv_c; }
                    int32_t half_cnt = total_cnts[static_cast<size_t>(big)] / 2;
                    total_cnts[static_cast<size_t>(big)] -= half_cnt;
                    total_cnts[static_cast<size_t>(c)] = half_cnt;
                } else {
                    float* dst = centroids_rot.mutable_data() + static_cast<size_t>(c) * D;
                    size_t pick = (static_cast<size_t>(c) * 7919ULL + static_cast<size_t>(it)) % static_cast<size_t>(n_train);
                    const float* src = train_rot + pick * static_cast<size_t>(D);
                    float n2 = dot_fp32(src, src, D);
                    float inv = (std::isfinite(n2) && n2 > 1e-20f) ? (1.0f / std::sqrt(n2)) : 0.0f;
                    for (int32_t j = 0; j < D; ++j) dst[j] = src[j] * inv;
                }
            }
        }
    }

    Status add_raw_trained_unlocked(const float* X_raw, const int64_t* ids, int32_t N, int32_t n_threads) {
        if (ntotal > INT32_MAX - N) return Status::kErrOutOfMem;

        const int32_t rdim = plan.raw_dim;
        const int32_t edim = plan.eff_dim;
        const int32_t half = edim >> 1;
        const int32_t nb1  = edim >> 3;

        const size_t old_n         = static_cast<size_t>(ntotal);
        const bool old_had_ext_ids = !ext_ids.empty();
        const bool old_had_del     = !deleted_bits.empty();
        const bool old_had_pole    = !mu_pole.empty();
        const float old_mips_scale = mips_norm_scale;
        const float old_mips_max   = mips_max_norm_;

        std::vector<size_t> old_list_sz;
        bool do_mips_rescale = false;
        float eff_mips_scale = old_mips_scale;
        float eff_mips_max   = old_mips_max;
        float mips_ratio     = 1.0f;

        if (metric == Metric::kMips) {
            const float bmax = compute_batch_max_norm(X_raw, N, rdim);
            if (bmax > 0.0f) {
                if (ntotal == 0 || eff_mips_max <= 0.0f) {
                    eff_mips_max   = bmax;
                    eff_mips_scale = bmax / 64.0f;
                } else if (bmax > eff_mips_max * 4.0f) {
                    const float new_scale = bmax / 64.0f;
                    mips_ratio      = eff_mips_scale / new_scale;
                    eff_mips_scale  = new_scale;
                    eff_mips_max    = bmax;
                    do_mips_rescale = true;
                } else if (bmax > eff_mips_max) {
                    eff_mips_max = bmax;
                }
            } else if (ntotal == 0 && eff_mips_max <= 0.0f) {
                eff_mips_scale = 1.0f;
            }
        }

        auto rollback_trained = [&]() noexcept {
            ntotal = static_cast<int32_t>(old_n);
            if (old_had_ext_ids) ext_ids.vec().resize(old_n); else ext_ids.clear();
            if (old_had_del) deleted_bits.vec().resize((old_n + 63u) >> 6); else deleted_bits.clear();
            if (has_e8()) {
                if (e8_codes.vec().size() > old_n * static_cast<size_t>(nb1)) e8_codes.vec().resize(old_n * static_cast<size_t>(nb1));
                if (e8_alpha.vec().size() > old_n) e8_alpha.vec().resize(old_n);
            }
            if (has_fp16() && fp16_all.vec().size() > old_n * static_cast<size_t>(edim)) {
                fp16_all.vec().resize(old_n * static_cast<size_t>(edim));
            }
            const size_t lc = std::min(lists.size(), old_list_sz.size());
            for (size_t c = 0; c < lc; ++c) {
                auto& L = lists[c];
                const size_t sz = old_list_sz[c];
                if (L.ids.size() > sz) L.ids.resize(sz);
                if (L.packed4.size() > sz * static_cast<size_t>(half)) L.packed4.resize(sz * static_cast<size_t>(half));
                if (L.alpha4.size() > sz) L.alpha4.resize(sz);
                if (L.beta_apl.size() > sz) L.beta_apl.resize(sz);
                if (L.packed1.size() > sz * static_cast<size_t>(nb1)) L.packed1.resize(sz * static_cast<size_t>(nb1));
                if (L.alpha1.size() > sz) L.alpha1.resize(sz);
            }
            if (!old_had_pole) mu_pole.clear();
            mips_norm_scale = old_mips_scale;
            mips_max_norm_  = old_mips_max;
        };

        try {
            ensure_mutable_lists_unlocked();
            old_list_sz.resize(lists.size());
            for (size_t c = 0; c < lists.size(); ++c) old_list_sz[c] = lists[c].ids.size();

            const float inv_ms = (metric == Metric::kMips && eff_mips_scale > 1e-30f) ? (1.0f / eff_mips_scale) : 1.0f;

            if (use_local_apl()) {
                // Stream in bounded 16,384-vector chunks so peak scratch RAM stays < 100 MB even on 10M adds!
                const int32_t kChunk = 16384;
                std::vector<float> y_rot;
                std::vector<float> s_scale;
                std::vector<uint16_t> fp16_chunk;

                for (int32_t off = 0; off < N; off += kChunk) {
                    const int32_t cur = std::min<int32_t>(kChunk, N - off);
                    y_rot.assign(static_cast<size_t>(cur) * edim, 0.0f);
                    s_scale.assign(static_cast<size_t>(cur), 0.0f);
                    if (has_fp16()) fp16_chunk.assign(static_cast<size_t>(cur) * edim, 0u);

                    const int32_t T = (n_threads <= 1 || cur < 256) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), cur);
                    ThreadPool::instance().parallel_for(T, [&](int32_t t) {
                        const int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(cur) * t) / T);
                        const int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(cur) * (t + 1)) / T);
                        std::vector<float> xu(static_cast<size_t>(edim), 0.0f);
                        std::vector<float> scratch(static_cast<size_t>(edim), 0.0f);
                        for (int32_t i = i0; i < i1; ++i) {
                            const float* src = X_raw + static_cast<size_t>(off + i) * rdim;
                            double n2 = 0.0;
                            for (int32_t j = 0; j < rdim; ++j) {
                                float v = std::isfinite(src[j]) ? src[j] : 0.0f;
                                xu[static_cast<size_t>(j)] = v;
                                n2 += static_cast<double>(v) * v;
                            }
                            if (edim > rdim) std::memset(xu.data() + rdim, 0, static_cast<size_t>(edim - rdim) * sizeof(float));
                            const bool is_zero = (n2 < 1e-24);
                            const float norm = is_zero ? 0.0f : static_cast<float>(std::sqrt(n2));
                            const float inv_n = is_zero ? 0.0f : (1.0f / norm);

                            // Exact unified MIPS scale on FP16 rerank ([P0-1] fix!)
                            if (has_fp16()) {
                                uint16_t* dst16 = fp16_chunk.data() + static_cast<size_t>(i) * edim;
                                const float fp16_mul = (metric == Metric::kMips) ? inv_ms : inv_n;
                                for (int32_t j = 0; j < rdim; ++j) {
                                    dst16[j] = is_zero ? 0u : f32_to_fp16_bits_clamped(xu[static_cast<size_t>(j)] * fp16_mul);
                                }
                                for (int32_t j = rdim; j < edim; ++j) dst16[j] = 0u;
                            }
                            if (is_zero) {
                                s_scale[static_cast<size_t>(i)] = 0.0f;
                                continue;
                            }
                            s_scale[static_cast<size_t>(i)] = (metric == Metric::kMips) ? (norm * inv_ms) : 1.0f;
                            for (int32_t j = 0; j < rdim; ++j) xu[static_cast<size_t>(j)] *= inv_n;
                            plan.transform_padded_with_scratch(
                                xu.data(), y_rot.data() + static_cast<size_t>(i) * edim, scratch.data()
                            );
                        }
                    });

                    append_rotated_local_apl_unlocked(
                        y_rot.data(), s_scale.data(),
                        has_fp16() ? fp16_chunk.data() : nullptr,
                        ids ? (ids + off) : nullptr, cur, n_threads
                    );
                }
            } else {
                // Global-APL or Non-APL IVF mode
                if (use_apl() && mu_pole.empty()) {
                    compute_apl_pole_raw(X_raw, N, rdim, edim, mu_pole);
                }
                const int32_t kChunk = 16384;
                for (int32_t off = 0; off < N; off += kChunk) {
                    const int32_t cur = std::min<int32_t>(kChunk, N - off);
                    std::vector<uint8_t> p4(static_cast<size_t>(cur) * half);
                    std::vector<uint16_t> a4(static_cast<size_t>(cur));
                    std::vector<uint16_t> b4(use_apl() ? static_cast<size_t>(cur) : 0);
                    std::vector<uint8_t> p1(has_1bit() ? static_cast<size_t>(cur) * nb1 : 0);
                    std::vector<uint16_t> a1(has_1bit() ? static_cast<size_t>(cur) : 0);
                    std::vector<uint8_t> ce8(has_e8() ? static_cast<size_t>(cur) * nb1 : 0);
                    std::vector<uint16_t> ae8(has_e8() ? static_cast<size_t>(cur) : 0);
                    std::vector<uint16_t> fp16(has_fp16() ? static_cast<size_t>(cur) * edim : 0);
                    std::vector<float> y_rot(static_cast<size_t>(cur) * edim, 0.0f);

                    const bool apl_active = use_apl() && !mu_pole.empty();
                    encode_global_batch_cpp(
                        X_raw + static_cast<size_t>(off) * rdim, cur, plan, metric, eff_mips_scale,
                        apl_active, apl_active ? mu_pole.data() : nullptr, nullptr,
                        has_1bit(), has_e8(), has_fp16(), n_threads,
                        p4.data(), a4.data(),
                        use_apl()  ? b4.data()   : nullptr,
                        has_1bit() ? p1.data()   : nullptr,
                        has_1bit() ? a1.data()   : nullptr,
                        has_e8()   ? ce8.data()  : nullptr,
                        has_e8()   ? ae8.data()  : nullptr,
                        has_fp16() ? fp16.data() : nullptr
                    );

                    // Compute rotated routing vectors
                    const int32_t T = (n_threads <= 1 || cur < 256) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), cur);
                    ThreadPool::instance().parallel_for(T, [&](int32_t t) {
                        const int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(cur) * t) / T);
                        const int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(cur) * (t + 1)) / T);
                        std::vector<float> xu(static_cast<size_t>(edim), 0.0f);
                        std::vector<float> scratch(static_cast<size_t>(edim), 0.0f);
                        for (int32_t i = i0; i < i1; ++i) {
                            const float* src = X_raw + static_cast<size_t>(off + i) * rdim;
                            double n2 = 0.0;
                            for (int32_t j = 0; j < rdim; ++j) {
                                float v = std::isfinite(src[j]) ? src[j] : 0.0f;
                                xu[static_cast<size_t>(j)] = v;
                                n2 += static_cast<double>(v) * v;
                            }
                            if (edim > rdim) std::memset(xu.data() + rdim, 0, static_cast<size_t>(edim - rdim) * sizeof(float));
                            if (n2 > 1e-24) {
                                float inv_n = static_cast<float>(1.0 / std::sqrt(n2));
                                for (int32_t j = 0; j < rdim; ++j) xu[static_cast<size_t>(j)] *= inv_n;
                                if (use_apl() && !mu_pole.empty()) {
                                    double b_exact = 0.0;
                                    for (int32_t j = 0; j < rdim; ++j) {
                                        b_exact += static_cast<double>(xu[static_cast<size_t>(j)]) * static_cast<double>(mu_pole[static_cast<size_t>(j)]);
                                    }
                                    const float bf = static_cast<float>(std::max(-1.0, std::min(1.0, b_exact)));
                                    double u2 = 0.0;
                                    for (int32_t j = 0; j < edim; ++j) {
                                        xu[static_cast<size_t>(j)] -= bf * mu_pole[static_cast<size_t>(j)];
                                        u2 += static_cast<double>(xu[static_cast<size_t>(j)]) * xu[static_cast<size_t>(j)];
                                    }
                                    if (u2 > 1e-24) {
                                        float inv_u = static_cast<float>(1.0 / std::sqrt(u2));
                                        for (int32_t j = 0; j < edim; ++j) xu[static_cast<size_t>(j)] *= inv_u;
                                    } else {
                                        std::fill(xu.begin(), xu.end(), 0.0f);
                                    }
                                }
                                plan.transform_padded_with_scratch(xu.data(), y_rot.data() + static_cast<size_t>(i) * edim, scratch.data());
                            }
                        }
                    });

                    append_prerotated_global_unlocked(
                        y_rot.data(), p4.data(), a4.data(),
                        use_apl()  ? b4.data()   : nullptr,
                        has_1bit() ? p1.data()   : nullptr,
                        has_1bit() ? a1.data()   : nullptr,
                        has_e8()   ? ce8.data()  : nullptr,
                        has_e8()   ? ae8.data()  : nullptr,
                        has_fp16() ? fp16.data() : nullptr,
                        ids ? (ids + off) : nullptr, cur, n_threads
                    );
                }
            }
        } catch (const std::bad_alloc&) {
            rollback_trained();
            return Status::kErrOutOfMem;
        } catch (...) {
            rollback_trained();
            throw;
        }

        // All allocations & appends succeeded; commit deferred MIPS rescale on pre-existing entries noexcept!
        if (do_mips_rescale && old_n > 0) {
            for (size_t c = 0; c < lists.size(); ++c) {
                auto& L = lists[c];
                const size_t sz = old_list_sz[c];
                if (sz > 0) {
                    if (L.alpha4.size() >= sz)   rescale_fp16_buffer(L.alpha4.data(), sz, mips_ratio);
                    if (L.beta_apl.size() >= sz) rescale_fp16_buffer(L.beta_apl.data(), sz, mips_ratio);
                    if (L.alpha1.size() >= sz)   rescale_fp16_buffer(L.alpha1.data(), sz, mips_ratio);
                }
            }
            if (has_e8() && e8_alpha.size() >= old_n) rescale_fp16_buffer(e8_alpha.mutable_data(), old_n, mips_ratio);
            if (has_fp16() && fp16_all.size() >= old_n * static_cast<size_t>(edim)) {
                rescale_fp16_buffer(fp16_all.mutable_data(), old_n * static_cast<size_t>(edim), mips_ratio);
            }
        }
        mips_norm_scale = eff_mips_scale;
        mips_max_norm_  = eff_mips_max;
        return Status::kOk;
    }

    void append_ext_ids_and_deleted_unlocked(const int64_t* ids, int32_t N) {
        const size_t old_n = static_cast<size_t>(ntotal);
        const size_t new_n = old_n + static_cast<size_t>(N);
        if (ids != nullptr || !ext_ids.empty()) {
            if (ext_ids.empty() && old_n > 0) {
                ext_ids.vec().resize(old_n);
                for (size_t i = 0; i < old_n; ++i) ext_ids.vec()[i] = static_cast<int64_t>(i);
            }
            ext_ids.vec().resize(new_n);
            if (ids != nullptr) {
                std::memcpy(ext_ids.mutable_data() + old_n, ids, static_cast<size_t>(N) * sizeof(int64_t));
            } else {
                for (size_t i = old_n; i < new_n; ++i) ext_ids.vec()[i] = static_cast<int64_t>(i);
            }
        }
        if (!deleted_bits.empty()) {
            deleted_bits.vec().resize((new_n + 63u) >> 6, 0ULL);
        }
    }

    void append_prerotated_global_unlocked(
        const float* y_rot, const uint8_t* p4, const uint16_t* a4, const uint16_t* b_apl,
        const uint8_t* p1, const uint16_t* a1, const uint8_t* e8_c, const uint16_t* e8_a,
        const uint16_t* raw_fp16, const int64_t* ids, int32_t N, int32_t n_threads
    ) {
        const int32_t D    = plan.eff_dim;
        const int32_t half = D >> 1;
        const int32_t nb1  = D >> 3;
        const int32_t C    = nlist;
        std::vector<int32_t> assign(static_cast<size_t>(N), 0);

        const int32_t T = (n_threads <= 1 || N < 512) ? 1 : std::min<int32_t>(n_threads, 16);
        const float* c_base = centroids_rot.data();
        ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            const int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            const int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            for (int32_t i = i0; i < i1; ++i) {
                const float* y = y_rot + static_cast<size_t>(i) * D;
                int32_t best_c = 0;
                float best_s = -std::numeric_limits<float>::infinity();
                for (int32_t c = 0; c < C; ++c) {
                    float s = dot_fp32(y, c_base + static_cast<size_t>(c) * D, D);
                    if (std::isfinite(s) && s > best_s) { best_s = s; best_c = c; }
                }
                assign[static_cast<size_t>(i)] = best_c;
            }
        });

        append_ext_ids_and_deleted_unlocked(ids, N);
        const int32_t base_id = ntotal;
        if (has_e8() && e8_c && e8_a) {
            e8_codes.vec().insert(e8_codes.vec().end(), e8_c, e8_c + static_cast<size_t>(N) * nb1);
            e8_alpha.vec().insert(e8_alpha.vec().end(), e8_a, e8_a + N);
        }
        if (has_fp16() && raw_fp16) {
            fp16_all.vec().insert(fp16_all.vec().end(), raw_fp16, raw_fp16 + static_cast<size_t>(N) * D);
        }
        for (int32_t i = 0; i < N; ++i) {
            auto& L = lists[static_cast<size_t>(assign[static_cast<size_t>(i)])];
            L.ids.push_back(base_id + i);
            L.packed4.insert(L.packed4.end(), p4 + static_cast<size_t>(i) * half, p4 + static_cast<size_t>(i + 1) * half);
            L.alpha4.push_back(a4[i]);
            if (use_apl() && b_apl) L.beta_apl.push_back(b_apl[i]);
            if (has_1bit() && p1 && a1) {
                L.packed1.insert(L.packed1.end(), p1 + static_cast<size_t>(i) * nb1, p1 + static_cast<size_t>(i + 1) * nb1);
                L.alpha1.push_back(a1[i]);
            }
        }
        ntotal += N;
    }

    void append_rotated_local_apl_unlocked(
        const float* y_rot, const float* s_scale, const uint16_t* raw_fp16,
        const int64_t* ids, int32_t N, int32_t n_threads
    ) {
        const int32_t D    = plan.eff_dim;
        const int32_t half = D >> 1;
        const int32_t nb1  = D >> 3;
        const int32_t C    = nlist;
        const float sqrt_d = std::sqrt(static_cast<float>(D));
        const float inv_d  = 1.0f / static_cast<float>(D);

        float lut16[16], mids[15];
        for (int k = 0; k < 16; ++k) lut16[k] = static_cast<float>(kLloyd4LutI8[k]) * kLutI8InvScale;
        for (int k = 0; k < 15; ++k) mids[k] = 0.5f * (lut16[k] + lut16[k + 1]);

        const bool do_1b = has_1bit();
        const bool do_e8 = has_e8();
        std::vector<int32_t> assign(static_cast<size_t>(N), 0);
        std::vector<uint8_t> tmp_p4(static_cast<size_t>(N) * half, 0);
        std::vector<uint16_t> tmp_a4(static_cast<size_t>(N), 0);
        std::vector<uint16_t> tmp_beta(static_cast<size_t>(N), 0);
        std::vector<uint8_t> tmp_p1(do_1b ? static_cast<size_t>(N) * nb1 : 0, 0);
        std::vector<uint16_t> tmp_a1(do_1b ? static_cast<size_t>(N) : 0, 0);
        std::vector<uint8_t> tmp_e8(do_e8 ? static_cast<size_t>(N) * nb1 : 0, 0);
        std::vector<uint16_t> tmp_ae8(do_e8 ? static_cast<size_t>(N) : 0, 0);

        const int32_t T = (n_threads <= 1 || N < 256) ? 1 : std::min<int32_t>(n_threads, 16);
        const float* c_base = centroids_rot.data();

        ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            const int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            const int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            std::vector<float> vbuf(static_cast<size_t>(D));
            std::vector<float> rbuf(do_e8 ? static_cast<size_t>(D) : 0);

            for (int32_t i = i0; i < i1; ++i) {
                const float si = (std::isfinite(s_scale[i]) && s_scale[i] > 0.0f) ? s_scale[i] : 0.0f;
                if (si <= 0.0f) { assign[static_cast<size_t>(i)] = 0; continue; }

                const float* y = y_rot + static_cast<size_t>(i) * D;
                int32_t best_c = 0;
                float best_s = -std::numeric_limits<float>::infinity();
                int32_t c = 0;
                for (; c + 4 <= C; c += 4) {
                    float s0, s1, s2, s3;
                    dot_fp32_4x(
                        c_base + static_cast<size_t>(c + 0) * D,
                        c_base + static_cast<size_t>(c + 1) * D,
                        c_base + static_cast<size_t>(c + 2) * D,
                        c_base + static_cast<size_t>(c + 3) * D,
                        y, D, s0, s1, s2, s3
                    );
                    if (s0 > best_s) { best_s = s0; best_c = c + 0; }
                    if (s1 > best_s) { best_s = s1; best_c = c + 1; }
                    if (s2 > best_s) { best_s = s2; best_c = c + 2; }
                    if (s3 > best_s) { best_s = s3; best_c = c + 3; }
                }
                for (; c < C; ++c) {
                    float s = dot_fp32(c_base + static_cast<size_t>(c) * D, y, D);
                    if (std::isfinite(s) && s > best_s) { best_s = s; best_c = c; }
                }
                assign[static_cast<size_t>(i)] = best_c;

                const float* mu = c_base + static_cast<size_t>(best_c) * D;
                float beta_ic = std::isfinite(best_s) ? std::max(-1.0f, std::min(1.0f, best_s)) : 0.0f;

                float rho2 = 0.0f;
                for (int32_t j = 0; j < D; ++j) {
                    float yj = std::isfinite(y[j]) ? y[j] : 0.0f;
                    float rj = yj - beta_ic * mu[j];
                    vbuf[static_cast<size_t>(j)] = rj;
                    rho2 += rj * rj;
                }
                float rho = std::sqrt(rho2);
                if (!std::isfinite(rho) || rho < 1e-7f) {
                    tmp_a4[static_cast<size_t>(i)] = 0u;
                    tmp_beta[static_cast<size_t>(i)] = f32_to_fp16_bits_clamped(si * beta_ic);
                    continue;
                }

                const float inv_rho = 1.0f / rho;
                uint8_t* p4 = tmp_p4.data() + static_cast<size_t>(i) * half;
                float dot_vz = 0.0f, dot_zz = 0.0f, dot_muz = 0.0f;

                for (int32_t j = 0; j < half; ++j) {
                    float v0 = vbuf[static_cast<size_t>(2 * j)] * inv_rho;
                    float v1 = vbuf[static_cast<size_t>(2 * j + 1)] * inv_rho;
                    vbuf[static_cast<size_t>(2 * j)] = v0;
                    vbuf[static_cast<size_t>(2 * j + 1)] = v1;

                    float z0 = v0 * sqrt_d, z1 = v1 * sqrt_d;
                    int c0 = 0;
                    c0 += (z0 > mids[c0 + 7]) ? 8 : 0;
                    c0 += (z0 > mids[c0 + 3]) ? 4 : 0;
                    c0 += (z0 > mids[c0 + 1]) ? 2 : 0;
                    c0 += (z0 > mids[c0 + 0]) ? 1 : 0;
                    int c1 = 0;
                    c1 += (z1 > mids[c1 + 7]) ? 8 : 0;
                    c1 += (z1 > mids[c1 + 3]) ? 4 : 0;
                    c1 += (z1 > mids[c1 + 1]) ? 2 : 0;
                    c1 += (z1 > mids[c1 + 0]) ? 1 : 0;

                    p4[j] = static_cast<uint8_t>(c0 | (c1 << 4));
                    float q0 = lut16[c0], q1 = lut16[c1];
                    dot_vz  += v0 * q0 + v1 * q1;
                    dot_zz  += q0 * q0 + q1 * q1;
                    dot_muz += mu[2 * j] * q0 + mu[2 * j + 1] * q1;
                }

                // Theorem 3(a)(ii) Unbiased inverse scale
                float a_lsq = (dot_zz > 1e-12f && std::isfinite(dot_vz)) ? (dot_vz / dot_zz) : 0.0f;
                float a_unit = a_lsq;
                if (dot_vz > 1e-6f && std::isfinite(dot_vz)) {
                    float a_unb = 1.0f / dot_vz;
                    if (std::isfinite(a_unb) && (a_lsq <= 0.0f || a_unb <= 4.0f * a_lsq)) {
                        a_unit = a_unb;
                    }
                }

                uint16_t a4_h = f32_to_fp16_bits_clamped(si * rho * a_unit);
                float gamma_q = fp16_bits_to_f32(a4_h);
                float beta_tilde = si * beta_ic - gamma_q * dot_muz;
                tmp_a4[static_cast<size_t>(i)]   = a4_h;
                tmp_beta[static_cast<size_t>(i)] = f32_to_fp16_bits_clamped(beta_tilde);

                if (do_1b) {
                    uint8_t* p1 = tmp_p1.data() + static_cast<size_t>(i) * nb1;
                    float l1_sum = 0.0f;
                    for (int32_t b = 0; b < nb1; ++b) {
                        const float* vb = vbuf.data() + (b << 3);
                        uint8_t byte = 0;
                        for (int bit = 0; bit < 8; ++bit) {
                            float val = vb[bit];
                            if (val >= 0.0f) { byte |= static_cast<uint8_t>(1u << (7 - bit)); l1_sum += val; }
                            else { l1_sum -= val; }
                        }
                        p1[b] = byte;
                    }
                    tmp_a1[static_cast<size_t>(i)] = f32_to_fp16_bits_clamped((l1_sum * inv_d) * rho * si);
                }

                if (do_e8) {
                    const float a_u_eff = (si * rho > 1e-12f) ? (gamma_q / (si * rho)) : a_unit;
                    float dot_rmu = 0.0f;
                    for (int32_t j = 0; j < half; ++j) {
                        uint8_t b = p4[j];
                        float r0 = vbuf[static_cast<size_t>(2 * j)]     - a_u_eff * lut16[b & 0x0F];
                        float r1 = vbuf[static_cast<size_t>(2 * j + 1)] - a_u_eff * lut16[b >> 4];
                        rbuf[static_cast<size_t>(2 * j)]     = r0;
                        rbuf[static_cast<size_t>(2 * j + 1)] = r1;
                        dot_rmu += r0 * mu[2 * j] + r1 * mu[2 * j + 1];
                    }
                    for (int32_t j = 0; j < D; ++j) rbuf[static_cast<size_t>(j)] -= dot_rmu * mu[j];
                    uint8_t* dst = tmp_e8.data() + static_cast<size_t>(i) * nb1;
                    float sum_dot = 0.0f;
                    for (int32_t blk = 0; blk < nb1; ++blk) {
                        float dv = 0.0f;
                        dst[blk] = e8_nearest_root_8d(rbuf.data() + (blk << 3), dv);
                        sum_dot += dv;
                    }
                    float dot_mu_e8 = e8_dot_vec(dst, mu, nb1);
                    float e8_perp_norm2 = std::max(1.0f, static_cast<float>(nb1) - dot_mu_e8 * dot_mu_e8);
                    tmp_ae8[static_cast<size_t>(i)] = f32_to_fp16_bits_clamped((sum_dot / e8_perp_norm2) * rho * si);
                }
            }
        });

        append_ext_ids_and_deleted_unlocked(ids, N);
        const int32_t base_id = ntotal;
        if (do_e8) {
            e8_codes.vec().insert(e8_codes.vec().end(), tmp_e8.begin(), tmp_e8.end());
            e8_alpha.vec().insert(e8_alpha.vec().end(), tmp_ae8.begin(), tmp_ae8.end());
        }
        if (has_fp16() && raw_fp16) {
            fp16_all.vec().insert(fp16_all.vec().end(), raw_fp16, raw_fp16 + static_cast<size_t>(N) * D);
        }
        for (int32_t i = 0; i < N; ++i) {
            auto& L = lists[static_cast<size_t>(assign[static_cast<size_t>(i)])];
            L.ids.push_back(base_id + i);
            const uint8_t* p4 = tmp_p4.data() + static_cast<size_t>(i) * half;
            L.packed4.insert(L.packed4.end(), p4, p4 + half);
            L.alpha4.push_back(tmp_a4[static_cast<size_t>(i)]);
            L.beta_apl.push_back(tmp_beta[static_cast<size_t>(i)]);
            if (do_1b) {
                const uint8_t* p1 = tmp_p1.data() + static_cast<size_t>(i) * nb1;
                L.packed1.insert(L.packed1.end(), p1, p1 + nb1);
                L.alpha1.push_back(tmp_a1[static_cast<size_t>(i)]);
            }
        }
        ntotal += N;
    }

    // Coarse top-`probe_eff` centroid selection using `dot_fp32_4x`
    void compute_top_probes_unlocked(
        const float* q_rot, int32_t probe_eff, std::vector<ScoreIdx>& c_scores
    ) const {
        const int32_t D = plan.eff_dim;
        const float* c_base = centroids_rot.data();
        c_scores.resize(static_cast<size_t>(nlist));
        int32_t c = 0;
        for (; c + 4 <= nlist; c += 4) {
            float s0, s1, s2, s3;
            dot_fp32_4x(
                c_base + static_cast<size_t>(c + 0) * D,
                c_base + static_cast<size_t>(c + 1) * D,
                c_base + static_cast<size_t>(c + 2) * D,
                c_base + static_cast<size_t>(c + 3) * D,
                q_rot, D, s0, s1, s2, s3
            );
            c_scores[static_cast<size_t>(c + 0)] = {std::isfinite(s0) ? s0 : -FLT_MAX, c + 0};
            c_scores[static_cast<size_t>(c + 1)] = {std::isfinite(s1) ? s1 : -FLT_MAX, c + 1};
            c_scores[static_cast<size_t>(c + 2)] = {std::isfinite(s2) ? s2 : -FLT_MAX, c + 2};
            c_scores[static_cast<size_t>(c + 3)] = {std::isfinite(s3) ? s3 : -FLT_MAX, c + 3};
        }
        for (; c < nlist; ++c) {
            float sc = dot_fp32(c_base + static_cast<size_t>(c) * D, q_rot, D);
            c_scores[static_cast<size_t>(c)] = {std::isfinite(sc) ? sc : -FLT_MAX, c};
        }
        if (probe_eff < nlist) {
            std::nth_element(
                c_scores.begin(), c_scores.begin() + probe_eff, c_scores.end(),
                [](const ScoreIdx& a, const ScoreIdx& b) { return is_better_candidate(a, b); }
            );
        }
    }

    void finalize_ivf_rerank_unlocked(
        IvfQueue& merged,
        const float* q_rot,
        const float* q_raw,
        float rq_perp,
        float out_mul,
        const ScoreIdx* probe_table, // [probe_eff]: (p_c, cid)
        int32_t probe_eff,
        int32_t top_k,
        bool do_rerank,
        bool force_internal_id,
        int64_t* out_ids,
        float* out_scores
    ) const {
        const int32_t D    = plan.eff_dim;
        const int32_t rdim = plan.raw_dim;
        const int32_t nb1  = D >> 3;
        const bool local_on = use_local_apl();

        if (do_rerank && !merged.empty() && (has_fp16() || has_e8())) {
            std::vector<IvfCand> cands;
            cands.reserve(merged.size());
            while (!merged.empty()) { cands.push_back(merged.top()); merged.pop(); }

            TopKQueue final_pq;
            if (has_fp16() && q_raw != nullptr && fp16_all.size() >= static_cast<size_t>(ntotal) * D) {
                const uint16_t* fp16_base = fp16_all.data();
                for (const auto& c : cands) {
                    float ex = dot_fp16_f32(fp16_base + static_cast<size_t>(c.id) * D, q_raw, rdim);
                    push_topk_safe(final_pq, top_k, ex, c.id);
                }
            } else if (has_e8() && q_rot != nullptr && e8_alpha.size() >= static_cast<size_t>(ntotal)) {
                std::vector<float> adc(static_cast<size_t>(nb1) * 240);
                e8_build_adc_lut(q_rot, D, adc.data());
                const uint8_t* e8_base = e8_codes.data();
                const uint16_t* ae8_base = e8_alpha.data();
                const float* c_base = centroids_rot.data();
                const int32_t half = D >> 1;
                for (const auto& c : cands) {
                    const uint8_t* e8_ptr = e8_base + static_cast<size_t>(c.id) * nb1;
                    float raw_dot = e8_dot_adc(e8_ptr, adc.data(), nb1);
                    if (probe_table != nullptr && c.p_idx >= 0 && c.p_idx < probe_eff) {
                        const int32_t cid = probe_table[c.p_idx].second;
                        if (local_on) {
                            const float p_c = probe_table[c.p_idx].first;
                            raw_dot -= p_c * e8_dot_vec(e8_ptr, c_base + static_cast<size_t>(cid) * D, nb1);
                        } else if (c.slot >= 0) {
                            const ClusterSpan sp = cluster_span(cid);
                            if (c.slot < sp.len && sp.packed4 != nullptr) {
                                raw_dot -= e8_orth_corr_packed4(
                                    e8_ptr, sp.packed4 + static_cast<size_t>(c.slot) * half, q_rot, nb1
                                );
                            }
                        }
                    }
                    float e8_sc = raw_dot * fp16_bits_to_f32(ae8_base[c.id]) * rq_perp;
                    push_topk_safe(final_pq, top_k, c.score + e8_sc, c.id);
                }
            } else {
                for (const auto& c : cands) push_topk_safe(final_pq, top_k, c.score, c.id);
            }

            const int32_t k = static_cast<int32_t>(final_pq.size());
            for (int32_t pos = k - 1; pos >= 0; --pos) {
                out_scores[pos] = final_pq.top().first * out_mul;
                out_ids[pos]    = map_ext_id(final_pq.top().second, force_internal_id);
                final_pq.pop();
            }
            for (int32_t pos = k; pos < top_k; ++pos) {
                out_ids[pos] = -1;
                out_scores[pos] = -std::numeric_limits<float>::infinity();
            }
            return;
        }

        while (static_cast<int32_t>(merged.size()) > top_k) merged.pop();
        const int32_t k = static_cast<int32_t>(merged.size());
        for (int32_t pos = k - 1; pos >= 0; --pos) {
            out_scores[pos] = merged.top().score * out_mul;
            out_ids[pos]    = map_ext_id(merged.top().id, force_internal_id);
            merged.pop();
        }
        for (int32_t pos = k; pos < top_k; ++pos) {
            out_ids[pos] = -1;
            out_scores[pos] = -std::numeric_limits<float>::infinity();
        }
    }

    void search_core_one_unlocked(
        const float* q_rot, const int8_t* q_lo_ptr, const int8_t* q_hi_ptr,
        const uint8_t* q_p1, const float* q_raw, float q_scale,
        float bq_f32, float rq_perp, float q_amp_1b, float out_mul,
        int32_t probe_eff, int32_t top_k, int32_t prefilter_1bit_m, int32_t rerank_k,
        const BitsetView& bv, int32_t n_threads,
        std::vector<ScoreIdx>& c_scores,
        int64_t* out_ids, float* out_scores, bool force_internal_id = false
    ) const {
        compute_top_probes_unlocked(q_rot, probe_eff, c_scores);
        const ScoreIdx* c_scores_ptr = c_scores.data();

        const int32_t D    = plan.eff_dim;
        const int32_t half = D >> 1;
        const int32_t nb1  = D >> 3;
        const float inv_D  = 1.0f / static_cast<float>(D);
        const bool do_rerank = (rerank_k > 0) && (has_fp16() || has_e8());
        const int32_t pool_k = do_rerank ? std::min<int32_t>(std::max<int32_t>(rerank_k, top_k), ntotal)
                                         : std::min<int32_t>(top_k, ntotal);
        const bool local_on = use_local_apl();
        const bool do_1b    = (prefilter_1bit_m > 0) && has_1bit() && (q_p1 != nullptr || local_on);
        const bool apl_on   = use_apl() || local_on;
        const bool filtered = bv.has_filter();
        const float gscale  = q_scale * kLutI8InvScale * rq_perp;

        auto scan_one_list = [&](int32_t p_idx, int32_t cid, float p_c, IvfQueue& pq) {
            const ClusterSpan sp = cluster_span(cid);
            if (sp.len <= 0) return;
            const float b_mul = local_on ? (p_c * rq_perp) : bq_f32;

            if (filtered) {
                float worst = (static_cast<int32_t>(pq.size()) >= pool_k) ? pq.top().score : -FLT_MAX;
                bool full = (static_cast<int32_t>(pq.size()) >= pool_k);
                for (int32_t s = 0; s < sp.len; ++s) {
                    const int32_t id = sp.ids[s];
                    if (!bv.is_allowed(id)) continue; // 0.3ns bit check skips dot_sph4_i8!
                    int32_t idot = dot_sph4_i8(sp.packed4 + static_cast<size_t>(s) * half, q_lo_ptr, q_hi_ptr, half);
                    float sc = static_cast<float>(idot) * (fp16_bits_to_f32(sp.alpha4[s]) * gscale);
                    if (apl_on && sp.beta) sc += b_mul * fp16_bits_to_f32(sp.beta[s]);
                    if (!full || sc >= worst) {
                        push_ivf_cand(pq, pool_k, sc, id, p_idx, s);
                        full = (static_cast<int32_t>(pq.size()) >= pool_k);
                        if (full) worst = pq.top().score;
                    }
                }
                return;
            }

            if (do_1b && sp.len > prefilter_1bit_m && sp.packed1 && sp.alpha1) {
                TopKQueue stage1;
                if (local_on) {
                    // Eliminate centroid leakage in Local-APL 1-bit prefilter by packing `q_rot - p_c * mu_c`
                    std::vector<float> q_loc(static_cast<size_t>(D));
                    std::vector<uint8_t> q_p1_loc(static_cast<size_t>(nb1));
                    const float* mu_c = centroids_rot.data() + static_cast<size_t>(cid) * D;
                    for (int32_t j = 0; j < D; ++j) q_loc[static_cast<size_t>(j)] = q_rot[j] - p_c * mu_c[j];
                    const float q_amp_loc = rq_perp * pack_query_1bit_and_amp(q_loc.data(), D, q_p1_loc.data());
                    for (int32_t s = 0; s < sp.len; ++s) {
                        int32_t ham = hamming_match_1bit(sp.packed1 + static_cast<size_t>(s) * nb1, q_p1_loc.data(), nb1);
                        float sc1 = eval_1bit_transverse_score(sp.alpha1[s], q_amp_loc, D - (ham << 1), inv_D);
                        if (apl_on && sp.beta) sc1 += b_mul * fp16_bits_to_f32(sp.beta[s]);
                        push_topk_safe(stage1, prefilter_1bit_m, sc1, s);
                    }
                } else {
                    for (int32_t s = 0; s < sp.len; ++s) {
                        int32_t ham = hamming_match_1bit(sp.packed1 + static_cast<size_t>(s) * nb1, q_p1, nb1);
                        float sc1 = eval_1bit_transverse_score(sp.alpha1[s], q_amp_1b, D - (ham << 1), inv_D);
                        if (apl_on && sp.beta) sc1 += b_mul * fp16_bits_to_f32(sp.beta[s]);
                        push_topk_safe(stage1, prefilter_1bit_m, sc1, s);
                    }
                }
                while (!stage1.empty()) {
                    int32_t s = stage1.top().second;
                    stage1.pop();
                    int32_t idot = dot_sph4_i8(sp.packed4 + static_cast<size_t>(s) * half, q_lo_ptr, q_hi_ptr, half);
                    float sc = static_cast<float>(idot) * (fp16_bits_to_f32(sp.alpha4[s]) * gscale);
                    if (apl_on && sp.beta) sc += b_mul * fp16_bits_to_f32(sp.beta[s]);
                    push_ivf_cand(pq, pool_k, sc, sp.ids[s], p_idx, s);
                }
                return;
            }

            float worst = (static_cast<int32_t>(pq.size()) >= pool_k) ? pq.top().score : -FLT_MAX;
            bool full = (static_cast<int32_t>(pq.size()) >= pool_k);
            int32_t s = 0;
            for (; s + 4 <= sp.len; s += 4) {
                if (s + 8 <= sp.len) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(sp.packed4 + static_cast<size_t>(s + 4) * half, 0, 1);
                    __builtin_prefetch(sp.packed4 + static_cast<size_t>(s + 5) * half, 0, 1);
                    __builtin_prefetch(sp.packed4 + static_cast<size_t>(s + 6) * half, 0, 1);
                    __builtin_prefetch(sp.packed4 + static_cast<size_t>(s + 7) * half, 0, 1);
#endif
                }
                int32_t d0, d1, d2, d3;
                dot_sph4_i8_4x(
                    sp.packed4 + static_cast<size_t>(s + 0) * half,
                    sp.packed4 + static_cast<size_t>(s + 1) * half,
                    sp.packed4 + static_cast<size_t>(s + 2) * half,
                    sp.packed4 + static_cast<size_t>(s + 3) * half,
                    q_lo_ptr, q_hi_ptr, half, d0, d1, d2, d3
                );
                float s0 = static_cast<float>(d0) * (fp16_bits_to_f32(sp.alpha4[s + 0]) * gscale);
                float s1 = static_cast<float>(d1) * (fp16_bits_to_f32(sp.alpha4[s + 1]) * gscale);
                float s2 = static_cast<float>(d2) * (fp16_bits_to_f32(sp.alpha4[s + 2]) * gscale);
                float s3 = static_cast<float>(d3) * (fp16_bits_to_f32(sp.alpha4[s + 3]) * gscale);
                if (apl_on && sp.beta) {
                    s0 += b_mul * fp16_bits_to_f32(sp.beta[s + 0]);
                    s1 += b_mul * fp16_bits_to_f32(sp.beta[s + 1]);
                    s2 += b_mul * fp16_bits_to_f32(sp.beta[s + 2]);
                    s3 += b_mul * fp16_bits_to_f32(sp.beta[s + 3]);
                }
                if (!full || s0 >= worst) { push_ivf_cand(pq, pool_k, s0, sp.ids[s + 0], p_idx, s + 0); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().score; }
                if (!full || s1 >= worst) { push_ivf_cand(pq, pool_k, s1, sp.ids[s + 1], p_idx, s + 1); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().score; }
                if (!full || s2 >= worst) { push_ivf_cand(pq, pool_k, s2, sp.ids[s + 2], p_idx, s + 2); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().score; }
                if (!full || s3 >= worst) { push_ivf_cand(pq, pool_k, s3, sp.ids[s + 3], p_idx, s + 3); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().score; }
            }
            for (; s < sp.len; ++s) {
                int32_t idot = dot_sph4_i8(sp.packed4 + static_cast<size_t>(s) * half, q_lo_ptr, q_hi_ptr, half);
                float sc = static_cast<float>(idot) * (fp16_bits_to_f32(sp.alpha4[s]) * gscale);
                if (apl_on && sp.beta) sc += b_mul * fp16_bits_to_f32(sp.beta[s]);
                if (!full || sc >= worst) {
                    push_ivf_cand(pq, pool_k, sc, sp.ids[s], p_idx, s);
                    full = (static_cast<int32_t>(pq.size()) >= pool_k);
                    if (full) worst = pq.top().score;
                }
            }
        };

        IvfQueue merged;
        const int32_t T = (n_threads <= 1 || probe_eff <= 2) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), probe_eff);
        if (T <= 1) {
            for (int32_t p = 0; p < probe_eff; ++p) {
                scan_one_list(p, c_scores_ptr[p].second, c_scores_ptr[p].first, merged);
            }
        } else {
            std::vector<std::vector<IvfCand>> locals(static_cast<size_t>(T));
            std::atomic<int32_t> next_p{0};
            ThreadPool::instance().parallel_for(T, [&](int32_t t) {
                IvfQueue lpq;
                while (true) {
                    int32_t p = next_p.fetch_add(1, std::memory_order_relaxed);
                    if (p >= probe_eff) break;
                    scan_one_list(p, c_scores_ptr[p].second, c_scores_ptr[p].first, lpq);
                }
                locals[static_cast<size_t>(t)].reserve(lpq.size());
                while (!lpq.empty()) { locals[static_cast<size_t>(t)].push_back(lpq.top()); lpq.pop(); }
            });
            for (int32_t t = 0; t < T; ++t) {
                for (const auto& item : locals[static_cast<size_t>(t)]) {
                    push_ivf_cand(merged, pool_k, item.score, item.id, item.p_idx, item.slot);
                }
            }
        }

        int32_t probe_table_len = probe_eff;
        if (filtered && static_cast<int32_t>(merged.size()) < pool_k && probe_eff < nlist) {
            // Deleted-cluster crater / sparse-filter expansion: scan remaining centroids in cosine order
            std::sort(
                c_scores.begin() + probe_eff, c_scores.end(),
                [](const ScoreIdx& a, const ScoreIdx& b) { return is_better_candidate(a, b); }
            );
            for (int32_t p = probe_eff; p < nlist && static_cast<int32_t>(merged.size()) < pool_k; ++p) {
                scan_one_list(p, c_scores_ptr[p].second, c_scores_ptr[p].first, merged);
                probe_table_len = p + 1;
            }
        }

        finalize_ivf_rerank_unlocked(
            merged, q_rot, q_raw, rq_perp, out_mul, c_scores_ptr, probe_table_len,
            top_k, do_rerank, force_internal_id, out_ids, out_scores
        );
    }

    void search_single_query_major_unlocked(
        const float* q_in, int32_t top_k, int32_t probe_eff,
        int32_t prefilter_1bit_m, int32_t rerank_k, const BitsetView& bv, int32_t n_threads,
        PreparedQueryScratch& qs, std::vector<ScoreIdx>& c_scores,
        int64_t* out_ids, float* out_scores
    ) const {
        const bool local_on = use_local_apl();
        const bool global_apl = use_apl() && !local_on && !mu_pole.empty();
        const bool need_1b = (prefilter_1bit_m > 0) && has_1bit();

        prepare_raw_query_cpp(
            q_in, plan, metric, global_apl, local_on,
            global_apl ? mu_pole.data() : nullptr, need_1b, qs
        );
        const float out_mul = (metric == Metric::kMips) ? mips_norm_scale : 1.0f;
        search_core_one_unlocked(
            qs.q_rot.data(), qs.q_lo.data(), qs.q_hi.data(),
            need_1b ? qs.q_p1.data() : nullptr, qs.q_pad.data(),
            qs.q_scale, qs.bq, qs.rq_perp, qs.q_amp_1b, out_mul,
            probe_eff, top_k, prefilter_1bit_m, rerank_k,
            bv, n_threads, c_scores, out_ids, out_scores, false
        );
    }

    // List-Major Inverted Bucketing + `dot_sph4_2v_4q` Zero-Unpack SDOT Micro-GEMM!
    void search_batch_list_major_unlocked(
        const float* Q_raw,
        int32_t nq,
        int32_t top_k,
        int32_t probe_eff,
        int32_t rerank_k,
        int32_t n_threads,
        int64_t* out_ids,
        float* out_scores
    ) const {
        const int32_t rdim = plan.raw_dim;
        const int32_t D    = plan.eff_dim;
        const int32_t half = D >> 1;
        const bool local_on   = use_local_apl();
        const bool global_apl = use_apl() && !local_on && !mu_pole.empty();
        const bool apl_on     = use_apl() || local_on;
        const bool do_rerank  = (rerank_k > 0) && (has_fp16() || has_e8());
        const int32_t pool_k  = do_rerank ? std::min<int32_t>(std::max<int32_t>(rerank_k, top_k), ntotal)
                                          : std::min<int32_t>(top_k, ntotal);
        const int32_t T = (n_threads <= 1) ? 1 : std::min<int32_t>(n_threads, 16);

        // 1. Parallel query rotation, i8 split, and coarse top-`probe_eff` selection
        std::vector<float>   Q_rot(static_cast<size_t>(nq) * D);
        std::vector<int8_t>  Q_lo(static_cast<size_t>(nq) * half);
        std::vector<int8_t>  Q_hi(static_cast<size_t>(nq) * half);
        std::vector<float>   Q_gscale(static_cast<size_t>(nq));
        std::vector<float>   Q_bq(static_cast<size_t>(nq));
        std::vector<float>   Q_rq(static_cast<size_t>(nq));
        std::vector<float>   Q_pad((do_rerank && has_fp16()) ? static_cast<size_t>(nq) * D : 0);
        std::vector<ScoreIdx> Q_probes(static_cast<size_t>(nq) * probe_eff);

        const int32_t T_q = std::min<int32_t>(T, nq);
        ThreadPool::instance().parallel_for(T_q, [&](int32_t t) {
            const int32_t q0 = static_cast<int32_t>((static_cast<int64_t>(nq) * t) / T_q);
            const int32_t q1 = static_cast<int32_t>((static_cast<int64_t>(nq) * (t + 1)) / T_q);
            PreparedQueryScratch qs;
            std::vector<ScoreIdx> c_scores;
            for (int32_t q = q0; q < q1; ++q) {
                prepare_raw_query_cpp(
                    Q_raw + static_cast<size_t>(q) * rdim, plan, metric,
                    global_apl, local_on, global_apl ? mu_pole.data() : nullptr, false, qs
                );
                std::memcpy(Q_rot.data() + static_cast<size_t>(q) * D, qs.q_rot.data(), static_cast<size_t>(D) * sizeof(float));
                std::memcpy(Q_lo.data()  + static_cast<size_t>(q) * half, qs.q_lo.data(), static_cast<size_t>(half));
                std::memcpy(Q_hi.data()  + static_cast<size_t>(q) * half, qs.q_hi.data(), static_cast<size_t>(half));
                Q_gscale[static_cast<size_t>(q)] = qs.q_scale * kLutI8InvScale * qs.rq_perp;
                Q_bq[static_cast<size_t>(q)]     = qs.bq;
                Q_rq[static_cast<size_t>(q)]     = qs.rq_perp;
                if (!Q_pad.empty()) {
                    std::memcpy(Q_pad.data() + static_cast<size_t>(q) * D, qs.q_pad.data(), static_cast<size_t>(D) * sizeof(float));
                }
                compute_top_probes_unlocked(qs.q_rot.data(), probe_eff, c_scores);
                std::copy_n(c_scores.begin(), probe_eff, Q_probes.begin() + static_cast<size_t>(q) * probe_eff);
            }
        });

        // 2. Two-pass zero-allocation CSR counting sort by inverted cluster `c`
        struct BucketEntry {
            int32_t q_id;
            int32_t p_idx;
            float   b_mul;
        };
        std::vector<size_t> bucket_off(static_cast<size_t>(nlist) + 1, 0);
        const size_t total_pairs = static_cast<size_t>(nq) * static_cast<size_t>(probe_eff);
        for (size_t idx = 0; idx < total_pairs; ++idx) {
            const int32_t cid = Q_probes[idx].second;
            bucket_off[static_cast<size_t>(cid) + 1] += 1;
        }
        for (int32_t c = 0; c < nlist; ++c) {
            bucket_off[static_cast<size_t>(c) + 1] += bucket_off[static_cast<size_t>(c)];
        }
        std::vector<size_t> write_pos = bucket_off;
        std::vector<BucketEntry> bucket_entries(total_pairs);
        for (int32_t q = 0; q < nq; ++q) {
            const ScoreIdx* pr = Q_probes.data() + static_cast<size_t>(q) * probe_eff;
            const float rq = Q_rq[static_cast<size_t>(q)];
            const float bq = Q_bq[static_cast<size_t>(q)];
            for (int32_t p = 0; p < probe_eff; ++p) {
                const int32_t cid = pr[p].second;
                const float b_mul = local_on ? (pr[p].first * rq) : (apl_on ? bq : 0.0f);
                const size_t dst = write_pos[static_cast<size_t>(cid)]++;
                bucket_entries[dst] = BucketEntry{q, p, b_mul};
            }
        }

        // Collect non-empty active clusters for dynamic load-balancing
        std::vector<int32_t> active_clusters;
        active_clusters.reserve(static_cast<size_t>(nlist));
        for (int32_t c = 0; c < nlist; ++c) {
            if (bucket_off[static_cast<size_t>(c) + 1] > bucket_off[static_cast<size_t>(c)] &&
                cluster_span(c).len > 0) {
                active_clusters.push_back(c);
            }
        }

        // 3. Parallel List-Major `2v x 4q` Micro-GEMM scan
        const int32_t T_scan = std::min<int32_t>(T, std::max<int32_t>(1, static_cast<int32_t>(active_clusters.size())));
        std::vector<std::vector<IvfQueue>> thread_pqs(
            static_cast<size_t>(T_scan), std::vector<IvfQueue>(static_cast<size_t>(nq))
        );
        std::atomic<int32_t> next_ac{0};

        ThreadPool::instance().parallel_for(T_scan, [&](int32_t t) {
            auto& lpqs = thread_pqs[static_cast<size_t>(t)];
            const int32_t n_ac = static_cast<int32_t>(active_clusters.size());
            while (true) {
                const int32_t ac_idx = next_ac.fetch_add(1, std::memory_order_relaxed);
                if (ac_idx >= n_ac) break;
                const int32_t cid = active_clusters[static_cast<size_t>(ac_idx)];
                const ClusterSpan sp = cluster_span(cid);
                const size_t b0  = bucket_off[static_cast<size_t>(cid)];
                const size_t b1  = bucket_off[static_cast<size_t>(cid) + 1];
                const int32_t m  = static_cast<int32_t>(b1 - b0);
                const BucketEntry* ents = bucket_entries.data() + b0;

                int32_t u = 0;
                // 4-query Micro-GEMM tile: decodes each 4-bit vector ONCE across 4 queries!
                for (; u + 4 <= m; u += 4) {
                    const int32_t qids[4]  = {ents[u+0].q_id,  ents[u+1].q_id,  ents[u+2].q_id,  ents[u+3].q_id};
                    const int32_t pidxs[4] = {ents[u+0].p_idx, ents[u+1].p_idx, ents[u+2].p_idx, ents[u+3].p_idx};
                    const float   bmuls[4] = {ents[u+0].b_mul, ents[u+1].b_mul, ents[u+2].b_mul, ents[u+3].b_mul};
                    const float   gscs[4]  = {Q_gscale[qids[0]], Q_gscale[qids[1]], Q_gscale[qids[2]], Q_gscale[qids[3]]};

                    const int8_t* ql0 = Q_lo.data() + static_cast<size_t>(qids[0]) * half;
                    const int8_t* qh0 = Q_hi.data() + static_cast<size_t>(qids[0]) * half;
                    const int8_t* ql1 = Q_lo.data() + static_cast<size_t>(qids[1]) * half;
                    const int8_t* qh1 = Q_hi.data() + static_cast<size_t>(qids[1]) * half;
                    const int8_t* ql2 = Q_lo.data() + static_cast<size_t>(qids[2]) * half;
                    const int8_t* qh2 = Q_hi.data() + static_cast<size_t>(qids[2]) * half;
                    const int8_t* ql3 = Q_lo.data() + static_cast<size_t>(qids[3]) * half;
                    const int8_t* qh3 = Q_hi.data() + static_cast<size_t>(qids[3]) * half;

                    IvfQueue* pqs[4] = {&lpqs[qids[0]], &lpqs[qids[1]], &lpqs[qids[2]], &lpqs[qids[3]]};
                    bool full[4];
                    float worst[4];
                    for (int k = 0; k < 4; ++k) {
                        full[k]  = (static_cast<int32_t>(pqs[k]->size()) >= pool_k);
                        worst[k] = full[k] ? pqs[k]->top().score : -FLT_MAX;
                    }

                    int32_t s = 0;
                    for (; s + 2 <= sp.len; s += 2) {
                        int32_t dots[2][4];
                        dot_sph4_2v_4q(
                            sp.packed4 + static_cast<size_t>(s + 0) * half,
                            sp.packed4 + static_cast<size_t>(s + 1) * half,
                            ql0, qh0, ql1, qh1, ql2, qh2, ql3, qh3,
                            half, dots
                        );
                        for (int r = 0; r < 2; ++r) {
                            const int32_t idx_s = s + r;
                            const int32_t id = sp.ids[idx_s];
                            const float a = fp16_bits_to_f32(sp.alpha4[idx_s]);
                            const float b = (apl_on && sp.beta) ? fp16_bits_to_f32(sp.beta[idx_s]) : 0.0f;
                            for (int k = 0; k < 4; ++k) {
                                float sc = static_cast<float>(dots[r][k]) * (a * gscs[k]) + bmuls[k] * b;
                                if (!full[k] || sc >= worst[k]) {
                                    push_ivf_cand(*pqs[k], pool_k, sc, id, pidxs[k], idx_s);
                                    full[k] = (static_cast<int32_t>(pqs[k]->size()) >= pool_k);
                                    if (full[k]) worst[k] = pqs[k]->top().score;
                                }
                            }
                        }
                    }
                    for (; s < sp.len; ++s) {
                        const int32_t id = sp.ids[s];
                        const float a = fp16_bits_to_f32(sp.alpha4[s]);
                        const float b = (apl_on && sp.beta) ? fp16_bits_to_f32(sp.beta[s]) : 0.0f;
                        const uint8_t* rp = sp.packed4 + static_cast<size_t>(s) * half;
                        const int8_t* qls[4] = {ql0, ql1, ql2, ql3};
                        const int8_t* qhs[4] = {qh0, qh1, qh2, qh3};
                        for (int k = 0; k < 4; ++k) {
                            int32_t d = dot_sph4_i8(rp, qls[k], qhs[k], half);
                            float sc = static_cast<float>(d) * (a * gscs[k]) + bmuls[k] * b;
                            if (!full[k] || sc >= worst[k]) {
                                push_ivf_cand(*pqs[k], pool_k, sc, id, pidxs[k], s);
                                full[k] = (static_cast<int32_t>(pqs[k]->size()) >= pool_k);
                                if (full[k]) worst[k] = pqs[k]->top().score;
                            }
                        }
                    }
                }

                // Remaining 1..3 queries in cluster `cid` via `dot_sph4_i8_4x`
                for (; u < m; ++u) {
                    const int32_t q     = ents[u].q_id;
                    const int32_t p_idx = ents[u].p_idx;
                    const float   b_mul = ents[u].b_mul;
                    const float   gsc   = Q_gscale[q];
                    const int8_t* ql    = Q_lo.data() + static_cast<size_t>(q) * half;
                    const int8_t* qh    = Q_hi.data() + static_cast<size_t>(q) * half;
                    IvfQueue& pq        = lpqs[q];
                    bool full           = (static_cast<int32_t>(pq.size()) >= pool_k);
                    float worst         = full ? pq.top().score : -FLT_MAX;

                    int32_t s = 0;
                    for (; s + 4 <= sp.len; s += 4) {
                        int32_t d0, d1, d2, d3;
                        dot_sph4_i8_4x(
                            sp.packed4 + static_cast<size_t>(s + 0) * half,
                            sp.packed4 + static_cast<size_t>(s + 1) * half,
                            sp.packed4 + static_cast<size_t>(s + 2) * half,
                            sp.packed4 + static_cast<size_t>(s + 3) * half,
                            ql, qh, half, d0, d1, d2, d3
                        );
                        float s0 = static_cast<float>(d0) * (fp16_bits_to_f32(sp.alpha4[s + 0]) * gsc);
                        float s1 = static_cast<float>(d1) * (fp16_bits_to_f32(sp.alpha4[s + 1]) * gsc);
                        float s2 = static_cast<float>(d2) * (fp16_bits_to_f32(sp.alpha4[s + 2]) * gsc);
                        float s3 = static_cast<float>(d3) * (fp16_bits_to_f32(sp.alpha4[s + 3]) * gsc);
                        if (apl_on && sp.beta) {
                            s0 += b_mul * fp16_bits_to_f32(sp.beta[s + 0]);
                            s1 += b_mul * fp16_bits_to_f32(sp.beta[s + 1]);
                            s2 += b_mul * fp16_bits_to_f32(sp.beta[s + 2]);
                            s3 += b_mul * fp16_bits_to_f32(sp.beta[s + 3]);
                        }
                        if (!full || s0 >= worst) { push_ivf_cand(pq, pool_k, s0, sp.ids[s + 0], p_idx, s + 0); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().score; }
                        if (!full || s1 >= worst) { push_ivf_cand(pq, pool_k, s1, sp.ids[s + 1], p_idx, s + 1); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().score; }
                        if (!full || s2 >= worst) { push_ivf_cand(pq, pool_k, s2, sp.ids[s + 2], p_idx, s + 2); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().score; }
                        if (!full || s3 >= worst) { push_ivf_cand(pq, pool_k, s3, sp.ids[s + 3], p_idx, s + 3); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().score; }
                    }
                    for (; s < sp.len; ++s) {
                        int32_t d = dot_sph4_i8(sp.packed4 + static_cast<size_t>(s) * half, ql, qh, half);
                        float sc = static_cast<float>(d) * (fp16_bits_to_f32(sp.alpha4[s]) * gsc);
                        if (apl_on && sp.beta) sc += b_mul * fp16_bits_to_f32(sp.beta[s]);
                        if (!full || sc >= worst) {
                            push_ivf_cand(pq, pool_k, sc, sp.ids[s], p_idx, s);
                            full = (static_cast<int32_t>(pq.size()) >= pool_k);
                            if (full) worst = pq.top().score;
                        }
                    }
                }
            }
        });

        // 4. Parallel per-query merge + optional E8-240 / FP16 rerank
        const float out_mul = (metric == Metric::kMips) ? mips_norm_scale : 1.0f;
        ThreadPool::instance().parallel_for(T_q, [&](int32_t t) {
            const int32_t q0 = static_cast<int32_t>((static_cast<int64_t>(nq) * t) / T_q);
            const int32_t q1 = static_cast<int32_t>((static_cast<int64_t>(nq) * (t + 1)) / T_q);
            for (int32_t q = q0; q < q1; ++q) {
                IvfQueue merged = std::move(thread_pqs[0][static_cast<size_t>(q)]);
                for (int32_t ts = 1; ts < T_scan; ++ts) {
                    auto& src = thread_pqs[static_cast<size_t>(ts)][static_cast<size_t>(q)];
                    while (!src.empty()) {
                        const auto c = src.top();
                        src.pop();
                        push_ivf_cand(merged, pool_k, c.score, c.id, c.p_idx, c.slot);
                    }
                }
                finalize_ivf_rerank_unlocked(
                    merged,
                    Q_rot.data() + static_cast<size_t>(q) * D,
                    Q_pad.empty() ? nullptr : (Q_pad.data() + static_cast<size_t>(q) * D),
                    Q_rq[static_cast<size_t>(q)], out_mul,
                    Q_probes.data() + static_cast<size_t>(q) * probe_eff, probe_eff,
                    top_k, do_rerank, false,
                    out_ids + static_cast<size_t>(q) * top_k,
                    out_scores + static_cast<size_t>(q) * top_k
                );
            }
        });
    }

    Status open_file(const char* path, bool as_mmap, bool verify_crc) {
        if (!path || path[0] == '\0') return Status::kErrInvalidArg;
        // Peek 8-byte magic to route legacy `SVDBIVF2` vs modern `SVDB3IVF`!
        char magic[8] = {0};
        if (std::FILE* fp = std::fopen(path, "rb")) {
            size_t nr = std::fread(magic, 1, 8, fp);
            std::fclose(fp);
            if (nr == 8 && std::memcmp(magic, "SVDBIVF2", 8) == 0) {
                if (as_mmap) return Status::kErrInvalidArg; // legacy v2 unaligned format requires load()
                return load_legacy_v2(path);
            }
        }
        return open_svdb3(path, as_mmap, verify_crc);
    }

    void swap_state_unlocked(IvfIndex& other) noexcept {
        using std::swap;
        swap(plan, other.plan);
        swap(metric, other.metric);
        swap(flags, other.flags);
        swap(nlist, other.nlist);
        swap(kmeans_iters, other.kmeans_iters);
        swap(auto_train_threshold, other.auto_train_threshold);
        swap(mips_norm_scale, other.mips_norm_scale);
        swap(ntotal, other.ntotal);
        swap(is_readonly_view, other.is_readonly_view);
        swap(mu_pole, other.mu_pole);
        swap(centroids_rot, other.centroids_rot);
        swap(e8_codes, other.e8_codes);
        swap(e8_alpha, other.e8_alpha);
        swap(fp16_all, other.fp16_all);
        swap(ext_ids, other.ext_ids);
        swap(deleted_bits, other.deleted_bits);
        swap(is_csr_flat, other.is_csr_flat);
        swap(csr_offsets, other.csr_offsets);
        swap(csr_ids, other.csr_ids);
        swap(csr_packed4, other.csr_packed4);
        swap(csr_alpha4, other.csr_alpha4);
        swap(csr_beta_apl, other.csr_beta_apl);
        swap(csr_packed1, other.csr_packed1);
        swap(csr_alpha1, other.csr_alpha1);
        swap(lists, other.lists);
        swap(mmap_owner, other.mmap_owner);
        const bool my_st = has_staging_.load(std::memory_order_relaxed);
        const bool ot_st = other.has_staging_.load(std::memory_order_relaxed);
        has_staging_.store(ot_st, std::memory_order_release);
        other.has_staging_.store(my_st, std::memory_order_release);
        swap(staging_count_, other.staging_count_);
        swap(mips_max_norm_, other.mips_max_norm_);
        swap(staging_raw_, other.staging_raw_);
        swap(staging_ids_, other.staging_ids_);
    }

    Status open_svdb3(const char* path, bool as_mmap, bool verify_crc) {
        // Hold WriteLock across the entire load+swap so concurrent add/train/flush/remove
        // operations remain strictly linearizable (zero lost writes) with strong error safety.
        WriteLock lk(rw_mtx_);
        IvfIndex tmp;
        Status st = tmp.open_svdb3_fresh(path, as_mmap, verify_crc);
        if (st != Status::kOk) return st;
        swap_state_unlocked(tmp);
        return Status::kOk;
    }

    Status open_svdb3_fresh(const char* path, bool as_mmap, bool verify_crc) {
        Svdb3Reader rdr;
        Status st = rdr.open(path, "SVDB3IVF", verify_crc);
        if (st != Status::kOk) return st;

        clear_unlocked();
        const auto& h = rdr.header;
        if (h.param1 <= 0 || h.param1 > kMaxNlist) return Status::kErrCorrupt;
        if (h.sign_mode > 2u || !std::isfinite(h.mips_norm_scale) || h.mips_norm_scale <= 0.0f) {
            return Status::kErrCorrupt;
        }
        SignMode sm = static_cast<SignMode>(h.sign_mode);
        if (!plan.init(h.raw_dim, static_cast<uint32_t>(h.param4), sm) || plan.eff_dim != h.eff_dim) {
            clear_unlocked(); return Status::kErrCorrupt;
        }

        if (sm == SignMode::kCustom) {
            std::vector<float> sf, ss;
            if (rdr.load_vec(kSecSignFlip, sf, true, static_cast<size_t>(h.eff_dim)) != Status::kOk ||
                rdr.load_vec(kSecSeamSigns, ss, false, static_cast<size_t>(h.eff_dim)) != Status::kOk ||
                !plan.set_custom_signs(sf.data(), ss.empty() ? nullptr : ss.data())) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
        }

        nlist  = h.param1;
        flags  = h.flags;
        metric = ((flags & kFlagMips) != 0u) ? Metric::kMips : Metric::kCosine;
        mips_norm_scale = h.mips_norm_scale;
        ntotal = h.ntotal;
        mips_max_norm_ = (ntotal > 0 && metric == Metric::kMips) ? (mips_norm_scale * 64.0f) : 0.0f;

        const size_t nt = static_cast<size_t>(ntotal);
        const size_t ed = static_cast<size_t>(h.eff_dim);
        const size_t hd = ed >> 1;
        const size_t nb = ed >> 3;

        if (use_apl() && !use_local_apl()) {
            const bool req_mu = (nt > 0);
            if (rdr.load_vec(kSecMuPole, mu_pole, req_mu, ed) != Status::kOk ||
                (!mu_pole.empty() && !all_finite_f32(mu_pole.data(), mu_pole.size()))) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
        }
        if (rdr.find_section(kSecCentroids) != nullptr) {
            if (rdr.load_store(kSecCentroids, centroids_rot, as_mmap, true, static_cast<size_t>(nlist) * ed) != Status::kOk ||
                !all_finite_f32(centroids_rot.data(), centroids_rot.size())) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
        } else if (nt > 0) {
            clear_unlocked(); return Status::kErrCorrupt;
        }
        if (nt == 0) {
            if (rdr.find_section(kSecListOffsets) != nullptr || rdr.find_section(kSecListIds) != nullptr ||
                rdr.find_section(kSecPacked4) != nullptr || rdr.find_section(kSecAlpha4) != nullptr ||
                rdr.find_section(kSecExtIds) != nullptr || rdr.find_section(kSecDeletedBits) != nullptr) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
        }

        if (nt > 0) {
            if (rdr.load_store(kSecListOffsets, csr_offsets, as_mmap, true, static_cast<size_t>(nlist) + 1) != Status::kOk ||
                rdr.load_store(kSecListIds,     csr_ids,     as_mmap, true, nt)      != Status::kOk ||
                rdr.load_store(kSecPacked4,     csr_packed4, as_mmap, true, nt * hd) != Status::kOk ||
                rdr.load_store(kSecAlpha4,      csr_alpha4,  as_mmap, true, nt)      != Status::kOk) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            if ((use_apl() || use_local_apl()) &&
                rdr.load_store(kSecBetaApl, csr_beta_apl, as_mmap, true, nt) != Status::kOk) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            if (has_1bit() && (rdr.load_store(kSecPacked1, csr_packed1, as_mmap, true, nt * nb) != Status::kOk ||
                               rdr.load_store(kSecAlpha1,  csr_alpha1,  as_mmap, true, nt)      != Status::kOk)) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            if (has_e8()) {
                if (rdr.load_store(kSecE8Codes, e8_codes, as_mmap, true, nt * nb) != Status::kOk ||
                    rdr.load_store(kSecE8Alpha, e8_alpha, as_mmap, true, nt)      != Status::kOk) {
                    clear_unlocked(); return Status::kErrCorrupt;
                }
                const uint8_t* ep = e8_codes.data();
                for (size_t i = 0; i < nt * nb; ++i) {
                    if (ep[i] >= 240u) { clear_unlocked(); return Status::kErrCorrupt; }
                }
            }
            if (has_fp16() && rdr.load_store(kSecFp16Raw, fp16_all, as_mmap, true, nt * ed) != Status::kOk) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            if (rdr.load_store(kSecExtIds, ext_ids, as_mmap, false, nt) != Status::kOk ||
                rdr.load_store(kSecDeletedBits, deleted_bits, as_mmap, false, (nt + 63u) >> 6) != Status::kOk) {
                clear_unlocked(); return Status::kErrCorrupt;
            }

            // Validate CSR offset monotonicity & bijective internal ID permutation [0..ntotal-1]
            if (csr_offsets[0] != 0 || csr_offsets[static_cast<size_t>(nlist)] != ntotal) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            for (int32_t c = 0; c < nlist; ++c) {
                if (csr_offsets[static_cast<size_t>(c + 1)] < csr_offsets[static_cast<size_t>(c)]) {
                    clear_unlocked(); return Status::kErrCorrupt;
                }
            }
            std::vector<uint8_t> seen_id(nt, 0u);
            for (size_t i = 0; i < nt; ++i) {
                const int32_t id = csr_ids[i];
                if (id < 0 || id >= ntotal || seen_id[static_cast<size_t>(id)] != 0u) {
                    clear_unlocked(); return Status::kErrCorrupt;
                }
                seen_id[static_cast<size_t>(id)] = 1u;
            }
            is_csr_flat = true;
        } else if (!as_mmap && !centroids_rot.empty()) {
            // Only pre-allocate mutable lists when centroids were actually verified in file!
            lists.assign(static_cast<size_t>(nlist), MutableList{});
        }

        if (as_mmap) {
            is_readonly_view = true;
            mmap_owner = rdr.mmap_region;
        }
        return Status::kOk;
    }

    // Seamless backward-compatible loader for legacy `SVDBIVF2` files (linearizable & transactional!)
    Status load_legacy_v2(const char* path) {
        WriteLock lk(rw_mtx_);
        IvfIndex tmp;
        Status st = tmp.load_legacy_v2_fresh(path);
        if (st != Status::kOk) return st;
        swap_state_unlocked(tmp);
        return Status::kOk;
    }

    Status load_legacy_v2_fresh(const char* path) {
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return Status::kErrIo;
        const int64_t fsz = file_size_64(fp);
        if (fsz < 36) { std::fclose(fp); return Status::kErrCorrupt; }

        LegacyFnv1aReader r{fp, static_cast<uint64_t>(fsz) - 8ULL, kFnv1aOffsetBasis};
        char magic[8] = {0};
        uint32_t endian = 0, fl = 0;
        int32_t d = 0, nl = 0, nt = 0;
        if (!r.read_bytes(magic, 8) || std::memcmp(magic, "SVDBIVF2", 8) != 0 ||
            !r.read_pod(endian) || endian != 0x01020304u ||
            !r.read_pod(d) || !r.read_pod(nl) || !r.read_pod(nt) || !r.read_pod(fl) ||
            d <= 0 || d > kMaxSupportedDim || (d % 32) != 0 || nl <= 0 || nl > kMaxNlist || nt < 0) {
            std::fclose(fp);
            return Status::kErrCorrupt;
        }
        // `[P0-2]` OOM/DoS pre-allocation guard: each list stores 6 x uint64_t lengths = 48 bytes minimum!
        if (static_cast<uint64_t>(nl) > r.remaining / 48ULL) {
            std::fclose(fp);
            return Status::kErrCorrupt;
        }

        clear_unlocked();
        if (!plan.init(d, 20261204u, SignMode::kSplitMix64) || plan.eff_dim != d) {
            std::fclose(fp);
            clear_unlocked();
            return Status::kErrCorrupt;
        }
        nlist = nl;
        ntotal = nt;
        flags = fl;
        metric = ((fl & kFlagMips) != 0u) ? Metric::kMips : Metric::kCosine;
        mips_max_norm_ = (nt > 0 && metric == Metric::kMips) ? (mips_norm_scale * 64.0f) : 0.0f;

        bool ok = r.read_vec(centroids_rot.vec())
               && r.read_vec(e8_codes.vec())
               && r.read_vec(e8_alpha.vec())
               && r.read_vec(fp16_all.vec());
        lists.resize(static_cast<size_t>(nl));
        for (int32_t c = 0; ok && c < nl; ++c) {
            auto& L = lists[static_cast<size_t>(c)];
            ok = r.read_vec(L.ids)
              && r.read_vec(L.packed4)
              && r.read_vec(L.alpha4)
              && r.read_vec(L.beta_apl)
              && r.read_vec(L.packed1)
              && r.read_vec(L.alpha1);
        }
        uint64_t expected_crc = r.hash, stored_crc = 0;
        if (!ok || r.remaining != 0 || std::fread(&stored_crc, sizeof(stored_crc), 1, fp) != 1) {
            std::fclose(fp);
            clear_unlocked();
            return Status::kErrCorrupt;
        }
        std::fclose(fp);
        if (stored_crc != expected_crc) {
            clear_unlocked();
            return Status::kErrChecksum;
        }

        // Structural validation
        const size_t hd = static_cast<size_t>(d >> 1);
        const size_t nb = static_cast<size_t>(d >> 3);
        const size_t nt_sz = static_cast<size_t>(nt);
        bool valid = true;
        if (!centroids_rot.empty() &&
            (centroids_rot.size() != static_cast<size_t>(nl) * static_cast<size_t>(d) ||
             !all_finite_f32(centroids_rot.data(), centroids_rot.size()))) {
            valid = false;
        }
        if (nt > 0 && centroids_rot.empty()) valid = false;
        if (has_e8()) {
            if (e8_codes.size() != nt_sz * nb || e8_alpha.size() != nt_sz) valid = false;
            for (size_t i = 0; valid && i < e8_codes.size(); ++i) if (e8_codes[i] >= 240u) valid = false;
        }
        if (has_fp16() && fp16_all.size() != nt_sz * static_cast<size_t>(d)) valid = false;
        size_t listed = 0;
        std::vector<uint8_t> seen_legacy(nt_sz, 0u);
        for (int32_t c = 0; valid && c < nl; ++c) {
            const auto& L = lists[static_cast<size_t>(c)];
            const size_t len = L.ids.size();
            listed += len;
            if (L.packed4.size() != len * hd || L.alpha4.size() != len) { valid = false; break; }
            if ((use_apl() || use_local_apl()) && L.beta_apl.size() != len) { valid = false; break; }
            if (has_1bit() && (L.packed1.size() != len * nb || L.alpha1.size() != len)) { valid = false; break; }
            for (size_t s = 0; s < len; ++s) {
                int32_t lid = L.ids[s];
                if (lid < 0 || lid >= nt || seen_legacy[static_cast<size_t>(lid)] != 0u) { valid = false; break; }
                seen_legacy[static_cast<size_t>(lid)] = 1u;
            }
        }
        if (listed != nt_sz) valid = false;
        if (!valid) {
            clear_unlocked();
            return Status::kErrCorrupt;
        }
        return Status::kOk;
    }
};

} // namespace dot_sph
