// include/dot_sph/hnsw_index.hpp
// =============================================================================
// Native C++17 Compressed-Domain 4-Bit HNSW Engine (`SVDB3HNS`) with:
//   1. Zero FP32 vectors in RAM during graph construction & search (Patent Claim 9).
//   2. Provable 100% Strong Directed Layer-0 Connectivity (`Proposition 2(b)(i)+(ii)`):
//      bottom-up edge publication + bidirectional spanning-tree parent/child pinning
//      under single-stripe locking (zero deadlocks, zero orphan islands!).
//   3. Bridge-Node Filter Traversal (`BitsetView`) + `< 2%` Selectivity SIMD Fallback.
//   4. Thread-safe (`RwMutex`), 64-bit external IDs, `remove_ids` tombstones,
//      zero-copy `mmap` read-only views (`< 1 ms` startup), and legacy `SVDBHNS2` load.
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
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dot_sph {

struct VisitedTagTable {
    std::vector<uint32_t> tags;
    uint32_t cur = 1;

    void prepare(int32_t n) {
        if (static_cast<int32_t>(tags.size()) < n) {
            tags.resize(static_cast<size_t>(n), 0u);
        }
        ++cur;
        if (cur == 0u) {
            std::fill(tags.begin(), tags.end(), 0u);
            cur = 1u;
        }
    }

    bool is_visited(int32_t id) const noexcept { return tags[static_cast<size_t>(id)] == cur; }
    void mark(int32_t id) noexcept { tags[static_cast<size_t>(id)] = cur; }
};

class HnswIndex {
public:
    PaleyPlan plan;
    Metric metric = Metric::kCosine;
    uint32_t flags = kFlagUseApl;
    int32_t M = 12;
    int32_t M0 = 24;
    int32_t ef_construction = 128;
    float mips_norm_scale = 1.0f;
    double mult_l = 1.0 / std::log(12.0);

    int32_t ntotal = 0;
    int32_t capacity = 0;
    int32_t enter_node = -1;
    int32_t max_level = -1;
    bool is_readonly_view = false;
    bool is_upper_csr_flat = false;

    std::vector<float> mu_pole;          // [eff_dim] if use_apl()
    DualStore<uint8_t> packed4;          // [capacity * half]
    DualStore<uint16_t> alpha4;          // [capacity]
    DualStore<uint16_t> beta_apl;        // [capacity] if use_apl()
    DualStore<int32_t> node_levels;      // [capacity]
    DualStore<uint8_t> deg0;             // [capacity]
    DualStore<int32_t> adj0;             // [capacity * M0]
    DualStore<uint8_t> e8_codes;         // [capacity * nb1] if has_e8()
    DualStore<uint16_t> e8_alpha;        // [capacity] if has_e8()
    DualStore<uint16_t> fp16_all;        // [capacity * eff_dim] if has_fp16()
    DualStore<int64_t> ext_ids;          // [ntotal] optional custom 64-bit IDs
    DualStore<uint64_t> deleted_bits;    // [ceil(ntotal/64)] optional tombstones

    // Flattened CSR upper-layer adjacency for `SVDB3HNS` & zero-copy `mmap`
    // Layout of `csr_upper_offsets`:
    //   [0 .. ntotal]                          : node_base (prefix sums of node_levels)
    //   [ntotal+1 .. ntotal+1 + total_ulayers] : layer_off into `csr_upper_flat`
    DualStore<int32_t> csr_upper_offsets;
    DualStore<int32_t> csr_upper_flat;

    // Mutable upper-layer adjacency & Proposition 2(b)(ii) pinned-tree prefix count (RAM or zero-copy mmap)
    std::vector<std::vector<std::vector<int32_t>>> upper_adj;
    DualStore<uint8_t> pinned0;

    static constexpr int32_t kBuildMaxHnswLevel = 16;
    static constexpr int32_t kLoadMaxHnswLevel  = 32;

    std::shared_ptr<MmapRegion> mmap_owner;

    HnswIndex() : node_locks_(kLockStripes) {}

    bool use_apl() const noexcept  { return (flags & kFlagUseApl)  != 0u; }
    bool has_e8() const noexcept   { return (flags & kFlagHasE8)   != 0u; }
    bool has_fp16() const noexcept { return (flags & kFlagHasFp16) != 0u; }

    int32_t ntotal_safe() const noexcept  { ReadLock lk(rw_mtx_); return ntotal; }
    int32_t raw_dim_safe() const noexcept { ReadLock lk(rw_mtx_); return plan.raw_dim; }
    int32_t eff_dim_safe() const noexcept { ReadLock lk(rw_mtx_); return plan.eff_dim; }
    int32_t m_safe() const noexcept       { ReadLock lk(rw_mtx_); return M; }
    int32_t ef_construction_safe() const noexcept { ReadLock lk(rw_mtx_); return ef_construction; }
    uint32_t flags_safe() const noexcept  { ReadLock lk(rw_mtx_); return flags; }
    uint32_t seed_safe() const noexcept   { ReadLock lk(rw_mtx_); return plan.seed; }
    uint32_t sign_mode_safe() const noexcept { ReadLock lk(rw_mtx_); return static_cast<uint32_t>(plan.sign_mode); }
    bool is_readonly_safe() const noexcept { ReadLock lk(rw_mtx_); return is_readonly_view; }
    bool has_custom_ext_ids_safe() const noexcept { ReadLock lk(rw_mtx_); return !ext_ids.empty(); }

    Status init(
        int32_t raw_dim,
        int32_t m_deg = 12,
        int32_t efc = 128,
        Metric m = Metric::kCosine,
        uint32_t fl = kFlagUseApl,
        uint32_t seed = 20261204u,
        SignMode sm = SignMode::kSplitMix64
    ) {
        WriteLock lk(rw_mtx_);
        if (raw_dim <= 0) return Status::kErrInvalidArg;
        clear_unlocked();
        if (!plan.init(raw_dim, seed, sm)) return Status::kErrInvalidArg;
        M  = std::max<int32_t>(4, std::min<int32_t>(m_deg, 64));
        M0 = 2 * M;
        ef_construction = std::max<int32_t>(16, efc);
        mult_l = 1.0 / std::log(static_cast<double>(M));
        metric = m;
        flags  = fl;
        if (m == Metric::kMips) flags |= kFlagMips;
        else flags &= ~static_cast<uint32_t>(kFlagMips);
        return Status::kOk;
    }

    Status set_custom_signs(const float* sign_flip_in, const float* seam_signs_in = nullptr) {
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        if (ntotal > 0 || !sign_flip_in || plan.eff_dim <= 0) return Status::kErrInvalidArg;
        if (!plan.set_custom_signs(sign_flip_in, seam_signs_in)) return Status::kErrInvalidArg;
        flags |= kFlagCustomSigns;
        return Status::kOk;
    }

    uint64_t ram_bytes() const noexcept {
        ReadLock lk(rw_mtx_);
        const size_t nt = static_cast<size_t>(ntotal);
        const size_t hd = static_cast<size_t>(plan.eff_dim >> 1);
        const size_t nb = static_cast<size_t>(plan.eff_dim >> 3);
        const size_t ed = static_cast<size_t>(plan.eff_dim);
        uint64_t total = nt * hd * sizeof(uint8_t)
                       + nt * sizeof(uint16_t)
                       + (use_apl() ? nt * sizeof(uint16_t) : 0ULL)
                       + nt * sizeof(int32_t)
                       + nt * sizeof(uint8_t)
                       + nt * static_cast<size_t>(M0) * sizeof(int32_t)
                       + (has_e8() ? (nt * nb + nt * sizeof(uint16_t)) : 0ULL)
                       + (has_fp16() ? (nt * ed * sizeof(uint16_t)) : 0ULL)
                       + ext_ids.byte_size() + deleted_bits.byte_size()
                       + mu_pole.size() * sizeof(float);
        if (is_upper_csr_flat) {
            total += csr_upper_offsets.byte_size() + csr_upper_flat.byte_size();
        } else {
            total += pinned0.byte_size();
            const size_t lim = std::min<size_t>(nt, upper_adj.size());
            for (size_t i = 0; i < lim; ++i) {
                for (const auto& v : upper_adj[i]) total += v.size() * sizeof(int32_t);
            }
        }
        return total;
    }

    // Add raw vectors [N, raw_dim]: encodes directly to 4-bit (0 FP32 retained!) & inserts in parallel.
    // Strong exception safety: any `std::bad_alloc` during capacity growth, encoding, or graph insertion
    // rolls back all modified old-node adjacency lists, entry points, and metadata cleanly (noexcept).
    Status add_raw(const float* X_raw, const int64_t* ids, int32_t N, int32_t n_threads = 4) {
        if (!X_raw || N <= 0) return Status::kErrInvalidArg;
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        if (plan.eff_dim <= 0) return Status::kErrInvalidArg;
        if (ntotal > INT32_MAX - N) return Status::kErrOutOfMem;

        const int32_t rdim = plan.raw_dim;
        const int32_t edim = plan.eff_dim;
        const int32_t half = edim >> 1;
        const int32_t nb1  = edim >> 3;

        const int32_t base_id   = ntotal;
        const int32_t new_total = base_id + N;
        const int32_t old_enter_node = enter_node;
        const int32_t old_max_level  = max_level;
        const bool old_had_ext_ids   = !ext_ids.empty();
        const bool old_had_del_bits  = !deleted_bits.empty();
        const bool old_had_pole      = !mu_pole.empty();
        const float old_mips_scale   = mips_norm_scale;
        const float old_mips_max     = mips_max_norm_;

        HnswTxnLog txn(base_id);
        bool did_mips_rescale = false;
        std::vector<uint16_t> bak_alpha4, bak_beta, bak_e8a, bak_fp16;

        auto rollback_all = [&]() noexcept {
            txn.rollback_unlocked(*this, new_total);
            enter_node = old_enter_node;
            max_level  = old_max_level;
            ntotal     = base_id;
            if (old_had_ext_ids) ext_ids.vec().resize(static_cast<size_t>(base_id));
            else ext_ids.clear();
            if (old_had_del_bits) deleted_bits.vec().resize((static_cast<size_t>(base_id) + 63u) >> 6);
            else deleted_bits.clear();
            if (!old_had_pole) mu_pole.clear();
            if (did_mips_rescale && base_id > 0) {
                const size_t old_sz = static_cast<size_t>(base_id);
                if (!bak_alpha4.empty()) std::memcpy(alpha4.mutable_data(), bak_alpha4.data(), old_sz * sizeof(uint16_t));
                if (use_apl() && !bak_beta.empty()) std::memcpy(beta_apl.mutable_data(), bak_beta.data(), old_sz * sizeof(uint16_t));
                if (has_e8() && !bak_e8a.empty()) std::memcpy(e8_alpha.mutable_data(), bak_e8a.data(), old_sz * sizeof(uint16_t));
                if (has_fp16() && !bak_fp16.empty()) std::memcpy(fp16_all.mutable_data(), bak_fp16.data(), old_sz * static_cast<size_t>(edim) * sizeof(uint16_t));
            }
            mips_norm_scale = old_mips_scale;
            mips_max_norm_  = old_mips_max;
        };

        try {
            ensure_mutable_upper_unlocked();
            reserve_capacity_unlocked(new_total);
            append_ext_ids_and_deleted_unlocked(ids, N);

            if (base_id == 0) {
                mips_norm_scale = 1.0f;
                mips_max_norm_ = 0.0f;
                if (use_apl() && mu_pole.empty()) {
                    compute_apl_pole_raw(X_raw, N, rdim, edim, mu_pole);
                }
            }
            if (metric == Metric::kMips) {
                const float bmax = compute_batch_max_norm(X_raw, N, rdim);
                if (bmax > 0.0f) {
                    if (base_id == 0 || mips_max_norm_ <= 0.0f) {
                        mips_max_norm_ = bmax;
                        mips_norm_scale = bmax / 64.0f;
                    } else if (bmax > mips_max_norm_ * 4.0f) {
                        const float new_scale = bmax / 64.0f;
                        const float ratio = mips_norm_scale / new_scale;
                        const size_t old_sz = static_cast<size_t>(base_id);
                        bak_alpha4.assign(alpha4.data(), alpha4.data() + old_sz);
                        if (use_apl())  bak_beta.assign(beta_apl.data(), beta_apl.data() + old_sz);
                        if (has_e8())   bak_e8a.assign(e8_alpha.data(), e8_alpha.data() + old_sz);
                        if (has_fp16()) bak_fp16.assign(fp16_all.data(), fp16_all.data() + old_sz * static_cast<size_t>(edim));
                        rescale_fp16_buffer(alpha4.mutable_data(), old_sz, ratio);
                        if (use_apl())  rescale_fp16_buffer(beta_apl.mutable_data(), old_sz, ratio);
                        if (has_e8())   rescale_fp16_buffer(e8_alpha.mutable_data(), old_sz, ratio);
                        if (has_fp16()) rescale_fp16_buffer(fp16_all.mutable_data(), old_sz * static_cast<size_t>(edim), ratio);
                        did_mips_rescale = true;
                        mips_norm_scale = new_scale;
                        mips_max_norm_ = bmax;
                    } else if (bmax > mips_max_norm_) {
                        mips_max_norm_ = bmax;
                    }
                }
            }

            const bool apl_active = use_apl() && !mu_pole.empty();
            encode_global_batch_cpp(
                X_raw, N, plan, metric, mips_norm_scale,
                apl_active, apl_active ? mu_pole.data() : nullptr, nullptr,
                false, has_e8(), has_fp16(), n_threads,
                packed4.mutable_data() + static_cast<size_t>(base_id) * half,
                alpha4.mutable_data()  + base_id,
                use_apl()  ? (beta_apl.mutable_data() + base_id) : nullptr,
                nullptr, nullptr,
                has_e8()   ? (e8_codes.mutable_data() + static_cast<size_t>(base_id) * nb1) : nullptr,
                has_e8()   ? (e8_alpha.mutable_data() + base_id) : nullptr,
                has_fp16() ? (fp16_all.mutable_data() + static_cast<size_t>(base_id) * edim) : nullptr
            );

            insert_encoded_range_unlocked(base_id, N, plan.seed, n_threads, &txn);
        } catch (const std::bad_alloc&) {
            rollback_all();
            return Status::kErrOutOfMem;
        } catch (...) {
            rollback_all();
            throw;
        }
        return Status::kOk;
    }

    // Legacy pre-encoded insertion interface for 100% C-ABI backward compatibility
    void add_batch_encoded(
        const uint8_t* in_p4, const uint16_t* in_a4, const uint16_t* in_b_apl,
        const uint8_t* in_e8, const uint16_t* in_ae8, const uint16_t* in_fp16,
        int32_t N, uint32_t seed, int32_t n_threads
    ) {
        if (!in_p4 || !in_a4 || N <= 0) return;
        WriteLock lk(rw_mtx_);
        if (is_readonly_view || plan.eff_dim <= 0 || ntotal > INT32_MAX - N) return;
        if (use_apl() && !in_b_apl) return;
        if (has_e8() && (!in_e8 || !in_ae8)) return;
        if (has_fp16() && !in_fp16) return;

        const int32_t edim = plan.eff_dim;
        const int32_t half = edim >> 1;
        const int32_t nb1  = edim >> 3;
        if (has_e8()) {
            const size_t e8_len = static_cast<size_t>(N) * static_cast<size_t>(nb1);
            for (size_t i = 0; i < e8_len; ++i) {
                if (in_e8[i] >= 240u) return; // guard against OOB on E8 240-root LUT
            }
        }

        const int32_t base_id   = ntotal;
        const int32_t new_total = base_id + N;
        const int32_t old_enter_node = enter_node;
        const int32_t old_max_level  = max_level;
        const bool old_had_ext_ids   = !ext_ids.empty();
        const bool old_had_del_bits  = !deleted_bits.empty();
        HnswTxnLog txn(base_id);

        try {
            ensure_mutable_upper_unlocked();
            reserve_capacity_unlocked(new_total);
            append_ext_ids_and_deleted_unlocked(nullptr, N);
            std::memcpy(packed4.mutable_data() + static_cast<size_t>(base_id) * half, in_p4, static_cast<size_t>(N) * half);
            std::memcpy(alpha4.mutable_data()  + base_id, in_a4, static_cast<size_t>(N) * sizeof(uint16_t));
            if (use_apl())  std::memcpy(beta_apl.mutable_data() + base_id, in_b_apl, static_cast<size_t>(N) * sizeof(uint16_t));
            if (has_e8()) {
                std::memcpy(e8_codes.mutable_data() + static_cast<size_t>(base_id) * nb1, in_e8, static_cast<size_t>(N) * nb1);
                std::memcpy(e8_alpha.mutable_data() + base_id, in_ae8, static_cast<size_t>(N) * sizeof(uint16_t));
            }
            if (has_fp16()) {
                std::memcpy(fp16_all.mutable_data() + static_cast<size_t>(base_id) * edim, in_fp16, static_cast<size_t>(N) * edim * sizeof(uint16_t));
            }
            insert_encoded_range_unlocked(base_id, N, seed, n_threads, &txn);
        } catch (...) {
            txn.rollback_unlocked(*this, new_total);
            enter_node = old_enter_node;
            max_level  = old_max_level;
            ntotal     = base_id;
            if (old_had_ext_ids) ext_ids.vec().resize(static_cast<size_t>(base_id));
            else ext_ids.clear();
            if (old_had_del_bits) deleted_bits.vec().resize((static_cast<size_t>(base_id) + 63u) >> 6);
            else deleted_bits.clear();
            throw;
        }
    }

    Status remove_ids(const int64_t* target_ids, int32_t n_ids, int32_t* out_removed = nullptr) {
        if (out_removed) *out_removed = 0;
        if (!target_ids || n_ids < 0) return Status::kErrInvalidArg;
        if (n_ids == 0) return Status::kOk;
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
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
        int32_t ef_search,
        int32_t rerank_k,
        const uint64_t* allow_bits,
        size_t allow_words,
        int32_t n_threads,
        int64_t* out_ids,           // [nq, top_k]
        float* out_scores           // [nq, top_k]
    ) const {
        if (!Q_raw || !out_ids || !out_scores || nq <= 0 || top_k <= 0) {
            return Status::kErrInvalidArg;
        }
        ReadLock lk(rw_mtx_);
        if (ntotal <= 0 || enter_node < 0 || enter_node >= ntotal) {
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
        const int32_t active_cnt = bv.has_filter() ? bv.count_allowed(ntotal) : ntotal;
        if (active_cnt == 0) {
            for (int64_t i = 0; i < static_cast<int64_t>(nq) * top_k; ++i) {
                out_ids[i] = -1;
                out_scores[i] = -std::numeric_limits<float>::infinity();
            }
            return Status::kOk;
        }

        if (nq == 1) {
            PreparedQueryScratch qs;
            VisitedTagTable vis;
            search_single_raw_unlocked(
                Q_raw, top_k, ef_search, rerank_k, bv, active_cnt, qs, vis, out_ids, out_scores
            );
            return Status::kOk;
        }

        const int32_t T = (n_threads <= 1) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), nq);
        ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            const int32_t q0 = static_cast<int32_t>((static_cast<int64_t>(nq) * t) / T);
            const int32_t q1 = static_cast<int32_t>((static_cast<int64_t>(nq) * (t + 1)) / T);
            PreparedQueryScratch qs;
            VisitedTagTable vis;
            for (int32_t q = q0; q < q1; ++q) {
                search_single_raw_unlocked(
                    Q_raw + static_cast<size_t>(q) * plan.raw_dim,
                    top_k, ef_search, rerank_k, bv, active_cnt, qs, vis,
                    out_ids + static_cast<size_t>(q) * top_k,
                    out_scores + static_cast<size_t>(q) * top_k
                );
            }
        });
        return Status::kOk;
    }

    // Legacy pre-rotated single-query search for 100% C-ABI backward compatibility
    void search_prerotated_one(
        const float* q_rot, const float* q_raw, float bq_f32, float rq_perp,
        int32_t ef_search, int32_t top_k, int32_t rerank_k,
        VisitedTagTable& vis, int32_t* out_idx32, float* out_scores
    ) const {
        if (!q_rot || !out_idx32 || !out_scores || top_k <= 0) return;
        ReadLock lk(rw_mtx_);
        if (ntotal <= 0 || enter_node < 0 || enter_node >= ntotal) {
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

        BitsetView empty_bv{};
        std::vector<int64_t> ids64(static_cast<size_t>(top_k));
        search_core_one_unlocked(
            q_rot, q_lo.data(), q_hi.data(), q_raw, q_scale,
            std::isfinite(bq_f32) ? bq_f32 : 0.0f,
            std::isfinite(rq_perp) ? rq_perp : 1.0f,
            1.0f, // legacy Python wrapper multiplies by mips_norm_scale itself!
            ef_search, top_k, rerank_k, empty_bv, ntotal, vis,
            ids64.data(), out_scores, true
        );
        for (int32_t k = 0; k < top_k; ++k) out_idx32[k] = static_cast<int32_t>(ids64[static_cast<size_t>(k)]);
    }

    // Exact directed BFS reachability diagnostic on Layer 0 from `enter_node` (`Proposition 2(b)(ii)` gate!).
    // Note: For the degenerate 1-node graph (`ntotal == 1`), `deg0[0] == 0` and reachability is `1`;
    // for all `ntotal >= 2`, `deg0[u] >= 1` holds for every vertex per `Proposition 2(b)(i)`.
    int32_t count_reachable_layer0() const {
        ReadLock lk(rw_mtx_);
        if (ntotal <= 0 || enter_node < 0 || enter_node >= ntotal) return 0;
        std::vector<uint8_t> seen(static_cast<size_t>(ntotal), 0u);
        std::vector<int32_t> q;
        q.reserve(static_cast<size_t>(ntotal));
        seen[static_cast<size_t>(enter_node)] = 1u;
        q.push_back(enter_node);
        const uint8_t* d_ptr = deg0.data();
        const int32_t* a_ptr = adj0.data();
        size_t head = 0;
        while (head < q.size()) {
            const int32_t u = q[head++];
            const int32_t d = d_ptr[static_cast<size_t>(u)];
            const int32_t* base = a_ptr + static_cast<size_t>(u) * M0;
            for (int32_t i = 0; i < d; ++i) {
                const int32_t nb = base[i];
                if (nb >= 0 && nb < ntotal && !seen[static_cast<size_t>(nb)]) {
                    seen[static_cast<size_t>(nb)] = 1u;
                    q.push_back(nb);
                }
            }
        }
        return static_cast<int32_t>(q.size());
    }

    Status save(const char* path) const {
        if (!path || path[0] == '\0') return Status::kErrInvalidArg;
        ReadLock lk(rw_mtx_);
        Svdb3Header hdr{};
        std::memcpy(hdr.magic, "SVDB3HNS", 8);
        hdr.raw_dim = plan.raw_dim;
        hdr.eff_dim = plan.eff_dim;
        hdr.ntotal  = ntotal;
        hdr.flags   = flags;
        hdr.param1  = M;
        hdr.param2  = M0;
        hdr.param3  = ef_construction;
        hdr.param4  = enter_node;
        hdr.param5  = max_level;
        hdr.mips_norm_scale = mips_norm_scale;
        hdr.sign_mode = static_cast<uint32_t>(plan.sign_mode);

        const size_t nt = static_cast<size_t>(ntotal);
        const size_t ed = static_cast<size_t>(plan.eff_dim);
        const size_t hd = ed >> 1;
        const size_t nb = ed >> 3;

        Svdb3Writer w;
        const uint32_t seed_val = plan.seed;
        w.add_section(kSecPlanSeed, &seed_val, sizeof(uint32_t), 1);
        if (plan.sign_mode == SignMode::kCustom) {
            w.add_vec(kSecSignFlip, plan.sign_flip);
            w.add_vec(kSecSeamSigns, plan.seam_signs);
        }
        if (use_apl() && !mu_pole.empty()) w.add_vec(kSecMuPole, mu_pole);

        std::vector<int32_t> tmp_uoff;
        std::vector<int32_t> tmp_uflat;

        if (nt > 0) {
            w.add_section(kSecPacked4,    packed4.data(),     sizeof(uint8_t),  nt * hd);
            w.add_section(kSecAlpha4,     alpha4.data(),      sizeof(uint16_t), nt);
            if (use_apl()) w.add_section(kSecBetaApl, beta_apl.data(), sizeof(uint16_t), nt);
            w.add_section(kSecNodeLevels, node_levels.data(), sizeof(int32_t),  nt);
            w.add_section(kSecDeg0,       deg0.data(),        sizeof(uint8_t),  nt);
            w.add_section(kSecAdj0,       adj0.data(),        sizeof(int32_t),  nt * static_cast<size_t>(M0));
            if (has_valid_pinned0_ && pinned0.size() >= nt) {
                w.add_section(kSecPinned0, pinned0.data(), sizeof(uint8_t), nt);
            }

            if (is_upper_csr_flat) {
                w.add_store(kSecUpperOffsets, csr_upper_offsets);
                w.add_store(kSecUpperFlat,    csr_upper_flat);
            } else {
                const int32_t* lv_ptr = node_levels.data();
                int64_t total_ul = 0;
                for (int32_t u = 0; u < ntotal; ++u) total_ul += lv_ptr[u];
                if (total_ul < 0 || total_ul > static_cast<int64_t>(INT32_MAX) - 2) {
                    return Status::kErrOutOfMem;
                }
                tmp_uoff.resize((nt + 1) + static_cast<size_t>(total_ul + 1), 0);
                int32_t cur_ul = 0;
                for (int32_t u = 0; u < ntotal; ++u) {
                    tmp_uoff[static_cast<size_t>(u)] = cur_ul;
                    cur_ul += lv_ptr[u];
                }
                tmp_uoff[nt] = cur_ul;

                int32_t* layer_off = tmp_uoff.data() + (nt + 1);
                int64_t edge_cur = 0;
                int32_t slot = 0;
                for (int32_t u = 0; u < ntotal; ++u) {
                    const int32_t lv = lv_ptr[u];
                    for (int32_t l = 1; l <= lv; ++l) {
                        layer_off[slot++] = static_cast<int32_t>(edge_cur);
                        const auto& nbs = upper_adj[static_cast<size_t>(u)][static_cast<size_t>(l - 1)];
                        if (edge_cur > static_cast<int64_t>(INT32_MAX) - static_cast<int64_t>(nbs.size())) {
                            return Status::kErrOutOfMem;
                        }
                        tmp_uflat.insert(tmp_uflat.end(), nbs.begin(), nbs.end());
                        edge_cur += static_cast<int64_t>(nbs.size());
                    }
                }
                layer_off[slot] = static_cast<int32_t>(edge_cur);
                w.add_vec(kSecUpperOffsets, tmp_uoff);
                if (!tmp_uflat.empty()) w.add_vec(kSecUpperFlat, tmp_uflat);
            }

            if (has_e8()) {
                w.add_section(kSecE8Codes, e8_codes.data(), sizeof(uint8_t),  nt * nb);
                w.add_section(kSecE8Alpha, e8_alpha.data(), sizeof(uint16_t), nt);
            }
            if (has_fp16()) {
                w.add_section(kSecFp16Raw, fp16_all.data(), sizeof(uint16_t), nt * ed);
            }
            if (!ext_ids.empty())      w.add_section(kSecExtIds, ext_ids.data(), sizeof(int64_t), nt);
            if (!deleted_bits.empty()) w.add_store(kSecDeletedBits, deleted_bits);
        }

        return w.write_atomic(path, hdr);
    }

    Status load(const char* path) { return open_file(path, false, true); }
    Status view_mmap(const char* path, bool verify_crc = true) { return open_file(path, true, verify_crc); }

private:
    static constexpr size_t kLockStripes = 4096;
    mutable RwMutex rw_mtx_;
    mutable std::mutex entry_mtx_;
    mutable std::mutex upper_insert_mtx_;
    mutable std::vector<std::mutex> node_locks_;
    bool has_valid_pinned0_ = true;
    float mips_max_norm_ = 0.0f;

    void clear_unlocked() noexcept {
        plan = PaleyPlan{};
        ntotal = 0;
        capacity = 0;
        enter_node = -1;
        max_level = -1;
        is_readonly_view = false;
        is_upper_csr_flat = false;
        has_valid_pinned0_ = true;
        mips_norm_scale = 1.0f;
        mips_max_norm_ = 0.0f;
        mu_pole.clear();
        packed4.clear(); alpha4.clear(); beta_apl.clear();
        node_levels.clear(); deg0.clear(); adj0.clear();
        e8_codes.clear(); e8_alpha.clear(); fp16_all.clear();
        ext_ids.clear(); deleted_bits.clear();
        csr_upper_offsets.clear(); csr_upper_flat.clear();
        upper_adj.clear();
        pinned0.clear();
        mmap_owner.reset();
    }

    inline int64_t map_ext_id(int32_t internal_id, bool force_internal = false) const noexcept {
        if (internal_id < 0 || internal_id >= ntotal) return -1;
        const size_t u = static_cast<size_t>(internal_id);
        if (force_internal || ext_ids.empty() || u >= ext_ids.size()) return static_cast<int64_t>(internal_id);
        return ext_ids[u];
    }

    inline void pin_existing_edge_unlocked(int32_t u, int32_t target) noexcept {
        const uint8_t d = deg0[static_cast<size_t>(u)];
        uint8_t& p = pinned0.mutable_data()[static_cast<size_t>(u)];
        int32_t* base = adj0.mutable_data() + static_cast<size_t>(u) * M0;
        for (uint8_t i = 0; i < d; ++i) {
            if (base[i] == target) {
                if (i >= p && p < d) {
                    std::swap(base[p], base[i]);
                    ++p;
                }
                return;
            }
        }
    }

    // Reconstructs a degree-balanced bidirectionally pinned Layer-0 spanning tree from `enter_node`
    // in O(N * M0) when loading legacy `SVDBHNS2` or older `SVDB3HNS` files without `kSecPinned0`.
    void rebuild_spanning_tree_pins_unlocked() {
        const size_t cap = std::max<size_t>(static_cast<size_t>(capacity), static_cast<size_t>(ntotal));
        pinned0.clear();
        pinned0.resize(cap, 0u);
        if (ntotal <= 1 || enter_node < 0 || enter_node >= ntotal || adj0.is_view()) {
            has_valid_pinned0_ = true;
            return;
        }
        const uint8_t max_pin = static_cast<uint8_t>(std::max<int32_t>(3, M / 2));
        std::vector<uint8_t> seen(static_cast<size_t>(ntotal), 0u);
        std::vector<int32_t> low_q, high_q;
        low_q.reserve(static_cast<size_t>(ntotal));
        high_q.reserve(static_cast<size_t>(ntotal));

        seen[static_cast<size_t>(enter_node)] = 1u;
        low_q.push_back(enter_node);
        size_t lo_head = 0, hi_head = 0;

        while (lo_head < low_q.size() || hi_head < high_q.size()) {
            const bool from_low = (lo_head < low_q.size());
            const int32_t u = from_low ? low_q[lo_head++] : high_q[hi_head++];
            if (from_low && pinned0[static_cast<size_t>(u)] >= max_pin) {
                high_q.push_back(u);
                continue;
            }

            // Snapshot current adjacency of `u` so swaps inside `adj0[u]` do not skip neighbors
            int32_t nbs[128];
            const int32_t du = std::min<int32_t>(deg0[static_cast<size_t>(u)], 128);
            const int32_t* base_u = adj0.data() + static_cast<size_t>(u) * M0;
            std::memcpy(nbs, base_u, static_cast<size_t>(du) * sizeof(int32_t));

            bool deferred_rest = false;
            for (int32_t i = 0; i < du; ++i) {
                const int32_t v = nbs[i];
                if (v < 0 || v >= ntotal || seen[static_cast<size_t>(v)]) continue;
                if (from_low && pinned0[static_cast<size_t>(u)] >= max_pin) {
                    deferred_rest = true;
                    break;
                }
                seen[static_cast<size_t>(v)] = 1u;
                pin_existing_edge_unlocked(u, v); // downward tree edge u -> v
                pin_existing_edge_unlocked(v, u); // upward reverse edge v -> u (if present)
                low_q.push_back(v);
            }
            if (deferred_rest) {
                high_q.push_back(u);
            }
        }

        for (int32_t u = 0; u < ntotal; ++u) {
            if (deg0[static_cast<size_t>(u)] > 0 && pinned0[static_cast<size_t>(u)] == 0u) {
                pinned0.mutable_data()[static_cast<size_t>(u)] = 1u;
            }
        }
        has_valid_pinned0_ = true;
    }

    // Transactional rollback log for strong exception safety on OOM during `add_raw` / `add_batch_encoded`.
    // Snapshots each pre-existing node `nb < base_id` BEFORE its first mutation so rollback is 100% noexcept.
    // Uses zero-allocation `std::vector` + lazy `std::unique_ptr` members so `HnswTxnLog(base)` never allocates
    // on the heap during construction (including on MSVC STL where `std::unordered_map()` allocates sentinel nodes).
    struct HnswTxnLog {
        struct L0Snap {
            uint8_t deg = 0;
            uint8_t pin = 0;
            std::array<int32_t, 128> adj{};
        };
        int32_t base_id = 0;
        std::mutex mtx;
        std::vector<uint64_t> l0_seen_bits;
        std::vector<std::pair<int32_t, L0Snap>> l0_snaps;
        std::unique_ptr<std::unordered_map<uint64_t, std::vector<int32_t>>> upper_snaps;

        explicit HnswTxnLog(int32_t base) noexcept : base_id(base) {}

        void snapshot_layer0(int32_t nb, uint8_t d, uint8_t p, const int32_t* adj_row, int32_t m0) {
            if (nb < 0 || nb >= base_id) return;
            std::lock_guard<std::mutex> lk(mtx);
            if (l0_seen_bits.empty()) {
                l0_seen_bits.assign((static_cast<size_t>(base_id) + 63u) >> 6, 0ULL);
            }
            const size_t w = static_cast<size_t>(nb) >> 6;
            const uint64_t mask = 1ULL << (static_cast<uint32_t>(nb) & 63u);
            if ((l0_seen_bits[w] & mask) != 0ULL) return;
            L0Snap snap;
            snap.deg = d;
            snap.pin = p;
            const int32_t copy_n = std::min<int32_t>(m0, 128);
            std::memcpy(snap.adj.data(), adj_row, static_cast<size_t>(copy_n) * sizeof(int32_t));
            l0_snaps.emplace_back(nb, snap);
            l0_seen_bits[w] |= mask;
        }

        void snapshot_upper(int32_t nb, int32_t lvl, const std::vector<int32_t>& cur_vec) {
            if (nb < 0 || nb >= base_id || lvl <= 0) return;
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(nb)) << 32)
                               | static_cast<uint64_t>(static_cast<uint32_t>(lvl));
            std::lock_guard<std::mutex> lk(mtx);
            if (!upper_snaps) {
                upper_snaps = std::make_unique<std::unordered_map<uint64_t, std::vector<int32_t>>>();
            }
            if (upper_snaps->find(key) != upper_snaps->end()) return;
            std::vector<int32_t> copy = cur_vec;
            upper_snaps->emplace(key, std::move(copy));
        }

        void rollback_unlocked(HnswIndex& idx, int32_t new_total) noexcept {
            const int32_t m0 = idx.M0;
            const int32_t copy_n = std::min<int32_t>(m0, 128);
            for (const auto& kv : l0_snaps) {
                const int32_t nb = kv.first;
                if (nb >= 0 && nb < base_id && nb < idx.capacity) {
                    idx.deg0.mutable_data()[static_cast<size_t>(nb)] = kv.second.deg;
                    if (static_cast<size_t>(nb) < idx.pinned0.size()) {
                        idx.pinned0.mutable_data()[static_cast<size_t>(nb)] = kv.second.pin;
                    }
                    std::memcpy(
                        idx.adj0.mutable_data() + static_cast<size_t>(nb) * m0,
                        kv.second.adj.data(),
                        static_cast<size_t>(copy_n) * sizeof(int32_t)
                    );
                }
            }
            if (upper_snaps) {
                for (auto& kv : *upper_snaps) {
                    const int32_t nb  = static_cast<int32_t>(kv.first >> 32);
                    const int32_t lvl = static_cast<int32_t>(kv.first & 0xFFFFFFFFULL);
                    if (nb >= 0 && nb < base_id && lvl >= 1 &&
                        static_cast<size_t>(nb) < idx.upper_adj.size() &&
                        static_cast<size_t>(lvl - 1) < idx.upper_adj[static_cast<size_t>(nb)].size()) {
                        idx.upper_adj[static_cast<size_t>(nb)][static_cast<size_t>(lvl - 1)] = std::move(kv.second);
                    }
                }
            }
            // Defense-in-depth sweep: guarantee zero dangling edges `>= base_id` remain in `[0..base_id)`
            const int32_t old_lim = std::min<int32_t>(base_id, idx.capacity);
            for (int32_t u = 0; u < old_lim; ++u) {
                uint8_t d = idx.deg0[static_cast<size_t>(u)];
                int32_t* row = idx.adj0.mutable_data() + static_cast<size_t>(u) * m0;
                uint8_t out_d = 0;
                for (uint8_t j = 0; j < d; ++j) {
                    if (row[j] >= 0 && row[j] < base_id && row[j] != u) {
                        row[out_d++] = row[j];
                    }
                }
                idx.deg0.mutable_data()[static_cast<size_t>(u)] = out_d;
                if (static_cast<size_t>(u) < idx.pinned0.size() && idx.pinned0[static_cast<size_t>(u)] > out_d) {
                    idx.pinned0.mutable_data()[static_cast<size_t>(u)] = out_d;
                }
                if (static_cast<size_t>(u) < idx.upper_adj.size()) {
                    for (auto& uv : idx.upper_adj[static_cast<size_t>(u)]) {
                        size_t w = 0;
                        for (size_t k = 0; k < uv.size(); ++k) {
                            if (uv[k] >= 0 && uv[k] < base_id && uv[k] != u) {
                                uv[w++] = uv[k];
                            }
                        }
                        uv.resize(w);
                    }
                }
            }
            const int32_t clean_lim = std::min<int32_t>(new_total, idx.capacity);
            for (int32_t u = base_id; u < clean_lim; ++u) {
                idx.node_levels.mutable_data()[static_cast<size_t>(u)] = 0;
                idx.deg0.mutable_data()[static_cast<size_t>(u)] = 0u;
                if (static_cast<size_t>(u) < idx.pinned0.size()) idx.pinned0.mutable_data()[static_cast<size_t>(u)] = 0u;
                int32_t* row = idx.adj0.mutable_data() + static_cast<size_t>(u) * m0;
                for (int32_t j = 0; j < m0; ++j) row[j] = -1;
                if (static_cast<size_t>(u) < idx.upper_adj.size()) {
                    idx.upper_adj[static_cast<size_t>(u)].clear();
                }
            }
        }
    };

    void ensure_mutable_upper_unlocked() {
        if (!is_upper_csr_flat) {
            if (!has_valid_pinned0_) {
                rebuild_spanning_tree_pins_unlocked();
            } else if (static_cast<int32_t>(pinned0.size()) < capacity) {
                pinned0.resize(static_cast<size_t>(capacity), 0u);
            }
            return;
        }
        const size_t cap = std::max<size_t>(static_cast<size_t>(capacity), static_cast<size_t>(ntotal));
        std::vector<std::vector<std::vector<int32_t>>> tmp_upper(cap);
        if (ntotal > 0 && !csr_upper_offsets.empty()) {
            const int32_t* node_base = csr_upper_offsets.data();
            const int32_t* layer_off = csr_upper_offsets.data() + (static_cast<size_t>(ntotal) + 1);
            const int32_t* flat      = csr_upper_flat.data();
            for (int32_t u = 0; u < ntotal; ++u) {
                const int32_t lv = node_levels[static_cast<size_t>(u)];
                if (lv > 0) {
                    tmp_upper[static_cast<size_t>(u)].resize(static_cast<size_t>(lv));
                    const int32_t bslot = node_base[u];
                    for (int32_t l = 1; l <= lv; ++l) {
                        const int32_t e0 = layer_off[bslot + (l - 1)];
                        const int32_t e1 = layer_off[bslot + (l - 1) + 1];
                        if (e1 > e0 && flat != nullptr) {
                            tmp_upper[static_cast<size_t>(u)][static_cast<size_t>(l - 1)].assign(flat + e0, flat + e1);
                        }
                    }
                }
            }
        }
        upper_adj = std::move(tmp_upper);
        csr_upper_offsets.clear();
        csr_upper_flat.clear();
        is_upper_csr_flat = false;

        if (has_valid_pinned0_ && pinned0.size() >= static_cast<size_t>(ntotal)) {
            if (pinned0.size() < cap) pinned0.resize(cap, 0u);
        } else {
            rebuild_spanning_tree_pins_unlocked();
        }
    }

    void reserve_capacity_unlocked(int32_t new_cap) {
        if (new_cap <= capacity) return;
        const int32_t old_cap = capacity;
        int32_t target = new_cap;
        if (capacity > 0) {
            int64_t grow = static_cast<int64_t>(capacity)
                         + std::min<int64_t>(std::max<int64_t>(capacity / 2, 16), 65536);
            if (grow > INT32_MAX) grow = INT32_MAX;
            if (grow > target) target = static_cast<int32_t>(grow);
        }
        const size_t c = static_cast<size_t>(target);
        const size_t oc = static_cast<size_t>(old_cap);
        const size_t ed = static_cast<size_t>(plan.eff_dim);
        const size_t hd = ed >> 1;
        const size_t nb = ed >> 3;

        try {
            packed4.vec().resize(c * hd, 0u);
            alpha4.vec().resize(c, 0u);
            if (use_apl()) beta_apl.vec().resize(c, 0u);
            node_levels.vec().resize(c, 0);
            deg0.vec().resize(c, 0u);
            adj0.vec().resize(c * static_cast<size_t>(M0), -1);
            upper_adj.resize(c);
            pinned0.vec().resize(c, 0u);
            if (has_e8()) {
                e8_codes.vec().resize(c * nb, 0u);
                e8_alpha.vec().resize(c, 0u);
            }
            if (has_fp16()) {
                fp16_all.vec().resize(c * ed, 0u);
            }
        } catch (...) {
            // Shrinking back to `old_cap` is noexcept and prevents mixed-size internal storage
            if (packed4.vec().size() > oc * hd) packed4.vec().resize(oc * hd);
            if (alpha4.vec().size() > oc) alpha4.vec().resize(oc);
            if (use_apl() && beta_apl.vec().size() > oc) beta_apl.vec().resize(oc);
            if (node_levels.vec().size() > oc) node_levels.vec().resize(oc);
            if (deg0.vec().size() > oc) deg0.vec().resize(oc);
            if (adj0.vec().size() > oc * static_cast<size_t>(M0)) adj0.vec().resize(oc * static_cast<size_t>(M0));
            if (upper_adj.size() > oc) upper_adj.resize(oc);
            if (pinned0.vec().size() > oc) pinned0.vec().resize(oc);
            if (has_e8()) {
                if (e8_codes.vec().size() > oc * nb) e8_codes.vec().resize(oc * nb);
                if (e8_alpha.vec().size() > oc) e8_alpha.vec().resize(oc);
            }
            if (has_fp16() && fp16_all.vec().size() > oc * ed) fp16_all.vec().resize(oc * ed);
            throw;
        }
        capacity = target;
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

    inline void decode_node_as_query(
        int32_t u, int8_t* __restrict__ q_lo, int8_t* __restrict__ q_hi, float& out_gscale, float& out_bu
    ) const noexcept {
        const int32_t half = plan.eff_dim >> 1;
        const uint8_t* p = packed4.data() + static_cast<size_t>(u) * half;
        for (int32_t j = 0; j < half; ++j) {
            uint8_t b = p[j];
            q_lo[j] = kLloyd4LutI8[b & 0x0F];
            q_hi[j] = kLloyd4LutI8[b >> 4];
        }
        out_gscale = fp16_bits_to_f32(alpha4[static_cast<size_t>(u)]) * (kLutI8InvScale * kLutI8InvScale);
        out_bu = use_apl() ? fp16_bits_to_f32(beta_apl[static_cast<size_t>(u)]) : 0.0f;
    }

    inline float eval_sim_to_node(
        int32_t v, const int8_t* __restrict__ q_lo, const int8_t* __restrict__ q_hi, float gscale, float bq
    ) const noexcept {
        const int32_t half = plan.eff_dim >> 1;
        const uint8_t* row = packed4.data() + static_cast<size_t>(v) * half;
        int32_t idot = dot_sph4_i8(row, q_lo, q_hi, half);
        float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha4[static_cast<size_t>(v)]) * gscale);
        if (use_apl()) sc += bq * fp16_bits_to_f32(beta_apl[static_cast<size_t>(v)]);
        return sc;
    }

    inline int32_t copy_upper_neighbors(int32_t u, int32_t lvl, int32_t* dst, int32_t max_out) const noexcept {
        if (lvl > node_levels[static_cast<size_t>(u)]) return 0;
        if (is_upper_csr_flat) {
            const int32_t* node_base = csr_upper_offsets.data();
            const int32_t* layer_off = csr_upper_offsets.data() + (static_cast<size_t>(ntotal) + 1);
            const int32_t slot = node_base[u] + (lvl - 1);
            const int32_t e0   = layer_off[slot];
            const int32_t e1   = layer_off[slot + 1];
            const int32_t cnt  = std::min<int32_t>(std::max<int32_t>(0, e1 - e0), max_out);
            if (cnt > 0) std::memcpy(dst, csr_upper_flat.data() + e0, static_cast<size_t>(cnt) * sizeof(int32_t));
            return cnt;
        }
        const auto& nbs = upper_adj[static_cast<size_t>(u)][static_cast<size_t>(lvl - 1)];
        const int32_t cnt = std::min<int32_t>(static_cast<int32_t>(nbs.size()), max_out);
        for (int32_t i = 0; i < cnt; ++i) dst[i] = nbs[static_cast<size_t>(i)];
        return cnt;
    }

    int32_t greedy_step_layer(
        int32_t curr, float& curr_sim, int32_t lvl,
        const int8_t* q_lo, const int8_t* q_hi, float gscale, float bq, bool lock_nodes
    ) const {
        bool changed = true;
        int32_t nb_buf[64];
        while (changed) {
            changed = false;
            int32_t cnt = 0;
            if (lock_nodes) {
                std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(curr) & (kLockStripes - 1)]);
                cnt = copy_upper_neighbors(curr, lvl, nb_buf, 64);
            } else {
                cnt = copy_upper_neighbors(curr, lvl, nb_buf, 64);
            }
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t nb = nb_buf[i];
                float s = eval_sim_to_node(nb, q_lo, q_hi, gscale, bq);
                if (std::isfinite(s) && s > curr_sim) {
                    curr_sim = s;
                    curr = nb;
                    changed = true;
                }
            }
        }
        return curr;
    }

    struct MaxCmp {
        bool operator()(const ScoreIdx& a, const ScoreIdx& b) const noexcept {
            if (a.first != b.first) return a.first < b.first;
            return a.second > b.second;
        }
    };

    // Unified Layer Beam Search:
    //   - Unfiltered (`bv == nullptr`): zero filter branches in inner loop!
    //   - Filtered (`bv != nullptr`): transits through all nodes as bridges,
    //     inserts ONLY `bv->is_allowed(nb)` into `results`!
    void search_layer_beam(
        int32_t ep, int32_t lvl, int32_t ef,
        const int8_t* q_lo, const int8_t* q_hi, float gscale, float bq,
        VisitedTagTable& vis, TopKQueue& results,
        bool lock_nodes, const BitsetView* bv = nullptr
    ) const {
        const int32_t half = plan.eff_dim >> 1;
        const int32_t vis_lim = static_cast<int32_t>(vis.tags.size());
        const int32_t max_deg0 = std::min<int32_t>(M0, 128);
        if (ep < 0 || ep >= vis_lim) return;

        std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MaxCmp> candidates;
        vis.mark(ep);
        float ep_sim = eval_sim_to_node(ep, q_lo, q_hi, gscale, bq);
        if (!std::isfinite(ep_sim)) ep_sim = -FLT_MAX;
        candidates.push(ScoreIdx{ep_sim, ep});
        if (!bv || bv->is_allowed(ep)) {
            results.push(ScoreIdx{ep_sim, ep});
        }

        const uint8_t* p4_base = packed4.data();
        const uint8_t* d0_base = deg0.data();
        const int32_t* a0_base = adj0.data();
        const int32_t max_expansions = bv ? std::min<int32_t>(vis_lim, std::max<int32_t>(ef * 16, 256)) : INT32_MAX;
        int32_t expansions = 0;

        int32_t nb_buf[128];
        while (!candidates.empty() && expansions < max_expansions) {
            ScoreIdx best_c = candidates.top();
            candidates.pop();
            if (static_cast<int32_t>(results.size()) >= ef && best_c.first < results.top().first) {
                break;
            }
            ++expansions;
            const int32_t u = best_c.second;
            int32_t cnt = 0;
            if (lvl == 0) {
                if (lock_nodes) {
                    std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(u) & (kLockStripes - 1)]);
                    cnt = std::min<int32_t>(d0_base[static_cast<size_t>(u)], max_deg0);
                    std::memcpy(nb_buf, a0_base + static_cast<size_t>(u) * M0, static_cast<size_t>(cnt) * sizeof(int32_t));
                } else {
                    cnt = std::min<int32_t>(d0_base[static_cast<size_t>(u)], max_deg0);
                    std::memcpy(nb_buf, a0_base + static_cast<size_t>(u) * M0, static_cast<size_t>(cnt) * sizeof(int32_t));
                }
            } else {
                if (lock_nodes) {
                    std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(u) & (kLockStripes - 1)]);
                    cnt = copy_upper_neighbors(u, lvl, nb_buf, 128);
                } else {
                    cnt = copy_upper_neighbors(u, lvl, nb_buf, 128);
                }
            }

            int32_t unvis[128];
            int32_t n_unvis = 0;
            for (int32_t i = 0; i < cnt; ++i) {
                const int32_t nb = nb_buf[i];
                if (nb >= 0 && nb < vis_lim && !vis.is_visited(nb)) {
                    vis.mark(nb);
                    unvis[n_unvis++] = nb;
                }
            }
            for (int32_t i = 0; i < n_unvis; ++i) {
                if (i + 2 < n_unvis) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(p4_base + static_cast<size_t>(unvis[i + 2]) * half, 0, 1);
#else
                    (void)p4_base;
                    (void)half;
#endif
                }
                const int32_t nb = unvis[i];
                const float s = eval_sim_to_node(nb, q_lo, q_hi, gscale, bq);
                if (!std::isfinite(s)) continue;
                const bool explore = (static_cast<int32_t>(results.size()) < ef) || (s > results.top().first);
                if (explore) {
                    candidates.push(ScoreIdx{s, nb});
                    if (!bv || bv->is_allowed(nb)) {
                        push_topk_safe(results, ef, s, nb);
                    }
                }
            }
        }
    }

    void select_neighbors_heuristic(
        const std::vector<ScoreIdx>& cands_desc,
        int32_t max_m,
        std::vector<int32_t>& out_selected,
        int8_t* tmp_lo,
        int8_t* tmp_hi
    ) const {
        out_selected.clear();
        if (max_m <= 0) return;
        if (static_cast<int32_t>(cands_desc.size()) <= max_m) {
            for (const auto& c : cands_desc) out_selected.push_back(c.second);
            return;
        }
        std::vector<int32_t> discarded;
        out_selected.reserve(static_cast<size_t>(max_m));
        for (const auto& e : cands_desc) {
            if (static_cast<int32_t>(out_selected.size()) >= max_m) break;
            bool good = true;
            float gs = 0.0f, be = 0.0f;
            decode_node_as_query(e.second, tmp_lo, tmp_hi, gs, be);
            for (int32_t r_id : out_selected) {
                if (eval_sim_to_node(r_id, tmp_lo, tmp_hi, gs, be) > e.first) {
                    good = false;
                    break;
                }
            }
            if (good) out_selected.push_back(e.second);
            else discarded.push_back(e.second);
        }
        for (int32_t d_id : discarded) {
            if (static_cast<int32_t>(out_selected.size()) >= max_m) break;
            out_selected.push_back(d_id);
        }
    }

    // Prunes `nb`'s Layer-0 neighbor list + `new_u` down to `M0` while keeping
    // the leading `pinned_cnt` spanning-tree edges `base[0 .. pinned_cnt - 1]` 100% intact.
    // Returns true iff `new_u` is guaranteed present (and pinned when `pin_new_u == true`).
    bool insert_or_prune_layer0_locked(
        int32_t nb,
        int32_t new_u,
        bool pin_new_u,
        int8_t* tmp_lo,
        int8_t* tmp_hi,
        std::vector<ScoreIdx>& scored,
        std::vector<int32_t>& pruned,
        HnswTxnLog* txn
    ) {
        uint8_t* d_ptr = deg0.mutable_data();
        int32_t* base  = adj0.mutable_data() + static_cast<size_t>(nb) * M0;
        int32_t d      = d_ptr[static_cast<size_t>(nb)];
        int32_t p_cnt  = std::min<int32_t>(pinned0[static_cast<size_t>(nb)], d);

        int32_t exist_pos = -1;
        for (int32_t i = 0; i < d; ++i) {
            if (base[i] == new_u) { exist_pos = i; break; }
        }
        if (exist_pos >= 0) {
            if (pin_new_u) {
                if (exist_pos < p_cnt) return true;
                if (p_cnt >= M0) return false;
                if (txn && nb < txn->base_id) {
                    txn->snapshot_layer0(nb, static_cast<uint8_t>(d), static_cast<uint8_t>(p_cnt), base, M0);
                }
                std::swap(base[p_cnt], base[exist_pos]);
                pinned0.mutable_data()[static_cast<size_t>(nb)] = static_cast<uint8_t>(p_cnt + 1);
            }
            return true;
        }

        if (txn && nb < txn->base_id) {
            txn->snapshot_layer0(nb, static_cast<uint8_t>(d), static_cast<uint8_t>(p_cnt), base, M0);
        }

        if (d < M0) {
            base[d] = new_u;
            ++d;
            if (pin_new_u) {
                if (p_cnt >= d) return false;
                std::swap(base[p_cnt], base[d - 1]);
                ++p_cnt;
                pinned0.mutable_data()[static_cast<size_t>(nb)] = static_cast<uint8_t>(p_cnt);
            }
            d_ptr[static_cast<size_t>(nb)] = static_cast<uint8_t>(d);
            return true;
        }

        // `d == M0`: preserve `base[0 .. p_cnt - 1]` (and `new_u` if `pin_new_u`), prune the rest!
        // Compute scored/pruned BEFORE mutating `base`/`pinned0`/`deg0` for strong exception safety.
        float gs = 0.0f, b_nb = 0.0f;
        decode_node_as_query(nb, tmp_lo, tmp_hi, gs, b_nb);
        scored.clear();
        for (int32_t i = p_cnt; i < d; ++i) {
            float s = eval_sim_to_node(base[i], tmp_lo, tmp_hi, gs, b_nb);
            scored.emplace_back(std::isfinite(s) ? s : -FLT_MAX, base[i]);
        }
        const bool do_pin_new = pin_new_u && p_cnt < M0;
        const int32_t new_p_cnt = do_pin_new ? (p_cnt + 1) : p_cnt;
        if (!do_pin_new) {
            float s_u = eval_sim_to_node(new_u, tmp_lo, tmp_hi, gs, b_nb);
            scored.emplace_back(std::isfinite(s_u) ? s_u : -FLT_MAX, new_u);
        }

        const int32_t budget = M0 - new_p_cnt;
        if (budget > 0) {
            std::sort(scored.begin(), scored.end(), [](const ScoreIdx& a, const ScoreIdx& b) {
                return is_better_candidate(a, b);
            });
            select_neighbors_heuristic(scored, budget, pruned, tmp_lo, tmp_hi);
        }

        // All throwing allocations succeeded; apply node mutations noexcept!
        if (do_pin_new) {
            base[p_cnt] = new_u;
            pinned0.mutable_data()[static_cast<size_t>(nb)] = static_cast<uint8_t>(new_p_cnt);
        }
        bool added_unpinned = false;
        if (budget > 0) {
            const int32_t k = std::min<int32_t>(static_cast<int32_t>(pruned.size()), budget);
            for (int32_t i = 0; i < k; ++i) {
                base[new_p_cnt + i] = pruned[static_cast<size_t>(i)];
                if (pruned[static_cast<size_t>(i)] == new_u) added_unpinned = true;
            }
            d_ptr[static_cast<size_t>(nb)] = static_cast<uint8_t>(new_p_cnt + k);
        } else {
            d_ptr[static_cast<size_t>(nb)] = static_cast<uint8_t>(M0);
        }
        return pin_new_u ? do_pin_new : added_unpinned;
    }

    // Connects `u` bidirectionally on `lvl` with Proposition 2(b)(ii) parent-child tree protection on `lvl == 0`!
    void connect_bidirectional(
        int32_t u,
        const std::vector<ScoreIdx>& cands_desc,
        const std::vector<int32_t>& selected,
        int32_t lvl,
        int32_t total_bound,
        VisitedTagTable& vis,
        int8_t* tmp_lo,
        int8_t* tmp_hi,
        HnswTxnLog* txn
    ) {
        std::vector<ScoreIdx> scored;
        std::vector<int32_t> pruned;

        if (lvl == 0) {
            // 1. Pre-populate `u`'s Layer-0 outgoing list BEFORE any reverse edge points to `u`
            //    so no concurrent thread can ever observe `deg0[u] == 0`!
            {
                std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(u) & (kLockStripes - 1)]);
                int32_t* dst = adj0.mutable_data() + static_cast<size_t>(u) * M0;
                int32_t k = 0;
                for (int32_t nb : selected) {
                    if (k >= M0) break;
                    if (nb == u || nb < 0) continue;
                    dst[k++] = nb;
                }
                deg0.mutable_data()[static_cast<size_t>(u)] = static_cast<uint8_t>(k);
            }

            // 2. Claim ONE bidirectionally-pinned discovery parent `p(u)` in the active connected component.
            //    Max pins per vertex `max_pin >= 3` ensures total component pin capacity `>= 3K > 2(K-1)` always!
            const int32_t max_pin = std::max<int32_t>(3, M / 2);
            int32_t pinned_parent = -1;

            auto try_claim_parent = [&](int32_t cand_nb) -> bool {
                if (cand_nb < 0 || cand_nb == u) return false;
                std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(cand_nb) & (kLockStripes - 1)]);
                // Node 0 is always the initial root of the spanning tree even before its first child links
                if (deg0[static_cast<size_t>(cand_nb)] == 0 && cand_nb != 0) return false;
                if (pinned0[static_cast<size_t>(cand_nb)] >= max_pin) return false;
                if (!insert_or_prune_layer0_locked(cand_nb, u, true, tmp_lo, tmp_hi, scored, pruned, txn)) {
                    return false;
                }
                pinned_parent = cand_nb;
                return true;
            };

            for (const auto& c : cands_desc) {
                if (try_claim_parent(c.second)) break;
            }
            // Pigeonhole fallback BFS if all `ef_construction` local hub candidates had `pinned0 == max_pin`
            if (pinned_parent < 0 && !cands_desc.empty()) {
                vis.prepare(total_bound);
                std::vector<int32_t> bfs_q;
                for (const auto& c : cands_desc) {
                    if (c.second >= 0 && c.second < total_bound && !vis.is_visited(c.second)) {
                        vis.mark(c.second);
                        bfs_q.push_back(c.second);
                    }
                }
                int32_t nbs_copy[128];
                for (size_t head = 0; head < bfs_q.size() && pinned_parent < 0; ++head) {
                    const int32_t cur = bfs_q[head];
                    if (try_claim_parent(cur)) break;
                    int32_t cnt = 0;
                    {
                        std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(cur) & (kLockStripes - 1)]);
                        cnt = std::min<int32_t>(deg0[static_cast<size_t>(cur)], 128);
                        std::memcpy(nbs_copy, adj0.data() + static_cast<size_t>(cur) * M0, static_cast<size_t>(cnt) * sizeof(int32_t));
                    }
                    for (int32_t i = 0; i < cnt; ++i) {
                        const int32_t w = nbs_copy[i];
                        if (w >= 0 && w < total_bound && w != u && !vis.is_visited(w)) {
                            vis.mark(w);
                            bfs_q.push_back(w);
                        }
                    }
                }
            }

            // 3. Pin `u -> pinned_parent` at slot 0 of `u`'s Layer-0 outgoing list!
            //    (`u` is freshly inserted with `pinned0[u] == 0 < M0`, so pinning is guaranteed.)
            if (pinned_parent >= 0) {
                std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(u) & (kLockStripes - 1)]);
                (void)insert_or_prune_layer0_locked(u, pinned_parent, true, tmp_lo, tmp_hi, scored, pruned, txn);
            }

            // 4. Add unpinned reverse edges `nb -> u` for remaining heuristic neighbors
            for (int32_t nb : selected) {
                if (nb == u || nb == pinned_parent || nb < 0) continue;
                std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(nb) & (kLockStripes - 1)]);
                insert_or_prune_layer0_locked(nb, u, false, tmp_lo, tmp_hi, scored, pruned, txn);
            }
            return;
        }

        // Upper layer (`lvl >= 1`) bidirectional connection
        {
            std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(u) & (kLockStripes - 1)]);
            upper_adj[static_cast<size_t>(u)][static_cast<size_t>(lvl - 1)] = selected;
        }
        std::vector<int32_t> cur_nbs;
        for (int32_t nb : selected) {
            if (nb == u || nb < 0) continue;
            std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(nb) & (kLockStripes - 1)]);
            if (lvl > node_levels[static_cast<size_t>(nb)]) continue;
            auto& vec = upper_adj[static_cast<size_t>(nb)][static_cast<size_t>(lvl - 1)];
            bool exists = false;
            for (int32_t x : vec) if (x == u) { exists = true; break; }
            if (exists) continue;
            if (txn && nb < txn->base_id) {
                txn->snapshot_upper(nb, lvl, vec);
            }
            if (static_cast<int32_t>(vec.size()) < M) {
                vec.push_back(u);
                continue;
            }
            cur_nbs = vec;
            cur_nbs.push_back(u);
            float gs = 0.0f, b_nb = 0.0f;
            decode_node_as_query(nb, tmp_lo, tmp_hi, gs, b_nb);
            scored.clear();
            scored.reserve(cur_nbs.size());
            for (int32_t cand : cur_nbs) {
                float s = eval_sim_to_node(cand, tmp_lo, tmp_hi, gs, b_nb);
                scored.emplace_back(std::isfinite(s) ? s : -FLT_MAX, cand);
            }
            std::sort(scored.begin(), scored.end(), [](const ScoreIdx& a, const ScoreIdx& b) {
                return is_better_candidate(a, b);
            });
            select_neighbors_heuristic(scored, M, pruned, tmp_lo, tmp_hi);
            vec = std::move(pruned);
        }
    }

    void insert_encoded_range_unlocked(
        int32_t base_id, int32_t N, uint32_t seed, int32_t n_threads, HnswTxnLog* txn = nullptr
    ) {
        const int32_t new_total = base_id + N;
        const int32_t half = plan.eff_dim >> 1;

        for (int32_t i = 0; i < N; ++i) {
            const int32_t id = base_id + i;
            uint64_t h = splitmix64((static_cast<uint64_t>(seed) << 32) ^ static_cast<uint64_t>(static_cast<uint32_t>(id)));
            int32_t lvl = std::min<int32_t>(kBuildMaxHnswLevel, static_cast<int32_t>(-std::log(u01_from_u64(h)) * mult_l));
            node_levels.mutable_data()[static_cast<size_t>(id)] = lvl;
            deg0.mutable_data()[static_cast<size_t>(id)] = 0u;
            pinned0.mutable_data()[static_cast<size_t>(id)] = 0u;
            if (lvl > 0) {
                upper_adj[static_cast<size_t>(id)].assign(static_cast<size_t>(lvl), std::vector<int32_t>{});
            } else {
                upper_adj[static_cast<size_t>(id)].clear();
            }
        }

        auto insert_single = [&](int32_t id, VisitedTagTable& vis, int8_t* q_lo, int8_t* q_hi, int8_t* t_lo, int8_t* t_hi) {
            const int32_t lvl_u = node_levels[static_cast<size_t>(id)];
            int32_t cur_ep = -1;
            int32_t cur_max_lvl = -1;
            {
                std::lock_guard<std::mutex> lk(entry_mtx_);
                if (enter_node < 0) {
                    enter_node = id;
                    max_level = lvl_u;
                    return;
                }
                cur_ep = enter_node;
                cur_max_lvl = max_level;
            }

            std::unique_lock<std::mutex> upper_lk(upper_insert_mtx_, std::defer_lock);
            if (lvl_u > cur_max_lvl) {
                upper_lk.lock();
                std::lock_guard<std::mutex> lk(entry_mtx_);
                cur_ep = enter_node;
                cur_max_lvl = max_level;
            }

            float gscale = 0.0f, bu = 0.0f;
            decode_node_as_query(id, q_lo, q_hi, gscale, bu);
            float ep_sim = eval_sim_to_node(cur_ep, q_lo, q_hi, gscale, bu);
            if (!std::isfinite(ep_sim)) ep_sim = -FLT_MAX;

            for (int32_t l = cur_max_lvl; l > lvl_u; --l) {
                cur_ep = greedy_step_layer(cur_ep, ep_sim, l, q_lo, q_hi, gscale, bu, true);
            }

            const int32_t top_l = std::min(lvl_u, cur_max_lvl);
            std::vector<std::vector<ScoreIdx>> layer_cands(static_cast<size_t>(top_l + 1));
            std::vector<std::vector<int32_t>>  layer_selected(static_cast<size_t>(top_l + 1));

            for (int32_t l = top_l; l >= 0; --l) {
                vis.prepare(new_total);
                TopKQueue res_q;
                search_layer_beam(cur_ep, l, ef_construction, q_lo, q_hi, gscale, bu, vis, res_q, true, nullptr);
                auto& cands = layer_cands[static_cast<size_t>(l)];
                cands.reserve(res_q.size());
                while (!res_q.empty()) { cands.push_back(res_q.top()); res_q.pop(); }
                std::reverse(cands.begin(), cands.end()); // best -> worst
                if (!cands.empty()) cur_ep = cands[0].second;
                select_neighbors_heuristic(
                    cands, (l == 0) ? M0 : M, layer_selected[static_cast<size_t>(l)], t_lo, t_hi
                );
            }

            // Proposition 2(b)(i)+(ii): strictly BOTTOM-UP edge publication (l = 0 .. top_l)!
            for (int32_t l = 0; l <= top_l; ++l) {
                connect_bidirectional(
                    id, layer_cands[static_cast<size_t>(l)], layer_selected[static_cast<size_t>(l)],
                    l, new_total, vis, t_lo, t_hi, txn
                );
            }

            if (lvl_u > cur_max_lvl) {
                std::lock_guard<std::mutex> lk(entry_mtx_);
                if (lvl_u > max_level) {
                    enter_node = id;
                    max_level = lvl_u;
                }
            }
        };

        const int32_t seq_n = (base_id < 64) ? std::min<int32_t>(N, 64 - base_id) : 0;
        {
            VisitedTagTable vis;
            std::vector<int8_t> qlo(static_cast<size_t>(half)), qhi(static_cast<size_t>(half));
            std::vector<int8_t> tlo(static_cast<size_t>(half)), thi(static_cast<size_t>(half));
            for (int32_t i = 0; i < seq_n; ++i) {
                insert_single(base_id + i, vis, qlo.data(), qhi.data(), tlo.data(), thi.data());
            }
        }

        const int32_t rem = N - seq_n;
        if (rem > 0) {
            const int32_t T = (n_threads <= 1 || rem < 128) ? 1 : std::min<int32_t>(n_threads, 16);
            std::atomic<int32_t> next_i{seq_n};
            ThreadPool::instance().parallel_for(T, [&](int32_t) {
                VisitedTagTable vis;
                std::vector<int8_t> qlo(static_cast<size_t>(half)), qhi(static_cast<size_t>(half));
                std::vector<int8_t> tlo(static_cast<size_t>(half)), thi(static_cast<size_t>(half));
                while (true) {
                    const int32_t i = next_i.fetch_add(16, std::memory_order_relaxed);
                    if (i >= N) break;
                    const int32_t i_end = std::min<int32_t>(N, i + 16);
                    for (int32_t k = i; k < i_end; ++k) {
                        insert_single(base_id + k, vis, qlo.data(), qhi.data(), tlo.data(), thi.data());
                    }
                }
            });
        }
        ntotal = new_total;
    }

    void search_core_one_unlocked(
        const float* q_rot, const int8_t* q_lo, const int8_t* q_hi, const float* q_raw,
        float q_scale, float bq_f32, float rq_perp, float out_mul,
        int32_t ef_search, int32_t top_k, int32_t rerank_k,
        const BitsetView& bv, int32_t active_cnt, VisitedTagTable& vis,
        int64_t* out_ids, float* out_scores, bool force_internal_id
    ) const {
        const int32_t edim = plan.eff_dim;
        const int32_t rdim = plan.raw_dim;
        const int32_t nb1  = edim >> 3;
        const bool do_rerank = (rerank_k > 0) && (has_fp16() || has_e8());
        const int32_t pool_k = do_rerank ? std::min<int32_t>(std::max<int32_t>(rerank_k, top_k), active_cnt)
                                         : std::min<int32_t>(top_k, active_cnt);
        const int32_t ef_eff = std::max<int32_t>(ef_search, pool_k);
        const float gscale = q_scale * kLutI8InvScale * rq_perp;

        TopKQueue beam_q;
        // Selectivity fallback planner: `< max(4 * ef_eff, 2% * N)` -> exact bitset SIMD scan!
        if (bv.has_filter() && active_cnt <= std::max<int32_t>(4 * ef_eff, ntotal / 50)) {
            bv.for_each_allowed(ntotal, [&](int32_t id) {
                float s = eval_sim_to_node(id, q_lo, q_hi, gscale, bq_f32);
                push_topk_safe(beam_q, pool_k, s, id);
            });
        } else {
            int32_t cur_ep = enter_node;
            float ep_sim = eval_sim_to_node(cur_ep, q_lo, q_hi, gscale, bq_f32);
            if (!std::isfinite(ep_sim)) ep_sim = -FLT_MAX;
            for (int32_t l = max_level; l >= 1; --l) {
                cur_ep = greedy_step_layer(cur_ep, ep_sim, l, q_lo, q_hi, gscale, bq_f32, false);
            }
            vis.prepare(ntotal);
            search_layer_beam(
                cur_ep, 0, ef_eff, q_lo, q_hi, gscale, bq_f32, vis, beam_q,
                false, bv.has_filter() ? &bv : nullptr
            );
            // Completeness guarantee if filtered beam traversal hit a tombstoned/disallowed pocket
            if (bv.has_filter() && static_cast<int32_t>(beam_q.size()) < pool_k) {
                bv.for_each_allowed(ntotal, [&](int32_t id) {
                    if (!vis.is_visited(id)) {
                        float s = eval_sim_to_node(id, q_lo, q_hi, gscale, bq_f32);
                        push_topk_safe(beam_q, pool_k, s, id);
                    }
                });
            }
            while (static_cast<int32_t>(beam_q.size()) > pool_k) beam_q.pop();
        }

        if (do_rerank && !beam_q.empty()) {
            std::vector<ScoreIdx> cands;
            cands.reserve(beam_q.size());
            while (!beam_q.empty()) { cands.push_back(beam_q.top()); beam_q.pop(); }

            TopKQueue final_pq;
            if (has_fp16() && q_raw != nullptr && fp16_all.size() >= static_cast<size_t>(ntotal) * edim) {
                const uint16_t* fp16_base = fp16_all.data();
                for (const auto& c : cands) {
                    float ex = dot_fp16_f32(fp16_base + static_cast<size_t>(c.second) * edim, q_raw, rdim);
                    push_topk_safe(final_pq, top_k, ex, c.second);
                }
            } else if (has_e8() && q_rot != nullptr && e8_alpha.size() >= static_cast<size_t>(ntotal)) {
                std::vector<float> adc(static_cast<size_t>(nb1) * 240);
                e8_build_adc_lut(q_rot, edim, adc.data());
                const uint8_t* c_base  = e8_codes.data();
                const uint16_t* a_base = e8_alpha.data();
                const uint8_t* p4_base = packed4.data();
                const int32_t half     = edim >> 1;
                for (const auto& c : cands) {
                    const uint8_t* e8_ptr = c_base + static_cast<size_t>(c.second) * nb1;
                    float raw_dot = e8_dot_adc(e8_ptr, adc.data(), nb1)
                                  - e8_orth_corr_packed4(e8_ptr, p4_base + static_cast<size_t>(c.second) * half, q_rot, nb1);
                    float e8_sc = raw_dot * fp16_bits_to_f32(a_base[c.second]) * rq_perp;
                    push_topk_safe(final_pq, top_k, c.first + e8_sc, c.second);
                }
            } else {
                for (const auto& c : cands) push_topk_safe(final_pq, top_k, c.first, c.second);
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

        while (static_cast<int32_t>(beam_q.size()) > top_k) beam_q.pop();
        const int32_t k = static_cast<int32_t>(beam_q.size());
        for (int32_t pos = k - 1; pos >= 0; --pos) {
            out_scores[pos] = beam_q.top().first * out_mul;
            out_ids[pos]    = map_ext_id(beam_q.top().second, force_internal_id);
            beam_q.pop();
        }
        for (int32_t pos = k; pos < top_k; ++pos) {
            out_ids[pos] = -1;
            out_scores[pos] = -std::numeric_limits<float>::infinity();
        }
    }

    void search_single_raw_unlocked(
        const float* q_in, int32_t top_k, int32_t ef_search, int32_t rerank_k,
        const BitsetView& bv, int32_t active_cnt,
        PreparedQueryScratch& qs, VisitedTagTable& vis,
        int64_t* out_ids, float* out_scores
    ) const {
        const bool apl_active = use_apl() && !mu_pole.empty();
        prepare_raw_query_cpp(
            q_in, plan, metric, apl_active, false,
            apl_active ? mu_pole.data() : nullptr, false, qs
        );
        const float out_mul = (metric == Metric::kMips) ? mips_norm_scale : 1.0f;
        search_core_one_unlocked(
            qs.q_rot.data(), qs.q_lo.data(), qs.q_hi.data(), qs.q_pad.data(),
            qs.q_scale, qs.bq, qs.rq_perp, out_mul,
            ef_search, top_k, rerank_k, bv, active_cnt, vis,
            out_ids, out_scores, false
        );
    }

    Status open_file(const char* path, bool as_mmap, bool verify_crc) {
        if (!path || path[0] == '\0') return Status::kErrInvalidArg;
        char magic[8] = {0};
        if (std::FILE* fp = std::fopen(path, "rb")) {
            size_t nr = std::fread(magic, 1, 8, fp);
            std::fclose(fp);
            if (nr == 8 && std::memcmp(magic, "SVDBHNS2", 8) == 0) {
                if (as_mmap) return Status::kErrInvalidArg;
                return load_legacy_v2(path);
            }
        }
        return open_svdb3(path, as_mmap, verify_crc);
    }

    void swap_state_unlocked(HnswIndex& other) noexcept {
        using std::swap;
        swap(plan, other.plan);
        swap(metric, other.metric);
        swap(flags, other.flags);
        swap(M, other.M);
        swap(M0, other.M0);
        swap(ef_construction, other.ef_construction);
        swap(mips_norm_scale, other.mips_norm_scale);
        swap(mult_l, other.mult_l);
        swap(ntotal, other.ntotal);
        swap(capacity, other.capacity);
        swap(enter_node, other.enter_node);
        swap(max_level, other.max_level);
        swap(is_readonly_view, other.is_readonly_view);
        swap(is_upper_csr_flat, other.is_upper_csr_flat);
        swap(mu_pole, other.mu_pole);
        swap(packed4, other.packed4);
        swap(alpha4, other.alpha4);
        swap(beta_apl, other.beta_apl);
        swap(node_levels, other.node_levels);
        swap(deg0, other.deg0);
        swap(adj0, other.adj0);
        swap(e8_codes, other.e8_codes);
        swap(e8_alpha, other.e8_alpha);
        swap(fp16_all, other.fp16_all);
        swap(ext_ids, other.ext_ids);
        swap(deleted_bits, other.deleted_bits);
        swap(csr_upper_offsets, other.csr_upper_offsets);
        swap(csr_upper_flat, other.csr_upper_flat);
        swap(upper_adj, other.upper_adj);
        swap(pinned0, other.pinned0);
        swap(mmap_owner, other.mmap_owner);
        swap(has_valid_pinned0_, other.has_valid_pinned0_);
        swap(mips_max_norm_, other.mips_max_norm_);
    }

    Status open_svdb3(const char* path, bool as_mmap, bool verify_crc) {
        // Hold WriteLock across the entire load+swap so concurrent add/remove operations
        // remain strictly linearizable (zero lost writes) while keeping strong error safety.
        WriteLock lk(rw_mtx_);
        HnswIndex tmp;
        Status st = tmp.open_svdb3_fresh(path, as_mmap, verify_crc);
        if (st != Status::kOk) return st;
        swap_state_unlocked(tmp);
        return Status::kOk;
    }

    Status open_svdb3_fresh(const char* path, bool as_mmap, bool verify_crc) {
        Svdb3Reader rdr;
        Status st = rdr.open(path, "SVDB3HNS", verify_crc);
        if (st != Status::kOk) return st;

        clear_unlocked();
        const auto& h = rdr.header;
        if (h.param1 < 4 || h.param1 > 64 || h.param2 < h.param1 || h.param2 > 128 || h.param3 <= 0) {
            return Status::kErrCorrupt;
        }
        if ((h.ntotal == 0 && (h.param4 != -1 || h.param5 != -1)) ||
            (h.ntotal > 0 && (h.param4 < 0 || h.param4 >= h.ntotal || h.param5 < 0 || h.param5 > kLoadMaxHnswLevel))) {
            return Status::kErrCorrupt;
        }

        if (h.sign_mode > 2u || !std::isfinite(h.mips_norm_scale) || h.mips_norm_scale <= 0.0f) {
            return Status::kErrCorrupt;
        }
        uint32_t saved_seed = 20261204u;
        if (rdr.find_section(kSecPlanSeed) != nullptr) {
            std::vector<uint32_t> sv;
            if (rdr.load_vec(kSecPlanSeed, sv, true, 1) != Status::kOk) return Status::kErrCorrupt;
            saved_seed = sv[0];
        }
        SignMode sm = static_cast<SignMode>(h.sign_mode);
        if (!plan.init(h.raw_dim, saved_seed, sm) || plan.eff_dim != h.eff_dim) {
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

        M = h.param1;
        M0 = h.param2;
        ef_construction = h.param3;
        enter_node = h.param4;
        max_level = h.param5;
        mult_l = 1.0 / std::log(static_cast<double>(M));
        flags = h.flags;
        metric = ((flags & kFlagMips) != 0u) ? Metric::kMips : Metric::kCosine;
        mips_norm_scale = h.mips_norm_scale;
        ntotal = h.ntotal;
        mips_max_norm_ = (ntotal > 0 && metric == Metric::kMips) ? (mips_norm_scale * 64.0f) : 0.0f;
        capacity = as_mmap ? 0 : h.ntotal;
        has_valid_pinned0_ = (ntotal == 0);

        const size_t nt = static_cast<size_t>(ntotal);
        const size_t ed = static_cast<size_t>(h.eff_dim);
        const size_t hd = ed >> 1;
        const size_t nb = ed >> 3;

        if (use_apl()) {
            const bool req_mu = (nt > 0);
            if (rdr.load_vec(kSecMuPole, mu_pole, req_mu, ed) != Status::kOk ||
                (!mu_pole.empty() && !all_finite_f32(mu_pole.data(), mu_pole.size()))) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
        }
        if (nt == 0) {
            if (rdr.find_section(kSecPacked4) != nullptr || rdr.find_section(kSecAlpha4) != nullptr ||
                rdr.find_section(kSecAdj0) != nullptr || rdr.find_section(kSecDeg0) != nullptr ||
                rdr.find_section(kSecNodeLevels) != nullptr || rdr.find_section(kSecUpperOffsets) != nullptr ||
                rdr.find_section(kSecExtIds) != nullptr || rdr.find_section(kSecDeletedBits) != nullptr) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
        }
        if (nt > 0) {
            if (rdr.load_store(kSecPacked4,    packed4,     as_mmap, true, nt * hd) != Status::kOk ||
                rdr.load_store(kSecAlpha4,     alpha4,      as_mmap, true, nt)      != Status::kOk ||
                rdr.load_store(kSecNodeLevels, node_levels, as_mmap, true, nt)      != Status::kOk ||
                rdr.load_store(kSecDeg0,       deg0,        as_mmap, true, nt)      != Status::kOk ||
                rdr.load_store(kSecAdj0,       adj0,        as_mmap, true, nt * static_cast<size_t>(M0)) != Status::kOk ||
                rdr.load_store(kSecUpperOffsets, csr_upper_offsets, as_mmap, true)  != Status::kOk ||
                rdr.load_store(kSecUpperFlat,    csr_upper_flat,    as_mmap, false) != Status::kOk) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            const uint8_t* pinned0_check = nullptr;
            if (rdr.find_section(kSecPinned0) != nullptr) {
                if (rdr.load_store(kSecPinned0, pinned0, as_mmap, true, nt) != Status::kOk) {
                    clear_unlocked(); return Status::kErrCorrupt;
                }
                has_valid_pinned0_ = true;
                pinned0_check = pinned0.data();
            }
            if (use_apl() && rdr.load_store(kSecBetaApl, beta_apl, as_mmap, true, nt) != Status::kOk) {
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

            // Structural graph validation (including full intermediate prefix-sum check on `node_base`!)
            if (node_levels[static_cast<size_t>(enter_node)] < max_level) { clear_unlocked(); return Status::kErrCorrupt; }
            int64_t sum_ul = 0;
            for (int32_t u = 0; u < ntotal; ++u) {
                const int32_t lv = node_levels[static_cast<size_t>(u)];
                if (lv < 0 || lv > max_level) { clear_unlocked(); return Status::kErrCorrupt; }
                sum_ul += lv;
                const int32_t d0 = deg0[static_cast<size_t>(u)];
                if (d0 > M0) { clear_unlocked(); return Status::kErrCorrupt; }
                if (pinned0_check && pinned0_check[static_cast<size_t>(u)] > static_cast<uint8_t>(d0)) {
                    clear_unlocked(); return Status::kErrCorrupt;
                }
                const int32_t* base = adj0.data() + static_cast<size_t>(u) * M0;
                for (int32_t j = 0; j < d0; ++j) {
                    if (base[j] < 0 || base[j] >= ntotal || base[j] == u) { clear_unlocked(); return Status::kErrCorrupt; }
                }
            }
            if (sum_ul < 0 || sum_ul > static_cast<int64_t>(INT32_MAX) - 2) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            const size_t expected_uoff = (nt + 1) + static_cast<size_t>(sum_ul + 1);
            if (csr_upper_offsets.size() != expected_uoff) { clear_unlocked(); return Status::kErrCorrupt; }
            const int32_t* node_base = csr_upper_offsets.data();
            const int32_t* layer_off = csr_upper_offsets.data() + (nt + 1);
            int32_t cur_ul = 0;
            for (int32_t u = 0; u < ntotal; ++u) {
                if (node_base[u] != cur_ul) { clear_unlocked(); return Status::kErrCorrupt; }
                cur_ul += node_levels[static_cast<size_t>(u)];
            }
            if (node_base[nt] != cur_ul) { clear_unlocked(); return Status::kErrCorrupt; }
            if (layer_off[0] != 0) { clear_unlocked(); return Status::kErrCorrupt; }
            for (int64_t s = 0; s < sum_ul; ++s) {
                if (layer_off[s + 1] < layer_off[s]) { clear_unlocked(); return Status::kErrCorrupt; }
            }
            if (layer_off[sum_ul] < 0 || static_cast<size_t>(layer_off[sum_ul]) != csr_upper_flat.size()) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            for (int32_t u = 0; u < ntotal; ++u) {
                const int32_t lv = node_levels[static_cast<size_t>(u)];
                const int32_t ubase = node_base[u];
                for (int32_t l = 1; l <= lv; ++l) {
                    const int32_t e0 = layer_off[ubase + (l - 1)];
                    const int32_t e1 = layer_off[ubase + l];
                    for (int32_t e = e0; e < e1; ++e) {
                        const int32_t nb_id = csr_upper_flat[static_cast<size_t>(e)];
                        if (nb_id < 0 || nb_id >= ntotal || nb_id == u ||
                            node_levels[static_cast<size_t>(nb_id)] < l) {
                            clear_unlocked(); return Status::kErrCorrupt;
                        }
                    }
                }
            }
            is_upper_csr_flat = true;
        }

        if (as_mmap) {
            is_readonly_view = true;
            mmap_owner = rdr.mmap_region;
        }
        return Status::kOk;
    }

    // Seamless backward-compatible loader for legacy `SVDBHNS2` files (linearizable & transactional!)
    Status load_legacy_v2(const char* path) {
        WriteLock lk(rw_mtx_);
        HnswIndex tmp;
        Status st = tmp.load_legacy_v2_fresh(path);
        if (st != Status::kOk) return st;
        swap_state_unlocked(tmp);
        return Status::kOk;
    }

    Status load_legacy_v2_fresh(const char* path) {
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return Status::kErrIo;
        const int64_t fsz = file_size_64(fp);
        if (fsz < 52) { std::fclose(fp); return Status::kErrCorrupt; }

        LegacyFnv1aReader r{fp, static_cast<uint64_t>(fsz) - 8ULL, kFnv1aOffsetBasis};
        char magic[8] = {0};
        uint32_t endian = 0, fl = 0;
        int32_t d = 0, m_deg = 0, m0_deg = 0, efc = 0, nt = 0, ep = -1, ml = -1;
        if (!r.read_bytes(magic, 8) || std::memcmp(magic, "SVDBHNS2", 8) != 0 ||
            !r.read_pod(endian) || endian != 0x01020304u ||
            !r.read_pod(d) || !r.read_pod(m_deg) || !r.read_pod(m0_deg) ||
            !r.read_pod(efc) || !r.read_pod(nt) || !r.read_pod(fl) ||
            !r.read_pod(ep) || !r.read_pod(ml) ||
            d <= 0 || d > kMaxSupportedDim || (d % 32) != 0 || m_deg < 4 || m_deg > 64 ||
            m0_deg < m_deg || m0_deg > 128 || efc <= 0 || nt < 0) {
            std::fclose(fp);
            return Status::kErrCorrupt;
        }
        if ((nt == 0 && (ep != -1 || ml != -1)) || (nt > 0 && (ep < 0 || ep >= nt || ml < 0 || ml > kLoadMaxHnswLevel))) {
            std::fclose(fp);
            return Status::kErrCorrupt;
        }

        const uint64_t half_u = static_cast<uint64_t>(d >> 1);
        const uint64_t nb1_u  = static_cast<uint64_t>(d >> 3);
        const uint64_t nt_u   = static_cast<uint64_t>(nt);
        const uint64_t min_bpn = half_u + 2ULL + ((fl & kFlagUseApl) ? 2ULL : 0ULL)
                               + 4ULL + 1ULL + static_cast<uint64_t>(m0_deg) * 4ULL
                               + ((fl & kFlagHasE8) ? (nb1_u + 2ULL) : 0ULL)
                               + ((fl & kFlagHasFp16) ? (static_cast<uint64_t>(d) * 2ULL) : 0ULL);
        if (nt_u > 0 && nt_u > r.remaining / std::max<uint64_t>(1ULL, min_bpn)) {
            std::fclose(fp);
            return Status::kErrCorrupt;
        }

        clear_unlocked();
        if (!plan.init(d, 20261204u, SignMode::kSplitMix64) || plan.eff_dim != d) {
            std::fclose(fp);
            clear_unlocked();
            return Status::kErrCorrupt;
        }
        M = m_deg;
        M0 = m0_deg;
        ef_construction = efc;
        mult_l = 1.0 / std::log(static_cast<double>(M));
        flags = fl;
        metric = ((fl & kFlagMips) != 0u) ? Metric::kMips : Metric::kCosine;
        mips_max_norm_ = (nt > 0 && metric == Metric::kMips) ? (mips_norm_scale * 64.0f) : 0.0f;
        reserve_capacity_unlocked(nt);
        ntotal = nt;
        enter_node = ep;
        max_level = ml;

        const size_t hd = static_cast<size_t>(d >> 1);
        const size_t nb = static_cast<size_t>(d >> 3);
        bool ok = r.read_bytes(packed4.mutable_data(), nt_u * hd)
               && r.read_bytes(alpha4.mutable_data(),  nt_u * sizeof(uint16_t));
        if (ok && use_apl()) ok = r.read_bytes(beta_apl.mutable_data(), nt_u * sizeof(uint16_t));
        if (ok) {
            ok = r.read_bytes(node_levels.mutable_data(), nt_u * sizeof(int32_t))
              && r.read_bytes(deg0.mutable_data(),        nt_u * sizeof(uint8_t))
              && r.read_bytes(adj0.mutable_data(),        nt_u * static_cast<size_t>(m0_deg) * sizeof(int32_t));
        }
        for (int32_t i = 0; ok && i < nt; ++i) {
            int32_t lv = node_levels[static_cast<size_t>(i)];
            if (lv < 0 || lv > kLoadMaxHnswLevel) { ok = false; break; }
            if (lv > 0) {
                upper_adj[static_cast<size_t>(i)].resize(static_cast<size_t>(lv));
                for (int32_t l = 1; ok && l <= lv; ++l) {
                    ok = r.read_vec(upper_adj[static_cast<size_t>(i)][static_cast<size_t>(l - 1)], 1024);
                }
            }
        }
        if (ok && has_e8()) {
            ok = r.read_bytes(e8_codes.mutable_data(), nt_u * nb)
              && r.read_bytes(e8_alpha.mutable_data(), nt_u * sizeof(uint16_t));
        }
        if (ok && has_fp16()) {
            ok = r.read_bytes(fp16_all.mutable_data(), nt_u * static_cast<size_t>(d) * sizeof(uint16_t));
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

        // Post-CRC structural check
        bool valid = !(nt > 0 && node_levels[static_cast<size_t>(ep)] < ml);
        for (int32_t i = 0; valid && i < nt; ++i) {
            int32_t d0 = deg0[static_cast<size_t>(i)];
            if (d0 > m0_deg || node_levels[static_cast<size_t>(i)] > ml) { valid = false; break; }
            const int32_t* base = adj0.data() + static_cast<size_t>(i) * m0_deg;
            for (int32_t j = 0; j < d0; ++j) {
                if (base[j] < 0 || base[j] >= nt || base[j] == i) { valid = false; break; }
            }
            for (int32_t l = 1; valid && l <= node_levels[static_cast<size_t>(i)]; ++l) {
                for (int32_t nb_id : upper_adj[static_cast<size_t>(i)][static_cast<size_t>(l - 1)]) {
                    if (nb_id < 0 || nb_id >= nt || nb_id == i ||
                        node_levels[static_cast<size_t>(nb_id)] < l) {
                        valid = false;
                        break;
                    }
                }
            }
        }
        if (valid && has_e8()) {
            for (size_t k = 0; k < nt_u * nb; ++k) if (e8_codes[k] >= 240u) { valid = false; break; }
        }
        if (!valid) {
            clear_unlocked();
            return Status::kErrCorrupt;
        }
        rebuild_spanning_tree_pins_unlocked();
        return Status::kOk;
    }
};

} // namespace dot_sph
