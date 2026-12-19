// include/dot_sph/flat_index.hpp
// =============================================================================
// Native C++17 Zero-Unpack 4-Bit Flat & 1b->4b->E8/FP16 Cascade Engine (`SVDB3FLT`).
//   - Thread-safe (`std::shared_mutex`: concurrent readers, exclusive writers).
//   - 1q path: multi-threaded `dot_sph4_i8_4x` (64B cache-line blocked) + optional
//     1-bit Hamming cascade + Bridge 09 E8-240 / FP16 top-R reranking.
//   - Batch path (`nq >= 4`): `dot_sph4_2v_4q` Zero-Unpack SDOT Micro-GEMM.
//   - Supports 64-bit external IDs, `remove_ids` tombstones, `BitsetView` pre-filters,
//     and zero-copy `mmap` read-only views (`< 1 ms` startup).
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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_set>
#include <vector>

namespace dot_sph {

class FlatIndex {
public:
    PaleyPlan plan;
    Metric metric = Metric::kCosine;
    uint32_t flags = kFlagUseApl;
    float mips_norm_scale = 1.0f;
    int32_t ntotal = 0;
    bool is_readonly_view = false;

    std::vector<float> mu_pole;       // [eff_dim] if use_apl()
    DualStore<uint8_t> packed4;       // [ntotal * half]
    DualStore<uint16_t> alpha4;       // [ntotal]
    DualStore<uint16_t> beta_apl;     // [ntotal] if use_apl()
    DualStore<uint8_t> packed1;       // [ntotal * nb1] if has_1bit()
    DualStore<uint16_t> alpha1;       // [ntotal] if has_1bit()
    DualStore<uint8_t> e8_codes;      // [ntotal * nb1] if has_e8()
    DualStore<uint16_t> e8_alpha;     // [ntotal] if has_e8()
    DualStore<uint16_t> fp16_all;     // [ntotal * eff_dim] if has_fp16()
    DualStore<int64_t> ext_ids;       // [ntotal] optional custom 64-bit IDs (0 B when sequential!)
    DualStore<uint64_t> deleted_bits; // [ceil(ntotal/64)] optional tombstones (0 B when none!)

    std::shared_ptr<MmapRegion> mmap_owner;

    FlatIndex() = default;

    bool use_apl() const noexcept  { return (flags & kFlagUseApl)  != 0u; }
    bool has_1bit() const noexcept { return (flags & kFlagHas1Bit) != 0u; }
    bool has_e8() const noexcept   { return (flags & kFlagHasE8)   != 0u; }
    bool has_fp16() const noexcept { return (flags & kFlagHasFp16) != 0u; }

    Status init(
        int32_t raw_dim,
        Metric m = Metric::kCosine,
        uint32_t fl = kFlagUseApl,
        uint32_t seed = 20261204u,
        SignMode sm = SignMode::kSplitMix64
    ) {
        WriteLock lk(rw_mtx_);
        if (raw_dim <= 0) return Status::kErrInvalidArg;
        clear_unlocked();
        if (!plan.init(raw_dim, seed, sm)) return Status::kErrInvalidArg;
        metric = m;
        flags = fl;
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

    Status set_apl_pole(const float* pole_eff, int32_t len) {
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        if (!pole_eff || len <= 0 || len > plan.eff_dim) return Status::kErrInvalidArg;
        if (!all_finite_f32(pole_eff, static_cast<size_t>(len))) return Status::kErrInvalidArg;
        mu_pole.assign(static_cast<size_t>(plan.eff_dim), 0.0f);
        std::memcpy(mu_pole.data(), pole_eff, static_cast<size_t>(len) * sizeof(float));
        return Status::kOk;
    }

    uint64_t ram_bytes() const noexcept {
        ReadLock lk(rw_mtx_);
        return packed4.byte_size() + alpha4.byte_size() + beta_apl.byte_size()
             + packed1.byte_size() + alpha1.byte_size()
             + e8_codes.byte_size() + e8_alpha.byte_size()
             + fp16_all.byte_size() + ext_ids.byte_size() + deleted_bits.byte_size()
             + mu_pole.size() * sizeof(float);
    }

    int32_t ntotal_safe() const noexcept { ReadLock lk(rw_mtx_); return ntotal; }
    int32_t raw_dim_safe() const noexcept { ReadLock lk(rw_mtx_); return plan.raw_dim; }
    int32_t eff_dim_safe() const noexcept { ReadLock lk(rw_mtx_); return plan.eff_dim; }
    uint32_t flags_safe() const noexcept { ReadLock lk(rw_mtx_); return flags; }
    uint32_t seed_safe() const noexcept { ReadLock lk(rw_mtx_); return plan.seed; }
    uint32_t sign_mode_safe() const noexcept { ReadLock lk(rw_mtx_); return static_cast<uint32_t>(plan.sign_mode); }
    bool has_custom_ext_ids_safe() const noexcept { ReadLock lk(rw_mtx_); return !ext_ids.empty(); }
    bool is_readonly_safe() const noexcept { ReadLock lk(rw_mtx_); return is_readonly_view; }

    // Zero-copy buffer pointers: strictly restricted to immutable read-only `mmap` views.
    // On mutable RAM indices, returns `Status::kErrInvalidArg` so callers use `copy_raw_buffers_safe()`.
    Status get_raw_buffers_safe(
        const uint8_t** out_packed4,
        const uint16_t** out_alpha4,
        const uint16_t** out_beta_apl,
        const uint8_t** out_packed1,
        const uint16_t** out_alpha1
    ) const noexcept {
        ReadLock lk(rw_mtx_);
        if (!is_readonly_view) {
            if (out_packed4)  *out_packed4  = nullptr;
            if (out_alpha4)   *out_alpha4   = nullptr;
            if (out_beta_apl) *out_beta_apl = nullptr;
            if (out_packed1)  *out_packed1  = nullptr;
            if (out_alpha1)   *out_alpha1   = nullptr;
            return Status::kErrInvalidArg;
        }
        if (out_packed4)  *out_packed4  = packed4.empty()  ? nullptr : packed4.data();
        if (out_alpha4)   *out_alpha4   = alpha4.empty()   ? nullptr : alpha4.data();
        if (out_beta_apl) *out_beta_apl = beta_apl.empty() ? nullptr : beta_apl.data();
        if (out_packed1)  *out_packed1  = packed1.empty()  ? nullptr : packed1.data();
        if (out_alpha1)   *out_alpha1   = alpha1.empty()   ? nullptr : alpha1.data();
        return Status::kOk;
    }

    // Atomic ReadLock snapshot copy into caller-owned buffers (eliminates mutable raw-pointer UAF / TOCTOU).
    Status copy_raw_buffers_safe(
        uint8_t* out_packed4,
        uint16_t* out_alpha4,
        uint16_t* out_beta_apl,
        uint8_t* out_packed1,
        uint16_t* out_alpha1,
        int32_t max_n,
        int32_t* out_actual_n
    ) const noexcept {
        if (max_n < 0) return Status::kErrInvalidArg;
        ReadLock lk(rw_mtx_);
        const int32_t n = ntotal;
        if (out_actual_n) *out_actual_n = n;
        if (n == 0) return Status::kOk;
        if (max_n < n) return Status::kErrInvalidArg;

        const size_t nu   = static_cast<size_t>(n);
        const size_t half = static_cast<size_t>(plan.eff_dim >> 1);
        const size_t nb1  = static_cast<size_t>(plan.eff_dim >> 3);

        if (out_packed4  && !packed4.empty())  std::memcpy(out_packed4,  packed4.data(),  nu * half * sizeof(uint8_t));
        if (out_alpha4   && !alpha4.empty())   std::memcpy(out_alpha4,   alpha4.data(),   nu * sizeof(uint16_t));
        if (out_beta_apl && !beta_apl.empty()) std::memcpy(out_beta_apl, beta_apl.data(), nu * sizeof(uint16_t));
        if (out_packed1  && !packed1.empty())  std::memcpy(out_packed1,  packed1.data(),  nu * nb1  * sizeof(uint8_t));
        if (out_alpha1   && !alpha1.empty())   std::memcpy(out_alpha1,   alpha1.data(),   nu * sizeof(uint16_t));
        return Status::kOk;
    }

    Status add_raw(
        const float* X_raw,
        const int64_t* ids, // optional [N]
        int32_t N,
        int32_t n_threads = 4
    ) {
        if (!X_raw || N <= 0) return Status::kErrInvalidArg;
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        if (plan.eff_dim <= 0) return Status::kErrInvalidArg;
        if (ntotal > INT32_MAX - N) return Status::kErrOutOfMem;

        const int32_t edim = plan.eff_dim;
        const int32_t rdim = plan.raw_dim;
        const int32_t half = edim >> 1;
        const int32_t nb1  = edim >> 3;

        const size_t old_n = static_cast<size_t>(ntotal);
        const size_t new_n = old_n + static_cast<size_t>(N);
        const bool had_ext_ids  = !ext_ids.empty();
        const bool had_del_bits = !deleted_bits.empty();
        const bool had_mu_pole  = !mu_pole.empty();
        const float old_mips_scale = mips_norm_scale;
        const float old_mips_max   = mips_max_norm_;

        auto rollback_all = [&]() noexcept {
            packed4.vec().resize(old_n * static_cast<size_t>(half));
            alpha4.vec().resize(old_n);
            if (use_apl()) beta_apl.vec().resize(old_n);
            if (has_1bit()) {
                packed1.vec().resize(old_n * static_cast<size_t>(nb1));
                alpha1.vec().resize(old_n);
            }
            if (has_e8()) {
                e8_codes.vec().resize(old_n * static_cast<size_t>(nb1));
                e8_alpha.vec().resize(old_n);
            }
            if (has_fp16()) fp16_all.vec().resize(old_n * static_cast<size_t>(edim));
            if (had_ext_ids) ext_ids.vec().resize(old_n); else ext_ids.clear();
            if (had_del_bits) deleted_bits.vec().resize((old_n + 63u) >> 6); else deleted_bits.clear();
            if (!had_mu_pole) mu_pole.clear();
            mips_norm_scale = old_mips_scale;
            mips_max_norm_  = old_mips_max;
        };

        bool do_mips_rescale = false;
        float eff_mips_scale = (ntotal == 0) ? 1.0f : old_mips_scale;
        float eff_mips_max   = (ntotal == 0) ? 0.0f : old_mips_max;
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
            }
        }

        try {
            packed4.vec().resize(new_n * static_cast<size_t>(half));
            alpha4.vec().resize(new_n);
            if (use_apl()) beta_apl.vec().resize(new_n);
            if (has_1bit()) {
                packed1.vec().resize(new_n * static_cast<size_t>(nb1));
                alpha1.vec().resize(new_n);
            }
            if (has_e8()) {
                e8_codes.vec().resize(new_n * static_cast<size_t>(nb1));
                e8_alpha.vec().resize(new_n);
            }
            if (has_fp16()) {
                fp16_all.vec().resize(new_n * static_cast<size_t>(edim));
            }
            if (ids != nullptr || had_ext_ids) {
                if (!had_ext_ids && old_n > 0) {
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
            if (had_del_bits) {
                deleted_bits.vec().resize((new_n + 63u) >> 6, 0ULL);
            }

            if (ntotal == 0 && use_apl() && mu_pole.empty()) {
                compute_apl_pole_raw(X_raw, N, rdim, edim, mu_pole);
            }

            const bool apl_active = use_apl() && !mu_pole.empty();
            encode_global_batch_cpp(
                X_raw, N, plan, metric, eff_mips_scale,
                apl_active, apl_active ? mu_pole.data() : nullptr, nullptr,
                has_1bit(), has_e8(), has_fp16(), n_threads,
                packed4.mutable_data() + old_n * static_cast<size_t>(half),
                alpha4.mutable_data() + old_n,
                use_apl()  ? (beta_apl.mutable_data() + old_n) : nullptr,
                has_1bit() ? (packed1.mutable_data()  + old_n * static_cast<size_t>(nb1)) : nullptr,
                has_1bit() ? (alpha1.mutable_data()   + old_n) : nullptr,
                has_e8()   ? (e8_codes.mutable_data() + old_n * static_cast<size_t>(nb1)) : nullptr,
                has_e8()   ? (e8_alpha.mutable_data() + old_n) : nullptr,
                has_fp16() ? (fp16_all.mutable_data() + old_n * static_cast<size_t>(edim)) : nullptr
            );
        } catch (const std::bad_alloc&) {
            rollback_all();
            return Status::kErrOutOfMem;
        } catch (...) {
            rollback_all();
            throw;
        }

        // All throwing operations succeeded; commit deferred MIPS rescale & ntotal noexcept!
        if (do_mips_rescale && old_n > 0) {
            rescale_fp16_buffer(alpha4.mutable_data(), old_n, mips_ratio);
            if (use_apl())  rescale_fp16_buffer(beta_apl.mutable_data(), old_n, mips_ratio);
            if (has_1bit()) rescale_fp16_buffer(alpha1.mutable_data(), old_n, mips_ratio);
            if (has_e8())   rescale_fp16_buffer(e8_alpha.mutable_data(), old_n, mips_ratio);
            if (has_fp16()) rescale_fp16_buffer(fp16_all.mutable_data(), old_n * static_cast<size_t>(edim), mips_ratio);
        }
        mips_norm_scale = eff_mips_scale;
        mips_max_norm_  = eff_mips_max;
        ntotal = static_cast<int32_t>(new_n);
        return Status::kOk;
    }

    Status remove_ids(const int64_t* target_ids, int32_t n_ids, int32_t* out_removed = nullptr) {
        if (out_removed) *out_removed = 0;
        if (!target_ids || n_ids < 0) return Status::kErrInvalidArg;
        if (n_ids == 0) return Status::kOk;
        WriteLock lk(rw_mtx_);
        if (is_readonly_view) return Status::kErrReadOnly;
        if (ntotal <= 0) return Status::kOk;

        const size_t n_words = (static_cast<size_t>(ntotal) + 63u) >> 6;
        if (deleted_bits.empty()) {
            deleted_bits.resize(n_words, 0ULL);
        }
        uint64_t* del = deleted_bits.mutable_data();
        int32_t removed = 0;

        if (ext_ids.empty()) {
            for (int32_t k = 0; k < n_ids; ++k) {
                int64_t id = target_ids[k];
                if (id >= 0 && id < static_cast<int64_t>(ntotal)) {
                    size_t w = static_cast<size_t>(id) >> 6;
                    uint64_t m = 1ULL << (static_cast<uint32_t>(id) & 63u);
                    if ((del[w] & m) == 0ULL) {
                        del[w] |= m;
                        ++removed;
                    }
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
                            if ((del[w] & m) == 0ULL) {
                                del[w] |= m;
                                ++removed;
                            }
                        }
                    }
                } catch (const std::bad_alloc&) {
                    return Status::kErrOutOfMem;
                }
            } else {
                for (int32_t i = 0; i < lim; ++i) {
                    const int64_t cur = eid[i];
                    for (int32_t k = 0; k < n_ids; ++k) {
                        if (cur == target_ids[k]) {
                            size_t w = static_cast<size_t>(i) >> 6;
                            uint64_t m = 1ULL << (static_cast<uint32_t>(i) & 63u);
                            if ((del[w] & m) == 0ULL) {
                                del[w] |= m;
                                ++removed;
                            }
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
        int32_t cascade_1bit_m,     // > 0 activates 1-bit -> 4-bit cascade
        int32_t rerank_k,           // > 0 activates E8-240 or FP16 rerank (pool_k = max(rerank_k, top_k))
        const uint64_t* allow_bits, // optional bitset over internal [0..ntotal-1]
        size_t allow_words,
        int32_t n_threads,
        int64_t* out_ids,           // [nq, top_k]
        float* out_scores           // [nq, top_k]
    ) const {
        if (!Q_raw || !out_ids || !out_scores || nq <= 0 || top_k <= 0) {
            return Status::kErrInvalidArg;
        }
        ReadLock lk(rw_mtx_);
        if (ntotal <= 0) {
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

        const bool do_cascade = (cascade_1bit_m > 0) && has_1bit();
        // Fast batch Micro-GEMM path (`dot_sph4_2v_4q`) when `nq >= 4` and unfiltered 4-bit scan
        if (nq >= 4 && !do_cascade && !bv.has_filter()) {
            search_batch_2v_4q_unlocked(Q_raw, nq, top_k, rerank_k, n_threads, out_ids, out_scores);
            return Status::kOk;
        }

        if (nq == 1) {
            PreparedQueryScratch qs;
            search_single_unlocked(
                Q_raw, top_k, cascade_1bit_m, rerank_k, bv, n_threads,
                qs, out_ids, out_scores
            );
            return Status::kOk;
        }

        const int32_t T = (n_threads <= 1) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), nq);
        ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            const int32_t q0 = static_cast<int32_t>((static_cast<int64_t>(nq) * t) / T);
            const int32_t q1 = static_cast<int32_t>((static_cast<int64_t>(nq) * (t + 1)) / T);
            PreparedQueryScratch qs;
            for (int32_t q = q0; q < q1; ++q) {
                search_single_unlocked(
                    Q_raw + static_cast<size_t>(q) * plan.raw_dim,
                    top_k, cascade_1bit_m, rerank_k, bv, 1, qs,
                    out_ids + static_cast<size_t>(q) * top_k,
                    out_scores + static_cast<size_t>(q) * top_k
                );
            }
        });
        return Status::kOk;
    }

    Status save(const char* path) const {
        if (!path || path[0] == '\0') return Status::kErrInvalidArg;
        ReadLock lk(rw_mtx_);
        Svdb3Header hdr{};
        std::memcpy(hdr.magic, "SVDB3FLT", 8);
        hdr.raw_dim = plan.raw_dim;
        hdr.eff_dim = plan.eff_dim;
        hdr.ntotal = ntotal;
        hdr.flags = flags;
        hdr.param4 = static_cast<int32_t>(plan.seed);
        hdr.mips_norm_scale = mips_norm_scale;
        hdr.sign_mode = static_cast<uint32_t>(plan.sign_mode);

        Svdb3Writer w;
        if (plan.sign_mode == SignMode::kCustom) {
            w.add_vec(kSecSignFlip, plan.sign_flip);
            w.add_vec(kSecSeamSigns, plan.seam_signs);
        }
        if (use_apl() && !mu_pole.empty()) w.add_vec(kSecMuPole, mu_pole);
        w.add_store(kSecPacked4, packed4);
        w.add_store(kSecAlpha4, alpha4);
        if (use_apl())  w.add_store(kSecBetaApl, beta_apl);
        if (has_1bit()) { w.add_store(kSecPacked1, packed1); w.add_store(kSecAlpha1, alpha1); }
        if (has_e8())   { w.add_store(kSecE8Codes, e8_codes); w.add_store(kSecE8Alpha, e8_alpha); }
        if (has_fp16()) w.add_store(kSecFp16Raw, fp16_all);
        if (!ext_ids.empty()) w.add_store(kSecExtIds, ext_ids);
        if (!deleted_bits.empty()) w.add_store(kSecDeletedBits, deleted_bits);
        return w.write_atomic(path, hdr);
    }

    Status load(const char* path) { return open_svdb3(path, false, true); }
    Status view_mmap(const char* path, bool verify_crc = true) { return open_svdb3(path, true, verify_crc); }

    Status search_1bit_raw(
        const float* q_raw,
        int32_t top_k,
        const uint64_t* allow_bits,
        size_t allow_words,
        int32_t n_threads,
        int64_t* out_ids,
        float* out_scores
    ) const {
        if (!q_raw || !out_ids || !out_scores || top_k <= 0) return Status::kErrInvalidArg;
        ReadLock lk(rw_mtx_);
        if (!has_1bit()) return Status::kErrInvalidArg;
        if (ntotal <= 0) {
            for (int32_t k = 0; k < top_k; ++k) {
                out_ids[k] = -1;
                out_scores[k] = -std::numeric_limits<float>::infinity();
            }
            return Status::kOk;
        }
        BitsetView bv{
            allow_bits, allow_words,
            deleted_bits.empty() ? nullptr : deleted_bits.data(), deleted_bits.size()
        };
        PreparedQueryScratch qs;
        const bool apl_active = use_apl() && !mu_pole.empty();
        prepare_raw_query_cpp(
            q_raw, plan, metric, apl_active, false,
            apl_active ? mu_pole.data() : nullptr, true, qs
        );
        const int32_t edim = plan.eff_dim;
        const int32_t nb1  = edim >> 3;
        const float inv_edim = 1.0f / static_cast<float>(edim);
        const uint8_t* p1_base = packed1.data();
        const uint16_t* a1_base = alpha1.data();
        const uint16_t* b_base  = use_apl() ? beta_apl.data() : nullptr;
        const uint8_t* qp1 = qs.q_p1.data();
        const float q_amp_1b = qs.q_amp_1b;
        const float bq = qs.bq;
        const int32_t k_eff = std::min<int32_t>(top_k, ntotal);

        TopKQueue merged;
        if (bv.has_filter() || n_threads <= 1 || ntotal < 4096) {
            bv.for_each_allowed(ntotal, [&](int32_t i) {
                int32_t ham = hamming_match_1bit(p1_base + static_cast<size_t>(i) * nb1, qp1, nb1);
                float sc1 = eval_1bit_transverse_score(a1_base[i], q_amp_1b, edim - (ham << 1), inv_edim);
                if (b_base) sc1 += bq * fp16_bits_to_f32(b_base[i]);
                push_topk_safe(merged, k_eff, sc1, i);
            });
        } else {
            const int32_t T = std::min<int32_t>(std::min<int32_t>(n_threads, 16), ntotal / 1024);
            std::vector<TopKQueue> locals(static_cast<size_t>(T));
            ThreadPool::instance().parallel_for(T, [&](int32_t t) {
                int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(ntotal) * t) / T);
                int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(ntotal) * (t + 1)) / T);
                auto& pq = locals[static_cast<size_t>(t)];
                for (int32_t i = i0; i < i1; ++i) {
                    int32_t ham = hamming_match_1bit(p1_base + static_cast<size_t>(i) * nb1, qp1, nb1);
                    float sc1 = eval_1bit_transverse_score(a1_base[i], q_amp_1b, edim - (ham << 1), inv_edim);
                    if (b_base) sc1 += bq * fp16_bits_to_f32(b_base[i]);
                    push_topk_safe(pq, k_eff, sc1, i);
                }
            });
            for (int32_t t = 0; t < T; ++t) {
                while (!locals[static_cast<size_t>(t)].empty()) {
                    auto item = locals[static_cast<size_t>(t)].top();
                    locals[static_cast<size_t>(t)].pop();
                    push_topk_safe(merged, k_eff, item.first, item.second);
                }
            }
        }
        const float out_mul = (metric == Metric::kMips) ? mips_norm_scale : 1.0f;
        const int32_t k = static_cast<int32_t>(merged.size());
        for (int32_t pos = k - 1; pos >= 0; --pos) {
            out_scores[pos] = merged.top().first * out_mul;
            out_ids[pos]    = map_ext_id(merged.top().second);
            merged.pop();
        }
        for (int32_t pos = k; pos < top_k; ++pos) {
            out_ids[pos] = -1;
            out_scores[pos] = -std::numeric_limits<float>::infinity();
        }
        return Status::kOk;
    }

private:
    mutable RwMutex rw_mtx_;
    float mips_max_norm_ = 0.0f;

    void clear_unlocked() noexcept {
        plan = PaleyPlan{};
        ntotal = 0;
        is_readonly_view = false;
        mips_norm_scale = 1.0f;
        mips_max_norm_ = 0.0f;
        mu_pole.clear();
        packed4.clear(); alpha4.clear(); beta_apl.clear();
        packed1.clear(); alpha1.clear();
        e8_codes.clear(); e8_alpha.clear();
        fp16_all.clear(); ext_ids.clear(); deleted_bits.clear();
        mmap_owner.reset();
    }

    inline int64_t map_ext_id(int32_t internal_id) const noexcept {
        if (internal_id < 0 || internal_id >= ntotal) return -1;
        const size_t u = static_cast<size_t>(internal_id);
        return (u < ext_ids.size()) ? ext_ids[u] : static_cast<int64_t>(internal_id);
    }

    void finalize_rerank_and_output_unlocked(
        TopKQueue& pool_pq,
        const float* q_rot,
        const float* q_pad,
        float rq_perp,
        int32_t top_k,
        bool do_rerank,
        int64_t* out_ids,
        float* out_scores
    ) const {
        const float out_mul = (metric == Metric::kMips) ? mips_norm_scale : 1.0f;
        const int32_t edim = plan.eff_dim;
        const int32_t rdim = plan.raw_dim;
        const int32_t nb1  = edim >> 3;

        TopKQueue final_pq;
        if (do_rerank && !pool_pq.empty() && (has_fp16() || has_e8())) {
            std::vector<ScoreIdx> cands;
            cands.reserve(pool_pq.size());
            while (!pool_pq.empty()) { cands.push_back(pool_pq.top()); pool_pq.pop(); }

            if (has_fp16() && fp16_all.size() >= static_cast<size_t>(ntotal) * static_cast<size_t>(edim)) {
                const uint16_t* fp16_base = fp16_all.data();
                for (const auto& c : cands) {
                    int32_t id = c.second;
                    float ex = dot_fp16_f32(fp16_base + static_cast<size_t>(id) * edim, q_pad, rdim);
                    push_topk_safe(final_pq, top_k, ex, id);
                }
            } else if (has_e8() && q_rot != nullptr && e8_alpha.size() >= static_cast<size_t>(ntotal)) {
                std::vector<float> adc(static_cast<size_t>(nb1) * 240);
                e8_build_adc_lut(q_rot, edim, adc.data());
                const uint8_t* c_base  = e8_codes.data();
                const uint16_t* a_base = e8_alpha.data();
                const uint8_t* p4_base = packed4.data();
                const int32_t half     = edim >> 1;
                for (const auto& c : cands) {
                    int32_t id = c.second;
                    const uint8_t* e8_ptr = c_base + static_cast<size_t>(id) * nb1;
                    float raw_dot = e8_dot_adc(e8_ptr, adc.data(), nb1)
                                  - e8_orth_corr_packed4(e8_ptr, p4_base + static_cast<size_t>(id) * half, q_rot, nb1);
                    float e8_sc = raw_dot * fp16_bits_to_f32(a_base[id]) * rq_perp;
                    push_topk_safe(final_pq, top_k, c.first + e8_sc, id);
                }
            } else {
                for (const auto& c : cands) push_topk_safe(final_pq, top_k, c.first, c.second);
            }
        } else {
            final_pq = std::move(pool_pq);
        }

        while (static_cast<int32_t>(final_pq.size()) > top_k) final_pq.pop();
        const int32_t k = static_cast<int32_t>(final_pq.size());
        for (int32_t pos = k - 1; pos >= 0; --pos) {
            out_scores[pos] = final_pq.top().first * out_mul;
            out_ids[pos]    = map_ext_id(final_pq.top().second);
            final_pq.pop();
        }
        for (int32_t pos = k; pos < top_k; ++pos) {
            out_ids[pos] = -1;
            out_scores[pos] = -std::numeric_limits<float>::infinity();
        }
    }

    void search_single_unlocked(
        const float* q_in,
        int32_t top_k,
        int32_t cascade_1bit_m,
        int32_t rerank_k,
        const BitsetView& bv,
        int32_t n_threads,
        PreparedQueryScratch& qs,
        int64_t* out_ids,
        float* out_scores
    ) const {
        const bool do_cascade = (cascade_1bit_m > 0) && has_1bit();
        const bool do_rerank  = (rerank_k > 0) && (has_fp16() || has_e8());
        const int32_t pool_k  = do_rerank ? std::min<int32_t>(std::max<int32_t>(rerank_k, top_k), ntotal)
                                          : std::min<int32_t>(top_k, ntotal);

        const bool apl_active = use_apl() && !mu_pole.empty();
        prepare_raw_query_cpp(
            q_in, plan, metric, apl_active, false,
            apl_active ? mu_pole.data() : nullptr, do_cascade, qs
        );

        const int32_t edim = plan.eff_dim;
        const int32_t half = edim >> 1;
        const int32_t nb1  = edim >> 3;
        const float gscale = qs.q_scale * kLutI8InvScale * qs.rq_perp;
        const float bq     = qs.bq;
        const bool apl_on  = use_apl();
        const uint8_t* p4_base = packed4.data();
        const uint16_t* a4_base = alpha4.data();
        const uint16_t* b_base  = apl_on ? beta_apl.data() : nullptr;

        TopKQueue merged;

        if (do_cascade) {
            const int32_t M_eff = std::min<int32_t>(std::max<int32_t>(cascade_1bit_m, pool_k), ntotal);
            TopKQueue stage1;
            const uint8_t* p1_base = packed1.data();
            const uint16_t* a1_base = alpha1.data();
            const float inv_edim = 1.0f / static_cast<float>(edim);
            bv.for_each_allowed(ntotal, [&](int32_t i) {
                int32_t ham = hamming_match_1bit(p1_base + static_cast<size_t>(i) * nb1, qs.q_p1.data(), nb1);
                float sc1 = eval_1bit_transverse_score(a1_base[i], qs.q_amp_1b, edim - (ham << 1), inv_edim);
                if (b_base) sc1 += bq * fp16_bits_to_f32(b_base[i]);
                push_topk_safe(stage1, M_eff, sc1, i);
            });
            while (!stage1.empty()) {
                int32_t id = stage1.top().second;
                stage1.pop();
                int32_t idot = dot_sph4_i8(p4_base + static_cast<size_t>(id) * half, qs.q_lo.data(), qs.q_hi.data(), half);
                float sc = static_cast<float>(idot) * (fp16_bits_to_f32(a4_base[id]) * gscale);
                if (b_base) sc += bq * fp16_bits_to_f32(b_base[id]);
                push_topk_safe(merged, pool_k, sc, id);
            }
        } else if (bv.has_filter()) {
            bv.for_each_allowed(ntotal, [&](int32_t i) {
                int32_t idot = dot_sph4_i8(p4_base + static_cast<size_t>(i) * half, qs.q_lo.data(), qs.q_hi.data(), half);
                float sc = static_cast<float>(idot) * (fp16_bits_to_f32(a4_base[i]) * gscale);
                if (b_base) sc += bq * fp16_bits_to_f32(b_base[i]);
                push_topk_safe(merged, pool_k, sc, i);
            });
        } else {
            const int32_t T = (n_threads <= 1 || ntotal < 4096)
                ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), ntotal / 1024);
            const int8_t* ql_ptr = qs.q_lo.data();
            const int8_t* qh_ptr = qs.q_hi.data();

            auto scan_slice = [&](int32_t i0, int32_t i1, TopKQueue& pq) {
                float worst = -std::numeric_limits<float>::infinity();
                bool full = false;
                int32_t i = i0;
                for (; i + 4 <= i1; i += 4) {
                    int32_t d0, d1, d2, d3;
                    dot_sph4_i8_4x(
                        p4_base + static_cast<size_t>(i + 0) * half,
                        p4_base + static_cast<size_t>(i + 1) * half,
                        p4_base + static_cast<size_t>(i + 2) * half,
                        p4_base + static_cast<size_t>(i + 3) * half,
                        ql_ptr, qh_ptr, half, d0, d1, d2, d3
                    );
                    float s0 = static_cast<float>(d0) * (fp16_bits_to_f32(a4_base[i + 0]) * gscale);
                    float s1 = static_cast<float>(d1) * (fp16_bits_to_f32(a4_base[i + 1]) * gscale);
                    float s2 = static_cast<float>(d2) * (fp16_bits_to_f32(a4_base[i + 2]) * gscale);
                    float s3 = static_cast<float>(d3) * (fp16_bits_to_f32(a4_base[i + 3]) * gscale);
                    if (b_base) {
                        s0 += bq * fp16_bits_to_f32(b_base[i + 0]);
                        s1 += bq * fp16_bits_to_f32(b_base[i + 1]);
                        s2 += bq * fp16_bits_to_f32(b_base[i + 2]);
                        s3 += bq * fp16_bits_to_f32(b_base[i + 3]);
                    }
                    if (!full || s0 >= worst) { push_topk_safe(pq, pool_k, s0, i + 0); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().first; }
                    if (!full || s1 >= worst) { push_topk_safe(pq, pool_k, s1, i + 1); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().first; }
                    if (!full || s2 >= worst) { push_topk_safe(pq, pool_k, s2, i + 2); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().first; }
                    if (!full || s3 >= worst) { push_topk_safe(pq, pool_k, s3, i + 3); full = (static_cast<int32_t>(pq.size()) >= pool_k); if (full) worst = pq.top().first; }
                }
                for (; i < i1; ++i) {
                    int32_t d = dot_sph4_i8(p4_base + static_cast<size_t>(i) * half, ql_ptr, qh_ptr, half);
                    float sc = static_cast<float>(d) * (fp16_bits_to_f32(a4_base[i]) * gscale);
                    if (b_base) sc += bq * fp16_bits_to_f32(b_base[i]);
                    if (!full || sc >= worst) {
                        push_topk_safe(pq, pool_k, sc, i);
                        full = (static_cast<int32_t>(pq.size()) >= pool_k);
                        if (full) worst = pq.top().first;
                    }
                }
            };

            if (T <= 1) {
                scan_slice(0, ntotal, merged);
            } else {
                std::vector<TopKQueue> locals(static_cast<size_t>(T));
                ThreadPool::instance().parallel_for(T, [&](int32_t t) {
                    int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(ntotal) * t) / T);
                    int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(ntotal) * (t + 1)) / T);
                    scan_slice(i0, i1, locals[static_cast<size_t>(t)]);
                });
                for (int32_t t = 0; t < T; ++t) {
                    while (!locals[static_cast<size_t>(t)].empty()) {
                        auto item = locals[static_cast<size_t>(t)].top();
                        locals[static_cast<size_t>(t)].pop();
                        push_topk_safe(merged, pool_k, item.first, item.second);
                    }
                }
            }
        }

        finalize_rerank_and_output_unlocked(
            merged, qs.q_rot.data(), qs.q_pad.data(), qs.rq_perp,
            top_k, do_rerank, out_ids, out_scores
        );
    }

    void search_batch_2v_4q_unlocked(
        const float* Q_raw,
        int32_t nq,
        int32_t top_k,
        int32_t rerank_k,
        int32_t n_threads,
        int64_t* out_ids,
        float* out_scores
    ) const {
        const int32_t edim = plan.eff_dim;
        const int32_t rdim = plan.raw_dim;
        const int32_t half = edim >> 1;
        const bool do_rerank = (rerank_k > 0) && (has_fp16() || has_e8());
        const int32_t pool_k = do_rerank ? std::min<int32_t>(std::max<int32_t>(rerank_k, top_k), ntotal)
                                         : std::min<int32_t>(top_k, ntotal);

        std::vector<int8_t> Q_lo(static_cast<size_t>(nq) * half);
        std::vector<int8_t> Q_hi(static_cast<size_t>(nq) * half);
        std::vector<float> Q_gscale(static_cast<size_t>(nq));
        std::vector<float> Q_bq(static_cast<size_t>(nq));
        std::vector<float> Q_rq(static_cast<size_t>(nq));
        std::vector<float> Q_rot(do_rerank && has_e8() ? static_cast<size_t>(nq) * edim : 0);
        std::vector<float> Q_pad(do_rerank && has_fp16() ? static_cast<size_t>(nq) * edim : 0);

        const int32_t T_prep = (n_threads <= 1 || nq < 16) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), nq);
        ThreadPool::instance().parallel_for(T_prep, [&](int32_t t) {
            const int32_t q0 = static_cast<int32_t>((static_cast<int64_t>(nq) * t) / T_prep);
            const int32_t q1 = static_cast<int32_t>((static_cast<int64_t>(nq) * (t + 1)) / T_prep);
            PreparedQueryScratch qs;
            const bool apl_active = use_apl() && !mu_pole.empty();
            for (int32_t q = q0; q < q1; ++q) {
                prepare_raw_query_cpp(
                    Q_raw + static_cast<size_t>(q) * rdim, plan, metric, apl_active, false,
                    apl_active ? mu_pole.data() : nullptr, false, qs
                );
                std::memcpy(Q_lo.data() + static_cast<size_t>(q) * half, qs.q_lo.data(), static_cast<size_t>(half));
                std::memcpy(Q_hi.data() + static_cast<size_t>(q) * half, qs.q_hi.data(), static_cast<size_t>(half));
                Q_gscale[static_cast<size_t>(q)] = qs.q_scale * kLutI8InvScale * qs.rq_perp;
                Q_bq[static_cast<size_t>(q)]     = qs.bq;
                Q_rq[static_cast<size_t>(q)]     = qs.rq_perp;
                if (!Q_rot.empty()) std::memcpy(Q_rot.data() + static_cast<size_t>(q) * edim, qs.q_rot.data(), static_cast<size_t>(edim) * sizeof(float));
                if (!Q_pad.empty()) std::memcpy(Q_pad.data() + static_cast<size_t>(q) * edim, qs.q_pad.data(), static_cast<size_t>(edim) * sizeof(float));
            }
        });

        const int32_t n_qblk = (nq + 3) / 4;
        const int32_t T = (n_threads <= 1) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), n_qblk);
        const uint8_t* p4_base = packed4.data();
        const uint16_t* a4_base = alpha4.data();
        const uint16_t* b_base  = use_apl() ? beta_apl.data() : nullptr;

        ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            const int32_t b0 = static_cast<int32_t>((static_cast<int64_t>(n_qblk) * t) / T);
            const int32_t b1 = static_cast<int32_t>((static_cast<int64_t>(n_qblk) * (t + 1)) / T);
            for (int32_t blk = b0; blk < b1; ++blk) {
                const int32_t qb = blk * 4;
                const int32_t qcnt = std::min<int32_t>(4, nq - qb);
                if (qcnt == 4) {
                    TopKQueue pqs[4];
                    float worst[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
                    bool full[4] = {false, false, false, false};
                    const int8_t* ql0 = Q_lo.data() + static_cast<size_t>(qb + 0) * half;
                    const int8_t* qh0 = Q_hi.data() + static_cast<size_t>(qb + 0) * half;
                    const int8_t* ql1 = Q_lo.data() + static_cast<size_t>(qb + 1) * half;
                    const int8_t* qh1 = Q_hi.data() + static_cast<size_t>(qb + 1) * half;
                    const int8_t* ql2 = Q_lo.data() + static_cast<size_t>(qb + 2) * half;
                    const int8_t* qh2 = Q_hi.data() + static_cast<size_t>(qb + 2) * half;
                    const int8_t* ql3 = Q_lo.data() + static_cast<size_t>(qb + 3) * half;
                    const int8_t* qh3 = Q_hi.data() + static_cast<size_t>(qb + 3) * half;
                    const float gs[4] = {Q_gscale[qb+0], Q_gscale[qb+1], Q_gscale[qb+2], Q_gscale[qb+3]};
                    const float bq[4] = {Q_bq[qb+0],     Q_bq[qb+1],     Q_bq[qb+2],     Q_bq[qb+3]};

                    int32_t i = 0;
                    for (; i + 2 <= ntotal; i += 2) {
                        int32_t dots[2][4];
                        dot_sph4_2v_4q(
                            p4_base + static_cast<size_t>(i + 0) * half,
                            p4_base + static_cast<size_t>(i + 1) * half,
                            ql0, qh0, ql1, qh1, ql2, qh2, ql3, qh3,
                            half, dots
                        );
                        for (int r = 0; r < 2; ++r) {
                            const int32_t id = i + r;
                            const float a = fp16_bits_to_f32(a4_base[id]);
                            const float b = b_base ? fp16_bits_to_f32(b_base[id]) : 0.0f;
                            for (int u = 0; u < 4; ++u) {
                                float sc = static_cast<float>(dots[r][u]) * (a * gs[u]) + bq[u] * b;
                                if (!full[u] || sc >= worst[u]) {
                                    push_topk_safe(pqs[u], pool_k, sc, id);
                                    full[u] = (static_cast<int32_t>(pqs[u].size()) >= pool_k);
                                    if (full[u]) worst[u] = pqs[u].top().first;
                                }
                            }
                        }
                    }
                    for (; i < ntotal; ++i) {
                        const float a = fp16_bits_to_f32(a4_base[i]);
                        const float b = b_base ? fp16_bits_to_f32(b_base[i]) : 0.0f;
                        const uint8_t* rp = p4_base + static_cast<size_t>(i) * half;
                        const int8_t* qls[4] = {ql0, ql1, ql2, ql3};
                        const int8_t* qhs[4] = {qh0, qh1, qh2, qh3};
                        for (int u = 0; u < 4; ++u) {
                            int32_t d = dot_sph4_i8(rp, qls[u], qhs[u], half);
                            float sc = static_cast<float>(d) * (a * gs[u]) + bq[u] * b;
                            if (!full[u] || sc >= worst[u]) {
                                push_topk_safe(pqs[u], pool_k, sc, i);
                                full[u] = (static_cast<int32_t>(pqs[u].size()) >= pool_k);
                                if (full[u]) worst[u] = pqs[u].top().first;
                            }
                        }
                    }
                    for (int u = 0; u < 4; ++u) {
                        const int32_t q = qb + u;
                        finalize_rerank_and_output_unlocked(
                            pqs[u],
                            Q_rot.empty() ? nullptr : (Q_rot.data() + static_cast<size_t>(q) * edim),
                            Q_pad.empty() ? nullptr : (Q_pad.data() + static_cast<size_t>(q) * edim),
                            Q_rq[static_cast<size_t>(q)], top_k, do_rerank,
                            out_ids + static_cast<size_t>(q) * top_k,
                            out_scores + static_cast<size_t>(q) * top_k
                        );
                    }
                } else {
                    PreparedQueryScratch qs;
                    BitsetView empty_bv{};
                    for (int32_t u = 0; u < qcnt; ++u) {
                        const int32_t q = qb + u;
                        search_single_unlocked(
                            Q_raw + static_cast<size_t>(q) * rdim,
                            top_k, 0, rerank_k, empty_bv, 1, qs,
                            out_ids + static_cast<size_t>(q) * top_k,
                            out_scores + static_cast<size_t>(q) * top_k
                        );
                    }
                }
            }
        });
    }

    void swap_state_unlocked(FlatIndex& other) noexcept {
        using std::swap;
        swap(plan, other.plan);
        swap(metric, other.metric);
        swap(flags, other.flags);
        swap(mips_norm_scale, other.mips_norm_scale);
        swap(ntotal, other.ntotal);
        swap(is_readonly_view, other.is_readonly_view);
        swap(mips_max_norm_, other.mips_max_norm_);
        swap(mu_pole, other.mu_pole);
        swap(packed4, other.packed4);
        swap(alpha4, other.alpha4);
        swap(beta_apl, other.beta_apl);
        swap(packed1, other.packed1);
        swap(alpha1, other.alpha1);
        swap(e8_codes, other.e8_codes);
        swap(e8_alpha, other.e8_alpha);
        swap(fp16_all, other.fp16_all);
        swap(ext_ids, other.ext_ids);
        swap(deleted_bits, other.deleted_bits);
        swap(mmap_owner, other.mmap_owner);
    }

    Status open_svdb3(const char* path, bool as_mmap, bool verify_crc) {
        // Hold WriteLock across the entire load+swap so concurrent add/remove operations
        // remain strictly linearizable (zero lost writes) while keeping strong error safety.
        WriteLock lk(rw_mtx_);
        FlatIndex tmp;
        Status st = tmp.open_svdb3_fresh(path, as_mmap, verify_crc);
        if (st != Status::kOk) return st;
        swap_state_unlocked(tmp);
        return Status::kOk;
    }

    Status open_svdb3_fresh(const char* path, bool as_mmap, bool verify_crc) {
        Svdb3Reader rdr;
        Status st = rdr.open(path, "SVDB3FLT", verify_crc);
        if (st != Status::kOk) return st;

        clear_unlocked();
        const auto& h = rdr.header;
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

        flags = h.flags;
        metric = ((flags & kFlagMips) != 0u) ? Metric::kMips : Metric::kCosine;
        mips_norm_scale = h.mips_norm_scale;
        ntotal = h.ntotal;
        mips_max_norm_ = (ntotal > 0 && metric == Metric::kMips) ? (mips_norm_scale * 64.0f) : 0.0f;

        const size_t nt = static_cast<size_t>(ntotal);
        const size_t ed = static_cast<size_t>(h.eff_dim);
        const size_t hd = ed >> 1;
        const size_t nb = ed >> 3;

        if (use_apl() && nt > 0) {
            if (rdr.load_vec(kSecMuPole, mu_pole, true, ed) != Status::kOk ||
                !all_finite_f32(mu_pole.data(), mu_pole.size())) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
        }
        if (nt == 0) {
            if (rdr.find_section(kSecPacked4) != nullptr || rdr.find_section(kSecAlpha4) != nullptr ||
                rdr.find_section(kSecExtIds) != nullptr || rdr.find_section(kSecDeletedBits) != nullptr) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
        }
        if (nt > 0) {
            if (rdr.load_store(kSecPacked4, packed4, as_mmap, true, nt * hd) != Status::kOk ||
                rdr.load_store(kSecAlpha4,  alpha4,  as_mmap, true, nt)      != Status::kOk) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            if (use_apl() && rdr.load_store(kSecBetaApl, beta_apl, as_mmap, true, nt) != Status::kOk) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            if (has_1bit() && (rdr.load_store(kSecPacked1, packed1, as_mmap, true, nt * nb) != Status::kOk ||
                               rdr.load_store(kSecAlpha1,  alpha1,  as_mmap, true, nt)      != Status::kOk)) {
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
            if (rdr.load_store(kSecExtIds, ext_ids, as_mmap, false, nt) != Status::kOk) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
            if (rdr.load_store(kSecDeletedBits, deleted_bits, as_mmap, false, (nt + 63u) >> 6) != Status::kOk) {
                clear_unlocked(); return Status::kErrCorrupt;
            }
        }

        if (as_mmap) {
            is_readonly_view = true;
            mmap_owner = rdr.mmap_region;
        }
        return Status::kOk;
    }
};

} // namespace dot_sph
