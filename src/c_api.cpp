// src/c_api.cpp
// =============================================================================
// Single C++17 Compilation Unit Exporting:
//   1. Modern C99 Public ABI (`dot_sph_*` from `include/dot_sph/c_api.h`) with
//      explicit `dot_sph_status_t` codes and thread-local `dot_sph_last_error()`.
//   2. 100% Backward-Compatible Legacy v2.1/v2.2/v2.3 C-ABI (`sph_*`) routed
//      cleanly over the modular `dot_sph::*` headers (zero code duplication!).
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================

#ifndef DOT_SPH_BUILDING_DLL
#define DOT_SPH_BUILDING_DLL 1
#endif

#include "dot_sph/c_api.h"
#include "dot_sph/core.hpp"
#include "dot_sph/thread_pool.hpp"
#include "dot_sph/paley.hpp"
#include "dot_sph/simd_kernels.hpp"
#include "dot_sph/codec.hpp"
#include "dot_sph/io_mmap.hpp"
#include "dot_sph/flat_index.hpp"
#include "dot_sph/ivf_index.hpp"
#include "dot_sph/hnsw_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <new>
#include <vector>

struct dot_sph_paley_s { dot_sph::PaleyPlan impl; };
struct dot_sph_flat_s  { dot_sph::FlatIndex impl; };
struct dot_sph_ivf_s   { dot_sph::IvfIndex  impl; };
struct dot_sph_hnsw_s  { dot_sph::HnswIndex impl; };

namespace {

// Zero-allocation fixed thread-local error buffer (100% noexcept even under true OOM!)
char* tls_error_buf() noexcept {
    thread_local char buf[256] = {0};
    return buf;
}

void set_tls_error(const char* context, const char* detail) noexcept {
    char* dst = tls_error_buf();
    if (context && context[0] != '\0') {
        std::snprintf(dst, 256, "%s: %s", context, detail ? detail : "error");
    } else {
        std::snprintf(dst, 256, "%s", detail ? detail : "error");
    }
}

dot_sph_status_t to_c_status(dot_sph::Status st, const char* context = nullptr) noexcept {
    if (st == dot_sph::Status::kOk) return DOT_SPH_OK;
    const char* reason = "unknown error";
    switch (st) {
        case dot_sph::Status::kErrInvalidArg: reason = "invalid argument"; break;
        case dot_sph::Status::kErrChecksum:   reason = "FNV-1a checksum mismatch"; break;
        case dot_sph::Status::kErrCorrupt:    reason = "corrupted or out-of-bounds SVDB container"; break;
        case dot_sph::Status::kErrOutOfMem:   reason = "out of memory"; break;
        case dot_sph::Status::kErrIo:         reason = "file I/O error"; break;
        case dot_sph::Status::kErrNotTrained: reason = "IVF index is not trained"; break;
        case dot_sph::Status::kErrReadOnly:   reason = "cannot mutate read-only mmap view"; break;
        case dot_sph::Status::kErrInternal:   reason = "internal engine error"; break;
        default: break;
    }
    set_tls_error(context, reason);
    return static_cast<dot_sph_status_t>(static_cast<int32_t>(st));
}

template <typename Fn>
dot_sph_status_t guard_c_api(const char* fn_name, Fn&& fn) noexcept {
    try {
        return to_c_status(fn(), fn_name);
    } catch (const std::bad_alloc&) {
        set_tls_error(fn_name, "std::bad_alloc (out of memory)");
        return DOT_SPH_ERR_OUT_OF_MEM;
    } catch (const std::exception& e) {
        set_tls_error(fn_name, e.what());
        return DOT_SPH_ERR_INTERNAL;
    } catch (...) {
        set_tls_error(fn_name, "unknown C++ exception");
        return DOT_SPH_ERR_INTERNAL;
    }
}

inline dot_sph::Metric parse_metric(uint32_t m) noexcept {
    return (m == DOT_SPH_METRIC_MIPS) ? dot_sph::Metric::kMips : dot_sph::Metric::kCosine;
}

inline dot_sph::SignMode parse_sign_mode(uint32_t sm) noexcept {
    if (sm == DOT_SPH_SIGN_NONE)   return dot_sph::SignMode::kNone;
    if (sm == DOT_SPH_SIGN_CUSTOM) return dot_sph::SignMode::kCustom;
    return dot_sph::SignMode::kSplitMix64;
}

} // namespace

extern "C" {

// =============================================================================
// PART 1: Modern Pure C99 Public ABI (`dot_sph_*`)
// =============================================================================

DOT_SPH_API const char* dot_sph_version(void) {
    return dot_sph::kEngineVersion;
}

DOT_SPH_API const char* dot_sph_backend_name(void) {
    return dot_sph::active_backend_name();
}

DOT_SPH_API const char* dot_sph_last_error(void) {
    return tls_error_buf();
}

// --- 1. PaleyPlan ---
DOT_SPH_API dot_sph_status_t dot_sph_paley_create(
    int32_t raw_dim, uint32_t seed, uint32_t sign_mode, dot_sph_paley_t* out_handle
) {
    return guard_c_api("dot_sph_paley_create", [&]() {
        if (!out_handle || raw_dim <= 0 || sign_mode > DOT_SPH_SIGN_CUSTOM) return dot_sph::Status::kErrInvalidArg;
        *out_handle = nullptr;
        auto* h = new dot_sph_paley_s();
        if (!h->impl.init(raw_dim, seed, parse_sign_mode(sign_mode))) {
            delete h;
            return dot_sph::Status::kErrInvalidArg;
        }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API void dot_sph_paley_destroy(dot_sph_paley_t handle) {
    delete handle;
}

DOT_SPH_API int32_t dot_sph_paley_eff_dim(const dot_sph_paley_t handle) {
    return handle ? handle->impl.eff_dim : 0;
}

DOT_SPH_API dot_sph_status_t dot_sph_paley_set_custom_signs(
    dot_sph_paley_t handle, const float* sign_flip, const float* seam_signs
) {
    return guard_c_api("dot_sph_paley_set_custom_signs", [&]() {
        if (!handle || !sign_flip) return dot_sph::Status::kErrInvalidArg;
        if (!handle->impl.set_custom_signs(sign_flip, seam_signs)) {
            return dot_sph::Status::kErrInvalidArg;
        }
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_paley_transform_batch(
    const dot_sph_paley_t handle, const float* x_raw, int32_t n_vecs, float* y_rot, int32_t n_threads
) {
    return guard_c_api("dot_sph_paley_transform_batch", [&]() {
        if (!handle || !x_raw || !y_rot || n_vecs <= 0) return dot_sph::Status::kErrInvalidArg;
        if (!dot_sph::all_finite_f32(x_raw, static_cast<size_t>(n_vecs) * static_cast<size_t>(handle->impl.raw_dim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        handle->impl.transform_batch(x_raw, n_vecs, y_rot, n_threads);
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_paley_inverse_one(
    const dot_sph_paley_t handle, const float* y_rot, float* x_out
) {
    return guard_c_api("dot_sph_paley_inverse_one", [&]() {
        if (!handle || !y_rot || !x_out) return dot_sph::Status::kErrInvalidArg;
        if (!dot_sph::all_finite_f32(y_rot, static_cast<size_t>(handle->impl.eff_dim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        std::vector<float> scratch(static_cast<size_t>(handle->impl.eff_dim));
        handle->impl.inverse_one_with_scratch(y_rot, x_out, scratch.data());
        return dot_sph::Status::kOk;
    });
}

// --- 2. FlatIndex ---
DOT_SPH_API dot_sph_status_t dot_sph_flat_create(
    int32_t raw_dim, uint32_t metric, uint32_t flags, uint32_t seed, uint32_t sign_mode,
    dot_sph_flat_t* out_handle
) {
    return guard_c_api("dot_sph_flat_create", [&]() {
        if (!out_handle || raw_dim <= 0 || metric > DOT_SPH_METRIC_MIPS || sign_mode > DOT_SPH_SIGN_CUSTOM) {
            return dot_sph::Status::kErrInvalidArg;
        }
        *out_handle = nullptr;
        auto* h = new dot_sph_flat_s();
        dot_sph::Status st = h->impl.init(raw_dim, parse_metric(metric), flags, seed, parse_sign_mode(sign_mode));
        if (st != dot_sph::Status::kOk) { delete h; return st; }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API void dot_sph_flat_destroy(dot_sph_flat_t handle) {
    delete handle;
}

DOT_SPH_API dot_sph_status_t dot_sph_flat_set_custom_signs(
    dot_sph_flat_t handle, const float* sign_flip, const float* seam_signs
) {
    return guard_c_api("dot_sph_flat_set_custom_signs", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.set_custom_signs(sign_flip, seam_signs);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_flat_add(
    dot_sph_flat_t handle, const float* x_raw, const int64_t* ids, int32_t n_vecs, int32_t n_threads
) {
    return guard_c_api("dot_sph_flat_add", [&]() {
        if (!handle || !x_raw || n_vecs <= 0) return dot_sph::Status::kErrInvalidArg;
        const int32_t rdim = handle->impl.raw_dim_safe();
        if (rdim <= 0 || !dot_sph::all_finite_f32(x_raw, static_cast<size_t>(n_vecs) * static_cast<size_t>(rdim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        return handle->impl.add_raw(x_raw, ids, n_vecs, n_threads);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_flat_remove_ids(
    dot_sph_flat_t handle, const int64_t* ids, int32_t n_ids, int32_t* out_removed
) {
    return guard_c_api("dot_sph_flat_remove_ids", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.remove_ids(ids, n_ids, out_removed);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_flat_search(
    const dot_sph_flat_t handle, const float* q_raw, int32_t n_queries, int32_t top_k,
    int32_t cascade_1bit_m, int32_t rerank_k,
    const uint64_t* allow_bits, size_t allow_words, int32_t n_threads,
    int64_t* out_ids, float* out_scores
) {
    return guard_c_api("dot_sph_flat_search", [&]() {
        if (!handle || !q_raw || n_queries <= 0) return dot_sph::Status::kErrInvalidArg;
        const int32_t rdim = handle->impl.raw_dim_safe();
        if (rdim <= 0 || !dot_sph::all_finite_f32(q_raw, static_cast<size_t>(n_queries) * static_cast<size_t>(rdim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        return handle->impl.search_raw(
            q_raw, n_queries, top_k, cascade_1bit_m, rerank_k,
            allow_bits, allow_words, n_threads, out_ids, out_scores
        );
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_flat_save(const dot_sph_flat_t handle, const char* path) {
    return guard_c_api("dot_sph_flat_save", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.save(path);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_flat_load(const char* path, dot_sph_flat_t* out_handle) {
    return guard_c_api("dot_sph_flat_load", [&]() {
        if (!out_handle || !path) return dot_sph::Status::kErrInvalidArg;
        *out_handle = nullptr;
        auto* h = new dot_sph_flat_s();
        dot_sph::Status st = h->impl.load(path);
        if (st != dot_sph::Status::kOk) { delete h; return st; }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_flat_view_mmap(
    const char* path, int32_t verify_crc, dot_sph_flat_t* out_handle
) {
    return guard_c_api("dot_sph_flat_view_mmap", [&]() {
        if (!out_handle || !path) return dot_sph::Status::kErrInvalidArg;
        *out_handle = nullptr;
        auto* h = new dot_sph_flat_s();
        dot_sph::Status st = h->impl.view_mmap(path, verify_crc != 0);
        if (st != dot_sph::Status::kOk) { delete h; return st; }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API int32_t  dot_sph_flat_ntotal(const dot_sph_flat_t h)      { return h ? h->impl.ntotal_safe() : 0; }
DOT_SPH_API int32_t  dot_sph_flat_raw_dim(const dot_sph_flat_t h)     { return h ? h->impl.raw_dim_safe() : 0; }
DOT_SPH_API int32_t  dot_sph_flat_eff_dim(const dot_sph_flat_t h)     { return h ? h->impl.eff_dim_safe() : 0; }
DOT_SPH_API uint32_t dot_sph_flat_flags(const dot_sph_flat_t h)       { return h ? h->impl.flags_safe() : 0u; }
DOT_SPH_API uint32_t dot_sph_flat_seed(const dot_sph_flat_t h)        { return h ? h->impl.seed_safe() : 0u; }
DOT_SPH_API uint32_t dot_sph_flat_sign_mode(const dot_sph_flat_t h)   { return h ? h->impl.sign_mode_safe() : 0u; }
DOT_SPH_API uint64_t dot_sph_flat_ram_bytes(const dot_sph_flat_t h)   {
    try { return h ? h->impl.ram_bytes() : 0ULL; } catch (...) { return 0ULL; }
}
DOT_SPH_API int32_t  dot_sph_flat_is_readonly(const dot_sph_flat_t h) { return (h && h->impl.is_readonly_safe()) ? 1 : 0; }
DOT_SPH_API int32_t  dot_sph_flat_has_ext_ids(const dot_sph_flat_t h) { return (h && h->impl.has_custom_ext_ids_safe()) ? 1 : 0; }

DOT_SPH_API dot_sph_status_t dot_sph_flat_raw_buffers(
    const dot_sph_flat_t handle,
    const uint8_t** out_packed4,
    const uint16_t** out_alpha4,
    const uint16_t** out_beta_apl,
    const uint8_t** out_packed1,
    const uint16_t** out_alpha1
) {
    dot_sph_status_t rc = guard_c_api("dot_sph_flat_raw_buffers", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.get_raw_buffers_safe(
            out_packed4, out_alpha4, out_beta_apl, out_packed1, out_alpha1);
    });
    if (rc == DOT_SPH_ERR_INVALID_ARG && handle) {
        set_tls_error(
            "dot_sph_flat_raw_buffers",
            "requires immutable read-only mmap index; use dot_sph_flat_copy_raw_buffers for mutable RAM indices"
        );
    }
    return rc;
}

DOT_SPH_API dot_sph_status_t dot_sph_flat_copy_raw_buffers(
    const dot_sph_flat_t handle,
    uint8_t* out_packed4,
    uint16_t* out_alpha4,
    uint16_t* out_beta_apl,
    uint8_t* out_packed1,
    uint16_t* out_alpha1,
    int32_t max_n,
    int32_t* out_actual_n
) {
    return guard_c_api("dot_sph_flat_copy_raw_buffers", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.copy_raw_buffers_safe(
            out_packed4, out_alpha4, out_beta_apl, out_packed1, out_alpha1, max_n, out_actual_n
        );
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_flat_search_1bit(
    const dot_sph_flat_t handle, const float* q_raw, int32_t top_k,
    const uint64_t* allow_bits, size_t allow_words, int32_t n_threads,
    int64_t* out_ids, float* out_scores
) {
    return guard_c_api("dot_sph_flat_search_1bit", [&]() {
        if (!handle || !q_raw) return dot_sph::Status::kErrInvalidArg;
        const int32_t rdim = handle->impl.raw_dim_safe();
        if (rdim <= 0 || !dot_sph::all_finite_f32(q_raw, static_cast<size_t>(rdim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        return handle->impl.search_1bit_raw(q_raw, top_k, allow_bits, allow_words, n_threads, out_ids, out_scores);
    });
}

// --- 3. IvfIndex ---
DOT_SPH_API dot_sph_status_t dot_sph_ivf_create(
    int32_t raw_dim, int32_t nlist, uint32_t metric, uint32_t flags,
    uint32_t seed, uint32_t sign_mode, dot_sph_ivf_t* out_handle
) {
    return guard_c_api("dot_sph_ivf_create", [&]() {
        if (!out_handle || raw_dim <= 0 || nlist <= 0 ||
            metric > DOT_SPH_METRIC_MIPS || sign_mode > DOT_SPH_SIGN_CUSTOM) {
            return dot_sph::Status::kErrInvalidArg;
        }
        *out_handle = nullptr;
        auto* h = new dot_sph_ivf_s();
        dot_sph::Status st = h->impl.init(raw_dim, nlist, parse_metric(metric), flags, seed, parse_sign_mode(sign_mode));
        if (st != dot_sph::Status::kOk) { delete h; return st; }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API void dot_sph_ivf_destroy(dot_sph_ivf_t handle) {
    delete handle;
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_set_custom_signs(
    dot_sph_ivf_t handle, const float* sign_flip, const float* seam_signs
) {
    return guard_c_api("dot_sph_ivf_set_custom_signs", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.set_custom_signs(sign_flip, seam_signs);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_set_auto_train_threshold(
    dot_sph_ivf_t handle, int32_t threshold
) {
    return guard_c_api("dot_sph_ivf_set_auto_train_threshold", [&]() {
        if (!handle || threshold <= 0) return dot_sph::Status::kErrInvalidArg;
        handle->impl.set_auto_train_threshold_safe(threshold);
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_train(
    dot_sph_ivf_t handle, const float* x_raw, int32_t n_vecs, int32_t n_iters, int32_t n_threads
) {
    return guard_c_api("dot_sph_ivf_train", [&]() {
        if (!handle || !x_raw || n_vecs <= 0) return dot_sph::Status::kErrInvalidArg;
        const int32_t rdim = handle->impl.raw_dim_safe();
        if (rdim <= 0 || !dot_sph::all_finite_f32(x_raw, static_cast<size_t>(n_vecs) * static_cast<size_t>(rdim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        return handle->impl.train_raw(x_raw, n_vecs, n_iters, n_threads);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_add(
    dot_sph_ivf_t handle, const float* x_raw, const int64_t* ids, int32_t n_vecs, int32_t n_threads
) {
    return guard_c_api("dot_sph_ivf_add", [&]() {
        if (!handle || !x_raw || n_vecs <= 0) return dot_sph::Status::kErrInvalidArg;
        const int32_t rdim = handle->impl.raw_dim_safe();
        if (rdim <= 0 || !dot_sph::all_finite_f32(x_raw, static_cast<size_t>(n_vecs) * static_cast<size_t>(rdim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        return handle->impl.add_raw(x_raw, ids, n_vecs, n_threads);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_flush(dot_sph_ivf_t handle, int32_t n_threads) {
    return guard_c_api("dot_sph_ivf_flush", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.flush(n_threads);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_remove_ids(
    dot_sph_ivf_t handle, const int64_t* ids, int32_t n_ids, int32_t* out_removed
) {
    return guard_c_api("dot_sph_ivf_remove_ids", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.remove_ids(ids, n_ids, out_removed);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_search(
    dot_sph_ivf_t handle, const float* q_raw, int32_t n_queries, int32_t top_k,
    int32_t nprobe, int32_t prefilter_1bit_m, int32_t rerank_k,
    const uint64_t* allow_bits, size_t allow_words, int32_t n_threads,
    int64_t* out_ids, float* out_scores
) {
    return guard_c_api("dot_sph_ivf_search", [&]() {
        if (!handle || !q_raw || n_queries <= 0) return dot_sph::Status::kErrInvalidArg;
        const int32_t rdim = handle->impl.raw_dim_safe();
        if (rdim <= 0 || !dot_sph::all_finite_f32(q_raw, static_cast<size_t>(n_queries) * static_cast<size_t>(rdim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        return handle->impl.search_raw(
            q_raw, n_queries, top_k, nprobe, prefilter_1bit_m, rerank_k,
            allow_bits, allow_words, n_threads, out_ids, out_scores
        );
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_save(dot_sph_ivf_t handle, const char* path) {
    return guard_c_api("dot_sph_ivf_save", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.save(path);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_load(const char* path, dot_sph_ivf_t* out_handle) {
    return guard_c_api("dot_sph_ivf_load", [&]() {
        if (!out_handle || !path) return dot_sph::Status::kErrInvalidArg;
        *out_handle = nullptr;
        auto* h = new dot_sph_ivf_s();
        dot_sph::Status st = h->impl.load(path);
        if (st != dot_sph::Status::kOk) { delete h; return st; }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_ivf_view_mmap(
    const char* path, int32_t verify_crc, dot_sph_ivf_t* out_handle
) {
    return guard_c_api("dot_sph_ivf_view_mmap", [&]() {
        if (!out_handle || !path) return dot_sph::Status::kErrInvalidArg;
        *out_handle = nullptr;
        auto* h = new dot_sph_ivf_s();
        dot_sph::Status st = h->impl.view_mmap(path, verify_crc != 0);
        if (st != dot_sph::Status::kOk) { delete h; return st; }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API int32_t  dot_sph_ivf_ntotal(const dot_sph_ivf_t h)      { return h ? h->impl.total_vectors_safe() : 0; }
DOT_SPH_API int32_t  dot_sph_ivf_nlist(const dot_sph_ivf_t h)       { return h ? h->impl.nlist_safe() : 0; }
DOT_SPH_API int32_t  dot_sph_ivf_is_trained(const dot_sph_ivf_t h)  { return (h && h->impl.is_trained_safe()) ? 1 : 0; }
DOT_SPH_API int32_t  dot_sph_ivf_raw_dim(const dot_sph_ivf_t h)     { return h ? h->impl.raw_dim_safe() : 0; }
DOT_SPH_API int32_t  dot_sph_ivf_eff_dim(const dot_sph_ivf_t h)     { return h ? h->impl.eff_dim_safe() : 0; }
DOT_SPH_API uint32_t dot_sph_ivf_flags(const dot_sph_ivf_t h)       { return h ? h->impl.flags_safe() : 0u; }
DOT_SPH_API uint32_t dot_sph_ivf_seed(const dot_sph_ivf_t h)        { return h ? h->impl.seed_safe() : 0u; }
DOT_SPH_API uint32_t dot_sph_ivf_sign_mode(const dot_sph_ivf_t h)   { return h ? h->impl.sign_mode_safe() : 0u; }
DOT_SPH_API uint64_t dot_sph_ivf_ram_bytes(const dot_sph_ivf_t h)   {
    try { return h ? h->impl.ram_bytes() : 0ULL; } catch (...) { return 0ULL; }
}
DOT_SPH_API int32_t  dot_sph_ivf_is_readonly(const dot_sph_ivf_t h) { return (h && h->impl.is_readonly_safe()) ? 1 : 0; }
DOT_SPH_API int32_t  dot_sph_ivf_has_ext_ids(const dot_sph_ivf_t h) { return (h && h->impl.has_custom_ext_ids_safe()) ? 1 : 0; }

// --- 4. HnswIndex ---
DOT_SPH_API dot_sph_status_t dot_sph_hnsw_create(
    int32_t raw_dim, int32_t m_deg, int32_t ef_construction,
    uint32_t metric, uint32_t flags, uint32_t seed, uint32_t sign_mode,
    dot_sph_hnsw_t* out_handle
) {
    return guard_c_api("dot_sph_hnsw_create", [&]() {
        if (!out_handle || raw_dim <= 0 ||
            metric > DOT_SPH_METRIC_MIPS || sign_mode > DOT_SPH_SIGN_CUSTOM) {
            return dot_sph::Status::kErrInvalidArg;
        }
        *out_handle = nullptr;
        auto* h = new dot_sph_hnsw_s();
        dot_sph::Status st = h->impl.init(
            raw_dim, m_deg, ef_construction, parse_metric(metric), flags, seed, parse_sign_mode(sign_mode)
        );
        if (st != dot_sph::Status::kOk) { delete h; return st; }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API void dot_sph_hnsw_destroy(dot_sph_hnsw_t handle) {
    delete handle;
}

DOT_SPH_API dot_sph_status_t dot_sph_hnsw_set_custom_signs(
    dot_sph_hnsw_t handle, const float* sign_flip, const float* seam_signs
) {
    return guard_c_api("dot_sph_hnsw_set_custom_signs", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.set_custom_signs(sign_flip, seam_signs);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_hnsw_add(
    dot_sph_hnsw_t handle, const float* x_raw, const int64_t* ids, int32_t n_vecs, int32_t n_threads
) {
    return guard_c_api("dot_sph_hnsw_add", [&]() {
        if (!handle || !x_raw || n_vecs <= 0) return dot_sph::Status::kErrInvalidArg;
        const int32_t rdim = handle->impl.raw_dim_safe();
        if (rdim <= 0 || !dot_sph::all_finite_f32(x_raw, static_cast<size_t>(n_vecs) * static_cast<size_t>(rdim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        return handle->impl.add_raw(x_raw, ids, n_vecs, n_threads);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_hnsw_remove_ids(
    dot_sph_hnsw_t handle, const int64_t* ids, int32_t n_ids, int32_t* out_removed
) {
    return guard_c_api("dot_sph_hnsw_remove_ids", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.remove_ids(ids, n_ids, out_removed);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_hnsw_search(
    const dot_sph_hnsw_t handle, const float* q_raw, int32_t n_queries, int32_t top_k,
    int32_t ef_search, int32_t rerank_k,
    const uint64_t* allow_bits, size_t allow_words, int32_t n_threads,
    int64_t* out_ids, float* out_scores
) {
    return guard_c_api("dot_sph_hnsw_search", [&]() {
        if (!handle || !q_raw || n_queries <= 0) return dot_sph::Status::kErrInvalidArg;
        const int32_t rdim = handle->impl.raw_dim_safe();
        if (rdim <= 0 || !dot_sph::all_finite_f32(q_raw, static_cast<size_t>(n_queries) * static_cast<size_t>(rdim))) {
            return dot_sph::Status::kErrInvalidArg;
        }
        return handle->impl.search_raw(
            q_raw, n_queries, top_k, ef_search, rerank_k,
            allow_bits, allow_words, n_threads, out_ids, out_scores
        );
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_hnsw_save(const dot_sph_hnsw_t handle, const char* path) {
    return guard_c_api("dot_sph_hnsw_save", [&]() {
        if (!handle) return dot_sph::Status::kErrInvalidArg;
        return handle->impl.save(path);
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_hnsw_load(const char* path, dot_sph_hnsw_t* out_handle) {
    return guard_c_api("dot_sph_hnsw_load", [&]() {
        if (!out_handle || !path) return dot_sph::Status::kErrInvalidArg;
        *out_handle = nullptr;
        auto* h = new dot_sph_hnsw_s();
        dot_sph::Status st = h->impl.load(path);
        if (st != dot_sph::Status::kOk) { delete h; return st; }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API dot_sph_status_t dot_sph_hnsw_view_mmap(
    const char* path, int32_t verify_crc, dot_sph_hnsw_t* out_handle
) {
    return guard_c_api("dot_sph_hnsw_view_mmap", [&]() {
        if (!out_handle || !path) return dot_sph::Status::kErrInvalidArg;
        *out_handle = nullptr;
        auto* h = new dot_sph_hnsw_s();
        dot_sph::Status st = h->impl.view_mmap(path, verify_crc != 0);
        if (st != dot_sph::Status::kOk) { delete h; return st; }
        *out_handle = h;
        return dot_sph::Status::kOk;
    });
}

DOT_SPH_API int32_t  dot_sph_hnsw_ntotal(const dot_sph_hnsw_t h)           { return h ? h->impl.ntotal_safe() : 0; }
DOT_SPH_API int32_t  dot_sph_hnsw_raw_dim(const dot_sph_hnsw_t h)          { return h ? h->impl.raw_dim_safe() : 0; }
DOT_SPH_API int32_t  dot_sph_hnsw_eff_dim(const dot_sph_hnsw_t h)          { return h ? h->impl.eff_dim_safe() : 0; }
DOT_SPH_API int32_t  dot_sph_hnsw_m(const dot_sph_hnsw_t h)                { return h ? h->impl.m_safe() : 0; }
DOT_SPH_API int32_t  dot_sph_hnsw_ef_construction(const dot_sph_hnsw_t h)  { return h ? h->impl.ef_construction_safe() : 0; }
DOT_SPH_API uint32_t dot_sph_hnsw_flags(const dot_sph_hnsw_t h)            { return h ? h->impl.flags_safe() : 0u; }
DOT_SPH_API uint32_t dot_sph_hnsw_seed(const dot_sph_hnsw_t h)             { return h ? h->impl.seed_safe() : 0u; }
DOT_SPH_API uint32_t dot_sph_hnsw_sign_mode(const dot_sph_hnsw_t h)        { return h ? h->impl.sign_mode_safe() : 0u; }
DOT_SPH_API uint64_t dot_sph_hnsw_ram_bytes(const dot_sph_hnsw_t h)        {
    try { return h ? h->impl.ram_bytes() : 0ULL; } catch (...) { return 0ULL; }
}
DOT_SPH_API int32_t  dot_sph_hnsw_is_readonly(const dot_sph_hnsw_t h)      { return (h && h->impl.is_readonly_safe()) ? 1 : 0; }
DOT_SPH_API int32_t  dot_sph_hnsw_has_ext_ids(const dot_sph_hnsw_t h)      { return (h && h->impl.has_custom_ext_ids_safe()) ? 1 : 0; }
DOT_SPH_API int32_t  dot_sph_hnsw_reachable_layer0(const dot_sph_hnsw_t h) {
    try { return h ? h->impl.count_reachable_layer0() : 0; } catch (...) { return 0; }
}

// =============================================================================
// PART 2: 100% Backward-Compatible Legacy v2.1 / v2.2 / v2.3 C-ABI (`sph_*`)
// =============================================================================

DOT_SPH_API const char* sph_vecdb_backend_name(void) {
    return dot_sph::active_backend_name();
}

DOT_SPH_API void sph_fwht_batch_f32(float* data, int32_t n_slices, int32_t p, int32_t n_threads) {
    try {
        if (!data || n_slices <= 0 || p <= 1 || (p & (p - 1)) != 0) return;
        const float scale = 1.0f / std::sqrt(static_cast<float>(p));
        int32_t T = std::max<int32_t>(1, std::min<int32_t>(std::min<int32_t>(n_threads, 16), n_slices / 64 + 1));
        if (T <= 1) {
            for (int32_t s = 0; s < n_slices; ++s) {
                dot_sph::fwht_radix4_slice_f32(data + static_cast<size_t>(s) * p, p, scale);
            }
            return;
        }
        dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t s0 = static_cast<int32_t>((static_cast<int64_t>(n_slices) * t) / T);
            int32_t s1 = static_cast<int32_t>((static_cast<int64_t>(n_slices) * (t + 1)) / T);
            for (int32_t s = s0; s < s1; ++s) {
                dot_sph::fwht_radix4_slice_f32(data + static_cast<size_t>(s) * p, p, scale);
            }
        });
    } catch (...) {}
}

DOT_SPH_API void sph4_pack_codes(const uint8_t* codes, uint8_t* packed, int32_t N, int32_t D) {
    if (!codes || !packed || N <= 0 || D <= 0 || (D & 1) != 0) return;
    const int32_t half = D >> 1;
    for (int32_t i = 0; i < N; ++i) {
        const uint8_t* src = codes + static_cast<size_t>(i) * D;
        uint8_t* dst = packed + static_cast<size_t>(i) * half;
        for (int32_t j = 0; j < half; ++j) {
            dst[j] = static_cast<uint8_t>((src[2 * j] & 0x0F) | ((src[2 * j + 1] & 0x0F) << 4));
        }
    }
}

DOT_SPH_API void sph4_search_apl_neon(
    const uint8_t* packed_db, const uint16_t* alpha_db, const uint16_t* beta_db,
    float bq_f32, float rq_perp, int32_t N, int32_t D, const float* q_rot,
    int32_t top_k, int32_t n_threads, int32_t* out_idx, float* out_scores
) {
    try {
        if (!packed_db || !alpha_db || !q_rot || !out_idx || !out_scores ||
            N <= 0 || D <= 0 || (D & 1) != 0 || top_k <= 0) return;
        if (!std::isfinite(bq_f32)) bq_f32 = 0.0f;
        if (!std::isfinite(rq_perp)) rq_perp = 1.0f;
        const int32_t k_eff = std::min(top_k, N);
        const int32_t half = D >> 1;
        std::vector<int8_t> q_lo(static_cast<size_t>(half)), q_hi(static_cast<size_t>(half));
        float q_scale = 1.0f;
        dot_sph::prepare_query_i8_split(q_rot, D, q_lo.data(), q_hi.data(), q_scale);
        const float gscale = q_scale * dot_sph::kLutI8InvScale * rq_perp;
        const int8_t* qlp = q_lo.data();
        const int8_t* qhp = q_hi.data();

        auto scan_slice = [&](int32_t i0, int32_t i1, dot_sph::TopKQueue& pq) {
            int32_t i = i0;
            for (; i + 4 <= i1; i += 4) {
                int32_t d0, d1, d2, d3;
                dot_sph::dot_sph4_i8_4x(
                    packed_db + static_cast<size_t>(i + 0) * half,
                    packed_db + static_cast<size_t>(i + 1) * half,
                    packed_db + static_cast<size_t>(i + 2) * half,
                    packed_db + static_cast<size_t>(i + 3) * half,
                    qlp, qhp, half, d0, d1, d2, d3
                );
                float s0 = static_cast<float>(d0) * (dot_sph::fp16_bits_to_f32(alpha_db[i + 0]) * gscale);
                float s1 = static_cast<float>(d1) * (dot_sph::fp16_bits_to_f32(alpha_db[i + 1]) * gscale);
                float s2 = static_cast<float>(d2) * (dot_sph::fp16_bits_to_f32(alpha_db[i + 2]) * gscale);
                float s3 = static_cast<float>(d3) * (dot_sph::fp16_bits_to_f32(alpha_db[i + 3]) * gscale);
                if (beta_db) {
                    s0 += bq_f32 * dot_sph::fp16_bits_to_f32(beta_db[i + 0]);
                    s1 += bq_f32 * dot_sph::fp16_bits_to_f32(beta_db[i + 1]);
                    s2 += bq_f32 * dot_sph::fp16_bits_to_f32(beta_db[i + 2]);
                    s3 += bq_f32 * dot_sph::fp16_bits_to_f32(beta_db[i + 3]);
                }
                dot_sph::push_topk_safe(pq, k_eff, s0, i + 0);
                dot_sph::push_topk_safe(pq, k_eff, s1, i + 1);
                dot_sph::push_topk_safe(pq, k_eff, s2, i + 2);
                dot_sph::push_topk_safe(pq, k_eff, s3, i + 3);
            }
            for (; i < i1; ++i) {
                int32_t d = dot_sph::dot_sph4_i8(packed_db + static_cast<size_t>(i) * half, qlp, qhp, half);
                float sc = static_cast<float>(d) * (dot_sph::fp16_bits_to_f32(alpha_db[i]) * gscale);
                if (beta_db) sc += bq_f32 * dot_sph::fp16_bits_to_f32(beta_db[i]);
                dot_sph::push_topk_safe(pq, k_eff, sc, i);
            }
        };

        if (n_threads <= 1 || N < 4096) {
            dot_sph::TopKQueue pq;
            scan_slice(0, N, pq);
            dot_sph::drain_topk_padded(pq, top_k, out_idx, out_scores);
            return;
        }

        const int32_t T = std::min<int32_t>(std::max<int32_t>(1, n_threads), 16);
        std::vector<dot_sph::TopKQueue> locals(static_cast<size_t>(T));
        dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            scan_slice(i0, i1, locals[static_cast<size_t>(t)]);
        });
        dot_sph::TopKQueue merged;
        for (int32_t t = 0; t < T; ++t) {
            while (!locals[static_cast<size_t>(t)].empty()) {
                auto item = locals[static_cast<size_t>(t)].top();
                locals[static_cast<size_t>(t)].pop();
                dot_sph::push_topk_safe(merged, k_eff, item.first, item.second);
            }
        }
        dot_sph::drain_topk_padded(merged, top_k, out_idx, out_scores);
    } catch (...) {}
}

DOT_SPH_API void sph4_search_neon(
    const uint8_t* packed_db, const uint16_t* alpha_db, int32_t N, int32_t D,
    const float* q_rot, int32_t top_k, int32_t n_threads, int32_t* out_idx, float* out_scores
) {
    sph4_search_apl_neon(packed_db, alpha_db, nullptr, 0.0f, 1.0f, N, D, q_rot, top_k, n_threads, out_idx, out_scores);
}

DOT_SPH_API void sph4_search_batch_neon(
    const uint8_t* packed_db, const uint16_t* alpha_db, int32_t N, int32_t D,
    const float* Q_rot, int32_t B, int32_t top_k, int32_t n_threads, int32_t* out_idx, float* out_scores
) {
    try {
        if (!packed_db || !alpha_db || !Q_rot || !out_idx || !out_scores ||
            N <= 0 || D <= 0 || (D & 1) != 0 || B <= 0 || top_k <= 0) return;
        const int32_t T = std::max<int32_t>(1, std::min<int32_t>(std::min<int32_t>(n_threads, 16), B));
        dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t b0 = static_cast<int32_t>((static_cast<int64_t>(B) * t) / T);
            int32_t b1 = static_cast<int32_t>((static_cast<int64_t>(B) * (t + 1)) / T);
            for (int32_t b = b0; b < b1; ++b) {
                sph4_search_apl_neon(
                    packed_db, alpha_db, nullptr, 0.0f, 1.0f, N, D,
                    Q_rot + static_cast<size_t>(b) * D, top_k, 1,
                    out_idx + static_cast<size_t>(b) * top_k,
                    out_scores + static_cast<size_t>(b) * top_k
                );
            }
        });
    } catch (...) {}
}

DOT_SPH_API void sph4_rerank_candidates_apl_neon(
    const uint8_t* packed_db, const uint16_t* alpha_db, const uint16_t* beta_db,
    float bq_f32, float rq_perp, int32_t N, int32_t D, const float* q_rot,
    const int32_t* cand_idx, int32_t M, int32_t top_k, int32_t* out_idx, float* out_scores
) {
    try {
        if (!packed_db || !alpha_db || !q_rot || !cand_idx || !out_idx || !out_scores ||
            N <= 0 || D <= 0 || (D & 1) != 0 || M <= 0 || top_k <= 0) return;
        if (!std::isfinite(bq_f32)) bq_f32 = 0.0f;
        if (!std::isfinite(rq_perp)) rq_perp = 1.0f;
        const int32_t half = D >> 1;
        std::vector<int8_t> q_lo(static_cast<size_t>(half)), q_hi(static_cast<size_t>(half));
        float q_scale = 1.0f;
        dot_sph::prepare_query_i8_split(q_rot, D, q_lo.data(), q_hi.data(), q_scale);
        const float gscale = q_scale * dot_sph::kLutI8InvScale * rq_perp;

        std::vector<int32_t> uniq;
        uniq.reserve(static_cast<size_t>(M));
        for (int32_t c = 0; c < M; ++c) {
            int32_t i = cand_idx[c];
            if (i >= 0 && i < N) uniq.push_back(i);
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

        dot_sph::TopKQueue pq;
        const int32_t k_lim = std::min(top_k, M);
        for (int32_t i : uniq) {
            int32_t idot = dot_sph::dot_sph4_i8(packed_db + static_cast<size_t>(i) * half, q_lo.data(), q_hi.data(), half);
            float sc = static_cast<float>(idot) * (dot_sph::fp16_bits_to_f32(alpha_db[i]) * gscale);
            if (beta_db) sc += bq_f32 * dot_sph::fp16_bits_to_f32(beta_db[i]);
            dot_sph::push_topk_safe(pq, k_lim, sc, i);
        }
        dot_sph::drain_topk_padded(pq, top_k, out_idx, out_scores);
    } catch (...) {}
}

DOT_SPH_API void sph4_rerank_candidates_safe_neon(
    const uint8_t* packed_db, const uint16_t* alpha_db, int32_t N, int32_t D,
    const float* q_rot, const int32_t* cand_idx, int32_t M, int32_t top_k,
    int32_t* out_idx, float* out_scores
) {
    sph4_rerank_candidates_apl_neon(packed_db, alpha_db, nullptr, 0.0f, 1.0f, N, D, q_rot, cand_idx, M, top_k, out_idx, out_scores);
}

DOT_SPH_API void sph4_rerank_candidates_neon(
    const uint8_t* packed_db, const uint16_t* alpha_db, int32_t D,
    const float* q_rot, const int32_t* cand_idx, int32_t M, int32_t top_k,
    int32_t* out_idx, float* out_scores
) {
    sph4_rerank_candidates_apl_neon(packed_db, alpha_db, nullptr, 0.0f, 1.0f, INT32_MAX, D, q_rot, cand_idx, M, top_k, out_idx, out_scores);
}

static void sph1_shortlist_impl(
    const uint8_t* packed1_db, const uint16_t* alpha1_db, const uint16_t* beta_db,
    float bq_f32, float q_amp_1b, int32_t N, int32_t D, const uint8_t* q_packed1,
    int32_t top_k, int32_t n_threads, int32_t* out_idx, float* out_scores
) {
    if (!packed1_db || !alpha1_db || !q_packed1 || !out_idx || !out_scores ||
        N <= 0 || D <= 0 || (D & 7) != 0 || top_k <= 0) return;
    if (!std::isfinite(bq_f32)) bq_f32 = 0.0f;
    if (!std::isfinite(q_amp_1b)) q_amp_1b = 0.0f;
    const int32_t k_eff = std::min(top_k, N);
    const int32_t n_bytes = D >> 3;
    const float inv_d = 1.0f / static_cast<float>(D);
    const int32_t T = (n_threads <= 1 || N < 4096) ? 1 : std::min<int32_t>(n_threads, 16);
    std::vector<dot_sph::TopKQueue> locals(static_cast<size_t>(T));
    dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
        int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
        int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
        auto& pq = locals[static_cast<size_t>(t)];
        for (int32_t i = i0; i < i1; ++i) {
            int32_t ham = dot_sph::hamming_match_1bit(packed1_db + static_cast<size_t>(i) * n_bytes, q_packed1, n_bytes);
            float sc = dot_sph::eval_1bit_transverse_score(alpha1_db[i], q_amp_1b, D - (ham << 1), inv_d);
            if (beta_db) sc += bq_f32 * dot_sph::fp16_bits_to_f32(beta_db[i]);
            dot_sph::push_topk_safe(pq, k_eff, sc, i);
        }
    });
    dot_sph::TopKQueue merged;
    for (int32_t t = 0; t < T; ++t) {
        while (!locals[static_cast<size_t>(t)].empty()) {
            auto item = locals[static_cast<size_t>(t)].top();
            locals[static_cast<size_t>(t)].pop();
            dot_sph::push_topk_safe(merged, k_eff, item.first, item.second);
        }
    }
    dot_sph::drain_topk_padded(merged, top_k, out_idx, out_scores);
}

DOT_SPH_API void sph1_shortlist_apl_neon(
    const uint8_t* packed1_db, const uint16_t* alpha1_db, const uint16_t* beta_db,
    float bq_f32, float rq_perp, int32_t N, int32_t D, const uint8_t* q_packed1,
    int32_t top_k, int32_t n_threads, int32_t* out_idx, float* out_scores
) {
    try {
        if (D <= 0) return;
        const float rq = std::isfinite(rq_perp) ? rq_perp : 1.0f;
        const float q_amp_1b = rq * std::sqrt(1.5707963267948966f * static_cast<float>(D));
        sph1_shortlist_impl(packed1_db, alpha1_db, beta_db, bq_f32, q_amp_1b, N, D, q_packed1, top_k, n_threads, out_idx, out_scores);
    } catch (...) {}
}

DOT_SPH_API void sph1_shortlist_neon(
    const uint8_t* packed1_db, const uint16_t* alpha1_db, int32_t N, int32_t D,
    const uint8_t* q_packed1, int32_t top_k, int32_t n_threads, int32_t* out_idx, float* out_scores
) {
    sph1_shortlist_apl_neon(packed1_db, alpha1_db, nullptr, 0.0f, 1.0f, N, D, q_packed1, top_k, n_threads, out_idx, out_scores);
}

DOT_SPH_API void sph1_to_sph4_cascade_apl_neon(
    const uint8_t* packed1_db, const uint16_t* alpha1_db, const uint8_t* packed4_db,
    const uint16_t* alpha4_db, const uint16_t* beta_db, float bq_f32, float rq_perp,
    int32_t N, int32_t D, const uint8_t* q_packed1, const float* q_rot,
    int32_t M_shortlist, int32_t top_k, int32_t n_threads, int32_t* out_idx, float* out_scores
) {
    try {
        if (!packed1_db || !alpha1_db || !packed4_db || !alpha4_db || !q_packed1 || !q_rot ||
            !out_idx || !out_scores || N <= 0 || D <= 0 || (D & 7) != 0 || M_shortlist <= 0 || top_k <= 0) return;
        const int32_t k_eff = std::min(top_k, N);
        const int32_t M = std::max(k_eff, std::min(M_shortlist, N));
        float l1_sum = 0.0f;
        for (int32_t j = 0; j < D; ++j) {
            if (std::isfinite(q_rot[j])) l1_sum += std::fabs(q_rot[j]);
        }
        const float rq = std::isfinite(rq_perp) ? rq_perp : 1.0f;
        const float q_amp_1b = rq * 1.5707963267948966f * l1_sum;
        std::vector<int32_t> cand_idx(static_cast<size_t>(M), -1);
        std::vector<float> cand_sc(static_cast<size_t>(M), -std::numeric_limits<float>::infinity());
        sph1_shortlist_impl(packed1_db, alpha1_db, beta_db, bq_f32, q_amp_1b, N, D, q_packed1, M, n_threads, cand_idx.data(), cand_sc.data());
        sph4_rerank_candidates_apl_neon(packed4_db, alpha4_db, beta_db, bq_f32, rq_perp, N, D, q_rot, cand_idx.data(), M, top_k, out_idx, out_scores);
    } catch (...) {}
}

DOT_SPH_API void sph1_to_sph4_cascade_neon(
    const uint8_t* packed1_db, const uint16_t* alpha1_db, const uint8_t* packed4_db, const uint16_t* alpha4_db,
    int32_t N, int32_t D, const uint8_t* q_packed1, const float* q_rot,
    int32_t M_shortlist, int32_t top_k, int32_t n_threads, int32_t* out_idx, float* out_scores
) {
    sph1_to_sph4_cascade_apl_neon(packed1_db, alpha1_db, packed4_db, alpha4_db, nullptr, 0.0f, 1.0f, N, D, q_packed1, q_rot, M_shortlist, top_k, n_threads, out_idx, out_scores);
}

DOT_SPH_API void fp32_search_neon(
    const float* db, int32_t N, int32_t D, const float* q,
    int32_t top_k, int32_t n_threads, int32_t* out_idx, float* out_scores
) {
    try {
        if (!db || !q || !out_idx || !out_scores || N <= 0 || D <= 0 || top_k <= 0) return;
        const int32_t k_eff = std::min(top_k, N);
        const int32_t T = (n_threads <= 1 || N < 4096) ? 1 : std::min<int32_t>(n_threads, 16);
        std::vector<dot_sph::TopKQueue> locals(static_cast<size_t>(T));
        dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            auto& pq = locals[static_cast<size_t>(t)];
            for (int32_t i = i0; i < i1; ++i) {
                dot_sph::push_topk_safe(pq, k_eff, dot_sph::dot_fp32(db + static_cast<size_t>(i) * D, q, D), i);
            }
        });
        dot_sph::TopKQueue merged;
        for (int32_t t = 0; t < T; ++t) {
            while (!locals[static_cast<size_t>(t)].empty()) {
                auto item = locals[static_cast<size_t>(t)].top();
                locals[static_cast<size_t>(t)].pop();
                dot_sph::push_topk_safe(merged, k_eff, item.first, item.second);
            }
        }
        dot_sph::drain_topk_padded(merged, top_k, out_idx, out_scores);
    } catch (...) {}
}

DOT_SPH_API void sph_f32_to_fp16_batch(const float* src, uint16_t* dst, int64_t count, int32_t n_threads) {
    try {
        if (!src || !dst || count <= 0) return;
        const int32_t T = (n_threads <= 1 || count < 16384) ? 1 : std::min<int32_t>(n_threads, 16);
        const int64_t q = count / T;
        const int64_t r = count % T;
        dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            const int64_t i0 = q * t + std::min<int64_t>(t, r);
            const int64_t i1 = i0 + q + (t < r ? 1 : 0);
            for (int64_t i = i0; i < i1; ++i) dst[i] = dot_sph::f32_to_fp16_bits_clamped(src[i]);
        });
    } catch (...) {}
}

DOT_SPH_API void sph4_quantize_rotated_batch(
    const float* y_rot, const float* r_eff_f32, const float* lut16_f32,
    int32_t N, int32_t D, int32_t build_1bit, int32_t n_threads,
    uint8_t* out_packed4, uint16_t* out_alpha4_fp16, float* out_alpha_unit_f32,
    uint8_t* out_packed1, uint16_t* out_alpha1_fp16
) {
    try {
        if (!y_rot || !r_eff_f32 || !lut16_f32 || !out_packed4 || !out_alpha4_fp16 ||
            N <= 0 || D <= 0 || (D & 7) != 0 || !dot_sph::all_finite_f32(lut16_f32, 16)) return;
        float mids[15];
        for (int k = 0; k < 15; ++k) mids[k] = 0.5f * (lut16_f32[k] + lut16_f32[k + 1]);
        const float sqrt_d = std::sqrt(static_cast<float>(D));
        const float inv_d  = 1.0f / static_cast<float>(D);
        const int32_t half = D >> 1;
        const int32_t nb1  = D >> 3;
        const bool do_1b = (build_1bit != 0 && out_packed1 != nullptr && out_alpha1_fp16 != nullptr);
        const int32_t T = (n_threads <= 1 || N < 512) ? 1 : std::min<int32_t>(n_threads, 16);
        dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            for (int32_t i = i0; i < i1; ++i) {
                const float* y = y_rot + static_cast<size_t>(i) * D;
                uint8_t* p4 = out_packed4 + static_cast<size_t>(i) * half;
                const float reff = (std::isfinite(r_eff_f32[i]) && r_eff_f32[i] > 0.0f) ? r_eff_f32[i] : 0.0f;
                float dot_yc = 0.0f, dot_cc = 0.0f;
                for (int32_t j = 0; j < half; ++j) {
                    float y0 = std::isfinite(y[2 * j]) ? y[2 * j] : 0.0f;
                    float y1 = std::isfinite(y[2 * j + 1]) ? y[2 * j + 1] : 0.0f;
                    float z0 = y0 * sqrt_d, z1 = y1 * sqrt_d;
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
                    float v0 = lut16_f32[c0], v1 = lut16_f32[c1];
                    dot_yc += y0 * v0 + y1 * v1;
                    dot_cc += v0 * v0 + v1 * v1;
                }
                float a_unit = (dot_cc > 1e-12f && reff > 0.0f && std::isfinite(dot_yc)) ? (dot_yc / dot_cc) : 0.0f;
                if (out_alpha_unit_f32) out_alpha_unit_f32[i] = a_unit;
                out_alpha4_fp16[i] = dot_sph::f32_to_fp16_bits_clamped(a_unit * reff);
                if (do_1b) {
                    uint8_t* p1 = out_packed1 + static_cast<size_t>(i) * nb1;
                    float l1_sum = 0.0f;
                    for (int32_t b = 0; b < nb1; ++b) {
                        const float* yb = y + (b << 3);
                        uint8_t byte = 0;
                        for (int bit = 0; bit < 8; ++bit) {
                            float v = std::isfinite(yb[bit]) ? yb[bit] : 0.0f;
                            if (v >= 0.0f) { byte |= static_cast<uint8_t>(1u << (7 - bit)); l1_sum += v; }
                            else { l1_sum -= v; }
                        }
                        p1[b] = byte;
                    }
                    out_alpha1_fp16[i] = dot_sph::f32_to_fp16_bits_clamped((reff > 0.0f && std::isfinite(l1_sum)) ? ((l1_sum * inv_d) * reff) : 0.0f);
                }
            }
        });
    } catch (...) {}
}

DOT_SPH_API void sph_e8_encode_residuals(
    const float* y_rot, const uint8_t* packed4, const float* alpha_unit_f32, const float* r_eff_f32,
    int32_t N, int32_t D, int32_t n_threads, uint8_t* out_e8_codes, uint16_t* out_e8_alpha
) {
    try {
        if (!y_rot || !packed4 || !alpha_unit_f32 || !r_eff_f32 || !out_e8_codes || !out_e8_alpha ||
            N <= 0 || D <= 0 || (D & 7) != 0) return;
        const int32_t half  = D >> 1;
        const int32_t n_blk = D >> 3;
        const int32_t T = (n_threads <= 1 || N < 256) ? 1 : std::min<int32_t>(n_threads, 16);
        dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            std::vector<float> res(static_cast<size_t>(D));
            for (int32_t i = i0; i < i1; ++i) {
                const float* y = y_rot + static_cast<size_t>(i) * D;
                const uint8_t* p4 = packed4 + static_cast<size_t>(i) * half;
                const float reff = (std::isfinite(r_eff_f32[i]) && r_eff_f32[i] > 0.0f) ? r_eff_f32[i] : 0.0f;
                const float a_u = (std::isfinite(alpha_unit_f32[i]) ? alpha_unit_f32[i] : 0.0f) * dot_sph::kLutI8InvScale;
                float dot_cc = 0.0f;
                for (int32_t j = 0; j < half; ++j) {
                    uint8_t b = p4[j];
                    float y0 = std::isfinite(y[2 * j]) ? y[2 * j] : 0.0f;
                    float y1 = std::isfinite(y[2 * j + 1]) ? y[2 * j + 1] : 0.0f;
                    float c0 = static_cast<float>(dot_sph::kLloyd4LutI8[b & 0x0F]);
                    float c1 = static_cast<float>(dot_sph::kLloyd4LutI8[b >> 4]);
                    res[static_cast<size_t>(2 * j)]     = y0 - a_u * c0;
                    res[static_cast<size_t>(2 * j + 1)] = y1 - a_u * c1;
                    dot_cc += (c0 * c0 + c1 * c1) * (dot_sph::kLutI8InvScale * dot_sph::kLutI8InvScale);
                }
                uint8_t* dst = out_e8_codes + static_cast<size_t>(i) * n_blk;
                float sum_dot = 0.0f;
                for (int32_t blk = 0; blk < n_blk; ++blk) {
                    float dv = 0.0f;
                    dst[blk] = dot_sph::e8_nearest_root_8d(res.data() + (blk << 3), dv);
                    sum_dot += dv;
                }
                const float dot_ce = dot_sph::e8_dot_packed4(dst, p4, n_blk);
                const float e8_perp_norm2 = (dot_cc > 1e-12f)
                    ? std::max(0.25f * static_cast<float>(n_blk), static_cast<float>(n_blk) - (dot_ce * dot_ce) / dot_cc)
                    : static_cast<float>(n_blk);
                out_e8_alpha[i] = dot_sph::f32_to_fp16_bits_clamped((sum_dot / e8_perp_norm2) * reff);
            }
        });
    } catch (...) {}
}

// --- Legacy `sph_ivf_*` wrappers over `dot_sph::IvfIndex` ---
DOT_SPH_API void* sph_ivf_create(int32_t dim, int32_t nlist, uint32_t flags) {
    try {
        if (dim <= 0 || (dim % 32) != 0 || nlist <= 0) return nullptr;
        auto* idx = new dot_sph::IvfIndex();
        dot_sph::Metric m = ((flags & dot_sph::kFlagMips) != 0u) ? dot_sph::Metric::kMips : dot_sph::Metric::kCosine;
        // Legacy pre-rotated C-ABI requires exact eff_dim == dim (no silent auto-padding!)
        if (idx->init(dim, nlist, m, flags) != dot_sph::Status::kOk || idx->plan.eff_dim != dim) {
            delete idx;
            return nullptr;
        }
        return idx;
    } catch (...) { return nullptr; }
}

DOT_SPH_API void sph_ivf_destroy(void* handle) {
    delete static_cast<dot_sph::IvfIndex*>(handle);
}

DOT_SPH_API int32_t sph_ivf_ntotal(const void* handle) {
    return handle ? static_cast<const dot_sph::IvfIndex*>(handle)->total_vectors_safe() : 0;
}

DOT_SPH_API int32_t sph_ivf_nlist(const void* handle) {
    return handle ? static_cast<const dot_sph::IvfIndex*>(handle)->nlist_safe() : 0;
}

DOT_SPH_API uint64_t sph_ivf_ram_bytes(const void* handle) {
    try { return handle ? static_cast<const dot_sph::IvfIndex*>(handle)->ram_bytes() : 0ULL; }
    catch (...) { return 0ULL; }
}

DOT_SPH_API void sph_ivf_train(
    void* handle, const float* train_rot, int32_t n_train, int32_t n_iters, uint32_t seed, int32_t n_threads
) {
    try {
        if (handle) static_cast<dot_sph::IvfIndex*>(handle)->train_rotated(train_rot, n_train, n_iters, seed, n_threads);
    } catch (...) {}
}

DOT_SPH_API void sph_ivf_add_batch(
    void* handle, const float* y_rot, const uint8_t* p4, const uint16_t* a4, const uint16_t* b_apl,
    const uint8_t* p1, const uint16_t* a1, const uint8_t* e8_c, const uint16_t* e8_a,
    const uint16_t* raw_fp16, int32_t N, int32_t n_threads
) {
    try {
        if (handle) static_cast<dot_sph::IvfIndex*>(handle)->add_rotated_global(y_rot, p4, a4, b_apl, p1, a1, e8_c, e8_a, raw_fp16, N, n_threads);
    } catch (...) {}
}

DOT_SPH_API void sph_ivf_add_batch_local_apl(
    void* handle, const float* y_rot, const float* s_scale, const uint16_t* raw_fp16, int32_t N, int32_t n_threads
) {
    try {
        if (handle) static_cast<dot_sph::IvfIndex*>(handle)->add_rotated_local_apl(y_rot, s_scale, raw_fp16, N, n_threads);
    } catch (...) {}
}

DOT_SPH_API void sph_ivf_search(
    const void* handle, const float* q_rot, const uint8_t* q_packed1, const float* q_raw,
    float bq_f32, float rq_perp, int32_t nprobe, int32_t top_k,
    int32_t prefilter_1bit_m, int32_t rerank_k, int32_t n_threads,
    int32_t* out_idx, float* out_scores
) {
    try {
        if (handle) {
            static_cast<const dot_sph::IvfIndex*>(handle)->search_prerotated_one(
                q_rot, q_packed1, q_raw, bq_f32, rq_perp, nprobe, top_k,
                prefilter_1bit_m, rerank_k, n_threads, out_idx, out_scores
            );
        }
    } catch (...) {}
}

DOT_SPH_API void sph_ivf_search_batch(
    const void* handle, const float* Q_rot, const uint8_t* Q_packed1, const float* Q_raw,
    const float* bq_arr, const float* rq_arr, int32_t B, int32_t nprobe, int32_t top_k,
    int32_t prefilter_1bit_m, int32_t rerank_k, int32_t n_threads,
    int32_t* out_idx, float* out_scores
) {
    try {
        if (!handle || !Q_rot || !out_idx || !out_scores || B <= 0 || top_k <= 0) return;
        const auto* idx = static_cast<const dot_sph::IvfIndex*>(handle);
        if (idx->total_vectors_safe() <= 0) {
            const size_t total = static_cast<size_t>(B) * static_cast<size_t>(top_k);
            for (size_t i = 0; i < total; ++i) {
                out_idx[i] = -1;
                out_scores[i] = -std::numeric_limits<float>::infinity();
            }
            return;
        }
        const int32_t D = idx->eff_dim_safe();
        const int32_t nb1 = D >> 3;
        if (B == 1) {
            idx->search_prerotated_one(
                Q_rot, Q_packed1, Q_raw, bq_arr ? bq_arr[0] : 0.0f, rq_arr ? rq_arr[0] : 1.0f,
                nprobe, top_k, prefilter_1bit_m, rerank_k, n_threads, out_idx, out_scores
            );
            return;
        }
        const int32_t T = std::max<int32_t>(1, std::min<int32_t>(std::min<int32_t>(n_threads, 16), B));
        dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t b0 = static_cast<int32_t>((static_cast<int64_t>(B) * t) / T);
            int32_t b1 = static_cast<int32_t>((static_cast<int64_t>(B) * (t + 1)) / T);
            for (int32_t b = b0; b < b1; ++b) {
                idx->search_prerotated_one(
                    Q_rot + static_cast<size_t>(b) * D,
                    Q_packed1 ? (Q_packed1 + static_cast<size_t>(b) * nb1) : nullptr,
                    Q_raw ? (Q_raw + static_cast<size_t>(b) * D) : nullptr,
                    bq_arr ? bq_arr[b] : 0.0f,
                    rq_arr ? rq_arr[b] : 1.0f,
                    nprobe, top_k, prefilter_1bit_m, rerank_k, 1,
                    out_idx + static_cast<size_t>(b) * top_k,
                    out_scores + static_cast<size_t>(b) * top_k
                );
            }
        });
    } catch (...) {}
}

DOT_SPH_API int32_t sph_ivf_save(void* handle, const char* path) {
    try {
        if (!handle) return -1;
        return static_cast<int32_t>(static_cast<dot_sph::IvfIndex*>(handle)->save(path));
    } catch (...) { return -1; }
}

DOT_SPH_API void* sph_ivf_load(const char* path, int32_t* out_err) {
    try {
        if (out_err) *out_err = -1;
        if (!path) return nullptr;
        auto* idx = new dot_sph::IvfIndex();
        dot_sph::Status st = idx->load(path);
        if (out_err) *out_err = static_cast<int32_t>(st);
        if (st != dot_sph::Status::kOk) { delete idx; return nullptr; }
        return idx;
    } catch (...) {
        if (out_err) *out_err = -1;
        return nullptr;
    }
}

// --- Legacy `sph_hnsw_*` wrappers over `dot_sph::HnswIndex` ---
DOT_SPH_API void* sph_hnsw_create(int32_t dim, int32_t M, int32_t ef_construction, uint32_t flags) {
    try {
        if (dim <= 0 || (dim % 32) != 0) return nullptr;
        auto* idx = new dot_sph::HnswIndex();
        dot_sph::Metric m = ((flags & dot_sph::kFlagMips) != 0u) ? dot_sph::Metric::kMips : dot_sph::Metric::kCosine;
        // Legacy pre-encoded C-ABI requires exact eff_dim == dim (no silent auto-padding!)
        if (idx->init(dim, M, ef_construction, m, flags) != dot_sph::Status::kOk || idx->plan.eff_dim != dim) {
            delete idx;
            return nullptr;
        }
        return idx;
    } catch (...) { return nullptr; }
}

DOT_SPH_API void sph_hnsw_destroy(void* handle) {
    delete static_cast<dot_sph::HnswIndex*>(handle);
}

DOT_SPH_API int32_t sph_hnsw_ntotal(const void* handle) {
    return handle ? static_cast<const dot_sph::HnswIndex*>(handle)->ntotal_safe() : 0;
}

DOT_SPH_API uint64_t sph_hnsw_ram_bytes(const void* handle) {
    try { return handle ? static_cast<const dot_sph::HnswIndex*>(handle)->ram_bytes() : 0ULL; }
    catch (...) { return 0ULL; }
}

DOT_SPH_API void sph_hnsw_add_batch(
    void* handle, const uint8_t* p4, const uint16_t* a4, const uint16_t* b_apl,
    const uint8_t* e8_c, const uint16_t* e8_a, const uint16_t* raw_fp16,
    int32_t N, uint32_t seed, int32_t n_threads
) {
    try {
        if (handle) static_cast<dot_sph::HnswIndex*>(handle)->add_batch_encoded(p4, a4, b_apl, e8_c, e8_a, raw_fp16, N, seed, n_threads);
    } catch (...) {}
}

DOT_SPH_API void sph_hnsw_search(
    const void* handle, const float* q_rot, const float* q_raw,
    float bq_f32, float rq_perp, int32_t ef_search, int32_t top_k, int32_t rerank_k,
    int32_t* out_idx, float* out_scores
) {
    try {
        if (!handle) return;
        thread_local dot_sph::VisitedTagTable tls_vis;
        static_cast<const dot_sph::HnswIndex*>(handle)->search_prerotated_one(
            q_rot, q_raw, bq_f32, rq_perp, ef_search, top_k, rerank_k, tls_vis, out_idx, out_scores
        );
    } catch (...) {}
}

DOT_SPH_API void sph_hnsw_search_batch(
    const void* handle, const float* Q_rot, const float* Q_raw,
    const float* bq_arr, const float* rq_arr, int32_t B, int32_t ef_search,
    int32_t top_k, int32_t rerank_k, int32_t n_threads,
    int32_t* out_idx, float* out_scores
) {
    try {
        if (!handle || !Q_rot || !out_idx || !out_scores || B <= 0 || top_k <= 0) return;
        const auto* idx = static_cast<const dot_sph::HnswIndex*>(handle);
        if (idx->ntotal_safe() <= 0) {
            const size_t total = static_cast<size_t>(B) * static_cast<size_t>(top_k);
            for (size_t i = 0; i < total; ++i) {
                out_idx[i] = -1;
                out_scores[i] = -std::numeric_limits<float>::infinity();
            }
            return;
        }
        const int32_t D = idx->eff_dim_safe();
        const int32_t T = std::max<int32_t>(1, std::min<int32_t>(std::min<int32_t>(n_threads, 16), B));
        dot_sph::ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t b0 = static_cast<int32_t>((static_cast<int64_t>(B) * t) / T);
            int32_t b1 = static_cast<int32_t>((static_cast<int64_t>(B) * (t + 1)) / T);
            dot_sph::VisitedTagTable vis;
            for (int32_t b = b0; b < b1; ++b) {
                idx->search_prerotated_one(
                    Q_rot + static_cast<size_t>(b) * D,
                    Q_raw ? (Q_raw + static_cast<size_t>(b) * D) : nullptr,
                    bq_arr ? bq_arr[b] : 0.0f,
                    rq_arr ? rq_arr[b] : 1.0f,
                    ef_search, top_k, rerank_k, vis,
                    out_idx + static_cast<size_t>(b) * top_k,
                    out_scores + static_cast<size_t>(b) * top_k
                );
            }
        });
    } catch (...) {}
}

DOT_SPH_API int32_t sph_hnsw_save(const void* handle, const char* path) {
    try {
        if (!handle) return -1;
        return static_cast<int32_t>(static_cast<const dot_sph::HnswIndex*>(handle)->save(path));
    } catch (...) { return -1; }
}

DOT_SPH_API void* sph_hnsw_load(const char* path, int32_t* out_err) {
    try {
        if (out_err) *out_err = -1;
        if (!path) return nullptr;
        auto* idx = new dot_sph::HnswIndex();
        dot_sph::Status st = idx->load(path);
        if (out_err) *out_err = static_cast<int32_t>(st);
        if (st != dot_sph::Status::kOk) { delete idx; return nullptr; }
        return idx;
    } catch (...) {
        if (out_err) *out_err = -1;
        return nullptr;
    }
}

} // extern "C"
