/* include/dot_sph/c_api.h
 * =============================================================================
 * Pure C99 Public ABI for DOT Spherical VecDB Engine (`v2.4.0 / SVDB3`).
 * Zero C++ types — directly usable from C99, C++, Python (`ctypes`), Rust, Go.
 *
 * License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
 * No patent license is granted for commercial use.
 * Patent Pending: Russian Patent Application No. 2026138011 (priority 06.12.2026).
 * =============================================================================
 */
#ifndef DOT_SPH_C_API_H_
#define DOT_SPH_C_API_H_

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
  #if defined(DOT_SPH_BUILDING_DLL)
    #define DOT_SPH_API __declspec(dllexport)
  #else
    #define DOT_SPH_API __declspec(dllimport)
  #endif
#else
  #define DOT_SPH_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Explicit status codes (never swallows OOM or I/O errors!) */
typedef enum dot_sph_status_e {
    DOT_SPH_OK              =  0,
    DOT_SPH_ERR_INVALID_ARG = -1,
    DOT_SPH_ERR_CHECKSUM    = -2,
    DOT_SPH_ERR_CORRUPT     = -3,
    DOT_SPH_ERR_OUT_OF_MEM  = -4,
    DOT_SPH_ERR_IO          = -5,
    DOT_SPH_ERR_NOT_TRAINED = -6,
    DOT_SPH_ERR_READ_ONLY   = -7,
    DOT_SPH_ERR_INTERNAL    = -8
} dot_sph_status_t;

/* Distance / similarity metrics */
typedef enum dot_sph_metric_e {
    DOT_SPH_METRIC_COSINE = 0,
    DOT_SPH_METRIC_MIPS   = 1
} dot_sph_metric_t;

/* Rademacher sign modes for Paley Type-II orthogonal rotation */
typedef enum dot_sph_sign_mode_e {
    DOT_SPH_SIGN_NONE       = 0,
    DOT_SPH_SIGN_SPLITMIX64 = 1,
    DOT_SPH_SIGN_CUSTOM     = 2
} dot_sph_sign_mode_t;

/* Bitmask feature flags */
enum dot_sph_flags_e {
    DOT_SPH_FLAG_USE_APL      = 1u << 0,
    DOT_SPH_FLAG_HAS_1BIT     = 1u << 1,
    DOT_SPH_FLAG_HAS_E8       = 1u << 2,
    DOT_SPH_FLAG_HAS_FP16     = 1u << 3,
    DOT_SPH_FLAG_MIPS         = 1u << 4,
    DOT_SPH_FLAG_LOCAL_APL    = 1u << 5,
    DOT_SPH_FLAG_CUSTOM_SIGNS = 1u << 6
};

/* Opaque engine handles */
typedef struct dot_sph_paley_s* dot_sph_paley_t;
typedef struct dot_sph_flat_s*  dot_sph_flat_t;
typedef struct dot_sph_ivf_s*   dot_sph_ivf_t;
typedef struct dot_sph_hnsw_s*  dot_sph_hnsw_t;

/* Global diagnostics */
DOT_SPH_API const char* dot_sph_version(void);
DOT_SPH_API const char* dot_sph_backend_name(void);
DOT_SPH_API const char* dot_sph_last_error(void);

/* 1. Native C++17 Paley Type-II Transform Plan */
DOT_SPH_API dot_sph_status_t dot_sph_paley_create(
    int32_t raw_dim, uint32_t seed, uint32_t sign_mode, dot_sph_paley_t* out_handle);
DOT_SPH_API void dot_sph_paley_destroy(dot_sph_paley_t handle);
DOT_SPH_API int32_t dot_sph_paley_eff_dim(const dot_sph_paley_t handle);
DOT_SPH_API dot_sph_status_t dot_sph_paley_set_custom_signs(
    dot_sph_paley_t handle, const float* sign_flip, const float* seam_signs);
DOT_SPH_API dot_sph_status_t dot_sph_paley_transform_batch(
    const dot_sph_paley_t handle, const float* x_raw, int32_t n_vecs, float* y_rot, int32_t n_threads);
DOT_SPH_API dot_sph_status_t dot_sph_paley_inverse_one(
    const dot_sph_paley_t handle, const float* y_rot, float* x_out);

/* 2. Flat & 1b->4b->E8/FP16 Cascade Engine (`SVDB3FLT`) */
DOT_SPH_API dot_sph_status_t dot_sph_flat_create(
    int32_t raw_dim, uint32_t metric, uint32_t flags, uint32_t seed, uint32_t sign_mode,
    dot_sph_flat_t* out_handle);
DOT_SPH_API void dot_sph_flat_destroy(dot_sph_flat_t handle);
DOT_SPH_API dot_sph_status_t dot_sph_flat_set_custom_signs(
    dot_sph_flat_t handle, const float* sign_flip, const float* seam_signs);
DOT_SPH_API dot_sph_status_t dot_sph_flat_add(
    dot_sph_flat_t handle, const float* x_raw, const int64_t* ids, int32_t n_vecs, int32_t n_threads);
DOT_SPH_API dot_sph_status_t dot_sph_flat_remove_ids(
    dot_sph_flat_t handle, const int64_t* ids, int32_t n_ids, int32_t* out_removed);
DOT_SPH_API dot_sph_status_t dot_sph_flat_search(
    const dot_sph_flat_t handle, const float* q_raw, int32_t n_queries, int32_t top_k,
    int32_t cascade_1bit_m, int32_t rerank_k,
    const uint64_t* allow_bits, size_t allow_words, int32_t n_threads,
    int64_t* out_ids, float* out_scores);
DOT_SPH_API dot_sph_status_t dot_sph_flat_save(const dot_sph_flat_t handle, const char* path);
DOT_SPH_API dot_sph_status_t dot_sph_flat_load(const char* path, dot_sph_flat_t* out_handle);
DOT_SPH_API dot_sph_status_t dot_sph_flat_view_mmap(
    const char* path, int32_t verify_crc, dot_sph_flat_t* out_handle);
DOT_SPH_API int32_t  dot_sph_flat_ntotal(const dot_sph_flat_t handle);
DOT_SPH_API int32_t  dot_sph_flat_raw_dim(const dot_sph_flat_t handle);
DOT_SPH_API int32_t  dot_sph_flat_eff_dim(const dot_sph_flat_t handle);
DOT_SPH_API uint32_t dot_sph_flat_flags(const dot_sph_flat_t handle);
DOT_SPH_API uint32_t dot_sph_flat_seed(const dot_sph_flat_t handle);
DOT_SPH_API uint32_t dot_sph_flat_sign_mode(const dot_sph_flat_t handle);
DOT_SPH_API uint64_t dot_sph_flat_ram_bytes(const dot_sph_flat_t handle);
DOT_SPH_API int32_t  dot_sph_flat_is_readonly(const dot_sph_flat_t handle);
DOT_SPH_API int32_t  dot_sph_flat_has_ext_ids(const dot_sph_flat_t handle);
/* Zero-copy pointers into immutable `is_readonly` (mmap) Flat indices.
 * Returns `DOT_SPH_ERR_INVALID_ARG` on mutable RAM indices to prevent UAF under
 * concurrent `add`; for mutable indices, ALWAYS use `dot_sph_flat_copy_raw_buffers()`.
 * Returned pointers remain valid until `dot_sph_flat_destroy(handle)` (no in-place reload
 * exists in the C99 ABI; in C++ do not call `load()`/`view_mmap()` concurrently on the handle). */
DOT_SPH_API dot_sph_status_t dot_sph_flat_raw_buffers(
    const dot_sph_flat_t handle,
    const uint8_t** out_packed4,
    const uint16_t** out_alpha4,
    const uint16_t** out_beta_apl,
    const uint8_t** out_packed1,
    const uint16_t** out_alpha1);
/* Thread-safe atomic snapshot copy under a single ReadLock (0 UAF / 0 TOCTOU vs concurrent add). */
DOT_SPH_API dot_sph_status_t dot_sph_flat_copy_raw_buffers(
    const dot_sph_flat_t handle,
    uint8_t* out_packed4,
    uint16_t* out_alpha4,
    uint16_t* out_beta_apl,
    uint8_t* out_packed1,
    uint16_t* out_alpha1,
    int32_t max_n,
    int32_t* out_actual_n);
DOT_SPH_API dot_sph_status_t dot_sph_flat_search_1bit(
    const dot_sph_flat_t handle, const float* q_raw, int32_t top_k,
    const uint64_t* allow_bits, size_t allow_words, int32_t n_threads,
    int64_t* out_ids, float* out_scores);

/* 3. Spherical IVF + Local-APL + List-Major 2v x 4q Micro-GEMM Engine (`SVDB3IVF`) */
DOT_SPH_API dot_sph_status_t dot_sph_ivf_create(
    int32_t raw_dim, int32_t nlist, uint32_t metric, uint32_t flags,
    uint32_t seed, uint32_t sign_mode, dot_sph_ivf_t* out_handle);
DOT_SPH_API void dot_sph_ivf_destroy(dot_sph_ivf_t handle);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_set_custom_signs(
    dot_sph_ivf_t handle, const float* sign_flip, const float* seam_signs);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_set_auto_train_threshold(
    dot_sph_ivf_t handle, int32_t threshold);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_train(
    dot_sph_ivf_t handle, const float* x_raw, int32_t n_vecs, int32_t n_iters, int32_t n_threads);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_add(
    dot_sph_ivf_t handle, const float* x_raw, const int64_t* ids, int32_t n_vecs, int32_t n_threads);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_flush(dot_sph_ivf_t handle, int32_t n_threads);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_remove_ids(
    dot_sph_ivf_t handle, const int64_t* ids, int32_t n_ids, int32_t* out_removed);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_search(
    dot_sph_ivf_t handle, const float* q_raw, int32_t n_queries, int32_t top_k,
    int32_t nprobe, int32_t prefilter_1bit_m, int32_t rerank_k,
    const uint64_t* allow_bits, size_t allow_words, int32_t n_threads,
    int64_t* out_ids, float* out_scores);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_save(dot_sph_ivf_t handle, const char* path);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_load(const char* path, dot_sph_ivf_t* out_handle);
DOT_SPH_API dot_sph_status_t dot_sph_ivf_view_mmap(
    const char* path, int32_t verify_crc, dot_sph_ivf_t* out_handle);
DOT_SPH_API int32_t  dot_sph_ivf_ntotal(const dot_sph_ivf_t handle);
DOT_SPH_API int32_t  dot_sph_ivf_nlist(const dot_sph_ivf_t handle);
DOT_SPH_API int32_t  dot_sph_ivf_is_trained(const dot_sph_ivf_t handle);
DOT_SPH_API int32_t  dot_sph_ivf_raw_dim(const dot_sph_ivf_t handle);
DOT_SPH_API int32_t  dot_sph_ivf_eff_dim(const dot_sph_ivf_t handle);
DOT_SPH_API uint32_t dot_sph_ivf_flags(const dot_sph_ivf_t handle);
DOT_SPH_API uint32_t dot_sph_ivf_seed(const dot_sph_ivf_t handle);
DOT_SPH_API uint32_t dot_sph_ivf_sign_mode(const dot_sph_ivf_t handle);
DOT_SPH_API uint64_t dot_sph_ivf_ram_bytes(const dot_sph_ivf_t handle);
DOT_SPH_API int32_t  dot_sph_ivf_is_readonly(const dot_sph_ivf_t handle);
DOT_SPH_API int32_t  dot_sph_ivf_has_ext_ids(const dot_sph_ivf_t handle);

/* 4. Compressed-Domain 4-Bit HNSW Engine (`SVDB3HNS`) */
DOT_SPH_API dot_sph_status_t dot_sph_hnsw_create(
    int32_t raw_dim, int32_t m_deg, int32_t ef_construction,
    uint32_t metric, uint32_t flags, uint32_t seed, uint32_t sign_mode,
    dot_sph_hnsw_t* out_handle);
DOT_SPH_API void dot_sph_hnsw_destroy(dot_sph_hnsw_t handle);
DOT_SPH_API dot_sph_status_t dot_sph_hnsw_set_custom_signs(
    dot_sph_hnsw_t handle, const float* sign_flip, const float* seam_signs);
DOT_SPH_API dot_sph_status_t dot_sph_hnsw_add(
    dot_sph_hnsw_t handle, const float* x_raw, const int64_t* ids, int32_t n_vecs, int32_t n_threads);
DOT_SPH_API dot_sph_status_t dot_sph_hnsw_remove_ids(
    dot_sph_hnsw_t handle, const int64_t* ids, int32_t n_ids, int32_t* out_removed);
DOT_SPH_API dot_sph_status_t dot_sph_hnsw_search(
    const dot_sph_hnsw_t handle, const float* q_raw, int32_t n_queries, int32_t top_k,
    int32_t ef_search, int32_t rerank_k,
    const uint64_t* allow_bits, size_t allow_words, int32_t n_threads,
    int64_t* out_ids, float* out_scores);
DOT_SPH_API dot_sph_status_t dot_sph_hnsw_save(const dot_sph_hnsw_t handle, const char* path);
DOT_SPH_API dot_sph_status_t dot_sph_hnsw_load(const char* path, dot_sph_hnsw_t* out_handle);
DOT_SPH_API dot_sph_status_t dot_sph_hnsw_view_mmap(
    const char* path, int32_t verify_crc, dot_sph_hnsw_t* out_handle);
DOT_SPH_API int32_t  dot_sph_hnsw_ntotal(const dot_sph_hnsw_t handle);
DOT_SPH_API int32_t  dot_sph_hnsw_raw_dim(const dot_sph_hnsw_t handle);
DOT_SPH_API int32_t  dot_sph_hnsw_eff_dim(const dot_sph_hnsw_t handle);
DOT_SPH_API int32_t  dot_sph_hnsw_m(const dot_sph_hnsw_t handle);
DOT_SPH_API int32_t  dot_sph_hnsw_ef_construction(const dot_sph_hnsw_t handle);
DOT_SPH_API uint32_t dot_sph_hnsw_flags(const dot_sph_hnsw_t handle);
DOT_SPH_API uint32_t dot_sph_hnsw_seed(const dot_sph_hnsw_t handle);
DOT_SPH_API uint32_t dot_sph_hnsw_sign_mode(const dot_sph_hnsw_t handle);
DOT_SPH_API uint64_t dot_sph_hnsw_ram_bytes(const dot_sph_hnsw_t handle);
DOT_SPH_API int32_t  dot_sph_hnsw_is_readonly(const dot_sph_hnsw_t handle);
DOT_SPH_API int32_t  dot_sph_hnsw_has_ext_ids(const dot_sph_hnsw_t handle);
DOT_SPH_API int32_t  dot_sph_hnsw_reachable_layer0(const dot_sph_hnsw_t handle);

#ifdef __cplusplus
}
#endif

#endif /* DOT_SPH_C_API_H_ */
