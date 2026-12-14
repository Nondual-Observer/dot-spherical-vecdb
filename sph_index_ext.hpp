// sph_index_ext.hpp
// =============================================================================
// Pure C++17 Zero-Dependency Leaderboard Index Layer for DOT Spherical VecDB:
//   1. Bridge 09 (Theorem KD.3.2): Exact O(1) E_8-240 Spherical Lattice Codec
//      (1.00 bit/dim = 32x, zero-multiply L1-cache ADC lookup & 4+E8 residual)
//   2. SphIvfIndex  (IVF-Paley4): Multi-probe spherical IVF over 4-bit Paley-II
//      Zero-Unpack SIMD with APL Cone, 1-bit intra-list prefilter, optional
//      E8-240 / FP16 top-R rerank, streaming add(), and FNV-1a binary save/load.
//   3. SphHnswIndex (HNSW-Paley4, Patent RU 2026138011 Claim 9): Compact
//      multi-layer proximity graph built and searched 100% directly on packed
//      4-bit Paley-II codes via Zero-Unpack SIMD (`dot_sph4_i8`, 0 FP32 RAM!),
//      with optional E8-240 / FP16 top-R rerank, streaming add(), and FNV-1a save/load.
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <queue>
#include <random>
#include <string>
#include <vector>

namespace sph_ext {

// Portable IEEE-754 float32 -> binary16 (round-to-nearest-even)
inline uint16_t f32_to_fp16_bits(float f) {
#if defined(SPH_BACKEND_NEON)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t out;
    std::memcpy(&out, &h, sizeof(out));
    return out;
#elif defined(SPH_BACKEND_AVX2) && defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT));
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        int32_t shift = 14 - exp;
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rem_mask = half_bit - 1u;
        uint32_t q = mant >> shift;
        uint32_t rem = mant & (half_bit | rem_mask);
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    if (exp >= 31) {
        if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u); // quiet NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }
    uint32_t q = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        ++q;
        if (q == 0x0400u) {
            q = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | q);
#endif
}

// Clamped float32 -> binary16 for finite scales (guarantees finite [-65504, 65504], maps NaN -> 0)
inline uint16_t f32_to_fp16_bits_clamped(float f) {
    if (!std::isfinite(f)) return 0u;
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    return f32_to_fp16_bits(f);
}

// Stateless portable 64-bit SplitMix64 hash (cross-platform macOS/Linux/Windows & streaming-invariant)
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline double u01_from_u64(uint64_t h) {
    // Strictly in (1e-9, 1.0] for safe -std::log()
    const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
    return (u < 1e-9) ? 1e-9 : u;
}

inline float dot_fp16_f32(const uint16_t* __restrict__ hvec, const float* __restrict__ q, int dim) {
#if defined(SPH_BACKEND_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int j = 0;
    for (; j + 8 <= dim; j += 8) {
        float16x8_t hv = vreinterpretq_f16_u16(vld1q_u16(hvec + j));
        float32x4_t lo = vcvt_f32_f16(vget_low_f16(hv));
        float32x4_t hi = vcvt_f32_f16(vget_high_f16(hv));
        s0 = vfmaq_f32(s0, lo, vld1q_f32(q + j));
        s1 = vfmaq_f32(s1, hi, vld1q_f32(q + j + 4));
    }
    float res = vaddvq_f32(vaddq_f32(s0, s1));
    for (; j < dim; ++j) res += fp16_bits_to_f32(hvec[j]) * q[j];
    return res;
#elif defined(SPH_BACKEND_AVX2) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= dim; j += 8) {
        __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hvec + j));
        __m256 fv = _mm256_cvtph_ps(hv);
        __m256 qv = _mm256_loadu_ps(q + j);
  #if defined(__FMA__)
        s0 = _mm256_fmadd_ps(fv, qv, s0);
  #else
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(fv, qv));
  #endif
    }
    __m128 lo = _mm256_castps256_ps128(s0);
    __m128 hi = _mm256_extractf128_ps(s0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float res = _mm_cvtss_f32(s);
    for (; j < dim; ++j) res += fp16_bits_to_f32(hvec[j]) * q[j];
    return res;
#else
    float res = 0.0f;
    for (int j = 0; j < dim; ++j) res += fp16_bits_to_f32(hvec[j]) * q[j];
    return res;
#endif
}

// -----------------------------------------------------------------------------
// 1. Bridge 09 (Theorem KD.3.2): Exact E_8 Lattice 240 Unit Roots Codec
// -----------------------------------------------------------------------------
struct E8Tables {
    float roots[240][8];
    int16_t pair_base[8][8];

    E8Tables() {
        std::memset(roots, 0, sizeof(roots));
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j) pair_base[i][j] = -1;
        const float inv_s2 = 0.7071067811865475244f;
        const float inv_s8 = 0.3535533905932737622f;
        int idx = 0;
        for (int i = 0; i < 7; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                pair_base[i][j] = static_cast<int16_t>(idx);
                for (int sb = 0; sb < 4; ++sb) {
                    roots[idx][i] = ((sb & 2) == 0) ? inv_s2 : -inv_s2;
                    roots[idx][j] = ((sb & 1) == 0) ? inv_s2 : -inv_s2;
                    ++idx;
                }
            }
        }
        for (int m = 0; m < 128; ++m) {
            int neg_cnt = 0;
            for (int b = 0; b < 7; ++b) {
                bool is_neg = ((m >> b) & 1) != 0;
                neg_cnt += is_neg ? 1 : 0;
                roots[idx][b] = is_neg ? -inv_s8 : inv_s8;
            }
            roots[idx][7] = ((neg_cnt & 1) != 0) ? -inv_s8 : inv_s8;
            ++idx;
        }
    }

    static const E8Tables& instance() {
        static const E8Tables tbl;
        return tbl;
    }
};

inline uint8_t e8_nearest_root_8d(const float* __restrict__ v, float& out_dot) {
    int best1_i = 0, best2_i = 1, min_i = 0;
    float best1_a = -1.0f, best2_a = -1.0f;
    float min_a = std::numeric_limits<float>::infinity();
    float sum_abs = 0.0f;
    uint32_t neg_mask = 0;
    float vf[8];
    for (int k = 0; k < 8; ++k) {
        float val = std::isfinite(v[k]) ? v[k] : 0.0f;
        vf[k] = val;
        float a = std::fabs(val);
        sum_abs += a;
        if (val < 0.0f) neg_mask |= (1u << k);
        if (a < min_a) { min_a = a; min_i = k; }
        if (a > best1_a) {
            best2_a = best1_a; best2_i = best1_i;
            best1_a = a;       best1_i = k;
        } else if (a > best2_a) {
            best2_a = a;       best2_i = k;
        }
    }
    const float dot_d8 = (best1_a + best2_a) * 0.7071067811865475244f;
    const bool odd_neg = (popcount_u8(static_cast<uint8_t>(neg_mask)) & 1) != 0;
    const float dot_half = (odd_neg ? (sum_abs - 2.0f * min_a) : sum_abs) * 0.3535533905932737622f;
    if (dot_d8 >= dot_half) {
        int i_lo = std::min(best1_i, best2_i);
        int i_hi = std::max(best1_i, best2_i);
        int si_neg = (vf[i_lo] < 0.0f) ? 2 : 0;
        int sj_neg = (vf[i_hi] < 0.0f) ? 1 : 0;
        out_dot = dot_d8;
        return static_cast<uint8_t>(E8Tables::instance().pair_base[i_lo][i_hi] + si_neg + sj_neg);
    }
    uint32_t even_mask = odd_neg ? (neg_mask ^ (1u << min_i)) : neg_mask;
    out_dot = dot_half;
    return static_cast<uint8_t>(112u + (even_mask & 0x7Fu));
}

inline void e8_encode_batch(
    const float* residuals, // [N, D]
    int32_t N,
    int32_t D,
    const float* r_eff,     // [N] scale multiplier (r_perp * (mips ? norm : 1))
    uint8_t* out_codes,     // [N, D/8]
    uint16_t* out_alpha,    // [N]
    int32_t n_threads
) {
    if (!residuals || !r_eff || !out_codes || !out_alpha || N <= 0 || D <= 0 || (D & 7) != 0) return;
    const int32_t n_blk = D >> 3;
    int32_t T = (n_threads <= 1 || N < 512) ? 1 : std::min<int32_t>(n_threads, 16);
    SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
        int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
        int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
        for (int32_t i = i0; i < i1; ++i) {
            const float* row = residuals + static_cast<size_t>(i) * D;
            uint8_t* dst = out_codes + static_cast<size_t>(i) * n_blk;
            float sum_dot = 0.0f;
            for (int32_t b = 0; b < n_blk; ++b) {
                float dv = 0.0f;
                dst[b] = e8_nearest_root_8d(row + (b << 3), dv);
                sum_dot += dv;
            }
            float a = (sum_dot / static_cast<float>(n_blk)) * r_eff[i];
            out_alpha[i] = f32_to_fp16_bits_clamped(a);
        }
    });
}

inline void e8_build_adc_lut(const float* __restrict__ q_rot, int32_t D, float* __restrict__ adc_lut) {
    // adc_lut shape: [n_blk, 240]
    const int32_t n_blk = D >> 3;
    const auto& roots = E8Tables::instance().roots;
    const float inv_s2 = 0.7071067811865475244f;
    for (int32_t b = 0; b < n_blk; ++b) {
        const float* qb = q_rot + (b << 3);
        float* dst = adc_lut + static_cast<size_t>(b) * 240;
        // D_8 roots (0..111): only 2 non-zeros per root!
        int idx = 0;
        for (int i = 0; i < 7; ++i) {
            float qi = qb[i] * inv_s2;
            for (int j = i + 1; j < 8; ++j) {
                float qj = qb[j] * inv_s2;
                dst[idx + 0] =  qi + qj;
                dst[idx + 1] =  qi - qj;
                dst[idx + 2] = -qi + qj;
                dst[idx + 3] = -qi - qj;
                idx += 4;
            }
        }
        // Half-integer roots (112..239)
        for (int c = 112; c < 240; ++c) {
            const float* r = roots[c];
            dst[c] = qb[0]*r[0] + qb[1]*r[1] + qb[2]*r[2] + qb[3]*r[3]
                   + qb[4]*r[4] + qb[5]*r[5] + qb[6]*r[6] + qb[7]*r[7];
        }
    }
}

inline float e8_dot_adc(const uint8_t* __restrict__ codes, const float* __restrict__ adc_lut, int32_t n_blk) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int32_t b = 0;
    for (; b + 4 <= n_blk; b += 4) {
        s0 += adc_lut[static_cast<size_t>(b + 0) * 240 + codes[b + 0]];
        s1 += adc_lut[static_cast<size_t>(b + 1) * 240 + codes[b + 1]];
        s2 += adc_lut[static_cast<size_t>(b + 2) * 240 + codes[b + 2]];
        s3 += adc_lut[static_cast<size_t>(b + 3) * 240 + codes[b + 3]];
    }
    for (; b < n_blk; ++b) {
        s0 += adc_lut[static_cast<size_t>(b) * 240 + codes[b]];
    }
    return (s0 + s1) + (s2 + s3);
}

// -----------------------------------------------------------------------------
// 2. Checksummed Binary File I/O Helpers (FNV-1a 64-bit)
// -----------------------------------------------------------------------------
struct Fnv1aWriter {
    std::FILE* fp = nullptr;
    uint64_t hash = 14695981039346656037ULL;

    bool write_bytes(const void* ptr, size_t n) {
        if (n == 0) return true;
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            hash ^= static_cast<uint64_t>(p[i]);
            hash *= 1099511628211ULL;
        }
        return std::fwrite(ptr, 1, n, fp) == n;
    }

    template <typename T>
    bool write_pod(const T& val) {
        return write_bytes(&val, sizeof(T));
    }

    template <typename T>
    bool write_vec(const std::vector<T>& v) {
        uint64_t sz = static_cast<uint64_t>(v.size());
        if (!write_pod(sz)) return false;
        return sz == 0 || write_bytes(v.data(), sz * sizeof(T));
    }
};

struct Fnv1aReader {
    std::FILE* fp = nullptr;
    uint64_t remaining = 0; // bounded strictly by physical file size - trailing 8-byte CRC
    uint64_t hash = 14695981039346656037ULL;

    bool read_bytes(void* ptr, size_t n) {
        if (n == 0) return true;
        if (static_cast<uint64_t>(n) > remaining) return false;
        if (std::fread(ptr, 1, n, fp) != n) return false;
        remaining -= static_cast<uint64_t>(n);
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            hash ^= static_cast<uint64_t>(p[i]);
            hash *= 1099511628211ULL;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T& val) {
        return read_bytes(&val, sizeof(T));
    }

    template <typename T>
    bool read_vec(std::vector<T>& v, uint64_t max_elems = (1ULL << 34)) {
        uint64_t sz = 0;
        if (!read_pod(sz) || sz > max_elems) return false;
        if (sizeof(T) > 0 && sz > remaining / sizeof(T)) return false;
        v.resize(static_cast<size_t>(sz));
        return sz == 0 || read_bytes(v.data(), static_cast<size_t>(sz) * sizeof(T));
    }
};

inline bool get_payload_size(std::FILE* fp, uint64_t& out_payload_bytes) {
    if (std::fseek(fp, 0, SEEK_END) != 0) return false;
    long sz = std::ftell(fp);
    if (sz < 8) return false;
    if (std::fseek(fp, 0, SEEK_SET) != 0) return false;
    out_payload_bytes = static_cast<uint64_t>(sz - 8);
    return true;
}

inline int finalize_atomic_file(std::FILE* fp, const std::string& tmp_path, const char* final_path, bool ok) {
    if (ok && std::fflush(fp) != 0) ok = false;
    if (std::fclose(fp) != 0) ok = false;
    if (!ok) {
        std::remove(tmp_path.c_str());
        return -1;
    }
#if defined(_WIN32)
    std::remove(final_path);
#endif
    if (std::rename(tmp_path.c_str(), final_path) != 0) {
        std::remove(tmp_path.c_str());
        return -1;
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 3. SphIvfIndex: Pure C++17 Multi-Probe Spherical IVF over 4-bit Paley-II
// -----------------------------------------------------------------------------
struct IvfList {
    std::vector<int32_t> ids;
    std::vector<uint8_t> packed4;   // [len * (D/2)]
    std::vector<uint16_t> alpha4;   // [len]
    std::vector<uint16_t> beta_apl; // [len] (if use_apl)
    std::vector<uint8_t> packed1;   // [len * (D/8)] (if has_1bit)
    std::vector<uint16_t> alpha1;   // [len] (if has_1bit)
};

class SphIvfIndex {
public:
    int32_t dim = 0;
    int32_t nlist = 0;
    int32_t ntotal = 0;
    uint32_t flags = 0; // bit0=use_apl, bit1=has_1bit, bit2=has_e8, bit3=has_fp16, bit4=mips
    std::vector<float> centroids_rot; // [nlist * dim] unit vectors in Paley-II rotated domain
    std::vector<IvfList> lists;
    // Flat auxiliary top-R rerank stores indexed by global vector ID [0..ntotal-1]
    std::vector<uint8_t> e8_res_all;    // [ntotal * (D/8)] if bit2
    std::vector<uint16_t> alpha_e8_all; // [ntotal] if bit2
    std::vector<uint16_t> fp16_all;     // [ntotal * D] raw FP16 if bit3

    SphIvfIndex(int32_t d, int32_t nl, uint32_t fl)
        : dim(d), nlist(nl), ntotal(0), flags(fl), lists(static_cast<size_t>(std::max<int32_t>(1, nl))) {}

    bool use_apl() const { return (flags & 1u) != 0; }
    bool has_1bit() const { return (flags & 2u) != 0; }
    bool has_e8() const { return (flags & 4u) != 0; }
    bool has_fp16() const { return (flags & 8u) != 0; }

    uint64_t ram_bytes() const {
        uint64_t total = centroids_rot.size() * sizeof(float)
                       + e8_res_all.size() * sizeof(uint8_t)
                       + alpha_e8_all.size() * sizeof(uint16_t)
                       + fp16_all.size() * sizeof(uint16_t);
        for (const auto& L : lists) {
            total += L.ids.size() * sizeof(int32_t)
                   + L.packed4.size() * sizeof(uint8_t)
                   + L.alpha4.size() * sizeof(uint16_t)
                   + L.beta_apl.size() * sizeof(uint16_t)
                   + L.packed1.size() * sizeof(uint8_t)
                   + L.alpha1.size() * sizeof(uint16_t);
        }
        return total;
    }

    // Train spherical k-means directly on Paley-II rotated unit vectors [n_train, dim]
    void train(const float* train_rot, int32_t n_train, int32_t n_iters, uint32_t seed, int32_t n_threads) {
        if (!train_rot || n_train <= 0 || dim <= 0 || nlist <= 0) return;
        const int32_t C = std::min(nlist, n_train);
        nlist = C;
        ntotal = 0;
        e8_res_all.clear();
        alpha_e8_all.clear();
        fp16_all.clear();
        lists.assign(static_cast<size_t>(C), IvfList{});
        centroids_rot.resize(static_cast<size_t>(C) * dim);

        // Stratified random permutation initialization (portable SplitMix64, zero duplicates)
        std::vector<int32_t> perm(static_cast<size_t>(n_train));
        for (int32_t i = 0; i < n_train; ++i) perm[static_cast<size_t>(i)] = i;
        uint64_t rng_state = static_cast<uint64_t>(seed) ^ 0xA0761D6478BD642FULL;
        for (int32_t i = 0; i < C; ++i) {
            rng_state = splitmix64(rng_state);
            int32_t span = n_train - i;
            int32_t j_pick = i + static_cast<int32_t>(rng_state % static_cast<uint64_t>(span));
            std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j_pick)]);
            const float* src = train_rot + static_cast<size_t>(perm[static_cast<size_t>(i)]) * dim;
            float* dst = centroids_rot.data() + static_cast<size_t>(i) * dim;
            float n2 = dot_fp32(src, src, dim);
            float inv = (std::isfinite(n2) && n2 > 1e-20f) ? (1.0f / std::sqrt(n2)) : 0.0f;
            for (int32_t j = 0; j < dim; ++j) dst[j] = src[j] * inv;
        }

        const int32_t T = (n_threads <= 1 || n_train < 1024) ? 1 : std::min<int32_t>(n_threads, 16);
        std::vector<int32_t> assign(static_cast<size_t>(n_train), 0);
        std::vector<std::vector<float>> sum_t(static_cast<size_t>(T), std::vector<float>(static_cast<size_t>(C) * dim));
        std::vector<std::vector<int32_t>> cnt_t(static_cast<size_t>(T), std::vector<int32_t>(static_cast<size_t>(C)));

        for (int32_t it = 0; it < std::max<int32_t>(1, n_iters); ++it) {
            SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
                std::fill(sum_t[t].begin(), sum_t[t].end(), 0.0f);
                std::fill(cnt_t[t].begin(), cnt_t[t].end(), 0);
                int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(n_train) * t) / T);
                int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(n_train) * (t + 1)) / T);
                for (int32_t i = i0; i < i1; ++i) {
                    const float* x = train_rot + static_cast<size_t>(i) * dim;
                    int32_t best_c = 0;
                    float best_s = -std::numeric_limits<float>::infinity();
                    for (int32_t c = 0; c < C; ++c) {
                        float s = dot_fp32(x, centroids_rot.data() + static_cast<size_t>(c) * dim, dim);
                        if (std::isfinite(s) && s > best_s) { best_s = s; best_c = c; }
                    }
                    assign[static_cast<size_t>(i)] = best_c;
                    cnt_t[t][static_cast<size_t>(best_c)] += 1;
                    float* acc = sum_t[t].data() + static_cast<size_t>(best_c) * dim;
                    for (int32_t j = 0; j < dim; ++j) acc[j] += x[j];
                }
            });

            for (int32_t c = 0; c < C; ++c) {
                int32_t total_cnt = 0;
                float* dst = centroids_rot.data() + static_cast<size_t>(c) * dim;
                std::fill(dst, dst + dim, 0.0f);
                for (int32_t t = 0; t < T; ++t) {
                    total_cnt += cnt_t[t][static_cast<size_t>(c)];
                    const float* src = sum_t[t].data() + static_cast<size_t>(c) * dim;
                    for (int32_t j = 0; j < dim; ++j) dst[j] += src[j];
                }
                if (total_cnt > 0) {
                    float n2 = dot_fp32(dst, dst, dim);
                    float inv = (std::isfinite(n2) && n2 > 1e-20f) ? (1.0f / std::sqrt(n2)) : 0.0f;
                    for (int32_t j = 0; j < dim; ++j) dst[j] *= inv;
                } else {
                    // Re-seed empty cluster deterministically (overflow-safe size_t arithmetic)
                    size_t pick = (static_cast<size_t>(c) * 7919ULL + static_cast<size_t>(it)) % static_cast<size_t>(n_train);
                    const float* src = train_rot + pick * static_cast<size_t>(dim);
                    float n2 = dot_fp32(src, src, dim);
                    float inv = (std::isfinite(n2) && n2 > 1e-20f) ? (1.0f / std::sqrt(n2)) : 0.0f;
                    for (int32_t j = 0; j < dim; ++j) dst[j] = src[j] * inv;
                }
            }
        }
    }

    // Add pre-encoded batch of N vectors (atomic pointer validation before any mutation)
    void add_batch(
        const float* y_rot,         // [N, dim] rotated transverse/unit vectors for routing
        const uint8_t* packed4,     // [N, dim/2]
        const uint16_t* alpha4,     // [N]
        const uint16_t* beta_apl,   // [N] or nullptr
        const uint8_t* packed1,     // [N, dim/8] or nullptr
        const uint16_t* alpha1,     // [N] or nullptr
        const uint8_t* e8_res,      // [N, dim/8] or nullptr
        const uint16_t* alpha_e8,   // [N] or nullptr
        const uint16_t* raw_fp16,   // [N, dim] or nullptr
        int32_t N,
        int32_t n_threads
    ) {
        if (!y_rot || !packed4 || !alpha4 || N <= 0 || centroids_rot.empty()) return;
        if (ntotal > INT32_MAX - N) return;
        if (use_apl() && !beta_apl) return;
        if (has_1bit() && (!packed1 || !alpha1)) return;
        if (has_e8() && (!e8_res || !alpha_e8)) return;
        if (has_fp16() && !raw_fp16) return;
        const int32_t half = dim >> 1;
        const int32_t nb1 = dim >> 3;
        const int32_t C = nlist;
        std::vector<int32_t> assign(static_cast<size_t>(N), 0);

        int32_t T = (n_threads <= 1 || N < 512) ? 1 : std::min<int32_t>(n_threads, 16);
        SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            for (int32_t i = i0; i < i1; ++i) {
                const float* y = y_rot + static_cast<size_t>(i) * dim;
                int32_t best_c = 0;
                float best_s = -std::numeric_limits<float>::infinity();
                for (int32_t c = 0; c < C; ++c) {
                    float s = dot_fp32(y, centroids_rot.data() + static_cast<size_t>(c) * dim, dim);
                    if (std::isfinite(s) && s > best_s) { best_s = s; best_c = c; }
                }
                assign[static_cast<size_t>(i)] = best_c;
            }
        });

        const int32_t base_id = ntotal;
        if (has_e8()) {
            e8_res_all.insert(e8_res_all.end(), e8_res, e8_res + static_cast<size_t>(N) * nb1);
            alpha_e8_all.insert(alpha_e8_all.end(), alpha_e8, alpha_e8 + N);
        }
        if (has_fp16()) {
            fp16_all.insert(fp16_all.end(), raw_fp16, raw_fp16 + static_cast<size_t>(N) * dim);
        }

        // Deterministic sequential append preserves exact bitwise order under streaming!
        for (int32_t i = 0; i < N; ++i) {
            IvfList& L = lists[static_cast<size_t>(assign[static_cast<size_t>(i)])];
            L.ids.push_back(base_id + i);
            const uint8_t* p4 = packed4 + static_cast<size_t>(i) * half;
            L.packed4.insert(L.packed4.end(), p4, p4 + half);
            L.alpha4.push_back(alpha4[i]);
            if (use_apl()) {
                L.beta_apl.push_back(beta_apl[i]);
            }
            if (has_1bit()) {
                const uint8_t* p1 = packed1 + static_cast<size_t>(i) * nb1;
                L.packed1.insert(L.packed1.end(), p1, p1 + nb1);
                L.alpha1.push_back(alpha1[i]);
            }
        }
        ntotal += N;
    }

    void search_one(
        const float* q_rot,       // [dim] Paley-II rotated transverse/unit query
        const uint8_t* q_packed1, // [dim/8] packed 1-bit query signs (optional)
        const float* q_raw,       // [dim] raw normalized/unnormalized query (for FP16 rerank)
        float bq_f32,
        float rq_perp,
        int32_t nprobe,
        int32_t top_k,
        int32_t prefilter_1bit_m, // >0 activates 1-bit intra-list prefilter
        int32_t rerank_k,         // >top_k activates E8-240 or FP16 top-R rerank
        int32_t n_threads,
        int32_t* out_idx,
        float* out_scores
    ) const {
        if (!q_rot || !out_idx || !out_scores || ntotal <= 0 || nlist <= 0 || top_k <= 0 || centroids_rot.empty()) return;
        if (!std::isfinite(bq_f32)) bq_f32 = 0.0f;
        if (!std::isfinite(rq_perp)) rq_perp = 1.0f;
        const int32_t k_eff = std::min(top_k, ntotal);
        const int32_t probe_eff = std::max<int32_t>(1, std::min(nprobe, nlist));
        const bool do_rerank = (rerank_k > 0) && (has_fp16() || has_e8());
        const int32_t pool_k = do_rerank ? std::min(std::max(rerank_k, k_eff), ntotal) : k_eff;
        const int32_t half = dim >> 1;
        const int32_t nb1 = dim >> 3;

        // 1. Score all centroids & pick top `probe_eff` (NaN-safe strict weak ordering)
        std::vector<ScoreIdx> c_scores(static_cast<size_t>(nlist));
        for (int32_t c = 0; c < nlist; ++c) {
            float s = dot_fp32(q_rot, centroids_rot.data() + static_cast<size_t>(c) * dim, dim);
            if (!std::isfinite(s)) s = -std::numeric_limits<float>::infinity();
            c_scores[static_cast<size_t>(c)] = ScoreIdx{s, c};
        }
        std::partial_sort(
            c_scores.begin(),
            c_scores.begin() + probe_eff,
            c_scores.end(),
            [](const ScoreIdx& a, const ScoreIdx& b) { return is_better_candidate(a, b); }
        );

        // 2. Prepare int8 split query once
        std::vector<int8_t> q_lo(static_cast<size_t>(half)), q_hi(static_cast<size_t>(half));
        float q_scale = 1.0f;
        prepare_query_i8_split(q_rot, dim, q_lo.data(), q_hi.data(), q_scale);
        const float global_scale = q_scale * kLutI8InvScale * rq_perp;
        const bool apl_on = use_apl();
        const bool use_p1 = (prefilter_1bit_m > 0 && has_1bit() && q_packed1 != nullptr);

        auto scan_one_list = [&](int32_t c, TopKQueue& pq) {
            const IvfList& L = lists[static_cast<size_t>(c)];
            const int32_t len = static_cast<int32_t>(L.ids.size());
            if (len == 0) return;

            if (use_p1 && len > prefilter_1bit_m) {
                TopKQueue p1q;
                const uint8_t* base1 = L.packed1.data();
                for (int32_t s = 0; s < len; ++s) {
                    int32_t ham = hamming_match_1bit(base1 + static_cast<size_t>(s) * nb1, q_packed1, nb1);
                    float sc1 = static_cast<float>(dim - 2 * ham) * fp16_bits_to_f32(L.alpha1[static_cast<size_t>(s)]) * rq_perp;
                    if (apl_on) sc1 += bq_f32 * fp16_bits_to_f32(L.beta_apl[static_cast<size_t>(s)]);
                    push_topk_safe(p1q, prefilter_1bit_m, sc1, s);
                }
                while (!p1q.empty()) {
                    int32_t s = p1q.top().second;
                    p1q.pop();
                    const uint8_t* row = L.packed4.data() + static_cast<size_t>(s) * half;
                    int32_t idot = dot_sph4_i8(row, q_lo.data(), q_hi.data(), half);
                    float sc = static_cast<float>(idot) * (fp16_bits_to_f32(L.alpha4[static_cast<size_t>(s)]) * global_scale);
                    if (apl_on) sc += bq_f32 * fp16_bits_to_f32(L.beta_apl[static_cast<size_t>(s)]);
                    push_topk_safe(pq, pool_k, sc, L.ids[static_cast<size_t>(s)]);
                }
                return;
            }

            const uint8_t* base4 = L.packed4.data();
            for (int32_t s = 0; s < len; ++s) {
                if (s + 2 < len) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(base4 + static_cast<size_t>(s + 2) * half, 0, 1);
#endif
                }
                const uint8_t* row = base4 + static_cast<size_t>(s) * half;
                int32_t idot = dot_sph4_i8(row, q_lo.data(), q_hi.data(), half);
                float sc = static_cast<float>(idot) * (fp16_bits_to_f32(L.alpha4[static_cast<size_t>(s)]) * global_scale);
                if (apl_on) sc += bq_f32 * fp16_bits_to_f32(L.beta_apl[static_cast<size_t>(s)]);
                push_topk_safe(pq, pool_k, sc, L.ids[static_cast<size_t>(s)]);
            }
        };

        TopKQueue merged;
        int32_t T = (n_threads <= 1 || probe_eff <= 2) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), probe_eff);
        if (T <= 1) {
            for (int32_t p = 0; p < probe_eff; ++p) {
                scan_one_list(c_scores[static_cast<size_t>(p)].second, merged);
            }
        } else {
            std::vector<std::vector<ScoreIdx>> locals(static_cast<size_t>(T));
            std::atomic<int32_t> next_p{0};
            SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
                TopKQueue lpq;
                while (true) {
                    int32_t p = next_p.fetch_add(1, std::memory_order_relaxed);
                    if (p >= probe_eff) break;
                    scan_one_list(c_scores[static_cast<size_t>(p)].second, lpq);
                }
                locals[static_cast<size_t>(t)].reserve(lpq.size());
                while (!lpq.empty()) {
                    locals[static_cast<size_t>(t)].push_back(lpq.top());
                    lpq.pop();
                }
            });
            for (int32_t t = 0; t < T; ++t) {
                for (const auto& item : locals[static_cast<size_t>(t)]) {
                    push_topk_safe(merged, pool_k, item.first, item.second);
                }
            }
        }

        // 3. Optional Top-R Rerank (FP16 exact dot OR Bridge 09 E8-240 residual!)
        if (do_rerank && !merged.empty()) {
            std::vector<ScoreIdx> cands;
            cands.reserve(merged.size());
            while (!merged.empty()) {
                cands.push_back(merged.top());
                merged.pop();
            }
            TopKQueue final_pq;
            if (has_fp16() && q_raw != nullptr && static_cast<int64_t>(fp16_all.size()) >= static_cast<int64_t>(ntotal) * dim) {
                for (const auto& c : cands) {
                    int32_t id = c.second;
                    float ex = dot_fp16_f32(fp16_all.data() + static_cast<size_t>(id) * dim, q_raw, dim);
                    push_topk_safe(final_pq, k_eff, ex, id);
                }
            } else if (has_e8() && static_cast<int64_t>(alpha_e8_all.size()) >= ntotal) {
                std::vector<float> adc(static_cast<size_t>(nb1) * 240);
                e8_build_adc_lut(q_rot, dim, adc.data());
                for (const auto& c : cands) {
                    int32_t id = c.second;
                    float e8_sc = e8_dot_adc(e8_res_all.data() + static_cast<size_t>(id) * nb1, adc.data(), nb1)
                                * fp16_bits_to_f32(alpha_e8_all[static_cast<size_t>(id)]) * rq_perp;
                    push_topk_safe(final_pq, k_eff, c.first + e8_sc, id);
                }
            } else {
                for (const auto& c : cands) push_topk_safe(final_pq, k_eff, c.first, c.second);
            }
            int32_t k = static_cast<int32_t>(final_pq.size());
            for (int32_t pos = k - 1; pos >= 0; --pos) {
                out_scores[pos] = final_pq.top().first;
                out_idx[pos] = final_pq.top().second;
                final_pq.pop();
            }
            // Pad trailing slots if scanned < k_eff
            for (int32_t pos = k; pos < k_eff; ++pos) {
                out_idx[pos] = -1;
                out_scores[pos] = -std::numeric_limits<float>::infinity();
            }
            return;
        }

        int32_t k = static_cast<int32_t>(merged.size());
        for (int32_t pos = k - 1; pos >= 0; --pos) {
            out_scores[pos] = merged.top().first;
            out_idx[pos] = merged.top().second;
            merged.pop();
        }
        for (int32_t pos = k; pos < k_eff; ++pos) {
            out_idx[pos] = -1;
            out_scores[pos] = -std::numeric_limits<float>::infinity();
        }
    }

    int save(const char* path) const {
        if (!path || path[0] == '\0') return -1;
        std::string tmp_path = std::string(path) + ".tmp";
        std::FILE* fp = std::fopen(tmp_path.c_str(), "wb");
        if (!fp) return -1;
        Fnv1aWriter w{fp};
        const char magic[8] = {'S','V','D','B','I','V','F','2'};
        const uint32_t endian = 0x01020304u;
        bool ok = w.write_bytes(magic, 8)
               && w.write_pod(endian)
               && w.write_pod(dim)
               && w.write_pod(nlist)
               && w.write_pod(ntotal)
               && w.write_pod(flags)
               && w.write_vec(centroids_rot)
               && w.write_vec(e8_res_all)
               && w.write_vec(alpha_e8_all)
               && w.write_vec(fp16_all);
        for (int32_t c = 0; ok && c < nlist; ++c) {
            const IvfList& L = lists[static_cast<size_t>(c)];
            ok = w.write_vec(L.ids)
              && w.write_vec(L.packed4)
              && w.write_vec(L.alpha4)
              && w.write_vec(L.beta_apl)
              && w.write_vec(L.packed1)
              && w.write_vec(L.alpha1);
        }
        uint64_t crc = w.hash;
        if (ok) ok = (std::fwrite(&crc, sizeof(crc), 1, fp) == 1);
        return finalize_atomic_file(fp, tmp_path, path, ok);
    }

    static SphIvfIndex* load(const char* path, int* out_err) {
        if (out_err) *out_err = -1;
        if (!path) return nullptr;
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return nullptr;
        uint64_t payload_bytes = 0;
        if (!get_payload_size(fp, payload_bytes)) {
            std::fclose(fp);
            return nullptr;
        }
        Fnv1aReader r{fp, payload_bytes};
        char magic[8] = {0};
        uint32_t endian = 0, fl = 0;
        int32_t d = 0, nl = 0, nt = 0;
        if (!r.read_bytes(magic, 8) || std::memcmp(magic, "SVDBIVF2", 8) != 0 ||
            !r.read_pod(endian) || endian != 0x01020304u ||
            !r.read_pod(d) || !r.read_pod(nl) || !r.read_pod(nt) || !r.read_pod(fl) ||
            d <= 0 || (d & 7) != 0 || nl <= 0 || nt < 0) {
            std::fclose(fp);
            return nullptr;
        }
        auto* idx = new SphIvfIndex(d, nl, fl);
        idx->ntotal = nt;
        bool ok = r.read_vec(idx->centroids_rot)
               && r.read_vec(idx->e8_res_all)
               && r.read_vec(idx->alpha_e8_all)
               && r.read_vec(idx->fp16_all);
        idx->lists.resize(static_cast<size_t>(nl));
        for (int32_t c = 0; ok && c < nl; ++c) {
            IvfList& L = idx->lists[static_cast<size_t>(c)];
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
            delete idx;
            return nullptr;
        }
        std::fclose(fp);
        if (stored_crc != expected_crc) {
            if (out_err) *out_err = -2; // Checksum mismatch!
            delete idx;
            return nullptr;
        }
        // Strict post-CRC structural invariant verification
        const size_t half = static_cast<size_t>(d >> 1);
        const size_t nb1 = static_cast<size_t>(d >> 3);
        const size_t nt_sz = static_cast<size_t>(nt);
        bool valid = true;
        if (!idx->centroids_rot.empty() && idx->centroids_rot.size() != static_cast<size_t>(nl) * static_cast<size_t>(d)) valid = false;
        if (nt > 0 && idx->centroids_rot.empty()) valid = false;
        if (idx->has_e8()) {
            if (idx->e8_res_all.size() != nt_sz * nb1 || idx->alpha_e8_all.size() != nt_sz) valid = false;
            for (size_t i = 0; valid && i < idx->e8_res_all.size(); ++i) {
                if (idx->e8_res_all[i] >= 240u) valid = false;
            }
        }
        if (idx->has_fp16() && idx->fp16_all.size() != nt_sz * static_cast<size_t>(d)) valid = false;
        size_t total_listed = 0;
        for (int32_t c = 0; valid && c < nl; ++c) {
            const IvfList& L = idx->lists[static_cast<size_t>(c)];
            const size_t len = L.ids.size();
            total_listed += len;
            if (L.packed4.size() != len * half || L.alpha4.size() != len) { valid = false; break; }
            if (idx->use_apl() && L.beta_apl.size() != len) { valid = false; break; }
            if (idx->has_1bit() && (L.packed1.size() != len * nb1 || L.alpha1.size() != len)) { valid = false; break; }
            for (size_t s = 0; s < len; ++s) {
                if (L.ids[s] < 0 || L.ids[s] >= nt) { valid = false; break; }
            }
        }
        if (total_listed != nt_sz) valid = false;
        if (!valid) {
            if (out_err) *out_err = -3; // Structural invariant violation!
            delete idx;
            return nullptr;
        }
        if (out_err) *out_err = 0;
        return idx;
    }
};

// -----------------------------------------------------------------------------
// 4. SphHnswIndex: Pure C++17 Zero-Unpack HNSW Directly Over 4-Bit Paley-II
//    (Patent RU 2026138011 Claim 9: ZERO FP32 vectors in RAM during build/search!)
// -----------------------------------------------------------------------------
struct VisitedTagTable {
    std::vector<uint32_t> tags;
    uint32_t cur = 1;

    void prepare(int32_t n) {
        if (static_cast<int32_t>(tags.size()) < n) {
            tags.resize(static_cast<size_t>(n), 0);
        }
        ++cur;
        if (cur == 0) {
            std::fill(tags.begin(), tags.end(), 0);
            cur = 1;
        }
    }
    bool is_visited(int32_t id) const { return tags[static_cast<size_t>(id)] == cur; }
    void mark(int32_t id) { tags[static_cast<size_t>(id)] = cur; }
};

class SphHnswIndex {
public:
    int32_t dim = 0;
    int32_t M = 12;
    int32_t M0 = 24;
    int32_t ef_construction = 128;
    int32_t ntotal = 0;
    int32_t capacity = 0;
    uint32_t flags = 0; // bit0=use_apl, bit2=has_e8, bit3=has_fp16, bit4=mips
    double mult_l = 1.0;

    int32_t enter_node = -1;
    int32_t max_level = -1;

    std::vector<uint8_t> packed4;       // [capacity * (dim/2)]
    std::vector<uint16_t> alpha4;       // [capacity]
    std::vector<uint16_t> beta_apl;     // [capacity] if use_apl
    std::vector<int32_t> node_levels;   // [capacity]
    std::vector<uint8_t> deg0;          // [capacity]
    std::vector<int32_t> adj0;          // [capacity * M0] flat cache-friendly level-0 links!
    // Upper levels (only ~1/(M-1) = 9% of nodes have level >= 1!)
    std::vector<std::vector<std::vector<int32_t>>> upper_adj; // [capacity][lvl-1]

    std::vector<uint8_t> e8_res_all;    // [capacity * (dim/8)] if has_e8
    std::vector<uint16_t> alpha_e8_all; // [capacity] if has_e8
    std::vector<uint16_t> fp16_all;     // [capacity * dim] if has_fp16

    mutable std::mutex entry_mtx_;
    mutable std::mutex upper_insert_mtx_;
    static constexpr size_t kLockStripes = 4096;
    mutable std::vector<std::mutex> node_locks_;

    SphHnswIndex(int32_t d, int32_t m_deg, int32_t efc, uint32_t fl)
        : dim(d),
          M(std::max<int32_t>(4, std::min<int32_t>(m_deg, 64))),
          M0(2 * std::max<int32_t>(4, std::min<int32_t>(m_deg, 64))),
          ef_construction(std::max<int32_t>(16, efc)),
          ntotal(0),
          capacity(0),
          flags(fl),
          mult_l(1.0 / std::log(static_cast<double>(std::max<int32_t>(4, m_deg)))),
          node_locks_(kLockStripes) {}

    bool use_apl() const { return (flags & 1u) != 0; }
    bool has_e8() const { return (flags & 4u) != 0; }
    bool has_fp16() const { return (flags & 8u) != 0; }

    uint64_t ram_bytes() const {
        uint64_t total = packed4.size() * sizeof(uint8_t)
                       + alpha4.size() * sizeof(uint16_t)
                       + beta_apl.size() * sizeof(uint16_t)
                       + node_levels.size() * sizeof(int32_t)
                       + deg0.size() * sizeof(uint8_t)
                       + adj0.size() * sizeof(int32_t)
                       + e8_res_all.size() * sizeof(uint8_t)
                       + alpha_e8_all.size() * sizeof(uint16_t)
                       + fp16_all.size() * sizeof(uint16_t);
        for (const auto& lvls : upper_adj) {
            for (const auto& nb : lvls) total += nb.size() * sizeof(int32_t);
        }
        return total;
    }

    void reserve_capacity(int32_t new_cap) {
        if (new_cap <= capacity) return;
        int32_t target = new_cap;
        if (capacity > 0) {
            int64_t grow = static_cast<int64_t>(capacity) + std::min<int64_t>(std::max<int64_t>(capacity / 2, 16), 65536);
            if (grow > INT32_MAX) grow = INT32_MAX;
            if (grow > target) target = static_cast<int32_t>(grow);
        }
        const size_t c = static_cast<size_t>(target);
        const int32_t half = dim >> 1;
        const int32_t nb1 = dim >> 3;
        packed4.resize(c * half);
        alpha4.resize(c);
        if (use_apl()) beta_apl.resize(c, 0);
        node_levels.resize(c, 0);
        deg0.resize(c, 0);
        adj0.resize(c * M0, -1);
        upper_adj.resize(c);
        if (has_e8()) {
            e8_res_all.resize(c * nb1, 0);
            alpha_e8_all.resize(c, 0);
        }
        if (has_fp16()) {
            fp16_all.resize(c * dim, 0);
        }
        capacity = target;
    }

    // Prepare a packed 4-bit database node `u` as an int8 query (ZERO FP32 needed!)
    inline void decode_node_as_query(
        int32_t u,
        int8_t* __restrict__ q_lo,
        int8_t* __restrict__ q_hi,
        float& out_gscale,
        float& out_bu
    ) const {
        const int32_t half = dim >> 1;
        const uint8_t* p = packed4.data() + static_cast<size_t>(u) * half;
        for (int32_t j = 0; j < half; ++j) {
            uint8_t b = p[j];
            q_lo[j] = kLloyd4LutI8[b & 0x0F];
            q_hi[j] = kLloyd4LutI8[b >> 4];
        }
        // Each q_lo/q_hi value is kLloyd4LutI8 = 46.0 * centroid, and target row is also 46.0 * centroid
        out_gscale = fp16_bits_to_f32(alpha4[static_cast<size_t>(u)]) * (kLutI8InvScale * kLutI8InvScale);
        out_bu = use_apl() ? fp16_bits_to_f32(beta_apl[static_cast<size_t>(u)]) : 0.0f;
    }

    inline float eval_sim_to_node(
        int32_t v,
        const int8_t* __restrict__ q_lo,
        const int8_t* __restrict__ q_hi,
        float gscale,
        float bq
    ) const {
        const int32_t half = dim >> 1;
        const uint8_t* row = packed4.data() + static_cast<size_t>(v) * half;
        int32_t idot = dot_sph4_i8(row, q_lo, q_hi, half);
        float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha4[static_cast<size_t>(v)]) * gscale);
        if (use_apl()) sc += bq * fp16_bits_to_f32(beta_apl[static_cast<size_t>(v)]);
        return sc;
    }

    inline float eval_pair_nodes_4bit(int32_t u, int32_t v, int8_t* tmp_lo, int8_t* tmp_hi) const {
        float gscale = 0.0f, bu = 0.0f;
        decode_node_as_query(u, tmp_lo, tmp_hi, gscale, bu);
        return eval_sim_to_node(v, tmp_lo, tmp_hi, gscale, bu);
    }

    // Greedy 1-NN descent on upper layer `lvl >= 1`
    int32_t greedy_step_layer(
        int32_t curr,
        float& curr_sim,
        int32_t lvl,
        const int8_t* q_lo,
        const int8_t* q_hi,
        float gscale,
        float bq,
        bool lock_nodes
    ) const {
        bool changed = true;
        int32_t nb_buf[64];
        while (changed) {
            changed = false;
            int32_t cnt = 0;
            if (lock_nodes) {
                std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(curr) & (kLockStripes - 1)]);
                if (lvl <= node_levels[static_cast<size_t>(curr)]) {
                    const auto& nbs = upper_adj[static_cast<size_t>(curr)][static_cast<size_t>(lvl - 1)];
                    cnt = std::min<int32_t>(static_cast<int32_t>(nbs.size()), 64);
                    for (int32_t i = 0; i < cnt; ++i) nb_buf[i] = nbs[static_cast<size_t>(i)];
                }
            } else {
                if (lvl <= node_levels[static_cast<size_t>(curr)]) {
                    const auto& nbs = upper_adj[static_cast<size_t>(curr)][static_cast<size_t>(lvl - 1)];
                    cnt = std::min<int32_t>(static_cast<int32_t>(nbs.size()), 64);
                    for (int32_t i = 0; i < cnt; ++i) nb_buf[i] = nbs[static_cast<size_t>(i)];
                }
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
        bool operator()(const ScoreIdx& a, const ScoreIdx& b) const {
            if (a.first != b.first) return a.first < b.first; // highest score on top!
            return a.second > b.second;
        }
    };

    // Beam search on layer `lvl` (`lvl == 0` uses flat `adj0`, `lvl >= 1` uses `upper_adj`)
    void search_layer_beam(
        int32_t ep,
        int32_t lvl,
        int32_t ef,
        const int8_t* q_lo,
        const int8_t* q_hi,
        float gscale,
        float bq,
        VisitedTagTable& vis,
        TopKQueue& results, // min-heap of size <= ef (worst at top)
        bool lock_nodes
    ) const {
        const int32_t half = dim >> 1;
        const int32_t vis_lim = static_cast<int32_t>(vis.tags.size());
        const int32_t max_deg0 = std::min<int32_t>(M0, 128);
        std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MaxCmp> candidates; // best unexplored at top
        if (ep < 0 || ep >= vis_lim) return;
        vis.mark(ep);
        float ep_sim = eval_sim_to_node(ep, q_lo, q_hi, gscale, bq);
        if (!std::isfinite(ep_sim)) ep_sim = -FLT_MAX;
        candidates.push(ScoreIdx{ep_sim, ep});
        results.push(ScoreIdx{ep_sim, ep});

        int32_t nb_buf[128];
        while (!candidates.empty()) {
            ScoreIdx best_c = candidates.top();
            candidates.pop();
            if (static_cast<int32_t>(results.size()) >= ef && best_c.first < results.top().first) {
                break;
            }
            int32_t u = best_c.second;
            int32_t cnt = 0;
            if (lvl == 0) {
                if (lock_nodes) {
                    std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(u) & (kLockStripes - 1)]);
                    cnt = std::min<int32_t>(deg0[static_cast<size_t>(u)], max_deg0);
                    const int32_t* base = adj0.data() + static_cast<size_t>(u) * M0;
                    for (int32_t i = 0; i < cnt; ++i) nb_buf[i] = base[i];
                } else {
                    cnt = std::min<int32_t>(deg0[static_cast<size_t>(u)], max_deg0);
                    const int32_t* base = adj0.data() + static_cast<size_t>(u) * M0;
                    for (int32_t i = 0; i < cnt; ++i) nb_buf[i] = base[i];
                }
            } else {
                if (lock_nodes) {
                    std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(u) & (kLockStripes - 1)]);
                    if (lvl <= node_levels[static_cast<size_t>(u)]) {
                        const auto& nbs = upper_adj[static_cast<size_t>(u)][static_cast<size_t>(lvl - 1)];
                        cnt = std::min<int32_t>(static_cast<int32_t>(nbs.size()), 128);
                        for (int32_t i = 0; i < cnt; ++i) nb_buf[i] = nbs[static_cast<size_t>(i)];
                    }
                } else if (lvl <= node_levels[static_cast<size_t>(u)]) {
                    const auto& nbs = upper_adj[static_cast<size_t>(u)][static_cast<size_t>(lvl - 1)];
                    cnt = std::min<int32_t>(static_cast<int32_t>(nbs.size()), 128);
                    for (int32_t i = 0; i < cnt; ++i) nb_buf[i] = nbs[static_cast<size_t>(i)];
                }
            }

            // Prefetch unvisited neighbors' packed 4-bit rows!
            int32_t unvis[128];
            int32_t n_unvis = 0;
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t nb = nb_buf[i];
                if (nb >= 0 && nb < vis_lim && !vis.is_visited(nb)) {
                    vis.mark(nb);
                    unvis[n_unvis++] = nb;
                }
            }
            for (int32_t i = 0; i < n_unvis; ++i) {
                if (i + 2 < n_unvis) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(packed4.data() + static_cast<size_t>(unvis[i + 2]) * half, 0, 1);
#endif
                }
                int32_t nb = unvis[i];
                float s = eval_sim_to_node(nb, q_lo, q_hi, gscale, bq);
                if (!std::isfinite(s)) continue;
                if (static_cast<int32_t>(results.size()) < ef || s > results.top().first) {
                    candidates.push(ScoreIdx{s, nb});
                    push_topk_safe(results, ef, s, nb);
                }
            }
        }
    }

    // Malkov & Yashunin Heuristic Neighbor Selection (diversifies angular directions on S^{D-1}!)
    void select_neighbors_heuristic(
        std::vector<ScoreIdx>& cands_desc, // sorted best -> worst
        int32_t max_m,
        std::vector<int32_t>& out_selected,
        int8_t* tmp_lo,
        int8_t* tmp_hi
    ) const {
        out_selected.clear();
        if (static_cast<int32_t>(cands_desc.size()) <= max_m) {
            for (const auto& c : cands_desc) out_selected.push_back(c.second);
            return;
        }
        std::vector<int32_t> discarded;
        out_selected.reserve(static_cast<size_t>(max_m));
        for (const auto& e : cands_desc) {
            if (static_cast<int32_t>(out_selected.size()) >= max_m) break;
            bool good = true;
            // Decode candidate `e.second` once to compare against already-selected neighbors
            float gs = 0.0f, be = 0.0f;
            decode_node_as_query(e.second, tmp_lo, tmp_hi, gs, be);
            for (int32_t r_id : out_selected) {
                float sim_er = eval_sim_to_node(r_id, tmp_lo, tmp_hi, gs, be);
                if (sim_er > e.first) { // closer to an existing neighbor than to target node!
                    good = false;
                    break;
                }
            }
            if (good) {
                out_selected.push_back(e.second);
            } else {
                discarded.push_back(e.second);
            }
        }
        for (int32_t d_id : discarded) {
            if (static_cast<int32_t>(out_selected.size()) >= max_m) break;
            out_selected.push_back(d_id);
        }
    }

    void connect_bidirectional(
        int32_t u,
        const std::vector<int32_t>& selected,
        int32_t lvl,
        int8_t* tmp_lo,
        int8_t* tmp_hi
    ) {
        const int32_t max_m = (lvl == 0) ? M0 : M;
        // 1. Set u's outgoing neighbors (single lock on u)
        {
            std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(u) & (kLockStripes - 1)]);
            if (lvl == 0) {
                int32_t k = std::min<int32_t>(static_cast<int32_t>(selected.size()), M0);
                deg0[static_cast<size_t>(u)] = static_cast<uint8_t>(k);
                int32_t* dst = adj0.data() + static_cast<size_t>(u) * M0;
                for (int32_t i = 0; i < k; ++i) dst[i] = selected[static_cast<size_t>(i)];
            } else {
                upper_adj[static_cast<size_t>(u)][static_cast<size_t>(lvl - 1)] = selected;
            }
        }

        // 2. Add reverse edge nb -> u atomically under nb's single lock (zero lost-update race,
        //    zero deadlock since packed4/alpha4/beta_apl are immutable during parallel add_batch!)
        std::vector<int32_t> cur_nbs;
        std::vector<ScoreIdx> scored;
        std::vector<int32_t> pruned;
        for (int32_t nb : selected) {
            if (nb == u || nb < 0) continue;
            std::lock_guard<std::mutex> lk(node_locks_[static_cast<size_t>(nb) & (kLockStripes - 1)]);
            if (lvl == 0) {
                int32_t d = deg0[static_cast<size_t>(nb)];
                int32_t* base = adj0.data() + static_cast<size_t>(nb) * M0;
                bool exists = false;
                for (int32_t i = 0; i < d; ++i) if (base[i] == u) { exists = true; break; }
                if (exists) continue;
                if (d < M0) {
                    base[d] = u;
                    deg0[static_cast<size_t>(nb)] = static_cast<uint8_t>(d + 1);
                    continue;
                }
                cur_nbs.assign(base, base + d);
                cur_nbs.push_back(u);
                float gs = 0.0f, b_nb = 0.0f;
                decode_node_as_query(nb, tmp_lo, tmp_hi, gs, b_nb);
                scored.clear();
                scored.reserve(cur_nbs.size());
                for (int32_t cand : cur_nbs) {
                    float s = eval_sim_to_node(cand, tmp_lo, tmp_hi, gs, b_nb);
                    if (!std::isfinite(s)) s = -FLT_MAX;
                    scored.emplace_back(s, cand);
                }
                std::sort(scored.begin(), scored.end(), [](const ScoreIdx& a, const ScoreIdx& b) {
                    return is_better_candidate(a, b);
                });
                select_neighbors_heuristic(scored, max_m, pruned, tmp_lo, tmp_hi);
                int32_t k = std::min<int32_t>(static_cast<int32_t>(pruned.size()), M0);
                deg0[static_cast<size_t>(nb)] = static_cast<uint8_t>(k);
                for (int32_t i = 0; i < k; ++i) base[i] = pruned[static_cast<size_t>(i)];
            } else if (lvl <= node_levels[static_cast<size_t>(nb)]) {
                auto& vec = upper_adj[static_cast<size_t>(nb)][static_cast<size_t>(lvl - 1)];
                bool exists = false;
                for (int32_t x : vec) if (x == u) { exists = true; break; }
                if (exists) continue;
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
                    if (!std::isfinite(s)) s = -FLT_MAX;
                    scored.emplace_back(s, cand);
                }
                std::sort(scored.begin(), scored.end(), [](const ScoreIdx& a, const ScoreIdx& b) {
                    return is_better_candidate(a, b);
                });
                select_neighbors_heuristic(scored, max_m, pruned, tmp_lo, tmp_hi);
                vec = pruned;
            }
        }
    }

    void add_batch(
        const uint8_t* in_packed4,   // [N, dim/2]
        const uint16_t* in_alpha4,   // [N]
        const uint16_t* in_beta_apl, // [N] or nullptr
        const uint8_t* in_e8_res,    // [N, dim/8] or nullptr
        const uint16_t* in_alpha_e8, // [N] or nullptr
        const uint16_t* in_raw_fp16, // [N, dim] or nullptr
        int32_t N,
        uint32_t seed,
        int32_t n_threads
    ) {
        if (!in_packed4 || !in_alpha4 || N <= 0) return;
        if (ntotal > INT32_MAX - N) return;
        if (use_apl() && !in_beta_apl) return;
        if (has_e8() && (!in_e8_res || !in_alpha_e8)) return;
        if (has_fp16() && !in_raw_fp16) return;
        const int32_t base_id = ntotal;
        const int32_t new_total = base_id + N;
        reserve_capacity(new_total);

        const int32_t half = dim >> 1;
        const int32_t nb1 = dim >> 3;
        std::memcpy(packed4.data() + static_cast<size_t>(base_id) * half, in_packed4, static_cast<size_t>(N) * half);
        std::memcpy(alpha4.data() + base_id, in_alpha4, static_cast<size_t>(N) * sizeof(uint16_t));
        if (use_apl()) {
            std::memcpy(beta_apl.data() + base_id, in_beta_apl, static_cast<size_t>(N) * sizeof(uint16_t));
        }
        if (has_e8()) {
            std::memcpy(e8_res_all.data() + static_cast<size_t>(base_id) * nb1, in_e8_res, static_cast<size_t>(N) * nb1);
            std::memcpy(alpha_e8_all.data() + base_id, in_alpha_e8, static_cast<size_t>(N) * sizeof(uint16_t));
        }
        if (has_fp16()) {
            std::memcpy(fp16_all.data() + static_cast<size_t>(base_id) * dim, in_raw_fp16, static_cast<size_t>(N) * dim * sizeof(uint16_t));
        }

        // Pre-assign stateless SplitMix64 HNSW levels (100% streaming-chunk-invariant & cross-platform!)
        for (int32_t i = 0; i < N; ++i) {
            int32_t id = base_id + i;
            uint64_t h = splitmix64((static_cast<uint64_t>(seed) << 32) ^ static_cast<uint64_t>(static_cast<uint32_t>(id)));
            double u = u01_from_u64(h);
            int32_t lvl = std::min<int32_t>(16, static_cast<int32_t>(-std::log(u) * mult_l));
            node_levels[static_cast<size_t>(id)] = lvl;
            deg0[static_cast<size_t>(id)] = 0;
            if (lvl > 0) {
                upper_adj[static_cast<size_t>(id)].assign(static_cast<size_t>(lvl), std::vector<int32_t>{});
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

            // Serialize rare top-level promotions (same invariant as hnswlib global lock)
            // so upper layers never race on enter_node/max_level updates.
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
            std::vector<std::vector<int32_t>> layer_selected(static_cast<size_t>(top_l + 1));
            std::vector<ScoreIdx> cands_desc;
            for (int32_t l = top_l; l >= 0; --l) {
                vis.prepare(new_total);
                TopKQueue res_q;
                search_layer_beam(cur_ep, l, ef_construction, q_lo, q_hi, gscale, bu, vis, res_q, true);
                cands_desc.clear();
                cands_desc.reserve(res_q.size());
                while (!res_q.empty()) {
                    cands_desc.push_back(res_q.top());
                    res_q.pop();
                }
                std::reverse(cands_desc.begin(), cands_desc.end()); // best -> worst
                if (!cands_desc.empty()) cur_ep = cands_desc[0].second;
                select_neighbors_heuristic(cands_desc, (l == 0) ? M0 : M, layer_selected[static_cast<size_t>(l)], t_lo, t_hi);
            }

            // CRITICAL CONCURRENCY INVARIANT: publish edges BOTTOM-UP (l = 0 .. top_l)!
            // Guarantees no thread descending from layer l >= 1 can EVER land on `id`
            // while `deg0[id] == 0` (eliminates disconnected mini-islands under parallel add).
            for (int32_t l = 0; l <= top_l; ++l) {
                connect_bidirectional(id, layer_selected[static_cast<size_t>(l)], l, t_lo, t_hi);
            }

            if (lvl_u > cur_max_lvl) {
                std::lock_guard<std::mutex> lk(entry_mtx_);
                if (lvl_u > max_level) {
                    enter_node = id;
                    max_level = lvl_u;
                }
            }
        };

        // Insert node 0 (or small prefix) sequentially to seed entry point cleanly
        int32_t seq_n = (base_id == 0) ? std::min<int32_t>(N, 64) : 0;
        {
            VisitedTagTable vis;
            std::vector<int8_t> qlo(half), qhi(half), tlo(half), thi(half);
            for (int32_t i = 0; i < seq_n; ++i) {
                insert_single(base_id + i, vis, qlo.data(), qhi.data(), tlo.data(), thi.data());
            }
        }

        const int32_t rem = N - seq_n;
        if (rem > 0) {
            int32_t T = (n_threads <= 1 || rem < 128) ? 1 : std::min<int32_t>(n_threads, 16);
            std::atomic<int32_t> next_i{seq_n};
            SphThreadPool::instance().parallel_for(T, [&](int32_t) {
                VisitedTagTable vis;
                std::vector<int8_t> qlo(half), qhi(half), tlo(half), thi(half);
                while (true) {
                    int32_t i = next_i.fetch_add(16, std::memory_order_relaxed);
                    if (i >= N) break;
                    int32_t i_end = std::min(N, i + 16);
                    for (int32_t k = i; k < i_end; ++k) {
                        insert_single(base_id + k, vis, qlo.data(), qhi.data(), tlo.data(), thi.data());
                    }
                }
            });
        }
        ntotal = new_total;
    }

    void search_one(
        const float* q_rot,
        const float* q_raw,
        float bq_f32,
        float rq_perp,
        int32_t ef_search,
        int32_t top_k,
        int32_t rerank_k,
        VisitedTagTable& vis,
        int32_t* out_idx,
        float* out_scores
    ) const {
        if (!q_rot || !out_idx || !out_scores || ntotal <= 0 || enter_node < 0 || enter_node >= ntotal || top_k <= 0) return;
        if (!std::isfinite(bq_f32)) bq_f32 = 0.0f;
        if (!std::isfinite(rq_perp)) rq_perp = 1.0f;
        const int32_t k_eff = std::min(top_k, ntotal);
        const bool do_rerank = (rerank_k > 0) && (has_fp16() || has_e8());
        const int32_t pool_k = do_rerank ? std::min(std::max(rerank_k, k_eff), ntotal) : k_eff;
        const int32_t ef_eff = std::max(ef_search, pool_k);
        const int32_t half = dim >> 1;
        const int32_t nb1 = dim >> 3;

        std::vector<int8_t> q_lo(static_cast<size_t>(half)), q_hi(static_cast<size_t>(half));
        float q_scale = 1.0f;
        prepare_query_i8_split(q_rot, dim, q_lo.data(), q_hi.data(), q_scale);
        const float gscale = q_scale * kLutI8InvScale * rq_perp;

        int32_t cur_ep = enter_node;
        float ep_sim = eval_sim_to_node(cur_ep, q_lo.data(), q_hi.data(), gscale, bq_f32);
        for (int32_t l = max_level; l >= 1; --l) {
            cur_ep = greedy_step_layer(cur_ep, ep_sim, l, q_lo.data(), q_hi.data(), gscale, bq_f32, false);
        }

        vis.prepare(ntotal);
        TopKQueue beam_q;
        search_layer_beam(cur_ep, 0, ef_eff, q_lo.data(), q_hi.data(), gscale, bq_f32, vis, beam_q, false);

        // Trim beam_q (size <= ef_eff) down to top `pool_k`
        while (static_cast<int32_t>(beam_q.size()) > pool_k) {
            beam_q.pop(); // pops worst elements!
        }

        if (do_rerank && !beam_q.empty()) {
            std::vector<ScoreIdx> cands;
            cands.reserve(beam_q.size());
            while (!beam_q.empty()) {
                cands.push_back(beam_q.top());
                beam_q.pop();
            }
            TopKQueue final_pq;
            if (has_fp16() && q_raw != nullptr && static_cast<int64_t>(fp16_all.size()) >= static_cast<int64_t>(ntotal) * dim) {
                for (const auto& c : cands) {
                    int32_t id = c.second;
                    float ex = dot_fp16_f32(fp16_all.data() + static_cast<size_t>(id) * dim, q_raw, dim);
                    push_topk_safe(final_pq, k_eff, ex, id);
                }
            } else if (has_e8() && static_cast<int64_t>(alpha_e8_all.size()) >= ntotal) {
                std::vector<float> adc(static_cast<size_t>(nb1) * 240);
                e8_build_adc_lut(q_rot, dim, adc.data());
                for (const auto& c : cands) {
                    int32_t id = c.second;
                    float e8_sc = e8_dot_adc(e8_res_all.data() + static_cast<size_t>(id) * nb1, adc.data(), nb1)
                                * fp16_bits_to_f32(alpha_e8_all[static_cast<size_t>(id)]) * rq_perp;
                    push_topk_safe(final_pq, k_eff, c.first + e8_sc, id);
                }
            } else {
                for (const auto& c : cands) push_topk_safe(final_pq, k_eff, c.first, c.second);
            }
            int32_t k = static_cast<int32_t>(final_pq.size());
            for (int32_t pos = k - 1; pos >= 0; --pos) {
                out_scores[pos] = final_pq.top().first;
                out_idx[pos] = final_pq.top().second;
                final_pq.pop();
            }
            for (int32_t pos = k; pos < k_eff; ++pos) {
                out_idx[pos] = -1;
                out_scores[pos] = -std::numeric_limits<float>::infinity();
            }
            return;
        }

        int32_t k = static_cast<int32_t>(beam_q.size());
        for (int32_t pos = k - 1; pos >= 0; --pos) {
            out_scores[pos] = beam_q.top().first;
            out_idx[pos] = beam_q.top().second;
            beam_q.pop();
        }
        for (int32_t pos = k; pos < k_eff; ++pos) {
            out_idx[pos] = -1;
            out_scores[pos] = -std::numeric_limits<float>::infinity();
        }
    }

    int save(const char* path) const {
        if (!path || path[0] == '\0') return -1;
        std::string tmp_path = std::string(path) + ".tmp";
        std::FILE* fp = std::fopen(tmp_path.c_str(), "wb");
        if (!fp) return -1;
        Fnv1aWriter w{fp};
        const char magic[8] = {'S','V','D','B','H','N','S','2'};
        const uint32_t endian = 0x01020304u;
        const int32_t half = dim >> 1;
        const int32_t nb1 = dim >> 3;
        bool ok = w.write_bytes(magic, 8)
               && w.write_pod(endian)
               && w.write_pod(dim)
               && w.write_pod(M)
               && w.write_pod(M0)
               && w.write_pod(ef_construction)
               && w.write_pod(ntotal)
               && w.write_pod(flags)
               && w.write_pod(enter_node)
               && w.write_pod(max_level)
               && w.write_bytes(packed4.data(), static_cast<size_t>(ntotal) * half)
               && w.write_bytes(alpha4.data(), static_cast<size_t>(ntotal) * sizeof(uint16_t));
        if (ok && use_apl()) ok = w.write_bytes(beta_apl.data(), static_cast<size_t>(ntotal) * sizeof(uint16_t));
        if (ok) {
            ok = w.write_bytes(node_levels.data(), static_cast<size_t>(ntotal) * sizeof(int32_t))
              && w.write_bytes(deg0.data(), static_cast<size_t>(ntotal) * sizeof(uint8_t))
              && w.write_bytes(adj0.data(), static_cast<size_t>(ntotal) * M0 * sizeof(int32_t));
        }
        for (int32_t i = 0; ok && i < ntotal; ++i) {
            int32_t lv = node_levels[static_cast<size_t>(i)];
            for (int32_t l = 1; ok && l <= lv; ++l) {
                ok = w.write_vec(upper_adj[static_cast<size_t>(i)][static_cast<size_t>(l - 1)]);
            }
        }
        if (ok && has_e8()) {
            ok = w.write_bytes(e8_res_all.data(), static_cast<size_t>(ntotal) * nb1)
              && w.write_bytes(alpha_e8_all.data(), static_cast<size_t>(ntotal) * sizeof(uint16_t));
        }
        if (ok && has_fp16()) {
            ok = w.write_bytes(fp16_all.data(), static_cast<size_t>(ntotal) * dim * sizeof(uint16_t));
        }
        uint64_t crc = w.hash;
        if (ok) ok = (std::fwrite(&crc, sizeof(crc), 1, fp) == 1);
        return finalize_atomic_file(fp, tmp_path, path, ok);
    }

    static SphHnswIndex* load(const char* path, int* out_err) {
        if (out_err) *out_err = -1;
        if (!path) return nullptr;
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return nullptr;
        uint64_t payload_bytes = 0;
        if (!get_payload_size(fp, payload_bytes)) {
            std::fclose(fp);
            return nullptr;
        }
        Fnv1aReader r{fp, payload_bytes};
        char magic[8] = {0};
        uint32_t endian = 0, fl = 0;
        int32_t d = 0, m_deg = 0, m0_deg = 0, efc = 0, nt = 0, ep = -1, ml = -1;
        if (!r.read_bytes(magic, 8) || std::memcmp(magic, "SVDBHNS2", 8) != 0 ||
            !r.read_pod(endian) || endian != 0x01020304u ||
            !r.read_pod(d) || !r.read_pod(m_deg) || !r.read_pod(m0_deg) ||
            !r.read_pod(efc) || !r.read_pod(nt) || !r.read_pod(fl) ||
            !r.read_pod(ep) || !r.read_pod(ml) ||
            d <= 0 || (d & 7) != 0 || m_deg < 4 || m_deg > 64 ||
            m0_deg < m_deg || m0_deg > 128 || efc <= 0 || nt < 0) {
            std::fclose(fp);
            return nullptr;
        }
        if ((nt == 0 && (ep != -1 || ml != -1)) || (nt > 0 && (ep < 0 || ep >= nt || ml < 0 || ml > 32))) {
            std::fclose(fp);
            return nullptr;
        }
        // Pre-check minimum payload bytes before allocating memory!
        const uint64_t half_u = static_cast<uint64_t>(d >> 1);
        const uint64_t nb1_u = static_cast<uint64_t>(d >> 3);
        const uint64_t nt_u = static_cast<uint64_t>(nt);
        uint64_t min_bytes_per_node = half_u + 2ULL + ((fl & 1u) ? 2ULL : 0ULL)
                                    + 4ULL + 1ULL + static_cast<uint64_t>(m0_deg) * 4ULL
                                    + ((fl & 4u) ? (nb1_u + 2ULL) : 0ULL)
                                    + ((fl & 8u) ? (static_cast<uint64_t>(d) * 2ULL) : 0ULL);
        if (nt_u > 0 && nt_u > r.remaining / std::max<uint64_t>(1ULL, min_bytes_per_node)) {
            std::fclose(fp);
            return nullptr;
        }

        auto* idx = new SphHnswIndex(d, m_deg, efc, fl);
        idx->M0 = m0_deg;
        idx->reserve_capacity(nt);
        idx->ntotal = nt;
        idx->enter_node = ep;
        idx->max_level = ml;

        const int32_t half = d >> 1;
        const int32_t nb1 = d >> 3;
        bool ok = r.read_bytes(idx->packed4.data(), static_cast<size_t>(nt) * half)
               && r.read_bytes(idx->alpha4.data(), static_cast<size_t>(nt) * sizeof(uint16_t));
        if (ok && idx->use_apl()) ok = r.read_bytes(idx->beta_apl.data(), static_cast<size_t>(nt) * sizeof(uint16_t));
        if (ok) {
            ok = r.read_bytes(idx->node_levels.data(), static_cast<size_t>(nt) * sizeof(int32_t))
              && r.read_bytes(idx->deg0.data(), static_cast<size_t>(nt) * sizeof(uint8_t))
              && r.read_bytes(idx->adj0.data(), static_cast<size_t>(nt) * m0_deg * sizeof(int32_t));
        }
        for (int32_t i = 0; ok && i < nt; ++i) {
            int32_t lv = idx->node_levels[static_cast<size_t>(i)];
            if (lv < 0 || lv > 32) { ok = false; break; }
            if (lv > 0) {
                idx->upper_adj[static_cast<size_t>(i)].resize(static_cast<size_t>(lv));
                for (int32_t l = 1; ok && l <= lv; ++l) {
                    ok = r.read_vec(idx->upper_adj[static_cast<size_t>(i)][static_cast<size_t>(l - 1)], 1024);
                }
            }
        }
        if (ok && idx->has_e8()) {
            ok = r.read_bytes(idx->e8_res_all.data(), static_cast<size_t>(nt) * nb1)
              && r.read_bytes(idx->alpha_e8_all.data(), static_cast<size_t>(nt) * sizeof(uint16_t));
        }
        if (ok && idx->has_fp16()) {
            ok = r.read_bytes(idx->fp16_all.data(), static_cast<size_t>(nt) * d * sizeof(uint16_t));
        }
        uint64_t expected_crc = r.hash, stored_crc = 0;
        if (!ok || r.remaining != 0 || std::fread(&stored_crc, sizeof(stored_crc), 1, fp) != 1) {
            std::fclose(fp);
            delete idx;
            return nullptr;
        }
        std::fclose(fp);
        if (stored_crc != expected_crc) {
            if (out_err) *out_err = -2;
            delete idx;
            return nullptr;
        }
        // Strict post-CRC structural invariant verification
        bool valid = true;
        if (nt > 0 && idx->node_levels[static_cast<size_t>(ep)] < ml) valid = false;
        for (int32_t i = 0; valid && i < nt; ++i) {
            int32_t d0 = idx->deg0[static_cast<size_t>(i)];
            if (d0 > m0_deg) { valid = false; break; }
            const int32_t* base = idx->adj0.data() + static_cast<size_t>(i) * m0_deg;
            for (int32_t j = 0; j < d0; ++j) {
                if (base[j] < 0 || base[j] >= nt) { valid = false; break; }
            }
            int32_t lv = idx->node_levels[static_cast<size_t>(i)];
            if (lv > ml) { valid = false; break; }
            for (int32_t l = 1; valid && l <= lv; ++l) {
                for (int32_t nb : idx->upper_adj[static_cast<size_t>(i)][static_cast<size_t>(l - 1)]) {
                    if (nb < 0 || nb >= nt) { valid = false; break; }
                }
            }
        }
        if (valid && idx->has_e8()) {
            const size_t e8_sz = static_cast<size_t>(nt) * static_cast<size_t>(nb1);
            for (size_t k = 0; k < e8_sz; ++k) {
                if (idx->e8_res_all[k] >= 240u) { valid = false; break; }
            }
        }
        if (!valid) {
            if (out_err) *out_err = -3;
            delete idx;
            return nullptr;
        }
        if (out_err) *out_err = 0;
        return idx;
    }
};

} // namespace sph_ext
