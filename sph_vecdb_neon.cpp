// sph_vecdb_neon.cpp
// =============================================================================
// Universal Native C++17 Zero-Unpack Spherical Vector Search Engine (v2.1)
// Backends:
//   - ARM64 NEON   (vqtbl1q_s8 + vdotq_s32 SDOT + native __fp16 + vcntq_u8)
//   - x86_64 AVX2  (_mm256_shuffle_epi8 LUT + pmaddubsw/pmaddwd + F16C + POPCNT)
//   - Portable C++17 fallback (bit-exact integer parity on any CPU/OS)
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// Patent Pending: Russian Patent Application No. 2026138011 (priority 06.12.2026).
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

#if !defined(SPH_FORCE_PORTABLE) && (defined(__aarch64__) || defined(_M_ARM64))
  #define SPH_BACKEND_NEON 1
  #include <arm_neon.h>
#elif !defined(SPH_FORCE_PORTABLE) && defined(__AVX2__)
  #define SPH_BACKEND_AVX2 1
  #include <immintrin.h>
#else
  #define SPH_BACKEND_PORTABLE 1
#endif

#if defined(_WIN32)
  #define SPH_EXPORT __declspec(dllexport)
#else
  #define SPH_EXPORT __attribute__((visibility("default")))
#endif

namespace {

static const int8_t kLloyd4LutI8[16] = {
    -126, -95, -74, -58, -43, -30, -18, -6,
       6,  18,  30,  43,  58,  74,  95, 126
};
static constexpr float kLutI8InvScale = 1.0f / 46.0f;

// Exact IEEE-754 binary16 (uint16_t) -> float32 conversion
inline float fp16_bits_to_f32(uint16_t h) {
#if defined(SPH_BACKEND_NEON)
    __fp16 f;
    std::memcpy(&f, &h, sizeof(f));
    return static_cast<float>(f);
#elif defined(SPH_BACKEND_AVX2) && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

inline int popcount_u64(uint64_t x) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

inline int popcount_u8(uint8_t x) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt(static_cast<unsigned>(x)));
#else
    return __builtin_popcount(static_cast<unsigned>(x));
#endif
}

inline void prepare_query_i8_split(
    const float* __restrict__ q_rot,
    int dim,
    int8_t* __restrict__ q_lo,
    int8_t* __restrict__ q_hi,
    float& out_q_scale
) {
    float max_abs = 1e-12f;
    for (int j = 0; j < dim; ++j) {
        float a = std::fabs(q_rot[j]);
        if (a > max_abs) max_abs = a;
    }
    out_q_scale = max_abs / 127.0f;
    float inv_s = 127.0f / max_abs;
    const int half = dim >> 1;
    for (int j = 0; j < half; ++j) {
        int v0 = static_cast<int>(std::lrintf(q_rot[2 * j] * inv_s));
        int v1 = static_cast<int>(std::lrintf(q_rot[2 * j + 1] * inv_s));
        q_lo[j] = static_cast<int8_t>(std::max(-127, std::min(127, v0)));
        q_hi[j] = static_cast<int8_t>(std::max(-127, std::min(127, v1)));
    }
}

#if defined(SPH_BACKEND_NEON)

inline int32_t dot_sph4_i8(
    const uint8_t* __restrict__ packed,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ q_hi,
    int half_dim
) {
    const int8x16_t v_lut = vld1q_s8(kLloyd4LutI8);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);

    int j = 0;
    for (; j + 32 <= half_dim; j += 32) {
        uint8x16_t p0 = vld1q_u8(packed + j);
        uint8x16_t p1 = vld1q_u8(packed + j + 16);

        int8x16_t w0_lo = vqtbl1q_s8(v_lut, vandq_u8(p0, mask0f));
        int8x16_t w0_hi = vqtbl1q_s8(v_lut, vshrq_n_u8(p0, 4));
        int8x16_t w1_lo = vqtbl1q_s8(v_lut, vandq_u8(p1, mask0f));
        int8x16_t w1_hi = vqtbl1q_s8(v_lut, vshrq_n_u8(p1, 4));

        int8x16_t ql0 = vld1q_s8(q_lo + j);
        int8x16_t qh0 = vld1q_s8(q_hi + j);
        int8x16_t ql1 = vld1q_s8(q_lo + j + 16);
        int8x16_t qh1 = vld1q_s8(q_hi + j + 16);

        acc0 = vdotq_s32(acc0, w0_lo, ql0);
        acc1 = vdotq_s32(acc1, w0_hi, qh0);
        acc2 = vdotq_s32(acc2, w1_lo, ql1);
        acc3 = vdotq_s32(acc3, w1_hi, qh1);
    }
    for (; j + 16 <= half_dim; j += 16) {
        uint8x16_t p0 = vld1q_u8(packed + j);
        int8x16_t w0_lo = vqtbl1q_s8(v_lut, vandq_u8(p0, mask0f));
        int8x16_t w0_hi = vqtbl1q_s8(v_lut, vshrq_n_u8(p0, 4));
        acc0 = vdotq_s32(acc0, w0_lo, vld1q_s8(q_lo + j));
        acc1 = vdotq_s32(acc1, w0_hi, vld1q_s8(q_hi + j));
    }
    int32x4_t sum = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
    int32_t res = vaddvq_s32(sum);
    for (; j < half_dim; ++j) {
        uint8_t p = packed[j];
        res += static_cast<int32_t>(kLloyd4LutI8[p & 0x0F]) * static_cast<int32_t>(q_lo[j]);
        res += static_cast<int32_t>(kLloyd4LutI8[p >> 4])   * static_cast<int32_t>(q_hi[j]);
    }
    return res;
}

inline float dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int dim) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    int j = 0;
    for (; j + 16 <= dim; j += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + j),      vld1q_f32(b + j));
        s1 = vfmaq_f32(s1, vld1q_f32(a + j + 4),  vld1q_f32(b + j + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + j + 8),  vld1q_f32(b + j + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + j + 12), vld1q_f32(b + j + 12));
    }
    float32x4_t sum = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    float res = vaddvq_f32(sum);
    for (; j < dim; ++j) res += a[j] * b[j];
    return res;
}

inline int32_t hamming_match_1bit(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int n_bytes) {
    uint32x4_t acc = vdupq_n_u32(0);
    int j = 0;
    for (; j + 16 <= n_bytes; j += 16) {
        uint8x16_t x = veorq_u8(vld1q_u8(a + j), vld1q_u8(b + j));
        uint8x16_t c = vcntq_u8(x);
        uint16x8_t p1 = vpaddlq_u8(c);
        acc = vpadalq_u16(acc, p1);
    }
    int32_t ham = static_cast<int32_t>(vaddvq_u32(acc));
    for (; j < n_bytes; ++j) {
        ham += popcount_u8(static_cast<uint8_t>(a[j] ^ b[j]));
    }
    return ham;
}

#elif defined(SPH_BACKEND_AVX2)

inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int32_t dot_sph4_i8(
    const uint8_t* __restrict__ packed,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ q_hi,
    int half_dim
) {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLloyd4LutI8));
    const __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

    int j = 0;
    for (; j + 32 <= half_dim; j += 32) {
        __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + j));
        __m256i idx_lo = _mm256_and_si256(p, mask0f);
        __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask0f);

        __m256i w_lo = _mm256_shuffle_epi8(v_lut, idx_lo);
        __m256i w_hi = _mm256_shuffle_epi8(v_lut, idx_hi);

        __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_lo + j));
        __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_hi + j));

        // Exact signed*signed int8 via |w| (<=126) and sign(q, w) (|q|<=127);
        // pairwise sum max = 2*126*127 = 32004 <= 32767 (zero int16 saturation!)
        __m256i prod_lo = _mm256_maddubs_epi16(_mm256_abs_epi8(w_lo), _mm256_sign_epi8(ql, w_lo));
        __m256i prod_hi = _mm256_maddubs_epi16(_mm256_abs_epi8(w_hi), _mm256_sign_epi8(qh, w_hi));

        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(prod_lo, ones16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(prod_hi, ones16));
    }
    int32_t res = hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
    for (; j < half_dim; ++j) {
        uint8_t p = packed[j];
        res += static_cast<int32_t>(kLloyd4LutI8[p & 0x0F]) * static_cast<int32_t>(q_lo[j]);
        res += static_cast<int32_t>(kLloyd4LutI8[p >> 4])   * static_cast<int32_t>(q_hi[j]);
    }
    return res;
}

inline float dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int dim) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 16 <= dim; j += 16) {
#if defined(__FMA__)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j),     _mm256_loadu_ps(b + j),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), s1);
#else
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a + j),     _mm256_loadu_ps(b + j)));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8)));
#endif
    }
    __m256 sum = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float res = _mm_cvtss_f32(s);
    for (; j < dim; ++j) res += a[j] * b[j];
    return res;
}

inline int32_t hamming_match_1bit(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int n_bytes) {
    int32_t ham = 0;
    int j = 0;
    for (; j + 8 <= n_bytes; j += 8) {
        uint64_t va, vb;
        std::memcpy(&va, a + j, 8);
        std::memcpy(&vb, b + j, 8);
        ham += popcount_u64(va ^ vb);
    }
    for (; j < n_bytes; ++j) {
        ham += popcount_u8(static_cast<uint8_t>(a[j] ^ b[j]));
    }
    return ham;
}

#else  // SPH_BACKEND_PORTABLE

inline int32_t dot_sph4_i8(
    const uint8_t* __restrict__ packed,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ q_hi,
    int half_dim
) {
    int32_t res = 0;
    for (int j = 0; j < half_dim; ++j) {
        uint8_t p = packed[j];
        res += static_cast<int32_t>(kLloyd4LutI8[p & 0x0F]) * static_cast<int32_t>(q_lo[j]);
        res += static_cast<int32_t>(kLloyd4LutI8[p >> 4])   * static_cast<int32_t>(q_hi[j]);
    }
    return res;
}

inline float dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int dim) {
    float res = 0.0f;
    for (int j = 0; j < dim; ++j) res += a[j] * b[j];
    return res;
}

inline int32_t hamming_match_1bit(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int n_bytes) {
    int32_t ham = 0;
    int j = 0;
    for (; j + 8 <= n_bytes; j += 8) {
        uint64_t va, vb;
        std::memcpy(&va, a + j, 8);
        std::memcpy(&vb, b + j, 8);
        ham += popcount_u64(va ^ vb);
    }
    for (; j < n_bytes; ++j) {
        ham += popcount_u8(static_cast<uint8_t>(a[j] ^ b[j]));
    }
    return ham;
}

#endif

using ScoreIdx = std::pair<float, int32_t>;

struct MinCmp {
    bool operator()(const ScoreIdx& a, const ScoreIdx& b) const {
        return a.first > b.first;
    }
};

} // namespace

extern "C" {

SPH_EXPORT const char* sph_vecdb_backend_name() {
#if defined(SPH_BACKEND_NEON)
    return "arm64_neon_sdot";
#elif defined(SPH_BACKEND_AVX2)
    return "x86_64_avx2_pshufb";
#else
    return "portable_cpp17";
#endif
}

SPH_EXPORT void sph4_pack_codes(
    const uint8_t* codes,
    uint8_t* packed,
    int32_t N,
    int32_t D
) {
    const int32_t half = D >> 1;
    for (int32_t i = 0; i < N; ++i) {
        const uint8_t* src = codes + static_cast<size_t>(i) * D;
        uint8_t* dst = packed + static_cast<size_t>(i) * half;
        for (int32_t j = 0; j < half; ++j) {
            dst[j] = static_cast<uint8_t>((src[2 * j] & 0x0F) | ((src[2 * j + 1] & 0x0F) << 4));
        }
    }
}

SPH_EXPORT void sph4_search_neon(
    const uint8_t* packed_db,  // [N, D/2]
    const uint16_t* alpha_db,  // [N] IEEE-754 binary16 (2 bytes/vector)
    int32_t N,
    int32_t D,
    const float* q_rot,        // [D]
    int32_t top_k,
    int32_t n_threads,
    int32_t* out_idx,          // [top_k]
    float* out_scores          // [top_k]
) {
    const int32_t half = D >> 1;
    std::vector<int8_t> q_lo(half), q_hi(half);
    float q_scale = 1.0f;
    prepare_query_i8_split(q_rot, D, q_lo.data(), q_hi.data(), q_scale);
    const float global_scale = q_scale * kLutI8InvScale;

    if (n_threads <= 1 || N < 4096) {
        std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MinCmp> pq;
        for (int32_t i = 0; i < N; ++i) {
            const uint8_t* row = packed_db + static_cast<size_t>(i) * half;
            int32_t idot = dot_sph4_i8(row, q_lo.data(), q_hi.data(), half);
            float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha_db[i]) * global_scale);
            if (static_cast<int32_t>(pq.size()) < top_k) {
                pq.emplace(sc, i);
            } else if (sc > pq.top().first) {
                pq.pop();
                pq.emplace(sc, i);
            }
        }
        int32_t k = static_cast<int32_t>(pq.size());
        for (int32_t t = k - 1; t >= 0; --t) {
            out_scores[t] = pq.top().first;
            out_idx[t] = pq.top().second;
            pq.pop();
        }
        return;
    }

    int32_t T = std::min(n_threads, 16);
    std::vector<std::vector<ScoreIdx>> locals(T);
    std::vector<std::thread> threads;
    threads.reserve(T);

    for (int32_t t = 0; t < T; ++t) {
        int32_t i0 = (static_cast<int64_t>(N) * t) / T;
        int32_t i1 = (static_cast<int64_t>(N) * (t + 1)) / T;
        threads.emplace_back([&, t, i0, i1]() {
            std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MinCmp> pq;
            const int8_t* qlp = q_lo.data();
            const int8_t* qhp = q_hi.data();
            for (int32_t i = i0; i < i1; ++i) {
                const uint8_t* row = packed_db + static_cast<size_t>(i) * half;
                int32_t idot = dot_sph4_i8(row, qlp, qhp, half);
                float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha_db[i]) * global_scale);
                if (static_cast<int32_t>(pq.size()) < top_k) {
                    pq.emplace(sc, i);
                } else if (sc > pq.top().first) {
                    pq.pop();
                    pq.emplace(sc, i);
                }
            }
            locals[t].reserve(pq.size());
            while (!pq.empty()) {
                locals[t].push_back(pq.top());
                pq.pop();
            }
        });
    }
    for (auto& th : threads) th.join();

    std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MinCmp> merged;
    for (int32_t t = 0; t < T; ++t) {
        for (const auto& item : locals[t]) {
            if (static_cast<int32_t>(merged.size()) < top_k) {
                merged.push(item);
            } else if (item.first > merged.top().first) {
                merged.pop();
                merged.push(item);
            }
        }
    }
    int32_t k = static_cast<int32_t>(merged.size());
    for (int32_t pos = k - 1; pos >= 0; --pos) {
        out_scores[pos] = merged.top().first;
        out_idx[pos] = merged.top().second;
        merged.pop();
    }
}

SPH_EXPORT void sph4_search_batch_neon(
    const uint8_t* packed_db,
    const uint16_t* alpha_db,
    int32_t N,
    int32_t D,
    const float* Q_rot,
    int32_t B,
    int32_t top_k,
    int32_t n_threads,
    int32_t* out_idx,
    float* out_scores
) {
    const int32_t half = D >> 1;
    int32_t T = std::max(1, std::min(n_threads, B));

    std::vector<std::thread> threads;
    threads.reserve(T);
    for (int32_t t = 0; t < T; ++t) {
        int32_t b0 = (B * t) / T;
        int32_t b1 = (B * (t + 1)) / T;
        threads.emplace_back([&, b0, b1]() {
            std::vector<int8_t> q_lo(half), q_hi(half);
            for (int32_t b = b0; b < b1; ++b) {
                float q_scale = 1.0f;
                prepare_query_i8_split(Q_rot + static_cast<size_t>(b) * D, D, q_lo.data(), q_hi.data(), q_scale);
                const float gscale = q_scale * kLutI8InvScale;
                std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MinCmp> pq;
                for (int32_t i = 0; i < N; ++i) {
                    const uint8_t* row = packed_db + static_cast<size_t>(i) * half;
                    int32_t idot = dot_sph4_i8(row, q_lo.data(), q_hi.data(), half);
                    float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha_db[i]) * gscale);
                    if (static_cast<int32_t>(pq.size()) < top_k) {
                        pq.emplace(sc, i);
                    } else if (sc > pq.top().first) {
                        pq.pop();
                        pq.emplace(sc, i);
                    }
                }
                int32_t* oidx = out_idx + static_cast<size_t>(b) * top_k;
                float* osc = out_scores + static_cast<size_t>(b) * top_k;
                int32_t k = static_cast<int32_t>(pq.size());
                for (int32_t pos = k - 1; pos >= 0; --pos) {
                    osc[pos] = pq.top().first;
                    oidx[pos] = pq.top().second;
                    pq.pop();
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}

SPH_EXPORT void sph4_rerank_candidates_neon(
    const uint8_t* packed_db,
    const uint16_t* alpha_db,
    int32_t D,
    const float* q_rot,
    const int32_t* cand_idx,
    int32_t M,
    int32_t top_k,
    int32_t* out_idx,
    float* out_scores
) {
    const int32_t half = D >> 1;
    std::vector<int8_t> q_lo(half), q_hi(half);
    float q_scale = 1.0f;
    prepare_query_i8_split(q_rot, D, q_lo.data(), q_hi.data(), q_scale);
    const float gscale = q_scale * kLutI8InvScale;

    std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MinCmp> pq;
    const int32_t k_lim = std::min(top_k, M);
    for (int32_t c = 0; c < M; ++c) {
        int32_t i = cand_idx[c];
        const uint8_t* row = packed_db + static_cast<size_t>(i) * half;
        int32_t idot = dot_sph4_i8(row, q_lo.data(), q_hi.data(), half);
        float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha_db[i]) * gscale);
        if (static_cast<int32_t>(pq.size()) < k_lim) {
            pq.emplace(sc, i);
        } else if (sc > pq.top().first) {
            pq.pop();
            pq.emplace(sc, i);
        }
    }
    int32_t k = static_cast<int32_t>(pq.size());
    for (int32_t pos = k - 1; pos >= 0; --pos) {
        out_scores[pos] = pq.top().first;
        out_idx[pos] = pq.top().second;
        pq.pop();
    }
}

SPH_EXPORT void sph1_shortlist_neon(
    const uint8_t* packed1_db,
    const uint16_t* alpha1_db,
    int32_t N,
    int32_t D,
    const uint8_t* q_packed1,
    int32_t top_k,
    int32_t n_threads,
    int32_t* out_idx,
    float* out_scores
) {
    const int32_t n_bytes = D >> 3;
    int32_t T = std::max(1, std::min(n_threads, 16));
    std::vector<std::vector<ScoreIdx>> locals(T);
    std::vector<std::thread> threads;
    threads.reserve(T);
    for (int32_t t = 0; t < T; ++t) {
        int32_t i0 = (static_cast<int64_t>(N) * t) / T;
        int32_t i1 = (static_cast<int64_t>(N) * (t + 1)) / T;
        threads.emplace_back([&, t, i0, i1]() {
            std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MinCmp> pq;
            for (int32_t i = i0; i < i1; ++i) {
                int32_t ham = hamming_match_1bit(
                    packed1_db + static_cast<size_t>(i) * n_bytes,
                    q_packed1,
                    n_bytes
                );
                float sc = static_cast<float>(D - 2 * ham) * fp16_bits_to_f32(alpha1_db[i]);
                if (static_cast<int32_t>(pq.size()) < top_k) {
                    pq.emplace(sc, i);
                } else if (sc > pq.top().first) {
                    pq.pop();
                    pq.emplace(sc, i);
                }
            }
            locals[t].reserve(pq.size());
            while (!pq.empty()) {
                locals[t].push_back(pq.top());
                pq.pop();
            }
        });
    }
    for (auto& th : threads) th.join();
    std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MinCmp> merged;
    for (int32_t t = 0; t < T; ++t) {
        for (const auto& item : locals[t]) {
            if (static_cast<int32_t>(merged.size()) < top_k) {
                merged.push(item);
            } else if (item.first > merged.top().first) {
                merged.pop();
                merged.push(item);
            }
        }
    }
    int32_t k = static_cast<int32_t>(merged.size());
    for (int32_t pos = k - 1; pos >= 0; --pos) {
        out_scores[pos] = merged.top().first;
        out_idx[pos] = merged.top().second;
        merged.pop();
    }
}

SPH_EXPORT void sph1_to_sph4_cascade_neon(
    const uint8_t* packed1_db,
    const uint16_t* alpha1_db,
    const uint8_t* packed4_db,
    const uint16_t* alpha4_db,
    int32_t N,
    int32_t D,
    const uint8_t* q_packed1,
    const float* q_rot,
    int32_t M_shortlist,
    int32_t top_k,
    int32_t n_threads,
    int32_t* out_idx,
    float* out_scores
) {
    int32_t M = std::min(M_shortlist, N);
    std::vector<int32_t> cand_idx(M);
    std::vector<float> cand_sc(M);
    sph1_shortlist_neon(packed1_db, alpha1_db, N, D, q_packed1, M, n_threads, cand_idx.data(), cand_sc.data());
    sph4_rerank_candidates_neon(packed4_db, alpha4_db, D, q_rot, cand_idx.data(), M, top_k, out_idx, out_scores);
}

SPH_EXPORT void fp32_search_neon(
    const float* db,
    int32_t N,
    int32_t D,
    const float* q,
    int32_t top_k,
    int32_t n_threads,
    int32_t* out_idx,
    float* out_scores
) {
    int32_t T = std::max(1, std::min(n_threads, 16));
    std::vector<std::vector<ScoreIdx>> locals(T);
    std::vector<std::thread> threads;
    threads.reserve(T);
    for (int32_t t = 0; t < T; ++t) {
        int32_t i0 = (static_cast<int64_t>(N) * t) / T;
        int32_t i1 = (static_cast<int64_t>(N) * (t + 1)) / T;
        threads.emplace_back([&, t, i0, i1]() {
            std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MinCmp> pq;
            for (int32_t i = i0; i < i1; ++i) {
                float sc = dot_fp32(db + static_cast<size_t>(i) * D, q, D);
                if (static_cast<int32_t>(pq.size()) < top_k) {
                    pq.emplace(sc, i);
                } else if (sc > pq.top().first) {
                    pq.pop();
                    pq.emplace(sc, i);
                }
            }
            locals[t].reserve(pq.size());
            while (!pq.empty()) {
                locals[t].push_back(pq.top());
                pq.pop();
            }
        });
    }
    for (auto& th : threads) th.join();
    std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, MinCmp> merged;
    for (int32_t t = 0; t < T; ++t) {
        for (const auto& item : locals[t]) {
            if (static_cast<int32_t>(merged.size()) < top_k) {
                merged.push(item);
            } else if (item.first > merged.top().first) {
                merged.pop();
                merged.push(item);
            }
        }
    }
    int32_t k = static_cast<int32_t>(merged.size());
    for (int32_t pos = k - 1; pos >= 0; --pos) {
        out_scores[pos] = merged.top().first;
        out_idx[pos] = merged.top().second;
        merged.pop();
    }
}

} // extern "C"
