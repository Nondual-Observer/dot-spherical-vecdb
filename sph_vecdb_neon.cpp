// sph_vecdb_neon.cpp
// =============================================================================
// Universal Native C++17 Zero-Unpack Spherical Vector Search Engine (v2.2)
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
#include <cfloat>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
  #include <intrin.h>
#endif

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
            int32_t e = 1;
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                --e;
            }
            frac &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 112) << 23) | (frac << 13);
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

#if !defined(SPH_BACKEND_NEON)
inline int popcount_u64(uint64_t x) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}
#endif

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
        float val = std::isfinite(q_rot[j]) ? q_rot[j] : 0.0f;
        float a = std::fabs(val);
        if (a > max_abs) max_abs = a;
    }
    out_q_scale = max_abs / 127.0f;
    float inv_s = 127.0f / max_abs;
    const int half = dim >> 1;
    for (int j = 0; j < half; ++j) {
        float f0 = std::isfinite(q_rot[2 * j]) ? (q_rot[2 * j] * inv_s) : 0.0f;
        float f1 = std::isfinite(q_rot[2 * j + 1]) ? (q_rot[2 * j + 1] * inv_s) : 0.0f;
        int v0 = static_cast<int>(std::lrintf(f0));
        int v1 = static_cast<int>(std::lrintf(f1));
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

// Strict weak ordering with deterministic index tie-breaker (prefers smaller ID on equal score).
// Puts the WORST kept element (smallest score, or largest ID on tie) at `pq.top()`.
inline bool is_better_candidate(const ScoreIdx& a, const ScoreIdx& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
}

struct WorstOnTopCmp {
    bool operator()(const ScoreIdx& a, const ScoreIdx& b) const {
        return is_better_candidate(a, b);
    }
};

using TopKQueue = std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, WorstOnTopCmp>;

inline void push_topk_safe(TopKQueue& pq, int32_t top_k, float sc, int32_t idx) {
    if (std::isnan(sc)) return;
    ScoreIdx cand{sc, idx};
    if (static_cast<int32_t>(pq.size()) < top_k) {
        pq.push(cand);
    } else if (is_better_candidate(cand, pq.top())) {
        pq.pop();
        pq.push(cand);
    }
}

inline void drain_topk_padded(TopKQueue& pq, int32_t k_eff, int32_t* out_idx, float* out_scores) {
    int32_t k = static_cast<int32_t>(pq.size());
    if (k > k_eff) {
        while (static_cast<int32_t>(pq.size()) > k_eff) pq.pop();
        k = k_eff;
    }
    for (int32_t pos = k - 1; pos >= 0; --pos) {
        out_scores[pos] = pq.top().first;
        out_idx[pos] = pq.top().second;
        pq.pop();
    }
    for (int32_t pos = k; pos < k_eff; ++pos) {
        out_idx[pos] = -1;
        out_scores[pos] = -std::numeric_limits<float>::infinity();
    }
}

// Persistent RAII ThreadPool eliminating per-query OS thread spawn overhead.
// Serialize concurrent `parallel_for` callers via `dispatch_mtx_` so nested or
// multi-caller invokes are 100% race-free under TSan and exception-safe.
class SphThreadPool {
public:
    static SphThreadPool& instance() {
        static SphThreadPool pool;
        return pool;
    }

    ~SphThreadPool() {
        {
            std::lock_guard<std::mutex> dlk(dispatch_mtx_);
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void parallel_for(int32_t n_tasks, const std::function<void(int32_t)>& fn) {
        if (n_tasks <= 1) {
            if (n_tasks == 1) fn(0);
            return;
        }
        std::lock_guard<std::mutex> dispatch_lock(dispatch_mtx_);
        std::exception_ptr first_exc = nullptr;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            const int32_t needed = n_tasks - 1;
            const int32_t cur = static_cast<int32_t>(workers_.size());
            if (cur < needed) {
                const uint64_t init_gen = gen_;
                for (int32_t id = cur; id < needed; ++id) {
                    workers_.emplace_back([this, id, init_gen]() { worker_loop(id, init_gen); });
                }
            }
            task_fn_ = &fn;
            worker_exc_ = nullptr;
            active_workers_ = needed;
            pending_ = needed;
            ++gen_;
        }
        cv_work_.notify_all();

        // Caller thread executes slice 0 directly, catching exceptions so workers always join cleanly
        try {
            fn(0);
        } catch (...) {
            first_exc = std::current_exception();
        }

        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return pending_ == 0; });
            task_fn_ = nullptr;
            if (!first_exc && worker_exc_) {
                first_exc = worker_exc_;
            }
            worker_exc_ = nullptr;
        }
        if (first_exc) {
            std::rethrow_exception(first_exc);
        }
    }

private:
    SphThreadPool() = default;

    void worker_loop(int32_t worker_id, uint64_t seen_gen) {
        std::unique_lock<std::mutex> lk(mtx_);
        while (true) {
            cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
            if (stop_) return;
            seen_gen = gen_;
            if (worker_id < active_workers_ && task_fn_ != nullptr) {
                const auto* fn = task_fn_;
                int32_t slice = worker_id + 1;
                lk.unlock();
                std::exception_ptr local_exc = nullptr;
                try {
                    (*fn)(slice);
                } catch (...) {
                    local_exc = std::current_exception();
                }
                lk.lock();
                if (local_exc && !worker_exc_) {
                    worker_exc_ = local_exc;
                }
                if (--pending_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(int32_t)>* task_fn_ = nullptr;
    std::exception_ptr worker_exc_ = nullptr;
    uint64_t gen_ = 0;
    int32_t active_workers_ = 0;
    int32_t pending_ = 0;
    bool stop_ = false;
};

inline void fwht_radix4_slice_f32(float* __restrict__ v, int32_t p, float scale) {
    int32_t h = 1;
    while ((h << 2) <= p) {
        const int32_t step = h << 2;
        for (int32_t i = 0; i < p; i += step) {
            float* b0 = v + i;
            float* b1 = b0 + h;
            float* b2 = b0 + 2 * h;
            float* b3 = b0 + 3 * h;
            for (int32_t j = 0; j < h; ++j) {
                float x0 = b0[j], x1 = b1[j], x2 = b2[j], x3 = b3[j];
                float t0 = x0 + x1, t1 = x0 - x1;
                float t2 = x2 + x3, t3 = x2 - x3;
                b0[j] = t0 + t2;
                b1[j] = t1 + t3;
                b2[j] = t0 - t2;
                b3[j] = t1 - t3;
            }
        }
        h = step;
    }
    if (h < p) {
        const int32_t step = h << 1;
        for (int32_t i = 0; i < p; i += step) {
            float* b0 = v + i;
            float* b1 = b0 + h;
            for (int32_t j = 0; j < h; ++j) {
                float x0 = b0[j], x1 = b1[j];
                b0[j] = x0 + x1;
                b1[j] = x0 - x1;
            }
        }
    }
    for (int32_t i = 0; i < p; ++i) v[i] *= scale;
}

} // namespace

#include "sph_index_ext.hpp"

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

SPH_EXPORT void sph_fwht_batch_f32(
    float* data,         // [n_slices, p] modified in-place
    int32_t n_slices,
    int32_t p,
    int32_t n_threads
) {
    try {
        if (!data || n_slices <= 0 || p <= 1 || (p & (p - 1)) != 0) return;
        const float scale = 1.0f / std::sqrt(static_cast<float>(p));
        int32_t T = std::max<int32_t>(1, std::min<int32_t>(std::min<int32_t>(n_threads, 16), n_slices / 64 + 1));
        if (T <= 1) {
            for (int32_t s = 0; s < n_slices; ++s) {
                fwht_radix4_slice_f32(data + static_cast<size_t>(s) * p, p, scale);
            }
            return;
        }
        SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t s0 = static_cast<int32_t>((static_cast<int64_t>(n_slices) * t) / T);
            int32_t s1 = static_cast<int32_t>((static_cast<int64_t>(n_slices) * (t + 1)) / T);
            for (int32_t s = s0; s < s1; ++s) {
                fwht_radix4_slice_f32(data + static_cast<size_t>(s) * p, p, scale);
            }
        });
    } catch (...) {
    }
}

SPH_EXPORT void sph4_pack_codes(
    const uint8_t* codes,
    uint8_t* packed,
    int32_t N,
    int32_t D
) {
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

SPH_EXPORT void sph4_search_apl_neon(
    const uint8_t* packed_db,  // [N, D/2]
    const uint16_t* alpha_db,  // [N] IEEE-754 binary16
    const uint16_t* beta_db,   // [N] optional APL longitudinal projection (nullptr if disabled)
    float bq_f32,              // query longitudinal projection <q_hat, mu> (0 if disabled)
    float rq_perp,             // query transverse norm sqrt(1 - bq^2) (1 if disabled)
    int32_t N,
    int32_t D,
    const float* q_rot,        // [D]
    int32_t top_k,
    int32_t n_threads,
    int32_t* out_idx,          // [min(top_k, N)]
    float* out_scores          // [min(top_k, N)]
) {
    try {
        if (!packed_db || !alpha_db || !q_rot || !out_idx || !out_scores ||
            N <= 0 || D <= 0 || (D & 1) != 0 || top_k <= 0) {
            return;
        }
        if (!std::isfinite(bq_f32)) bq_f32 = 0.0f;
        if (!std::isfinite(rq_perp)) rq_perp = 1.0f;
        const int32_t k_eff = std::min(top_k, N);
        const int32_t half = D >> 1;
        std::vector<int8_t> q_lo(half), q_hi(half);
        float q_scale = 1.0f;
        prepare_query_i8_split(q_rot, D, q_lo.data(), q_hi.data(), q_scale);
        const float global_scale = q_scale * kLutI8InvScale * rq_perp;
        const bool has_apl = (beta_db != nullptr);

        if (n_threads <= 1 || N < 4096) {
            TopKQueue pq;
            for (int32_t i = 0; i < N; ++i) {
                const uint8_t* row = packed_db + static_cast<size_t>(i) * half;
                int32_t idot = dot_sph4_i8(row, q_lo.data(), q_hi.data(), half);
                float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha_db[i]) * global_scale);
                if (has_apl) {
                    sc += bq_f32 * fp16_bits_to_f32(beta_db[i]);
                }
                push_topk_safe(pq, k_eff, sc, i);
            }
            drain_topk_padded(pq, k_eff, out_idx, out_scores);
            return;
        }

        int32_t T = std::min<int32_t>(std::max<int32_t>(1, n_threads), 16);
        std::vector<std::vector<ScoreIdx>> locals(T);
        const int8_t* qlp = q_lo.data();
        const int8_t* qhp = q_hi.data();

        SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            TopKQueue pq;
            for (int32_t i = i0; i < i1; ++i) {
                const uint8_t* row = packed_db + static_cast<size_t>(i) * half;
                int32_t idot = dot_sph4_i8(row, qlp, qhp, half);
                float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha_db[i]) * global_scale);
                if (has_apl) {
                    sc += bq_f32 * fp16_bits_to_f32(beta_db[i]);
                }
                push_topk_safe(pq, k_eff, sc, i);
            }
            locals[t].reserve(pq.size());
            while (!pq.empty()) {
                locals[t].push_back(pq.top());
                pq.pop();
            }
        });

        TopKQueue merged;
        for (int32_t t = 0; t < T; ++t) {
            for (const auto& item : locals[t]) {
                push_topk_safe(merged, k_eff, item.first, item.second);
            }
        }
        drain_topk_padded(merged, k_eff, out_idx, out_scores);
    } catch (...) {
    }
}

SPH_EXPORT void sph4_search_neon(
    const uint8_t* packed_db,
    const uint16_t* alpha_db,
    int32_t N,
    int32_t D,
    const float* q_rot,
    int32_t top_k,
    int32_t n_threads,
    int32_t* out_idx,
    float* out_scores
) {
    sph4_search_apl_neon(
        packed_db, alpha_db, nullptr, 0.0f, 1.0f,
        N, D, q_rot, top_k, n_threads, out_idx, out_scores
    );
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
    try {
        if (!packed_db || !alpha_db || !Q_rot || !out_idx || !out_scores ||
            N <= 0 || D <= 0 || (D & 1) != 0 || B <= 0 || top_k <= 0) {
            return;
        }
        const int32_t k_eff = std::min(top_k, N);
        const int32_t half = D >> 1;
        int32_t T = std::max<int32_t>(1, std::min<int32_t>(std::min<int32_t>(n_threads, 16), B));

        SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t b0 = static_cast<int32_t>((static_cast<int64_t>(B) * t) / T);
            int32_t b1 = static_cast<int32_t>((static_cast<int64_t>(B) * (t + 1)) / T);
            std::vector<int8_t> q_lo(half), q_hi(half);
            for (int32_t b = b0; b < b1; ++b) {
                float q_scale = 1.0f;
                prepare_query_i8_split(Q_rot + static_cast<size_t>(b) * D, D, q_lo.data(), q_hi.data(), q_scale);
                const float gscale = q_scale * kLutI8InvScale;
                TopKQueue pq;
                for (int32_t i = 0; i < N; ++i) {
                    const uint8_t* row = packed_db + static_cast<size_t>(i) * half;
                    int32_t idot = dot_sph4_i8(row, q_lo.data(), q_hi.data(), half);
                    float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha_db[i]) * gscale);
                    push_topk_safe(pq, k_eff, sc, i);
                }
                drain_topk_padded(
                    pq, k_eff,
                    out_idx + static_cast<size_t>(b) * k_eff,
                    out_scores + static_cast<size_t>(b) * k_eff
                );
            }
        });
    } catch (...) {
    }
}

SPH_EXPORT void sph4_rerank_candidates_apl_neon(
    const uint8_t* packed_db,
    const uint16_t* alpha_db,
    const uint16_t* beta_db,
    float bq_f32,
    float rq_perp,
    int32_t N,
    int32_t D,
    const float* q_rot,
    const int32_t* cand_idx,
    int32_t M,
    int32_t top_k,
    int32_t* out_idx,
    float* out_scores
) {
    try {
        if (!packed_db || !alpha_db || !q_rot || !cand_idx || !out_idx || !out_scores ||
            N <= 0 || D <= 0 || (D & 1) != 0 || M <= 0 || top_k <= 0) {
            return;
        }
        if (!std::isfinite(bq_f32)) bq_f32 = 0.0f;
        if (!std::isfinite(rq_perp)) rq_perp = 1.0f;
        const int32_t half = D >> 1;
        std::vector<int8_t> q_lo(half), q_hi(half);
        float q_scale = 1.0f;
        prepare_query_i8_split(q_rot, D, q_lo.data(), q_hi.data(), q_scale);
        const float gscale = q_scale * kLutI8InvScale * rq_perp;
        const bool has_apl = (beta_db != nullptr);

        // Deduplicate & bounds-filter candidate IDs so callers never receive duplicate top-k rows
        std::vector<int32_t> uniq;
        uniq.reserve(static_cast<size_t>(M));
        for (int32_t c = 0; c < M; ++c) {
            int32_t i = cand_idx[c];
            if (i >= 0 && i < N) uniq.push_back(i);
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

        TopKQueue pq;
        const int32_t k_lim = std::min(top_k, M);
        for (int32_t i : uniq) {
            const uint8_t* row = packed_db + static_cast<size_t>(i) * half;
            int32_t idot = dot_sph4_i8(row, q_lo.data(), q_hi.data(), half);
            float sc = static_cast<float>(idot) * (fp16_bits_to_f32(alpha_db[i]) * gscale);
            if (has_apl) sc += bq_f32 * fp16_bits_to_f32(beta_db[i]);
            push_topk_safe(pq, k_lim, sc, i);
        }
        drain_topk_padded(pq, k_lim, out_idx, out_scores);
    } catch (...) {
    }
}

SPH_EXPORT void sph4_rerank_candidates_safe_neon(
    const uint8_t* packed_db,
    const uint16_t* alpha_db,
    int32_t N,
    int32_t D,
    const float* q_rot,
    const int32_t* cand_idx,
    int32_t M,
    int32_t top_k,
    int32_t* out_idx,
    float* out_scores
) {
    sph4_rerank_candidates_apl_neon(
        packed_db, alpha_db, nullptr, 0.0f, 1.0f,
        N, D, q_rot, cand_idx, M, top_k, out_idx, out_scores
    );
}

// Backward-compatible v2.1 symbol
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
    sph4_rerank_candidates_apl_neon(
        packed_db, alpha_db, nullptr, 0.0f, 1.0f,
        INT32_MAX, D, q_rot, cand_idx, M, top_k, out_idx, out_scores
    );
}

SPH_EXPORT void sph1_shortlist_apl_neon(
    const uint8_t* packed1_db,
    const uint16_t* alpha1_db,
    const uint16_t* beta_db,
    float bq_f32,
    float rq_perp,
    int32_t N,
    int32_t D,
    const uint8_t* q_packed1,
    int32_t top_k,
    int32_t n_threads,
    int32_t* out_idx,
    float* out_scores
) {
    try {
        if (!packed1_db || !alpha1_db || !q_packed1 || !out_idx || !out_scores ||
            N <= 0 || D <= 0 || (D & 7) != 0 || top_k <= 0) {
            return;
        }
        if (!std::isfinite(bq_f32)) bq_f32 = 0.0f;
        if (!std::isfinite(rq_perp)) rq_perp = 1.0f;
        const int32_t k_eff = std::min(top_k, N);
        const int32_t n_bytes = D >> 3;
        const bool has_apl = (beta_db != nullptr);
        int32_t T = (n_threads <= 1 || N < 4096) ? 1 : std::min<int32_t>(n_threads, 16);
        std::vector<std::vector<ScoreIdx>> locals(T);

        SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            TopKQueue pq;
            for (int32_t i = i0; i < i1; ++i) {
                int32_t ham = hamming_match_1bit(
                    packed1_db + static_cast<size_t>(i) * n_bytes,
                    q_packed1,
                    n_bytes
                );
                float sc = static_cast<float>(D - 2 * ham) * fp16_bits_to_f32(alpha1_db[i]) * rq_perp;
                if (has_apl) sc += bq_f32 * fp16_bits_to_f32(beta_db[i]);
                push_topk_safe(pq, k_eff, sc, i);
            }
            locals[t].reserve(pq.size());
            while (!pq.empty()) {
                locals[t].push_back(pq.top());
                pq.pop();
            }
        });

        TopKQueue merged;
        for (int32_t t = 0; t < T; ++t) {
            for (const auto& item : locals[t]) {
                push_topk_safe(merged, k_eff, item.first, item.second);
            }
        }
        drain_topk_padded(merged, k_eff, out_idx, out_scores);
    } catch (...) {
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
    sph1_shortlist_apl_neon(
        packed1_db, alpha1_db, nullptr, 0.0f, 1.0f,
        N, D, q_packed1, top_k, n_threads, out_idx, out_scores
    );
}

SPH_EXPORT void sph1_to_sph4_cascade_apl_neon(
    const uint8_t* packed1_db,
    const uint16_t* alpha1_db,
    const uint8_t* packed4_db,
    const uint16_t* alpha4_db,
    const uint16_t* beta_db,
    float bq_f32,
    float rq_perp,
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
    try {
        if (!packed1_db || !alpha1_db || !packed4_db || !alpha4_db || !q_packed1 || !q_rot ||
            !out_idx || !out_scores || N <= 0 || D <= 0 || (D & 7) != 0 || M_shortlist <= 0 || top_k <= 0) {
            return;
        }
        const int32_t k_eff = std::min(top_k, N);
        const int32_t M = std::max(k_eff, std::min(M_shortlist, N));
        std::vector<int32_t> cand_idx(M, -1);
        std::vector<float> cand_sc(M, -std::numeric_limits<float>::infinity());
        sph1_shortlist_apl_neon(
            packed1_db, alpha1_db, beta_db, bq_f32, rq_perp,
            N, D, q_packed1, M, n_threads, cand_idx.data(), cand_sc.data()
        );
        sph4_rerank_candidates_apl_neon(
            packed4_db, alpha4_db, beta_db, bq_f32, rq_perp,
            N, D, q_rot, cand_idx.data(), M, k_eff, out_idx, out_scores
        );
    } catch (...) {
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
    sph1_to_sph4_cascade_apl_neon(
        packed1_db, alpha1_db, packed4_db, alpha4_db, nullptr, 0.0f, 1.0f,
        N, D, q_packed1, q_rot, M_shortlist, top_k, n_threads, out_idx, out_scores
    );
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
    try {
        if (!db || !q || !out_idx || !out_scores || N <= 0 || D <= 0 || top_k <= 0) return;
        const int32_t k_eff = std::min(top_k, N);
        int32_t T = (n_threads <= 1 || N < 4096) ? 1 : std::min<int32_t>(n_threads, 16);
        std::vector<std::vector<ScoreIdx>> locals(T);

        SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            TopKQueue pq;
            for (int32_t i = i0; i < i1; ++i) {
                float sc = dot_fp32(db + static_cast<size_t>(i) * D, q, D);
                push_topk_safe(pq, k_eff, sc, i);
            }
            locals[t].reserve(pq.size());
            while (!pq.empty()) {
                locals[t].push_back(pq.top());
                pq.pop();
            }
        });

        TopKQueue merged;
        for (int32_t t = 0; t < T; ++t) {
            for (const auto& item : locals[t]) {
                push_topk_safe(merged, k_eff, item.first, item.second);
            }
        }
        drain_topk_padded(merged, k_eff, out_idx, out_scores);
    } catch (...) {
    }
}

// =============================================================================
// Phase 2 C-ABI: Fast C++17 Batch Encoder, E8-240 Residual, IVF-Paley4 & HNSW-Paley4
// =============================================================================

SPH_EXPORT void sph_f32_to_fp16_batch(
    const float* src,
    uint16_t* dst,
    int64_t count,
    int32_t n_threads
) {
    try {
        if (!src || !dst || count <= 0) return;
        int32_t T = (n_threads <= 1 || count < 16384) ? 1 : std::min<int32_t>(n_threads, 16);
        SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int64_t i0 = (count * t) / T;
            int64_t i1 = (count * (t + 1)) / T;
            for (int64_t i = i0; i < i1; ++i) {
                dst[i] = sph_ext::f32_to_fp16_bits_clamped(src[i]);
            }
        });
    } catch (...) {
    }
}

// Fast multi-threaded C++17 4-bit (+ optional 1-bit) spherical encoder on rotated vectors Y [N, D]
SPH_EXPORT void sph4_quantize_rotated_batch(
    const float* y_rot,          // [N, D]
    const float* r_eff_f32,      // [N] r_perp * (mips ? orig_norm : 1.0f), 0.0f for zero vectors
    const float* lut16_f32,      // [16] codebook centroids
    int32_t N,
    int32_t D,
    int32_t build_1bit,
    int32_t n_threads,
    uint8_t* out_packed4,        // [N, D/2]
    uint16_t* out_alpha4_fp16,   // [N]
    float* out_alpha_unit_f32,   // [N] optional (can be nullptr)
    uint8_t* out_packed1,        // [N, D/8] optional (if build_1bit != 0)
    uint16_t* out_alpha1_fp16    // [N] optional (if build_1bit != 0)
) {
    try {
        if (!y_rot || !r_eff_f32 || !lut16_f32 || !out_packed4 || !out_alpha4_fp16 ||
            N <= 0 || D <= 0 || (D & 7) != 0) {
            return;
        }
        float mids[15];
        for (int k = 0; k < 15; ++k) {
            mids[k] = 0.5f * (lut16_f32[k] + lut16_f32[k + 1]);
        }
        const float sqrt_d = std::sqrt(static_cast<float>(D));
        const float inv_d = 1.0f / static_cast<float>(D);
        const int32_t half = D >> 1;
        const int32_t nb1 = D >> 3;
        const bool do_1b = (build_1bit != 0 && out_packed1 != nullptr && out_alpha1_fp16 != nullptr);

        int32_t T = (n_threads <= 1 || N < 512) ? 1 : std::min<int32_t>(n_threads, 16);
        SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            for (int32_t i = i0; i < i1; ++i) {
                const float* y = y_rot + static_cast<size_t>(i) * D;
                uint8_t* p4 = out_packed4 + static_cast<size_t>(i) * half;
                const float reff = (std::isfinite(r_eff_f32[i]) && r_eff_f32[i] > 0.0f) ? r_eff_f32[i] : 0.0f;
                float dot_yc = 0.0f;
                float dot_cc = 0.0f;

                for (int32_t j = 0; j < half; ++j) {
                    float y0 = std::isfinite(y[2 * j]) ? y[2 * j] : 0.0f;
                    float y1 = std::isfinite(y[2 * j + 1]) ? y[2 * j + 1] : 0.0f;
                    float z0 = y0 * sqrt_d;
                    float z1 = y1 * sqrt_d;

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
                    float v0 = lut16_f32[c0];
                    float v1 = lut16_f32[c1];
                    dot_yc += y0 * v0 + y1 * v1;
                    dot_cc += v0 * v0 + v1 * v1;
                }

                float a_unit = (dot_cc > 1e-12f && reff > 0.0f && std::isfinite(dot_yc)) ? (dot_yc / dot_cc) : 0.0f;
                if (out_alpha_unit_f32) out_alpha_unit_f32[i] = a_unit;
                out_alpha4_fp16[i] = sph_ext::f32_to_fp16_bits_clamped(a_unit * reff);

                if (do_1b) {
                    uint8_t* p1 = out_packed1 + static_cast<size_t>(i) * nb1;
                    float l1_sum = 0.0f;
                    for (int32_t b = 0; b < nb1; ++b) {
                        const float* yb = y + (b << 3);
                        uint8_t byte = 0;
                        for (int bit = 0; bit < 8; ++bit) {
                            float v = std::isfinite(yb[bit]) ? yb[bit] : 0.0f;
                            if (v >= 0.0f) {
                                byte |= static_cast<uint8_t>(1u << (7 - bit));
                                l1_sum += v;
                            } else {
                                l1_sum -= v;
                            }
                        }
                        p1[b] = byte;
                    }
                    float a1 = (reff > 0.0f && std::isfinite(l1_sum)) ? ((l1_sum * inv_d) * reff) : 0.0f;
                    out_alpha1_fp16[i] = sph_ext::f32_to_fp16_bits_clamped(a1);
                }
            }
        });
    } catch (...) {
    }
}

SPH_EXPORT void sph_e8_encode_residuals(
    const float* y_rot,         // [N, D] rotated transverse/unit vectors
    const uint8_t* packed4,     // [N, D/2]
    const float* alpha_unit_f32,// [N] unscaled LSQ alpha_unit (<y, C> / ||C||^2)
    const float* r_eff_f32,     // [N] r_perp * (mips ? orig_norm : 1)
    int32_t N,
    int32_t D,
    int32_t n_threads,
    uint8_t* out_e8_codes,      // [N, D/8]
    uint16_t* out_e8_alpha      // [N]
) {
    try {
        if (!y_rot || !packed4 || !alpha_unit_f32 || !r_eff_f32 || !out_e8_codes || !out_e8_alpha ||
            N <= 0 || D <= 0 || (D & 7) != 0) {
            return;
        }
        const int32_t half = D >> 1;
        const int32_t n_blk = D >> 3;
        int32_t T = (n_threads <= 1 || N < 256) ? 1 : std::min<int32_t>(n_threads, 16);
        SphThreadPool::instance().parallel_for(T, [&](int32_t t) {
            int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            std::vector<float> res(static_cast<size_t>(D));
            for (int32_t i = i0; i < i1; ++i) {
                const float* y = y_rot + static_cast<size_t>(i) * D;
                const uint8_t* p4 = packed4 + static_cast<size_t>(i) * half;
                const float reff = (std::isfinite(r_eff_f32[i]) && r_eff_f32[i] > 0.0f) ? r_eff_f32[i] : 0.0f;
                const float a_u = (std::isfinite(alpha_unit_f32[i]) ? alpha_unit_f32[i] : 0.0f) * kLutI8InvScale;
                for (int32_t j = 0; j < half; ++j) {
                    uint8_t b = p4[j];
                    float y0 = std::isfinite(y[2 * j]) ? y[2 * j] : 0.0f;
                    float y1 = std::isfinite(y[2 * j + 1]) ? y[2 * j + 1] : 0.0f;
                    res[static_cast<size_t>(2 * j)]     = y0 - a_u * static_cast<float>(kLloyd4LutI8[b & 0x0F]);
                    res[static_cast<size_t>(2 * j + 1)] = y1 - a_u * static_cast<float>(kLloyd4LutI8[b >> 4]);
                }
                uint8_t* dst = out_e8_codes + static_cast<size_t>(i) * n_blk;
                float sum_dot = 0.0f;
                for (int32_t blk = 0; blk < n_blk; ++blk) {
                    float dv = 0.0f;
                    dst[blk] = sph_ext::e8_nearest_root_8d(res.data() + (blk << 3), dv);
                    sum_dot += dv;
                }
                out_e8_alpha[i] = sph_ext::f32_to_fp16_bits_clamped((sum_dot / static_cast<float>(n_blk)) * reff);
            }
        });
    } catch (...) {
    }
}

// --- SphIvfIndex C-ABI ---
SPH_EXPORT void* sph_ivf_create(int32_t dim, int32_t nlist, uint32_t flags) {
    try {
        if (dim <= 0 || (dim & 7) != 0 || nlist <= 0) return nullptr;
        return new sph_ext::SphIvfIndex(dim, nlist, flags);
    } catch (...) {
        return nullptr;
    }
}

SPH_EXPORT void sph_ivf_destroy(void* handle) {
    delete static_cast<sph_ext::SphIvfIndex*>(handle);
}

SPH_EXPORT int32_t sph_ivf_ntotal(const void* handle) {
    if (!handle) return 0;
    return static_cast<const sph_ext::SphIvfIndex*>(handle)->ntotal;
}

SPH_EXPORT int32_t sph_ivf_nlist(const void* handle) {
    if (!handle) return 0;
    return static_cast<const sph_ext::SphIvfIndex*>(handle)->nlist;
}

SPH_EXPORT uint64_t sph_ivf_ram_bytes(const void* handle) {
    if (!handle) return 0;
    return static_cast<const sph_ext::SphIvfIndex*>(handle)->ram_bytes();
}

SPH_EXPORT void sph_ivf_train(
    void* handle,
    const float* train_rot,
    int32_t n_train,
    int32_t n_iters,
    uint32_t seed,
    int32_t n_threads
) {
    try {
        if (!handle) return;
        static_cast<sph_ext::SphIvfIndex*>(handle)->train(train_rot, n_train, n_iters, seed, n_threads);
    } catch (...) {
    }
}

SPH_EXPORT void sph_ivf_add_batch(
    void* handle,
    const float* y_rot,
    const uint8_t* packed4,
    const uint16_t* alpha4,
    const uint16_t* beta_apl,
    const uint8_t* packed1,
    const uint16_t* alpha1,
    const uint8_t* e8_res,
    const uint16_t* alpha_e8,
    const uint16_t* raw_fp16,
    int32_t N,
    int32_t n_threads
) {
    try {
        if (!handle) return;
        static_cast<sph_ext::SphIvfIndex*>(handle)->add_batch(
            y_rot, packed4, alpha4, beta_apl, packed1, alpha1, e8_res, alpha_e8, raw_fp16, N, n_threads
        );
    } catch (...) {
    }
}

SPH_EXPORT void sph_ivf_search(
    const void* handle,
    const float* q_rot,
    const uint8_t* q_packed1,
    const float* q_raw,
    float bq_f32,
    float rq_perp,
    int32_t nprobe,
    int32_t top_k,
    int32_t prefilter_1bit_m,
    int32_t rerank_k,
    int32_t n_threads,
    int32_t* out_idx,
    float* out_scores
) {
    try {
        if (!handle) return;
        static_cast<const sph_ext::SphIvfIndex*>(handle)->search_one(
            q_rot, q_packed1, q_raw, bq_f32, rq_perp,
            nprobe, top_k, prefilter_1bit_m, rerank_k, n_threads, out_idx, out_scores
        );
    } catch (...) {
    }
}

SPH_EXPORT void sph_ivf_search_batch(
    const void* handle,
    const float* Q_rot,       // [B, D]
    const uint8_t* Q_packed1, // [B, D/8] or nullptr
    const float* Q_raw,       // [B, D] or nullptr
    const float* bq_arr,      // [B] or nullptr
    const float* rq_arr,      // [B] or nullptr
    int32_t B,
    int32_t nprobe,
    int32_t top_k,
    int32_t prefilter_1bit_m,
    int32_t rerank_k,
    int32_t n_threads,
    int32_t* out_idx,         // [B, min(top_k, ntotal)]
    float* out_scores         // [B, min(top_k, ntotal)]
) {
    try {
        if (!handle || !Q_rot || !out_idx || !out_scores || B <= 0 || top_k <= 0) return;
        const auto* idx = static_cast<const sph_ext::SphIvfIndex*>(handle);
        if (idx->ntotal <= 0) return;
        const int32_t D = idx->dim;
        const int32_t nb1 = D >> 3;
        const int32_t k_eff = std::min(top_k, idx->ntotal);
        if (B == 1) {
            idx->search_one(
                Q_rot,
                Q_packed1,
                Q_raw,
                bq_arr ? bq_arr[0] : 0.0f,
                rq_arr ? rq_arr[0] : 1.0f,
                nprobe, k_eff, prefilter_1bit_m, rerank_k, n_threads, out_idx, out_scores
            );
            return;
        }
        int32_t T = std::max<int32_t>(1, std::min<int32_t>(std::min<int32_t>(n_threads, 16), B));
        std::atomic<int32_t> next_b{0};
        SphThreadPool::instance().parallel_for(T, [&](int32_t) {
            while (true) {
                int32_t b = next_b.fetch_add(1, std::memory_order_relaxed);
                if (b >= B) break;
                idx->search_one(
                    Q_rot + static_cast<size_t>(b) * D,
                    Q_packed1 ? (Q_packed1 + static_cast<size_t>(b) * nb1) : nullptr,
                    Q_raw ? (Q_raw + static_cast<size_t>(b) * D) : nullptr,
                    bq_arr ? bq_arr[b] : 0.0f,
                    rq_arr ? rq_arr[b] : 1.0f,
                    nprobe, k_eff, prefilter_1bit_m, rerank_k, 1,
                    out_idx + static_cast<size_t>(b) * k_eff,
                    out_scores + static_cast<size_t>(b) * k_eff
                );
            }
        });
    } catch (...) {
    }
}

SPH_EXPORT int32_t sph_ivf_save(const void* handle, const char* path) {
    try {
        if (!handle) return -1;
        return static_cast<const sph_ext::SphIvfIndex*>(handle)->save(path);
    } catch (...) {
        return -1;
    }
}

SPH_EXPORT void* sph_ivf_load(const char* path, int32_t* out_err) {
    try {
        int err = -1;
        auto* ptr = sph_ext::SphIvfIndex::load(path, &err);
        if (out_err) *out_err = static_cast<int32_t>(err);
        return ptr;
    } catch (...) {
        if (out_err) *out_err = -1;
        return nullptr;
    }
}

// --- SphHnswIndex C-ABI ---
SPH_EXPORT void* sph_hnsw_create(int32_t dim, int32_t M, int32_t ef_construction, uint32_t flags) {
    try {
        if (dim <= 0 || (dim & 7) != 0) return nullptr;
        return new sph_ext::SphHnswIndex(dim, M, ef_construction, flags);
    } catch (...) {
        return nullptr;
    }
}

SPH_EXPORT void sph_hnsw_destroy(void* handle) {
    delete static_cast<sph_ext::SphHnswIndex*>(handle);
}

SPH_EXPORT int32_t sph_hnsw_ntotal(const void* handle) {
    if (!handle) return 0;
    return static_cast<const sph_ext::SphHnswIndex*>(handle)->ntotal;
}

SPH_EXPORT uint64_t sph_hnsw_ram_bytes(const void* handle) {
    if (!handle) return 0;
    return static_cast<const sph_ext::SphHnswIndex*>(handle)->ram_bytes();
}

SPH_EXPORT void sph_hnsw_add_batch(
    void* handle,
    const uint8_t* packed4,
    const uint16_t* alpha4,
    const uint16_t* beta_apl,
    const uint8_t* e8_res,
    const uint16_t* alpha_e8,
    const uint16_t* raw_fp16,
    int32_t N,
    uint32_t seed,
    int32_t n_threads
) {
    try {
        if (!handle) return;
        static_cast<sph_ext::SphHnswIndex*>(handle)->add_batch(
            packed4, alpha4, beta_apl, e8_res, alpha_e8, raw_fp16, N, seed, n_threads
        );
    } catch (...) {
    }
}

SPH_EXPORT void sph_hnsw_search(
    const void* handle,
    const float* q_rot,
    const float* q_raw,
    float bq_f32,
    float rq_perp,
    int32_t ef_search,
    int32_t top_k,
    int32_t rerank_k,
    int32_t* out_idx,
    float* out_scores
) {
    try {
        if (!handle) return;
        thread_local sph_ext::VisitedTagTable tls_vis;
        static_cast<const sph_ext::SphHnswIndex*>(handle)->search_one(
            q_rot, q_raw, bq_f32, rq_perp, ef_search, top_k, rerank_k, tls_vis, out_idx, out_scores
        );
    } catch (...) {
    }
}

SPH_EXPORT void sph_hnsw_search_batch(
    const void* handle,
    const float* Q_rot,
    const float* Q_raw,
    const float* bq_arr,
    const float* rq_arr,
    int32_t B,
    int32_t ef_search,
    int32_t top_k,
    int32_t rerank_k,
    int32_t n_threads,
    int32_t* out_idx,
    float* out_scores
) {
    try {
        if (!handle || !Q_rot || !out_idx || !out_scores || B <= 0 || top_k <= 0) return;
        const auto* idx = static_cast<const sph_ext::SphHnswIndex*>(handle);
        if (idx->ntotal <= 0) return;
        const int32_t D = idx->dim;
        const int32_t k_eff = std::min(top_k, idx->ntotal);
        int32_t T = std::max<int32_t>(1, std::min<int32_t>(std::min<int32_t>(n_threads, 16), B));
        std::atomic<int32_t> next_b{0};
        SphThreadPool::instance().parallel_for(T, [&](int32_t) {
            sph_ext::VisitedTagTable vis;
            while (true) {
                int32_t b = next_b.fetch_add(1, std::memory_order_relaxed);
                if (b >= B) break;
                idx->search_one(
                    Q_rot + static_cast<size_t>(b) * D,
                    Q_raw ? (Q_raw + static_cast<size_t>(b) * D) : nullptr,
                    bq_arr ? bq_arr[b] : 0.0f,
                    rq_arr ? rq_arr[b] : 1.0f,
                    ef_search, k_eff, rerank_k, vis,
                    out_idx + static_cast<size_t>(b) * k_eff,
                    out_scores + static_cast<size_t>(b) * k_eff
                );
            }
        });
    } catch (...) {
    }
}

SPH_EXPORT int32_t sph_hnsw_save(const void* handle, const char* path) {
    try {
        if (!handle) return -1;
        return static_cast<const sph_ext::SphHnswIndex*>(handle)->save(path);
    } catch (...) {
        return -1;
    }
}

SPH_EXPORT void* sph_hnsw_load(const char* path, int32_t* out_err) {
    try {
        int err = -1;
        auto* ptr = sph_ext::SphHnswIndex::load(path, &err);
        if (out_err) *out_err = static_cast<int32_t>(err);
        return ptr;
    } catch (...) {
        if (out_err) *out_err = -1;
        return nullptr;
    }
}

} // extern "C"
