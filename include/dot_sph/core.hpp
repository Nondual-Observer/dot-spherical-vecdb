// include/dot_sph/core.hpp
// =============================================================================
// DOT Spherical VecDB Engine (v2.4.0 / SVDB3 Architecture)
// Core types, status codes, IEEE-754 binary16, SplitMix64, DualStore (RAM/mmap),
// deterministic Top-K priority queues, and selectivity-aware BitsetView.
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// Patent Pending: Russian Patent Application No. 2026138011 (priority 06.12.2026).
// =============================================================================
#pragma once

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
  #include <intrin.h>
  #if !defined(__clang__) && !defined(__restrict__)
    #define __restrict__ __restrict
  #endif
#endif

#if !defined(DOT_SPH_RUNTIME_DISPATCH)
  #if !defined(SPH_FORCE_PORTABLE) && !defined(_MSC_VER) && (defined(__aarch64__) || defined(_M_ARM64)) && \
      defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    #ifndef SPH_BACKEND_NEON
      #define SPH_BACKEND_NEON 1
    #endif
    #include <arm_neon.h>
  #elif !defined(SPH_FORCE_PORTABLE) && defined(__AVX2__)
    #ifndef SPH_BACKEND_AVX2
      #define SPH_BACKEND_AVX2 1
    #endif
    #include <immintrin.h>
  #else
    #ifndef SPH_BACKEND_PORTABLE
      #define SPH_BACKEND_PORTABLE 1
    #endif
  #endif
#endif

#if defined(_WIN32)
  #define SPH_EXPORT __declspec(dllexport)
#else
  #define SPH_EXPORT __attribute__((visibility("default")))
#endif

namespace dot_sph {

inline constexpr const char* kEngineVersion = "2.4.0";

#if defined(DOT_SPH_RUNTIME_DISPATCH)
const char* active_backend_name() noexcept;
#else
inline const char* active_backend_name() noexcept {
#if defined(SPH_BACKEND_NEON)
    return "arm64_neon_sdot";
#elif defined(SPH_BACKEND_AVX2)
    return "x86_64_avx2_pshufb";
#else
    return "portable_cpp17";
#endif
}
#endif

enum class Status : int32_t {
    kOk            =  0,
    kErrInvalidArg = -1,
    kErrChecksum   = -2,
    kErrCorrupt    = -3,
    kErrOutOfMem   = -4,
    kErrIo         = -5,
    kErrNotTrained = -6,
    kErrReadOnly   = -7,
    kErrInternal   = -8,
};

enum class Metric : uint32_t {
    kCosine = 0,
    kMips   = 1,
};

enum class SignMode : uint32_t {
    kNone       = 0,
    kSplitMix64 = 1,
    kCustom     = 2,
};

enum IndexFlags : uint32_t {
    kFlagUseApl      = 1u << 0,
    kFlagHas1Bit     = 1u << 1,
    kFlagHasE8       = 1u << 2,
    kFlagHasFp16     = 1u << 3,
    kFlagMips        = 1u << 4,
    kFlagLocalApl    = 1u << 5,
    kFlagCustomSigns = 1u << 6,
};

// Exact runtime Int8 SIMD register LUT (`kLloyd4LutI8 / 46.0f` = Gaussian Lloyd-Max)
inline constexpr int8_t kLloyd4LutI8[16] = {
    -126, -95, -74, -58, -43, -30, -18, -6,
       6,  18,  30,  43,  58,  74,  95, 126
};
inline constexpr float kLutI8InvScale = 1.0f / 46.0f;
inline constexpr int32_t kMaxSupportedDim = 65536;
inline constexpr int32_t kMaxNlist        = 262144;

// Dual-mode contiguous buffer: owns `std::vector<T>` in mutable RAM mode,
// or binds zero-copy to a 64B-aligned read-only `mmap` slice!
template <typename T>
class DualStore {
public:
    DualStore() = default;

    const T* data() const noexcept { return is_view_ ? view_ptr_ : owned_.data(); }
    T* mutable_data() noexcept { return is_view_ ? nullptr : owned_.data(); }
    size_t size() const noexcept { return is_view_ ? view_len_ : owned_.size(); }
    size_t byte_size() const noexcept { return size() * sizeof(T); }
    bool empty() const noexcept { return size() == 0; }
    bool is_view() const noexcept { return is_view_; }

    const T& operator[](size_t i) const noexcept { return data()[i]; }
    std::vector<T>& vec() noexcept { return owned_; }
    const std::vector<T>& vec() const noexcept { return owned_; }

    void bind_view(const T* ptr, size_t len) noexcept {
        owned_.clear();
        owned_.shrink_to_fit();
        view_ptr_ = ptr;
        view_len_ = len;
        is_view_ = true;
    }

    void clear() noexcept {
        owned_.clear();
        view_ptr_ = nullptr;
        view_len_ = 0;
        is_view_ = false;
    }

    void resize(size_t n, const T& val = T{}) {
        if (is_view_) {
            // Copy-on-write materialization so resize() on a mapped view never silently discards data.
            const size_t copy_n = std::min<size_t>(view_len_, n);
            std::vector<T> tmp(n, val);
            if (copy_n > 0 && view_ptr_ != nullptr) {
                std::memcpy(tmp.data(), view_ptr_, copy_n * sizeof(T));
            }
            owned_ = std::move(tmp);
            view_ptr_ = nullptr;
            view_len_ = 0;
            is_view_ = false;
            return;
        }
        owned_.resize(n, val);
    }

private:
    std::vector<T> owned_;
    const T* view_ptr_ = nullptr;
    size_t view_len_ = 0;
    bool is_view_ = false;
};

// Exact IEEE-754 binary16 <-> float32 conversions
inline float fp16_bits_to_f32(uint16_t h) noexcept {
#if defined(SPH_BACKEND_NEON) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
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
            while ((frac & 0x0400u) == 0) { frac <<= 1; --e; }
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

inline uint16_t f32_to_fp16_bits(float f) noexcept {
#if defined(SPH_BACKEND_NEON) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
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
        uint32_t q = mant >> shift;
        uint32_t rem = mant & ((half_bit << 1) - 1u);
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    if (exp >= 31) {
        return ((x & 0x7FFFFFFFu) > 0x7F800000u)
             ? static_cast<uint16_t>(sign | 0x7E00u)
             : static_cast<uint16_t>(sign | 0x7C00u);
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

inline uint16_t f32_to_fp16_bits_clamped(float f) noexcept {
    if (!std::isfinite(f)) return 0u;
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    return f32_to_fp16_bits(f);
}

inline bool all_finite_f32(const float* p, size_t n) noexcept {
    if (n == 0) return true;
    if (!p) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

// Bit manipulation & stateless SplitMix64 PRNG
// Portable SWAR popcount ensures baseline ISA compatibility (zero SIGILL on x86_64 without POPCNT).
inline int32_t popcount_u8(uint8_t x) noexcept {
    uint32_t v = static_cast<uint32_t>(x);
    v = v - ((v >> 1) & 0x55u);
    v = (v & 0x33u) + ((v >> 2) & 0x33u);
    return static_cast<int32_t>((v + (v >> 4)) & 0x0Fu);
}

inline int32_t popcount_u64(uint64_t x) noexcept {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int32_t>((x * 0x0101010101010101ULL) >> 56);
}

inline int32_t ctz_u64(uint64_t x) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<int32_t>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline double u01_from_u64(uint64_t h) noexcept {
    const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
    return (u < 1e-9) ? 1e-9 : u;
}

// Strict weak ordering with deterministic smaller-ID tie-breaker
using ScoreIdx = std::pair<float, int32_t>;

inline bool is_better_candidate(const ScoreIdx& a, const ScoreIdx& b) noexcept {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
}

struct WorstOnTopCmp {
    bool operator()(const ScoreIdx& a, const ScoreIdx& b) const noexcept {
        return is_better_candidate(a, b);
    }
};

using TopKQueue = std::priority_queue<ScoreIdx, std::vector<ScoreIdx>, WorstOnTopCmp>;

inline void push_topk_safe(TopKQueue& pq, int32_t top_k, float sc, int32_t idx) {
    if (top_k <= 0 || std::isnan(sc)) return;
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

// Unified bitset filter combining optional user `allow_bits` (1 = allowed)
// and internal `deleted_bits` (1 = tombstoned).
struct BitsetView {
    const uint64_t* allow_bits = nullptr;
    size_t allow_words = 0;
    const uint64_t* deleted_bits = nullptr;
    size_t deleted_words = 0;

    bool has_filter() const noexcept { return allow_bits != nullptr || deleted_bits != nullptr; }

    bool is_allowed(int32_t id) const noexcept {
        if (id < 0) return false;
        const size_t w = static_cast<size_t>(id) >> 6;
        const uint64_t mask = 1ULL << (static_cast<uint32_t>(id) & 63u);
        if (deleted_bits && w < deleted_words && (deleted_bits[w] & mask) != 0ULL) {
            return false;
        }
        if (allow_bits) {
            if (w >= allow_words || (allow_bits[w] & mask) == 0ULL) return false;
        }
        return true;
    }

    int32_t count_allowed(int32_t ntotal) const noexcept {
        if (ntotal <= 0) return 0;
        if (!has_filter()) return ntotal;
        const size_t n_full = static_cast<size_t>(ntotal) >> 6;
        const int32_t rem = ntotal & 63;
        int32_t cnt = 0;
        for (size_t w = 0; w < n_full; ++w) {
            uint64_t a = allow_bits ? ((w < allow_words) ? allow_bits[w] : 0ULL) : ~0ULL;
            uint64_t d = (deleted_bits && w < deleted_words) ? deleted_bits[w] : 0ULL;
            cnt += popcount_u64(a & ~d);
        }
        if (rem > 0) {
            const uint64_t tail_mask = (1ULL << rem) - 1ULL;
            uint64_t a = allow_bits ? ((n_full < allow_words) ? allow_bits[n_full] : 0ULL) : ~0ULL;
            uint64_t d = (deleted_bits && n_full < deleted_words) ? deleted_bits[n_full] : 0ULL;
            cnt += popcount_u64((a & ~d) & tail_mask);
        }
        return cnt;
    }

    template <typename Fn>
    void for_each_allowed(int32_t ntotal, Fn&& fn) const {
        if (ntotal <= 0) return;
        if (!has_filter()) {
            for (int32_t i = 0; i < ntotal; ++i) fn(i);
            return;
        }
        const size_t total_words = (static_cast<size_t>(ntotal) + 63u) >> 6;
        const int32_t rem = ntotal & 63;
        for (size_t w = 0; w < total_words; ++w) {
            uint64_t a = allow_bits ? ((w < allow_words) ? allow_bits[w] : 0ULL) : ~0ULL;
            uint64_t d = (deleted_bits && w < deleted_words) ? deleted_bits[w] : 0ULL;
            uint64_t word = a & ~d;
            if (w + 1 == total_words && rem > 0) {
                word &= (1ULL << rem) - 1ULL;
            }
            const int32_t base = static_cast<int32_t>(w << 6);
            while (word != 0ULL) {
                int32_t bit = ctz_u64(word);
                fn(base + bit);
                word &= (word - 1ULL);
            }
        }
    }
};

} // namespace dot_sph
