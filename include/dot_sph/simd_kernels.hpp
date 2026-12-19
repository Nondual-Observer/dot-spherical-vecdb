// include/dot_sph/simd_kernels.hpp
// =============================================================================
// Hardware SIMD Kernels & Runtime Dispatch for DOT Spherical VecDB
// (Zero-Unpack 4-Bit, FP16, FP32, 1-Bit):
//   - ARM64 NEON   : vqtbl1q_s8 + vdotq_s32 SDOT + native FP16 + vcntq_u8
//                    (runtime-dispatched via HWCAP / sysctl FEAT_DotProd+FEAT_FP16)
//   - x86_64 AVX2  : _mm256_shuffle_epi8 + pmaddubsw/pmaddwd + F16C + POPCNT
//                    (runtime-dispatched via CPUID + XGETBV OSXSAVE/AVX2/FMA/F16C/POPCNT)
//   - Portable C++ : 100% bit-exact integer fallback compiled for baseline ISA
//                    (zero SIGILL on pre-AVX2 x86_64 or ARMv8.0 CPUs!)
//
// Includes:
//   * `dot_sph4_i8`    : 1v x 1q single-vector kernel (HNSW graph hops & tails)
//   * `dot_sph4_i8_4x` : 4v x 1q 64B cache-line blocked kernel
//   * `dot_sph4_2v_4q` : 2v x 4q Zero-Unpack Micro-GEMM
//   * `dot_fp32`, `dot_fp32_4x`, `dot_fp16_f32`, `hamming_match_1bit`
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#pragma once

#include "core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace dot_sph {

inline void prepare_query_i8_split(
    const float* __restrict__ q_rot,
    int32_t dim,
    int8_t* __restrict__ q_lo,
    int8_t* __restrict__ q_hi,
    float& out_q_scale
) noexcept {
    float max_abs = 1e-12f;
    for (int32_t j = 0; j < dim; ++j) {
        float val = std::isfinite(q_rot[j]) ? q_rot[j] : 0.0f;
        float a = std::fabs(val);
        if (a > max_abs) max_abs = a;
    }
    out_q_scale = max_abs / 127.0f;
    const float inv_s = 127.0f / max_abs;
    const int32_t half = dim >> 1;
    for (int32_t j = 0; j < half; ++j) {
        float f0 = std::isfinite(q_rot[2 * j])     ? (q_rot[2 * j]     * inv_s) : 0.0f;
        float f1 = std::isfinite(q_rot[2 * j + 1]) ? (q_rot[2 * j + 1] * inv_s) : 0.0f;
        int v0 = static_cast<int>(std::lrintf(f0));
        int v1 = static_cast<int>(std::lrintf(f1));
        q_lo[j] = static_cast<int8_t>(std::max(-127, std::min(127, v0)));
        q_hi[j] = static_cast<int8_t>(std::max(-127, std::min(127, v1)));
    }
}

// =============================================================================
// PORTABLE C++17 BIT-EXACT REFERENCE KERNELS (Always available, baseline ISA)
// =============================================================================
namespace portable {

inline int32_t dot_sph4_i8(
    const uint8_t* __restrict__ packed,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ q_hi,
    int32_t half_dim
) noexcept {
    int32_t res = 0;
    for (int32_t j = 0; j < half_dim; ++j) {
        uint8_t p = packed[j];
        res += static_cast<int32_t>(kLloyd4LutI8[p & 0x0F]) * static_cast<int32_t>(q_lo[j]);
        res += static_cast<int32_t>(kLloyd4LutI8[p >> 4])   * static_cast<int32_t>(q_hi[j]);
    }
    return res;
}

inline void dot_sph4_i8_4x(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const uint8_t* __restrict__ r2, const uint8_t* __restrict__ r3,
    const int8_t* __restrict__ q_lo, const int8_t* __restrict__ q_hi,
    int32_t half_dim,
    int32_t& out0, int32_t& out1, int32_t& out2, int32_t& out3
) noexcept {
    out0 = dot_sph4_i8(r0, q_lo, q_hi, half_dim);
    out1 = dot_sph4_i8(r1, q_lo, q_hi, half_dim);
    out2 = dot_sph4_i8(r2, q_lo, q_hi, half_dim);
    out3 = dot_sph4_i8(r3, q_lo, q_hi, half_dim);
}

inline void dot_sph4_2v_4q(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const int8_t* __restrict__ ql0, const int8_t* __restrict__ qh0,
    const int8_t* __restrict__ ql1, const int8_t* __restrict__ qh1,
    const int8_t* __restrict__ ql2, const int8_t* __restrict__ qh2,
    const int8_t* __restrict__ ql3, const int8_t* __restrict__ qh3,
    int32_t half_dim,
    int32_t out[2][4]
) noexcept {
    out[0][0] = dot_sph4_i8(r0, ql0, qh0, half_dim);
    out[0][1] = dot_sph4_i8(r0, ql1, qh1, half_dim);
    out[0][2] = dot_sph4_i8(r0, ql2, qh2, half_dim);
    out[0][3] = dot_sph4_i8(r0, ql3, qh3, half_dim);
    out[1][0] = dot_sph4_i8(r1, ql0, qh0, half_dim);
    out[1][1] = dot_sph4_i8(r1, ql1, qh1, half_dim);
    out[1][2] = dot_sph4_i8(r1, ql2, qh2, half_dim);
    out[1][3] = dot_sph4_i8(r1, ql3, qh3, half_dim);
}

inline float dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int32_t dim) noexcept {
    float res = 0.0f;
    for (int32_t j = 0; j < dim; ++j) res += a[j] * b[j];
    return res;
}

inline void dot_fp32_4x(
    const float* __restrict__ a0, const float* __restrict__ a1,
    const float* __restrict__ a2, const float* __restrict__ a3,
    const float* __restrict__ b, int32_t dim,
    float& out0, float& out1, float& out2, float& out3
) noexcept {
    out0 = dot_fp32(a0, b, dim);
    out1 = dot_fp32(a1, b, dim);
    out2 = dot_fp32(a2, b, dim);
    out3 = dot_fp32(a3, b, dim);
}

inline float dot_fp16_f32(const uint16_t* __restrict__ hvec, const float* __restrict__ q, int32_t dim) noexcept {
    float res = 0.0f;
    for (int32_t j = 0; j < dim; ++j) res += fp16_bits_to_f32(hvec[j]) * q[j];
    return res;
}

inline int32_t hamming_match_1bit(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int32_t n_bytes) noexcept {
    int32_t ham = 0, j = 0;
    for (; j + 8 <= n_bytes; j += 8) {
        uint64_t va, vb;
        std::memcpy(&va, a + j, 8);
        std::memcpy(&vb, b + j, 8);
        ham += popcount_u64(va ^ vb);
    }
    for (; j < n_bytes; ++j) ham += popcount_u8(static_cast<uint8_t>(a[j] ^ b[j]));
    return ham;
}

} // namespace portable

// =============================================================================
// RUNTIME SIMD DISPATCH TABLE (Zero SIGILL across heterogeneous CPUs)
// =============================================================================
struct SimdOps {
    const char* name;
    int32_t (*dot_sph4_i8)(
        const uint8_t* __restrict__, const int8_t* __restrict__, const int8_t* __restrict__, int32_t
    ) noexcept;
    void (*dot_sph4_i8_4x)(
        const uint8_t* __restrict__, const uint8_t* __restrict__,
        const uint8_t* __restrict__, const uint8_t* __restrict__,
        const int8_t* __restrict__, const int8_t* __restrict__,
        int32_t, int32_t&, int32_t&, int32_t&, int32_t&
    ) noexcept;
    void (*dot_sph4_2v_4q)(
        const uint8_t* __restrict__, const uint8_t* __restrict__,
        const int8_t* __restrict__, const int8_t* __restrict__,
        const int8_t* __restrict__, const int8_t* __restrict__,
        const int8_t* __restrict__, const int8_t* __restrict__,
        const int8_t* __restrict__, const int8_t* __restrict__,
        int32_t, int32_t[2][4]
    ) noexcept;
    float (*dot_fp32)(const float* __restrict__, const float* __restrict__, int32_t) noexcept;
    void (*dot_fp32_4x)(
        const float* __restrict__, const float* __restrict__,
        const float* __restrict__, const float* __restrict__,
        const float* __restrict__, int32_t,
        float&, float&, float&, float&
    ) noexcept;
    float (*dot_fp16_f32)(const uint16_t* __restrict__, const float* __restrict__, int32_t) noexcept;
    int32_t (*hamming_match_1bit)(const uint8_t* __restrict__, const uint8_t* __restrict__, int32_t) noexcept;
};

#if defined(DOT_SPH_RUNTIME_DISPATCH)

namespace detail {
// Linux arm64 UAPI AT_HWCAP bits (arch/arm64/include/uapi/asm/hwcap.h):
//   HWCAP_FPHP    = (1UL << 9)   scalar FP16 (ID_AA64PFR0_EL1.FP)
//   HWCAP_ASIMDHP = (1UL << 10)  Advanced SIMD vector FP16 (vcvt_f32_f16)
//   HWCAP_ASIMDDP = (1UL << 20)  Advanced SIMD DotProd (vdotq_s32 / SDOT)
inline constexpr unsigned long kArm64HwcapFphp    = (1UL << 9);
inline constexpr unsigned long kArm64HwcapAsimdhp = (1UL << 10);
inline constexpr unsigned long kArm64HwcapAsimddp = (1UL << 20);

bool arm64_linux_hwcap_supports_neon_kernel(unsigned long hwcap) noexcept;
bool x86_cpuid_supports_avx2_kernel(
    uint32_t max_leaf, uint32_t ecx1, uint64_t xcr0, uint32_t ebx7
) noexcept;

const SimdOps* get_neon_simd_ops() noexcept;
const SimdOps* get_avx2_simd_ops() noexcept;
} // namespace detail

const SimdOps& portable_simd_ops() noexcept;
const SimdOps& active_simd_ops() noexcept;

inline int32_t dot_sph4_i8(
    const uint8_t* __restrict__ packed,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ q_hi,
    int32_t half_dim
) noexcept {
    return active_simd_ops().dot_sph4_i8(packed, q_lo, q_hi, half_dim);
}

inline void dot_sph4_i8_4x(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const uint8_t* __restrict__ r2, const uint8_t* __restrict__ r3,
    const int8_t* __restrict__ q_lo, const int8_t* __restrict__ q_hi,
    int32_t half_dim,
    int32_t& out0, int32_t& out1, int32_t& out2, int32_t& out3
) noexcept {
    active_simd_ops().dot_sph4_i8_4x(r0, r1, r2, r3, q_lo, q_hi, half_dim, out0, out1, out2, out3);
}

inline void dot_sph4_2v_4q(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const int8_t* __restrict__ ql0, const int8_t* __restrict__ qh0,
    const int8_t* __restrict__ ql1, const int8_t* __restrict__ qh1,
    const int8_t* __restrict__ ql2, const int8_t* __restrict__ qh2,
    const int8_t* __restrict__ ql3, const int8_t* __restrict__ qh3,
    int32_t half_dim,
    int32_t out[2][4]
) noexcept {
    active_simd_ops().dot_sph4_2v_4q(r0, r1, ql0, qh0, ql1, qh1, ql2, qh2, ql3, qh3, half_dim, out);
}

inline float dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int32_t dim) noexcept {
    return active_simd_ops().dot_fp32(a, b, dim);
}

inline void dot_fp32_4x(
    const float* __restrict__ a0, const float* __restrict__ a1,
    const float* __restrict__ a2, const float* __restrict__ a3,
    const float* __restrict__ b, int32_t dim,
    float& out0, float& out1, float& out2, float& out3
) noexcept {
    active_simd_ops().dot_fp32_4x(a0, a1, a2, a3, b, dim, out0, out1, out2, out3);
}

inline float dot_fp16_f32(const uint16_t* __restrict__ hvec, const float* __restrict__ q, int32_t dim) noexcept {
    return active_simd_ops().dot_fp16_f32(hvec, q, dim);
}

inline int32_t hamming_match_1bit(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int32_t n_bytes) noexcept {
    return active_simd_ops().hamming_match_1bit(a, b, n_bytes);
}

#else

// =============================================================================
// HEADER-ONLY COMPILE-TIME FALLBACK (for standalone `#include` without src/*.cpp)
// =============================================================================
inline float dot_fp16_f32(const uint16_t* __restrict__ hvec, const float* __restrict__ q, int32_t dim) noexcept {
#if defined(SPH_BACKEND_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int32_t j = 0;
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
    int32_t j = 0;
    for (; j + 8 <= dim; j += 8) {
        __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hvec + j));
        __m256 fv = _mm256_cvtph_ps(hv);
  #if defined(__FMA__)
        s0 = _mm256_fmadd_ps(fv, _mm256_loadu_ps(q + j), s0);
  #else
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(fv, _mm256_loadu_ps(q + j)));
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
    return portable::dot_fp16_f32(hvec, q, dim);
#endif
}

inline int32_t dot_sph4_i8(
    const uint8_t* __restrict__ packed,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ q_hi,
    int32_t half_dim
) noexcept {
    return portable::dot_sph4_i8(packed, q_lo, q_hi, half_dim);
}

inline void dot_sph4_i8_4x(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const uint8_t* __restrict__ r2, const uint8_t* __restrict__ r3,
    const int8_t* __restrict__ q_lo, const int8_t* __restrict__ q_hi,
    int32_t half_dim,
    int32_t& out0, int32_t& out1, int32_t& out2, int32_t& out3
) noexcept {
    portable::dot_sph4_i8_4x(r0, r1, r2, r3, q_lo, q_hi, half_dim, out0, out1, out2, out3);
}

inline void dot_sph4_2v_4q(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const int8_t* __restrict__ ql0, const int8_t* __restrict__ qh0,
    const int8_t* __restrict__ ql1, const int8_t* __restrict__ qh1,
    const int8_t* __restrict__ ql2, const int8_t* __restrict__ qh2,
    const int8_t* __restrict__ ql3, const int8_t* __restrict__ qh3,
    int32_t half_dim,
    int32_t out[2][4]
) noexcept {
    portable::dot_sph4_2v_4q(r0, r1, ql0, qh0, ql1, qh1, ql2, qh2, ql3, qh3, half_dim, out);
}

inline float dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int32_t dim) noexcept {
    return portable::dot_fp32(a, b, dim);
}

inline void dot_fp32_4x(
    const float* __restrict__ a0, const float* __restrict__ a1,
    const float* __restrict__ a2, const float* __restrict__ a3,
    const float* __restrict__ b, int32_t dim,
    float& out0, float& out1, float& out2, float& out3
) noexcept {
    portable::dot_fp32_4x(a0, a1, a2, a3, b, dim, out0, out1, out2, out3);
}

inline int32_t hamming_match_1bit(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int32_t n_bytes) noexcept {
    return portable::hamming_match_1bit(a, b, n_bytes);
}

inline const SimdOps& portable_simd_ops() noexcept {
    static const SimdOps ops = {
        "portable_cpp17",
        &portable::dot_sph4_i8,
        &portable::dot_sph4_i8_4x,
        &portable::dot_sph4_2v_4q,
        &portable::dot_fp32,
        &portable::dot_fp32_4x,
        &portable::dot_fp16_f32,
        &portable::hamming_match_1bit,
    };
    return ops;
}

inline const SimdOps& active_simd_ops() noexcept {
    return portable_simd_ops();
}

#endif // DOT_SPH_RUNTIME_DISPATCH

} // namespace dot_sph
