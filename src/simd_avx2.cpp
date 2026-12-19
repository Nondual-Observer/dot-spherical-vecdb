// src/simd_avx2.cpp
// =============================================================================
// Dedicated x86_64 AVX2 + FMA + F16C + POPCNT Kernel Translation Unit.
// Compiled separately with `-mavx2 -mfma -mf16c -mpopcnt` (or `/arch:AVX2` on MSVC).
// Only invoked after runtime CPUID + XGETBV check in `src/simd_dispatch.cpp`.
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#define DOT_SPH_RUNTIME_DISPATCH 1
#include "dot_sph/simd_kernels.hpp"

#if !defined(SPH_FORCE_PORTABLE) && defined(__AVX2__)
  #include <immintrin.h>
  #define DOT_SPH_HAS_AVX2_TU 1
#endif

namespace dot_sph {
namespace detail {

#if defined(DOT_SPH_HAS_AVX2_TU)

namespace {

inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int32_t hw_popcount_u64(uint64_t x) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  #if defined(_M_X64)
    return static_cast<int32_t>(__popcnt64(x));
  #else
    return static_cast<int32_t>(__popcnt(static_cast<uint32_t>(x)) + __popcnt(static_cast<uint32_t>(x >> 32)));
  #endif
#elif defined(__POPCNT__)
    return __builtin_popcountll(x);
#else
    return popcount_u64(x);
#endif
}

int32_t avx2_dot_sph4_i8(
    const uint8_t* __restrict__ packed,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ q_hi,
    int32_t half_dim
) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLloyd4LutI8));
    const __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    int32_t j = 0;
    for (; j + 32 <= half_dim; j += 32) {
        __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + j));
        __m256i w_lo = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(p, mask0f));
        __m256i w_hi = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(p, 4), mask0f));
        __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_lo + j));
        __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_hi + j));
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

void avx2_dot_sph4_i8_4x(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const uint8_t* __restrict__ r2, const uint8_t* __restrict__ r3,
    const int8_t* __restrict__ q_lo, const int8_t* __restrict__ q_hi,
    int32_t half_dim,
    int32_t& out0, int32_t& out1, int32_t& out2, int32_t& out3
) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLloyd4LutI8));
    const __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    int32_t j = 0;
    for (; j + 32 <= half_dim; j += 32) {
        __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_lo + j));
        __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_hi + j));
        auto step = [&](const uint8_t* rp, __m256i& acc) {
            __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp + j));
            __m256i wl = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(p, mask0f));
            __m256i wh = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(p, 4), mask0f));
            __m256i pl = _mm256_maddubs_epi16(_mm256_abs_epi8(wl), _mm256_sign_epi8(ql, wl));
            __m256i ph = _mm256_maddubs_epi16(_mm256_abs_epi8(wh), _mm256_sign_epi8(qh, wh));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pl, ones16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(ph, ones16));
        };
        step(r0, a0); step(r1, a1); step(r2, a2); step(r3, a3);
    }
    int32_t s0 = hsum_epi32_avx2(a0), s1 = hsum_epi32_avx2(a1);
    int32_t s2 = hsum_epi32_avx2(a2), s3 = hsum_epi32_avx2(a3);
    for (; j < half_dim; ++j) {
        int32_t ql = q_lo[j], qh = q_hi[j];
        uint8_t p0 = r0[j], p1 = r1[j], p2 = r2[j], p3 = r3[j];
        s0 += kLloyd4LutI8[p0 & 0x0F] * ql + kLloyd4LutI8[p0 >> 4] * qh;
        s1 += kLloyd4LutI8[p1 & 0x0F] * ql + kLloyd4LutI8[p1 >> 4] * qh;
        s2 += kLloyd4LutI8[p2 & 0x0F] * ql + kLloyd4LutI8[p2 >> 4] * qh;
        s3 += kLloyd4LutI8[p3 & 0x0F] * ql + kLloyd4LutI8[p3 >> 4] * qh;
    }
    out0 = s0; out1 = s1; out2 = s2; out3 = s3;
}

void avx2_dot_sph4_2v_4q(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const int8_t* __restrict__ ql0, const int8_t* __restrict__ qh0,
    const int8_t* __restrict__ ql1, const int8_t* __restrict__ qh1,
    const int8_t* __restrict__ ql2, const int8_t* __restrict__ qh2,
    const int8_t* __restrict__ ql3, const int8_t* __restrict__ qh3,
    int32_t half_dim,
    int32_t out[2][4]
) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLloyd4LutI8));
    const __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
    __m256i a02 = _mm256_setzero_si256(), a03 = _mm256_setzero_si256();
    __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
    __m256i a12 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();

    int32_t j = 0;
    for (; j + 32 <= half_dim; j += 32) {
        __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + j));
        __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + j));
        __m256i w0l = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(p0, mask0f));
        __m256i w0h = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask0f));
        __m256i w1l = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(p1, mask0f));
        __m256i w1h = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask0f));

        __m256i aw0l = _mm256_abs_epi8(w0l), aw0h = _mm256_abs_epi8(w0h);
        __m256i aw1l = _mm256_abs_epi8(w1l), aw1h = _mm256_abs_epi8(w1h);

        auto mac = [&](const int8_t* qlp, const int8_t* qhp, __m256i& c0, __m256i& c1) {
            __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qlp + j));
            __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qhp + j));
            __m256i p0l = _mm256_maddubs_epi16(aw0l, _mm256_sign_epi8(ql, w0l));
            __m256i p0h = _mm256_maddubs_epi16(aw0h, _mm256_sign_epi8(qh, w0h));
            __m256i p1l = _mm256_maddubs_epi16(aw1l, _mm256_sign_epi8(ql, w1l));
            __m256i p1h = _mm256_maddubs_epi16(aw1h, _mm256_sign_epi8(qh, w1h));
            c0 = _mm256_add_epi32(c0, _mm256_add_epi32(_mm256_madd_epi16(p0l, ones16), _mm256_madd_epi16(p0h, ones16)));
            c1 = _mm256_add_epi32(c1, _mm256_add_epi32(_mm256_madd_epi16(p1l, ones16), _mm256_madd_epi16(p1h, ones16)));
        };
        mac(ql0, qh0, a00, a10);
        mac(ql1, qh1, a01, a11);
        mac(ql2, qh2, a02, a12);
        mac(ql3, qh3, a03, a13);
    }
    int32_t s00 = hsum_epi32_avx2(a00), s01 = hsum_epi32_avx2(a01), s02 = hsum_epi32_avx2(a02), s03 = hsum_epi32_avx2(a03);
    int32_t s10 = hsum_epi32_avx2(a10), s11 = hsum_epi32_avx2(a11), s12 = hsum_epi32_avx2(a12), s13 = hsum_epi32_avx2(a13);
    for (; j < half_dim; ++j) {
        int32_t w0l = kLloyd4LutI8[r0[j] & 0x0F], w0h = kLloyd4LutI8[r0[j] >> 4];
        int32_t w1l = kLloyd4LutI8[r1[j] & 0x0F], w1h = kLloyd4LutI8[r1[j] >> 4];
        s00 += w0l * ql0[j] + w0h * qh0[j]; s01 += w0l * ql1[j] + w0h * qh1[j];
        s02 += w0l * ql2[j] + w0h * qh2[j]; s03 += w0l * ql3[j] + w0h * qh3[j];
        s10 += w1l * ql0[j] + w1h * qh0[j]; s11 += w1l * ql1[j] + w1h * qh1[j];
        s12 += w1l * ql2[j] + w1h * qh2[j]; s13 += w1l * ql3[j] + w1h * qh3[j];
    }
    out[0][0] = s00; out[0][1] = s01; out[0][2] = s02; out[0][3] = s03;
    out[1][0] = s10; out[1][1] = s11; out[1][2] = s12; out[1][3] = s13;
}

float avx2_dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int32_t dim) noexcept {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int32_t j = 0;
    for (; j + 16 <= dim; j += 16) {
#if defined(__FMA__) || defined(_MSC_VER)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j),     _mm256_loadu_ps(b + j),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), s1);
#else
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a + j),     _mm256_loadu_ps(b + j)));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8)));
#endif
    }
    __m256 sum = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(sum), hi = _mm256_extractf128_ps(sum, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float res = _mm_cvtss_f32(s);
    for (; j < dim; ++j) res += a[j] * b[j];
    return res;
}

void avx2_dot_fp32_4x(
    const float* __restrict__ a0, const float* __restrict__ a1,
    const float* __restrict__ a2, const float* __restrict__ a3,
    const float* __restrict__ b, int32_t dim,
    float& out0, float& out1, float& out2, float& out3
) noexcept {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int32_t j = 0;
    for (; j + 8 <= dim; j += 8) {
        __m256 bv = _mm256_loadu_ps(b + j);
#if defined(__FMA__) || defined(_MSC_VER)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + j), bv, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + j), bv, s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + j), bv, s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + j), bv, s3);
#else
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a0 + j), bv));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a1 + j), bv));
        s2 = _mm256_add_ps(s2, _mm256_mul_ps(_mm256_loadu_ps(a2 + j), bv));
        s3 = _mm256_add_ps(s3, _mm256_mul_ps(_mm256_loadu_ps(a3 + j), bv));
#endif
    }
    auto hsum8 = [](__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    };
    float r0 = hsum8(s0), r1 = hsum8(s1), r2 = hsum8(s2), r3 = hsum8(s3);
    for (; j < dim; ++j) {
        float bv = b[j];
        r0 += a0[j] * bv; r1 += a1[j] * bv; r2 += a2[j] * bv; r3 += a3[j] * bv;
    }
    out0 = r0; out1 = r1; out2 = r2; out3 = r3;
}

float avx2_dot_fp16_f32(const uint16_t* __restrict__ hvec, const float* __restrict__ q, int32_t dim) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
    __m256 s0 = _mm256_setzero_ps();
    int32_t j = 0;
    for (; j + 8 <= dim; j += 8) {
        __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hvec + j));
        __m256 fv = _mm256_cvtph_ps(hv);
  #if defined(__FMA__) || defined(_MSC_VER)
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

int32_t avx2_hamming_match_1bit(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int32_t n_bytes) noexcept {
    int32_t ham = 0, j = 0;
    for (; j + 8 <= n_bytes; j += 8) {
        uint64_t va, vb;
        std::memcpy(&va, a + j, 8);
        std::memcpy(&vb, b + j, 8);
        ham += hw_popcount_u64(va ^ vb);
    }
    for (; j < n_bytes; ++j) ham += popcount_u8(static_cast<uint8_t>(a[j] ^ b[j]));
    return ham;
}

} // namespace

const SimdOps* get_avx2_simd_ops() noexcept {
    static const SimdOps kAvx2Ops = {
        "x86_64_avx2_pshufb",
        &avx2_dot_sph4_i8,
        &avx2_dot_sph4_i8_4x,
        &avx2_dot_sph4_2v_4q,
        &avx2_dot_fp32,
        &avx2_dot_fp32_4x,
        &avx2_dot_fp16_f32,
        &avx2_hamming_match_1bit,
    };
    return &kAvx2Ops;
}

#else

const SimdOps* get_avx2_simd_ops() noexcept {
    return nullptr;
}

#endif // DOT_SPH_HAS_AVX2_TU

} // namespace detail
} // namespace dot_sph
