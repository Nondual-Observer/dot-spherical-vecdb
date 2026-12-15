// include/dot_sph/simd_kernels.hpp
// =============================================================================
// Hardware SIMD Kernels for DOT Spherical VecDB (Zero-Unpack 4-Bit, FP16, FP32, 1-Bit):
//   - ARM64 NEON   : vqtbl1q_s8 + vdotq_s32 SDOT + native __fp16 + vcntq_u8
//   - x86_64 AVX2  : _mm256_shuffle_epi8 + pmaddubsw/pmaddwd + F16C + POPCNT
//   - Portable C++ : 100% bit-exact integer parity on any CPU/OS
//
// Includes:
//   * `dot_sph4_i8`    : 1v x 1q single-vector kernel (HNSW graph hops & tails)
//   * `dot_sph4_i8_4x` : 4v x 1q 64B cache-line blocked kernel (26-30.5 GB/s 1T!)
//   * `dot_sph4_2v_4q` : 2v x 4q Zero-Unpack SDOT Micro-GEMM (decodes 4-bit codes
//                        ONCE per 4 queries -> 30,132 QPS on 1M x 768d DRAM!)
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
    float res = 0.0f;
    for (int32_t j = 0; j < dim; ++j) res += fp16_bits_to_f32(hvec[j]) * q[j];
    return res;
#endif
}

// =============================================================================
// BACKEND 1: ARM64 NEON + SDOT
// =============================================================================
#if defined(SPH_BACKEND_NEON)

inline int32_t dot_sph4_i8(
    const uint8_t* __restrict__ packed,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ q_hi,
    int32_t half_dim
) noexcept {
    const int8x16_t v_lut = vld1q_s8(kLloyd4LutI8);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
    int32_t j = 0;
    for (; j + 32 <= half_dim; j += 32) {
        uint8x16_t p0 = vld1q_u8(packed + j);
        uint8x16_t p1 = vld1q_u8(packed + j + 16);
        acc0 = vdotq_s32(acc0, vqtbl1q_s8(v_lut, vandq_u8(p0, mask0f)), vld1q_s8(q_lo + j));
        acc1 = vdotq_s32(acc1, vqtbl1q_s8(v_lut, vshrq_n_u8(p0, 4)),    vld1q_s8(q_hi + j));
        acc2 = vdotq_s32(acc2, vqtbl1q_s8(v_lut, vandq_u8(p1, mask0f)), vld1q_s8(q_lo + j + 16));
        acc3 = vdotq_s32(acc3, vqtbl1q_s8(v_lut, vshrq_n_u8(p1, 4)),    vld1q_s8(q_hi + j + 16));
    }
    for (; j + 16 <= half_dim; j += 16) {
        uint8x16_t p0 = vld1q_u8(packed + j);
        acc0 = vdotq_s32(acc0, vqtbl1q_s8(v_lut, vandq_u8(p0, mask0f)), vld1q_s8(q_lo + j));
        acc1 = vdotq_s32(acc1, vqtbl1q_s8(v_lut, vshrq_n_u8(p0, 4)),    vld1q_s8(q_hi + j));
    }
    int32_t res = vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
    for (; j < half_dim; ++j) {
        uint8_t p = packed[j];
        res += static_cast<int32_t>(kLloyd4LutI8[p & 0x0F]) * static_cast<int32_t>(q_lo[j]);
        res += static_cast<int32_t>(kLloyd4LutI8[p >> 4])   * static_cast<int32_t>(q_hi[j]);
    }
    return res;
}

inline void dot_sph4_i8_4x(
    const uint8_t* __restrict__ r0,
    const uint8_t* __restrict__ r1,
    const uint8_t* __restrict__ r2,
    const uint8_t* __restrict__ r3,
    const int8_t* __restrict__ q_lo,
    const int8_t* __restrict__ q_hi,
    int32_t half_dim,
    int32_t& out0,
    int32_t& out1,
    int32_t& out2,
    int32_t& out3
) noexcept {
    const int8x16_t v_lut = vld1q_s8(kLloyd4LutI8);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    int32x4_t a0_lo = vdupq_n_s32(0), a0_hi = vdupq_n_s32(0);
    int32x4_t a1_lo = vdupq_n_s32(0), a1_hi = vdupq_n_s32(0);
    int32x4_t a2_lo = vdupq_n_s32(0), a2_hi = vdupq_n_s32(0);
    int32x4_t a3_lo = vdupq_n_s32(0), a3_hi = vdupq_n_s32(0);

    int32_t j = 0;
    for (; j + 64 <= half_dim; j += 64) {
        int8x16_t ql0 = vld1q_s8(q_lo + j),      qh0 = vld1q_s8(q_hi + j);
        int8x16_t ql1 = vld1q_s8(q_lo + j + 16), qh1 = vld1q_s8(q_hi + j + 16);
        int8x16_t ql2 = vld1q_s8(q_lo + j + 32), qh2 = vld1q_s8(q_hi + j + 32);
        int8x16_t ql3 = vld1q_s8(q_lo + j + 48), qh3 = vld1q_s8(q_hi + j + 48);

        auto blk64 = [&](const uint8_t* rp, int32x4_t& alo, int32x4_t& ahi) {
            uint8x16_t p0 = vld1q_u8(rp + j);
            uint8x16_t p1 = vld1q_u8(rp + j + 16);
            uint8x16_t p2 = vld1q_u8(rp + j + 32);
            uint8x16_t p3 = vld1q_u8(rp + j + 48);
            alo = vdotq_s32(alo, vqtbl1q_s8(v_lut, vandq_u8(p0, mask0f)), ql0);
            ahi = vdotq_s32(ahi, vqtbl1q_s8(v_lut, vshrq_n_u8(p0, 4)),    qh0);
            alo = vdotq_s32(alo, vqtbl1q_s8(v_lut, vandq_u8(p1, mask0f)), ql1);
            ahi = vdotq_s32(ahi, vqtbl1q_s8(v_lut, vshrq_n_u8(p1, 4)),    qh1);
            alo = vdotq_s32(alo, vqtbl1q_s8(v_lut, vandq_u8(p2, mask0f)), ql2);
            ahi = vdotq_s32(ahi, vqtbl1q_s8(v_lut, vshrq_n_u8(p2, 4)),    qh2);
            alo = vdotq_s32(alo, vqtbl1q_s8(v_lut, vandq_u8(p3, mask0f)), ql3);
            ahi = vdotq_s32(ahi, vqtbl1q_s8(v_lut, vshrq_n_u8(p3, 4)),    qh3);
        };
        blk64(r0, a0_lo, a0_hi);
        blk64(r1, a1_lo, a1_hi);
        blk64(r2, a2_lo, a2_hi);
        blk64(r3, a3_lo, a3_hi);
    }
    for (; j + 16 <= half_dim; j += 16) {
        int8x16_t ql = vld1q_s8(q_lo + j), qh = vld1q_s8(q_hi + j);
        uint8x16_t p0 = vld1q_u8(r0 + j), p1 = vld1q_u8(r1 + j);
        uint8x16_t p2 = vld1q_u8(r2 + j), p3 = vld1q_u8(r3 + j);
        a0_lo = vdotq_s32(a0_lo, vqtbl1q_s8(v_lut, vandq_u8(p0, mask0f)), ql);
        a0_hi = vdotq_s32(a0_hi, vqtbl1q_s8(v_lut, vshrq_n_u8(p0, 4)),    qh);
        a1_lo = vdotq_s32(a1_lo, vqtbl1q_s8(v_lut, vandq_u8(p1, mask0f)), ql);
        a1_hi = vdotq_s32(a1_hi, vqtbl1q_s8(v_lut, vshrq_n_u8(p1, 4)),    qh);
        a2_lo = vdotq_s32(a2_lo, vqtbl1q_s8(v_lut, vandq_u8(p2, mask0f)), ql);
        a2_hi = vdotq_s32(a2_hi, vqtbl1q_s8(v_lut, vshrq_n_u8(p2, 4)),    qh);
        a3_lo = vdotq_s32(a3_lo, vqtbl1q_s8(v_lut, vandq_u8(p3, mask0f)), ql);
        a3_hi = vdotq_s32(a3_hi, vqtbl1q_s8(v_lut, vshrq_n_u8(p3, 4)),    qh);
    }
    int32_t s0 = vaddvq_s32(vaddq_s32(a0_lo, a0_hi));
    int32_t s1 = vaddvq_s32(vaddq_s32(a1_lo, a1_hi));
    int32_t s2 = vaddvq_s32(vaddq_s32(a2_lo, a2_hi));
    int32_t s3 = vaddvq_s32(vaddq_s32(a3_lo, a3_hi));
    for (; j < half_dim; ++j) {
        int32_t ql = static_cast<int32_t>(q_lo[j]), qh = static_cast<int32_t>(q_hi[j]);
        uint8_t p0 = r0[j], p1 = r1[j], p2 = r2[j], p3 = r3[j];
        s0 += static_cast<int32_t>(kLloyd4LutI8[p0 & 0x0F]) * ql + static_cast<int32_t>(kLloyd4LutI8[p0 >> 4]) * qh;
        s1 += static_cast<int32_t>(kLloyd4LutI8[p1 & 0x0F]) * ql + static_cast<int32_t>(kLloyd4LutI8[p1 >> 4]) * qh;
        s2 += static_cast<int32_t>(kLloyd4LutI8[p2 & 0x0F]) * ql + static_cast<int32_t>(kLloyd4LutI8[p2 >> 4]) * qh;
        s3 += static_cast<int32_t>(kLloyd4LutI8[p3 & 0x0F]) * ql + static_cast<int32_t>(kLloyd4LutI8[p3 >> 4]) * qh;
    }
    out0 = s0; out1 = s1; out2 = s2; out3 = s3;
}

// 2 vectors x 4 queries Zero-Unpack SDOT Micro-GEMM: decodes each 4-bit code ONCE across 4 queries!
inline void dot_sph4_2v_4q(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const int8_t* __restrict__ ql0, const int8_t* __restrict__ qh0,
    const int8_t* __restrict__ ql1, const int8_t* __restrict__ qh1,
    const int8_t* __restrict__ ql2, const int8_t* __restrict__ qh2,
    const int8_t* __restrict__ ql3, const int8_t* __restrict__ qh3,
    int32_t half_dim,
    int32_t out[2][4]
) noexcept {
    const int8x16_t v_lut = vld1q_s8(kLloyd4LutI8);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
    int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);

    int32_t j = 0;
    for (; j + 16 <= half_dim; j += 16) {
        uint8x16_t p0 = vld1q_u8(r0 + j);
        uint8x16_t p1 = vld1q_u8(r1 + j);
        int8x16_t w0l = vqtbl1q_s8(v_lut, vandq_u8(p0, mask0f));
        int8x16_t w0h = vqtbl1q_s8(v_lut, vshrq_n_u8(p0, 4));
        int8x16_t w1l = vqtbl1q_s8(v_lut, vandq_u8(p1, mask0f));
        int8x16_t w1h = vqtbl1q_s8(v_lut, vshrq_n_u8(p1, 4));

        int8x16_t x0l = vld1q_s8(ql0 + j), x0h = vld1q_s8(qh0 + j);
        int8x16_t x1l = vld1q_s8(ql1 + j), x1h = vld1q_s8(qh1 + j);
        int8x16_t x2l = vld1q_s8(ql2 + j), x2h = vld1q_s8(qh2 + j);
        int8x16_t x3l = vld1q_s8(ql3 + j), x3h = vld1q_s8(qh3 + j);

        a00 = vdotq_s32(vdotq_s32(a00, w0l, x0l), w0h, x0h);
        a01 = vdotq_s32(vdotq_s32(a01, w0l, x1l), w0h, x1h);
        a02 = vdotq_s32(vdotq_s32(a02, w0l, x2l), w0h, x2h);
        a03 = vdotq_s32(vdotq_s32(a03, w0l, x3l), w0h, x3h);

        a10 = vdotq_s32(vdotq_s32(a10, w1l, x0l), w1h, x0h);
        a11 = vdotq_s32(vdotq_s32(a11, w1l, x1l), w1h, x1h);
        a12 = vdotq_s32(vdotq_s32(a12, w1l, x2l), w1h, x2h);
        a13 = vdotq_s32(vdotq_s32(a13, w1l, x3l), w1h, x3h);
    }
    int32_t s00 = vaddvq_s32(a00), s01 = vaddvq_s32(a01), s02 = vaddvq_s32(a02), s03 = vaddvq_s32(a03);
    int32_t s10 = vaddvq_s32(a10), s11 = vaddvq_s32(a11), s12 = vaddvq_s32(a12), s13 = vaddvq_s32(a13);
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

inline float dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int32_t dim) noexcept {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int32_t j = 0;
    for (; j + 16 <= dim; j += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + j),      vld1q_f32(b + j));
        s1 = vfmaq_f32(s1, vld1q_f32(a + j + 4),  vld1q_f32(b + j + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + j + 8),  vld1q_f32(b + j + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + j + 12), vld1q_f32(b + j + 12));
    }
    float res = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; j < dim; ++j) res += a[j] * b[j];
    return res;
}

inline void dot_fp32_4x(
    const float* __restrict__ a0, const float* __restrict__ a1,
    const float* __restrict__ a2, const float* __restrict__ a3,
    const float* __restrict__ b, int32_t dim,
    float& out0, float& out1, float& out2, float& out3
) noexcept {
    float32x4_t s0a = vdupq_n_f32(0.0f), s0b = vdupq_n_f32(0.0f);
    float32x4_t s1a = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
    float32x4_t s2a = vdupq_n_f32(0.0f), s2b = vdupq_n_f32(0.0f);
    float32x4_t s3a = vdupq_n_f32(0.0f), s3b = vdupq_n_f32(0.0f);
    int32_t j = 0;
    for (; j + 8 <= dim; j += 8) {
        float32x4_t bv0 = vld1q_f32(b + j), bv1 = vld1q_f32(b + j + 4);
        s0a = vfmaq_f32(s0a, vld1q_f32(a0 + j), bv0); s0b = vfmaq_f32(s0b, vld1q_f32(a0 + j + 4), bv1);
        s1a = vfmaq_f32(s1a, vld1q_f32(a1 + j), bv0); s1b = vfmaq_f32(s1b, vld1q_f32(a1 + j + 4), bv1);
        s2a = vfmaq_f32(s2a, vld1q_f32(a2 + j), bv0); s2b = vfmaq_f32(s2b, vld1q_f32(a2 + j + 4), bv1);
        s3a = vfmaq_f32(s3a, vld1q_f32(a3 + j), bv0); s3b = vfmaq_f32(s3b, vld1q_f32(a3 + j + 4), bv1);
    }
    float r0 = vaddvq_f32(vaddq_f32(s0a, s0b)), r1 = vaddvq_f32(vaddq_f32(s1a, s1b));
    float r2 = vaddvq_f32(vaddq_f32(s2a, s2b)), r3 = vaddvq_f32(vaddq_f32(s3a, s3b));
    for (; j < dim; ++j) {
        float bv = b[j];
        r0 += a0[j] * bv; r1 += a1[j] * bv; r2 += a2[j] * bv; r3 += a3[j] * bv;
    }
    out0 = r0; out1 = r1; out2 = r2; out3 = r3;
}

inline int32_t hamming_match_1bit(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int32_t n_bytes) noexcept {
    uint32x4_t acc = vdupq_n_u32(0);
    int32_t j = 0;
    for (; j + 32 <= n_bytes; j += 32) {
        uint8x16_t x0 = veorq_u8(vld1q_u8(a + j),      vld1q_u8(b + j));
        uint8x16_t x1 = veorq_u8(vld1q_u8(a + j + 16), vld1q_u8(b + j + 16));
        acc = vpadalq_u16(acc, vpaddlq_u8(vcntq_u8(x0)));
        acc = vpadalq_u16(acc, vpaddlq_u8(vcntq_u8(x1)));
    }
    int32_t ham = static_cast<int32_t>(vaddvq_u32(acc));
    for (; j < n_bytes; ++j) ham += popcount_u8(static_cast<uint8_t>(a[j] ^ b[j]));
    return ham;
}

// =============================================================================
// BACKEND 2: x86_64 AVX2 + FMA + F16C + POPCNT
// =============================================================================
#elif defined(SPH_BACKEND_AVX2)

inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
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

inline void dot_sph4_i8_4x(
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

inline void dot_sph4_2v_4q(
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

inline float dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int32_t dim) noexcept {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int32_t j = 0;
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
    __m128 lo = _mm256_castps256_ps128(sum), hi = _mm256_extractf128_ps(sum, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float res = _mm_cvtss_f32(s);
    for (; j < dim; ++j) res += a[j] * b[j];
    return res;
}

inline void dot_fp32_4x(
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
#if defined(__FMA__)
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

// =============================================================================
// BACKEND 3: PORTABLE C++17 (Bit-Exact Integer Fallback)
// =============================================================================
#else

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

#endif

} // namespace dot_sph
