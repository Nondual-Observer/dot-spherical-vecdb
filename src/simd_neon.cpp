// src/simd_neon.cpp
// =============================================================================
// Dedicated ARM64 NEON + DotProd + FP16 Kernel Translation Unit.
// Compiled separately with `-march=armv8.2-a+dotprod+fp16` on ARM64 GCC/Clang.
// Only invoked after runtime CPU capability check in `src/simd_dispatch.cpp`.
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#define DOT_SPH_RUNTIME_DISPATCH 1
#include "dot_sph/simd_kernels.hpp"

#if !defined(SPH_FORCE_PORTABLE) && !defined(_MSC_VER) && defined(__aarch64__) && \
    defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && \
    defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
  #include <arm_neon.h>
  #define DOT_SPH_HAS_NEON_TU 1
#endif

namespace dot_sph {
namespace detail {

#if defined(DOT_SPH_HAS_NEON_TU)

namespace {

int32_t neon_dot_sph4_i8(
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

void neon_dot_sph4_i8_4x(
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

void neon_dot_sph4_2v_4q(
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

float neon_dot_fp32(const float* __restrict__ a, const float* __restrict__ b, int32_t dim) noexcept {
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

void neon_dot_fp32_4x(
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

float neon_dot_fp16_f32(const uint16_t* __restrict__ hvec, const float* __restrict__ q, int32_t dim) noexcept {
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
}

int32_t neon_hamming_match_1bit(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int32_t n_bytes) noexcept {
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

} // namespace

const SimdOps* get_neon_simd_ops() noexcept {
    static const SimdOps kNeonOps = {
        "arm64_neon_sdot",
        &neon_dot_sph4_i8,
        &neon_dot_sph4_i8_4x,
        &neon_dot_sph4_2v_4q,
        &neon_dot_fp32,
        &neon_dot_fp32_4x,
        &neon_dot_fp16_f32,
        &neon_hamming_match_1bit,
    };
    return &kNeonOps;
}

#else

const SimdOps* get_neon_simd_ops() noexcept {
    return nullptr;
}

#endif // DOT_SPH_HAS_NEON_TU

} // namespace detail
} // namespace dot_sph
