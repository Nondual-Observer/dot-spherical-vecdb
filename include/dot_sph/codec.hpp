// include/dot_sph/codec.hpp
// =============================================================================
// Unified C++17 Spherical Codecs & Query Preparation:
//   1. Bridge 09 (Theorem KD.3.2): Exact O(1) E_8 Lattice 240 Unit Roots Codec
//      with ADC lookup and zero-byte local orthogonal cancellation (`e8_dot_vec`).
//   2. Global-APL & Non-APL multi-threaded 4-bit / 1-bit / E8 / FP16 encoder
//      with unified `mips_norm_scale` (eliminating all FP16 scale mismatches!).
//   3. Zero-allocation native C++17 query normalizer + APL projector + Paley-II rotator.
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#pragma once

#include "core.hpp"
#include "paley.hpp"
#include "simd_kernels.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace dot_sph {

// -----------------------------------------------------------------------------
// 1. Bridge 09: Exact 240 Unit Roots of E_8 Lattice on S^7
// -----------------------------------------------------------------------------
struct E8Tables {
    float roots[240][8];
    int16_t pair_base[8][8];

    E8Tables() noexcept {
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

    static const E8Tables& instance() noexcept {
        static const E8Tables tbl;
        return tbl;
    }
};

inline uint8_t e8_nearest_root_8d(const float* __restrict__ v, float& out_dot) noexcept {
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

inline void e8_build_adc_lut(const float* __restrict__ q_rot, int32_t D, float* __restrict__ adc_lut) noexcept {
    const int32_t n_blk = D >> 3;
    const auto& roots = E8Tables::instance().roots;
    const float inv_s2 = 0.7071067811865475244f;
    for (int32_t b = 0; b < n_blk; ++b) {
        const float* qb = q_rot + (b << 3);
        float* dst = adc_lut + static_cast<size_t>(b) * 240;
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
        for (int c = 112; c < 240; ++c) {
            const float* r = roots[c];
            dst[c] = qb[0]*r[0] + qb[1]*r[1] + qb[2]*r[2] + qb[3]*r[3]
                   + qb[4]*r[4] + qb[5]*r[5] + qb[6]*r[6] + qb[7]*r[7];
        }
    }
}

inline float e8_dot_adc(const uint8_t* __restrict__ codes, const float* __restrict__ adc_lut, int32_t n_blk) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int32_t b = 0;
    for (; b + 4 <= n_blk; b += 4) {
        s0 += adc_lut[static_cast<size_t>(b + 0) * 240 + codes[b + 0]];
        s1 += adc_lut[static_cast<size_t>(b + 1) * 240 + codes[b + 1]];
        s2 += adc_lut[static_cast<size_t>(b + 2) * 240 + codes[b + 2]];
        s3 += adc_lut[static_cast<size_t>(b + 3) * 240 + codes[b + 3]];
    }
    for (; b < n_blk; ++b) s0 += adc_lut[static_cast<size_t>(b) * 240 + codes[b]];
    return (s0 + s1) + (s2 + s3);
}

inline float e8_dot_vec(const uint8_t* __restrict__ codes, const float* __restrict__ v, int32_t n_blk) noexcept {
    const auto& roots = E8Tables::instance().roots;
    float s = 0.0f;
    for (int32_t b = 0; b < n_blk; ++b) {
        const float* r = roots[codes[b]];
        const float* vb = v + (b << 3);
        s += vb[0]*r[0] + vb[1]*r[1] + vb[2]*r[2] + vb[3]*r[3]
           + vb[4]*r[4] + vb[5]*r[5] + vb[6]*r[6] + vb[7]*r[7];
    }
    return s;
}

// Exact dot product `<c4, e8>` between decoded 4-bit Lloyd-Max codeword `c4` and E8 residual `e8`.
inline float e8_dot_packed4(
    const uint8_t* __restrict__ e8_codes,
    const uint8_t* __restrict__ p4,
    int32_t n_blk
) noexcept {
    const auto& roots = E8Tables::instance().roots;
    float s_int = 0.0f;
    for (int32_t b = 0; b < n_blk; ++b) {
        const float* r = roots[e8_codes[b]];
        const uint8_t* pb = p4 + (b << 2);
        const uint8_t b0 = pb[0], b1 = pb[1], b2 = pb[2], b3 = pb[3];
        s_int += static_cast<float>(kLloyd4LutI8[b0 & 0x0F]) * r[0]
               + static_cast<float>(kLloyd4LutI8[b0 >> 4])   * r[1]
               + static_cast<float>(kLloyd4LutI8[b1 & 0x0F]) * r[2]
               + static_cast<float>(kLloyd4LutI8[b1 >> 4])   * r[3]
               + static_cast<float>(kLloyd4LutI8[b2 & 0x0F]) * r[4]
               + static_cast<float>(kLloyd4LutI8[b2 >> 4])   * r[5]
               + static_cast<float>(kLloyd4LutI8[b3 & 0x0F]) * r[6]
               + static_cast<float>(kLloyd4LutI8[b3 >> 4])   * r[7];
    }
    return s_int * kLutI8InvScale;
}

// Zero-byte Gram-Schmidt orthogonalization term `(<c4, e8> / ||c4||^2) * <q_rot, c4>`
// eliminating non-orthogonal E8 leakage onto the 4-bit base codeword `c4` on tight clusters.
inline float e8_orth_corr_packed4(
    const uint8_t* __restrict__ e8_codes,
    const uint8_t* __restrict__ p4,
    const float* __restrict__ q_rot,
    int32_t n_blk
) noexcept {
    const auto& roots = E8Tables::instance().roots;
    float sum_ce = 0.0f;
    float sum_cc = 0.0f;
    float sum_qc = 0.0f;
    for (int32_t b = 0; b < n_blk; ++b) {
        const float* r  = roots[e8_codes[b]];
        const float* qb = q_rot + (b << 3);
        const uint8_t* pb = p4 + (b << 2);
        const uint8_t b0 = pb[0], b1 = pb[1], b2 = pb[2], b3 = pb[3];
        const float c0 = static_cast<float>(kLloyd4LutI8[b0 & 0x0F]);
        const float c1 = static_cast<float>(kLloyd4LutI8[b0 >> 4]);
        const float c2 = static_cast<float>(kLloyd4LutI8[b1 & 0x0F]);
        const float c3 = static_cast<float>(kLloyd4LutI8[b1 >> 4]);
        const float c4 = static_cast<float>(kLloyd4LutI8[b2 & 0x0F]);
        const float c5 = static_cast<float>(kLloyd4LutI8[b2 >> 4]);
        const float c6 = static_cast<float>(kLloyd4LutI8[b3 & 0x0F]);
        const float c7 = static_cast<float>(kLloyd4LutI8[b3 >> 4]);
        sum_ce += c0 * r[0] + c1 * r[1] + c2 * r[2] + c3 * r[3]
                + c4 * r[4] + c5 * r[5] + c6 * r[6] + c7 * r[7];
        sum_cc += c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3
                + c4 * c4 + c5 * c5 + c6 * c6 + c7 * c7;
        sum_qc += c0 * qb[0] + c1 * qb[1] + c2 * qb[2] + c3 * qb[3]
                + c4 * qb[4] + c5 * qb[5] + c6 * qb[6] + c7 * qb[7];
    }
    return (sum_cc > 1e-12f) ? ((sum_ce / sum_cc) * sum_qc) : 0.0f;
}

// -----------------------------------------------------------------------------
// 2. APL Global Pole & Dynamic MIPS Scale Estimation (Pure C++17)
// -----------------------------------------------------------------------------
inline void compute_apl_pole_raw(
    const float* X_raw, // [N, raw_dim]
    int32_t N,
    int32_t raw_dim,
    int32_t eff_dim,
    std::vector<float>& out_pole // [eff_dim]
) {
    out_pole.assign(static_cast<size_t>(eff_dim), 0.0f);
    if (!X_raw || N <= 0 || raw_dim <= 0 || eff_dim < raw_dim) return;
    const int32_t take = std::min<int32_t>(N, 16384);
    std::vector<double> acc(static_cast<size_t>(raw_dim), 0.0);
    for (int32_t i = 0; i < take; ++i) {
        const float* row = X_raw + static_cast<size_t>(i) * raw_dim;
        double n2 = 0.0;
        for (int32_t j = 0; j < raw_dim; ++j) {
            double v = std::isfinite(row[j]) ? static_cast<double>(row[j]) : 0.0;
            n2 += v * v;
        }
        if (n2 > 1e-24) {
            const double inv = 1.0 / std::sqrt(n2);
            for (int32_t j = 0; j < raw_dim; ++j) {
                double v = std::isfinite(row[j]) ? static_cast<double>(row[j]) : 0.0;
                acc[static_cast<size_t>(j)] += v * inv;
            }
        }
    }
    double m2 = 0.0;
    for (int32_t j = 0; j < raw_dim; ++j) m2 += acc[static_cast<size_t>(j)] * acc[static_cast<size_t>(j)];
    if (m2 > 1e-14) {
        const double inv_m = 1.0 / std::sqrt(m2);
        for (int32_t j = 0; j < raw_dim; ++j) {
            out_pole[static_cast<size_t>(j)] = static_cast<float>(acc[static_cast<size_t>(j)] * inv_m);
        }
    } else {
        out_pole[0] = 1.0f;
    }
}

inline float compute_batch_max_norm(const float* X_raw, int32_t N, int32_t raw_dim) noexcept {
    if (!X_raw || N <= 0 || raw_dim <= 0) return 0.0f;
    float max_n2 = 0.0f;
    for (int32_t i = 0; i < N; ++i) {
        const float* row = X_raw + static_cast<size_t>(i) * raw_dim;
        float s = dot_fp32(row, row, raw_dim);
        if (!std::isfinite(s)) {
            double clean_n2 = 0.0;
            for (int32_t j = 0; j < raw_dim; ++j) {
                double v = std::isfinite(row[j]) ? static_cast<double>(row[j]) : 0.0;
                clean_n2 += v * v;
            }
            s = static_cast<float>(clean_n2);
        }
        if (std::isfinite(s) && s > max_n2) max_n2 = s;
    }
    const float max_n = std::sqrt(max_n2);
    return (max_n > 0.0f && std::isfinite(max_n)) ? max_n : 0.0f;
}

inline float compute_mips_norm_scale(const float* X_raw, int32_t N, int32_t raw_dim) noexcept {
    const float max_n = compute_batch_max_norm(X_raw, N, raw_dim);
    // Proposition 1(c): s_norm = R_max / 64 keeps R_max / R_min <= 10^4 inside normalized binary16
    return (max_n > 0.0f) ? (max_n / 64.0f) : 1.0f;
}

inline void rescale_fp16_buffer(uint16_t* ptr, size_t n, float ratio) noexcept {
    if (!ptr || n == 0 || !std::isfinite(ratio)) return;
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = f32_to_fp16_bits_clamped(fp16_bits_to_f32(ptr[i]) * ratio);
    }
}

inline void rescale_fp16_store(DualStore<uint16_t>& st, float ratio) noexcept {
    if (!st.empty() && !st.is_view()) {
        rescale_fp16_buffer(st.mutable_data(), st.size(), ratio);
    }
}

// Packs a rotated vector `q_vec[edim]` into 1-bit MSB-first sign bytes `out_p1[edim/8]`
// and returns the unbiased Paley-II / Sheppard dual amplitude `(pi / 2) * ||q_vec||_1`.
inline float pack_query_1bit_and_amp(
    const float* __restrict__ q_vec,
    int32_t edim,
    uint8_t* __restrict__ out_p1
) noexcept {
    const int32_t nb1 = edim >> 3;
    float l1_sum = 0.0f;
    for (int32_t b = 0; b < nb1; ++b) {
        const float* qb = q_vec + (b << 3);
        uint8_t byte = 0;
        for (int bit = 0; bit < 8; ++bit) {
            const float v = qb[bit];
            if (v >= 0.0f) {
                byte |= static_cast<uint8_t>(1u << (7 - bit));
                l1_sum += v;
            } else {
                l1_sum -= v;
            }
        }
        out_p1[b] = byte;
    }
    return 1.5707963267948966f * l1_sum;
}

// Evaluates calibrated O(1) 1-bit transverse similarity using Sheppard's arcsine law
// `sin((pi/2) * (D - 2*ham)/D)` via a 5th-order polynomial exact at t = 0, +-1 (<0.05% max err).
inline float eval_1bit_transverse_score(
    uint16_t a1_fp16,
    float q_amp_1b,
    int32_t signed_matches,
    float inv_edim
) noexcept {
    const float t = static_cast<float>(signed_matches) * inv_edim;
    const float t2 = t * t;
    const float sin_half_pi_t = t * (1.57079633f - t2 * (0.64596410f - 0.07516777f * t2));
    return fp16_bits_to_f32(a1_fp16) * q_amp_1b * sin_half_pi_t;
}

// -----------------------------------------------------------------------------
// 3. Unified Native C++17 Raw Query Preparation (Zero Heap Allocations!)
// -----------------------------------------------------------------------------
struct PreparedQueryScratch {
    std::vector<float> q_pad;     // [eff_dim] raw/unit vector for exact FP16 rerank
    std::vector<float> q_work;    // [eff_dim] scratch for APL & Paley-II
    std::vector<float> q_rot;     // [eff_dim] rotated query
    std::vector<int8_t> q_lo;     // [eff_dim/2]
    std::vector<int8_t> q_hi;     // [eff_dim/2]
    std::vector<uint8_t> q_p1;    // [eff_dim/8]
    float bq = 0.0f;
    float rq_perp = 1.0f;
    float q_scale = 1.0f;
    float q_amp_1b = 0.0f; // calibrated O(sqrt(D)) dual scale: rq_perp * (pi/2) * ||q_unit_rot||_1

    void ensure(int32_t eff_dim) {
        const size_t d = static_cast<size_t>(eff_dim);
        if (q_rot.size() != d) {
            q_pad.resize(d, 0.0f);
            q_work.resize(d, 0.0f);
            q_rot.resize(d, 0.0f);
            q_lo.resize(d >> 1, 0);
            q_hi.resize(d >> 1, 0);
            q_p1.resize(d >> 3, 0);
        }
    }
};

// Prepares a raw query `q_in[raw_dim]` entirely inside C++17 (< 2.5 us on 1536d!):
//   - Validates/sanitizes finite entries and auto-pads `raw_dim -> eff_dim`;
//   - Normalizes and extracts `eff_scale = (mips ? ||q||_2 : 1.0f)`;
//   - Applies Global-APL transverse projection (if `use_global_apl`) OR preserves unit `q_rot`
//     with `rq_perp = eff_scale` (if `keep_unit_scale` for Local-APL IVF);
//   - Runs native `PaleyPlan::transform_one_with_scratch` + int8 split + optional 1-bit sign pack.
inline void prepare_raw_query_cpp(
    const float* __restrict__ q_in,
    const PaleyPlan& plan,
    Metric metric,
    bool use_global_apl,
    bool keep_unit_scale,
    const float* __restrict__ mu_pole, // [eff_dim] or nullptr
    bool need_1bit,
    PreparedQueryScratch& s
) {
    const int32_t rdim = plan.raw_dim;
    const int32_t edim = plan.eff_dim;
    s.ensure(edim);

    double n2 = 0.0;
    for (int32_t j = 0; j < rdim; ++j) {
        float v = std::isfinite(q_in[j]) ? q_in[j] : 0.0f;
        s.q_pad[static_cast<size_t>(j)] = v;
        n2 += static_cast<double>(v) * static_cast<double>(v);
    }
    if (edim > rdim) {
        std::memset(s.q_pad.data() + rdim, 0, static_cast<size_t>(edim - rdim) * sizeof(float));
    }

    if (n2 < 1e-24) {
        std::fill(s.q_pad.begin(), s.q_pad.end(), 0.0f);
        std::fill(s.q_rot.begin(), s.q_rot.end(), 0.0f);
        std::fill(s.q_lo.begin(), s.q_lo.end(), static_cast<int8_t>(0));
        std::fill(s.q_hi.begin(), s.q_hi.end(), static_cast<int8_t>(0));
        if (need_1bit) std::fill(s.q_p1.begin(), s.q_p1.end(), static_cast<uint8_t>(0));
        s.bq = 0.0f;
        s.rq_perp = 0.0f;
        s.q_scale = 1e-12f / 127.0f;
        s.q_amp_1b = 0.0f;
        return;
    }

    const float qnorm = static_cast<float>(std::sqrt(n2));
    const float inv_n = 1.0f / qnorm;
    const float eff_scale = (metric == Metric::kMips) ? qnorm : 1.0f;

    // `q_pad` becomes raw query for MIPS FP16 rerank, or unit query for Cosine FP16 rerank
    std::vector<float>& q_rerank = s.q_pad;
    if (metric == Metric::kCosine) {
        for (int32_t j = 0; j < rdim; ++j) q_rerank[static_cast<size_t>(j)] *= inv_n;
    }

    if (use_global_apl && mu_pole != nullptr) {
        double dot_qm = 0.0;
        for (int32_t j = 0; j < rdim; ++j) {
            float qu = (metric == Metric::kCosine) ? q_rerank[static_cast<size_t>(j)] : (q_rerank[static_cast<size_t>(j)] * inv_n);
            dot_qm += static_cast<double>(qu) * static_cast<double>(mu_pole[j]);
        }
        float bq_unit = std::isfinite(dot_qm) ? static_cast<float>(std::max(-1.0, std::min(1.0, dot_qm))) : 0.0f;
        double u2 = 0.0;
        for (int32_t j = 0; j < edim; ++j) {
            float qu = (j < rdim)
                ? ((metric == Metric::kCosine) ? q_rerank[static_cast<size_t>(j)] : (q_rerank[static_cast<size_t>(j)] * inv_n))
                : 0.0f;
            float mp = std::isfinite(mu_pole[j]) ? mu_pole[j] : 0.0f;
            float uj = qu - bq_unit * mp;
            s.q_rot[static_cast<size_t>(j)] = uj; // temp hold before rotation
            u2 += static_cast<double>(uj) * static_cast<double>(uj);
        }
        if (!std::isfinite(u2) || u2 < 1e-24) {
            std::fill(s.q_rot.begin(), s.q_rot.end(), 0.0f);
            std::fill(s.q_lo.begin(), s.q_lo.end(), static_cast<int8_t>(0));
            std::fill(s.q_hi.begin(), s.q_hi.end(), static_cast<int8_t>(0));
            if (need_1bit) std::fill(s.q_p1.begin(), s.q_p1.end(), static_cast<uint8_t>(0));
            s.bq = bq_unit * eff_scale;
            s.rq_perp = 0.0f;
            s.q_scale = 1e-12f / 127.0f;
            s.q_amp_1b = 0.0f;
            return;
        }
        const double sqrt_u2 = std::sqrt(u2);
        const float inv_u = static_cast<float>(1.0 / sqrt_u2);
        for (int32_t j = 0; j < edim; ++j) s.q_rot[static_cast<size_t>(j)] *= inv_u;
        // Zero-allocation rotation of full `eff_dim` transverse vector
        plan.transform_padded_with_scratch(s.q_rot.data(), s.q_rot.data(), s.q_work.data());
        s.bq = bq_unit * eff_scale;
        s.rq_perp = static_cast<float>(sqrt_u2) * eff_scale;
    } else if (keep_unit_scale) {
        // Local-APL IVF: rotate pure unit vector, pass ||q||_2 via `rq_perp`
        for (int32_t j = 0; j < rdim; ++j) {
            s.q_rot[static_cast<size_t>(j)] = (metric == Metric::kCosine)
                ? q_rerank[static_cast<size_t>(j)]
                : (q_rerank[static_cast<size_t>(j)] * inv_n);
        }
        plan.transform_one_with_scratch(s.q_rot.data(), s.q_rot.data(), s.q_work.data());
        s.bq = 0.0f;
        s.rq_perp = eff_scale;
    } else {
        // Non-APL Flat/HNSW
        for (int32_t j = 0; j < rdim; ++j) {
            s.q_rot[static_cast<size_t>(j)] = (metric == Metric::kCosine)
                ? q_rerank[static_cast<size_t>(j)]
                : (q_rerank[static_cast<size_t>(j)] * inv_n);
        }
        plan.transform_one_with_scratch(s.q_rot.data(), s.q_rot.data(), s.q_work.data());
        s.bq = 0.0f;
        s.rq_perp = eff_scale;
    }

    prepare_query_i8_split(s.q_rot.data(), edim, s.q_lo.data(), s.q_hi.data(), s.q_scale);
    if (need_1bit) {
        s.q_amp_1b = s.rq_perp * pack_query_1bit_and_amp(s.q_rot.data(), edim, s.q_p1.data());
    } else {
        s.q_amp_1b = 0.0f;
    }
}

// -----------------------------------------------------------------------------
// 4. Unified Multi-Threaded Batch Encoder for Flat & HNSW (Global-APL / Non-APL)
//    Enforces consistent `inv_mips_scale` across 4-bit, 1-bit, E8-240, AND FP16!
// -----------------------------------------------------------------------------
inline void encode_global_batch_cpp(
    const float* X_raw,         // [N, raw_dim]
    int32_t N,
    const PaleyPlan& plan,
    Metric metric,
    float mips_norm_scale,
    bool use_apl,
    const float* mu_pole,       // [eff_dim] or nullptr
    const float* lut16_f32,     // [16] (nullptr -> default kLloyd4LutI8 * kLutI8InvScale)
    bool build_1bit,
    bool build_e8,
    bool build_fp16,
    int32_t n_threads,
    uint8_t* out_packed4,       // [N, eff_dim/2]
    uint16_t* out_alpha4,       // [N]
    uint16_t* out_beta_apl,     // [N] or nullptr
    uint8_t* out_packed1,       // [N, eff_dim/8] or nullptr
    uint16_t* out_alpha1,       // [N] or nullptr
    uint8_t* out_e8_codes,      // [N, eff_dim/8] or nullptr
    uint16_t* out_e8_alpha,     // [N] or nullptr
    uint16_t* out_fp16          // [N, eff_dim] or nullptr
) {
    if (!X_raw || N <= 0 || !out_packed4 || !out_alpha4) return;
    const int32_t rdim = plan.raw_dim;
    const int32_t edim = plan.eff_dim;
    const int32_t half = edim >> 1;
    const int32_t nb1  = edim >> 3;
    const float sqrt_d = std::sqrt(static_cast<float>(edim));
    const float inv_d  = 1.0f / static_cast<float>(edim);
    const float inv_ms = (metric == Metric::kMips && mips_norm_scale > 1e-30f) ? (1.0f / mips_norm_scale) : 1.0f;

    float def_lut[16];
    for (int k = 0; k < 16; ++k) def_lut[k] = static_cast<float>(kLloyd4LutI8[k]) * kLutI8InvScale;
    const float* lut = lut16_f32 ? lut16_f32 : def_lut;
    float mids[15];
    for (int k = 0; k < 15; ++k) mids[k] = 0.5f * (lut[k] + lut[k + 1]);

    const int32_t T = (n_threads <= 1 || N < 256) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), N);
    ThreadPool::instance().parallel_for(T, [&](int32_t t) {
        const int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
        const int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
        std::vector<float> x_unit(static_cast<size_t>(edim), 0.0f);
        std::vector<float> y_rot(static_cast<size_t>(edim), 0.0f);
        std::vector<float> scratch(static_cast<size_t>(edim), 0.0f);
        std::vector<float> res_e8(build_e8 ? static_cast<size_t>(edim) : 0, 0.0f);

        for (int32_t i = i0; i < i1; ++i) {
            const float* src = X_raw + static_cast<size_t>(i) * rdim;
            double n2 = 0.0;
            for (int32_t j = 0; j < rdim; ++j) {
                float v = std::isfinite(src[j]) ? src[j] : 0.0f;
                x_unit[static_cast<size_t>(j)] = v;
                n2 += static_cast<double>(v) * static_cast<double>(v);
            }
            if (edim > rdim) {
                std::memset(x_unit.data() + rdim, 0, static_cast<size_t>(edim - rdim) * sizeof(float));
            }

            const bool is_zero = (n2 < 1e-24);
            const float norm = is_zero ? 0.0f : static_cast<float>(std::sqrt(n2));
            const float inv_n = is_zero ? 0.0f : (1.0f / norm);
            const float scaled_norm = norm * inv_ms;

            // Optional FP16 exact rerank vector (strictly scaled by `inv_ms` in MIPS!)
            if (build_fp16 && out_fp16 != nullptr) {
                uint16_t* dst16 = out_fp16 + static_cast<size_t>(i) * edim;
                const float fp16_mul = (metric == Metric::kMips) ? inv_ms : inv_n;
                for (int32_t j = 0; j < rdim; ++j) {
                    dst16[j] = f32_to_fp16_bits_clamped(x_unit[static_cast<size_t>(j)] * fp16_mul);
                }
                for (int32_t j = rdim; j < edim; ++j) dst16[j] = 0u;
            }

            if (is_zero) {
                std::memset(out_packed4 + static_cast<size_t>(i) * half, 0, static_cast<size_t>(half));
                out_alpha4[i] = 0u;
                if (use_apl && out_beta_apl) out_beta_apl[i] = 0u;
                if (build_1bit && out_packed1 && out_alpha1) {
                    std::memset(out_packed1 + static_cast<size_t>(i) * nb1, 0, static_cast<size_t>(nb1));
                    out_alpha1[i] = 0u;
                }
                if (build_e8 && out_e8_codes && out_e8_alpha) {
                    std::memset(out_e8_codes + static_cast<size_t>(i) * nb1, 0, static_cast<size_t>(nb1));
                    out_e8_alpha[i] = 0u;
                }
                continue;
            }

            for (int32_t j = 0; j < rdim; ++j) x_unit[static_cast<size_t>(j)] *= inv_n;

            float r_perp = 1.0f;
            if (use_apl && mu_pole != nullptr) {
                double b_val = 0.0;
                for (int32_t j = 0; j < rdim; ++j) {
                    b_val += static_cast<double>(x_unit[static_cast<size_t>(j)]) * static_cast<double>(mu_pole[j]);
                }
                float b_clamped = std::isfinite(b_val) ? static_cast<float>(std::max(-1.0, std::min(1.0, b_val))) : 0.0f;
                if (out_beta_apl) {
                    out_beta_apl[i] = (metric == Metric::kMips)
                        ? f32_to_fp16_bits_clamped(b_clamped * scaled_norm)
                        : f32_to_fp16_bits_clamped(b_clamped);
                }

                // Theorem 3(a) Eq. (14)-(15): compute exact FP32/FP64 orthogonal complement
                // so vectors in the polar cap (beta_u in (0.999756, 1)) retain exact transverse scale!
                double u2 = 0.0;
                for (int32_t j = 0; j < edim; ++j) {
                    float mp = std::isfinite(mu_pole[j]) ? mu_pole[j] : 0.0f;
                    float uj = x_unit[static_cast<size_t>(j)] - b_clamped * mp;
                    x_unit[static_cast<size_t>(j)] = uj;
                    u2 += static_cast<double>(uj) * static_cast<double>(uj);
                }
                if (!std::isfinite(u2) || u2 < 1e-24) {
                    std::memset(out_packed4 + static_cast<size_t>(i) * half, 0, static_cast<size_t>(half));
                    out_alpha4[i] = 0u;
                    if (build_1bit && out_packed1 && out_alpha1) {
                        std::memset(out_packed1 + static_cast<size_t>(i) * nb1, 0, static_cast<size_t>(nb1));
                        out_alpha1[i] = 0u;
                    }
                    if (build_e8 && out_e8_codes && out_e8_alpha) {
                        std::memset(out_e8_codes + static_cast<size_t>(i) * nb1, 0, static_cast<size_t>(nb1));
                        out_e8_alpha[i] = 0u;
                    }
                    continue;
                }
                const double sqrt_u2 = std::sqrt(u2);
                const float inv_u = static_cast<float>(1.0 / sqrt_u2);
                for (int32_t j = 0; j < edim; ++j) x_unit[static_cast<size_t>(j)] *= inv_u;
                r_perp = static_cast<float>(sqrt_u2);
            }

            const float reff = (metric == Metric::kMips) ? (r_perp * scaled_norm) : r_perp;
            plan.transform_padded_with_scratch(x_unit.data(), y_rot.data(), scratch.data());

            uint8_t* p4 = out_packed4 + static_cast<size_t>(i) * half;
            float dot_yc = 0.0f, dot_cc = 0.0f;
            for (int32_t j = 0; j < half; ++j) {
                float y0 = y_rot[static_cast<size_t>(2 * j)];
                float y1 = y_rot[static_cast<size_t>(2 * j + 1)];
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
                float v0 = lut[c0], v1 = lut[c1];
                dot_yc += y0 * v0 + y1 * v1;
                dot_cc += v0 * v0 + v1 * v1;
            }
            const float a_unit = (dot_cc > 1e-12f && reff > 0.0f && std::isfinite(dot_yc)) ? (dot_yc / dot_cc) : 0.0f;
            out_alpha4[i] = f32_to_fp16_bits_clamped(a_unit * reff);

            if (build_1bit && out_packed1 && out_alpha1) {
                uint8_t* p1 = out_packed1 + static_cast<size_t>(i) * nb1;
                float l1_sum = 0.0f;
                for (int32_t b = 0; b < nb1; ++b) {
                    const float* yb = y_rot.data() + (b << 3);
                    uint8_t byte = 0;
                    for (int bit = 0; bit < 8; ++bit) {
                        float v = yb[bit];
                        if (v >= 0.0f) { byte |= static_cast<uint8_t>(1u << (7 - bit)); l1_sum += v; }
                        else { l1_sum -= v; }
                    }
                    p1[b] = byte;
                }
                out_alpha1[i] = f32_to_fp16_bits_clamped((l1_sum * inv_d) * reff);
            }

            if (build_e8 && out_e8_codes && out_e8_alpha) {
                const float a_u_i8 = a_unit * kLutI8InvScale;
                for (int32_t j = 0; j < half; ++j) {
                    uint8_t b = p4[j];
                    res_e8[static_cast<size_t>(2 * j)]     = y_rot[static_cast<size_t>(2 * j)]     - a_u_i8 * static_cast<float>(kLloyd4LutI8[b & 0x0F]);
                    res_e8[static_cast<size_t>(2 * j + 1)] = y_rot[static_cast<size_t>(2 * j + 1)] - a_u_i8 * static_cast<float>(kLloyd4LutI8[b >> 4]);
                }
                uint8_t* dst = out_e8_codes + static_cast<size_t>(i) * nb1;
                float sum_dot = 0.0f;
                for (int32_t blk = 0; blk < nb1; ++blk) {
                    float dv = 0.0f;
                    dst[blk] = e8_nearest_root_8d(res_e8.data() + (blk << 3), dv);
                    sum_dot += dv;
                }
                // Gram-Schmidt orthogonalized E8 scale: project `e8` onto `c4^perp` so `<r, e8_perp> = <r, e8>`
                const float dot_ce = e8_dot_packed4(dst, p4, nb1);
                const float e8_perp_norm2 = (dot_cc > 1e-12f)
                    ? std::max(0.25f * static_cast<float>(nb1), static_cast<float>(nb1) - (dot_ce * dot_ce) / dot_cc)
                    : static_cast<float>(nb1);
                out_e8_alpha[i] = f32_to_fp16_bits_clamped((sum_dot / e8_perp_norm2) * reff);
            }
        }
    });
}

} // namespace dot_sph
