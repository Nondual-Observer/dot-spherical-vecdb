// include/dot_sph/paley.hpp
// =============================================================================
// Pure C++17 Zero-Padding Non-Power-of-Two Paley Type-II Orthogonal Transform.
//   - Covers 100% (256/256) of multiples of 32 in [32, 8192] with ZERO padding
//     via 15 symmetric self-inverse Paley Type-II matrices H_m (including
//     GF(9) m=20 and GF(25) m=52), Radix-4/2 FWHT, and 2-block orthogonal seam.
//   - Automatically zero-pads arbitrary non-multiples of 32 (e.g. 100d -> 128d,
//     200d -> 224d, 300d -> 320d) inside the transform with zero Python overhead!
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#pragma once

#include "core.hpp"
#include "thread_pool.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace dot_sph {

inline constexpr int32_t kSupportedPaleyM[15] = {
    1, 12, 20, 28, 36, 52, 60, 76, 84, 108, 124, 148, 204, 220, 228
};

struct PaleyBlock {
    int32_t m = 1;
    int32_t p = 32;
    int32_t len() const noexcept { return m * p; }
};

inline int32_t align_dim32(int32_t raw_dim) noexcept {
    if (raw_dim <= 0 || raw_dim > kMaxSupportedDim) return 0;
    return ((raw_dim + 31) / 32) * 32;
}

inline bool is_odd_prime(int32_t n) noexcept {
    if (n < 3 || (n & 1) == 0) return false;
    for (int32_t d = 3; d * d <= n; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

// Build normalized symmetric self-inverse Paley Type-II Hadamard matrix H_m / sqrt(m)
// Identical bit-for-bit to `paley_core.build_paley2_matrix(m)`.
inline std::vector<float> build_paley2_matrix_uncached(int32_t m) {
    if (m == 1) {
        return std::vector<float>(1, 1.0f);
    }

    const int32_t q = (m / 2) - 1;
    std::vector<int8_t> Q(static_cast<size_t>(q) * q, 0);

    if (q == 9) {
        // GF(9) = F_3[x] / (x^2 + 1): (a + bx)^2 = (a^2 - b^2) + 2ab x (mod 3)
        bool is_sq[3][3] = {{false}};
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                if (a == 0 && b == 0) continue;
                int r0 = ((a * a - b * b) % 3 + 3) % 3;
                int r1 = (2 * a * b) % 3;
                is_sq[r0][r1] = true;
            }
        }
        for (int i = 0; i < 9; ++i) {
            int a1 = i / 3, b1 = i % 3;
            for (int j = 0; j < 9; ++j) {
                if (i == j) continue;
                int a2 = j / 3, b2 = j % 3;
                int da = (a1 - a2 + 3) % 3;
                int db = (b1 - b2 + 3) % 3;
                Q[static_cast<size_t>(i) * 9 + j] = is_sq[da][db] ? 1 : -1;
            }
        }
    } else if (q == 25) {
        // GF(25) = F_5[x] / (x^2 - 2): (a + bx)^2 = (a^2 + 2b^2) + 2ab x (mod 5)
        bool is_sq[5][5] = {{false}};
        for (int a = 0; a < 5; ++a) {
            for (int b = 0; b < 5; ++b) {
                if (a == 0 && b == 0) continue;
                int r0 = (a * a + 2 * b * b) % 5;
                int r1 = (2 * a * b) % 5;
                is_sq[r0][r1] = true;
            }
        }
        for (int i = 0; i < 25; ++i) {
            int a1 = i / 5, b1 = i % 5;
            for (int j = 0; j < 25; ++j) {
                if (i == j) continue;
                int a2 = j / 5, b2 = j % 5;
                int da = (a1 - a2 + 5) % 5;
                int db = (b1 - b2 + 5) % 5;
                Q[static_cast<size_t>(i) * 25 + j] = is_sq[da][db] ? 1 : -1;
            }
        }
    } else {
        std::vector<uint8_t> is_sq(static_cast<size_t>(q), 0);
        for (int32_t x = 1; x < q; ++x) {
            is_sq[static_cast<size_t>((static_cast<int64_t>(x) * x) % q)] = 1;
        }
        for (int32_t i = 0; i < q; ++i) {
            for (int32_t j = 0; j < q; ++j) {
                if (i == j) continue;
                int32_t diff = (i - j + q) % q;
                Q[static_cast<size_t>(i) * q + j] = is_sq[static_cast<size_t>(diff)] ? 1 : -1;
            }
        }
    }

    const int32_t n = q + 1;
    std::vector<int8_t> C(static_cast<size_t>(n) * n, 0);
    for (int32_t k = 1; k < n; ++k) {
        C[static_cast<size_t>(k)] = 1;
        C[static_cast<size_t>(k) * n] = 1;
    }
    for (int32_t i = 0; i < q; ++i) {
        for (int32_t j = 0; j < q; ++j) {
            C[static_cast<size_t>(i + 1) * n + (j + 1)] = Q[static_cast<size_t>(i) * q + j];
        }
    }

    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(m)));
    std::vector<float> H(static_cast<size_t>(m) * m, 0.0f);
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) {
            int8_t v = C[static_cast<size_t>(i) * n + j];
            float b00, b01, b10, b11;
            if (v == 0) {
                b00 =  scale; b01 = -scale;
                b10 = -scale; b11 = -scale;
            } else if (v > 0) {
                b00 =  scale; b01 =  scale;
                b10 =  scale; b11 = -scale;
            } else {
                b00 = -scale; b01 = -scale;
                b10 = -scale; b11 =  scale;
            }
            H[static_cast<size_t>(2 * i)     * m + (2 * j)]     = b00;
            H[static_cast<size_t>(2 * i)     * m + (2 * j + 1)] = b01;
            H[static_cast<size_t>(2 * i + 1) * m + (2 * j)]     = b10;
            H[static_cast<size_t>(2 * i + 1) * m + (2 * j + 1)] = b11;
        }
    }
    return H;
}

// Race-free, rehash-free process-wide Paley matrix table:
//   - All 15 canonical `kSupportedPaleyM` sizes live in a fixed `std::array` of
//     `std::once_flag`-guarded immutable vectors (guaranteed stable `.data()` pointers
//     and C++17 happens-before visibility with zero lock contention after first init).
//   - Any non-standard direct call falls back to a mutex-guarded `std::deque` whose
//     `emplace_back` never invalidates existing references or `.data()` pointers.
inline const std::vector<float>& get_paley2_matrix(int32_t m) {
    struct PaleySlot {
        std::once_flag once;
        std::vector<float> mat;
    };
    static std::array<PaleySlot, 15> kFixedSlots;
    for (size_t idx = 0; idx < 15; ++idx) {
        if (kSupportedPaleyM[idx] == m) {
            auto& slot = kFixedSlots[idx];
            std::call_once(slot.once, [m, &slot]() {
                slot.mat = build_paley2_matrix_uncached(m);
            });
            return slot.mat;
        }
    }

    static std::mutex extra_mtx;
    static std::deque<std::pair<int32_t, std::vector<float>>> extra_slots;
    std::lock_guard<std::mutex> lk(extra_mtx);
    for (const auto& kv : extra_slots) {
        if (kv.first == m) return kv.second;
    }
    extra_slots.emplace_back(m, build_paley2_matrix_uncached(m));
    return extra_slots.back().second;
}

inline bool find_single_paley_block(int32_t dim, bool require_mult32, PaleyBlock& out) noexcept {
    if (dim <= 0 || (require_mult32 && (dim % 32 != 0))) return false;
    if ((dim & (dim - 1)) == 0) {
        out = PaleyBlock{1, dim};
        return true;
    }
    for (int32_t m : kSupportedPaleyM) {
        if (m == 1) continue;
        if (dim % m == 0) {
            int32_t p = dim / m;
            if (p >= 1 && (p & (p - 1)) == 0) {
                if (!require_mult32 || ((m * p) % 32 == 0 && p >= 8)) {
                    int32_t q = (m / 2) - 1;
                    if (q == 9 || q == 25 || is_odd_prime(q)) {
                        out = PaleyBlock{m, p};
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

inline bool decompose_paley2_blocks(int32_t eff_dim, std::vector<PaleyBlock>& out_blocks) {
    out_blocks.clear();
    if (eff_dim <= 0) return false;
    PaleyBlock b1;
    if (find_single_paley_block(eff_dim, false, b1)) {
        out_blocks.push_back(b1);
        return true;
    }
    if (eff_dim % 32 == 0) {
        for (int32_t d1 = eff_dim - 32; d1 >= 32; d1 -= 32) {
            int32_t d2 = eff_dim - d1;
            if (d1 < d2) break;
            PaleyBlock p1, p2;
            if (find_single_paley_block(d1, true, p1) && find_single_paley_block(d2, true, p2)) {
                out_blocks.push_back(p1);
                out_blocks.push_back(p2);
                return true;
            }
        }
    }
    return false;
}

// Fast in-place Radix-4 / Radix-2 FWHT normalized by 1/sqrt(p)
inline void fwht_radix4_slice_f32(float* __restrict__ v, int32_t p, float scale) noexcept {
    if (p <= 1) return;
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

// Fast SIMD-friendly `out[m, p] = Hm[m, m] * in[m, p]` (p is always a power of 2)
inline void paley_hm_matmul(
    const float* __restrict__ Hm,
    int32_t m,
    const float* __restrict__ in_mp,
    int32_t p,
    float* __restrict__ out_mp
) noexcept {
    for (int32_t r = 0; r < m; ++r) {
        float* dst = out_mp + static_cast<size_t>(r) * p;
        const float* hrow = Hm + static_cast<size_t>(r) * m;
        const float h0 = hrow[0];
        const float* s0 = in_mp;
        for (int32_t j = 0; j < p; ++j) dst[j] = h0 * s0[j];
        for (int32_t k = 1; k < m; ++k) {
            const float hk = hrow[k];
            const float* sk = in_mp + static_cast<size_t>(k) * p;
            for (int32_t j = 0; j < p; ++j) dst[j] += hk * sk[j];
        }
    }
}

// Self-contained Paley-II Orthogonal Transform Plan (thread-safe, zero heap allocs per vector!)
class PaleyPlan {
public:
    int32_t raw_dim = 0;
    int32_t eff_dim = 0;
    uint32_t seed = 20261204u;
    SignMode sign_mode = SignMode::kSplitMix64;
    std::vector<PaleyBlock> blocks;
    std::vector<const float*> hm_ptrs;
    std::vector<float> fwht_scales;
    std::vector<float> sign_flip;  // [eff_dim] in {-1.0f, +1.0f}
    std::vector<float> seam_signs; // [eff_dim] in {-1.0f, +1.0f} for 2-block seam

    PaleyPlan() = default;

    bool init(int32_t in_raw_dim, uint32_t in_seed = 20261204u, SignMode mode = SignMode::kSplitMix64) {
        if (in_raw_dim <= 0 || in_raw_dim > kMaxSupportedDim) return false;
        raw_dim = in_raw_dim;
        eff_dim = align_dim32(in_raw_dim);
        if (eff_dim <= 0) return false;
        // If eff_dim > 8192 and doesn't factor into 1/2 Paley blocks, round up to next power of 2
        if (!decompose_paley2_blocks(eff_dim, blocks)) {
            int32_t pow2 = 32;
            while (pow2 < eff_dim && pow2 < kMaxSupportedDim) pow2 <<= 1;
            if (pow2 < eff_dim) return false;
            eff_dim = pow2;
            if (!decompose_paley2_blocks(eff_dim, blocks)) return false;
        }
        seed = in_seed;
        sign_mode = mode;

        hm_ptrs.resize(blocks.size(), nullptr);
        fwht_scales.resize(blocks.size(), 1.0f);
        for (size_t b = 0; b < blocks.size(); ++b) {
            if (blocks[b].m > 1) {
                hm_ptrs[b] = get_paley2_matrix(blocks[b].m).data();
            }
            fwht_scales[b] = (blocks[b].p > 1)
                ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(blocks[b].p)))
                : 1.0f;
        }

        sign_flip.assign(static_cast<size_t>(eff_dim), 1.0f);
        seam_signs.assign(static_cast<size_t>(eff_dim), 1.0f);
        if (mode == SignMode::kSplitMix64) {
            uint64_t h1 = splitmix64(static_cast<uint64_t>(seed) + static_cast<uint64_t>(eff_dim));
            uint64_t h2 = splitmix64(static_cast<uint64_t>(seed) + static_cast<uint64_t>(eff_dim) + 7919ULL);
            for (int32_t j = 0; j < eff_dim; ++j) {
                if ((j & 63) == 0) { h1 = splitmix64(h1); h2 = splitmix64(h2); }
                sign_flip[static_cast<size_t>(j)]  = (((h1 >> (j & 63)) & 1ULL) != 0ULL) ? 1.0f : -1.0f;
                seam_signs[static_cast<size_t>(j)] = (((h2 >> (j & 63)) & 1ULL) != 0ULL) ? 1.0f : -1.0f;
            }
        }
        return true;
    }

    bool set_custom_signs(const float* custom_flip, const float* custom_seam = nullptr) {
        if (!custom_flip || eff_dim <= 0) return false;
        const size_t ed = static_cast<size_t>(eff_dim);
        if (!all_finite_f32(custom_flip, ed)) return false;
        if (custom_seam && !all_finite_f32(custom_seam, ed)) return false;
        sign_mode = SignMode::kCustom;
        sign_flip.assign(custom_flip, custom_flip + eff_dim);
        if (custom_seam) {
            seam_signs.assign(custom_seam, custom_seam + eff_dim);
        }
        return true;
    }

    // Forward transform Q_D on 1 vector: reads `in_len` floats from `x_in` (auto-zero-pads to `eff_dim`),
    // writes `eff_dim` rotated floats into `y_out` (may alias `x_in`!) using `scratch` of size `eff_dim`.
    void transform_n_with_scratch(
        const float* x_in,
        int32_t in_len,
        float* y_out,
        float* __restrict__ scratch
    ) const noexcept {
        const int32_t copy_len = std::min<int32_t>(std::max<int32_t>(0, in_len), eff_dim);
        const bool use_sf = (sign_mode != SignMode::kNone);
        if (use_sf) {
            const float* sf = sign_flip.data();
            for (int32_t j = 0; j < copy_len; ++j) {
                float v = std::isfinite(x_in[j]) ? x_in[j] : 0.0f;
                scratch[j] = v * sf[j];
            }
        } else {
            for (int32_t j = 0; j < copy_len; ++j) {
                scratch[j] = std::isfinite(x_in[j]) ? x_in[j] : 0.0f;
            }
        }
        if (eff_dim > copy_len) {
            std::memset(scratch + copy_len, 0, static_cast<size_t>(eff_dim - copy_len) * sizeof(float));
        }

        int32_t off = 0;
        for (size_t b = 0; b < blocks.size(); ++b) {
            const int32_t m = blocks[b].m;
            const int32_t p = blocks[b].p;
            const int32_t blen = m * p;
            float* sub = scratch + off;
            const float sc = fwht_scales[b];
            if (p > 1) {
                for (int32_t r = 0; r < m; ++r) {
                    fwht_radix4_slice_f32(sub + static_cast<size_t>(r) * p, p, sc);
                }
            }
            if (m > 1) {
                paley_hm_matmul(hm_ptrs[b], m, sub, p, y_out + off);
            } else {
                std::memcpy(y_out + off, sub, static_cast<size_t>(blen) * sizeof(float));
            }
            off += blen;
        }

        if (blocks.size() == 2) {
            apply_seam_one(y_out, false);
        }
    }

    void transform_one_with_scratch(
        const float* x_raw,
        float* y_out,
        float* __restrict__ scratch
    ) const noexcept {
        transform_n_with_scratch(x_raw, raw_dim, y_out, scratch);
    }

    void transform_padded_with_scratch(
        const float* x_eff,
        float* y_out,
        float* __restrict__ scratch
    ) const noexcept {
        transform_n_with_scratch(x_eff, eff_dim, y_out, scratch);
    }

    // Exact inverse transform Q_D^T on 1 rotated vector `y_rot[eff_dim]` -> `x_out[eff_dim]` (may alias `y_rot`)
    void inverse_one_with_scratch(
        const float* y_rot,
        float* x_out,
        float* __restrict__ scratch
    ) const noexcept {
        std::memcpy(scratch, y_rot, static_cast<size_t>(eff_dim) * sizeof(float));
        if (blocks.size() == 2) {
            apply_seam_one(scratch, true);
        }
        int32_t off = 0;
        for (size_t b = 0; b < blocks.size(); ++b) {
            const int32_t m = blocks[b].m;
            const int32_t p = blocks[b].p;
            const int32_t blen = m * p;
            float* sub = scratch + off;
            const float sc = fwht_scales[b];
            if (p > 1) {
                for (int32_t r = 0; r < m; ++r) {
                    fwht_radix4_slice_f32(sub + static_cast<size_t>(r) * p, p, sc);
                }
            }
            if (m > 1) {
                paley_hm_matmul(hm_ptrs[b], m, sub, p, x_out + off);
            } else {
                std::memcpy(x_out + off, sub, static_cast<size_t>(blen) * sizeof(float));
            }
            off += blen;
        }
        if (sign_mode != SignMode::kNone) {
            const float* sf = sign_flip.data();
            for (int32_t j = 0; j < eff_dim; ++j) x_out[j] *= sf[j];
        }
    }

    void transform_batch(
        const float* X_raw, // [N, raw_dim]
        int32_t N,
        float* Y_rot,       // [N, eff_dim]
        int32_t n_threads
    ) const {
        if (!X_raw || !Y_rot || N <= 0 || eff_dim <= 0) return;
        const int32_t T = (n_threads <= 1 || N < 16) ? 1 : std::min<int32_t>(std::min<int32_t>(n_threads, 16), N);
        ThreadPool::instance().parallel_for(T, [&](int32_t t) {
            const int32_t i0 = static_cast<int32_t>((static_cast<int64_t>(N) * t) / T);
            const int32_t i1 = static_cast<int32_t>((static_cast<int64_t>(N) * (t + 1)) / T);
            std::vector<float> scratch(static_cast<size_t>(eff_dim));
            for (int32_t i = i0; i < i1; ++i) {
                transform_one_with_scratch(
                    X_raw + static_cast<size_t>(i) * raw_dim,
                    Y_rot + static_cast<size_t>(i) * eff_dim,
                    scratch.data()
                );
            }
        });
    }

private:
    void apply_seam_one(float* __restrict__ y, bool inverse) const noexcept {
        const int32_t len1 = blocks[0].len();
        const int32_t len2 = blocks[1].len();
        const int32_t half_mix = std::min(len1, len2);
        const int32_t off2 = len1;
        const float inv_s2 = 0.7071067811865475244f;
        const bool use_s2 = (sign_mode != SignMode::kNone);
        const float* s2 = seam_signs.data();

        if (!inverse) {
            for (int32_t j = 0; j < half_mix; ++j) {
                float a = use_s2 ? (y[j] * s2[j]) : y[j];
                float b = use_s2 ? (y[off2 + j] * s2[off2 + j]) : y[off2 + j];
                y[j]        = (a + b) * inv_s2;
                y[off2 + j] = (a - b) * inv_s2;
            }
            if (len1 > half_mix) {
                const int32_t ts = len1 - half_mix;
                for (int32_t j = 0; j < half_mix; ++j) {
                    float a2 = y[ts + j];
                    float b2 = y[off2 + j];
                    y[ts + j]   = (a2 + b2) * inv_s2;
                    y[off2 + j] = (a2 - b2) * inv_s2;
                }
            }
        } else {
            if (len1 > half_mix) {
                const int32_t ts = len1 - half_mix;
                for (int32_t j = 0; j < half_mix; ++j) {
                    float a2 = y[ts + j];
                    float b2 = y[off2 + j];
                    y[ts + j]   = (a2 + b2) * inv_s2;
                    y[off2 + j] = (a2 - b2) * inv_s2;
                }
            }
            for (int32_t j = 0; j < half_mix; ++j) {
                float a = y[j];
                float b = y[off2 + j];
                float r0 = (a + b) * inv_s2;
                float r1 = (a - b) * inv_s2;
                y[j]        = use_s2 ? (r0 * s2[j]) : r0;
                y[off2 + j] = use_s2 ? (r1 * s2[off2 + j]) : r1;
            }
        }
    }
};

} // namespace dot_sph
