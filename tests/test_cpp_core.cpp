// tests/test_cpp_core.cpp
// =============================================================================
// Direct C++17 Unit, Hostile Fuzzing & Sanitizer Suite (ASan + UBSan + TSan)
// for DOT Spherical VecDB (`SVDB3` Modular Engine).
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================

#include "dot_sph/c_api.h"
#include "dot_sph/core.hpp"
#include "dot_sph/thread_pool.hpp"
#include "dot_sph/paley.hpp"
#include "dot_sph/simd_kernels.hpp"
#include "dot_sph/codec.hpp"
#include "dot_sph/io_mmap.hpp"

#if defined(SPH_TEST_STAGE2)
  #include "dot_sph/flat_index.hpp"
  #include "dot_sph/ivf_index.hpp"
  #include "dot_sph/hnsw_index.hpp"
#endif

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
  #include <process.h>
#else
  #include <unistd.h>
#endif

// Isolated global `operator new/delete` OOM fault-injection hooks (tests/test_oom_allocator.cpp).
// Kept in a separate TU so GCC 12-14 (-O3 -Werror) never triggers -Wmismatched-new-delete.
namespace dot_sph_test {
void oom_set_fail_after(int64_t n) noexcept;
void oom_reset() noexcept;
bool oom_injector_enabled() noexcept;
} // namespace dot_sph_test

static std::string test_tmp_path(const char* name) {
#if defined(_WIN32)
    const char* dir = std::getenv("TEMP");
    if (!dir || !dir[0]) dir = std::getenv("TMP");
    if (!dir || !dir[0]) dir = ".";
    const uint64_t pid = static_cast<uint64_t>(::_getpid());
    std::string base(dir);
    if (!base.empty() && base.back() != '\\' && base.back() != '/') base.push_back('\\');
#else
    const char* dir = std::getenv("TMPDIR");
    if (!dir || !dir[0]) dir = "/tmp";
    const uint64_t pid = static_cast<uint64_t>(::getpid());
    std::string base(dir);
    if (!base.empty() && base.back() != '/') base.push_back('/');
#endif
    return base + "dot_sph_test_" + std::to_string(pid) + "_" + name;
}

using namespace dot_sph;

#define CHECK_TRUE(cond, msg)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);  \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

static float rand_normal_approx(uint64_t& st) {
    // Box-Muller free Irwin-Hall 12-uniform sum ~ N(0, 1)
    double s = -6.0;
    for (int k = 0; k < 12; ++k) {
        st = splitmix64(st);
        s += static_cast<double>(st >> 11) * (1.0 / 9007199254740992.0);
    }
    return static_cast<float>(s);
}

static void test_paley_256_and_non_mult32() {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    // 1. All 256/256 multiples of 32 in [32, 8192] must decompose into <= 2 blocks with ZERO padding!
    for (int32_t dim = 32; dim <= 8192; dim += 32) {
        std::vector<PaleyBlock> blks;
        bool ok = decompose_paley2_blocks(dim, blks);
        CHECK_TRUE(ok && !blks.empty() && blks.size() <= 2, "256/256 zero-padding Paley decomposition failed");
        int32_t sum = 0;
        for (const auto& b : blks) sum += b.len();
        CHECK_TRUE(sum == dim, "Paley block lengths must sum to dim");
    }

    // 2. Orthogonality & exact inverse across key single-block, GF(9), GF(25), 2-block seam, and non-mult32 dims
    const int32_t test_dims[] = {17, 32, 100, 200, 300, 384, 768, 784, 1280, 1408, 1536, 1664, 3072};
    for (int32_t rdim : test_dims) {
        for (SignMode mode : {SignMode::kNone, SignMode::kSplitMix64}) {
            PaleyPlan plan;
            CHECK_TRUE(plan.init(rdim, 20261204u, mode), "PaleyPlan::init failed");
            if (rdim % 32 == 0) {
                CHECK_TRUE(plan.eff_dim == rdim, "mult32 must have 0 padding");
            } else {
                CHECK_TRUE(plan.eff_dim == align_dim32(rdim), "non-mult32 must align to next mult of 32");
            }

            std::vector<float> x(static_cast<size_t>(rdim)), y(static_cast<size_t>(rdim));
            double dot_xy = 0.0;
            for (int32_t j = 0; j < rdim; ++j) {
                x[static_cast<size_t>(j)] = rand_normal_approx(rng);
                y[static_cast<size_t>(j)] = rand_normal_approx(rng);
                dot_xy += static_cast<double>(x[static_cast<size_t>(j)]) * y[static_cast<size_t>(j)];
            }

            std::vector<float> qx(static_cast<size_t>(plan.eff_dim)), qy(static_cast<size_t>(plan.eff_dim));
            std::vector<float> rec(static_cast<size_t>(plan.eff_dim)), scratch(static_cast<size_t>(plan.eff_dim));
            plan.transform_one_with_scratch(x.data(), qx.data(), scratch.data());
            plan.transform_one_with_scratch(y.data(), qy.data(), scratch.data());

            double dot_qxqy = 0.0;
            for (int32_t j = 0; j < plan.eff_dim; ++j) {
                dot_qxqy += static_cast<double>(qx[static_cast<size_t>(j)]) * qy[static_cast<size_t>(j)];
            }
            const double rel_err = std::fabs(dot_xy - dot_qxqy) / (std::fabs(dot_xy) + 1.0);
            CHECK_TRUE(rel_err < 2e-5, "Paley-II failed inner-product isometry");

            plan.inverse_one_with_scratch(qx.data(), rec.data(), scratch.data());
            for (int32_t j = 0; j < rdim; ++j) {
                CHECK_TRUE(std::fabs(rec[static_cast<size_t>(j)] - x[static_cast<size_t>(j)]) < 1e-4f,
                           "Paley-II inverse failed on active coordinates");
            }
            for (int32_t j = rdim; j < plan.eff_dim; ++j) {
                CHECK_TRUE(std::fabs(rec[static_cast<size_t>(j)]) < 1e-4f,
                           "Paley-II inverse failed on zero-padded tail");
            }
        }
    }
    std::printf("  [PASS] PaleyPlan: 256/256 zero-padding + GF(9)/GF(25) + 2-block seam + non-mult32 auto-pad\n");
}

static void test_simd_bit_exact_parity() {
    uint64_t rng = 0xCAFEBABE12345678ULL;
    const int32_t half_dims[] = {16, 48, 80, 160, 192, 384, 704, 768};
    for (int32_t hd : half_dims) {
        const int32_t dim = hd * 2;
        std::vector<uint8_t> rows(4 * static_cast<size_t>(hd));
        for (auto& b : rows) {
            rng = splitmix64(rng);
            b = static_cast<uint8_t>(rng & 0xFFu);
        }
        std::vector<float> qf(4 * static_cast<size_t>(dim));
        for (auto& v : qf) v = rand_normal_approx(rng);

        std::vector<int8_t> q_lo(4 * static_cast<size_t>(hd)), q_hi(4 * static_cast<size_t>(hd));
        float q_sc[4];
        for (int q = 0; q < 4; ++q) {
            prepare_query_i8_split(
                qf.data() + static_cast<size_t>(q) * dim, dim,
                q_lo.data() + static_cast<size_t>(q) * hd,
                q_hi.data() + static_cast<size_t>(q) * hd,
                q_sc[q]
            );
        }

        // Compare `dot_sph4_i8` vs `dot_sph4_i8_4x` vs `dot_sph4_2v_4q` vs scalar reference
        for (int q = 0; q < 4; ++q) {
            const int8_t* ql = q_lo.data() + static_cast<size_t>(q) * hd;
            const int8_t* qh = q_hi.data() + static_cast<size_t>(q) * hd;
            int32_t s4[4] = {0, 0, 0, 0};
            dot_sph4_i8_4x(
                rows.data() + 0 * hd, rows.data() + 1 * hd,
                rows.data() + 2 * hd, rows.data() + 3 * hd,
                ql, qh, hd, s4[0], s4[1], s4[2], s4[3]
            );
            for (int r = 0; r < 4; ++r) {
                const uint8_t* rp = rows.data() + static_cast<size_t>(r) * hd;
                int32_t s1 = dot_sph4_i8(rp, ql, qh, hd);
                int32_t ref = 0;
                for (int32_t j = 0; j < hd; ++j) {
                    ref += static_cast<int32_t>(kLloyd4LutI8[rp[j] & 0x0F]) * ql[j]
                         + static_cast<int32_t>(kLloyd4LutI8[rp[j] >> 4])   * qh[j];
                }
                CHECK_TRUE(s1 == ref && s4[r] == ref, "4-bit SIMD integer dot mismatch!");
            }
        }

        int32_t m01[2][4], m23[2][4];
        dot_sph4_2v_4q(
            rows.data() + 0 * hd, rows.data() + 1 * hd,
            q_lo.data() + 0 * hd, q_hi.data() + 0 * hd,
            q_lo.data() + 1 * hd, q_hi.data() + 1 * hd,
            q_lo.data() + 2 * hd, q_hi.data() + 2 * hd,
            q_lo.data() + 3 * hd, q_hi.data() + 3 * hd,
            hd, m01
        );
        dot_sph4_2v_4q(
            rows.data() + 2 * hd, rows.data() + 3 * hd,
            q_lo.data() + 0 * hd, q_hi.data() + 0 * hd,
            q_lo.data() + 1 * hd, q_hi.data() + 1 * hd,
            q_lo.data() + 2 * hd, q_hi.data() + 2 * hd,
            q_lo.data() + 3 * hd, q_hi.data() + 3 * hd,
            hd, m23
        );
        for (int q = 0; q < 4; ++q) {
            const int8_t* ql = q_lo.data() + static_cast<size_t>(q) * hd;
            const int8_t* qh = q_hi.data() + static_cast<size_t>(q) * hd;
            CHECK_TRUE(m01[0][q] == dot_sph4_i8(rows.data() + 0 * hd, ql, qh, hd), "2v_4q row 0 mismatch");
            CHECK_TRUE(m01[1][q] == dot_sph4_i8(rows.data() + 1 * hd, ql, qh, hd), "2v_4q row 1 mismatch");
            CHECK_TRUE(m23[0][q] == dot_sph4_i8(rows.data() + 2 * hd, ql, qh, hd), "2v_4q row 2 mismatch");
            CHECK_TRUE(m23[1][q] == dot_sph4_i8(rows.data() + 3 * hd, ql, qh, hd), "2v_4q row 3 mismatch");
        }
    }
    std::printf("  [PASS] SIMD Kernels (%s): bit-exact parity across 1x1, 4x1, and 2v_4q Micro-GEMM\n",
                active_backend_name());
}

static void test_bitset_and_nested_pool() {
    // 1. BitsetView non-multiple-of-64 tail & tombstone masking
    const int32_t N = 137;
    std::vector<uint64_t> allow(3, 0ULL), del(3, 0ULL);
    for (int32_t i = 0; i < N; i += 3) {
        allow[static_cast<size_t>(i) >> 6] |= (1ULL << (i & 63));
    }
    for (int32_t i = 0; i < N; i += 6) {
        del[static_cast<size_t>(i) >> 6] |= (1ULL << (i & 63));
    }
    // Set junk bits beyond N=137 in word 2 to ensure tail mask clears them!
    allow[2] |= ~0ULL << 15;

    BitsetView bv{allow.data(), allow.size(), del.data(), del.size()};
    int32_t expected_cnt = 0;
    std::vector<int32_t> expected_ids;
    for (int32_t i = 0; i < N; ++i) {
        bool ok = (i % 3 == 0) && (i % 6 != 0);
        CHECK_TRUE(bv.is_allowed(i) == ok, "BitsetView::is_allowed mismatch");
        if (ok) {
            ++expected_cnt;
            expected_ids.push_back(i);
        }
    }
    CHECK_TRUE(bv.count_allowed(N) == expected_cnt, "BitsetView::count_allowed tail mismatch");
    std::vector<int32_t> iter_ids;
    bv.for_each_allowed(N, [&](int32_t id) { iter_ids.push_back(id); });
    CHECK_TRUE(iter_ids == expected_ids, "BitsetView::for_each_allowed mismatch");

    // 2. Nested ThreadPool::parallel_for (must NOT self-deadlock!)
    std::atomic<int64_t> total_acc{0};
    ThreadPool::instance().parallel_for(8, [&](int32_t outer) {
        ThreadPool::instance().parallel_for(4, [&](int32_t inner) {
            total_acc.fetch_add(outer * 10 + inner + 1, std::memory_order_relaxed);
        });
    });
    int64_t ref_acc = 0;
    for (int o = 0; o < 8; ++o)
        for (int in = 0; in < 4; ++in) ref_acc += o * 10 + in + 1;
    CHECK_TRUE(total_acc.load() == ref_acc, "Nested ThreadPool::parallel_for sum mismatch");
    std::printf("  [PASS] BitsetView & ThreadPool: non-64 tail masking + nested parallel_for deadlock-free\n");
}

static void test_codec_e8_and_mips_extreme_scales() {
    // 1. E8-240 unit norm & ADC exactness
    const auto& tbl = E8Tables::instance();
    for (int c = 0; c < 240; ++c) {
        float n2 = 0.0f;
        for (int k = 0; k < 8; ++k) n2 += tbl.roots[c][k] * tbl.roots[c][k];
        CHECK_TRUE(std::fabs(n2 - 1.0f) < 1e-5f, "E8 root not unit norm");
    }

    // 2. Extreme MIPS dynamic scales (1e-5 and 1e6) with FP16 rerank ([P0-1] regression gate!)
    uint64_t rng = 0x777788889999AAAAULL;
    const int32_t N = 64, raw_dim = 100; // non-multiple of 32!
    PaleyPlan plan;
    CHECK_TRUE(plan.init(raw_dim, 20261204u, SignMode::kSplitMix64), "plan init");
    const int32_t edim = plan.eff_dim; // 128

    for (float scale : {1e-5f, 1.0f, 1e5f}) {
        std::vector<float> X(static_cast<size_t>(N) * raw_dim);
        for (auto& v : X) v = rand_normal_approx(rng) * scale;

        const float ms = compute_mips_norm_scale(X.data(), N, raw_dim);
        std::vector<float> pole;
        compute_apl_pole_raw(X.data(), N, raw_dim, edim, pole);

        std::vector<uint8_t> p4(static_cast<size_t>(N) * (edim / 2));
        std::vector<uint16_t> a4(N), b4(N), a1(N), ae8(N);
        std::vector<uint8_t> p1(static_cast<size_t>(N) * (edim / 8));
        std::vector<uint8_t> ce8(static_cast<size_t>(N) * (edim / 8));
        std::vector<uint16_t> fp16(static_cast<size_t>(N) * edim);

        encode_global_batch_cpp(
            X.data(), N, plan, Metric::kMips, ms, true, pole.data(), nullptr,
            true, true, true, 4,
            p4.data(), a4.data(), b4.data(), p1.data(), a1.data(), ce8.data(), ae8.data(), fp16.data()
        );

        PreparedQueryScratch qs;
        prepare_raw_query_cpp(X.data(), plan, Metric::kMips, true, false, pole.data(), true, qs);

        // Exact FP32 self-dot of row 0 vs FP16 * mips_norm_scale score AND 4-bit * mips_norm_scale score
        float exact_dot = dot_fp32(X.data(), X.data(), raw_dim);
        float fp16_dot  = dot_fp16_f32(fp16.data(), qs.q_pad.data(), raw_dim) * ms;
        int32_t i8_dot  = dot_sph4_i8(p4.data(), qs.q_lo.data(), qs.q_hi.data(), edim / 2);
        float sph4_dot  = (fp16_bits_to_f32(b4[0]) * qs.bq
                         + fp16_bits_to_f32(a4[0]) * (qs.q_scale * kLutI8InvScale * qs.rq_perp) * static_cast<float>(i8_dot)) * ms;

        const float rel_fp16 = std::fabs(fp16_dot - exact_dot) / std::fabs(exact_dot);
        const float rel_sph4 = std::fabs(sph4_dot - exact_dot) / std::fabs(exact_dot);
        CHECK_TRUE(rel_fp16 < 5e-3f, "Extreme MIPS FP16 scale mismatch ([P0-1] regression!)");
        CHECK_TRUE(rel_sph4 < 0.15f, "Extreme MIPS 4-bit scale mismatch");
    }
    std::printf("  [PASS] Codec: Bridge 09 E8-240 + Extreme MIPS (1e-5 .. 1e5) FP16/4-bit exact scale parity\n");
}

static void test_svdb3_mmap_crc_and_oom_guard() {
    const std::string path = test_tmp_path("core_gate.svdb");
    std::vector<uint8_t> sec_a(384, 0x5Au);
    std::vector<int64_t> sec_b = {1001, 1002, 1003, 1004};

    Svdb3Header hdr{};
    std::memcpy(hdr.magic, "SVDB3FLT", 8);
    hdr.raw_dim = 100;
    hdr.eff_dim = 128;
    hdr.ntotal = 4;
    hdr.flags = kFlagUseApl;
    hdr.mips_norm_scale = 1.0f;

    Svdb3Writer writer;
    writer.add_vec(kSecPacked4, sec_a);
    writer.add_vec(kSecExtIds, sec_b);
    CHECK_TRUE(writer.write_atomic(path.c_str(), hdr) == Status::kOk, "Svdb3Writer::write_atomic failed");

    // 1. Read-only zero-copy `mmap` open + 64-byte pointer alignment check!
    {
        Svdb3Reader rdr;
        CHECK_TRUE(rdr.open(path.c_str(), "SVDB3FLT", true) == Status::kOk, "Svdb3Reader::open failed");
        DualStore<uint8_t> st_a;
        DualStore<int64_t> st_b;
        CHECK_TRUE(rdr.load_store(kSecPacked4, st_a, true, true, 384) == Status::kOk, "mmap bind packed4");
        CHECK_TRUE(rdr.load_store(kSecExtIds, st_b, true, true, 4) == Status::kOk, "mmap bind ext_ids");
        CHECK_TRUE(st_a.is_view() && st_b.is_view(), "DualStore must be in zero-copy view mode");
        CHECK_TRUE((reinterpret_cast<uintptr_t>(st_a.data()) & 63ULL) == 0ULL, "packed4 mmap pointer not 64B aligned!");
        CHECK_TRUE((reinterpret_cast<uintptr_t>(st_b.data()) & 63ULL) == 0ULL, "ext_ids mmap pointer not 64B aligned!");
        CHECK_TRUE(st_b[2] == 1003 && st_a[17] == 0x5Au, "mmap payload mismatch");
    }

    // 2. Hostile OOM/DoS fuzzing: forge 100-GB `elem_count` in Section 0 -> must return `kErrCorrupt` instantly!
    {
        const std::string oom_path = path + ".oom";
        std::FILE* fsrc = std::fopen(path.c_str(), "rb");
        std::fseek(fsrc, 0, SEEK_END);
        size_t sz = static_cast<size_t>(std::ftell(fsrc));
        std::fseek(fsrc, 0, SEEK_SET);
        std::vector<uint8_t> buf(sz);
        CHECK_TRUE(std::fread(buf.data(), 1, sz, fsrc) == sz, "fread");
        std::fclose(fsrc);

        // Corrupt `elem_count` in first Svdb3Section (offset 64 + 24) to 100 billion!
        uint64_t huge = 100000000000ULL;
        std::memcpy(buf.data() + sizeof(Svdb3Header) + offsetof(Svdb3Section, elem_count), &huge, 8);
        std::FILE* fdst = std::fopen(oom_path.c_str(), "wb");
        std::fwrite(buf.data(), 1, sz, fdst);
        std::fclose(fdst);

        Svdb3Reader bad;
        CHECK_TRUE(bad.open(oom_path.c_str(), "SVDB3FLT", false) == Status::kErrCorrupt,
                   "Forged 100GB section must be rejected with kErrCorrupt before allocation!");
        std::remove(oom_path.c_str());
    }

    // 3. Hostile 1-bit payload flip -> must return `kErrChecksum`!
    {
        const std::string crc_path = path + ".crc";
        std::FILE* fsrc = std::fopen(path.c_str(), "rb");
        std::fseek(fsrc, 0, SEEK_END);
        size_t sz = static_cast<size_t>(std::ftell(fsrc));
        std::fseek(fsrc, 0, SEEK_SET);
        std::vector<uint8_t> buf(sz);
        CHECK_TRUE(std::fread(buf.data(), 1, sz, fsrc) == sz, "fread");
        std::fclose(fsrc);

        buf[128] ^= 0x01u; // flip 1 bit inside 64B-aligned payload
        std::FILE* fdst = std::fopen(crc_path.c_str(), "wb");
        std::fwrite(buf.data(), 1, sz, fdst);
        std::fclose(fdst);

        Svdb3Reader bad_crc;
        CHECK_TRUE(bad_crc.open(crc_path.c_str(), "SVDB3FLT", true) == Status::kErrChecksum,
                   "1-bit payload corruption must trigger kErrChecksum!");
        std::remove(crc_path.c_str());
    }

    std::remove(path.c_str());
    std::printf("  [PASS] SVDB3 Container: 64B-aligned zero-copy mmap + FNV-1a CRC + 100GB OOM/DoS guard\n");
}

#if defined(SPH_TEST_STAGE2)
static void test_flat_engine_complete() {
    uint64_t rng = 0x1122334455667788ULL;
    const int32_t N = 512, nq = 21, raw_dim = 100, top_k = 10;
    std::vector<float> X(static_cast<size_t>(N) * raw_dim);
    std::vector<int64_t> ids(static_cast<size_t>(N));
    for (size_t i = 0; i < X.size(); ++i) X[i] = rand_normal_approx(rng) * 1e4f;
    for (int32_t i = 0; i < N; ++i) ids[static_cast<size_t>(i)] = 500000LL + i;

    FlatIndex idx;
    CHECK_TRUE(idx.init(raw_dim, Metric::kMips, kFlagUseApl | kFlagHas1Bit | kFlagHasE8) == Status::kOk, "FlatIndex::init");
    CHECK_TRUE(idx.add_raw(X.data(), ids.data(), N, 4) == Status::kOk, "FlatIndex::add_raw");

    // 1. Exact parity between `nq=1` (dot4x_64) and `nq=21` (2v_4q Micro-GEMM + tail)
    std::vector<int64_t> batch_ids(static_cast<size_t>(nq) * top_k);
    std::vector<float> batch_sc(static_cast<size_t>(nq) * top_k);
    CHECK_TRUE(idx.search_raw(X.data(), nq, top_k, 0, 40, nullptr, 0, 4, batch_ids.data(), batch_sc.data()) == Status::kOk,
               "FlatIndex batch search");
    for (int32_t q = 0; q < nq; ++q) {
        int64_t s_ids[top_k];
        float s_sc[top_k];
        CHECK_TRUE(idx.search_raw(X.data() + static_cast<size_t>(q) * raw_dim, 1, top_k, 0, 40, nullptr, 0, 2, s_ids, s_sc) == Status::kOk,
                   "FlatIndex 1q search");
        for (int32_t k = 0; k < top_k; ++k) {
            CHECK_TRUE(s_ids[k] == batch_ids[static_cast<size_t>(q) * top_k + k], "Flat 1q vs 2v_4q ID mismatch");
            CHECK_TRUE(std::fabs(s_sc[k] - batch_sc[static_cast<size_t>(q) * top_k + k]) <= 1e-2f * std::fabs(s_sc[k]) + 1e-4f,
                       "Flat 1q vs 2v_4q score mismatch");
        }
    }

    // 2. Delete top-1 of query 0 and verify tombstone removes it
    int64_t killed = batch_ids[0];
    int32_t rem_cnt = 0;
    CHECK_TRUE(idx.remove_ids(&killed, 1, &rem_cnt) == Status::kOk && rem_cnt == 1, "FlatIndex::remove_ids");
    int64_t after_ids[top_k];
    float after_sc[top_k];
    CHECK_TRUE(idx.search_raw(X.data(), 1, top_k, 64, 30, nullptr, 0, 1, after_ids, after_sc) == Status::kOk, "Flat cascade after delete");
    for (int32_t k = 0; k < top_k; ++k) CHECK_TRUE(after_ids[k] != killed, "Deleted ID leaked in FlatIndex!");

    // 3. Save -> zero-copy `view_mmap` -> verify read-only guard & exact search parity
    const std::string p = test_tmp_path("flat_engine.svdb");
    CHECK_TRUE(idx.save(p.c_str()) == Status::kOk, "FlatIndex::save");
    FlatIndex mm;
    CHECK_TRUE(mm.view_mmap(p.c_str(), true) == Status::kOk, "FlatIndex::view_mmap");
    CHECK_TRUE(mm.is_readonly_view && mm.packed4.is_view(), "FlatIndex must bind zero-copy mmap");
    CHECK_TRUE(mm.add_raw(X.data(), nullptr, 1, 1) == Status::kErrReadOnly, "Read-only mmap must reject add_raw");

    int64_t mm_ids[top_k];
    float mm_sc[top_k];
    CHECK_TRUE(mm.search_raw(X.data(), 1, top_k, 64, 30, nullptr, 0, 1, mm_ids, mm_sc) == Status::kOk, "Flat mmap search");
    for (int32_t k = 0; k < top_k; ++k) {
        CHECK_TRUE(mm_ids[k] == after_ids[k] && std::fabs(mm_sc[k] - after_sc[k]) < 1e-4f, "Flat mmap result mismatch");
    }
    (void)mm.init(32);
    std::remove(p.c_str());
    std::printf("  [PASS] FlatIndex (SVDB3FLT): non-mult32 + extreme MIPS + 2v_4q parity + tombstones + zero-copy mmap\n");
}

static void test_ivf_engine_complete() {
    uint64_t rng = 0x99AABBCCDDEEFF01ULL;
    const int32_t N = 1200, nq = 35, raw_dim = 300, top_k = 10; // 300d -> auto-align 320d!
    std::vector<float> X(static_cast<size_t>(N) * raw_dim);
    // Add an anisotropic cone mean + extreme 1e5 MIPS scale to test Local-APL + [P0-1] FP16!
    for (int32_t i = 0; i < N; ++i) {
        float cone = 2.0f;
        for (int32_t j = 0; j < raw_dim; ++j) {
            X[static_cast<size_t>(i) * raw_dim + j] = ((j == 0 ? cone : 0.0f) + rand_normal_approx(rng)) * 1e5f;
        }
    }

    // 1. Test streaming auto-train staging buffer (4 small 300-row chunks without train_raw!) + Local-APL + E8-240
    IvfIndex ivf;
    CHECK_TRUE(ivf.init(raw_dim, 32, Metric::kCosine, kFlagUseApl | kFlagLocalApl | kFlagHasE8) == Status::kOk, "IvfIndex::init");
    for (int c = 0; c < 4; ++c) {
        CHECK_TRUE(ivf.add_raw(X.data() + static_cast<size_t>(c * 300) * raw_dim, nullptr, 300, 4) == Status::kOk, "IvfIndex chunk add");
    }
    CHECK_TRUE(!ivf.is_trained(), "Staging buffer should hold < 32K until search/save/flush");

    // `nq = 35` triggers auto-flush + List-Major `2v x 4q` Micro-GEMM (8 x 4q tiles + 3q tail)!
    std::vector<int64_t> lm_ids(static_cast<size_t>(nq) * top_k);
    std::vector<float> lm_sc(static_cast<size_t>(nq) * top_k);
    CHECK_TRUE(ivf.search_raw(X.data(), nq, top_k, 8, 0, 40, nullptr, 0, 4, lm_ids.data(), lm_sc.data()) == Status::kOk,
               "IvfIndex List-Major search");
    CHECK_TRUE(ivf.is_trained() && ivf.ntotal == N, "Auto-train flush failed");

    // Verify 100% exact ID & score parity between Query-Major (`nq=1`) and List-Major `2v x 4q` (`nq=35`)!
    int32_t self_hits = 0;
    for (int32_t q = 0; q < nq; ++q) {
        int64_t qm_ids[top_k];
        float qm_sc[top_k];
        CHECK_TRUE(ivf.search_raw(X.data() + static_cast<size_t>(q) * raw_dim, 1, top_k, 8, 0, 40, nullptr, 0, 2, qm_ids, qm_sc) == Status::kOk,
                   "IvfIndex Query-Major 1q");
        if (qm_ids[0] == q) ++self_hits;
        for (int32_t k = 0; k < top_k; ++k) {
            CHECK_TRUE(qm_ids[k] == lm_ids[static_cast<size_t>(q) * top_k + k],
                       "IVF Query-Major vs List-Major 2v_4q Top-K ID mismatch!");
            CHECK_TRUE(std::fabs(qm_sc[k] - lm_sc[static_cast<size_t>(q) * top_k + k]) < 1e-5f,
                       "IVF Query-Major vs List-Major 2v_4q score mismatch!");
        }
    }
    CHECK_TRUE(self_hits >= nq - 1, "Local-APL + E8-240 self-recall too low");

    // 2. Narrow `< 1%` selectivity filter (only 5 allowed vectors out of 1200 -> 0.41% selectivity!)
    std::vector<uint64_t> allow((N + 63) / 64, 0ULL);
    const int32_t allowed_set[5] = {7, 199, 513, 888, 1190};
    for (int32_t a : allowed_set) allow[static_cast<size_t>(a) >> 6] |= (1ULL << (a & 63));
    int64_t f_ids[top_k];
    float f_sc[top_k];
    CHECK_TRUE(ivf.search_raw(X.data() + 888ULL * raw_dim, 1, top_k, 2, 0, 20, allow.data(), allow.size(), 2, f_ids, f_sc) == Status::kOk,
               "IVF narrow filter search");
    CHECK_TRUE(f_ids[0] == 888 && f_ids[4] != -1 && f_ids[5] == -1, "IVF <1% selectivity fallback failed");

    // 3. Extreme MIPS 1e5 + Local-APL + FP16 exact score scale ([P0-1] fix verification!)
    {
        IvfIndex mips_ivf;
        CHECK_TRUE(mips_ivf.init(raw_dim, 16, Metric::kMips, kFlagUseApl | kFlagLocalApl | kFlagHasFp16) == Status::kOk, "MIPS IVF init");
        CHECK_TRUE(mips_ivf.train_raw(X.data(), 512, 6, 4) == Status::kOk, "MIPS IVF train");
        CHECK_TRUE(mips_ivf.add_raw(X.data(), nullptr, 512, 4) == Status::kOk, "MIPS IVF add");
        int64_t m_ids[5];
        float m_sc[5];
        CHECK_TRUE(mips_ivf.search_raw(X.data(), 1, 5, 8, 0, 32, nullptr, 0, 2, m_ids, m_sc) == Status::kOk, "MIPS IVF search");
        float exact0 = dot_fp32(X.data(), X.data(), raw_dim);
        CHECK_TRUE(m_ids[0] == 0 && std::fabs(m_sc[0] - exact0) / exact0 < 5e-3f,
                   "Local-APL IVF MIPS 1e5 + FP16 score scale mismatch ([P0-1]!)");
    }

    // 4. Save -> zero-copy `view_mmap` + `load` -> dynamic append!
    const std::string p = test_tmp_path("ivf_engine.svdb");
    CHECK_TRUE(ivf.save(p.c_str()) == Status::kOk, "IvfIndex::save");
    IvfIndex ivf_mm;
    CHECK_TRUE(ivf_mm.view_mmap(p.c_str(), true) == Status::kOk, "IvfIndex::view_mmap");
    CHECK_TRUE(ivf_mm.is_readonly_view && ivf_mm.is_csr_flat && ivf_mm.csr_packed4.is_view(), "IVF zero-copy CSR mmap");
    int64_t mm_ids[top_k], ref_ids[top_k];
    float mm_sc[top_k], ref_sc[top_k];
    CHECK_TRUE(ivf.search_raw(X.data(), 1, top_k, 8, 0, 40, nullptr, 0, 1, ref_ids, ref_sc) == Status::kOk, "ref");
    CHECK_TRUE(ivf_mm.search_raw(X.data(), 1, top_k, 8, 0, 40, nullptr, 0, 1, mm_ids, mm_sc) == Status::kOk, "mm");
    for (int32_t k = 0; k < top_k; ++k) CHECK_TRUE(mm_ids[k] == ref_ids[k], "IVF mmap parity mismatch");

    IvfIndex ivf_mut;
    CHECK_TRUE(ivf_mut.load(p.c_str()) == Status::kOk, "IvfIndex::load");
    CHECK_TRUE(ivf_mut.add_raw(X.data(), nullptr, 100, 2) == Status::kOk && ivf_mut.ntotal == N + 100,
               "IvfIndex dynamic append after CSR load");
    (void)ivf_mm.init(32, 4);
    std::remove(p.c_str());
    std::printf("  [PASS] IvfIndex (SVDB3IVF): Auto-Train + Local-APL + List-Major 2v_4q exact parity + <1%% filter + MIPS FP16 + mmap\n");
}

static void test_hnsw_engine_and_prop2b_reachability() {
    uint64_t rng = 0x55AA55AA12349876ULL;
    const int32_t N = 1500, raw_dim = 128, top_k = 10;
    std::vector<float> X(static_cast<size_t>(N) * raw_dim);
    for (auto& v : X) v = rand_normal_approx(rng);

    // Tightest degree M=4, M0=8 under multi-threaded chunked insertion (1 + 63 + 1436)
    // to maximally stress reverse-edge heuristic pruning against Proposition 2(b)(ii)!
    HnswIndex hnsw;
    CHECK_TRUE(hnsw.init(raw_dim, 4, 32, Metric::kCosine, kFlagUseApl | kFlagHasE8) == Status::kOk, "HnswIndex::init");
    CHECK_TRUE(hnsw.add_raw(X.data(), nullptr, 1, 8) == Status::kOk, "Hnsw add 1");
    CHECK_TRUE(hnsw.add_raw(X.data() + raw_dim, nullptr, 63, 8) == Status::kOk, "Hnsw add 63");
    CHECK_TRUE(hnsw.add_raw(X.data() + 64ULL * raw_dim, nullptr, N - 64, 8) == Status::kOk, "Hnsw add 1436 parallel");

    for (int32_t u = 0; u < N; ++u) {
        CHECK_TRUE(hnsw.deg0[static_cast<size_t>(u)] >= 1, "Proposition 2(b)(i) violated: deg0 == 0!");
    }
    const int32_t reach = hnsw.count_reachable_layer0();
    CHECK_TRUE(reach == N, "Proposition 2(b)(ii) violated: Layer-0 not 100% directed-reachable from enter_node!");

    // Broad bridge-node filter (50% even IDs) + Narrow <1% selectivity fallback (only 6 allowed nodes!)
    std::vector<uint64_t> even_allow((N + 63) / 64, 0ULL);
    for (int32_t i = 0; i < N; i += 2) even_allow[static_cast<size_t>(i) >> 6] |= (1ULL << (i & 63));
    int64_t b_ids[top_k];
    float b_sc[top_k];
    CHECK_TRUE(hnsw.search_raw(X.data() + 400ULL * raw_dim, 1, top_k, 64, 30, even_allow.data(), even_allow.size(), 1, b_ids, b_sc) == Status::kOk,
               "HNSW broad filter");
    CHECK_TRUE(b_ids[0] == 400, "HNSW bridge-node broad filter missed exact match");
    for (int32_t k = 0; k < top_k; ++k) CHECK_TRUE((b_ids[k] & 1) == 0, "HNSW broad filter returned odd ID!");

    std::vector<uint64_t> narrow_allow((N + 63) / 64, 0ULL);
    const int32_t keep6[6] = {11, 222, 777, 999, 1234, 1499};
    for (int32_t id : keep6) narrow_allow[static_cast<size_t>(id) >> 6] |= (1ULL << (id & 63));
    CHECK_TRUE(hnsw.search_raw(X.data() + 1234ULL * raw_dim, 1, top_k, 64, 30, narrow_allow.data(), narrow_allow.size(), 1, b_ids, b_sc) == Status::kOk,
               "HNSW narrow filter");
    CHECK_TRUE(b_ids[0] == 1234 && b_ids[5] != -1 && b_ids[6] == -1, "HNSW narrow selectivity fallback failed");

    // Save -> zero-copy `view_mmap` -> verify 100% reachability & search parity!
    const std::string p = test_tmp_path("hnsw_engine.svdb");
    CHECK_TRUE(hnsw.save(p.c_str()) == Status::kOk, "HnswIndex::save");
    HnswIndex hnsw_mm;
    CHECK_TRUE(hnsw_mm.view_mmap(p.c_str(), true) == Status::kOk, "HnswIndex::view_mmap");
    CHECK_TRUE(hnsw_mm.is_readonly_view && hnsw_mm.is_upper_csr_flat && hnsw_mm.adj0.is_view(), "HNSW zero-copy mmap");
    CHECK_TRUE(hnsw_mm.count_reachable_layer0() == N, "HNSW mmap reachability");

    int64_t ref_ids[top_k], mm_ids[top_k];
    float ref_sc[top_k], mm_sc[top_k];
    CHECK_TRUE(hnsw.search_raw(X.data(), 1, top_k, 64, 30, nullptr, 0, 1, ref_ids, ref_sc) == Status::kOk, "hnsw ref");
    CHECK_TRUE(hnsw_mm.search_raw(X.data(), 1, top_k, 64, 30, nullptr, 0, 1, mm_ids, mm_sc) == Status::kOk, "hnsw mm");
    for (int32_t k = 0; k < top_k; ++k) CHECK_TRUE(ref_ids[k] == mm_ids[k], "HNSW mmap parity mismatch");
    (void)hnsw_mm.init(32, 4, 16);
    std::remove(p.c_str());
    std::printf("  [PASS] HnswIndex (SVDB3HNS): 1500/1500 (100%%) Layer-0 directed reachability (M=4) + bridge/narrow filters + mmap\n");
}

static void test_16_thread_concurrent_rw_torture() {
    uint64_t rng = 0xABCDEF0123456789ULL;
    const int32_t raw_dim = 64, init_n = 256, add_chunks = 6, chunk_sz = 32;
    std::vector<float> X(static_cast<size_t>(init_n + add_chunks * chunk_sz) * raw_dim);
    for (auto& v : X) v = rand_normal_approx(rng);

    FlatIndex flat;
    IvfIndex  ivf;
    HnswIndex hnsw;
    CHECK_TRUE(flat.init(raw_dim, Metric::kCosine, kFlagUseApl) == Status::kOk, "flat init");
    CHECK_TRUE(ivf.init(raw_dim, 16, Metric::kCosine, kFlagUseApl | kFlagLocalApl) == Status::kOk, "ivf init");
    CHECK_TRUE(hnsw.init(raw_dim, 8, 32, Metric::kCosine, kFlagUseApl) == Status::kOk, "hnsw init");

    CHECK_TRUE(flat.add_raw(X.data(), nullptr, init_n, 2) == Status::kOk, "flat seed");
    CHECK_TRUE(ivf.train_raw(X.data(), init_n, 4, 2) == Status::kOk, "ivf train");
    CHECK_TRUE(ivf.add_raw(X.data(), nullptr, init_n, 2) == Status::kOk, "ivf seed");
    CHECK_TRUE(hnsw.add_raw(X.data(), nullptr, init_n, 2) == Status::kOk, "hnsw seed");

    std::atomic<bool> writers_done{false};
    std::vector<std::thread> threads;

    // 12 concurrent reader threads hammering 1q and batch searches
    for (int r = 0; r < 12; ++r) {
        threads.emplace_back([&, r]() {
            int64_t ids[4 * 5];
            float sc[4 * 5];
            int iter = 0;
            while (!writers_done.load(std::memory_order_acquire) || iter < 4) {
                const float* qptr = X.data() + static_cast<size_t>((r * 7 + iter) % init_n) * raw_dim;
                CHECK_TRUE(flat.search_raw(qptr, 4, 5, 0, 0, nullptr, 0, 1, ids, sc) == Status::kOk, "concurrent flat read");
                CHECK_TRUE(ivf.search_raw(qptr, 4, 5, 4, 0, 0, nullptr, 0, 1, ids, sc) == Status::kOk, "concurrent ivf read");
                CHECK_TRUE(hnsw.search_raw(qptr, 2, 5, 24, 0, nullptr, 0, 1, ids, sc) == Status::kOk, "concurrent hnsw read");
                ++iter;
            }
        });
    }

    // 4 concurrent writer threads appending batches and deleting IDs ([P0-3] regression gate!)
    std::atomic<int32_t> next_chunk{0};
    for (int w = 0; w < 4; ++w) {
        threads.emplace_back([&]() {
            while (true) {
                int32_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (c >= add_chunks) break;
                const float* cptr = X.data() + static_cast<size_t>(init_n + c * chunk_sz) * raw_dim;
                CHECK_TRUE(flat.add_raw(cptr, nullptr, chunk_sz, 2) == Status::kOk, "concurrent flat add");
                CHECK_TRUE(ivf.add_raw(cptr, nullptr, chunk_sz, 2) == Status::kOk, "concurrent ivf add");
                CHECK_TRUE(hnsw.add_raw(cptr, nullptr, chunk_sz, 2) == Status::kOk, "concurrent hnsw add");
                int64_t del_id = static_cast<int64_t>(c * 3 + 1);
                CHECK_TRUE(flat.remove_ids(&del_id, 1) == Status::kOk, "concurrent flat del");
                CHECK_TRUE(ivf.remove_ids(&del_id, 1) == Status::kOk, "concurrent ivf del");
                CHECK_TRUE(hnsw.remove_ids(&del_id, 1) == Status::kOk, "concurrent hnsw del");
            }
        });
    }

    for (size_t i = 12; i < threads.size(); ++i) threads[i].join();
    writers_done.store(true, std::memory_order_release);
    for (size_t i = 0; i < 12; ++i) threads[i].join();

    const int32_t expected_n = init_n + add_chunks * chunk_sz;
    CHECK_TRUE(flat.ntotal == expected_n && ivf.ntotal == expected_n && hnsw.ntotal == expected_n, "Concurrent ntotal mismatch");
    CHECK_TRUE(hnsw.count_reachable_layer0() == expected_n, "Concurrent HNSW Layer-0 100% reachability broken!");
    std::printf("  [PASS] 16-Thread Concurrent Read/Write/Delete Torture: 0 races, 0 UAF, 100%% HNSW reachability\n");
}

static Status clone_svdb3_omitting_or_patching(
    const char* src_path,
    const char expected_magic[8],
    const char* dst_path,
    uint32_t omit_tag,
    uint32_t patch_i32_tag = 0,
    size_t patch_i32_idx = 0,
    int32_t patch_i32_val = 0)
{
    Svdb3Reader rd;
    Status st = rd.open(src_path, expected_magic, true);
    if (st != Status::kOk) return st;

    Svdb3Header hdr = rd.header;
    Svdb3Writer wr;
    std::vector<int32_t> patched_buf;
    std::vector<std::vector<uint8_t>> owned_raw;
    owned_raw.reserve(rd.sections.size());
    const uint8_t* base = rd.mmap_region->data();
    for (const auto& s : rd.sections) {
        if (s.tag == omit_tag) continue;
        if (patch_i32_tag != 0 && s.tag == patch_i32_tag && s.elem_bytes == sizeof(int32_t)) {
            patched_buf.resize(static_cast<size_t>(s.elem_count));
            std::memcpy(patched_buf.data(), base + s.offset, static_cast<size_t>(s.byte_len));
            if (patch_i32_idx < patched_buf.size()) patched_buf[patch_i32_idx] = patch_i32_val;
            wr.add_vec(s.tag, patched_buf);
        } else {
            owned_raw.emplace_back(base + s.offset, base + s.offset + static_cast<size_t>(s.byte_len));
            wr.add_section(s.tag, owned_raw.back().data(), s.elem_bytes, s.elem_count);
        }
    }
    // Unmap `src_path` BEFORE writing to `dst_path` (required on Windows when `src_path == dst_path`).
    rd.mmap_region->close();
    return wr.write_atomic(dst_path, hdr);
}

static void test_redteam_audit_regressions() {
    // 1. [Math-P0-3] & [Pub-P1-2]: align_dim32 & PaleyPlan dimension cap / signed overflow guards
    CHECK_TRUE(align_dim32(0) == 0 && align_dim32(-7) == 0, "align_dim32 non-positive");
    CHECK_TRUE(align_dim32(INT32_MAX - 7) == 0, "align_dim32 INT32_MAX-7 UB guard");
    CHECK_TRUE(align_dim32(kMaxSupportedDim + 1) == 0, "align_dim32 > kMaxSupportedDim guard");
    PaleyPlan p_bad1, p_bad2, p_20k;
    CHECK_TRUE(!p_bad1.init(INT32_MAX - 7, 1u), "PaleyPlan INT32_MAX-7 rejected");
    CHECK_TRUE(!p_bad2.init(1050016, 1u), "PaleyPlan 1050016 rejected");
    CHECK_TRUE(p_20k.init(20000, 77u) && p_20k.eff_dim == 32768 &&
               p_20k.blocks.size() == 1 && p_20k.blocks[0].m == 1 && p_20k.blocks[0].p == 32768,
               "PaleyPlan dim=20000 pow2 fallback");

    // 2. [Math-P1-1]: Global-APL polar cap exact transverse norm (theta ~ 0.99 deg < 1.26 deg)
    {
        FlatIndex f_cap;
        CHECK_TRUE(f_cap.init(64, Metric::kCosine, kFlagUseApl, 20261204u) == Status::kOk, "f_cap init");
        std::vector<float> pole(64, 0.0f);
        pole[0] = 1.0f;
        int64_t id0 = 100;
        CHECK_TRUE(f_cap.add_raw(pole.data(), &id0, 1, 1) == Status::kOk, "f_cap pole");

        const float cos_t = 0.99985f;
        const float sin_t = std::sqrt(1.0f - cos_t * cos_t);
        std::vector<float> cap_vecs(2 * 64, 0.0f);
        cap_vecs[0] = cos_t; cap_vecs[1] =  sin_t;
        cap_vecs[64] = cos_t; cap_vecs[65] = -sin_t;
        int64_t cap_ids[2] = {101, 102};
        CHECK_TRUE(f_cap.add_raw(cap_vecs.data(), cap_ids, 2, 1) == Status::kOk, "f_cap cap_vecs");
        CHECK_TRUE(fp16_bits_to_f32(f_cap.alpha4.data()[1]) > 1e-4f && fp16_bits_to_f32(f_cap.alpha4.data()[2]) > 1e-4f,
                   "[Math-P1-1] alpha4 must not collapse to 0 inside 1.26-deg polar cap");

        int64_t out_ids[3];
        float out_sc[3];
        CHECK_TRUE(f_cap.search_raw(cap_vecs.data(), 1, 3, 0, 0, nullptr, 0, 1, out_ids, out_sc) == Status::kOk,
                   "f_cap search +");
        CHECK_TRUE(out_ids[0] == 101, "[Math-P1-1] polar cap + direction top-1");
        CHECK_TRUE(f_cap.search_raw(cap_vecs.data() + 64, 1, 3, 0, 0, nullptr, 0, 1, out_ids, out_sc) == Status::kOk,
                   "f_cap search -");
        CHECK_TRUE(out_ids[0] == 102, "[Math-P1-1] polar cap - direction top-1");
    }

    // 3. [Math-P1-2]: compute_mips_norm_scale full N-row scan (N > 16384) & small-norm fidelity
    {
        const int32_t nt_tail = 16400;
        const int32_t d_tail = 32;
        std::vector<float> X_tail(static_cast<size_t>(nt_tail) * d_tail, 0.0f);
        for (int32_t i = 0; i < nt_tail - 1; ++i) X_tail[static_cast<size_t>(i) * d_tail] = 1.0f;
        X_tail[static_cast<size_t>(nt_tail - 1) * d_tail] = 200000.0f; // > FP16 max 65504, located past row 16384!

        const float sc_tail = compute_mips_norm_scale(X_tail.data(), nt_tail, d_tail);
        CHECK_TRUE(std::fabs(sc_tail - (200000.0f / 64.0f)) < 1e-2f,
                   "[Math-P1-2] compute_mips_norm_scale scanned past row 16384");

        FlatIndex f_mips_tail;
        CHECK_TRUE(f_mips_tail.init(d_tail, Metric::kMips, kFlagUseApl | kFlagHasFp16, 20261204u) == Status::kOk,
                   "f_mips_tail init");
        CHECK_TRUE(f_mips_tail.add_raw(X_tail.data(), nullptr, nt_tail, 2) == Status::kOk, "f_mips_tail add");
        int64_t tid = -1;
        float tsc = 0.0f;
        CHECK_TRUE(f_mips_tail.search_raw(X_tail.data() + static_cast<size_t>(nt_tail - 1) * d_tail,
                                          1, 1, 0, 8, nullptr, 0, 1, &tid, &tsc) == Status::kOk,
                   "f_mips_tail search");
        CHECK_TRUE(tid == nt_tail - 1 && std::fabs(tsc - 4.0e10f) / 4.0e10f < 0.01f,
                   "[Math-P1-2] MIPS outlier past row 16384 unsaturated");

        std::vector<float> X_small(32 * 32, 0.0f);
        for (int i = 0; i < 32; ++i) X_small[static_cast<size_t>(i) * 32 + (i % 32)] = 1.0e-2f;
        const float sc_small = compute_mips_norm_scale(X_small.data(), 32, 32);
        CHECK_TRUE(std::fabs(sc_small - (1.0e-2f / 64.0f)) < 1e-6f,
                   "[Math-P1-2] small-norm MIPS divisor s_norm = R_max / 64 active");
    }

    // 4. [Math-P0-2]: Calibrated Sheppard arcsine 1-bit transverse shortlist (Flat & IVF Local-APL)
    {
        const int32_t d1 = 128;
        const int32_t n_cone = 64;
        uint64_t st = 0xCAFEBABE12345678ULL;
        std::vector<float> X_cone(static_cast<size_t>(n_cone + 4) * d1, 0.0f);
        for (int32_t i = 0; i < n_cone; ++i) {
            float* row = X_cone.data() + static_cast<size_t>(i) * d1;
            row[0] = 0.85f;
            float norm_perp = 0.0f;
            for (int32_t j = 1; j < d1; ++j) {
                row[j] = rand_normal_approx(st);
                norm_perp += row[j] * row[j];
            }
            const float scale = std::sqrt(1.0f - 0.85f * 0.85f) / std::sqrt(norm_perp);
            for (int32_t j = 1; j < d1; ++j) row[j] *= scale;
        }
        // Add 4 orthogonal distractors (beta ~ 0) that previously hijacked uncalibrated O(sqrt(D)) 1-bit scores
        for (int32_t k = 0; k < 4; ++k) {
            X_cone[static_cast<size_t>(n_cone + k) * d1 + 1 + k] = 1.0f;
        }

        FlatIndex f_1b;
        CHECK_TRUE(f_1b.init(d1, Metric::kCosine, kFlagUseApl | kFlagHas1Bit, 20261204u) == Status::kOk, "f_1b init");
        CHECK_TRUE(f_1b.add_raw(X_cone.data(), nullptr, n_cone + 4, 1) == Status::kOk, "f_1b add");

        int32_t hits_flat = 0;
        for (int32_t i = 0; i < n_cone; ++i) {
            int64_t oid = -1;
            float osc = 0.0f;
            CHECK_TRUE(f_1b.search_raw(X_cone.data() + static_cast<size_t>(i) * d1,
                                       1, 1, 8, 0, nullptr, 0, 1, &oid, &osc) == Status::kOk, "f_1b search");
            if (oid == i) ++hits_flat;
        }
        CHECK_TRUE(hits_flat >= 60, "[Math-P0-2] Flat 1b->4b cascade preserves 0.85-pole cone top-1");

        IvfIndex ivf_1b;
        CHECK_TRUE(ivf_1b.init(d1, 4, Metric::kCosine, kFlagUseApl | kFlagLocalApl | kFlagHas1Bit, 20261204u) == Status::kOk,
                   "ivf_1b init");
        CHECK_TRUE(ivf_1b.add_raw(X_cone.data(), nullptr, n_cone + 4, 1) == Status::kOk, "ivf_1b add");
        int32_t hits_ivf = 0;
        for (int32_t i = 0; i < n_cone; ++i) {
            int64_t oid = -1;
            float osc = 0.0f;
            CHECK_TRUE(ivf_1b.search_raw(X_cone.data() + static_cast<size_t>(i) * d1,
                                         1, 1, 4, 12, 0, nullptr, 0, 1, &oid, &osc) == Status::kOk, "ivf_1b search");
            if (oid == i) ++hits_ivf;
        }
        CHECK_TRUE(hits_ivf >= 58, "[Math-P0-2] IVF Local-APL 1b->4b cascade preserves cone top-1");
    }

    // 5. [Math-P0-1] & [Pub-P0-1]: HNSW Star-Bridge save->load->add_raw pin persistence, fallback BFS & corrupt node_base
    {
        const int32_t dh = 32;
        uint64_t st = 0x13579BDF2468ACE0ULL;
        auto make_cone_vec = [&](float* dst, float c0) {
            dst[0] = c0;
            float np2 = 0.0f;
            for (int32_t j = 1; j < dh; ++j) {
                dst[j] = rand_normal_approx(st);
                np2 += dst[j] * dst[j];
            }
            const float sc = std::sqrt(std::max(0.0f, 1.0f - c0 * c0)) / std::sqrt(np2);
            for (int32_t j = 1; j < dh; ++j) dst[j] *= sc;
        };

        std::vector<float> X21(21 * dh, 0.0f);
        X21[0] = 1.0f;
        for (int i = 1; i <= 8; ++i) make_cone_vec(X21.data() + i * dh, 0.95f);
        for (int i = 9; i < 21; ++i) make_cone_vec(X21.data() + i * dh, -0.95f);

        std::vector<float> X12(12 * dh, 0.0f);
        for (int i = 0; i < 12; ++i) make_cone_vec(X12.data() + i * dh, 0.98f);

        const std::string p_full_s  = test_tmp_path("rt_hnsw_full.svdb3");
        const std::string p_nopin_s = test_tmp_path("rt_hnsw_nopin.svdb3");
        const std::string p_nomu_s  = test_tmp_path("rt_hnsw_nomu.svdb3");
        const std::string p_badub_s = test_tmp_path("rt_hnsw_badub.svdb3");
        const char* p_full   = p_full_s.c_str();
        const char* p_nopin  = p_nopin_s.c_str();
        const char* p_nomu   = p_nomu_s.c_str();
        const char* p_badub  = p_badub_s.c_str();
        const char kMagHnsw[8] = {'S','V','D','B','3','H','N','S'};

        HnswIndex h1;
        CHECK_TRUE(h1.init(dh, 4, 16, Metric::kCosine, kFlagUseApl, 20261204u) == Status::kOk, "h1 init");
        CHECK_TRUE(h1.add_raw(X21.data(), nullptr, 21, 1) == Status::kOk, "h1 add 21");
        CHECK_TRUE(h1.count_reachable_layer0() == 21, "h1 pre-save 21/21");
        CHECK_TRUE(h1.save(p_full) == Status::kOk, "h1 save");

        // (a) Standard reload with kSecPinned0 = 35
        HnswIndex h2;
        CHECK_TRUE(h2.load(p_full) == Status::kOk, "h2 load");
        CHECK_TRUE(h2.add_raw(X12.data(), nullptr, 12, 1) == Status::kOk, "h2 add 12");
        CHECK_TRUE(h2.count_reachable_layer0() == 33, "[Math-P0-1] 33/33 reachable after save->load->add_raw");

        // (b) Legacy SVDB3HNS without kSecPinned0 -> degree-balanced 2-queue BFS pin reconstruction
        CHECK_TRUE(clone_svdb3_omitting_or_patching(p_full, kMagHnsw, p_nopin, kSecPinned0) == Status::kOk,
                   "strip kSecPinned0");
        HnswIndex h3;
        CHECK_TRUE(h3.load(p_nopin) == Status::kOk, "h3 load without kSecPinned0");
        CHECK_TRUE(h3.add_raw(X12.data(), nullptr, 12, 1) == Status::kOk, "h3 add 12");
        CHECK_TRUE(h3.count_reachable_layer0() == 33, "[Math-P0-1] 33/33 reachable via fallback pin BFS");

        // (c) [Pub-P1-4]: SVDB3HNS missing mandatory kSecMuPole when kFlagUseApl & ntotal > 0
        CHECK_TRUE(clone_svdb3_omitting_or_patching(p_full, kMagHnsw, p_nomu, kSecMuPole) == Status::kOk,
                   "strip kSecMuPole");
        HnswIndex h_nomu;
        CHECK_TRUE(h_nomu.load(p_nomu) == Status::kErrCorrupt && h_nomu.view_mmap(p_nomu) == Status::kErrCorrupt,
                   "[Pub-P1-4] missing kSecMuPole rejected");

        // (d) [Pub-P0-1]: Corrupted intermediate node_base[1] = 200000000 with valid FNV-1a64 CRC
        CHECK_TRUE(clone_svdb3_omitting_or_patching(p_full, kMagHnsw, p_badub, 0,
                                                    kSecUpperOffsets, 1, 200000000) == Status::kOk,
                   "patch node_base[1]=200000000");
        HnswIndex h_badub;
        CHECK_TRUE(h_badub.load(p_badub) == Status::kErrCorrupt && h_badub.view_mmap(p_badub) == Status::kErrCorrupt,
                   "[Pub-P0-1] corrupt intermediate node_base rejected before OOB");

        std::remove(p_full);
        std::remove(p_nopin);
        std::remove(p_nomu);
        std::remove(p_badub);
    }

    // 6. [Pub-P0-2] & [Pub-P1-3]: HNSW custom seed=42 persistence (kSecPlanSeed=36) & mixed add_raw + add_batch_encoded
    {
        const int32_t ds = 128;
        const int32_t ns = 50;
        uint64_t st = 0x9988776655443322ULL;
        std::vector<float> Xs(static_cast<size_t>(ns) * ds);
        for (float& v : Xs) v = rand_normal_approx(st);

        const std::string p_seed_s = test_tmp_path("rt_hnsw_seed42.svdb3");
        const char* p_seed = p_seed_s.c_str();
        HnswIndex hs;
        CHECK_TRUE(hs.init(ds, 16, 48, Metric::kCosine, 0u /* use_apl=false! */, 42u) == Status::kOk, "hs init seed=42");
        CHECK_TRUE(hs.add_raw(Xs.data(), nullptr, ns, 2) == Status::kOk, "hs add");
        CHECK_TRUE(hs.save(p_seed) == Status::kOk, "hs save");

        HnswIndex hs_ram, hs_mm;
        CHECK_TRUE(hs_ram.load(p_seed) == Status::kOk && hs_ram.plan.seed == 42u, "[Pub-P0-2] load restores seed=42");
        CHECK_TRUE(hs_mm.view_mmap(p_seed) == Status::kOk && hs_mm.plan.seed == 42u, "[Pub-P0-2] mmap restores seed=42");

        int32_t hits_ram = 0, hits_mm = 0;
        for (int32_t i = 0; i < ns; ++i) {
            int64_t id_r = -1, id_m = -1;
            float sc_r = 0.0f, sc_m = 0.0f;
            CHECK_TRUE(hs_ram.search_raw(Xs.data() + static_cast<size_t>(i) * ds, 1, 1, 48, 0, nullptr, 0, 1, &id_r, &sc_r) == Status::kOk, "hs_ram q");
            CHECK_TRUE(hs_mm.search_raw(Xs.data() + static_cast<size_t>(i) * ds, 1, 1, 48, 0, nullptr, 0, 1, &id_m, &sc_m) == Status::kOk, "hs_mm q");
            if (id_r == i) ++hits_ram;
            if (id_m == i) ++hits_mm;
        }
        CHECK_TRUE(hits_ram == ns && hits_mm == ns, "[Pub-P0-2] seed=42 50/50 R@1 after load & mmap");
        (void)hs_mm.init(32, 4, 16);
        std::remove(p_seed);

        // [Pub-P1-3]: add_raw with custom ext_ids followed by legacy add_batch_encoded
        HnswIndex h_mix;
        CHECK_TRUE(h_mix.init(32, 8, 24, Metric::kCosine, 0u, 7u) == Status::kOk, "h_mix init");
        int64_t custom_ids[8] = {900, 901, 902, 903, 904, 905, 906, 907};
        CHECK_TRUE(h_mix.add_raw(Xs.data(), custom_ids, 8, 1) == Status::kOk, "h_mix add_raw custom_ids");
        std::vector<uint8_t> dummy_p4(4 * 16, 0x88);
        std::vector<uint16_t> dummy_a4(4, f32_to_fp16_bits(0.05f));
        h_mix.add_batch_encoded(dummy_p4.data(), dummy_a4.data(), nullptr, nullptr, nullptr, nullptr, 4, 7u, 1);
        int64_t mix_ids[12];
        float mix_sc[12];
        CHECK_TRUE(h_mix.search_raw(Xs.data(), 1, 12, 24, 0, nullptr, 0, 1, mix_ids, mix_sc) == Status::kOk,
                   "[Pub-P1-3] mixed add_raw(ids)+add_batch_encoded search OOB-free");
    }

    // 7. [Pub-P0-4]: 72-byte SVDB3IVF OOM/DoS bomb (ntotal=0, n_sections=0, param1=2000000000)
    {
        const std::string p_oom_s = test_tmp_path("rt_ivf_oom72.svdb3");
        const char* p_oom = p_oom_s.c_str();
        const char kMagIvf[8] = {'S','V','D','B','3','I','V','F'};
        Svdb3Header hdr{};
        std::memcpy(hdr.magic, kMagIvf, 8);
        hdr.raw_dim = 128;
        hdr.eff_dim = 128;
        hdr.ntotal = 0;
        hdr.flags = kFlagUseApl;
        hdr.param1 = 2000000000; // 2e9 lists!
        hdr.mips_norm_scale = 1.0f;
        Svdb3Writer wr;
        CHECK_TRUE(wr.write_atomic(p_oom, hdr) == Status::kOk, "write 72B OOM header");

        IvfIndex ivf_oom;
        CHECK_TRUE(ivf_oom.load(p_oom) == Status::kErrCorrupt && ivf_oom.view_mmap(p_oom) == Status::kErrCorrupt,
                   "[Pub-P0-4] 72-byte 288GB OOM header rejected with kErrCorrupt and 0 B allocated");
        std::remove(p_oom);
    }

    std::printf("  [PASS] Red-Team Track A + Track B Regressions (P0/P1/P2 Math, SIMD, HNSW Pins/Seed, Mmap & OOM Guards)\n");
}

static void test_deep_boundary_and_edge_effects() {
    // 1. [Edge-1]: Multi-Batch Streaming & Post-Train MIPS Dynamic Scale Adaptation (0 -> 1e-4 -> 1.0 -> 2e5!)
    {
        const int32_t d = 64;
        uint64_t st = 0x777788889999AAAAULL;
        auto make_scaled_batch = [&](int32_t n, float target_norm) {
            std::vector<float> B(static_cast<size_t>(n) * d, 0.0f);
            if (target_norm <= 0.0f) return B;
            for (int32_t i = 0; i < n; ++i) {
                float* r = B.data() + static_cast<size_t>(i) * d;
                double n2 = 0.0;
                for (int32_t j = 0; j < d; ++j) {
                    r[j] = rand_normal_approx(st);
                    n2 += static_cast<double>(r[j]) * r[j];
                }
                const float mul = target_norm / static_cast<float>(std::sqrt(n2));
                for (int32_t j = 0; j < d; ++j) r[j] *= mul;
            }
            return B;
        };

        auto B_zero  = make_scaled_batch(8,  0.0f);
        auto B_micro = make_scaled_batch(16, 1.0e-4f);
        auto B_unit  = make_scaled_batch(32, 1.0f);
        auto B_huge  = make_scaled_batch(16, 2.0e5f); // > FP16 max 65,504!

        const uint32_t fl_fh = kFlagUseApl | kFlagHasE8 | kFlagHasFp16;
        FlatIndex fl;
        HnswIndex hn;
        IvfIndex iv;
        CHECK_TRUE(fl.init(d, Metric::kMips, fl_fh | kFlagHas1Bit, 11u) == Status::kOk, "fl mips stream init");
        CHECK_TRUE(hn.init(d, 8, 32, Metric::kMips, fl_fh, 11u) == Status::kOk, "hn mips stream init");
        CHECK_TRUE(iv.init(d, 4, Metric::kMips, fl_fh | kFlagLocalApl | kFlagHas1Bit, 11u) == Status::kOk, "iv mips stream init");

        // Train IVF on unit vectors, then stream 0 -> 1e-4 -> 1.0 -> 2e5!
        CHECK_TRUE(iv.train_raw(B_unit.data(), 32, 6, 1) == Status::kOk, "iv train unit");
        for (const auto& batch_pair : std::vector<std::pair<const std::vector<float>*, int32_t>>{
                 {&B_zero, 8}, {&B_micro, 16}, {&B_unit, 32}, {&B_huge, 16}}) {
            CHECK_TRUE(fl.add_raw(batch_pair.first->data(), nullptr, batch_pair.second, 2) == Status::kOk, "fl stream add");
            CHECK_TRUE(hn.add_raw(batch_pair.first->data(), nullptr, batch_pair.second, 2) == Status::kOk, "hn stream add");
            CHECK_TRUE(iv.add_raw(batch_pair.first->data(), nullptr, batch_pair.second, 2) == Status::kOk, "iv stream add");
        }

        // Query one of the 2e5 huge vectors (global ID = 8 + 16 + 32 + 5 = 61): exact IP = 4e10
        const float* q_huge = B_huge.data() + 5ULL * d;
        const int64_t exp_id = 8 + 16 + 32 + 5;
        int64_t id_f = -1, id_h = -1, id_i = -1;
        float sc_f = 0.0f, sc_h = 0.0f, sc_i = 0.0f;
        CHECK_TRUE(fl.search_raw(q_huge, 1, 1, 0, 8, nullptr, 0, 1, &id_f, &sc_f) == Status::kOk, "fl huge q");
        CHECK_TRUE(hn.search_raw(q_huge, 1, 1, 48, 8, nullptr, 0, 1, &id_h, &sc_h) == Status::kOk, "hn huge q");
        CHECK_TRUE(iv.search_raw(q_huge, 1, 1, 4, 0, 8, nullptr, 0, 1, &id_i, &sc_i) == Status::kOk, "iv huge q");
        CHECK_TRUE(id_f == exp_id && std::fabs(sc_f - 4.0e10f) / 4.0e10f < 0.01f, "[Edge-1] Flat multi-batch MIPS 2e5 unsaturated");
        CHECK_TRUE(id_h == exp_id && std::fabs(sc_h - 4.0e10f) / 4.0e10f < 0.01f, "[Edge-1] HNSW multi-batch MIPS 2e5 unsaturated");
        CHECK_TRUE(id_i == exp_id && std::fabs(sc_i - 4.0e10f) / 4.0e10f < 0.01f, "[Edge-1] IVF post-unit-train MIPS 2e5 unsaturated");
    }

    // 2. [Edge-2]: "Deleted-Cluster Crater" Completeness in Tombstoned HNSW & IVF (Local-APL + E8)
    {
        const int32_t d = 64;
        const int32_t n_a = 350, n_b = 150; // 70% Cluster A deleted -> 30% Cluster B alive (>> 2% threshold!)
        uint64_t st = 0xABCDEF0123456789ULL;
        std::vector<float> X(static_cast<size_t>(n_a + n_b) * d, 0.0f);
        std::vector<int64_t> kill_a(static_cast<size_t>(n_a));
        for (int32_t i = 0; i < n_a; ++i) {
            kill_a[static_cast<size_t>(i)] = i;
            X[static_cast<size_t>(i) * d + 0] = 5.0f;
            for (int32_t j = 1; j < d; ++j) X[static_cast<size_t>(i) * d + j] = 0.1f * rand_normal_approx(st);
        }
        for (int32_t i = n_a; i < n_a + n_b; ++i) {
            X[static_cast<size_t>(i) * d + 0] = -5.0f;
            for (int32_t j = 1; j < d; ++j) X[static_cast<size_t>(i) * d + j] = 0.1f * rand_normal_approx(st);
        }

        HnswIndex hn;
        IvfIndex iv;
        CHECK_TRUE(hn.init(d, 4, 16, Metric::kCosine, kFlagUseApl | kFlagHasE8, 33u) == Status::kOk, "crater hn init");
        CHECK_TRUE(iv.init(d, 8, Metric::kCosine, kFlagUseApl | kFlagLocalApl | kFlagHasE8, 33u) == Status::kOk, "crater iv init");
        CHECK_TRUE(hn.add_raw(X.data(), nullptr, n_a + n_b, 2) == Status::kOk, "crater hn add");
        CHECK_TRUE(iv.train_raw(X.data(), n_a + n_b, 8, 2) == Status::kOk, "crater iv train");
        CHECK_TRUE(iv.add_raw(X.data(), nullptr, n_a + n_b, 2) == Status::kOk, "crater iv add");

        int32_t rem_h = 0, rem_i = 0;
        CHECK_TRUE(hn.remove_ids(kill_a.data(), n_a, &rem_h) == Status::kOk && rem_h == n_a, "crater hn remove");
        CHECK_TRUE(iv.remove_ids(kill_a.data(), n_a, &rem_i) == Status::kOk && rem_i == n_a, "crater iv remove");

        // Query right inside deleted Cluster A with tiny ef=16 / nprobe=1: must STILL return 10 live Cluster-B hits!
        int64_t h_ids[10], i_ids[10];
        float h_sc[10], i_sc[10];
        CHECK_TRUE(hn.search_raw(X.data(), 1, 10, 16, 20, nullptr, 0, 1, h_ids, h_sc) == Status::kOk, "crater hn search");
        CHECK_TRUE(iv.search_raw(X.data(), 1, 10, 1, 0, 20, nullptr, 0, 1, i_ids, i_sc) == Status::kOk, "crater iv search");
        for (int k = 0; k < 10; ++k) {
            CHECK_TRUE(h_ids[k] >= n_a && h_ids[k] < n_a + n_b && std::isfinite(h_sc[k]),
                       "[Edge-2] HNSW deleted-crater completeness guarantee");
            CHECK_TRUE(i_ids[k] >= n_a && i_ids[k] < n_a + n_b && std::isfinite(i_sc[k]),
                       "[Edge-2] IVF deleted-crater probe expansion guarantee");
        }
    }

    // 3. [Edge-3], [Edge-4], [Edge-5]: NaN float sections, duplicate section tags, non-bijective csr_ids, self-loops & empty ntotal=0
    {
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> bad_signs(32, 1.0f);
        bad_signs[7] = nan_v;
        FlatIndex f_nan;
        CHECK_TRUE(f_nan.init(32, Metric::kCosine, kFlagUseApl) == Status::kOk, "f_nan init");
        CHECK_TRUE(f_nan.set_custom_signs(bad_signs.data(), nullptr) == Status::kErrInvalidArg, "[Edge-3] NaN custom signs rejected");
        CHECK_TRUE(f_nan.set_apl_pole(bad_signs.data(), 32) == Status::kErrInvalidArg, "[Edge-3] NaN APL pole rejected");

        // Empty ntotal == 0 save -> load & view_mmap -> search -> add_raw across Flat, IVF (untrained & trained-empty), HNSW
        const std::string p_ef_s = test_tmp_path("edge_empty_flt.svdb3");
        const std::string p_ei_s = test_tmp_path("edge_empty_ivf.svdb3");
        const std::string p_et_s = test_tmp_path("edge_train_ivf.svdb3");
        const std::string p_eh_s = test_tmp_path("edge_empty_hns.svdb3");
        const char* p_ef = p_ef_s.c_str();
        const char* p_ei = p_ei_s.c_str();
        const char* p_et = p_et_s.c_str();
        const char* p_eh = p_eh_s.c_str();
        std::vector<float> X8(8 * 32, 0.25f);
        for (int i = 0; i < 8; ++i) X8[static_cast<size_t>(i) * 32 + i] = 1.0f;

        FlatIndex ef0, ef1, efm;
        IvfIndex ei0, ei1, eim, et0, et1;
        HnswIndex eh0, eh1, ehm;
        CHECK_TRUE(ef0.init(32) == Status::kOk && ef0.save(p_ef) == Status::kOk, "empty flat save");
        CHECK_TRUE(ei0.init(32, 4) == Status::kOk && ei0.save(p_ei) == Status::kOk, "empty ivf save");
        CHECK_TRUE(et0.init(32, 4) == Status::kOk && et0.train_raw(X8.data(), 8, 4, 1) == Status::kOk && et0.save(p_et) == Status::kOk,
                   "trained-empty ivf save");
        CHECK_TRUE(eh0.init(32, 4, 16) == Status::kOk && eh0.save(p_eh) == Status::kOk, "empty hnsw save");

        int64_t o_id = 99;
        float o_sc = 0.0f;
        CHECK_TRUE(efm.view_mmap(p_ef) == Status::kOk && efm.search_raw(X8.data(), 1, 1, 0, 0, nullptr, 0, 1, &o_id, &o_sc) == Status::kOk && o_id == -1,
                   "empty flat mmap search");
        CHECK_TRUE(eim.view_mmap(p_ei) == Status::kOk && eim.search_raw(X8.data(), 1, 1, 2, 0, 0, nullptr, 0, 1, &o_id, &o_sc) == Status::kOk && o_id == -1,
                   "empty ivf mmap search");
        CHECK_TRUE(ehm.view_mmap(p_eh) == Status::kOk && ehm.search_raw(X8.data(), 1, 1, 16, 0, nullptr, 0, 1, &o_id, &o_sc) == Status::kOk && o_id == -1,
                   "empty hnsw mmap search");
        CHECK_TRUE(ef1.load(p_ef) == Status::kOk && ef1.add_raw(X8.data(), nullptr, 8, 1) == Status::kOk && ef1.ntotal == 8, "empty flat load->add");
        CHECK_TRUE(ei1.load(p_ei) == Status::kOk && ei1.add_raw(X8.data(), nullptr, 8, 1) == Status::kOk && ei1.total_vectors() == 8, "empty ivf load->add");
        CHECK_TRUE(et1.load(p_et) == Status::kOk && et1.is_trained() && et1.add_raw(X8.data(), nullptr, 8, 1) == Status::kOk && et1.ntotal == 8,
                   "trained-empty ivf load->add");
        CHECK_TRUE(eh1.load(p_eh) == Status::kOk && eh1.add_raw(X8.data(), nullptr, 8, 1) == Status::kOk && eh1.count_reachable_layer0() == 8,
                   "empty hnsw load->add");
        (void)efm.init(32); (void)eim.init(32, 4); (void)ehm.init(32, 4, 16);
        std::remove(p_ef); std::remove(p_ei); std::remove(p_et); std::remove(p_eh);

        // Crafted duplicate section tag, NaN mu_pole, duplicate csr_ids, and HNSW adj0 self-loop
        const std::string p_dup_s  = test_tmp_path("edge_dup_sec.svdb3");
        const std::string p_nanm_s = test_tmp_path("edge_nan_mu.svdb3");
        const std::string p_dupi_s = test_tmp_path("edge_dup_csrid.svdb3");
        const std::string p_loop_s = test_tmp_path("edge_self_loop.svdb3");
        const char* p_dup  = p_dup_s.c_str();
        const char* p_nanm = p_nanm_s.c_str();
        const char* p_dupi = p_dupi_s.c_str();
        const char* p_loop = p_loop_s.c_str();

        {
            Svdb3Header hdr{};
            std::memcpy(hdr.magic, "SVDB3HNS", 8);
            hdr.raw_dim = 32; hdr.eff_dim = 32; hdr.ntotal = 0;
            hdr.param1 = 4; hdr.param2 = 8; hdr.param3 = 16; hdr.param4 = -1; hdr.param5 = -1;
            hdr.mips_norm_scale = 1.0f;
            uint32_t s1 = 1u, s2 = 2u;
            Svdb3Writer wr;
            wr.add_section(kSecPlanSeed, &s1, sizeof(uint32_t), 1);
            wr.add_section(kSecPlanSeed, &s2, sizeof(uint32_t), 1); // duplicate tag!
            CHECK_TRUE(wr.write_atomic(p_dup, hdr) == Status::kOk, "write dup tag");
            HnswIndex hd;
            CHECK_TRUE(hd.load(p_dup) == Status::kErrCorrupt, "[Edge-4] duplicate SVDB3 section tag rejected");
            std::remove(p_dup);
        }
        {
            CHECK_TRUE(ef1.save(p_nanm) == Status::kOk, "save ef1");
            const char kMagFlt[8] = {'S','V','D','B','3','F','L','T'};
            Svdb3Reader rd;
            CHECK_TRUE(rd.open(p_nanm, kMagFlt, true) == Status::kOk, "open ef1");
            Svdb3Header hdr = rd.header;
            Svdb3Writer wr;
            std::vector<float> bad_mu(32, nan_v);
            std::vector<std::vector<uint8_t>> owned_raw;
            owned_raw.reserve(rd.sections.size());
            for (const auto& s : rd.sections) {
                if (s.tag == kSecMuPole) {
                    wr.add_vec(kSecMuPole, bad_mu);
                } else {
                    owned_raw.emplace_back(rd.mmap_region->data() + s.offset,
                                           rd.mmap_region->data() + s.offset + static_cast<size_t>(s.byte_len));
                    wr.add_section(s.tag, owned_raw.back().data(), s.elem_bytes, s.elem_count);
                }
            }
            rd.mmap_region->close();
            CHECK_TRUE(wr.write_atomic(p_nanm, hdr) == Status::kOk, "write nan mu");
            FlatIndex fn;
            CHECK_TRUE(fn.load(p_nanm) == Status::kErrCorrupt && fn.view_mmap(p_nanm) == Status::kErrCorrupt,
                       "[Edge-3] NaN kSecMuPole with valid CRC rejected");
            std::remove(p_nanm);
        }
        {
            CHECK_TRUE(et1.save(p_dupi) == Status::kOk, "save et1");
            const char kMagIvf[8] = {'S','V','D','B','3','I','V','F'};
            CHECK_TRUE(clone_svdb3_omitting_or_patching(p_dupi, kMagIvf, p_dupi, 0, kSecListIds, 1, 0) == Status::kOk, "patch dup csr_id");
            // Ensure csr_ids[0] and csr_ids[1] duplicate csr_ids[0]
            Svdb3Reader rd;
            CHECK_TRUE(rd.open(p_dupi, kMagIvf, true) == Status::kOk, "rd dupi");
            const Svdb3Section* sid = rd.find_section(kSecListIds);
            int32_t first_id = *reinterpret_cast<const int32_t*>(rd.mmap_region->data() + sid->offset);
            rd.mmap_region->close();
            CHECK_TRUE(clone_svdb3_omitting_or_patching(p_dupi, kMagIvf, p_dupi, 0, kSecListIds, 1, first_id) == Status::kOk,
                       "force csr_ids[1]==csr_ids[0]");
            IvfIndex idup;
            CHECK_TRUE(idup.load(p_dupi) == Status::kErrCorrupt && idup.view_mmap(p_dupi) == Status::kErrCorrupt,
                       "[Edge-5] non-bijective duplicate csr_ids rejected");
            std::remove(p_dupi);
        }
        {
            CHECK_TRUE(eh1.save(p_loop) == Status::kOk, "save eh1");
            const char kMagHns[8] = {'S','V','D','B','3','H','N','S'};
            CHECK_TRUE(clone_svdb3_omitting_or_patching(p_loop, kMagHns, p_loop, 0, kSecAdj0, 0, 0) == Status::kOk,
                       "patch adj0[0][0]=0 self-loop");
            HnswIndex hloop;
            CHECK_TRUE(hloop.load(p_loop) == Status::kErrCorrupt && hloop.view_mmap(p_loop) == Status::kErrCorrupt,
                       "[Edge-5] HNSW Layer-0 self-loop rejected");
            std::remove(p_loop);
        }
    }

    // 4. [Edge-6] + Extreme Geometry Boundaries: ThreadPool 500 tasks, raw_dim=1, N=1 lifecycle, dirty allow_bits tail
    {
        std::atomic<int32_t> sum_tasks{0};
        ThreadPool::instance().parallel_for(500, [&](int32_t t) {
            sum_tasks.fetch_add(t + 1, std::memory_order_relaxed);
        });
        CHECK_TRUE(sum_tasks.load() == (500 * 501) / 2, "[Edge-6] ThreadPool parallel_for(500) dynamic work-stealing exact");

        // raw_dim = 1 & N = 1 lifecycle + dirty allow_bits tail (ntotal = 5 with 0xFFFFFFFFFFFFFFFFULL)
        const float x1d[5] = {1.0f, -1.0f, 0.5f, -0.5f, 0.9f};
        FlatIndex f1;
        HnswIndex h1;
        CHECK_TRUE(f1.init(1, Metric::kCosine, kFlagUseApl) == Status::kOk, "1D flat init");
        CHECK_TRUE(h1.init(1, 4, 16, Metric::kCosine, 0u) == Status::kOk, "1D hnsw init");
        CHECK_TRUE(f1.add_raw(x1d, nullptr, 1, 1) == Status::kOk && h1.add_raw(x1d, nullptr, 1, 1) == Status::kOk, "N=1 add");

        int64_t id0 = -1;
        float sc0 = 0.0f;
        CHECK_TRUE(h1.search_raw(x1d, 1, 1, 16, 0, nullptr, 0, 1, &id0, &sc0) == Status::kOk && id0 == 0, "N=1 hnsw search");
        int64_t del0 = 0, dup_del[3] = {0, 0, 0};
        int32_t n_rem = 0;
        CHECK_TRUE(h1.remove_ids(dup_del, 3, &n_rem) == Status::kOk && n_rem == 1, "duplicate remove_ids counts 1");
        CHECK_TRUE(h1.search_raw(x1d, 1, 1, 16, 0, nullptr, 0, 1, &id0, &sc0) == Status::kOk && id0 == -1,
                   "tombstoned single enter_node returns -1");
        // Append 4 more vectors with custom IDs after initial nullptr IDs (tests 0..old_n-1 backfill + bridging through deleted enter_node!)
        const int64_t cids[4] = {-9000000000000LL, 202, 303, 9000000000000LL};
        CHECK_TRUE(f1.add_raw(x1d + 1, cids, 4, 1) == Status::kOk && f1.remove_ids(&del0, 1) == Status::kOk, "f1 backfill custom ids");
        CHECK_TRUE(h1.add_raw(x1d + 1, cids, 4, 1) == Status::kOk, "h1 add after deleted enter_node");

        const uint64_t dirty_allow = ~0ULL; // bits 5..63 are 1 and must NEVER be visited out of bounds!
        int64_t out5[5];
        float sc5[5];
        CHECK_TRUE(f1.search_raw(x1d, 1, 5, 0, 0, &dirty_allow, 1, 1, out5, sc5) == Status::kOk, "f1 dirty allow tail");
        CHECK_TRUE(h1.search_raw(x1d, 1, 5, 16, 0, &dirty_allow, 1, 1, out5, sc5) == Status::kOk, "h1 dirty allow tail + deleted enter_node bridge");
        CHECK_TRUE(out5[0] == 202 && out5[1] == 9000000000000LL && out5[3] != -1 && out5[4] == -1,
                   "HNSW bridges through tombstoned enter_node 0 and returns exact 4 live custom IDs (S^0 tie-break)");
    }

    std::printf("  [PASS] Deep Node & Boundary Stress (Multi-batch MIPS 0..2e5, Deleted Crater, NaN/Dup/Loop SVDB3, 500-Task Pool, 1D/N=1)\n");
}

extern "C" {
void* sph_ivf_create(int32_t dim, int32_t nlist, uint32_t flags);
void  sph_ivf_destroy(void* handle);
void* sph_hnsw_create(int32_t dim, int32_t M, int32_t ef_construction, uint32_t flags);
void  sph_hnsw_destroy(void* handle);
void  sph4_quantize_rotated_batch(
    const float* y_rot, const float* r_eff_f32, const float* lut16_f32,
    int32_t N, int32_t D, int32_t build_1bit, int32_t n_threads,
    uint8_t* out_packed4, uint16_t* out_alpha4_fp16, float* out_alpha_unit_f32,
    uint8_t* out_packed1, uint16_t* out_alpha1_fp16
);
}

static void test_neon_deep_audit_regressions() {
    uint64_t rng = 0x4E454F4E20261216ULL;

    // 1. [Neon-1]: Legacy sph_ivf_create & sph_hnsw_create reject auto-aligned dims (8, 16, 11680) -> 0 heap OOB!
    //              C99 ABI rejects invalid metric/sign_mode enums cleanly.
    {
        CHECK_TRUE(sph_ivf_create(8, 4, 0u) == nullptr, "[Neon-1] sph_ivf_create(8) rejected");
        CHECK_TRUE(sph_ivf_create(16, 4, 0u) == nullptr, "[Neon-1] sph_ivf_create(16) rejected");
        CHECK_TRUE(sph_ivf_create(11680, 4, 0u) == nullptr, "[Neon-1] sph_ivf_create(11680) pow2-fallback rejected");
        CHECK_TRUE(sph_hnsw_create(24, 8, 32, 0u) == nullptr, "[Neon-1] sph_hnsw_create(24) rejected");
        CHECK_TRUE(sph_hnsw_create(11680, 8, 32, 0u) == nullptr, "[Neon-1] sph_hnsw_create(11680) rejected");

        void* ok_ivf = sph_ivf_create(1408, 4, kFlagUseApl | kFlagLocalApl);
        void* ok_hns = sph_hnsw_create(32, 8, 32, kFlagUseApl);
        CHECK_TRUE(ok_ivf != nullptr && ok_hns != nullptr, "[Neon-1] exact Paley dims accepted");
        sph_ivf_destroy(ok_ivf);
        sph_hnsw_destroy(ok_hns);

        dot_sph_flat_t bad_fh = nullptr;
        CHECK_TRUE(dot_sph_flat_create(32, 99u, 0u, 1u, DOT_SPH_SIGN_NONE, &bad_fh) == DOT_SPH_ERR_INVALID_ARG && !bad_fh,
                   "[Neon-1] invalid metric enum rejected");
        CHECK_TRUE(dot_sph_flat_create(32, DOT_SPH_METRIC_COSINE, 0u, 1u, 99u, &bad_fh) == DOT_SPH_ERR_INVALID_ARG && !bad_fh,
                   "[Neon-1] invalid sign_mode enum rejected");

        // NaN LUT entry rejected cleanly in sph4_quantize_rotated_batch
        std::vector<float> y32(32, 0.1f), r1(1, 1.0f), bad_lut(16, 0.0f);
        bad_lut[7] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint8_t> p4(16, 0xA5u);
        std::vector<uint16_t> a4(1, 0xBEEFu);
        sph4_quantize_rotated_batch(y32.data(), r1.data(), bad_lut.data(), 1, 32, 0, 1, p4.data(), a4.data(), nullptr, nullptr, nullptr);
        CHECK_TRUE(p4[0] == 0xA5u && a4[0] == 0xBEEFu, "[Neon-1] NaN lut16 cleanly no-ops");
    }

    // 2. [Neon-2]: Legacy SVDBHNS2/SVDBIVF2 d=11680 rejected + empty mu_pole safe search_raw
    {
        auto write_legacy_hns2 = [](const char* path, int32_t d, int32_t nt, uint32_t fl) {
            std::FILE* fp = std::fopen(path, "wb");
            CHECK_TRUE(fp != nullptr, "open legacy hns2 tmp");
            uint64_t h = kFnv1aOffsetBasis;
            auto wr = [&](const void* p, size_t n) {
                CHECK_TRUE(std::fwrite(p, 1, n, fp) == n, "fwrite");
                h = fnv1a_update(h, p, n);
            };
            const char mag[8] = {'S','V','D','B','H','N','S','2'};
            uint32_t end = 0x01020304u;
            int32_t M = 4, M0 = 8, efc = 16, ep = (nt > 0 ? 0 : -1), ml = (nt > 0 ? 0 : -1);
            wr(mag, 8); wr(&end, 4); wr(&d, 4); wr(&M, 4); wr(&M0, 4); wr(&efc, 4);
            wr(&nt, 4); wr(&fl, 4); wr(&ep, 4); wr(&ml, 4);
            if (nt > 0) {
                std::vector<uint8_t> p4(static_cast<size_t>(nt) * (d >> 1), 0x77u);
                std::vector<uint16_t> a4(static_cast<size_t>(nt), f32_to_fp16_bits(0.1f));
                std::vector<uint16_t> b4(static_cast<size_t>(nt), f32_to_fp16_bits(0.5f));
                std::vector<int32_t> lv(static_cast<size_t>(nt), 0);
                std::vector<uint8_t> dg(static_cast<size_t>(nt), 0u);
                std::vector<int32_t> ad(static_cast<size_t>(nt) * M0, -1);
                wr(p4.data(), p4.size());
                wr(a4.data(), a4.size() * sizeof(uint16_t));
                if ((fl & kFlagUseApl) != 0u) wr(b4.data(), b4.size() * sizeof(uint16_t));
                wr(lv.data(), lv.size() * sizeof(int32_t));
                wr(dg.data(), dg.size());
                wr(ad.data(), ad.size() * sizeof(int32_t));
            }
            CHECK_TRUE(std::fwrite(&h, sizeof(h), 1, fp) == 1, "write crc");
            std::fclose(fp);
        };

        const std::string p_bad_d_s = test_tmp_path("neon_hns2_11680.bin");
        const std::string p_apl0_s  = test_tmp_path("neon_hns2_apl.bin");
        const char* p_bad_d = p_bad_d_s.c_str();
        const char* p_apl0  = p_apl0_s.c_str();
        write_legacy_hns2(p_bad_d, 11680, 0, 0u);
        HnswIndex hb;
        CHECK_TRUE(hb.load(p_bad_d) == Status::kErrCorrupt && hb.plan.eff_dim == 0,
                   "[Neon-2] legacy SVDBHNS2 d=11680 rejected and plan cleared");
        std::remove(p_bad_d);

        write_legacy_hns2(p_apl0, 32, 1, kFlagUseApl);
        HnswIndex ha;
        CHECK_TRUE(ha.load(p_apl0) == Status::kOk && ha.mu_pole.empty(), "[Neon-2] legacy SVDBHNS2 use_apl loads");
        std::vector<float> q32(32, 0.25f);
        int64_t oid = -1;
        float osc = 0.0f;
        CHECK_TRUE(ha.search_raw(q32.data(), 1, 1, 16, 0, nullptr, 0, 1, &oid, &osc) == Status::kOk && oid == 0,
                   "[Neon-2] search_raw safe when legacy use_apl has empty mu_pole");
        std::remove(p_apl0);
    }

    // 3. [Neon-3] & [Neon-4]: IvfIndex train/custom_signs guards & legacy E8>=240 / null-buffer guards
    {
        const int32_t N = 40, D = 32;
        std::vector<float> X(static_cast<size_t>(N) * D);
        for (float& v : X) v = rand_normal_approx(rng);

        IvfIndex ivf;
        CHECK_TRUE(ivf.init(D, 4, Metric::kCosine, kFlagUseApl | kFlagLocalApl | kFlagHasFp16) == Status::kOk, "ivf init");
        CHECK_TRUE(ivf.train_raw(X.data(), N, 4, 2) == Status::kOk, "initial train ok");
        std::vector<float> sf(D, 1.0f);
        CHECK_TRUE(ivf.set_custom_signs(sf.data()) == Status::kErrInvalidArg,
                   "[Neon-3] set_custom_signs rejected after train()");
        CHECK_TRUE(ivf.add_raw(X.data(), nullptr, N, 2) == Status::kOk && ivf.ntotal == N, "ivf add ok");
        CHECK_TRUE(ivf.train_raw(X.data(), N, 4, 2) == Status::kErrInvalidArg && ivf.ntotal == N,
                   "[Neon-3] train_raw rejected after add_raw (lists preserved!)");

        // Legacy add_rotated_local_apl with null raw_fp16 when has_fp16() must not desync
        std::vector<float> sc(4, 1.0f);
        ivf.add_rotated_local_apl(X.data(), sc.data(), nullptr, 4, 1);
        CHECK_TRUE(ivf.ntotal == N, "[Neon-4] add_rotated_local_apl rejects missing raw_fp16");

        // Legacy Global-APL IVF add_rotated_global rejects E8 code >= 240 and missing optional buffers
        IvfIndex ivf_g;
        CHECK_TRUE(ivf_g.init(D, 2, Metric::kCosine, kFlagUseApl | kFlagHasE8) == Status::kOk, "ivf_g init");
        CHECK_TRUE(ivf_g.train_raw(X.data(), N, 4, 1) == Status::kOk, "ivf_g train");
        std::vector<uint8_t> p4(4 * 16, 0u), bad_e8(4 * 4, 250u);
        std::vector<uint16_t> a4(4, 0u), b4(4, 0u), ae8(4, 0u);
        ivf_g.add_rotated_global(X.data(), p4.data(), a4.data(), b4.data(), nullptr, nullptr, nullptr, nullptr, nullptr, 4, 1);
        CHECK_TRUE(ivf_g.ntotal == 0, "[Neon-4] add_rotated_global rejects null e8 when has_e8()");
        ivf_g.add_rotated_global(X.data(), p4.data(), a4.data(), b4.data(), nullptr, nullptr, bad_e8.data(), ae8.data(), nullptr, 4, 1);
        CHECK_TRUE(ivf_g.ntotal == 0, "[Neon-4] add_rotated_global rejects e8_code >= 240");

        // Legacy HnswIndex::add_batch_encoded rejects e8_code >= 240
        HnswIndex he;
        CHECK_TRUE(he.init(D, 4, 16, Metric::kCosine, kFlagUseApl | kFlagHasE8) == Status::kOk, "he init");
        he.add_batch_encoded(p4.data(), a4.data(), b4.data(), bad_e8.data(), ae8.data(), nullptr, 4, 1u, 1);
        CHECK_TRUE(he.ntotal == 0, "[Neon-4] HnswIndex::add_batch_encoded rejects e8_code >= 240");
    }

    // 4. [Neon-5]: HNSW upper-layer self-loop & target-level validation + kSecPinned0 mmap parity + VisitedTagTable wraparound
    {
        const int32_t N = 120, D = 32;
        std::vector<float> X(static_cast<size_t>(N) * D);
        for (float& v : X) v = rand_normal_approx(rng);
        HnswIndex h;
        CHECK_TRUE(h.init(D, 4, 24, Metric::kCosine, kFlagUseApl, 123u) == Status::kOk, "h init");
        CHECK_TRUE(h.add_raw(X.data(), nullptr, N, 2) == Status::kOk && h.max_level >= 1, "h built with upper layer");

        const std::string p_orig_s  = test_tmp_path("neon_hns_orig.svdbhnsw");
        const std::string p_uloop_s = test_tmp_path("neon_hns_uloop.svdbhnsw");
        const std::string p_badp0_s = test_tmp_path("neon_hns_badp0.svdbhnsw");
        const char* p_orig  = p_orig_s.c_str();
        const char* p_uloop = p_uloop_s.c_str();
        const char* p_badp0 = p_badp0_s.c_str();
        CHECK_TRUE(h.save(p_orig) == Status::kOk, "save orig");

        // Find first node u with an upper-layer edge and patch that edge to self-loop u!
        const char kMagHns[8] = {'S','V','D','B','3','H','N','S'};
        Svdb3Reader rd;
        CHECK_TRUE(rd.open(p_orig, kMagHns, true) == Status::kOk, "open orig");
        const Svdb3Section* suoff = rd.find_section(kSecUpperOffsets);
        const Svdb3Section* suflt = rd.find_section(kSecUpperFlat);
        CHECK_TRUE(suoff != nullptr && suflt != nullptr && suflt->elem_count > 0, "has upper edges");
        const int32_t* nbase = reinterpret_cast<const int32_t*>(rd.mmap_region->data() + suoff->offset);
        const int32_t* loff  = nbase + (N + 1);
        int32_t patch_u = -1, patch_edge_idx = -1;
        for (int32_t u = 0; u < N && patch_edge_idx < 0; ++u) {
            if (nbase[u + 1] > nbase[u]) {
                int32_t e0 = loff[nbase[u]];
                int32_t e1 = loff[nbase[u] + 1];
                if (e1 > e0) { patch_u = u; patch_edge_idx = e0; }
            }
        }
        CHECK_TRUE(patch_u >= 0 && patch_edge_idx >= 0, "found upper edge to corrupt");
        CHECK_TRUE(clone_svdb3_omitting_or_patching(p_orig, kMagHns, p_uloop, 0, kSecUpperFlat,
                                                    static_cast<size_t>(patch_edge_idx), patch_u) == Status::kOk,
                   "patch upper self-loop");
        HnswIndex hu;
        CHECK_TRUE(hu.load(p_uloop) == Status::kErrCorrupt && hu.view_mmap(p_uloop) == Status::kErrCorrupt,
                   "[Neon-5] upper-layer self-loop rejected in both load and view_mmap");

        // Patch kSecPinned0[0] = 255 (> deg0[0]): both load() AND view_mmap() must reject!
        {
            Svdb3Writer wr;
            std::vector<uint8_t> bad_p0(static_cast<size_t>(N), 0u);
            bad_p0[0] = 255u;
            for (const auto& s : rd.sections) {
                if (s.tag == kSecPinned0) wr.add_vec(kSecPinned0, bad_p0);
                else wr.add_section(s.tag, rd.mmap_region->data() + s.offset, s.elem_bytes, s.elem_count);
            }
            CHECK_TRUE(wr.write_atomic(p_badp0, rd.header) == Status::kOk, "write bad pinned0");
            HnswIndex hp;
            CHECK_TRUE(hp.load(p_badp0) == Status::kErrCorrupt && hp.view_mmap(p_badp0) == Status::kErrCorrupt,
                       "[Neon-5] malformed kSecPinned0 rejected identically in load() and view_mmap()");
        }
        rd.mmap_region->close();
        std::remove(p_orig);
        std::remove(p_uloop);
        std::remove(p_badp0);

        // VisitedTagTable uint32_t wraparound across 0xFFFFFFFF -> 0 -> 1
        VisitedTagTable vis;
        vis.prepare(64);
        vis.cur = 0xFFFFFFFEu;
        for (int step = 0; step < 5; ++step) {
            vis.prepare(64);
            CHECK_TRUE(!vis.is_visited(7), "fresh tag after wraparound");
            vis.mark(7);
            CHECK_TRUE(vis.is_visited(7), "marked node is visited");
            CHECK_TRUE(!vis.is_visited(8), "unmarked node stays unvisited");
        }
    }

    std::printf("  [PASS] Neon Deep Audit Regressions (Legacy auto-align, SVDBHNS2, IVF train/signs, E8>=240, Upper-Loop/Pinned0, VisitedTag wrap)\n");
}

static void test_c7_rerank_boundary_and_metadata_abi() {
    const int32_t N = 256, D = 128, top_k = 16;
    std::vector<float> X(static_cast<size_t>(N) * D);
    uint64_t st = 0x20261216C7ULL;
    for (auto& v : X) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        v = static_cast<float>(static_cast<int32_t>(st & 0xFFFF) - 32768) / 32768.0f;
    }
    for (int32_t i = 0; i < N; ++i) {
        float n2 = 0.0f;
        for (int32_t j = 0; j < D; ++j) n2 += X[static_cast<size_t>(i) * D + j] * X[static_cast<size_t>(i) * D + j];
        float inv = 1.0f / std::sqrt(std::max(n2, 1e-12f));
        for (int32_t j = 0; j < D; ++j) X[static_cast<size_t>(i) * D + j] *= inv;
    }
    auto scores_differ = [](const std::vector<float>& a, const std::vector<float>& b) -> bool {
        if (a.size() != b.size()) return true;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::fabs(a[i] - b[i]) > 1e-5f) return true;
        }
        return false;
    };

    // 1. FlatIndex: rerank_k == top_k and 0 < rerank_k < top_k must activate E8 rerank (single & 2v x 4q batch)
    {
        FlatIndex flt;
        CHECK_TRUE(flt.init(D, Metric::kCosine, kFlagUseApl | kFlagHasE8, 42u, SignMode::kNone) == Status::kOk, "flat init");
        CHECK_TRUE(flt.add_raw(X.data(), nullptr, N, 2) == Status::kOk, "flat add");
        std::vector<int64_t> i0(top_k), ieq(top_k), ilt(top_k);
        std::vector<float> s0(top_k), seq(top_k), slt(top_k);
        CHECK_TRUE(flt.search_raw(X.data(), 1, top_k, 0, 0, nullptr, 0, 1, i0.data(), s0.data()) == Status::kOk, "flat rr=0");
        CHECK_TRUE(flt.search_raw(X.data(), 1, top_k, 0, top_k, nullptr, 0, 1, ieq.data(), seq.data()) == Status::kOk, "flat rr==top_k");
        CHECK_TRUE(flt.search_raw(X.data(), 1, top_k, 0, top_k / 2, nullptr, 0, 1, ilt.data(), slt.data()) == Status::kOk, "flat 0<rr<top_k");
        CHECK_TRUE(scores_differ(s0, seq), "Flat single: rerank_k == top_k must activate E8 rerank");
        CHECK_TRUE(!scores_differ(seq, slt), "Flat single: 0 < rerank_k <= top_k must use pool_k == top_k");

        const int32_t nq = 8;
        std::vector<int64_t> bi0(nq * top_k), bieq(nq * top_k);
        std::vector<float> bs0(nq * top_k), bseq(nq * top_k);
        CHECK_TRUE(flt.search_raw(X.data(), nq, top_k, 0, 0, nullptr, 0, 2, bi0.data(), bs0.data()) == Status::kOk, "flat batch rr=0");
        CHECK_TRUE(flt.search_raw(X.data(), nq, top_k, 0, top_k, nullptr, 0, 2, bieq.data(), bseq.data()) == Status::kOk, "flat batch rr==top_k");
        CHECK_TRUE(scores_differ(bs0, bseq), "Flat 2v x 4q batch: rerank_k == top_k must activate E8 rerank");
    }

    // 2. IvfIndex: Query-Major (nq=1) and List-Major (nq=8) must activate E8 rerank when rerank_k == top_k
    {
        IvfIndex ivf;
        CHECK_TRUE(ivf.init(D, 8, Metric::kCosine, kFlagUseApl | kFlagLocalApl | kFlagHasE8, 42u, SignMode::kNone) == Status::kOk, "ivf init");
        CHECK_TRUE(ivf.train_raw(X.data(), N, 6, 2) == Status::kOk, "ivf train");
        CHECK_TRUE(ivf.add_raw(X.data(), nullptr, N, 2) == Status::kOk, "ivf add");
        std::vector<int64_t> i0(top_k), ieq(top_k);
        std::vector<float> s0(top_k), seq(top_k);
        CHECK_TRUE(ivf.search_raw(X.data(), 1, top_k, 8, 0, 0, nullptr, 0, 1, i0.data(), s0.data()) == Status::kOk, "ivf qm rr=0");
        CHECK_TRUE(ivf.search_raw(X.data(), 1, top_k, 8, 0, top_k, nullptr, 0, 1, ieq.data(), seq.data()) == Status::kOk, "ivf qm rr==top_k");
        CHECK_TRUE(scores_differ(s0, seq), "IVF Query-Major: rerank_k == top_k must activate E8 rerank");

        const int32_t nq = 8;
        std::vector<int64_t> bi0(nq * top_k), bieq(nq * top_k);
        std::vector<float> bs0(nq * top_k), bseq(nq * top_k);
        CHECK_TRUE(ivf.search_raw(X.data(), nq, top_k, 8, 0, 0, nullptr, 0, 2, bi0.data(), bs0.data()) == Status::kOk, "ivf lm rr=0");
        CHECK_TRUE(ivf.search_raw(X.data(), nq, top_k, 8, 0, top_k, nullptr, 0, 2, bieq.data(), bseq.data()) == Status::kOk, "ivf lm rr==top_k");
        CHECK_TRUE(scores_differ(bs0, bseq), "IVF List-Major: rerank_k == top_k must activate E8 rerank");
    }

    // 3. HnswIndex: rerank_k == top_k must activate E8 rerank
    {
        HnswIndex hnsw;
        CHECK_TRUE(hnsw.init(D, 8, 48, Metric::kCosine, kFlagUseApl | kFlagHasE8, 42u, SignMode::kNone) == Status::kOk, "hnsw init");
        CHECK_TRUE(hnsw.add_raw(X.data(), nullptr, N, 2) == Status::kOk, "hnsw add");
        std::vector<int64_t> i0(top_k), ieq(top_k);
        std::vector<float> s0(top_k), seq(top_k);
        CHECK_TRUE(hnsw.search_raw(X.data(), 1, top_k, 48, 0, nullptr, 0, 1, i0.data(), s0.data()) == Status::kOk, "hnsw rr=0");
        CHECK_TRUE(hnsw.search_raw(X.data(), 1, top_k, 48, top_k, nullptr, 0, 1, ieq.data(), seq.data()) == Status::kOk, "hnsw rr==top_k");
        CHECK_TRUE(scores_differ(s0, seq), "HNSW: rerank_k == top_k must activate E8 rerank");
    }

    // 4. C99 ABI seed & sign_mode round-trip across save -> load & view_mmap (Flat, IVF, HNSW)
    {
        const std::string p_flt = test_tmp_path("c7_meta_flt.svdbflt");
        const std::string p_ivf = test_tmp_path("c7_meta_ivf.svdbivf");
        const std::string p_hns = test_tmp_path("c7_meta_hns.svdbhnsw");
        dot_sph_flat_t hf = nullptr, hfl = nullptr, hfm = nullptr;
        CHECK_TRUE(dot_sph_flat_create(D, DOT_SPH_METRIC_COSINE, DOT_SPH_FLAG_USE_APL, 42u, DOT_SPH_SIGN_NONE, &hf) == DOT_SPH_OK, "c99 flat create");
        CHECK_TRUE(dot_sph_flat_add(hf, X.data(), nullptr, 32, 1) == DOT_SPH_OK, "c99 flat add");
        CHECK_TRUE(dot_sph_flat_seed(hf) == 42u && dot_sph_flat_sign_mode(hf) == DOT_SPH_SIGN_NONE, "c99 flat getters");
        CHECK_TRUE(dot_sph_flat_save(hf, p_flt.c_str()) == DOT_SPH_OK, "c99 flat save");
        CHECK_TRUE(dot_sph_flat_load(p_flt.c_str(), &hfl) == DOT_SPH_OK, "c99 flat load");
        CHECK_TRUE(dot_sph_flat_view_mmap(p_flt.c_str(), 1, &hfm) == DOT_SPH_OK, "c99 flat mmap");
        CHECK_TRUE(dot_sph_flat_seed(hfl) == 42u && dot_sph_flat_sign_mode(hfl) == DOT_SPH_SIGN_NONE, "c99 flat load seed/sign");
        CHECK_TRUE(dot_sph_flat_seed(hfm) == 42u && dot_sph_flat_sign_mode(hfm) == DOT_SPH_SIGN_NONE, "c99 flat mmap seed/sign");
        dot_sph_flat_destroy(hf); dot_sph_flat_destroy(hfl); dot_sph_flat_destroy(hfm);

        dot_sph_ivf_t hi = nullptr, hil = nullptr, him = nullptr;
        CHECK_TRUE(dot_sph_ivf_create(D, 4, DOT_SPH_METRIC_COSINE, DOT_SPH_FLAG_USE_APL | DOT_SPH_FLAG_LOCAL_APL, 777u, DOT_SPH_SIGN_NONE, &hi) == DOT_SPH_OK, "c99 ivf create");
        CHECK_TRUE(dot_sph_ivf_train(hi, X.data(), 64, 4, 1) == DOT_SPH_OK, "c99 ivf train");
        CHECK_TRUE(dot_sph_ivf_add(hi, X.data(), nullptr, 64, 1) == DOT_SPH_OK, "c99 ivf add");
        CHECK_TRUE(dot_sph_ivf_save(hi, p_ivf.c_str()) == DOT_SPH_OK, "c99 ivf save");
        CHECK_TRUE(dot_sph_ivf_load(p_ivf.c_str(), &hil) == DOT_SPH_OK, "c99 ivf load");
        CHECK_TRUE(dot_sph_ivf_view_mmap(p_ivf.c_str(), 1, &him) == DOT_SPH_OK, "c99 ivf mmap");
        CHECK_TRUE(dot_sph_ivf_seed(hil) == 777u && dot_sph_ivf_sign_mode(hil) == DOT_SPH_SIGN_NONE, "c99 ivf load seed/sign");
        CHECK_TRUE(dot_sph_ivf_seed(him) == 777u && dot_sph_ivf_sign_mode(him) == DOT_SPH_SIGN_NONE, "c99 ivf mmap seed/sign");
        dot_sph_ivf_destroy(hi); dot_sph_ivf_destroy(hil); dot_sph_ivf_destroy(him);

        dot_sph_hnsw_t hh = nullptr, hhl = nullptr, hhm = nullptr;
        CHECK_TRUE(dot_sph_hnsw_create(D, 8, 32, DOT_SPH_METRIC_COSINE, DOT_SPH_FLAG_USE_APL, 999u, DOT_SPH_SIGN_NONE, &hh) == DOT_SPH_OK, "c99 hnsw create");
        CHECK_TRUE(dot_sph_hnsw_add(hh, X.data(), nullptr, 48, 1) == DOT_SPH_OK, "c99 hnsw add");
        CHECK_TRUE(dot_sph_hnsw_save(hh, p_hns.c_str()) == DOT_SPH_OK, "c99 hnsw save");
        CHECK_TRUE(dot_sph_hnsw_load(p_hns.c_str(), &hhl) == DOT_SPH_OK, "c99 hnsw load");
        CHECK_TRUE(dot_sph_hnsw_view_mmap(p_hns.c_str(), 1, &hhm) == DOT_SPH_OK, "c99 hnsw mmap");
        CHECK_TRUE(dot_sph_hnsw_seed(hhl) == 999u && dot_sph_hnsw_sign_mode(hhl) == DOT_SPH_SIGN_NONE, "c99 hnsw load seed/sign");
        CHECK_TRUE(dot_sph_hnsw_seed(hhm) == 999u && dot_sph_hnsw_sign_mode(hhm) == DOT_SPH_SIGN_NONE, "c99 hnsw mmap seed/sign");
        dot_sph_hnsw_destroy(hh); dot_sph_hnsw_destroy(hhl); dot_sph_hnsw_destroy(hhm);

        std::remove(p_flt.c_str()); std::remove(p_ivf.c_str()); std::remove(p_hns.c_str());
    }

    std::printf("  [PASS] C7 Rerank Boundary (rerank_k == top_k across Flat/IVF-QM/IVF-LM/HNSW) & C99 Seed/SignMode ABI\n");
}

static void test_v231_orth_e8_tight_clusters() {
    CHECK_TRUE(std::strcmp(dot_sph_version(), "2.4.0") == 0, "C99 ABI version must be 2.4.0");

    auto run_tight_cluster_case = [](int32_t D) {
        uint64_t rng = 0x517CC1B727220A95ULL ^ static_cast<uint64_t>(D);
        const int32_t n_centers = 8;
        const int32_t N = 800;
        const int32_t nq = 40;
        std::vector<float> centers(static_cast<size_t>(n_centers) * D);
        for (int32_t c = 0; c < n_centers * D; ++c) {
            rng = splitmix64(rng);
            centers[static_cast<size_t>(c)] = -10.0f + 20.0f * (static_cast<float>(rng >> 40) / 16777216.0f);
        }
        auto gen_rows = [&](int32_t cnt) {
            std::vector<float> M(static_cast<size_t>(cnt) * D);
            for (int32_t i = 0; i < cnt; ++i) {
                rng = splitmix64(rng);
                int32_t cid = static_cast<int32_t>(rng % static_cast<uint64_t>(n_centers));
                for (int32_t j = 0; j < D; ++j) {
                    M[static_cast<size_t>(i) * D + j] = centers[static_cast<size_t>(cid) * D + j] + rand_normal_approx(rng);
                }
            }
            return M;
        };
        std::vector<float> X = gen_rows(N);
        std::vector<float> Q = gen_rows(nq);

        // Compute exact top-10 ground truth cosine neighbors
        const int32_t K = 10;
        std::vector<std::vector<int32_t>> gt(static_cast<size_t>(nq), std::vector<int32_t>(static_cast<size_t>(K)));
        for (int32_t q = 0; q < nq; ++q) {
            double qn2 = 0.0;
            for (int32_t j = 0; j < D; ++j) qn2 += static_cast<double>(Q[static_cast<size_t>(q) * D + j]) * Q[static_cast<size_t>(q) * D + j];
            double qinv = 1.0 / std::sqrt(qn2);
            std::vector<std::pair<double, int32_t>> scores(static_cast<size_t>(N));
            for (int32_t i = 0; i < N; ++i) {
                double d = 0.0, xn2 = 0.0;
                for (int32_t j = 0; j < D; ++j) {
                    double xv = X[static_cast<size_t>(i) * D + j];
                    d += xv * static_cast<double>(Q[static_cast<size_t>(q) * D + j]);
                    xn2 += xv * xv;
                }
                scores[static_cast<size_t>(i)] = {d * qinv / std::sqrt(xn2), i};
            }
            std::partial_sort(scores.begin(), scores.begin() + K, scores.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int32_t k = 0; k < K; ++k) gt[static_cast<size_t>(q)][static_cast<size_t>(k)] = scores[static_cast<size_t>(k)].second;
        }

        auto calc_recall = [&](const std::vector<int64_t>& ids) {
            int32_t hits = 0;
            for (int32_t q = 0; q < nq; ++q) {
                for (int32_t k = 0; k < K; ++k) {
                    int64_t pid = ids[static_cast<size_t>(q) * K + k];
                    for (int32_t g : gt[static_cast<size_t>(q)]) {
                        if (pid == g) { ++hits; break; }
                    }
                }
            }
            return static_cast<double>(hits) / static_cast<double>(nq * K);
        };

        std::vector<int64_t> ids4(static_cast<size_t>(nq) * K), ids8(static_cast<size_t>(nq) * K);
        std::vector<float> sc4(static_cast<size_t>(nq) * K), sc8(static_cast<size_t>(nq) * K);

        // 1. Flat + Orth-E8 must beat Flat 4b decisively on tight clusters (previously dropped -22 pp!)
        FlatIndex flt;
        CHECK_TRUE(flt.init(D, Metric::kCosine, kFlagUseApl | kFlagHasE8) == Status::kOk, "orth flat init");
        CHECK_TRUE(flt.add_raw(X.data(), nullptr, N, 2) == Status::kOk, "orth flat add");
        CHECK_TRUE(flt.search_raw(Q.data(), nq, K, 0, 0, nullptr, 0, 2, ids4.data(), sc4.data()) == Status::kOk, "orth flat 4b");
        CHECK_TRUE(flt.search_raw(Q.data(), nq, K, 0, 80, nullptr, 0, 2, ids8.data(), sc8.data()) == Status::kOk, "orth flat e8");
        const double r_f4 = calc_recall(ids4), r_f8 = calc_recall(ids8);
        CHECK_TRUE(r_f8 >= r_f4 + 0.10, "Flat Orth+E8 must gain >= +10 pp on tight clusters");

        // 2. HNSW + Orth-E8 must also beat HNSW 4b decisively on tight clusters
        HnswIndex hns;
        CHECK_TRUE(hns.init(D, 16, 128, Metric::kCosine, kFlagUseApl | kFlagHasE8) == Status::kOk, "orth hnsw init");
        CHECK_TRUE(hns.add_raw(X.data(), nullptr, N, 2) == Status::kOk, "orth hnsw add");
        CHECK_TRUE(hns.search_raw(Q.data(), nq, K, 128, 0, nullptr, 0, 2, ids4.data(), sc4.data()) == Status::kOk, "orth hnsw 4b");
        CHECK_TRUE(hns.search_raw(Q.data(), nq, K, 128, 128, nullptr, 0, 2, ids8.data(), sc8.data()) == Status::kOk, "orth hnsw e8");
        const double r_h4 = calc_recall(ids4), r_h8 = calc_recall(ids8);
        CHECK_TRUE(r_h8 >= r_h4 + 0.10, "HNSW Orth+E8 must gain >= +10 pp on tight clusters");

        // 3. IVF Global-APL (!local_apl) + Orth-E8: gain >= +10 pp AND exact Query-Major == List-Major parity!
        IvfIndex ivfg;
        CHECK_TRUE(ivfg.init(D, 16, Metric::kCosine, kFlagUseApl | kFlagHasE8) == Status::kOk, "orth ivf-g init");
        CHECK_TRUE(ivfg.train_raw(X.data(), N, 8, 2) == Status::kOk, "orth ivf-g train");
        CHECK_TRUE(ivfg.add_raw(X.data(), nullptr, N, 2) == Status::kOk, "orth ivf-g add");
        CHECK_TRUE(ivfg.search_raw(Q.data(), nq, K, 8, 0, 0, nullptr, 0, 2, ids4.data(), sc4.data()) == Status::kOk, "orth ivf-g 4b");
        CHECK_TRUE(ivfg.search_raw(Q.data(), nq, K, 8, 0, 80, nullptr, 0, 2, ids8.data(), sc8.data()) == Status::kOk, "orth ivf-g e8 LM");
        const double r_ig4 = calc_recall(ids4), r_ig8 = calc_recall(ids8);
        CHECK_TRUE(r_ig8 >= r_ig4 + 0.10, "IVF Global-APL Orth+E8 must gain >= +10 pp on tight clusters");
        // Verify exact Query-Major (nq=1) == List-Major (nq=40) parity on Global-APL+E8
        std::vector<int64_t> qm_ids(static_cast<size_t>(K));
        std::vector<float> qm_sc(static_cast<size_t>(K));
        for (int32_t q = 0; q < 8; ++q) {
            CHECK_TRUE(ivfg.search_raw(Q.data() + static_cast<size_t>(q) * D, 1, K, 8, 0, 80, nullptr, 0, 1, qm_ids.data(), qm_sc.data()) == Status::kOk, "orth ivf-g e8 QM");
            for (int32_t k = 0; k < K; ++k) {
                CHECK_TRUE(qm_ids[static_cast<size_t>(k)] == ids8[static_cast<size_t>(q) * K + k], "IVF Global-APL Orth+E8 QM!=LM ID mismatch");
                CHECK_TRUE(std::fabs(qm_sc[static_cast<size_t>(k)] - sc8[static_cast<size_t>(q) * K + k]) < 1e-5f, "IVF Global-APL Orth+E8 QM!=LM score mismatch");
            }
        }

        // 4. IVF Local-APL + E8 remains strictly improved
        IvfIndex ivfl;
        CHECK_TRUE(ivfl.init(D, 16, Metric::kCosine, kFlagUseApl | kFlagLocalApl | kFlagHasE8) == Status::kOk, "orth ivf-l init");
        CHECK_TRUE(ivfl.train_raw(X.data(), N, 8, 2) == Status::kOk, "orth ivf-l train");
        CHECK_TRUE(ivfl.add_raw(X.data(), nullptr, N, 2) == Status::kOk, "orth ivf-l add");
        CHECK_TRUE(ivfl.search_raw(Q.data(), nq, K, 8, 0, 0, nullptr, 0, 2, ids4.data(), sc4.data()) == Status::kOk, "orth ivf-l 4b");
        CHECK_TRUE(ivfl.search_raw(Q.data(), nq, K, 8, 0, 80, nullptr, 0, 2, ids8.data(), sc8.data()) == Status::kOk, "orth ivf-l e8");
        CHECK_TRUE(calc_recall(ids8) >= calc_recall(ids4), "IVF Local-APL+E8 must not regress vs 4b");
    };

    run_tight_cluster_case(20);
    run_tight_cluster_case(128);
    std::printf("  [PASS] v2.3.1 Gram-Schmidt Orth+E8 Tight Clusters (d=20, d=128: Flat/HNSW/IVF-Global/IVF-Local + QM==LM)\n");
}

static void test_v240_engineering_audit_hardening() {
    // 1. [AUD-04] Runtime SIMD dispatch vs Portable bit-exact parity across all 7 kernels
#if defined(DOT_SPH_RUNTIME_DISPATCH)
    {
        const SimdOps& act = active_simd_ops();
        const SimdOps& ref = portable_simd_ops();
        const int32_t D = 128;
        const int32_t half = D >> 1;
        const int32_t nb1 = D >> 3;
        uint64_t rng = 0x240A0D04ULL;
        std::vector<uint8_t> r0(static_cast<size_t>(half)), r1(static_cast<size_t>(half));
        std::vector<int8_t> ql0(static_cast<size_t>(half)), qh0(static_cast<size_t>(half));
        std::vector<int8_t> ql1(static_cast<size_t>(half)), qh1(static_cast<size_t>(half));
        std::vector<int8_t> ql2(static_cast<size_t>(half)), qh2(static_cast<size_t>(half));
        std::vector<int8_t> ql3(static_cast<size_t>(half)), qh3(static_cast<size_t>(half));
        for (int32_t j = 0; j < half; ++j) {
            rng = splitmix64(rng); r0[static_cast<size_t>(j)] = static_cast<uint8_t>(rng & 0xFFu);
            rng = splitmix64(rng); r1[static_cast<size_t>(j)] = static_cast<uint8_t>(rng & 0xFFu);
            ql0[static_cast<size_t>(j)] = kLloyd4LutI8[(rng >> 8) & 15u];
            qh0[static_cast<size_t>(j)] = kLloyd4LutI8[(rng >> 12) & 15u];
            ql1[static_cast<size_t>(j)] = kLloyd4LutI8[(rng >> 16) & 15u];
            qh1[static_cast<size_t>(j)] = kLloyd4LutI8[(rng >> 20) & 15u];
            ql2[static_cast<size_t>(j)] = kLloyd4LutI8[(rng >> 24) & 15u];
            qh2[static_cast<size_t>(j)] = kLloyd4LutI8[(rng >> 28) & 15u];
            ql3[static_cast<size_t>(j)] = kLloyd4LutI8[(rng >> 32) & 15u];
            qh3[static_cast<size_t>(j)] = kLloyd4LutI8[(rng >> 36) & 15u];
        }
        CHECK_TRUE(act.dot_sph4_i8(r0.data(), ql0.data(), qh0.data(), half) ==
                   ref.dot_sph4_i8(r0.data(), ql0.data(), qh0.data(), half), "[AUD-04] dot_sph4_i8 parity");

        int32_t a4[4] = {}, p4[4] = {};
        act.dot_sph4_i8_4x(r0.data(), r1.data(), r0.data(), r1.data(), ql0.data(), qh0.data(), half, a4[0], a4[1], a4[2], a4[3]);
        ref.dot_sph4_i8_4x(r0.data(), r1.data(), r0.data(), r1.data(), ql0.data(), qh0.data(), half, p4[0], p4[1], p4[2], p4[3]);
        for (int k = 0; k < 4; ++k) CHECK_TRUE(a4[k] == p4[k], "[AUD-04] dot_sph4_i8_4x parity");

        int32_t a8[2][4] = {}, p8[2][4] = {};
        act.dot_sph4_2v_4q(r0.data(), r1.data(), ql0.data(), qh0.data(), ql1.data(), qh1.data(),
                           ql2.data(), qh2.data(), ql3.data(), qh3.data(), half, a8);
        ref.dot_sph4_2v_4q(r0.data(), r1.data(), ql0.data(), qh0.data(), ql1.data(), qh1.data(),
                           ql2.data(), qh2.data(), ql3.data(), qh3.data(), half, p8);
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 4; ++c)
                CHECK_TRUE(a8[r][c] == p8[r][c], "[AUD-04] dot_sph4_2v_4q parity");

        std::vector<uint8_t> b0(static_cast<size_t>(nb1)), b1(static_cast<size_t>(nb1));
        for (int32_t j = 0; j < nb1; ++j) {
            rng = splitmix64(rng); b0[static_cast<size_t>(j)] = static_cast<uint8_t>(rng);
            b1[static_cast<size_t>(j)] = static_cast<uint8_t>(rng >> 8);
        }
        CHECK_TRUE(act.hamming_match_1bit(b0.data(), b1.data(), nb1) == ref.hamming_match_1bit(b0.data(), b1.data(), nb1),
                   "[AUD-04] hamming_match_1bit parity");

        std::vector<float> fa(static_cast<size_t>(D)), fb(static_cast<size_t>(D));
        std::vector<uint16_t> fh(static_cast<size_t>(D));
        for (int32_t j = 0; j < D; ++j) {
            fa[static_cast<size_t>(j)] = rand_normal_approx(rng);
            fb[static_cast<size_t>(j)] = rand_normal_approx(rng);
            fh[static_cast<size_t>(j)] = f32_to_fp16_bits_clamped(fa[static_cast<size_t>(j)]);
        }
        CHECK_TRUE(std::fabs(act.dot_fp32(fa.data(), fb.data(), D) - ref.dot_fp32(fa.data(), fb.data(), D)) < 1e-4f,
                   "[AUD-04] dot_fp32 parity");
        float f4a[4] = {}, f4p[4] = {};
        act.dot_fp32_4x(fa.data(), fb.data(), fa.data(), fb.data(), fb.data(), D, f4a[0], f4a[1], f4a[2], f4a[3]);
        ref.dot_fp32_4x(fa.data(), fb.data(), fa.data(), fb.data(), fb.data(), D, f4p[0], f4p[1], f4p[2], f4p[3]);
        for (int k = 0; k < 4; ++k) CHECK_TRUE(std::fabs(f4a[k] - f4p[k]) < 1e-4f, "[AUD-04] dot_fp32_4x parity");
        CHECK_TRUE(std::fabs(act.dot_fp16_f32(fh.data(), fb.data(), D) - ref.dot_fp16_f32(fh.data(), fb.data(), D)) < 1e-4f,
                   "[AUD-04] dot_fp16_f32 parity");

        // 1b. Mask-based runtime SIMD capability predicate unit tests (ARM64 Linux HWCAP + x86_64 CPUID/XGETBV)
        {
            const unsigned long fphp    = detail::kArm64HwcapFphp;
            const unsigned long asimdhp = detail::kArm64HwcapAsimdhp;
            const unsigned long asimddp = detail::kArm64HwcapAsimddp;
            CHECK_TRUE(!detail::arm64_linux_hwcap_supports_neon_kernel(0UL),
                       "ARM64 HWCAP=0 must reject NEON kernel");
            CHECK_TRUE(!detail::arm64_linux_hwcap_supports_neon_kernel(fphp | asimddp),
                       "ARM64 HWCAP without ASIMDHP (vcvt_f32_f16) MUST reject NEON kernel!");
            CHECK_TRUE(!detail::arm64_linux_hwcap_supports_neon_kernel(asimdhp | asimddp),
                       "ARM64 HWCAP without FPHP must reject NEON kernel");
            CHECK_TRUE(!detail::arm64_linux_hwcap_supports_neon_kernel(fphp | asimdhp),
                       "ARM64 HWCAP without ASIMDDP must reject NEON kernel");
            CHECK_TRUE(detail::arm64_linux_hwcap_supports_neon_kernel(fphp | asimdhp | asimddp),
                       "ARM64 HWCAP with FPHP|ASIMDHP|ASIMDDP must accept NEON kernel");
            CHECK_TRUE(detail::arm64_linux_hwcap_supports_neon_kernel(fphp | asimdhp | asimddp | (1UL << 3)),
                       "ARM64 HWCAP with extra bits must accept NEON kernel");

            constexpr uint32_t kFma     = (1u << 12);
            constexpr uint32_t kPopcnt  = (1u << 23);
            constexpr uint32_t kOsxsave = (1u << 27);
            constexpr uint32_t kAvx     = (1u << 28);
            constexpr uint32_t kF16c    = (1u << 29);
            constexpr uint32_t kAllEcx1 = kFma | kPopcnt | kOsxsave | kAvx | kF16c;
            constexpr uint32_t kAvx2    = (1u << 5);
            CHECK_TRUE(detail::x86_cpuid_supports_avx2_kernel(7u, kAllEcx1, 0x6ULL, kAvx2),
                       "x86_64 full AVX2+FMA+F16C+POPCNT+OSXSAVE+XCR0 must accept");
            CHECK_TRUE(!detail::x86_cpuid_supports_avx2_kernel(6u, kAllEcx1, 0x6ULL, kAvx2),
                       "x86_64 max_leaf < 7 must reject");
            for (uint32_t bit : {kFma, kPopcnt, kOsxsave, kAvx, kF16c}) {
                CHECK_TRUE(!detail::x86_cpuid_supports_avx2_kernel(7u, kAllEcx1 & ~bit, 0x6ULL, kAvx2),
                           "x86_64 missing required ECX1 bit must reject");
            }
            CHECK_TRUE(!detail::x86_cpuid_supports_avx2_kernel(7u, kAllEcx1, 0x2ULL, kAvx2),
                       "x86_64 XCR0 without YMM state must reject");
            CHECK_TRUE(!detail::x86_cpuid_supports_avx2_kernel(7u, kAllEcx1, 0x4ULL, kAvx2),
                       "x86_64 XCR0 without XMM state must reject");
            CHECK_TRUE(!detail::x86_cpuid_supports_avx2_kernel(7u, kAllEcx1, 0x6ULL, 0u),
                       "x86_64 missing EBX7 AVX2 bit must reject");
        }
    }
#endif

    // 2. [AUD-01] Concurrent reader (`dot_sph_flat_copy_raw_buffers`) vs writer (`dot_sph_flat_add`) ASan/TSan gate
    {
        const int32_t D = 64;
        const int32_t half = D >> 1;
        dot_sph_flat_t hf = nullptr;
        CHECK_TRUE(dot_sph_flat_create(D, DOT_SPH_METRIC_COSINE, DOT_SPH_FLAG_USE_APL | DOT_SPH_FLAG_HAS_1BIT,
                                       20261204u, DOT_SPH_SIGN_SPLITMIX64, &hf) == DOT_SPH_OK, "[AUD-01] flat create");
        std::atomic<bool> done{false};
        std::atomic<int32_t> readers_ready{0};
        std::atomic<int64_t> snapshots_ok{0};

        auto reader_fn = [&]() {
            int32_t cap = 64;
            std::vector<uint8_t> p4(static_cast<size_t>(cap) * half);
            std::vector<uint16_t> a4(static_cast<size_t>(cap));
            std::vector<uint16_t> b4(static_cast<size_t>(cap));
            std::vector<uint8_t> p1(static_cast<size_t>(cap) * (D >> 3));
            std::vector<uint16_t> a1(static_cast<size_t>(cap));
            readers_ready.fetch_add(1, std::memory_order_release);
            while (!done.load(std::memory_order_acquire)) {
                int32_t actual_n = 0;
                dot_sph_status_t st = dot_sph_flat_copy_raw_buffers(
                    hf, p4.data(), a4.data(), b4.data(), p1.data(), a1.data(), cap, &actual_n
                );
                if (st == DOT_SPH_OK) {
                    if (actual_n > 0) {
                        for (int32_t i = 0; i < actual_n; i += std::max<int32_t>(1, actual_n / 16)) {
                            float af = fp16_bits_to_f32(a4[static_cast<size_t>(i)]);
                            CHECK_TRUE(std::isfinite(af) && af > 0.0f, "[AUD-01] snapshot alpha4 must be finite > 0");
                        }
                        snapshots_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (actual_n > cap) {
                    cap = actual_n + 64;
                    p4.resize(static_cast<size_t>(cap) * half);
                    a4.resize(static_cast<size_t>(cap));
                    b4.resize(static_cast<size_t>(cap));
                    p1.resize(static_cast<size_t>(cap) * (D >> 3));
                    a1.resize(static_cast<size_t>(cap));
                } else {
                    CHECK_TRUE(false, "[AUD-01] unexpected status in copy_raw_buffers");
                }
            }
        };

        std::thread r1(reader_fn), r2(reader_fn);
        while (readers_ready.load(std::memory_order_acquire) < 2) {
            std::this_thread::yield();
        }
        uint64_t rng = 0xA0D01ULL;
        const int32_t batch = 16;
        std::vector<float> xb(static_cast<size_t>(batch) * D);
        for (int32_t it = 0; it < 120; ++it) {
            for (int32_t k = 0; k < batch * D; ++k) xb[static_cast<size_t>(k)] = rand_normal_approx(rng);
            CHECK_TRUE(dot_sph_flat_add(hf, xb.data(), nullptr, batch, 1) == DOT_SPH_OK, "[AUD-01] concurrent flat add");
        }
        while (snapshots_ok.load(std::memory_order_relaxed) < 2) {
            std::this_thread::yield();
        }
        done.store(true, std::memory_order_release);
        r1.join();
        r2.join();
        CHECK_TRUE(dot_sph_flat_ntotal(hf) == 120 * batch && snapshots_ok.load() >= 2, "[AUD-01] concurrent snapshots verified");
        dot_sph_flat_destroy(hf);
    }

    // 3. [AUD-08] Explicit D x D operator matrix verification: M^T M = I and 1-block Q_D = P_D D_s (NOT D_s P_D D_s)
    {
        const int32_t test_dims[] = {32, 64, 96, 160};
        for (int32_t D : test_dims) {
            PaleyPlan p_none, p_sf;
            CHECK_TRUE(p_none.init(D, 20261204u, SignMode::kNone), "[AUD-08] plan none");
            CHECK_TRUE(p_sf.init(D, 20261204u, SignMode::kSplitMix64), "[AUD-08] plan sf");
            std::vector<float> M_none(static_cast<size_t>(D) * D, 0.0f);
            std::vector<float> M_sf(static_cast<size_t>(D) * D, 0.0f);
            std::vector<float> ej(static_cast<size_t>(D), 0.0f), y(static_cast<size_t>(D)), inv(static_cast<size_t>(D)), sc(static_cast<size_t>(D));

            for (int32_t col = 0; col < D; ++col) {
                std::fill(ej.begin(), ej.end(), 0.0f);
                ej[static_cast<size_t>(col)] = 1.0f;
                p_none.transform_one_with_scratch(ej.data(), y.data(), sc.data());
                for (int32_t r = 0; r < D; ++r) M_none[static_cast<size_t>(r) * D + col] = y[static_cast<size_t>(r)];

                p_sf.transform_one_with_scratch(ej.data(), y.data(), sc.data());
                for (int32_t r = 0; r < D; ++r) M_sf[static_cast<size_t>(r) * D + col] = y[static_cast<size_t>(r)];

                p_sf.inverse_one_with_scratch(y.data(), inv.data(), sc.data());
                for (int32_t r = 0; r < D; ++r) {
                    const float expect = (r == col) ? 1.0f : 0.0f;
                    CHECK_TRUE(std::fabs(inv[static_cast<size_t>(r)] - expect) < 1e-5f, "[AUD-08] exact inverse Q_D^T Q_D = I");
                }
            }
            // Check M_sf^T M_sf = I
            for (int32_t i = 0; i < D; ++i) {
                for (int32_t j = 0; j < D; ++j) {
                    double dot = 0.0;
                    for (int32_t r = 0; r < D; ++r) {
                        dot += static_cast<double>(M_sf[static_cast<size_t>(r) * D + i]) *
                               static_cast<double>(M_sf[static_cast<size_t>(r) * D + j]);
                    }
                    const double expect = (i == j) ? 1.0 : 0.0;
                    CHECK_TRUE(std::fabs(dot - expect) < 1e-4, "[AUD-08] M_sf^T M_sf = I");
                }
            }
            // For 1-block dims (32, 64), verify M_sf == M_none * D_s column-by-column
            if (p_sf.blocks.size() == 1) {
                for (int32_t r = 0; r < D; ++r) {
                    for (int32_t col = 0; col < D; ++col) {
                        const float expect = M_none[static_cast<size_t>(r) * D + col] * p_sf.sign_flip[static_cast<size_t>(col)];
                        CHECK_TRUE(std::fabs(M_sf[static_cast<size_t>(r) * D + col] - expect) < 1e-5f,
                                   "[AUD-08] 1-block Q_D == P_D D_s");
                    }
                }
            }
        }
    }

    // 4. Unified C99 API NaN/Inf strict rejection across PaleyPlan, Flat, IVF, and HNSW
    {
        const int32_t D = 32;
        std::vector<float> good(static_cast<size_t>(16) * D, 1.0f);
        std::vector<float> bad = good;
        bad[5] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> bad_inf = good;
        bad_inf[3] = std::numeric_limits<float>::infinity();
        std::vector<int64_t> ids(4);
        std::vector<float> sc(4);

        dot_sph_paley_t hp = nullptr;
        std::vector<float> ybuf(static_cast<size_t>(16) * D);
        CHECK_TRUE(dot_sph_paley_create(D, 42u, DOT_SPH_SIGN_SPLITMIX64, &hp) == DOT_SPH_OK, "paley nan init");
        CHECK_TRUE(dot_sph_paley_transform_batch(hp, bad.data(), 1, ybuf.data(), 1) == DOT_SPH_ERR_INVALID_ARG, "paley NaN rejected");
        CHECK_TRUE(dot_sph_paley_inverse_one(hp, bad_inf.data(), ybuf.data()) == DOT_SPH_ERR_INVALID_ARG, "paley Inf rejected");
        dot_sph_paley_destroy(hp);

        dot_sph_flat_t hf = nullptr;
        CHECK_TRUE(dot_sph_flat_create(D, DOT_SPH_METRIC_COSINE, DOT_SPH_FLAG_USE_APL, 42u, DOT_SPH_SIGN_SPLITMIX64, &hf) == DOT_SPH_OK, "flat nan init");
        CHECK_TRUE(dot_sph_flat_add(hf, bad.data(), nullptr, 4, 1) == DOT_SPH_ERR_INVALID_ARG, "flat NaN add rejected");
        CHECK_TRUE(dot_sph_flat_add(hf, good.data(), nullptr, 8, 1) == DOT_SPH_OK, "flat good add");
        CHECK_TRUE(dot_sph_flat_search(hf, bad_inf.data(), 1, 4, 0, 0, nullptr, 0, 1, ids.data(), sc.data()) == DOT_SPH_ERR_INVALID_ARG, "flat Inf search rejected");
        dot_sph_flat_destroy(hf);

        dot_sph_ivf_t hi = nullptr;
        CHECK_TRUE(dot_sph_ivf_create(D, 4, DOT_SPH_METRIC_COSINE, DOT_SPH_FLAG_USE_APL, 42u, DOT_SPH_SIGN_SPLITMIX64, &hi) == DOT_SPH_OK, "ivf nan init");
        CHECK_TRUE(dot_sph_ivf_train(hi, bad.data(), 8, 4, 1) == DOT_SPH_ERR_INVALID_ARG, "ivf NaN train rejected");
        CHECK_TRUE(dot_sph_ivf_train(hi, good.data(), 8, 4, 1) == DOT_SPH_OK, "ivf good train");
        CHECK_TRUE(dot_sph_ivf_add(hi, bad_inf.data(), nullptr, 4, 1) == DOT_SPH_ERR_INVALID_ARG, "ivf Inf add rejected");
        CHECK_TRUE(dot_sph_ivf_add(hi, good.data(), nullptr, 8, 1) == DOT_SPH_OK, "ivf good add");
        CHECK_TRUE(dot_sph_ivf_search(hi, bad.data(), 1, 4, 2, 0, 0, nullptr, 0, 1, ids.data(), sc.data()) == DOT_SPH_ERR_INVALID_ARG, "ivf NaN search rejected");
        dot_sph_ivf_destroy(hi);

        dot_sph_hnsw_t hh = nullptr;
        CHECK_TRUE(dot_sph_hnsw_create(D, 8, 32, DOT_SPH_METRIC_COSINE, DOT_SPH_FLAG_USE_APL, 42u, DOT_SPH_SIGN_SPLITMIX64, &hh) == DOT_SPH_OK, "hnsw nan init");
        CHECK_TRUE(dot_sph_hnsw_add(hh, bad.data(), nullptr, 4, 1) == DOT_SPH_ERR_INVALID_ARG, "hnsw NaN add rejected");
        CHECK_TRUE(dot_sph_hnsw_add(hh, good.data(), nullptr, 8, 1) == DOT_SPH_OK, "hnsw good add");
        CHECK_TRUE(dot_sph_hnsw_search(hh, bad_inf.data(), 1, 4, 16, 0, nullptr, 0, 1, ids.data(), sc.data()) == DOT_SPH_ERR_INVALID_ARG, "hnsw Inf search rejected");
        dot_sph_hnsw_destroy(hh);
    }

    // 5. [AUD-02 / AUD-09] Real `operator new` OOM Fault Injection across HNSW, IVF, and Flat
    if (dot_sph_test::oom_injector_enabled()) {
        const int32_t D = 64;
        uint64_t rng = 0x00FA11ULL;
        const int32_t N0 = 96, N1 = 48;
        std::vector<float> X0(static_cast<size_t>(N0) * D), X1(static_cast<size_t>(N1) * D);
        for (float& v : X0) v = rand_normal_approx(rng);
        for (float& v : X1) v = rand_normal_approx(rng);

        // 5a. HNSW OOM rollback across fail_after = 0..150 (reproducing AUD-02!)
        {
            const std::string p_hns = test_tmp_path("oom_hnsw.svdbhnsw");
            HnswIndex hns;
            CHECK_TRUE(hns.init(D, 8, 48, Metric::kCosine, kFlagUseApl, 20261204u, SignMode::kSplitMix64) == Status::kOk, "oom hnsw init");
            CHECK_TRUE(hns.add_raw(X0.data(), nullptr, N0, 1) == Status::kOk, "oom hnsw base add");
            int32_t oom_hits = 0;

            for (int64_t step = 0; step <= 150; ++step) {
                dot_sph_test::oom_set_fail_after(step);
                Status st = hns.add_raw(X1.data(), nullptr, N1, (step % 2 == 0) ? 1 : 2);
                dot_sph_test::oom_reset();

                if (st == Status::kErrOutOfMem) {
                    ++oom_hits;
                    CHECK_TRUE(hns.ntotal == N0, "[AUD-02] HNSW ntotal must roll back to N0");
                    CHECK_TRUE(hns.enter_node >= 0 && hns.enter_node < N0, "[AUD-02] HNSW enter_node in [0..N0)");
                    for (int32_t u = 0; u < N0; ++u) {
                        const uint8_t d0 = hns.deg0[static_cast<size_t>(u)];
                        CHECK_TRUE(d0 <= hns.M0, "[AUD-02] HNSW deg0 <= M0");
                        const int32_t* row = hns.adj0.data() + static_cast<size_t>(u) * hns.M0;
                        for (uint8_t j = 0; j < d0; ++j) {
                            CHECK_TRUE(row[j] >= 0 && row[j] < N0 && row[j] != u, "[AUD-02] ZERO dangling Layer-0 edges >= N0");
                        }
                        for (const auto& lv : hns.upper_adj[static_cast<size_t>(u)]) {
                            for (int32_t nb : lv) {
                                CHECK_TRUE(nb >= 0 && nb < N0 && nb != u, "[AUD-02] ZERO dangling upper edges >= N0");
                            }
                        }
                    }
                    // Save -> Load must pass 100% (AUD-02 previously returned -3 kErrCorrupt!)
                    CHECK_TRUE(hns.save(p_hns.c_str()) == Status::kOk, "[AUD-02] HNSW save after OOM rollback");
                    HnswIndex reloaded;
                    CHECK_TRUE(reloaded.load(p_hns.c_str()) == Status::kOk && reloaded.ntotal == N0,
                               "[AUD-02] HNSW load after OOM rollback must succeed");
                    std::vector<int64_t> qids(5);
                    std::vector<float> qsc(5);
                    CHECK_TRUE(hns.search_raw(X0.data(), 1, 5, 32, 0, nullptr, 0, 1, qids.data(), qsc.data()) == Status::kOk,
                               "[AUD-02] HNSW search after OOM rollback");
                    for (int64_t id : qids) CHECK_TRUE(id >= 0 && id < N0, "[AUD-02] valid search IDs after OOM rollback");
                } else {
                    // Insertion succeeded past all allocations; reset to N0 for next step if needed
                    CHECK_TRUE(st == Status::kOk && hns.ntotal == N0 + N1, "[AUD-02] HNSW clean success");
                    break;
                }
            }
            CHECK_TRUE(oom_hits >= 10, "[AUD-02] OOM fault injection must trigger >= 10 real rollbacks");
            // Subsequent normal add after OOM recovery must succeed cleanly
            if (hns.ntotal == N0) {
                CHECK_TRUE(hns.add_raw(X1.data(), nullptr, N1, 2) == Status::kOk && hns.ntotal == N0 + N1,
                           "[AUD-02] HNSW subsequent add after OOM recovery");
                CHECK_TRUE(hns.save(p_hns.c_str()) == Status::kOk, "[AUD-02] HNSW final save");
                HnswIndex r2;
                CHECK_TRUE(r2.load(p_hns.c_str()) == Status::kOk && r2.ntotal == N0 + N1, "[AUD-02] HNSW final load");
            }
            std::remove(p_hns.c_str());
        }

        // 5b. IVF OOM rollback on staging flush() (including [C7-P1-1] post-train OOM!) AND trained add_raw()
        {
            const std::string p_ivf = test_tmp_path("oom_ivf.svdbivf");
            IvfIndex ivf;
            CHECK_TRUE(ivf.init(D, 4, Metric::kCosine, kFlagUseApl | kFlagLocalApl) == Status::kOk, "oom ivf init");
            ivf.set_auto_train_threshold_safe(1000);
            CHECK_TRUE(ivf.add_raw(X0.data(), nullptr, N0, 1) == Status::kOk, "oom ivf stage");
            int32_t ivf_oom = 0;
            for (int64_t step = 0; step <= 60; ++step) {
                dot_sph_test::oom_set_fail_after(step);
                Status st = ivf.flush(1);
                dot_sph_test::oom_reset();
                if (st == Status::kErrOutOfMem) {
                    ++ivf_oom;
                    // [C7-P1-1]: if flush() fails even AFTER train_raw_unlocked(), index MUST roll back to !is_trained()!
                    CHECK_TRUE(!ivf.is_trained(), "[C7-P1-1] IVF must roll back is_trained()==false after flush OOM");
                    CHECK_TRUE(ivf.ntotal == 0 && ivf.total_vectors_safe() == N0, "[C7-P1-1] IVF staging preserved on flush OOM");
                } else {
                    CHECK_TRUE(st == Status::kOk && ivf.ntotal == N0 && ivf.is_trained(), "[AUD-09] IVF flush recovered cleanly");
                    break;
                }
            }
            CHECK_TRUE(ivf_oom >= 10, "[C7-P1-1] IVF flush OOM (incl. post-train) must trigger >= 10 rollbacks");

            // [C7-P1-1] Explicit ID-order preservation check: add(X0) -> post-train OOM in flush() -> add(X1) -> search(X0[0]) == ID 0!
            {
                IvfIndex ivf_ord;
                CHECK_TRUE(ivf_ord.init(D, 4, Metric::kCosine, kFlagUseApl | kFlagLocalApl) == Status::kOk, "c7 ivf_ord init");
                ivf_ord.set_auto_train_threshold_safe(1000);
                CHECK_TRUE(ivf_ord.add_raw(X0.data(), nullptr, 64, 1) == Status::kOk, "c7 ivf_ord stage X0");
                int32_t hit_step = -1;
                for (int64_t step = 10; step <= 50; ++step) {
                    dot_sph_test::oom_set_fail_after(step);
                    Status st = ivf_ord.flush(1);
                    dot_sph_test::oom_reset();
                    if (st == Status::kErrOutOfMem) {
                        hit_step = static_cast<int32_t>(step);
                        CHECK_TRUE(!ivf_ord.is_trained() && ivf_ord.ntotal == 0 && ivf_ord.total_vectors_safe() == 64,
                                   "[C7-P1-1] ivf_ord must remain untrained with 64 staged vectors");
                    } else {
                        break;
                    }
                }
                CHECK_TRUE(hit_step >= 10, "[C7-P1-1] ivf_ord triggered late flush OOM");
                if (!ivf_ord.is_trained()) {
                    CHECK_TRUE(ivf_ord.add_raw(X1.data(), nullptr, 32, 1) == Status::kOk, "c7 ivf_ord stage X1");
                    CHECK_TRUE(ivf_ord.flush(1) == Status::kOk, "c7 ivf_ord flush combined");
                    CHECK_TRUE(ivf_ord.ntotal == 96, "[C7-P1-1] ivf_ord ntotal == 96");
                    int64_t top_id = -1;
                    float top_sc = 0.0f;
                    CHECK_TRUE(ivf_ord.search_raw(X0.data(), 1, 1, 4, 0, 0, nullptr, 0, 1, &top_id, &top_sc) == Status::kOk, "c7 search X0[0]");
                    CHECK_TRUE(top_id == 0, "[C7-P1-1] X0[0] MUST remain ID 0 (no silent ID swap with X1!)");
                    CHECK_TRUE(ivf_ord.search_raw(X1.data(), 1, 1, 4, 0, 0, nullptr, 0, 1, &top_id, &top_sc) == Status::kOk, "c7 search X1[0]");
                    CHECK_TRUE(top_id == 64, "[C7-P1-1] X1[0] MUST remain ID 64");
                }
            }

            if (!ivf.is_trained()) {
                CHECK_TRUE(ivf.flush(1) == Status::kOk && ivf.ntotal == N0, "[AUD-09] IVF post-OOM flush");
            }
            // Now test trained add_raw OOM rollback
            for (int64_t step = 0; step <= 25; ++step) {
                dot_sph_test::oom_set_fail_after(step);
                Status st = ivf.add_raw(X1.data(), nullptr, N1, 1);
                dot_sph_test::oom_reset();
                if (st == Status::kErrOutOfMem) {
                    CHECK_TRUE(ivf.ntotal == N0, "[AUD-09] IVF trained add_raw rolled back cleanly");
                    CHECK_TRUE(ivf.save(p_ivf.c_str()) == Status::kOk, "[AUD-09] IVF save after OOM");
                    IvfIndex rl;
                    CHECK_TRUE(rl.load(p_ivf.c_str()) == Status::kOk && rl.ntotal == N0, "[AUD-09] IVF load after OOM");
                } else {
                    CHECK_TRUE(st == Status::kOk && ivf.ntotal == N0 + N1, "[AUD-09] IVF trained add succeeded");
                    break;
                }
            }
            std::remove(p_ivf.c_str());
        }

        // 5c. Flat OOM rollback with MIPS 4x rescale trigger
        {
            FlatIndex flt;
            CHECK_TRUE(flt.init(D, Metric::kMips, kFlagUseApl) == Status::kOk, "oom flat init");
            CHECK_TRUE(flt.add_raw(X0.data(), nullptr, N0, 1) == Status::kOk, "oom flat base");
            const float scale_before = flt.mips_norm_scale;
            std::vector<uint16_t> a4_before(flt.alpha4.data(), flt.alpha4.data() + N0);
            std::vector<float> Xbig = X1;
            for (float& v : Xbig) v *= 100.0f; // triggers 4x MIPS rescale path
            int32_t flt_oom = 0;
            for (int64_t step = 0; step <= 15; ++step) {
                dot_sph_test::oom_set_fail_after(step);
                Status st = flt.add_raw(Xbig.data(), nullptr, N1, 1);
                dot_sph_test::oom_reset();
                if (st == Status::kErrOutOfMem) {
                    ++flt_oom;
                    CHECK_TRUE(flt.ntotal == N0 && flt.mips_norm_scale == scale_before, "[AUD-09] Flat MIPS scale rolled back");
                    CHECK_TRUE(std::memcmp(flt.alpha4.data(), a4_before.data(), static_cast<size_t>(N0) * sizeof(uint16_t)) == 0,
                               "[AUD-09] Flat alpha4 bits untouched after OOM");
                } else {
                    CHECK_TRUE(st == Status::kOk && flt.ntotal == N0 + N1, "[AUD-09] Flat MIPS add succeeded");
                    break;
                }
            }
            CHECK_TRUE(flt_oom >= 2, "[AUD-09] Flat MIPS OOM exercised");
        }
        std::printf("  [PASS] v2.4.0 Engineering Audit Hardening (Runtime SIMD Parity + HWCAP/CPUID Masks, Concurrent Copy Snapshot, Q_D=P_D*D_s Matrix, C99 NaN/Inf, Real OOM Rollback)\n");
    } else {
        std::printf("  [PASS] v2.4.0 Engineering Audit Hardening (Runtime SIMD Parity + HWCAP/CPUID Masks, Concurrent Copy Snapshot, Q_D=P_D*D_s Matrix, C99 NaN/Inf [Sanitizer Mode])\n");
    }
}

static void test_rc3_hardening_regressions() {
    // 1. [RC2-P1-1] Concurrent 15-thread Paley cache race test across ALL 15 canonical `kSupportedPaleyM`!
    {
        std::atomic<bool> start_go{false};
        std::atomic<int32_t> ok_threads{0};
        std::vector<std::thread> workers;
        workers.reserve(15);
        for (int32_t idx = 0; idx < 15; ++idx) {
            workers.emplace_back([&, idx]() {
                while (!start_go.load(std::memory_order_acquire)) {}
                const int32_t m = kSupportedPaleyM[idx];
                const int32_t dim = (m == 1) ? 32 : (m * 32);
                const float* p_first = get_paley2_matrix(m).data();
                for (int it = 0; it < 4; ++it) {
                    PaleyPlan pl;
                    CHECK_TRUE(pl.init(dim, static_cast<uint32_t>(100 + idx), SignMode::kSplitMix64),
                               "[RC2-P1-1] concurrent PaleyPlan::init");
                    if (m > 1) {
                        CHECK_TRUE(pl.hm_ptrs[0] == p_first, "[RC2-P1-1] stable Paley matrix pointer");
                    }
                    std::vector<float> x(static_cast<size_t>(dim), 0.0f);
                    std::vector<float> y(static_cast<size_t>(dim), 0.0f);
                    std::vector<float> rec(static_cast<size_t>(dim), 0.0f);
                    std::vector<float> sc(static_cast<size_t>(dim), 0.0f);
                    x[static_cast<size_t>(idx % dim)] = 1.0f;
                    x[static_cast<size_t>((idx * 7 + 3) % dim)] = -0.5f;
                    pl.transform_one_with_scratch(x.data(), y.data(), sc.data());
                    pl.inverse_one_with_scratch(y.data(), rec.data(), sc.data());
                    for (int32_t j = 0; j < dim; ++j) {
                        CHECK_TRUE(std::fabs(rec[static_cast<size_t>(j)] - x[static_cast<size_t>(j)]) < 1e-4f,
                                   "[RC2-P1-1] concurrent Paley exact inverse");
                    }
                }
                ok_threads.fetch_add(1, std::memory_order_relaxed);
            });
        }
        start_go.store(true, std::memory_order_release);
        for (auto& w : workers) w.join();
        CHECK_TRUE(ok_threads.load() == 15, "[RC2-P1-1] all 15 Paley threads succeeded race-free");
    }

    // 2. [RC2-P2-3] Strong error safety: failed load()/view_mmap() on corrupt valid-CRC files preserves live index!
    {
        const int32_t D = 64, N = 32;
        uint64_t rng = 0x5C3001ULL;
        std::vector<float> X(static_cast<size_t>(N) * D);
        for (float& v : X) v = rand_normal_approx(rng);

        FlatIndex flt;
        CHECK_TRUE(flt.init(D, Metric::kCosine, kFlagUseApl) == Status::kOk && flt.add_raw(X.data(), nullptr, N, 1) == Status::kOk, "rc3 flt");
        IvfIndex ivf;
        CHECK_TRUE(ivf.init(D, 4, Metric::kCosine, kFlagUseApl | kFlagLocalApl) == Status::kOk &&
                   ivf.train_raw(X.data(), N, 4, 1) == Status::kOk &&
                   ivf.add_raw(X.data(), nullptr, N, 1) == Status::kOk, "rc3 ivf");
        HnswIndex hns;
        CHECK_TRUE(hns.init(D, 8, 32, Metric::kCosine, kFlagUseApl) == Status::kOk &&
                   hns.add_raw(X.data(), nullptr, N, 1) == Status::kOk, "rc3 hns");

        auto write_bad_hdr = [](const std::string& p, const char magic[8], int32_t param5_bad) {
            Svdb3Header hdr{};
            std::memcpy(hdr.magic, magic, 8);
            hdr.raw_dim = 64;
            hdr.eff_dim = 64;
            hdr.ntotal  = 4;
            hdr.flags   = kFlagUseApl;
            hdr.param1  = 8;
            hdr.param2  = 16;
            hdr.param3  = 32;
            hdr.param4  = 0;
            hdr.param5  = param5_bad; // e.g., 17 (> kMaxHnswLevel=16) or missing sections!
            hdr.mips_norm_scale = 1.0f;
            Svdb3Writer w;
            CHECK_TRUE(w.write_atomic(p.c_str(), hdr) == Status::kOk, "write valid-CRC corrupt file");
        };

        const std::string p_bad_f = test_tmp_path("rc3_bad_flt.svdb3");
        const std::string p_bad_i = test_tmp_path("rc3_bad_ivf.svdb3");
        const std::string p_bad_h = test_tmp_path("rc3_bad_hns.svdb3");
        write_bad_hdr(p_bad_f, "SVDB3FLT", 0);
        write_bad_hdr(p_bad_i, "SVDB3IVF", 0);
        write_bad_hdr(p_bad_h, "SVDB3HNS", 33); // also verifies kLoadMaxHnswLevel == 32 cap!

        CHECK_TRUE(flt.load(p_bad_f.c_str()) == Status::kErrCorrupt &&
                   flt.view_mmap(p_bad_f.c_str(), true) == Status::kErrCorrupt, "[RC2-P2-3] corrupt Flat rejected");
        CHECK_TRUE(ivf.load(p_bad_i.c_str()) == Status::kErrCorrupt &&
                   ivf.view_mmap(p_bad_i.c_str(), true) == Status::kErrCorrupt, "[RC2-P2-3] corrupt IVF rejected");
        CHECK_TRUE(hns.load(p_bad_h.c_str()) == Status::kErrCorrupt &&
                   hns.view_mmap(p_bad_h.c_str(), true) == Status::kErrCorrupt, "[RC2-P2-3] corrupt HNSW (lvl=33) rejected");

        // All three live indices MUST remain completely intact and searchable!
        int64_t oid = -1;
        float osc = 0.0f;
        CHECK_TRUE(flt.ntotal == N && flt.search_raw(X.data(), 1, 1, 0, 0, nullptr, 0, 1, &oid, &osc) == Status::kOk && oid == 0,
                   "[RC2-P2-3] live FlatIndex preserved after failed load/mmap");
        CHECK_TRUE(ivf.ntotal == N && ivf.search_raw(X.data(), 1, 1, 4, 0, 0, nullptr, 0, 1, &oid, &osc) == Status::kOk && oid == 0,
                   "[RC2-P2-3] live IvfIndex preserved after failed load/mmap");
        CHECK_TRUE(hns.ntotal == N && hns.search_raw(X.data(), 1, 1, 32, 0, nullptr, 0, 1, &oid, &osc) == Status::kOk && oid == 0,
                   "[RC2-P2-3] live HnswIndex preserved after failed load/mmap");
        std::remove(p_bad_f.c_str());
        std::remove(p_bad_i.c_str());
        std::remove(p_bad_h.c_str());

        // 3. [RC2-P2-5] HNSW view_mmap binds kSecPinned0 zero-copy AND preserves it across view_mmap -> save -> load!
        const std::string p_h1 = test_tmp_path("rc3_hns_pin1.svdb3");
        const std::string p_h2 = test_tmp_path("rc3_hns_pin2.svdb3");
        CHECK_TRUE(hns.save(p_h1.c_str()) == Status::kOk, "rc3 hns save p1");
        HnswIndex h_mm;
        CHECK_TRUE(h_mm.view_mmap(p_h1.c_str(), true) == Status::kOk, "rc3 hns mmap p1");
        CHECK_TRUE(h_mm.pinned0.is_view() && h_mm.pinned0.size() == static_cast<size_t>(N),
                   "[RC2-P2-5] HNSW view_mmap binds pinned0 zero-copy");
        CHECK_TRUE(h_mm.save(p_h2.c_str()) == Status::kOk, "[RC2-P2-5] HNSW mmap-view save p2");
        Svdb3Reader rd2;
        CHECK_TRUE(rd2.open(p_h2.c_str(), "SVDB3HNS", true) == Status::kOk &&
                   rd2.find_section(kSecPinned0) != nullptr,
                   "[RC2-P2-5] HNSW mmap->save preserves kSecPinned0 section");
        std::vector<uint8_t> pin_p2;
        CHECK_TRUE(rd2.load_vec(kSecPinned0, pin_p2, true, static_cast<size_t>(N)) == Status::kOk &&
                   std::memcmp(pin_p2.data(), hns.pinned0.data(), static_cast<size_t>(N)) == 0,
                   "[RC2-P2-5] kSecPinned0 bytes bit-identical across mmap round-trip");
        (void)h_mm.init(32, 4, 16);
        rd2.mmap_region->close();
        std::remove(p_h1.c_str());
        std::remove(p_h2.c_str());

        // 4. [RC2-P2-7] C99 dot_sph_flat_raw_buffers MUST reject mutable RAM index and allow immutable mmap only!
        const std::string p_fm = test_tmp_path("rc3_flt_rawbuf.svdb3");
        dot_sph_flat_t hf_mut = nullptr, hf_mm = nullptr;
        CHECK_TRUE(dot_sph_flat_create(D, DOT_SPH_METRIC_COSINE, DOT_SPH_FLAG_USE_APL, 42u, DOT_SPH_SIGN_SPLITMIX64, &hf_mut) == DOT_SPH_OK, "rawbuf create");
        CHECK_TRUE(dot_sph_flat_add(hf_mut, X.data(), nullptr, N, 1) == DOT_SPH_OK, "rawbuf add");
        const uint8_t* p4 = nullptr;
        const uint16_t* a4 = nullptr;
        CHECK_TRUE(dot_sph_flat_raw_buffers(hf_mut, &p4, &a4, nullptr, nullptr, nullptr) == DOT_SPH_ERR_INVALID_ARG &&
                   p4 == nullptr && a4 == nullptr,
                   "[RC2-P2-7] dot_sph_flat_raw_buffers MUST reject mutable RAM index!");
        CHECK_TRUE(dot_sph_flat_save(hf_mut, p_fm.c_str()) == DOT_SPH_OK, "rawbuf save");
        CHECK_TRUE(dot_sph_flat_view_mmap(p_fm.c_str(), 1, &hf_mm) == DOT_SPH_OK, "rawbuf mmap");
        CHECK_TRUE(dot_sph_flat_raw_buffers(hf_mm, &p4, &a4, nullptr, nullptr, nullptr) == DOT_SPH_OK &&
                   p4 != nullptr && a4 != nullptr,
                   "[RC2-P2-7] dot_sph_flat_raw_buffers succeeds zero-copy on immutable mmap index");
        dot_sph_flat_destroy(hf_mm);
        dot_sph_flat_destroy(hf_mut);
        std::remove(p_fm.c_str());

        // 5. [RC3-P1] Concurrent load() + add_raw() + search_raw() TSan linearizability check + DualStore COW resize!
        {
            const uint8_t src_bytes[4] = {11u, 22u, 33u, 44u};
            DualStore<uint8_t> ds;
            ds.bind_view(src_bytes, 4);
            CHECK_TRUE(ds.is_view() && ds.size() == 4, "DualStore view bind");
            ds.resize(6, 99u);
            CHECK_TRUE(!ds.is_view() && ds.size() == 6 &&
                       ds[0] == 11u && ds[1] == 22u && ds[2] == 33u && ds[3] == 44u &&
                       ds[4] == 99u && ds[5] == 99u,
                       "[RC3-P3] DualStore::resize on view must preserve existing bytes (COW)");

            const std::string p_conc = test_tmp_path("rc4_conc_hns.svdb3");
            CHECK_TRUE(hns.save(p_conc.c_str()) == Status::kOk, "rc4 conc save");
            HnswIndex h_conc;
            CHECK_TRUE(h_conc.load(p_conc.c_str()) == Status::kOk, "rc4 conc init load");
            std::atomic<int32_t> conc_ready{0};
            std::atomic<bool> stop_conc{false};
            std::thread loader([&]() {
                conc_ready.fetch_add(1, std::memory_order_release);
                while (conc_ready.load(std::memory_order_acquire) < 3) { std::this_thread::yield(); }
                for (int it = 0; it < 20; ++it) {
                    CHECK_TRUE(h_conc.load(p_conc.c_str()) == Status::kOk, "[RC3-P1] concurrent load ok");
                }
                stop_conc.store(true, std::memory_order_release);
            });
            std::thread adder([&]() {
                conc_ready.fetch_add(1, std::memory_order_release);
                while (conc_ready.load(std::memory_order_acquire) < 3) { std::this_thread::yield(); }
                while (!stop_conc.load(std::memory_order_acquire)) {
                    CHECK_TRUE(h_conc.add_raw(X.data(), nullptr, 4, 1) == Status::kOk, "[RC3-P1] concurrent add ok");
                }
            });
            std::thread reader([&]() {
                conc_ready.fetch_add(1, std::memory_order_release);
                while (conc_ready.load(std::memory_order_acquire) < 3) { std::this_thread::yield(); }
                int64_t r_id = -1;
                float r_sc = 0.0f;
                while (!stop_conc.load(std::memory_order_acquire)) {
                    CHECK_TRUE(h_conc.search_raw(X.data(), 1, 1, 16, 0, nullptr, 0, 1, &r_id, &r_sc) == Status::kOk,
                               "[RC3-P1] concurrent search ok");
                }
            });
            loader.join();
            adder.join();
            reader.join();
            CHECK_TRUE(h_conc.ntotal >= N && ((h_conc.ntotal - N) % 4 == 0),
                       "[RC3-P1] post-concurrency ntotal linearizable");
            std::remove(p_conc.c_str());
        }
    }

    std::printf("  [PASS] RC3/RC4 Hardening (15-Thread Paley call_once TSan, Linearizable load+add, HNSW mmap kSecPinned0, DualStore COW, RawBuf ReadOnly Gate)\n");
}
#endif

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== DOT Spherical VecDB C++17 Core & Sanitizer Gate (%s) ===\n", active_backend_name());
    test_paley_256_and_non_mult32();
    test_simd_bit_exact_parity();
    test_bitset_and_nested_pool();
    test_codec_e8_and_mips_extreme_scales();
    test_svdb3_mmap_crc_and_oom_guard();
#if defined(SPH_TEST_STAGE2)
    test_flat_engine_complete();
    test_ivf_engine_complete();
    test_hnsw_engine_and_prop2b_reachability();
    test_16_thread_concurrent_rw_torture();
    test_redteam_audit_regressions();
    test_deep_boundary_and_edge_effects();
    test_neon_deep_audit_regressions();
    test_c7_rerank_boundary_and_metadata_abi();
    test_v231_orth_e8_tight_clusters();
    test_v240_engineering_audit_hardening();
    test_rc3_hardening_regressions();
    std::printf("=== ALL STAGE 1 + STAGE 2 C++17 ENGINE & CONCURRENCY GATES PASSED 100%% ===\n");
#else
    std::printf("=== ALL STAGE 1 C++17 GATES PASSED 100%% ===\n");
#endif
    std::fflush(stdout);
    return 0;
}
