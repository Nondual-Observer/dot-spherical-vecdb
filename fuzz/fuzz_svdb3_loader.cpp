// fuzz/fuzz_svdb3_loader.cpp
// =============================================================================
// Coverage-Guided libFuzzer Harness for DOT Spherical VecDB (`SVDB3` Containers)
//
// Targets:
//   - FlatIndex::load / FlatIndex::view_mmap
//   - IvfIndex::load  / IvfIndex::view_mmap
//   - HnswIndex::load / HnswIndex::view_mmap
//
// Byte 0 selects target & mode:
//   - bits [0..2]: target index type (Flat / IVF / HNSW) & load vs mmap
//   - bit  3     : if set and payload >= 16 bytes, re-computes valid 64-bit FNV-1a
//                  trailer so libFuzzer penetrates past checksum validation into
//                  every section table, dimension, CSR, and graph bounds check!
//
// Build & run (Clang):
//   make fuzz
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================

#include "dot_sph/flat_index.hpp"
#include "dot_sph/hnsw_index.hpp"
#include "dot_sph/ivf_index.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
  #include <process.h>
#else
  #include <unistd.h>
#endif

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (!data || size < 2 || size > (1u << 20)) return 0;

    const uint8_t mode = data[0];
    const uint8_t* payload = data + 1;
    const size_t payload_sz = size - 1;

    std::vector<uint8_t> buf(payload, payload + payload_sz);
    // Bit 3: forge valid 64-bit FNV-1a trailer to exercise post-checksum structural parsers
    if ((mode & 8u) != 0u && buf.size() >= sizeof(uint64_t) + 8u) {
        const size_t body_sz = buf.size() - sizeof(uint64_t);
        uint64_t h = dot_sph::fnv1a_update(dot_sph::kFnv1aOffsetBasis, buf.data(), body_sz);
        std::memcpy(buf.data() + body_sz, &h, sizeof(h));
    }

    const char* env_tmp = std::getenv("TMPDIR");
#if defined(_WIN32)
    if (!env_tmp || !*env_tmp) env_tmp = std::getenv("TEMP");
    const std::string base_dir = (env_tmp && *env_tmp) ? std::string(env_tmp) : std::string(".");
    const std::string tmp_path = base_dir + "\\dot_sph_fuzz_" + std::to_string(static_cast<uint64_t>(::_getpid())) + ".svdb3";
    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) return 0;
#else
    const std::string base_dir = (env_tmp && *env_tmp) ? std::string(env_tmp) : std::string(P_tmpdir);
    std::string tmpl = base_dir + "/dot_sph_fuzz_XXXXXX";
    std::vector<char> path_buf(tmpl.begin(), tmpl.end());
    path_buf.push_back('\0');
    int fd = ::mkstemp(path_buf.data());
    if (fd < 0) return 0;
    const std::string tmp_path(path_buf.data());
    FILE* fp = ::fdopen(fd, "wb");
    if (!fp) {
        ::close(fd);
        std::remove(tmp_path.c_str());
        return 0;
    }
#endif
    const size_t written = std::fwrite(buf.data(), 1, buf.size(), fp);
    std::fclose(fp);
    if (written != buf.size()) {
        std::remove(tmp_path.c_str());
        return 0;
    }

    const uint8_t target = mode & 7u;
    int64_t out_ids[4] = {-1, -1, -1, -1};
    float out_sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto make_query = [](int32_t raw_dim) -> std::vector<float> {
        std::vector<float> q(static_cast<size_t>(raw_dim), 0.25f);
        q[0] = 1.0f;
        return q;
    };
    switch (target) {
        case 0: {
            dot_sph::FlatIndex idx;
            if (idx.load(tmp_path.c_str()) == dot_sph::Status::kOk &&
                idx.plan.raw_dim > 0 && idx.plan.raw_dim <= 4096) {
                auto q = make_query(idx.plan.raw_dim);
                (void)idx.search_raw(q.data(), 1, 4, 8, 4, nullptr, 0, 1, out_ids, out_sc);
            }
            break;
        }
        case 1: {
            dot_sph::FlatIndex idx;
            if (idx.view_mmap(tmp_path.c_str(), true) == dot_sph::Status::kOk &&
                idx.plan.raw_dim > 0 && idx.plan.raw_dim <= 4096) {
                auto q = make_query(idx.plan.raw_dim);
                (void)idx.search_raw(q.data(), 1, 4, 8, 4, nullptr, 0, 1, out_ids, out_sc);
            }
            break;
        }
        case 2: {
            dot_sph::IvfIndex idx;
            if (idx.load(tmp_path.c_str()) == dot_sph::Status::kOk &&
                idx.plan.raw_dim > 0 && idx.plan.raw_dim <= 4096) {
                auto q = make_query(idx.plan.raw_dim);
                (void)idx.search_raw(q.data(), 1, 4, 4, 0, 4, nullptr, 0, 1, out_ids, out_sc);
            }
            break;
        }
        case 3: {
            dot_sph::IvfIndex idx;
            if (idx.view_mmap(tmp_path.c_str(), true) == dot_sph::Status::kOk &&
                idx.plan.raw_dim > 0 && idx.plan.raw_dim <= 4096) {
                auto q = make_query(idx.plan.raw_dim);
                (void)idx.search_raw(q.data(), 1, 4, 4, 0, 4, nullptr, 0, 1, out_ids, out_sc);
            }
            break;
        }
        case 4: {
            dot_sph::HnswIndex idx;
            if (idx.load(tmp_path.c_str()) == dot_sph::Status::kOk &&
                idx.plan.raw_dim > 0 && idx.plan.raw_dim <= 4096) {
                auto q = make_query(idx.plan.raw_dim);
                (void)idx.search_raw(q.data(), 1, 4, 16, 4, nullptr, 0, 1, out_ids, out_sc);
                (void)idx.count_reachable_layer0();
            }
            break;
        }
        default: {
            dot_sph::HnswIndex idx;
            if (idx.view_mmap(tmp_path.c_str(), true) == dot_sph::Status::kOk &&
                idx.plan.raw_dim > 0 && idx.plan.raw_dim <= 4096) {
                auto q = make_query(idx.plan.raw_dim);
                (void)idx.search_raw(q.data(), 1, 4, 16, 4, nullptr, 0, 1, out_ids, out_sc);
                (void)idx.count_reachable_layer0();
            }
            break;
        }
    }

    std::remove(tmp_path.c_str());
    return 0;
}
