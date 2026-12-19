// include/dot_sph/io_mmap.hpp
// =============================================================================
// 64-Byte Aligned Binary Container (`SVDB3`) with:
//   1. Pre-allocation header & section bounds validation against forged/malformed files
//      (rejects bogus counts exceeding file size; genuine multi-GB files still require RAM on load).
//   2. End-to-end 64-bit FNV-1a checksum (detects accidental corruption/truncation;
//      not a cryptographic MAC against untrusted tampering).
//   3. Symlink-safe atomic publication: O_CREAT|O_EXCL|O_NOFOLLOW on POSIX
//      (CREATE_NEW | FILE_FLAG_OPEN_REPARSE_POINT on Win32) + OS CSPRNG temp suffix
//      + fflush + fsync/_commit + atomic rename + POSIX parent-directory fsync.
//   4. Zero-copy Read-Only `mmap` View (`MmapRegion` + `DualStore<T>::bind_view`).
//      NOTE: Backing file must not be truncated by an external process while mapped
//      (external truncation of a mapped file triggers OS SIGBUS on POSIX).
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#pragma once

#include "core.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <io.h>
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

namespace dot_sph {

inline constexpr uint32_t kSvdb3FormatVersion = 3u;
inline constexpr uint32_t kSvdb3EndianMarker  = 0x01020304u;
inline constexpr uint64_t kFnv1aOffsetBasis   = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1aPrime         = 1099511628211ULL;

enum SectionTag : uint32_t {
    kSecSignFlip     = 1,
    kSecSeamSigns    = 2,
    kSecMuPole       = 3,
    kSecPacked4      = 4,
    kSecAlpha4       = 5,
    kSecBetaApl      = 6,
    kSecPacked1      = 7,
    kSecAlpha1       = 8,
    kSecE8Codes      = 9,
    kSecE8Alpha      = 10,
    kSecFp16Raw      = 11,
    kSecExtIds       = 12,
    kSecDeletedBits  = 13,
    // IVF specific
    kSecCentroids    = 20,
    kSecListOffsets  = 21,
    kSecListIds      = 22,
    // HNSW specific
    kSecNodeLevels   = 30,
    kSecDeg0         = 31,
    kSecAdj0         = 32,
    kSecUpperOffsets = 33,
    kSecUpperFlat    = 34,
    kSecPinned0      = 35,
    kSecPlanSeed     = 36,
};

struct Svdb3Header {
    char     magic[8];          // "SVDB3FLT", "SVDB3IVF", "SVDB3HNS"
    uint32_t version;           // 3
    uint32_t endian;            // 0x01020304
    int32_t  raw_dim;           // user dimension (>= 1)
    int32_t  eff_dim;           // 32-aligned Paley-II dimension
    int32_t  ntotal;            // >= 0
    uint32_t flags;             // IndexFlags bitmask
    int32_t  param1;            // IVF: nlist | HNSW: M
    int32_t  param2;            // IVF: seed  | HNSW: M0
    int32_t  param3;            // HNSW: ef_construction
    int32_t  param4;            // HNSW: enter_node | Flat/IVF: seed
    int32_t  param5;            // HNSW: max_level
    uint32_t n_sections;        // <= 64
    float    mips_norm_scale;   // global dynamic MIPS scale
    uint32_t sign_mode;         // SignMode
};
static_assert(sizeof(Svdb3Header) == 64, "Svdb3Header must be exactly 64 bytes");

struct Svdb3Section {
    uint32_t tag;
    uint32_t elem_bytes;
    uint64_t offset;      // 64-byte aligned file offset
    uint64_t byte_len;    // exact payload bytes (= elem_count * elem_bytes)
    uint64_t elem_count;
};
static_assert(sizeof(Svdb3Section) == 32, "Svdb3Section must be exactly 32 bytes");

inline uint64_t fnv1a_update(uint64_t hash, const void* data, size_t len) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        hash ^= static_cast<uint64_t>(p[i]);
        hash *= kFnv1aPrime;
    }
    return hash;
}

inline uint64_t align_up_64(uint64_t x) noexcept {
    return (x + 63ULL) & ~63ULL;
}

// Cross-platform read-only `mmap` RAII region
class MmapRegion {
public:
    MmapRegion() = default;
    MmapRegion(const MmapRegion&) = delete;
    MmapRegion& operator=(const MmapRegion&) = delete;

    ~MmapRegion() { close(); }

    Status open_readonly(const char* path) {
        close();
        if (!path || path[0] == '\0') return Status::kErrInvalidArg;
#if defined(_WIN32)
        HANDLE hf = ::CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) return Status::kErrIo;
        LARGE_INTEGER fsz;
        if (!::GetFileSizeEx(hf, &fsz) || fsz.QuadPart < 72) {
            ::CloseHandle(hf);
            return Status::kErrCorrupt;
        }
        HANDLE hmap = ::CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hmap) {
            ::CloseHandle(hf);
            return Status::kErrIo;
        }
        void* view = ::MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
        ::CloseHandle(hmap);
        ::CloseHandle(hf);
        if (!view) return Status::kErrIo;
        data_ = static_cast<const uint8_t*>(view);
        size_ = static_cast<size_t>(fsz.QuadPart);
        return Status::kOk;
#else
#ifdef O_CLOEXEC
        int fd = ::open(path, O_RDONLY | O_CLOEXEC);
#else
        int fd = ::open(path, O_RDONLY);
#endif
        if (fd < 0) return Status::kErrIo;
        struct stat st;
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 72) {
            ::close(fd);
            return Status::kErrCorrupt;
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) return Status::kErrIo;
        data_ = static_cast<const uint8_t*>(ptr);
        size_ = sz;
        return Status::kOk;
#endif
    }

    void close() noexcept {
        if (data_ != nullptr) {
#if defined(_WIN32)
            ::UnmapViewOfFile(data_);
#else
            ::munmap(const_cast<uint8_t*>(data_), size_);
#endif
            data_ = nullptr;
            size_ = 0;
        }
    }

    const uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

// Durable atomic writer for `SVDB3` container files
class Svdb3Writer {
public:
    struct PendingSec {
        uint32_t tag;
        uint32_t elem_bytes;
        const void* ptr;
        uint64_t elem_count;
    };

    void add_section(uint32_t tag, const void* ptr, uint32_t elem_bytes, uint64_t elem_count) {
        if (elem_count == 0 || ptr == nullptr) return;
        secs_.push_back(PendingSec{tag, elem_bytes, ptr, elem_count});
    }

    template <typename T>
    void add_store(uint32_t tag, const DualStore<T>& st) {
        if (!st.empty()) add_section(tag, st.data(), static_cast<uint32_t>(sizeof(T)), st.size());
    }

    template <typename T>
    void add_vec(uint32_t tag, const std::vector<T>& v) {
        if (!v.empty()) add_section(tag, v.data(), static_cast<uint32_t>(sizeof(T)), v.size());
    }

    Status write_atomic(const char* final_path, Svdb3Header hdr) const {
        if (!final_path || final_path[0] == '\0') return Status::kErrInvalidArg;
        if (secs_.size() > 64) return Status::kErrInvalidArg;

        hdr.version = kSvdb3FormatVersion;
        hdr.endian  = kSvdb3EndianMarker;
        hdr.n_sections = static_cast<uint32_t>(secs_.size());

        std::vector<Svdb3Section> table(secs_.size());
        uint64_t cur_off = align_up_64(sizeof(Svdb3Header) + secs_.size() * sizeof(Svdb3Section));
        for (size_t i = 0; i < secs_.size(); ++i) {
            const uint64_t blen = secs_[i].elem_count * static_cast<uint64_t>(secs_[i].elem_bytes);
            table[i] = Svdb3Section{secs_[i].tag, secs_[i].elem_bytes, cur_off, blen, secs_[i].elem_count};
            cur_off = align_up_64(cur_off + blen);
        }

        auto next_random_u64 = [&](uint64_t pid_v, uint64_t seq_v) noexcept -> uint64_t {
            uint64_t r = 0;
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
            ::arc4random_buf(&r, sizeof(r));
            return r;
#elif defined(__linux__)
            int ufd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
            if (ufd >= 0) {
                const ssize_t nr = ::read(ufd, &r, sizeof(r));
                ::close(ufd);
                if (nr == static_cast<ssize_t>(sizeof(r))) return r;
            }
#endif
            const uint64_t clk = static_cast<uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            return splitmix64(
                clk ^ (pid_v << 17) ^ (seq_v * 0x9E3779B97F4A7C15ULL) ^
                reinterpret_cast<uintptr_t>(&r));
        };

        static std::atomic<uint64_t> tmp_seq{0};
#if defined(_WIN32)
        const uint64_t pid = static_cast<uint64_t>(::GetCurrentProcessId());
#else
        const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
        std::string tmp_path;
        std::FILE* fp = nullptr;
        for (int attempt = 0; attempt < 32; ++attempt) {
            const uint64_t seq = tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
            const uint64_t entropy = next_random_u64(pid, seq);
            char hex_buf[17];
            std::snprintf(hex_buf, sizeof(hex_buf), "%016llx",
                          static_cast<unsigned long long>(entropy));
            std::string cand = std::string(final_path) + ".tmp." + std::to_string(pid) + "." + hex_buf;
#if defined(_WIN32)
            // FILE_FLAG_OPEN_REPARSE_POINT + CREATE_NEW prevents following dangling symlinks/junctions.
            HANDLE hFile = ::CreateFileA(
                cand.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (hFile == INVALID_HANDLE_VALUE) {
                const DWORD err = ::GetLastError();
                if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS || err == ERROR_ACCESS_DENIED) {
                    continue;
                }
                return Status::kErrIo;
            }
            int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(hFile), 0);
            if (fd < 0) {
                ::CloseHandle(hFile);
                ::DeleteFileA(cand.c_str());
                return Status::kErrIo;
            }
            fp = ::_fdopen(fd, "wb");
            if (!fp) {
                ::_close(fd);
                ::DeleteFileA(cand.c_str());
                return Status::kErrIo;
            }
#else
            int open_flags = O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW;
  #if defined(O_CLOEXEC)
            open_flags |= O_CLOEXEC;
  #endif
            int fd = ::open(cand.c_str(), open_flags, 0600);
            if (fd < 0) {
                // Retry on both existing file (EEXIST) and pre-planted symlink collision (ELOOP).
                if (errno == EEXIST || errno == ELOOP) continue;
                return Status::kErrIo;
            }
            fp = ::fdopen(fd, "wb");
            if (!fp) {
                ::close(fd);
                ::unlink(cand.c_str());
                return Status::kErrIo;
            }
#endif
            tmp_path = std::move(cand);
            break;
        }
        if (!fp) return Status::kErrIo;

        uint64_t hash = kFnv1aOffsetBasis;
        uint64_t written = 0;
        const uint8_t zeros[64] = {0};

        auto write_chunk = [&](const void* p, size_t n) -> bool {
            if (n == 0) return true;
            // Chunk writes to 64 MiB to avoid macOS/BSD INT_MAX (>= 2 GiB) single-fwrite EINVAL/short-write
            constexpr size_t kWriteChunk = static_cast<size_t>(1ULL << 26);
            const uint8_t* ptr = static_cast<const uint8_t*>(p);
            size_t rem = n;
            while (rem > 0) {
                const size_t step = (rem < kWriteChunk) ? rem : kWriteChunk;
                if (std::fwrite(ptr, 1, step, fp) != step) return false;
                ptr += step;
                rem -= step;
            }
            hash = fnv1a_update(hash, p, n);
            written += static_cast<uint64_t>(n);
            return true;
        };

        auto pad_to = [&](uint64_t target_off) -> bool {
            while (written < target_off) {
                size_t step = static_cast<size_t>(std::min<uint64_t>(64ULL, target_off - written));
                if (!write_chunk(zeros, step)) return false;
            }
            return true;
        };

        bool ok = write_chunk(&hdr, sizeof(hdr));
        if (ok && !table.empty()) {
            ok = write_chunk(table.data(), table.size() * sizeof(Svdb3Section));
        }
        for (size_t i = 0; ok && i < secs_.size(); ++i) {
            ok = pad_to(table[i].offset)
              && write_chunk(secs_[i].ptr, static_cast<size_t>(table[i].byte_len));
        }
        if (ok) ok = pad_to(cur_off);
        if (ok) ok = (std::fwrite(&hash, sizeof(hash), 1, fp) == 1);

        if (ok && std::fflush(fp) != 0) ok = false;
        if (ok) {
#if defined(_WIN32)
            if (::_commit(::_fileno(fp)) != 0) ok = false;
#else
            if (::fsync(::fileno(fp)) != 0) ok = false;
#endif
        }
        if (std::fclose(fp) != 0) ok = false;

        if (!ok) {
            std::remove(tmp_path.c_str());
            return Status::kErrIo;
        }
#if defined(_WIN32)
        if (!::MoveFileExA(tmp_path.c_str(), final_path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            std::remove(tmp_path.c_str());
            return Status::kErrIo;
        }
#else
        if (std::rename(tmp_path.c_str(), final_path) != 0) {
            std::remove(tmp_path.c_str());
            return Status::kErrIo;
        }
        // Durable directory entry commit: fsync parent directory after atomic rename.
        // Note: rename has already published the file; returning kErrIo on genuine EIO/ENOSPC
        // reports that directory metadata durability could not be confirmed.
        {
            std::string pstr(final_path);
            const size_t slash = pstr.find_last_of('/');
            const std::string dir = (slash == std::string::npos) ? std::string(".")
                                  : (slash == 0 ? std::string("/") : pstr.substr(0, slash));
            int dflags = O_RDONLY;
  #if defined(O_DIRECTORY)
            dflags |= O_DIRECTORY;
  #endif
  #if defined(O_CLOEXEC)
            dflags |= O_CLOEXEC;
  #endif
            int dfd = ::open(dir.c_str(), dflags);
            if (dfd >= 0) {
                const int rc = ::fsync(dfd);
                const int derr = errno;
                ::close(dfd);
                if (rc != 0 && derr != EINVAL && derr != EROFS && derr != EBADF
  #if defined(EOPNOTSUPP)
                    && derr != EOPNOTSUPP
  #endif
                ) {
                    return Status::kErrIo;
                }
            } else {
                const int oerr = errno;
                if (oerr != EACCES && oerr != ENOENT && oerr != ENOTDIR
  #if defined(ENOSYS)
                    && oerr != ENOSYS
  #endif
  #if defined(EOPNOTSUPP)
                    && oerr != EOPNOTSUPP
  #endif
                ) {
                    return Status::kErrIo;
                }
            }
        }
#endif
        return Status::kOk;
    }

private:
    std::vector<PendingSec> secs_;
};

// Verified reader & zero-copy `mmap` binder for `SVDB3` files
class Svdb3Reader {
public:
    Svdb3Header header{};
    std::vector<Svdb3Section> sections;
    std::shared_ptr<MmapRegion> mmap_region;

    Status open(const char* path, const char expected_magic[8], bool verify_crc = true) {
        if (!path || !expected_magic) return Status::kErrInvalidArg;
        auto reg = std::make_shared<MmapRegion>();
        Status st = reg->open_readonly(path);
        if (st != Status::kOk) return st;

        const uint8_t* base = reg->data();
        const uint64_t fsz  = static_cast<uint64_t>(reg->size());
        if (fsz < sizeof(Svdb3Header) + sizeof(uint64_t)) return Status::kErrCorrupt;

        std::memcpy(&header, base, sizeof(Svdb3Header));
        if (std::memcmp(header.magic, expected_magic, 8) != 0 ||
            header.version != kSvdb3FormatVersion ||
            header.endian != kSvdb3EndianMarker ||
            header.raw_dim <= 0 || header.raw_dim > kMaxSupportedDim ||
            header.eff_dim < header.raw_dim || header.eff_dim > kMaxSupportedDim ||
            (header.eff_dim % 32) != 0 || header.ntotal < 0 ||
            header.n_sections > 64) {
            return Status::kErrCorrupt;
        }

        const uint64_t payload_end = fsz - sizeof(uint64_t);
        const uint64_t tbl_end = sizeof(Svdb3Header) + static_cast<uint64_t>(header.n_sections) * sizeof(Svdb3Section);
        if (tbl_end > payload_end) return Status::kErrCorrupt;

        sections.resize(header.n_sections);
        if (header.n_sections > 0) {
            std::memcpy(sections.data(), base + sizeof(Svdb3Header), header.n_sections * sizeof(Svdb3Section));
        }

        // Strict pre-allocation bounds, uniqueness & alignment validation (eliminates OOM/DoS!)
        uint64_t prev_end = tbl_end;
        for (size_t i = 0; i < sections.size(); ++i) {
            const auto& s = sections[i];
            if (s.elem_bytes == 0 || (s.offset & 63ULL) != 0ULL) return Status::kErrCorrupt;
            if (s.offset < prev_end || s.offset > payload_end) return Status::kErrCorrupt;
            if (s.elem_count > (payload_end - s.offset) / s.elem_bytes) return Status::kErrCorrupt;
            if (s.byte_len != s.elem_count * static_cast<uint64_t>(s.elem_bytes)) return Status::kErrCorrupt;
            for (size_t j = 0; j < i; ++j) {
                if (sections[j].tag == s.tag) return Status::kErrCorrupt; // duplicate section tag!
            }
            prev_end = s.offset + s.byte_len;
        }
        if ((payload_end & 63ULL) != 0ULL) return Status::kErrCorrupt;

        if (verify_crc) {
            uint64_t expected_crc = fnv1a_update(kFnv1aOffsetBasis, base, static_cast<size_t>(payload_end));
            uint64_t stored_crc = 0;
            std::memcpy(&stored_crc, base + payload_end, sizeof(uint64_t));
            if (stored_crc != expected_crc) return Status::kErrChecksum;
        }

        mmap_region = std::move(reg);
        return Status::kOk;
    }

    static constexpr size_t kAnyElemCount = std::numeric_limits<size_t>::max();

    const Svdb3Section* find_section(uint32_t tag) const noexcept {
        for (const auto& s : sections) {
            if (s.tag == tag) return &s;
        }
        return nullptr;
    }

    template <typename T>
    Status load_store(uint32_t tag, DualStore<T>& dst, bool as_mmap_view, bool required = false, size_t expected_elems = kAnyElemCount) const {
        const Svdb3Section* sec = find_section(tag);
        if (!sec) {
            dst.clear();
            return required ? Status::kErrCorrupt : Status::kOk;
        }
        if (sec->elem_bytes != sizeof(T)) return Status::kErrCorrupt;
        if (expected_elems != kAnyElemCount && sec->elem_count != expected_elems) return Status::kErrCorrupt;
        const T* ptr = reinterpret_cast<const T*>(mmap_region->data() + sec->offset);
        if (as_mmap_view) {
            dst.bind_view(ptr, static_cast<size_t>(sec->elem_count));
        } else {
            dst.resize(static_cast<size_t>(sec->elem_count));
            if (sec->byte_len > 0) {
                std::memcpy(dst.mutable_data(), ptr, static_cast<size_t>(sec->byte_len));
            }
        }
        return Status::kOk;
    }

    template <typename T>
    Status load_vec(uint32_t tag, std::vector<T>& dst, bool required = false, size_t expected_elems = kAnyElemCount) const {
        const Svdb3Section* sec = find_section(tag);
        if (!sec) {
            dst.clear();
            return required ? Status::kErrCorrupt : Status::kOk;
        }
        if (sec->elem_bytes != sizeof(T)) return Status::kErrCorrupt;
        if (expected_elems != kAnyElemCount && sec->elem_count != expected_elems) return Status::kErrCorrupt;
        dst.resize(static_cast<size_t>(sec->elem_count));
        if (sec->byte_len > 0) {
            std::memcpy(dst.data(), mmap_region->data() + sec->offset, static_cast<size_t>(sec->byte_len));
        }
        return Status::kOk;
    }
};

// Portable 64-bit file size helper (avoids 32-bit `long` truncation on Windows x64)
inline int64_t file_size_64(std::FILE* fp) noexcept {
    if (!fp) return -1;
#if defined(_WIN32)
    if (::_fseeki64(fp, 0, SEEK_END) != 0) return -1;
    int64_t sz = ::_ftelli64(fp);
    if (::_fseeki64(fp, 0, SEEK_SET) != 0) return -1;
    return sz;
#else
    if (::fseeko(fp, 0, SEEK_END) != 0) return -1;
    off_t sz = ::ftello(fp);
    if (::fseeko(fp, 0, SEEK_SET) != 0) return -1;
    return static_cast<int64_t>(sz);
#endif
}

// Legacy v2.2/v2.3 (`SVDBIVF2` / `SVDBHNS2`) binary I/O helpers for seamless backward-compatible load!
struct LegacyFnv1aReader {
    std::FILE* fp = nullptr;
    uint64_t remaining = 0;
    uint64_t hash = kFnv1aOffsetBasis;

    bool read_bytes(void* ptr, size_t n) {
        if (n == 0) return true;
        if (static_cast<uint64_t>(n) > remaining) return false;
        constexpr size_t kReadChunk = static_cast<size_t>(1ULL << 26);
        uint8_t* dst = static_cast<uint8_t*>(ptr);
        size_t rem = n;
        while (rem > 0) {
            const size_t step = (rem < kReadChunk) ? rem : kReadChunk;
            if (std::fread(dst, 1, step, fp) != step) return false;
            dst += step;
            rem -= step;
        }
        remaining -= static_cast<uint64_t>(n);
        hash = fnv1a_update(hash, ptr, n);
        return true;
    }

    template <typename T>
    bool read_pod(T& val) { return read_bytes(&val, sizeof(T)); }

    template <typename T>
    bool read_vec(std::vector<T>& v, uint64_t max_elems = (1ULL << 31)) {
        uint64_t sz = 0;
        if (!read_pod(sz) || sz > max_elems) return false;
        if (sizeof(T) > 0 && sz > remaining / sizeof(T)) return false;
        v.resize(static_cast<size_t>(sz));
        return sz == 0 || read_bytes(v.data(), static_cast<size_t>(sz) * sizeof(T));
    }
};

} // namespace dot_sph
