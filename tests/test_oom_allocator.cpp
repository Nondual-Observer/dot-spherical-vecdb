// tests/test_oom_allocator.cpp
// =============================================================================
// Isolated C++17 global operator new/delete OOM fault-injection translation unit.
// Kept separate from test_cpp_core.cpp so GCC 12-14 (-O3 -Werror) never inlines
// malloc/free across std::allocator boundaries (-Wmismatched-new-delete).
// Automatically becomes a no-op under ASan/TSan (which intercept allocations).
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

#if defined(__has_feature)
  #if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    #define DOT_SPH_TEST_HAS_SANITIZER 1
  #endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
  #define DOT_SPH_TEST_HAS_SANITIZER 1
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define DOT_SPH_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
  #define DOT_SPH_NOINLINE __declspec(noinline)
#else
  #define DOT_SPH_NOINLINE
#endif

namespace dot_sph_test {

#if !defined(DOT_SPH_TEST_HAS_SANITIZER)
static std::atomic<int64_t> g_oom_fail_after{-1};

void oom_set_fail_after(int64_t n) noexcept {
    g_oom_fail_after.store(n, std::memory_order_relaxed);
}

void oom_reset() noexcept {
    g_oom_fail_after.store(-1, std::memory_order_relaxed);
}

bool oom_injector_enabled() noexcept {
    return true;
}

static void* alloc_checked(std::size_t sz) noexcept {
    int64_t rem = g_oom_fail_after.load(std::memory_order_relaxed);
    if (rem >= 0) {
        while (rem >= 0 && !g_oom_fail_after.compare_exchange_weak(
                               rem, rem - 1, std::memory_order_relaxed)) {
        }
        if (rem == 0) {
            return nullptr;
        }
    }
    return std::malloc(sz ? sz : 1);
}
#else
void oom_set_fail_after(int64_t) noexcept {}
void oom_reset() noexcept {}
bool oom_injector_enabled() noexcept { return false; }
#endif

} // namespace dot_sph_test

#if !defined(DOT_SPH_TEST_HAS_SANITIZER)

DOT_SPH_NOINLINE void* operator new(std::size_t sz) {
    void* p = dot_sph_test::alloc_checked(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

DOT_SPH_NOINLINE void* operator new[](std::size_t sz) {
    void* p = dot_sph_test::alloc_checked(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

DOT_SPH_NOINLINE void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
    return dot_sph_test::alloc_checked(sz);
}

DOT_SPH_NOINLINE void* operator new[](std::size_t sz, const std::nothrow_t&) noexcept {
    return dot_sph_test::alloc_checked(sz);
}

DOT_SPH_NOINLINE void operator delete(void* p) noexcept {
    std::free(p);
}

DOT_SPH_NOINLINE void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

DOT_SPH_NOINLINE void operator delete[](void* p) noexcept {
    std::free(p);
}

DOT_SPH_NOINLINE void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}

DOT_SPH_NOINLINE void operator delete(void* p, const std::nothrow_t&) noexcept {
    std::free(p);
}

DOT_SPH_NOINLINE void operator delete[](void* p, const std::nothrow_t&) noexcept {
    std::free(p);
}

#endif // !DOT_SPH_TEST_HAS_SANITIZER
