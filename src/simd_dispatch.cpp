// src/simd_dispatch.cpp
// =============================================================================
// Runtime CPU Feature Detection & SIMD Backend Dispatcher (Baseline ISA TU).
// Compiled strictly WITHOUT -mavx2/-mfma/-mf16c/-mpopcnt or -march=armv8.2-a+dotprod!
// Guarantees zero SIGILL on older x86_64 (pre-AVX2) and ARMv8.0 CPUs.
//
// Runtime override: set environment variable `DOT_SPH_FORCE_PORTABLE=1`
// to force `portable_cpp17` for diagnostics or cross-backend parity testing.
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#define DOT_SPH_RUNTIME_DISPATCH 1
#include "dot_sph/simd_kernels.hpp"

#include <cstdlib>
#include <cstring>

#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
  #include <sys/sysctl.h>
  #include <sys/types.h>
#elif defined(__linux__) && (defined(__aarch64__) || defined(_M_ARM64))
  #include <sys/auxv.h>
#elif (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
  #include <cpuid.h>
#endif

namespace dot_sph {

namespace detail {

bool arm64_linux_hwcap_supports_neon_kernel(unsigned long hwcap) noexcept {
    // Require scalar FP16 (FPHP), Advanced SIMD vector FP16 (ASIMDHP for vcvt_f32_f16),
    // and Advanced SIMD DotProd (ASIMDDP for vdotq_s32 / SDOT).
    constexpr unsigned long kRequired =
        kArm64HwcapFphp | kArm64HwcapAsimdhp | kArm64HwcapAsimddp;
    return (hwcap & kRequired) == kRequired;
}

bool x86_cpuid_supports_avx2_kernel(
    uint32_t max_leaf, uint32_t ecx1, uint64_t xcr0, uint32_t ebx7
) noexcept {
    if (max_leaf < 7u) return false;
    const bool has_fma     = (ecx1 & (1u << 12)) != 0u;
    const bool has_popcnt  = (ecx1 & (1u << 23)) != 0u;
    const bool has_osxsave = (ecx1 & (1u << 27)) != 0u;
    const bool has_avx     = (ecx1 & (1u << 28)) != 0u;
    const bool has_f16c    = (ecx1 & (1u << 29)) != 0u;
    if (!(has_fma && has_popcnt && has_osxsave && has_avx && has_f16c)) return false;
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false; // XMM + YMM state enabled by OS
    return (ebx7 & (1u << 5)) != 0u;             // AVX2 (leaf 7, subleaf 0, EBX bit 5)
}

} // namespace detail

namespace {

bool env_forces_portable() noexcept {
#if defined(SPH_FORCE_PORTABLE)
    return true;
#else
    const char* v = std::getenv("DOT_SPH_FORCE_PORTABLE");
    if (!v || !v[0]) return false;
    return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
#endif
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(SPH_FORCE_PORTABLE)
bool cpu_supports_avx2_fma_f16c_popcnt() noexcept {
    constexpr uint32_t kReqEcx1 =
        (1u << 12) | (1u << 23) | (1u << 27) | (1u << 28) | (1u << 29);
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    const uint32_t max_leaf = static_cast<uint32_t>(info[0]);
    if (max_leaf < 7u) return false;
    __cpuid(info, 1);
    const uint32_t ecx1 = static_cast<uint32_t>(info[2]);
    // Gate _xgetbv strictly behind OSXSAVE (bit 27) to avoid #UD on pre-XSAVE CPUs.
    if ((ecx1 & kReqEcx1) != kReqEcx1) return false;
    const uint64_t xcr0 = static_cast<uint64_t>(_xgetbv(0));
    __cpuidex(info, 7, 0);
    const uint32_t ebx7 = static_cast<uint32_t>(info[1]);
    return detail::x86_cpuid_supports_avx2_kernel(max_leaf, ecx1, xcr0, ebx7);
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    const uint32_t max_leaf = static_cast<uint32_t>(__get_cpuid_max(0, nullptr));
    if (max_leaf < 7u) return false;
    __cpuid_count(1u, 0u, eax, ebx, ecx, edx);
    const uint32_t ecx1 = static_cast<uint32_t>(ecx);
    // Gate raw xgetbv opcode strictly behind OSXSAVE (bit 27) to avoid #UD on pre-XSAVE CPUs.
    if ((ecx1 & kReqEcx1) != kReqEcx1) return false;
    uint32_t xcr_lo = 0, xcr_hi = 0;
    // Raw opcode for `xgetbv` (0F 01 D0) compiles cleanly on baseline x86-64 without -mxsave
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(xcr_lo), "=d"(xcr_hi) : "c"(0u));
    const uint64_t xcr0 = (static_cast<uint64_t>(xcr_hi) << 32) | static_cast<uint64_t>(xcr_lo);
    __cpuid_count(7u, 0u, eax, ebx, ecx, edx);
    const uint32_t ebx7 = static_cast<uint32_t>(ebx);
    return detail::x86_cpuid_supports_avx2_kernel(max_leaf, ecx1, xcr0, ebx7);
#endif
}
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(_MSC_VER) && !defined(SPH_FORCE_PORTABLE)
bool cpu_supports_arm64_dotprod_fp16() noexcept {
#if defined(__APPLE__)
    auto query_sysctl_flag = [](const char* name) noexcept -> bool {
        int val = 0;
        size_t sz = sizeof(val);
        return (::sysctlbyname(name, &val, &sz, nullptr, 0) == 0) && (val != 0);
    };
    const bool has_dp   = query_sysctl_flag("hw.optional.arm.FEAT_DotProd");
    // On Darwin/Apple Silicon, FEAT_FP16 encompasses both scalar and Advanced SIMD FP16.
    const bool has_fp16 = query_sysctl_flag("hw.optional.arm.FEAT_FP16")
                       || query_sysctl_flag("hw.optional.neon_fp16");
    return has_dp && has_fp16;
#elif defined(__linux__)
    return detail::arm64_linux_hwcap_supports_neon_kernel(::getauxval(AT_HWCAP));
#else
    return false;
#endif
}
#endif

const SimdOps& select_simd_ops() noexcept {
    if (env_forces_portable()) {
        return portable_simd_ops();
    }
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(_MSC_VER) && !defined(SPH_FORCE_PORTABLE)
    if (cpu_supports_arm64_dotprod_fp16()) {
        if (const SimdOps* neon = detail::get_neon_simd_ops()) {
            return *neon;
        }
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && !defined(SPH_FORCE_PORTABLE)
    if (cpu_supports_avx2_fma_f16c_popcnt()) {
        if (const SimdOps* avx2 = detail::get_avx2_simd_ops()) {
            return *avx2;
        }
    }
#endif
    return portable_simd_ops();
}

} // namespace

const SimdOps& portable_simd_ops() noexcept {
    static const SimdOps kPortableOps = {
        "portable_cpp17",
        &portable::dot_sph4_i8,
        &portable::dot_sph4_i8_4x,
        &portable::dot_sph4_2v_4q,
        &portable::dot_fp32,
        &portable::dot_fp32_4x,
        &portable::dot_fp16_f32,
        &portable::hamming_match_1bit,
    };
    return kPortableOps;
}

const SimdOps& active_simd_ops() noexcept {
    static const SimdOps& kActive = select_simd_ops();
    return kActive;
}

const char* active_backend_name() noexcept {
    return active_simd_ops().name;
}

} // namespace dot_sph
