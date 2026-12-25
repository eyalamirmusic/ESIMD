#include "../Cpu.h"
#include "../Common.h"
#include "CpuFeatures.h"

// Runtime CPU feature detection. Compiled at baseline (no -mavx2), since it must
// run on any CPU to decide whether the AVX2 path is safe to call.

#if defined(__x86_64__) || defined(_M_X64)

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace
{

std::uint64_t readXcr0()
{
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    // Read XCR0 directly; we only reach here after confirming the OSXSAVE bit,
    // so xgetbv is guaranteed to be available. Using inline asm avoids depending
    // on the _xgetbv intrinsic being enabled at baseline.
    std::uint32_t eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<std::uint64_t>(edx) << 32) | eax;
#endif
}

constexpr bool hasBit(std::uint32_t reg, int bit) noexcept
{
    return (reg & (1u << bit)) != 0;
}

esimd::cpu::Features detectFeatures() noexcept
{
    // Only ecx (leaf 1) and ebx/ecx (leaf 7) are consumed; eax/edx exist solely as
    // __get_cpuid_count out-params, so they live on the non-MSVC path only --
    // declaring them on the MSVC path (which reads regs[]) would warn C4189.
    std::uint32_t ebx = 0, ecx = 0;

#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, 1, 0);
    ecx = static_cast<std::uint32_t>(regs[2]);
#else
    std::uint32_t eax = 0, edx = 0;
    if (!__get_cpuid_count(1, 0, &eax, &ebx, &ecx, &edx))
        return {};
#endif

    const auto osUsesXsave = hasBit(ecx, 27); // OSXSAVE
    const auto hasFma = hasBit(ecx, 12); // FMA3
    if (!osUsesXsave || !hasFma)
        return {};

    // XCR0 bits 1 and 2, then for AVX-512 also opmask (5), the upper halves of
    // ZMM0-15 (6) and ZMM16-31 (7).
    constexpr auto xmmAndYmm = 0x6u;
    constexpr auto zmmAndOpmask = 0xE6u;
    const auto xcr0 = readXcr0();

#if defined(_MSC_VER)
    __cpuidex(regs, 7, 0);
    ebx = static_cast<std::uint32_t>(regs[1]);
    ecx = static_cast<std::uint32_t>(regs[2]);
#else
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
        return {};
#endif

    return {.fma = hasFma,
            .avx2 = hasBit(ebx, 5),
            .avx512f = hasBit(ebx, 16),
            .avx512bw = hasBit(ebx, 30),
            .avx512dq = hasBit(ebx, 17),
            .avx512vl = hasBit(ebx, 31),
            .avx512vbmi2 = hasBit(ecx, 6),
            .osSavesYmm = (xcr0 & xmmAndYmm) == xmmAndYmm,
            .osSavesZmmAndOpmask = (xcr0 & zmmAndOpmask) == zmmAndOpmask};
}

} // namespace

namespace esimd::cpu
{

bool hasAvx2Fma() noexcept
{
    static const bool value = supportsAvx2Fma(detectFeatures());
    return value;
}

bool hasAvx512() noexcept
{
    static const bool value = supportsAvx512(detectFeatures());
    return value;
}

bool shouldDispatchAvx512() noexcept
{
    static const bool value = runsAvx512AtFullClock(detectFeatures());
    return value;
}

} // namespace esimd::cpu

#else

namespace esimd::cpu
{

bool hasAvx2Fma() noexcept
{
    return false;
}

bool hasAvx512() noexcept
{
    return false;
}

bool shouldDispatchAvx512() noexcept
{
    return false;
}

} // namespace esimd::cpu

#endif
