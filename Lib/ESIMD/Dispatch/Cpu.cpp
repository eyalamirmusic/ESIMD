#include "../Cpu.h"
#include "../Common.h"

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

// True when the CPU has FMA3 and every feature bit in leaf7Features (CPUID leaf
// 7, EBX), and the OS saves every register state in xcr0State. Every CPU with
// AVX2 or AVX-512 worth dispatching to has FMA3.
bool detectFmaAnd(std::uint32_t leaf7Features, std::uint32_t xcr0State) noexcept
{
    // Only ecx (leaf 1) and ebx (leaf 7) are consumed; eax/edx exist solely as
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
        return false;
#endif

    const bool osUsesXsave = (ecx & (1u << 27)) != 0; // OSXSAVE
    const bool hasFma = (ecx & (1u << 12)) != 0; // FMA3
    if (!osUsesXsave || !hasFma)
        return false;

    if ((readXcr0() & xcr0State) != xcr0State)
        return false;

#if defined(_MSC_VER)
    __cpuidex(regs, 7, 0);
    ebx = static_cast<std::uint32_t>(regs[1]);
#else
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
        return false;
#endif

    return (ebx & leaf7Features) == leaf7Features;
}

bool detectAvx2Fma() noexcept
{
    constexpr auto xmmAndYmm = 0x6u; // XCR0 bits 1 and 2
    constexpr auto avx2 = 1u << 5;
    return detectFmaAnd(avx2, xmmAndYmm);
}

bool detectAvx512() noexcept
{
    // XCR0 bits 1 and 2 as above, then opmask (5), the upper halves of
    // ZMM0-15 (6) and ZMM16-31 (7).
    constexpr auto zmmAndOpmask = 0xE6u;
    constexpr auto f = 1u << 16;
    constexpr auto dq = 1u << 17;
    constexpr auto bw = 1u << 30;
    constexpr auto vl = 1u << 31;
    return detectFmaAnd(f | dq | bw | vl, zmmAndOpmask);
}

} // namespace

namespace esimd::cpu
{

bool hasAvx2Fma() noexcept
{
    static const bool value = detectAvx2Fma();
    return value;
}

bool hasAvx512() noexcept
{
    static const bool value = detectAvx512();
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

} // namespace esimd::cpu

#endif
