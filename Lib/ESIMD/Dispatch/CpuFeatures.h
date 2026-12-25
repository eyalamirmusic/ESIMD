#pragma once

// Internal header: the dispatch decisions as pure functions over the detected
// features, so the tests can check them for a CPU they do not run on.
namespace esimd::cpu
{

struct Features
{
    bool fma = false;
    bool avx2 = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512dq = false;
    bool avx512vl = false;
    bool avx512vbmi2 = false;
    bool osSavesYmm = false;
    bool osSavesZmmAndOpmask = false;
};

constexpr bool supportsAvx2Fma(const Features& cpu) noexcept
{
    return cpu.fma && cpu.avx2 && cpu.osSavesYmm;
}

// Every CPU with AVX-512 worth dispatching to has FMA3.
constexpr bool supportsAvx512(const Features& cpu) noexcept
{
    return cpu.fma && cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl
           && cpu.osSavesZmmAndOpmask;
}

// Intel's first AVX-512 generation (Skylake-X to Cooper Lake) lowers the core's
// clock for about 2 ms after 512-bit code, so a short call can cost more than it
// saves. No kernel uses VBMI2: it stands for the later CPUs, which all have it
// (Intel from Ice Lake, AMD from Zen 4).
constexpr bool runsAvx512AtFullClock(const Features& cpu) noexcept
{
    return supportsAvx512(cpu) && cpu.avx512vbmi2;
}

// runsAvx512AtFullClock for the running CPU, detected once and cached. The
// dispatcher asks this; the public hasAvx512() reports capability alone.
bool shouldDispatchAvx512() noexcept;

} // namespace esimd::cpu
