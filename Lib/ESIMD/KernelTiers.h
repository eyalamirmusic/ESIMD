#pragma once

#include "Cpu.h"

// Kernels of your own, compiled once per instruction set and chosen at runtime.
//
// A kernel is a plain struct of function pointers and constants. One source file,
// added with esimd_target_kernel_sources, exports it:
//
//     namespace esimd
//     {
//     Mix exportKernel(KernelFor<Mix, ThisTier>) noexcept { return {&mix}; }
//     }
//
// Everything else asks for it with baselineKernel, widestKernel or
// runnableKernels.

// esimd_target_kernel_sources defines ESIMD_COMPILING_AVX2_TIER in the files it
// generates. __AVX2__ cannot stand in for it: a build made entirely for AVX2 still
// compiles both tiers.
#if defined(ESIMD_COMPILING_AVX2_TIER)
#define ESIMD_THIS_TIER Avx2Tier
#define ESIMD_THIS_TIER_NAMESPACE insideAvx2Tier
#else
#define ESIMD_THIS_TIER BaselineTier
#define ESIMD_THIS_TIER_NAMESPACE insideBaselineTier
#endif

namespace esimd
{

struct BaselineTier
{
};

struct Avx2Tier
{
};

// The tier this file is being compiled for.
using ThisTier = ESIMD_THIS_TIER;

// GCC warns that the friend below is not a template. That is its purpose: each
// tier's exportKernel is an ordinary function, which any file may call and
// another may define. A template would need its specializations declared first.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-template-friend"
#endif

template <typename Kernel, typename Tier>
struct KernelFor
{
    friend Kernel exportKernel(KernelFor) noexcept;
};

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

// Named per tier, so that a kernel file using these cannot leave an AVX2 copy
// under the name baseline code calls.
inline namespace ESIMD_THIS_TIER_NAMESPACE
{

// The compiled-in kernels this CPU can run, narrowest to widest. Never empty.
template <typename Kernel>
class RunnableKernels
{
public:
    // An exportKernel is itself compiled for its tier, so it is only called once
    // the CPU is known to run it.
    RunnableKernels() noexcept
    {
        add(exportKernel(KernelFor<Kernel, BaselineTier> {}));

#if defined(ESIMD_HAS_AVX2_KERNELS)
        if (cpu::hasAvx2Fma())
            add(exportKernel(KernelFor<Kernel, Avx2Tier> {}));
#endif
    }

    const Kernel* begin() const noexcept { return kernels; }
    const Kernel* end() const noexcept { return kernels + count; }
    int size() const noexcept { return count; }

    const Kernel& widest() const noexcept { return kernels[count - 1]; }

private:
    void add(const Kernel& kernel) noexcept { kernels[count++] = kernel; }

    static constexpr auto maxTiers = 2;

    Kernel kernels[maxTiers] {};
    int count = 0;
};

// None of these allocates or throws, so the first call may come from a realtime
// thread.
template <typename Kernel>
RunnableKernels<Kernel> runnableKernels() noexcept
{
    return {};
}

template <typename Kernel>
Kernel widestKernel() noexcept
{
    return runnableKernels<Kernel>().widest();
}

template <typename Kernel>
Kernel baselineKernel() noexcept
{
    return exportKernel(KernelFor<Kernel, BaselineTier> {});
}

} // namespace ESIMD_THIS_TIER_NAMESPACE

} // namespace esimd

#undef ESIMD_THIS_TIER
#undef ESIMD_THIS_TIER_NAMESPACE
