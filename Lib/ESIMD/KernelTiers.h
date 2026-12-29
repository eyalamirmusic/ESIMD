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
// runnableKernels, or with exportKernels, which stores nothing.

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

// The lookups below, exportKernels aside, export each kernel on first use and return
// the stored one from then on. None allocates or throws, so the first call may come
// from a realtime thread; it waits only if another thread is making the same first
// call.

// Stored apart from the range, so that asking for it runs no AVX2 exportKernel and
// an AVX2 exportKernel may itself ask for it.
template <typename Kernel>
const Kernel& baselineKernel() noexcept
{
    static const Kernel kernel = exportKernel(KernelFor<Kernel, BaselineTier> {});
    return kernel;
}

// The compiled-in kernels this CPU can run, narrowest to widest. Never empty.
// Tiers are added in that order: the flags of one never take away an instruction
// set the one before it had, so its vectors are at least as wide.
template <typename Kernel>
class RunnableKernels
{
public:
    // An exportKernel is itself compiled for its tier, so it is only called once
    // the CPU is known to run it.
    RunnableKernels() noexcept
    {
        add(baselineKernel<Kernel>());

#if defined(ESIMD_HAS_AVX2_KERNELS)
        if (cpu::hasAvx2Fma())
            add(exportKernel(KernelFor<Kernel, Avx2Tier> {}));
#endif
    }

    explicit RunnableKernels(const Kernel& baselineToHold) noexcept
    {
        add(baselineToHold);
    }

    RunnableKernels(const Kernel& baselineToHold, const Kernel& avx2) noexcept
    {
        add(baselineToHold);
        add(avx2);
    }

    const Kernel* begin() const noexcept { return kernels; }
    const Kernel* end() const noexcept { return kernels + count; }
    int size() const noexcept { return count; }

    const Kernel& baseline() const noexcept { return kernels[0]; }
    const Kernel& widest() const noexcept { return kernels[count - 1]; }

private:
    void add(const Kernel& kernel) noexcept { kernels[count++] = kernel; }

    static constexpr auto maxTiers = 2;

    Kernel kernels[maxTiers] {};
    int count = 0;
};

template <typename Kernel>
const RunnableKernels<Kernel>& runnableKernels() noexcept
{
    static const auto kernels = RunnableKernels<Kernel> {};
    return kernels;
}

template <typename Kernel>
const Kernel& widestKernel() noexcept
{
    return runnableKernels<Kernel>().widest();
}

namespace
{

// The same kernels as runnableKernels, exported by every call and stored nowhere, so
// that none outlives the shared library holding its functions. Unnamed because the
// images of one process can share an external inline function as they can the statics
// above, and would then get each other's kernels.
template <typename Kernel>
RunnableKernels<Kernel> exportKernels() noexcept
{
    const auto baseline = exportKernel(KernelFor<Kernel, BaselineTier> {});

#if defined(ESIMD_HAS_AVX2_KERNELS)
    if (cpu::hasAvx2Fma())
        return {baseline, exportKernel(KernelFor<Kernel, Avx2Tier> {})};
#endif

    return RunnableKernels<Kernel> {baseline};
}

} // namespace

} // namespace ESIMD_THIS_TIER_NAMESPACE

} // namespace esimd

#undef ESIMD_THIS_TIER
#undef ESIMD_THIS_TIER_NAMESPACE
