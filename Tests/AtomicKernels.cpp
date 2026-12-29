#include "AtomicKernels.h"

#include <ESIMD/Atomics.h>
#include <ESIMD/KernelTiers.h>

namespace esimd
{

tests::AtomicKernels exportKernel(KernelFor<tests::AtomicKernels, ThisTier>) noexcept
{
    return {&relaxed::load,
            &relaxed::store,
            &relaxed::fetchAdd,
            &relaxed::fetchSub,
            &relaxed::fetchAnd,
            &relaxed::fetchOr,
            &relaxed::fetchXor,
            &relaxed::exchange};
}

} // namespace esimd
