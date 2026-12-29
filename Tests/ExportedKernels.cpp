#include "ExportedKernels.h"

#include <ESIMD/KernelTiers.h>
#include <ESIMD/Vector.h>

#include <type_traits>

namespace esimd
{

namespace
{

int lanes() noexcept
{
    return F32::lanes;
}

} // namespace

tests::NumberedKernel
    exportKernel(KernelFor<tests::NumberedKernel, ThisTier>) noexcept
{
    return {tests::nextExportNumber()};
}

tests::LayeredKernel exportKernel(KernelFor<tests::LayeredKernel, ThisTier>) noexcept
{
    if constexpr (std::is_same_v<ThisTier, BaselineTier>)
        return {&lanes, &lanes};
    else
        return {&lanes, baselineKernel<tests::LayeredKernel>().lanes};
}

} // namespace esimd
