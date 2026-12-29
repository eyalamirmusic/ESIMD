#include "RegisteredKernels.h"

#include <ESIMD/KernelTiers.h>
#include <ESIMD/Vector.h>

namespace
{

using esimd::F32;

void doubleValues(const float* in, float* out, int count) noexcept
{
    for (auto i = 0; i < count; i += F32::lanes)
    {
        const auto x = esimd::loadPartial(in + i, count - i);
        esimd::storePartial(out + i, x + x, count - i);
    }
}

void squareValues(const float* in, float* out, int count) noexcept
{
    for (auto i = 0; i < count; i += F32::lanes)
    {
        const auto x = esimd::loadPartial(in + i, count - i);
        esimd::storePartial(out + i, x * x, count - i);
    }
}

} // namespace

namespace esimd
{

using Doubling = consumer::IdentifiedKernel<consumer::doublingIdentity>;
using Squaring = consumer::IdentifiedKernel<consumer::squaringIdentity>;

Doubling exportKernel(KernelFor<Doubling, ThisTier>) noexcept
{
    return {&doubleValues};
}

Squaring exportKernel(KernelFor<Squaring, ThisTier>) noexcept
{
    return {&squareValues};
}

} // namespace esimd
