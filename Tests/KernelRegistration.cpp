#include "RegisteredKernels.h"

#include <ESIMD/KernelTiers.h>

namespace consumer
{

namespace
{

std::vector<RegisteredKernel>& registry()
{
    static auto kernels = std::vector<RegisteredKernel> {};
    return kernels;
}

template <std::uint64_t identity>
bool registerKernel()
{
    const auto kernels = esimd::exportKernels<IdentifiedKernel<identity>>();
    registry().push_back(
        {identity, kernels.baseline().function, kernels.widest().function});
    return true;
}

const auto doublingRegistered = registerKernel<doublingIdentity>();
const auto squaringRegistered = registerKernel<squaringIdentity>();

} // namespace

const std::vector<RegisteredKernel>& registeredKernels()
{
    return registry();
}

} // namespace consumer
