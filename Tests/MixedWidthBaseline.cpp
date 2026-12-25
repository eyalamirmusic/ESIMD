#include "MixedWidthKernels.h"

namespace esimd::tests
{

WidthKernels<float> baselineFloatKernels() noexcept
{
    return makeWidthKernels<F32, float>();
}

WidthKernels<double> baselineDoubleKernels() noexcept
{
    return makeWidthKernels<F64, double>();
}

} // namespace esimd::tests
