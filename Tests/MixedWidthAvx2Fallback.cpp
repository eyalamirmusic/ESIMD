#include "MixedWidth.h"

namespace esimd::tests
{

WidthKernels<float> avx2FloatKernels() noexcept
{
    return baselineFloatKernels();
}

WidthKernels<double> avx2DoubleKernels() noexcept
{
    return baselineDoubleKernels();
}

} // namespace esimd::tests
