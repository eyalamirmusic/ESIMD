#include "MixedWidthKernels.h"

namespace esimd::tests
{

WidthKernels<float> avx2FloatKernels() noexcept
{
    return makeWidthKernels<F32, float>();
}

WidthKernels<double> avx2DoubleKernels() noexcept
{
    return makeWidthKernels<F64, double>();
}

} // namespace esimd::tests
