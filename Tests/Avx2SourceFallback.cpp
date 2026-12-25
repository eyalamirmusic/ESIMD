#include "Avx2Source.h"

#include <cmath>

namespace esimd::tests
{

void fusedMultiplyAddEight(const float* a,
                           const float* b,
                           const float* c,
                           float* out) noexcept
{
    for (auto lane = 0; lane < 8; ++lane)
        out[lane] = std::fma(a[lane], b[lane], c[lane]);
}

int floorToIntAvx2(float x) noexcept
{
    return static_cast<int>(std::floor(x));
}

} // namespace esimd::tests
