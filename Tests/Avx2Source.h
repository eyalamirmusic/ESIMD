#pragma once

namespace esimd::tests
{

void fusedMultiplyAddEight(const float* a,
                           const float* b,
                           const float* c,
                           float* out) noexcept;

// The library's internal Avx2::floorToInt, which only an AVX2 file can compile.
int floorToIntAvx2(float x) noexcept;

} // namespace esimd::tests
