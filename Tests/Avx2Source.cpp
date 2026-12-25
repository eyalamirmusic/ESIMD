#include "Avx2Source.h"

#include <ESIMD/Backend/Avx2.h>

#include <immintrin.h>

// cl accepts the intrinsics below at any /arch, so a lost flag would go unseen.
#if !defined(__AVX2__)
#error "esimd_target_avx2_sources did not compile this file for AVX2"
#endif

namespace esimd::tests
{

void fusedMultiplyAddEight(const float* a,
                           const float* b,
                           const float* c,
                           float* out) noexcept
{
    const auto product =
        _mm256_fmadd_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b), _mm256_loadu_ps(c));
    _mm256_storeu_ps(out, product);
}

int floorToIntAvx2(float x) noexcept
{
    return backend::Avx2::floorToInt(x);
}

} // namespace esimd::tests
