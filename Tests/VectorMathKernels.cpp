// The setting VectorMath.h has to withstand. GCC contracts like this by default.
#if defined(__clang__)
#pragma clang fp contract(fast)
#endif

#include "VectorMath.h"

#include <ESIMD/ESIMD.h>
#include <ESIMD/KernelTiers.h>
#include <ESIMD/Ops.h>
#include <ESIMD/VectorMath.h>

namespace esimd::tests
{

// Unnamed so that each compile of this file owns its copy, at its own width.
namespace
{

template <typename Fn>
void mapVectors(const float* a, float* out, int count) noexcept
{
    for (auto i = 0; i < count; i += F32::lanes)
        F32::store(out + i, Fn {}(F32::load(a + i)));
}

template <typename Fn>
void mapVectorPairs(const float* a, const float* b, float* out, int count) noexcept
{
    for (auto i = 0; i < count; i += F32::lanes)
        F32::store(out + i, Fn {}(F32::load(a + i), F32::load(b + i)));
}

template <typename Fn>
void mapVectorTriples(
    const float* a, const float* b, const float* c, float* out, int count) noexcept
{
    for (auto i = 0; i < count; i += F32::lanes)
        F32::store(out + i,
                   Fn {}(F32::load(a + i), F32::load(b + i), F32::load(c + i)));
}

template <typename Fn>
VectorMath::Function unary(Fn) noexcept
{
    return &mapVectors<Fn>;
}

template <typename Fn>
VectorMath::PairFunction binary(Fn) noexcept
{
    return &mapVectorPairs<Fn>;
}

template <typename Fn>
VectorMath::TripleFunction ternary(Fn) noexcept
{
    return &mapVectorTriples<Fn>;
}

} // namespace

} // namespace esimd::tests

namespace esimd
{

// Qualified calls, which the array functions and the ones of Ops.h must not hide.
tests::VectorMath exportKernel(KernelFor<tests::VectorMath, ThisTier>) noexcept
{
    return {
        .exp = tests::unary([](F32 x) { return esimd::exp(x); }),
        .exp2 = tests::unary([](F32 x) { return esimd::exp2(x); }),
        .log = tests::unary([](F32 x) { return esimd::log(x); }),
        .log2 = tests::unary([](F32 x) { return esimd::log2(x); }),
        .log10 = tests::unary([](F32 x) { return esimd::log10(x); }),
        .tan = tests::unary([](F32 x) { return esimd::tan(x); }),
        .atan = tests::unary([](F32 x) { return esimd::atan(x); }),
        .tanh = tests::unary([](F32 x) { return esimd::tanh(x); }),
        .fastSin = tests::unary([](F32 x) { return esimd::fastSin(x); }),
        .fastCos = tests::unary([](F32 x) { return esimd::fastCos(x); }),
        .pow = tests::binary([](F32 x, F32 y) { return esimd::pow(x, y); }),
        .atan2 = tests::binary([](F32 y, F32 x) { return esimd::atan2(y, x); }),
        .roundHalfAway = tests::unary([](F32 x) { return esimd::roundHalfAway(x); }),
        .roundProductHalfAway =
            tests::binary([](F32 x, F32 y) { return esimd::roundHalfAway(x * y); }),
        .fusedMultiplyAdd = tests::ternary(
            [](F32 a, F32 b, F32 c) { return esimd::fusedMultiplyAdd(a, b, c); }),
    };
}

} // namespace esimd
