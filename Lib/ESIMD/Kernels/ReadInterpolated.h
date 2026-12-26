#pragma once

#include "../Backend/Scalar.h"

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

template <class B>
typename B::F64 laneNumbers()
{
    constexpr float numbers[] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f};
    static_assert(B::F32::lanes <= 8);

    return B::F64::widen(B::F32::load(numbers));
}

// Writes out[first] to out[count - 1]. Each position is computed from its own
// sample number, so where a vector starts does not change the result.
template <class B>
void readInterpolatedImpl(
    const float* in, double position, double step, float* out, int first, int count)
{
    using F32 = typename B::F32;
    using F64 = typename B::F64;

    // Adding 0 turns a position of -0 into 0, so that no sum below is -0.
    const auto start = F64::broadcast(position + 0.0);
    const auto stride = F64::broadcast(step);
    const auto advance = F64::broadcast(F32::lanes);

    auto sample = F64::broadcast(first) + laneNumbers<B>();

    auto i = first;
    for (; count - i >= F32::lanes; i += F32::lanes)
    {
        const auto positions = start + sample * stride;
        const auto fraction = (positions - positions.wholePart()).narrow();
        const auto [at, next] = B::Neighbours::load(in, positions);

        F32::store(out + i, at + (next - at) * fraction);
        sample = sample + advance;
    }

    if constexpr (F32::lanes > 1)
    {
        if (i < count)
            readInterpolatedImpl<backend::Scalar>(in, position, step, out, i, count);
    }
}

} // namespace
} // namespace esimd::kernels
