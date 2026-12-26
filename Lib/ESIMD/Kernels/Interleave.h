#pragma once

#include "../Backend/Scalar.h"

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

template <class B>
void deinterleaveImpl(const float* in, float* left, float* right, int frames)
{
    using F = typename B::F32;
    constexpr auto lanes = F::lanes;

    auto i = 0;

    // Four vectors for one channel, then four for the other: alternating the two
    // after each vector is slower than a plain loop once they outgrow the cache.
    for (; frames - i >= lanes * 4; i += lanes * 4)
    {
        const auto a = B::Stereo::load(in);
        const auto b = B::Stereo::load(in + lanes * 2);
        const auto c = B::Stereo::load(in + lanes * 4);
        const auto d = B::Stereo::load(in + lanes * 6);

        F::store(left + i, a.left);
        F::store(left + i + lanes, b.left);
        F::store(left + i + lanes * 2, c.left);
        F::store(left + i + lanes * 3, d.left);

        F::store(right + i, a.right);
        F::store(right + i + lanes, b.right);
        F::store(right + i + lanes * 2, c.right);
        F::store(right + i + lanes * 3, d.right);

        in += lanes * 8;
    }

    for (; frames - i >= lanes; i += lanes)
    {
        const auto stereo = B::Stereo::load(in);
        F::store(left + i, stereo.left);
        F::store(right + i, stereo.right);
        in += lanes * 2;
    }

    if constexpr (lanes > 1)
        if (i < frames)
            deinterleaveImpl<backend::Scalar>(in, left + i, right + i, frames - i);
}

template <class B>
void interleaveImpl(const float* left, const float* right, float* out, int frames)
{
    using F = typename B::F32;

    auto i = 0;
    for (; frames - i >= F::lanes; i += F::lanes)
    {
        B::Stereo::store(out, {F::load(left + i), F::load(right + i)});
        out += F::lanes * 2;
    }

    if constexpr (F::lanes > 1)
        if (i < frames)
            interleaveImpl<backend::Scalar>(left + i, right + i, out, frames - i);
}

} // namespace
} // namespace esimd::kernels
