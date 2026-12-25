#pragma once

#include "../Backend/Scalar.h"

#include <utility>

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

inline int clampi(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

// Where one output pixel samples the source: its four RGBA taps and its
// fractional position between them.
struct SourcePixel
{
    const std::uint8_t* p00;
    const std::uint8_t* p10;
    const std::uint8_t* p01;
    const std::uint8_t* p11;
    float wx;
    float wy;
};

// The shared bilinear blend: combine the four taps of F4::pixels output pixels in
// a fixed per-channel reduction order, and round/saturate/store the result.
// resizeBilinear and warpAffineInverse differ only in how they locate the source
// pixels -- the blend itself is this primitive, bit-exact across every backend
// when the TU is -ffp-contract=off.
template <class F4, class... Pixels>
void blendPixels(std::uint8_t* out, const Pixels&... source)
{
    static_assert(sizeof...(source) == F4::pixels);

    const auto one = F4::broadcast(1.f);
    const auto wx = F4::broadcastPerPixel(source.wx...);
    const auto wy = F4::broadcastPerPixel(source.wy...);
    const auto oneMinusWx = one - wx;
    const auto oneMinusWy = one - wy;

    const auto acc = oneMinusWx * oneMinusWy * F4::loadPixels(source.p00...)
                     + wx * oneMinusWy * F4::loadPixels(source.p10...)
                     + oneMinusWx * wy * F4::loadPixels(source.p01...)
                     + wx * wy * F4::loadPixels(source.p11...);
    F4::storePixels(out, acc);
}

template <class F4, int... I>
inline void blendGroup(std::uint8_t* out,
                       const SourcePixel* source,
                       std::integer_sequence<int, I...>)
{
    blendPixels<F4>(out, source[I]...);
}

// Blend the output pixels [x, width) of the row starting at `row`, where
// locate(x) gives output pixel x's SourcePixel. The remainder is finished through
// the Scalar backend with the same locate, so it keeps B's floorToInt.
template <class B, class Locate>
inline void blendRow(Locate locate, std::uint8_t* row, int x, int width)
{
    using F4 = typename B::F4;

    for (; x + F4::pixels <= width; x += F4::pixels)
    {
        SourcePixel source[F4::pixels];

        for (int i = 0; i < F4::pixels; ++i)
            source[i] = locate(x + i);

        blendGroup<F4>(row + static_cast<std::ptrdiff_t>(x) * 4,
                       source,
                       std::make_integer_sequence<int, F4::pixels> {});
    }

    if constexpr (F4::pixels > 1)
        if (x < width)
            blendRow<backend::Scalar>(locate, row, x, width);
}

} // namespace
} // namespace esimd::kernels
