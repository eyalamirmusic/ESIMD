#pragma once

#include "../Backend/Scalar.h"

#include <bit>

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

// A reciprocal of each lane's alpha that is never below 1 / alpha, and finite
// for alpha 0.
//
// The kernel truncates (c * 255 + alpha / 2) * reciprocal, so the reciprocal has
// to be too large rather than too small, or an exact quotient would truncate to
// the integer below. A quotient that is not exact lies at least 1 / alpha below
// the next integer, which with c <= alpha is more than 2^-16 of its value. The
// 2^-19 added here is above the rounding error of the four float operations
// (under 2^-22 together) and below that gap.
//
// The 2^-30 vanishes when added to an alpha of 1 or more.
template <class B>
typename B::F32 roundedUpReciprocal(typename B::F32 alpha)
{
    using F = typename B::F32;
    return F::broadcast(1.f + 0x1p-19f) / (alpha + F::broadcast(0x1p-30f));
}

template <class B>
typename B::F32 toFloat(typename B::U32 lanes)
{
    return B::F32::fromInt(B::I32::fromUnsigned(lanes));
}

// One vector of pixels with premultiplied colour in bytes 0 to 2 and alpha in
// byte 3 (little-endian). Limiting each colour to its alpha first stands in for
// both special cases: a colour above its alpha becomes exactly 255, and alpha 0
// makes every colour 0.
template <class B>
typename B::U32 unpremultiplyPixels(typename B::U32 pixels)
{
    using U = typename B::U32;
    using F = typename B::F32;

    const auto byteMask = U::broadcast(0x000000FFu);
    const auto maxByte = F::broadcast(255.f);

    const auto colours = pixels.minBytes(pixels.repeatTopByte());
    const auto alpha = pixels.template shr<24>();
    const auto halfAlpha = toFloat<B>(alpha.template shr<1>());
    const auto reciprocal = roundedUpReciprocal<B>(toFloat<B>(alpha));

    const auto straighten = [&](U colour)
    {
        const auto numerator = toFloat<B>(colour) * maxByte + halfAlpha;
        return (numerator * reciprocal).truncate().asUnsigned();
    };

    const auto first = straighten(colours & byteMask);
    const auto second = straighten(colours.template shr<8>() & byteMask);
    const auto third = straighten(colours.template shr<16>() & byteMask);

    return first | second.template shl<8>() | third.template shl<16>()
           | (pixels & U::broadcast(0xFF000000u));
}

// Divide the colours of `pixelCount` tightly-packed 8-bit pixels by the alpha in
// byte 3. Opaque pixels come out unchanged, so a wholly opaque vector is copied.
template <class B>
void unpremultiplyRgba8Impl(const std::uint8_t* in,
                            std::uint8_t* out,
                            int pixelCount)
{
    static_assert(std::endian::native == std::endian::little,
                  "unpremultiplyRgba8's masks assume a little-endian target");

    using V = typename B::U32;
    const auto alphaMask = V::broadcast(0xFF000000u);

    const auto byteOffset = [](int pixel)
    { return static_cast<std::ptrdiff_t>(pixel) * 4; };

    auto i = 0;
    for (; i + V::lanes <= pixelCount; i += V::lanes)
    {
        const auto pixels = V::load(in + byteOffset(i));
        const auto isOpaque = (pixels & alphaMask).allEqual(alphaMask);
        V::store(out + byteOffset(i),
                 isOpaque ? pixels : unpremultiplyPixels<B>(pixels));
    }

    if constexpr (V::lanes > 1)
        if (i < pixelCount)
            unpremultiplyRgba8Impl<backend::Scalar>(
                in + byteOffset(i), out + byteOffset(i), pixelCount - i);
}

} // namespace
} // namespace esimd::kernels
