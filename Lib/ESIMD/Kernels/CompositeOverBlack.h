#pragma once

#include "../Backend/Scalar.h"
#include "SwapRedBlue.h"

#include <bit>

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

// (colour * alpha + 127) / 255 for two colours per lane, one in the low byte of
// each 16-bit half, with its alpha in the same place. The quotient is the high
// byte of the half; the caller masks away the bits below it.
//
// That quotient is colour * alpha / 255 rounded to nearest: 255 is odd, so there
// are no ties. With t = colour * alpha + 128 it equals (t + (t >> 8)) >> 8. t is
// at most 65153 and the sum at most 65407, so the 32-bit additions never carry
// from one half into the other.
template <class B>
typename B::U32 scaleHalves(typename B::U32 colours, typename B::U32 alphas)
{
    using U = typename B::U32;
    using I = typename B::I32;

    const auto products = I::fromUnsigned(colours.multiplyHalves(alphas));
    const auto rounded = products + I::broadcast(0x00800080);
    const auto highBytes =
        rounded.asUnsigned().template shr<8>() & U::broadcast(0x00FF00FFu);

    return (rounded + I::fromUnsigned(highBytes)).asUnsigned();
}

// One vector of straight-alpha RGBA pixels as opaque BGRA over black.
template <class B>
typename B::U32 compositePixels(typename B::U32 pixels)
{
    using U = typename B::U32;

    const auto lowBytes = U::broadcast(0x00FF00FFu);
    const auto greenMask = U::broadcast(0x0000FF00u);

    const auto alphas = pixels.repeatTopByte() & lowBytes;
    const auto redBlue = scaleHalves<B>(pixels & lowBytes, alphas);
    const auto green =
        scaleHalves<B>((pixels & greenMask).template shr<8>(), alphas);

    const auto red = (redBlue & greenMask).template shl<8>();
    const auto blue = redBlue.template shr<24>();
    return red | blue | (green & greenMask) | U::broadcast(0xFF000000u);
}

template <class B>
concept HasBytePlanes = requires { typename B::BytePlanes; };

// Whole groups of pixels, one channel per vector, where the backend loads them
// that way. Returns how many pixels it converted.
template <class P>
int compositePlanes(const std::uint8_t* in, std::uint8_t* out, int pixelCount)
{
    const auto opaque = P::broadcast(255);

    auto i = 0;
    for (; i + P::pixels <= pixelCount; i += P::pixels)
    {
        const auto offset = static_cast<std::ptrdiff_t>(i) * 4;
        const auto [red, green, blue, alpha] = P::load(in + offset);

        if (P::allEqual(alpha, opaque))
            P::store(out + offset, {blue, green, red, opaque});
        else
            P::store(out + offset,
                     {P::scale(blue, alpha),
                      P::scale(green, alpha),
                      P::scale(red, alpha),
                      opaque});
    }
    return i;
}

// Composite `pixelCount` straight-alpha RGBA pixels over black into opaque BGRA.
// Opaque pixels keep their colours, so a wholly opaque vector is only swapped.
template <class B>
void compositeOverBlackToBgraImpl(const std::uint8_t* in,
                                  std::uint8_t* out,
                                  int pixelCount)
{
    static_assert(std::endian::native == std::endian::little,
                  "compositeOverBlackToBgra's masks assume a little-endian target");

    using V = typename B::U32;
    const auto alphaMask = V::broadcast(0xFF000000u);

    const auto byteOffset = [](int pixel)
    { return static_cast<std::ptrdiff_t>(pixel) * 4; };

    auto i = 0;
    if constexpr (HasBytePlanes<B>)
        i = compositePlanes<typename B::BytePlanes>(in, out, pixelCount);

    for (; i + V::lanes <= pixelCount; i += V::lanes)
    {
        const auto pixels = V::load(in + byteOffset(i));
        const auto isOpaque = (pixels & alphaMask).allEqual(alphaMask);
        V::store(out + byteOffset(i),
                 isOpaque ? swapRedBluePixels<B>(pixels)
                          : compositePixels<B>(pixels));
    }

    if constexpr (V::lanes > 1)
        if (i < pixelCount)
            compositeOverBlackToBgraImpl<backend::Scalar>(
                in + byteOffset(i), out + byteOffset(i), pixelCount - i);
}

} // namespace
} // namespace esimd::kernels
