#pragma once

#include "../Backend/Scalar.h"
#include "../YuvToRgb.h"
#include "ToFloat.h"

#include <bit>

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

// What a vector of chroma samples adds to or takes from the luma of its pixels.
template <class B>
struct ChromaTerms
{
    using F = typename B::F32;

    // Every pair covers two pixels, so its terms are needed twice in a row.
    ChromaTerms repeatLow() const
    {
        return {redV.repeatLow(),
                greenU.repeatLow(),
                greenV.repeatLow(),
                blueU.repeatLow()};
    }

    ChromaTerms repeatHigh() const
    {
        return {redV.repeatHigh(),
                greenU.repeatHigh(),
                greenV.repeatHigh(),
                blueU.repeatHigh()};
    }

    F redV;
    F greenU;
    F greenV;
    F blueU;
};

// The transform with each coefficient in every lane.
template <class B>
struct YuvToRgbLanes
{
    using U = typename B::U32;
    using F = typename B::F32;

    explicit YuvToRgbLanes(const YuvToRgb& t)
        : lumaOffset(F::broadcast(t.lumaOffset))
        , lumaScale(F::broadcast(t.lumaScale))
        , chromaOffset(F::broadcast(t.chromaOffset))
        , chromaScale(F::broadcast(t.chromaScale))
        , redV(F::broadcast(t.redV))
        , greenU(F::broadcast(t.greenU))
        , greenV(F::broadcast(t.greenV))
        , blueU(F::broadcast(t.blueU))
    {
    }

    // Reads U::lanes bytes.
    F loadLuma(const std::uint8_t* luma) const
    {
        return (toFloat<B>(U::loadBytes(luma)) - lumaOffset) * lumaScale;
    }

    // Reads U::lanes pairs of Cb and Cr.
    ChromaTerms<B> loadChroma(const std::uint8_t* chroma) const
    {
        const auto pairs = U::loadHalves(chroma);
        const auto cb = toFloat<B>(pairs & U::broadcast(0x000000FFu));
        const auto cr = toFloat<B>(pairs.template shr<8>());
        const auto u = (cb - chromaOffset) * chromaScale;
        const auto v = (cr - chromaOffset) * chromaScale;
        return {redV * v, greenU * u, greenV * v, blueU * u};
    }

    F lumaOffset;
    F lumaScale;
    F chromaOffset;
    F chromaScale;
    F redV;
    F greenU;
    F greenV;
    F blueU;
};

template <class B>
typename B::U32 roundToByte(typename B::F32 value)
{
    using F = typename B::F32;

    return (value + F::broadcast(0.5f))
        .clamp(F::broadcast(0.f), F::broadcast(255.f))
        .truncate()
        .asUnsigned();
}

template <class B>
typename B::U32 opaquePixels(typename B::F32 luma, const ChromaTerms<B>& chroma)
{
    const auto red = roundToByte<B>(luma + chroma.redV);
    const auto green = roundToByte<B>(luma - chroma.greenU - chroma.greenV);
    const auto blue = roundToByte<B>(luma + chroma.blueU);

    return red | green.template shl<8>() | blue.template shl<16>()
           | B::U32::broadcast(0xFF000000u);
}

// Convert `pairCount` pairs of pixels, each pair sharing one Cb, Cr sample. The
// chroma terms are computed once per pair, which rounds no differently from doing
// it for each pixel.
template <class B>
void convertNv12Pairs(const std::uint8_t* luma,
                      const std::uint8_t* chroma,
                      const YuvToRgb& transform,
                      std::uint8_t* out,
                      int pairCount)
{
    using V = typename B::U32;
    const auto lanes = YuvToRgbLanes<B>(transform);

    const auto byteOffset = [](int pair)
    { return static_cast<std::ptrdiff_t>(pair) * 2; };

    auto i = 0;
    for (; i + V::lanes <= pairCount; i += V::lanes)
    {
        const auto* pixelLuma = luma + byteOffset(i);
        auto* pixels = out + byteOffset(i) * 4;

        const auto terms = lanes.loadChroma(chroma + byteOffset(i));
        const auto low = lanes.loadLuma(pixelLuma);
        const auto high = lanes.loadLuma(pixelLuma + V::lanes);

        V::store(pixels, opaquePixels<B>(low, terms.repeatLow()));
        V::store(pixels + V::lanes * 4, opaquePixels<B>(high, terms.repeatHigh()));
    }

    if constexpr (V::lanes > 1)
        if (i < pairCount)
            convertNv12Pairs<backend::Scalar>(luma + byteOffset(i),
                                              chroma + byteOffset(i),
                                              transform,
                                              out + byteOffset(i) * 4,
                                              pairCount - i);
}

// Convert one row of `width` >= 2 pixels. It reads exactly `width` bytes of luma
// and `width / 2` pairs of chroma: the last pixel of an odd row has no pair of its
// own and takes the one before it.
template <class B>
void convertNv12RowToRgbaImpl(const std::uint8_t* luma,
                              const std::uint8_t* chroma,
                              const YuvToRgb& transform,
                              std::uint8_t* out,
                              int width)
{
    static_assert(std::endian::native == std::endian::little,
                  "convertNv12ToRgba's masks assume a little-endian target");

    const auto pairCount = width / 2;
    convertNv12Pairs<B>(luma, chroma, transform, out, pairCount);

    if (width % 2 != 0)
    {
        using S = backend::Scalar;
        const auto last = static_cast<std::ptrdiff_t>(width) - 1;
        const auto lanes = YuvToRgbLanes<S>(transform);
        S::U32::store(out + last * 4,
                      opaquePixels<S>(lanes.loadLuma(luma + last),
                                      lanes.loadChroma(chroma + last - 2)));
    }
}

} // namespace
} // namespace esimd::kernels
