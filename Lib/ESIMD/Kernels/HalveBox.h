#pragma once

#include "../Backend/Scalar.h"

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

// One destination pixel. RightOffset is the distance in bytes from the left source
// pixel to the right one, 0 where the source has only one column.
template <int PixelBytes, int RightOffset>
void halveBoxPixel(const std::uint8_t* top,
                   const std::uint8_t* bottom,
                   std::uint8_t* out)
{
    using V = backend::Scalar::U8;

    for (auto channel = 0; channel < PixelBytes; ++channel)
        V::store(out + channel,
                 V::averageBlocks<RightOffset>(top + channel, bottom + channel));
}

template <class B, int PixelBytes>
void halveBoxPixels(const std::uint8_t* top,
                    const std::uint8_t* bottom,
                    int srcWidth,
                    std::uint8_t* out)
{
    if (srcWidth == 1)
    {
        halveBoxPixel<PixelBytes, 0>(top, bottom, out);
        return;
    }

    using V = typename B::U8;
    const auto byteCount = static_cast<std::ptrdiff_t>(srcWidth / 2) * PixelBytes;

    auto i = std::ptrdiff_t {0};
    if constexpr (V::lanes > 1)
        for (; i + V::lanes <= byteCount; i += V::lanes)
            V::store(
                out + i,
                V::template averageBlocks<PixelBytes>(top + i * 2, bottom + i * 2));

    for (; i < byteCount; i += PixelBytes)
        halveBoxPixel<PixelBytes, PixelBytes>(top + i * 2, bottom + i * 2, out + i);
}

// Average each 2x2 block of two source rows into one destination row. Written once
// over a backend B; the main loop writes B::U8::lanes bytes at a time and the
// remainder is finished through the Scalar backend so it stays bit-identical.
template <class B>
void halveBoxRowImpl(const std::uint8_t* top,
                     const std::uint8_t* bottom,
                     int srcWidth,
                     std::uint8_t* out,
                     int channels)
{
    if (channels == 1)
        halveBoxPixels<B, 1>(top, bottom, srcWidth, out);
    else if (channels == 2)
        halveBoxPixels<B, 2>(top, bottom, srcWidth, out);
    else
        halveBoxPixels<B, 4>(top, bottom, srcWidth, out);
}

} // namespace
} // namespace esimd::kernels
