#pragma once

#include "Bilinear.h"

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

// Bilinear resize of a tightly-packed RGBA8 image, written once over a backend B
// and run on every platform -- instantiating it with the Scalar backend makes it
// the reference oracle. Half-pixel-center mapping with edge clamping (OpenCV
// semantics); no heap allocation (the source mapping is computed inline). The
// blend is the shared blendPixels primitive, so all backends agree bit-for-bit
// when the TU is compiled -ffp-contract=off.
template <class B>
void resizeBilinearImpl(const std::uint8_t* in,
                        int srcW,
                        int srcH,
                        std::uint8_t* out,
                        int dstW,
                        int dstH)
{
    const float scaleX = static_cast<float>(srcW) / static_cast<float>(dstW);
    const float scaleY = static_cast<float>(srcH) / static_cast<float>(dstH);
    const int maxX = srcW - 1;
    const int maxY = srcH - 1;

    for (int dy = 0; dy < dstH; ++dy)
    {
        const float fy = (static_cast<float>(dy) + 0.5f) * scaleY - 0.5f;
        const int y0 = B::floorToInt(fy);
        const float wy = fy - static_cast<float>(y0);
        const std::uint8_t* rowTop =
            in + static_cast<std::ptrdiff_t>(clampi(y0, 0, maxY)) * srcW * 4;
        const std::uint8_t* rowBot =
            in + static_cast<std::ptrdiff_t>(clampi(y0 + 1, 0, maxY)) * srcW * 4;

        const auto locate = [=](int dx) -> SourcePixel
        {
            const float fx = (static_cast<float>(dx) + 0.5f) * scaleX - 0.5f;
            const int x0 = B::floorToInt(fx);
            const float wx = fx - static_cast<float>(x0);
            const int x0c = clampi(x0, 0, maxX);
            const int x1c = clampi(x0 + 1, 0, maxX);

            return {rowTop + x0c * 4,
                    rowTop + x1c * 4,
                    rowBot + x0c * 4,
                    rowBot + x1c * 4,
                    wx,
                    wy};
        };

        blendRow<B>(locate, out, 0, dstW);
        out += static_cast<std::ptrdiff_t>(dstW) * 4;
    }
}

} // namespace
} // namespace esimd::kernels
