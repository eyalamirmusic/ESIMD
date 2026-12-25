#pragma once

namespace esimd
{

// How convertNv12ToRgba turns 8-bit Y, Cb and Cr into RGB. The offsets are in byte
// units (0 to 255) and come off before the scales are applied. The defaults are
// full-range BT.601, the encoding of JPEG; video-range input has a lumaOffset of 16,
// a lumaScale of 255/219 and a chromaScale of 255/224.
struct YuvToRgb
{
    float lumaOffset = 0.f;
    float lumaScale = 1.f;
    float chromaOffset = 128.f;
    float chromaScale = 1.f;
    float redV = 1.402f;
    float greenU = 0.344136f;
    float greenV = 0.714136f;
    float blueU = 1.772f;
};

} // namespace esimd
