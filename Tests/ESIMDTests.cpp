#include "GuardedFloats.h"
#include "IsaTiers.h"

#include <ESIMD/Backends.h>
#include <ESIMD/Dispatch/CpuFeatures.h>
#include <ESIMD/Ops.h>
#include <ESIMD/Vector.h>

#include <NanoTest/NanoTest.h>
#include <ea_data_structures/Structures/Array.h>
#include <ea_data_structures/Structures/Span.h>
#include <ea_data_structures/ea_data_structures.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

using namespace nano;

namespace
{
using Pixels = EA::Vector<std::uint8_t>;
using SwapFn = void (*)(const std::uint8_t*, std::uint8_t*, int);
using ResizeFn = void (*)(const std::uint8_t*, int, int, std::uint8_t*, int, int);

// Pixel counts chosen to straddle every backend's lane width (SSE2/NEON = 4,
// AVX2 = 8): zero, sub-lane, exact multiples, and odd remainders.
constexpr int kSwapSizes[] = {0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 64, 1000};

Pixels makePixels(int pixelCount)
{
    auto data = Pixels(pixelCount * 4);
    for (int i = 0; i < data.size(); ++i)
        data[i] = static_cast<std::uint8_t>((i * 37 + 11) & 0xFF);
    return data;
}

// Independent reference: swap byte 0 and byte 2 of every 4-byte pixel.
Pixels swapReference(const Pixels& in)
{
    auto out = in;
    const auto pixelCount = out.size() / 4;
    for (int p = 0; p < pixelCount; ++p)
    {
        const auto red = out[p * 4 + 0];
        out[p * 4 + 0] = out[p * 4 + 2];
        out[p * 4 + 2] = red;
    }
    return out;
}

void checkSwapAgainstScalar(SwapFn fn)
{
    for (auto count: kSwapSizes)
    {
        const auto in = makePixels(count);
        auto got = Pixels(in.size());
        auto oracle = Pixels(in.size());
        fn(in.data(), got.data(), count);
        esimd::backends::swapRedBlue_scalar(in.data(), oracle.data(), count);
        check(got == oracle);
    }
}

void checkSwapInPlaceAgainstScalar(SwapFn fn)
{
    for (auto count: kSwapSizes)
    {
        const auto in = makePixels(count);
        auto buffer = in;
        auto oracle = Pixels(in.size());
        fn(buffer.data(), buffer.data(), count);
        esimd::backends::swapRedBlue_scalar(in.data(), oracle.data(), count);
        check(buffer == oracle);
    }
}

// Extra bytes at the end of each source row: tightly packed, not a whole number
// of pixels, one pixel, and more than a lane.
constexpr int kRowPaddings[] = {0, 3, 4, 64};

Pixels makePaddedFrame(int bytesPerRow, int height)
{
    auto data = Pixels(bytesPerRow * height);
    for (int i = 0; i < data.size(); ++i)
        data[i] = static_cast<std::uint8_t>((i * 37 + 11) & 0xFF);
    return data;
}

Pixels bgraToRgbaReference(const Pixels& src, int bytesPerRow, int width, int height)
{
    auto out = Pixels(width * height * 4);
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            const auto from = y * bytesPerRow + x * 4;
            const auto to = (y * width + x) * 4;
            out[to + 0] = src[from + 2];
            out[to + 1] = src[from + 1];
            out[to + 2] = src[from + 0];
            out[to + 3] = src[from + 3];
        }
    }
    return out;
}

struct ResizeCase
{
    int srcW, srcH, dstW, dstH;
};

// Up, down, identity, extreme aspect, and prime sizes to stress edge clamping
// and the per-pixel coordinate math in both directions.
constexpr ResizeCase kResizeCases[] = {
    {1, 1, 4, 4},
    {4, 4, 1, 1},
    {2, 2, 1, 1},
    {8, 8, 8, 8},
    {16, 9, 7, 13},
    {7, 13, 16, 9},
    {1, 10, 5, 3},
    {10, 1, 3, 5},
    {17, 17, 5, 5},
    {5, 5, 17, 17},
    {64, 48, 33, 21},
    {3, 3, 9, 9},
};

Pixels makeImage(int w, int h)
{
    auto data = Pixels(w * h * 4);
    for (int i = 0; i < data.size(); ++i)
        data[i] = static_cast<std::uint8_t>((i * 53 + (i / 4) * 7 + 19) & 0xFF);
    return data;
}

Pixels runResize(ResizeFn fn, const Pixels& src, const ResizeCase& c)
{
    auto dst = Pixels(c.dstW * c.dstH * 4);
    fn(src.data(), c.srcW, c.srcH, dst.data(), c.dstW, c.dstH);
    return dst;
}

void checkResizeAgainstScalar(ResizeFn fn)
{
    for (const auto& c: kResizeCases)
    {
        const auto src = makeImage(c.srcW, c.srcH);
        const auto got = runResize(fn, src, c);
        const auto oracle =
            runResize(&esimd::backends::resizeBilinear_scalar, src, c);
        check(got == oracle);
    }
}

struct CropCase
{
    int srcW, srcH, x, y, width, height;
};

// The whole image, an interior crop, a crop touching each edge, one-pixel-wide
// and one-pixel-high crops, and a single-pixel source.
constexpr CropCase kCropCases[] = {
    {16, 9, 0, 0, 16, 9},
    {16, 9, 3, 2, 7, 5},
    {16, 9, 0, 2, 5, 4},
    {16, 9, 11, 2, 5, 4},
    {16, 9, 4, 0, 6, 3},
    {16, 9, 4, 6, 6, 3},
    {17, 13, 0, 0, 1, 13},
    {17, 13, 8, 3, 1, 6},
    {17, 13, 16, 0, 1, 13},
    {17, 13, 0, 12, 17, 1},
    {1, 7, 0, 1, 1, 5},
    {1, 1, 0, 0, 1, 1},
};

Pixels mirroredCropReference(const Pixels& src, const CropCase& c)
{
    auto out = Pixels(c.width * c.height * 4);
    for (int row = 0; row < c.height; ++row)
    {
        for (int column = 0; column < c.width; ++column)
        {
            const auto mirroredX = c.x + c.width - 1 - column;
            const auto from = ((c.y + row) * c.srcW + mirroredX) * 4;
            const auto to = (row * c.width + column) * 4;
            for (int channel = 0; channel < 4; ++channel)
                out[to + channel] = src[from + channel];
        }
    }
    return out;
}
} // namespace

auto tScalarSwapMatchesReference = test("ESIMD/scalarSwapMatchesReference") = []
{
    for (auto count: kSwapSizes)
    {
        const auto in = makePixels(count);
        auto got = Pixels(in.size());
        esimd::backends::swapRedBlue_scalar(in.data(), got.data(), count);
        check(got == swapReference(in));
    }
};

auto tBaselineSwapMatchesScalar = test("ESIMD/baselineSwapMatchesScalar") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkSwapAgainstScalar(&esimd::backends::swapRedBlue_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkSwapAgainstScalar(&esimd::backends::swapRedBlue_neon);
#elif defined(__wasm_simd128__)
    checkSwapAgainstScalar(&esimd::backends::swapRedBlue_wasm);
#endif
};

auto tAvx2SwapMatchesScalar = test("ESIMD/avx2SwapMatchesScalar") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkSwapAgainstScalar(&esimd::backends::swapRedBlue_avx2);
#endif
    }
};

auto tSwapDispatchMatchesScalar = test("ESIMD/swapDispatchMatchesScalar") = []
{
    const auto in = makePixels(257);
    auto got = Pixels(in.size());
    auto oracle = Pixels(in.size());
    esimd::swapRedBlue(in.data(), got.data(), 257);
    esimd::backends::swapRedBlue_scalar(in.data(), oracle.data(), 257);
    check(got == oracle);
};

auto tScalarSwapInPlaceMatchesSeparateOutput =
    test("ESIMD/scalarSwapInPlaceMatchesSeparateOutput") = []
{ checkSwapInPlaceAgainstScalar(&esimd::backends::swapRedBlue_scalar); };

auto tBaselineSwapInPlaceMatchesScalar =
    test("ESIMD/baselineSwapInPlaceMatchesScalar") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkSwapInPlaceAgainstScalar(&esimd::backends::swapRedBlue_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkSwapInPlaceAgainstScalar(&esimd::backends::swapRedBlue_neon);
#elif defined(__wasm_simd128__)
    checkSwapInPlaceAgainstScalar(&esimd::backends::swapRedBlue_wasm);
#endif
};

auto tAvx2SwapInPlaceMatchesScalar = test("ESIMD/avx2SwapInPlaceMatchesScalar") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkSwapInPlaceAgainstScalar(&esimd::backends::swapRedBlue_avx2);
#endif
    }
};

auto tSwapDispatchInPlaceMatchesScalar =
    test("ESIMD/swapDispatchInPlaceMatchesScalar") = []
{ checkSwapInPlaceAgainstScalar(&esimd::swapRedBlue); };

namespace
{
using UnpremultiplyFn = void (*)(const std::uint8_t*, std::uint8_t*, int);

int unpremultipliedReference(int colour, int alpha)
{
    if (alpha == 0)
        return 0;

    return std::min(255, (colour * 255 + alpha / 2) / alpha);
}

Pixels unpremultiplyReference(const Pixels& in)
{
    auto out = in;
    for (int i = 0; i < out.size(); ++i)
        if (i % 4 != 3)
            out[i] = static_cast<std::uint8_t>(
                unpremultipliedReference(in[i], in[i - i % 4 + 3]));
    return out;
}

// Every (colour, alpha) pair in every colour channel, colours above their alpha
// included. Each run of 256 pixels holds one colour in byte 0 and every alpha.
Pixels makeEveryColourAndAlpha()
{
    auto data = Pixels(256 * 256 * 4);
    for (int pixel = 0; pixel < 256 * 256; ++pixel)
    {
        const auto colour = pixel / 256;
        data[pixel * 4 + 0] = static_cast<std::uint8_t>(colour);
        data[pixel * 4 + 1] = static_cast<std::uint8_t>(255 - colour);
        data[pixel * 4 + 2] = static_cast<std::uint8_t>(colour ^ 0x55);
        data[pixel * 4 + 3] = static_cast<std::uint8_t>(pixel % 256);
    }
    return data;
}

// Runs of opaque pixels of every length up to 20, each ended by a translucent
// or transparent one, so vectors come wholly opaque and mixed in every way.
Pixels makeMixedOpacity(int pixelCount)
{
    auto data = makePixels(pixelCount);
    auto untilTranslucent = 0;
    auto runLength = 0;

    for (int pixel = 0; pixel < pixelCount; ++pixel)
    {
        if (untilTranslucent > 0)
        {
            data[pixel * 4 + 3] = 255;
            --untilTranslucent;
            continue;
        }

        data[pixel * 4 + 3] = static_cast<std::uint8_t>((runLength * 97) % 255);
        runLength = (runLength + 1) % 21;
        untilTranslucent = runLength;
    }
    return data;
}

Pixels makeOpaque(int pixelCount)
{
    auto data = makePixels(pixelCount);
    for (int pixel = 0; pixel < pixelCount; ++pixel)
        data[pixel * 4 + 3] = 255;
    return data;
}

void checkUnpremultiply(UnpremultiplyFn fn, const Pixels& in)
{
    // Guard bytes after the last pixel catch a write past the end.
    constexpr auto guardBytes = 32;
    constexpr auto guard = std::uint8_t {0xA5};
    const auto count = in.size() / 4;

    auto separate = Pixels(in.size() + guardBytes);
    std::fill(separate.begin(), separate.end(), guard);
    auto inPlace = separate;
    std::copy(in.begin(), in.end(), inPlace.begin());

    auto oracle = Pixels(in.size());
    esimd::backends::unpremultiplyRgba8_scalar(in.data(), oracle.data(), count);
    check(oracle == unpremultiplyReference(in));

    fn(in.data(), separate.data(), count);
    fn(inPlace.data(), inPlace.data(), count);

    const auto matches = [&](const Pixels& got)
    {
        return std::equal(oracle.begin(), oracle.end(), got.begin())
               && std::all_of(got.begin() + in.size(),
                              got.end(),
                              [](std::uint8_t byte) { return byte == guard; });
    };
    check(matches(separate));
    check(matches(inPlace));
}

void checkUnpremultiplyOnEveryInput(UnpremultiplyFn fn)
{
    checkUnpremultiply(fn, makeEveryColourAndAlpha());

    for (auto count: kSwapSizes)
    {
        checkUnpremultiply(fn, makePixels(count));
        checkUnpremultiply(fn, makeMixedOpacity(count));
        checkUnpremultiply(fn, makeOpaque(count));
    }
}
} // namespace

auto tScalarUnpremultiplyMatchesFormula =
    test("ESIMD/scalarUnpremultiplyMatchesFormula") = []
{ checkUnpremultiplyOnEveryInput(&esimd::backends::unpremultiplyRgba8_scalar); };

auto tBaselineUnpremultiplyMatchesScalar =
    test("ESIMD/baselineUnpremultiplyMatchesScalar") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkUnpremultiplyOnEveryInput(&esimd::backends::unpremultiplyRgba8_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkUnpremultiplyOnEveryInput(&esimd::backends::unpremultiplyRgba8_neon);
#elif defined(__wasm_simd128__)
    checkUnpremultiplyOnEveryInput(&esimd::backends::unpremultiplyRgba8_wasm);
#endif
};

auto tAvx2UnpremultiplyMatchesScalar =
    test("ESIMD/avx2UnpremultiplyMatchesScalar") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkUnpremultiplyOnEveryInput(&esimd::backends::unpremultiplyRgba8_avx2);
#endif
    }
};

auto tUnpremultiplyDispatchMatchesScalar =
    test("ESIMD/unpremultiplyDispatchMatchesScalar") = []
{ checkUnpremultiplyOnEveryInput(&esimd::unpremultiplyRgba8); };

namespace
{
using CompositeFn = void (*)(const std::uint8_t*, std::uint8_t*, int);

struct FrameLayout
{
    int srcBytesPerRow;
    int dstBytesPerRow;
    int width;
    int height;
};

constexpr auto kUnwritten = std::uint8_t {0xA5};

Pixels makeUnwritten(int byteCount)
{
    auto data = Pixels(byteCount);
    std::fill(data.begin(), data.end(), kUnwritten);
    return data;
}

// Bytes outside the pixels stay as makeUnwritten left them.
Pixels
    compositeReference(const Pixels& src, const FrameLayout& layout, int byteCount)
{
    auto out = makeUnwritten(byteCount);
    for (int y = 0; y < layout.height; ++y)
    {
        for (int x = 0; x < layout.width; ++x)
        {
            const auto from = y * layout.srcBytesPerRow + x * 4;
            const auto to = y * layout.dstBytesPerRow + x * 4;
            const auto alpha = src[from + 3];
            for (int c = 0; c < 3; ++c)
                out[to + c] = static_cast<std::uint8_t>(
                    (src[from + 2 - c] * alpha + 127) / 255);
            out[to + 3] = 255;
        }
    }
    return out;
}

void checkCompositeRow(CompositeFn fn, const Pixels& in)
{
    constexpr auto guardBytes = 32;
    const auto count = in.size() / 4;
    const auto byteCount = in.size() + guardBytes;

    auto oracle = makeUnwritten(byteCount);
    esimd::backends::compositeOverBlackToBgra_scalar(
        in.data(), oracle.data(), count);
    check(oracle
          == compositeReference(in, {in.size(), in.size(), count, 1}, byteCount));

    auto got = makeUnwritten(byteCount);
    fn(in.data(), got.data(), count);
    check(got == oracle);

    // Short runs, so the narrower steps before the scalar tail see every pixel.
    constexpr auto runLength = 12;
    auto inRuns = makeUnwritten(byteCount);
    for (int pixel = 0; pixel < count; pixel += runLength)
        fn(in.data() + pixel * 4,
           inRuns.data() + pixel * 4,
           std::min(runLength, count - pixel));
    check(inRuns == oracle);
}

void checkCompositeOnEveryInput(CompositeFn fn)
{
    checkCompositeRow(fn, makeEveryColourAndAlpha());

    for (auto count: kSwapSizes)
    {
        checkCompositeRow(fn, makePixels(count));
        checkCompositeRow(fn, makeMixedOpacity(count));
        checkCompositeRow(fn, makeOpaque(count));
    }
}
} // namespace

auto tScalarCompositeMatchesFormula =
    test("ESIMD/scalarCompositeOverBlackMatchesFormula") = []
{ checkCompositeOnEveryInput(&esimd::backends::compositeOverBlackToBgra_scalar); };

auto tBaselineCompositeMatchesScalar =
    test("ESIMD/baselineCompositeOverBlackMatchesScalar") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkCompositeOnEveryInput(&esimd::backends::compositeOverBlackToBgra_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkCompositeOnEveryInput(&esimd::backends::compositeOverBlackToBgra_neon);
#elif defined(__wasm_simd128__)
    checkCompositeOnEveryInput(&esimd::backends::compositeOverBlackToBgra_wasm);
#endif
};

auto tAvx2CompositeMatchesScalar =
    test("ESIMD/avx2CompositeOverBlackMatchesScalar") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkCompositeOnEveryInput(&esimd::backends::compositeOverBlackToBgra_avx2);
#endif
    }
};

auto tCompositeDispatchKeepsRowPadding =
    test("ESIMD/compositeOverBlackDispatchKeepsRowPadding") = []
{
    for (auto width: kSwapSizes)
        for (auto height: {0, 1, 3})
            for (auto srcPadding: kRowPaddings)
                for (auto dstPadding: kRowPaddings)
                {
                    const auto layout = FrameLayout {width * 4 + srcPadding,
                                                     width * 4 + dstPadding,
                                                     width,
                                                     height};
                    const auto src = makePaddedFrame(layout.srcBytesPerRow, height);
                    auto got = makeUnwritten(layout.dstBytesPerRow * height);
                    esimd::compositeOverBlackToBgra(src.data(),
                                                    layout.srcBytesPerRow,
                                                    got.data(),
                                                    layout.dstBytesPerRow,
                                                    width,
                                                    height);
                    check(got == compositeReference(src, layout, got.size()));
                }
};

namespace
{
using Nv12RowFn = void (*)(const std::uint8_t*,
                           const std::uint8_t*,
                           const esimd::YuvToRgb&,
                           std::uint8_t*,
                           int);

esimd::YuvToRgb yuvTransform(float kr, float kb, bool fullRange)
{
    const auto kg = 1.f - kr - kb;

    auto result = esimd::YuvToRgb {};
    result.lumaOffset = fullRange ? 0.f : 16.f;
    result.lumaScale = fullRange ? 1.f : 255.f / 219.f;
    result.chromaScale = fullRange ? 1.f : 255.f / 224.f;
    result.redV = 2.f * (1.f - kr);
    result.greenU = 2.f * kb * (1.f - kb) / kg;
    result.greenV = 2.f * kr * (1.f - kr) / kg;
    result.blueU = 2.f * (1.f - kb);
    return result;
}

const std::array<esimd::YuvToRgb, 5> kYuvTransforms = {
    esimd::YuvToRgb {},
    yuvTransform(0.299f, 0.114f, true),
    yuvTransform(0.299f, 0.114f, false),
    yuvTransform(0.2126f, 0.0722f, true),
    yuvTransform(0.2126f, 0.0722f, false)};

// The compiler may fuse a multiply into an add in this file, but not across a
// volatile, so each product is rounded the way the kernel promises.
float roundedProduct(float a, float b)
{
    const volatile float product = a * b;
    return product;
}

std::uint8_t channelReference(float value)
{
    return static_cast<std::uint8_t>(std::clamp(value + 0.5f, 0.f, 255.f));
}

struct Nv12Frame
{
    int lumaBytesPerRow() const { return width + lumaPadding; }
    int chromaBytesPerRow() const { return width / 2 * 2 + chromaPadding; }

    int width;
    int height;
    int lumaPadding = 0;
    int chromaPadding = 0;
    Pixels luma = {};
    Pixels chroma = {};
};

// The last row of each plane has no padding, so reading past the visible bytes
// there leaves the allocation and AddressSanitizer reports it.
Nv12Frame makeNv12Frame(int width, int height, int lumaPadding, int chromaPadding)
{
    auto frame = Nv12Frame {width, height, lumaPadding, chromaPadding};
    frame.luma = Pixels((height - 1) * frame.lumaBytesPerRow() + width);
    frame.chroma =
        Pixels((height / 2 - 1) * frame.chromaBytesPerRow() + width / 2 * 2);

    for (int i = 0; i < frame.luma.size(); ++i)
        frame.luma[i] = static_cast<std::uint8_t>(i * 73 + i / 7 + 5);
    for (int i = 0; i < frame.chroma.size(); ++i)
        frame.chroma[i] = static_cast<std::uint8_t>(i * 151 + i / 3 + 90);
    return frame;
}

Pixels nv12Reference(const Nv12Frame& frame, const esimd::YuvToRgb& t)
{
    auto out = Pixels(frame.width * frame.height * 4);
    for (int y = 0; y < frame.height; ++y)
    {
        for (int x = 0; x < frame.width; ++x)
        {
            const auto pair = std::min(x / 2, frame.width / 2 - 1);
            const auto chromaRow = std::min(y / 2, frame.height / 2 - 1);
            const auto chroma = chromaRow * frame.chromaBytesPerRow() + pair * 2;

            const auto centred = [&](int index)
            {
                return roundedProduct(static_cast<float>(frame.chroma[index])
                                          - t.chromaOffset,
                                      t.chromaScale);
            };

            const auto luma =
                static_cast<float>(frame.luma[y * frame.lumaBytesPerRow() + x]);
            const auto l = roundedProduct(luma - t.lumaOffset, t.lumaScale);
            const auto u = centred(chroma);
            const auto v = centred(chroma + 1);

            auto* pixel = out.data() + (y * frame.width + x) * 4;
            pixel[0] = channelReference(l + roundedProduct(t.redV, v));
            pixel[1] = channelReference((l - roundedProduct(t.greenU, u))
                                        - roundedProduct(t.greenV, v));
            pixel[2] = channelReference(l + roundedProduct(t.blueU, u));
            pixel[3] = 255;
        }
    }
    return out;
}

// Checks the first row of `row`, a frame of two.
void checkNv12Row(Nv12RowFn fn, const Nv12Frame& row, const esimd::YuvToRgb& t)
{
    constexpr auto guardBytes = 32;
    const auto byteCount = row.width * 4;

    const auto convert = [&](Nv12RowFn convertRow)
    {
        auto out = makeUnwritten(byteCount + guardBytes);
        convertRow(row.luma.data(), row.chroma.data(), t, out.data(), row.width);
        return out;
    };

    const auto reference = nv12Reference(row, t);
    const auto oracle = convert(&esimd::backends::convertNv12RowToRgba_scalar);
    check(std::equal(
        reference.begin(), reference.begin() + byteCount, oracle.begin()));
    check(std::all_of(oracle.begin() + byteCount,
                      oracle.end(),
                      [](std::uint8_t byte) { return byte == kUnwritten; }));
    check(convert(fn) == oracle);
}

// Every luma against a grid of Cb and Cr that includes both ends of each.
void checkNv12EveryLuma(Nv12RowFn fn, const esimd::YuvToRgb& t)
{
    constexpr auto chromaStep = 15;

    auto row = makeNv12Frame(256, 2, 0, 0);
    for (int x = 0; x < row.width; ++x)
        row.luma[x] = static_cast<std::uint8_t>(x);

    for (int cb = 0; cb <= 255; cb += chromaStep)
    {
        for (int cr = 0; cr <= 255; cr += chromaStep)
        {
            for (int pair = 0; pair < row.width / 2; ++pair)
            {
                row.chroma[pair * 2] = static_cast<std::uint8_t>(cb);
                row.chroma[pair * 2 + 1] = static_cast<std::uint8_t>(cr);
            }
            checkNv12Row(fn, row, t);
        }
    }
}

void checkNv12OnEveryInput(Nv12RowFn fn)
{
    for (const auto& transform: kYuvTransforms)
    {
        checkNv12EveryLuma(fn, transform);

        for (int width = 2; width <= 40; ++width)
            checkNv12Row(fn, makeNv12Frame(width, 2, 0, 0), transform);
    }
}
} // namespace

auto tScalarNv12MatchesFormula = test("ESIMD/scalarNv12MatchesFormula") = []
{ checkNv12OnEveryInput(&esimd::backends::convertNv12RowToRgba_scalar); };

auto tBaselineNv12MatchesScalar = test("ESIMD/baselineNv12MatchesScalar") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkNv12OnEveryInput(&esimd::backends::convertNv12RowToRgba_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkNv12OnEveryInput(&esimd::backends::convertNv12RowToRgba_neon);
#elif defined(__wasm_simd128__)
    checkNv12OnEveryInput(&esimd::backends::convertNv12RowToRgba_wasm);
#endif
};

auto tAvx2Nv12MatchesScalar = test("ESIMD/avx2Nv12MatchesScalar") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkNv12OnEveryInput(&esimd::backends::convertNv12RowToRgba_avx2);
#endif
    }
};

auto tNv12DispatchMatchesFormula = test("ESIMD/nv12DispatchMatchesFormula") = []
{
    for (int width = 2; width <= 40; ++width)
        for (auto height: {2, 3, 4, 5, 7})
            for (auto lumaPadding: kRowPaddings)
                for (auto chromaPadding: kRowPaddings)
                {
                    const auto& transform = kYuvTransforms[width % 5];
                    const auto frame =
                        makeNv12Frame(width, height, lumaPadding, chromaPadding);
                    auto got = Pixels(width * height * 4);
                    esimd::convertNv12ToRgba(frame.luma.data(),
                                             frame.lumaBytesPerRow(),
                                             frame.chroma.data(),
                                             frame.chromaBytesPerRow(),
                                             transform,
                                             got.data(),
                                             width,
                                             height);
                    check(got == nv12Reference(frame, transform));
                }
};

auto tConvertBgraToRgbaMatchesReference =
    test("ESIMD/convertBgraToRgbaMatchesReference") = []
{
    for (auto width: kSwapSizes)
    {
        for (auto height: {0, 1, 3})
        {
            for (auto padding: kRowPaddings)
            {
                const auto bytesPerRow = width * 4 + padding;
                const auto src = makePaddedFrame(bytesPerRow, height);
                auto got = Pixels(width * height * 4);
                esimd::convertBgraToRgba(
                    src.data(), bytesPerRow, got.data(), width, height);
                check(got == bgraToRgbaReference(src, bytesPerRow, width, height));
            }
        }
    }
};

auto tMirroredCropMatchesReference = test("ESIMD/mirroredCropMatchesReference") = []
{
    for (const auto& c: kCropCases)
    {
        const auto src = makeImage(c.srcW, c.srcH);
        auto got = Pixels(c.width * c.height * 4);
        esimd::mirroredCrop(
            src.data(), c.srcW, c.x, c.y, c.width, c.height, got.data());
        check(got == mirroredCropReference(src, c));
    }
};

auto tBaselineResizeMatchesScalar = test("ESIMD/baselineResizeMatchesScalar") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkResizeAgainstScalar(&esimd::backends::resizeBilinear_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkResizeAgainstScalar(&esimd::backends::resizeBilinear_neon);
#elif defined(__wasm_simd128__)
    checkResizeAgainstScalar(&esimd::backends::resizeBilinear_wasm);
#endif
};

auto tAvx2ResizeMatchesScalar = test("ESIMD/avx2ResizeMatchesScalar") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkResizeAgainstScalar(&esimd::backends::resizeBilinear_avx2);
#endif
    }
};

auto tResizeDispatchMatchesScalar = test("ESIMD/resizeDispatchMatchesScalar") = []
{ checkResizeAgainstScalar(&esimd::resizeBilinear); };

namespace
{
using WarpFn =
    void (*)(const std::uint8_t*, int, int, const float*, std::uint8_t*, int, int);

struct WarpCase
{
    int srcW, srcH, dstW, dstH;
    float m[6];
};

// Identity, scale+translate, rotate-ish, shear, a degenerate source width, and
// odd sizes -- exercising edge clamping and the affine coordinate math.
constexpr WarpCase kWarpCases[] = {
    {16, 16, 16, 16, {1.f, 0.f, 0.f, 0.f, 1.f, 0.f}},
    {16, 16, 20, 12, {0.7f, 0.f, 1.f, 0.f, 0.7f, 1.f}},
    {16, 16, 16, 16, {0.9f, -0.3f, 2.f, 0.3f, 0.9f, 1.f}},
    {16, 16, 24, 24, {0.5f, 0.2f, 0.f, 0.1f, 0.5f, 0.f}},
    {1, 16, 8, 8, {0.f, 0.f, 0.f, 0.f, 1.f, 0.f}},
    {33, 17, 9, 21, {1.3f, 0.1f, -2.f, -0.2f, 1.1f, 3.f}},
};

Pixels runWarp(WarpFn fn, const Pixels& src, const WarpCase& c)
{
    auto dst = Pixels(c.dstW * c.dstH * 4);
    fn(src.data(), c.srcW, c.srcH, c.m, dst.data(), c.dstW, c.dstH);
    return dst;
}

void checkWarpAgainstScalar(WarpFn fn)
{
    for (const auto& c: kWarpCases)
    {
        const auto src = makeImage(c.srcW, c.srcH);
        const auto got = runWarp(fn, src, c);
        const auto oracle =
            runWarp(&esimd::backends::warpAffineInverse_scalar, src, c);
        check(got == oracle);
    }
}
} // namespace

auto tBaselineWarpMatchesScalar = test("ESIMD/baselineWarpMatchesScalar") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkWarpAgainstScalar(&esimd::backends::warpAffineInverse_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkWarpAgainstScalar(&esimd::backends::warpAffineInverse_neon);
#elif defined(__wasm_simd128__)
    checkWarpAgainstScalar(&esimd::backends::warpAffineInverse_wasm);
#endif
};

auto tAvx2WarpMatchesScalar = test("ESIMD/avx2WarpMatchesScalar") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkWarpAgainstScalar(&esimd::backends::warpAffineInverse_avx2);
#endif
    }
};

auto tWarpDispatchMatchesScalar = test("ESIMD/warpDispatchMatchesScalar") = []
{ checkWarpAgainstScalar(&esimd::warpAffineInverse); };

namespace
{
struct RoundingCase
{
    float weight;
    std::uint8_t expected;
};

// The floats around 0.5. For the one just below it, weight + 0.5f is a tie that
// rounds up to 1.f, so the pixel rule gives 1 where lround would give 0.
constexpr RoundingCase kRoundingCases[] = {
    {0x1.fffffcp-2f, 0},
    {0x1.fffffep-2f, 1},
    {0.5f, 1},
    {0x1.000002p-1f, 1},
};

// Samples between a texel of 0s and a texel of 1s, so that the blended value is
// exactly the weight. Three equal output pixels, so that a backend blending two at
// a time runs both its own store and the Scalar remainder.
void checkWarpRounding(WarpFn fn)
{
    const auto src = Pixels {0, 0, 0, 0, 1, 1, 1, 1};

    for (const auto& [weight, expected]: kRoundingCases)
    {
        const auto c = WarpCase {2, 1, 3, 1, {0.f, 0.f, weight, 0.f, 0.f, 0.f}};
        const auto got = runWarp(fn, src, c);
        check(std::all_of(got.begin(),
                          got.end(),
                          [&](std::uint8_t channel)
                          { return channel == expected; }));
    }
}
} // namespace

auto tScalarWarpRoundsAroundHalf = test("ESIMD/scalarWarpRoundsAroundHalf") = []
{ checkWarpRounding(&esimd::backends::warpAffineInverse_scalar); };

auto tBaselineWarpRoundsAroundHalf = test("ESIMD/baselineWarpRoundsAroundHalf") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkWarpRounding(&esimd::backends::warpAffineInverse_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkWarpRounding(&esimd::backends::warpAffineInverse_neon);
#elif defined(__wasm_simd128__)
    checkWarpRounding(&esimd::backends::warpAffineInverse_wasm);
#endif
};

auto tAvx2WarpRoundsAroundHalf = test("ESIMD/avx2WarpRoundsAroundHalf") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkWarpRounding(&esimd::backends::warpAffineInverse_avx2);
#endif
    }
};

auto tWarpDispatchRoundsAroundHalf = test("ESIMD/warpDispatchRoundsAroundHalf") = []
{ checkWarpRounding(&esimd::warpAffineInverse); };

using HalveBoxRowFn =
    void (*)(const std::uint8_t*, const std::uint8_t*, int, std::uint8_t*, int);

// The buffer holds no padding after the last row, so AddressSanitizer sees a read
// past it.
struct HalveBoxFrame
{
    int srcRowBytes() const { return width * channels; }
    int srcBytesPerRow() const { return srcRowBytes() + srcPadding; }
    int dstWidth() const { return std::max(1, width / 2); }
    int dstHeight() const { return std::max(1, height / 2); }
    int dstBytesPerRow() const { return dstWidth() * channels + dstPadding; }
    int dstByteCount() const { return dstBytesPerRow() * dstHeight(); }

    int width;
    int height;
    int channels;
    int srcPadding;
    int dstPadding;
    Pixels src;
};

// Mixed bytes, with runs of 0 and 255 for the extreme sums.
Pixels makeHalveBoxBytes(int byteCount)
{
    auto data = Pixels(byteCount);
    auto state = std::uint32_t {12345};
    for (auto& byte: data)
    {
        state = state * 1664525u + 1013904223u;
        const auto value = state >> 24;
        const auto kind = (state >> 16) & 7u;
        byte = static_cast<std::uint8_t>(kind == 0 ? 0 : kind == 1 ? 255 : value);
    }
    return data;
}

HalveBoxFrame makeHalveBoxFrame(
    int width, int height, int channels, int srcPadding, int dstPadding)
{
    auto frame = HalveBoxFrame {width, height, channels, srcPadding, dstPadding, {}};
    frame.src = makeHalveBoxBytes(frame.srcBytesPerRow() * (height - 1)
                                  + frame.srcRowBytes());
    return frame;
}

constexpr auto kHalveBoxGuard = 64;

// The frame with the guard before and after it, unwritten outside the pixels.
Pixels halveBoxReference(const HalveBoxFrame& frame)
{
    auto out = makeUnwritten(frame.dstByteCount() + 2 * kHalveBoxGuard);
    for (int y = 0; y < frame.dstHeight(); ++y)
        for (int x = 0; x < frame.dstWidth(); ++x)
            for (int c = 0; c < frame.channels; ++c)
            {
                const auto at = [&](int sx, int sy)
                {
                    const auto column = std::min(sx, frame.width - 1);
                    const auto row = std::min(sy, frame.height - 1);
                    return (int) frame.src[row * frame.srcBytesPerRow()
                                           + column * frame.channels + c];
                };
                const auto sum = at(x * 2, y * 2) + at(x * 2 + 1, y * 2)
                                 + at(x * 2, y * 2 + 1) + at(x * 2 + 1, y * 2 + 1);
                out[kHalveBoxGuard + y * frame.dstBytesPerRow() + x * frame.channels
                    + c] = static_cast<std::uint8_t>((sum + 2) / 4);
            }
    return out;
}

template <class Halve>
void checkHalveBox(Halve&& halve)
{
    for (int width = 1; width <= 72; ++width)
        for (auto height: {1, 2, 3, 4, 7})
            for (auto channels: {1, 2, 4})
                for (auto srcPadding: {0, 5})
                    for (auto dstPadding: {0, 3})
                    {
                        const auto frame = makeHalveBoxFrame(
                            width, height, channels, srcPadding, dstPadding);
                        auto got =
                            makeUnwritten(frame.dstByteCount() + 2 * kHalveBoxGuard);
                        halve(frame, got.data() + kHalveBoxGuard);
                        check(got == halveBoxReference(frame));
                    }
}

// Both source rows end where an unreadable page begins.
void checkHalveBoxRowStaysInside(HalveBoxRowFn fn)
{
    const auto topPage = esimd::tests::GuardedFloats {};
    const auto bottomPage = esimd::tests::GuardedFloats {};

    const auto rowAtEnd =
        [](const esimd::tests::GuardedFloats& page, const Pixels& row)
    {
        auto* end = reinterpret_cast<std::uint8_t*>(page.data() + page.size());
        std::copy(row.begin(), row.end(), end - row.size());
        return end - row.size();
    };

    for (int width = 1; width <= 72; ++width)
        for (auto channels: {1, 2, 4})
        {
            const auto rowBytes = width * channels;
            const auto row = makeHalveBoxBytes(rowBytes);
            const auto* top = rowAtEnd(topPage, row);
            const auto* bottom = rowAtEnd(bottomPage, row);

            auto got = Pixels(std::max(1, width / 2) * channels);
            auto separate = Pixels(got.size());
            fn(top, bottom, width, got.data(), channels);
            esimd::backends::halveBoxRow_scalar(
                row.data(), row.data(), width, separate.data(), channels);
            check(got == separate);
        }
}

void checkHalveBoxBackend(HalveBoxRowFn fn)
{
    checkHalveBox(
        [fn](const HalveBoxFrame& frame, std::uint8_t* dst)
        {
            const auto bottomOffset = frame.height > 1 ? frame.srcBytesPerRow() : 0;
            for (int y = 0; y < frame.dstHeight(); ++y)
            {
                const auto* top = frame.src.data() + y * 2 * frame.srcBytesPerRow();
                fn(top,
                   top + bottomOffset,
                   frame.width,
                   dst + y * frame.dstBytesPerRow(),
                   frame.channels);
            }
        });
    checkHalveBoxRowStaysInside(fn);
}

auto tScalarHalveBoxMatchesFormula = test("ESIMD/scalarHalveBoxMatchesFormula") = []
{ checkHalveBoxBackend(&esimd::backends::halveBoxRow_scalar); };

auto tBaselineHalveBoxMatchesFormula =
    test("ESIMD/baselineHalveBoxMatchesFormula") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkHalveBoxBackend(&esimd::backends::halveBoxRow_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkHalveBoxBackend(&esimd::backends::halveBoxRow_neon);
#elif defined(__wasm_simd128__)
    checkHalveBoxBackend(&esimd::backends::halveBoxRow_wasm);
#endif
};

auto tAvx2HalveBoxMatchesFormula = test("ESIMD/avx2HalveBoxMatchesFormula") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkHalveBoxBackend(&esimd::backends::halveBoxRow_avx2);
#endif
    }
};

auto tHalveBoxDispatchMatchesFormula =
    test("ESIMD/halveBoxDispatchMatchesFormula") = []
{
    checkHalveBox(
        [](const HalveBoxFrame& frame, std::uint8_t* dst)
        {
            esimd::halveBox(frame.src.data(),
                            frame.srcBytesPerRow(),
                            frame.width,
                            frame.height,
                            dst,
                            frame.dstBytesPerRow(),
                            frame.channels);
        });
};

auto tResizeIdentityReturnsSource = test("ESIMD/resizeIdentityReturnsSource") = []
{
    // Same-size bilinear with half-pixel centers samples each pixel exactly, so
    // every backend must return the source untouched.
    const ResizeCase cases[] = {{5, 4, 5, 4}, {16, 9, 16, 9}};
    for (const auto& c: cases)
    {
        const auto src = makeImage(c.srcW, c.srcH);
        auto dst = Pixels(src.size());
        esimd::resizeBilinear(
            src.data(), c.srcW, c.srcH, dst.data(), c.dstW, c.dstH);
        check(dst == src);
    }
};

namespace
{
// A length that is not a multiple of any backend's vector width, to exercise the
// scalar tail. Integer-valued data keeps every result exact (so the comparison
// is fusion-agnostic for multiplyAdd).
constexpr int kArrayCount = 1003;

EA::Vector<float> ramp(int stride, int offset)
{
    auto v = EA::Vector<float>(kArrayCount);
    for (int i = 0; i < kArrayCount; ++i)
        v[i] = static_cast<float>((i % stride) + offset);
    return v;
}
} // namespace

auto tArrayAddMatchesReference = test("ESIMD/arrayAddMatchesReference") = []
{
    const auto a = ramp(17, 1);
    const auto b = ramp(23, 0);
    auto out = EA::Vector<float>(kArrayCount);
    esimd::add(a.data(), b.data(), out.data(), kArrayCount);
    for (int i = 0; i < kArrayCount; ++i)
        check(out[i] == a[i] + b[i]);
};

auto tArraySubtractMatchesReference =
    test("ESIMD/arraySubtractMatchesReference") = []
{
    const auto a = ramp(29, 5);
    const auto b = ramp(13, 0);
    auto out = EA::Vector<float>(kArrayCount);
    esimd::subtract(a.data(), b.data(), out.data(), kArrayCount);
    for (int i = 0; i < kArrayCount; ++i)
        check(out[i] == a[i] - b[i]);
};

auto tArrayMultiplyMatchesReference =
    test("ESIMD/arrayMultiplyMatchesReference") = []
{
    const auto a = ramp(11, 0);
    const auto b = ramp(7, 1);
    auto out = EA::Vector<float>(kArrayCount);
    esimd::multiply(a.data(), b.data(), out.data(), kArrayCount);
    for (int i = 0; i < kArrayCount; ++i)
        check(out[i] == a[i] * b[i]);
};

auto tArrayMultiplyByScalarMatches =
    test("ESIMD/arrayMultiplyByScalarMatchesReference") = []
{
    const auto a = ramp(19, 2);
    auto out = EA::Vector<float>(kArrayCount);
    esimd::multiplyByScalar(a.data(), 3.f, out.data(), kArrayCount);
    for (int i = 0; i < kArrayCount; ++i)
        check(out[i] == a[i] * 3.f);
};

auto tArrayMultiplyAddMatchesReference =
    test("ESIMD/arrayMultiplyAddMatchesReference") = []
{
    const auto a = ramp(11, 0);
    const auto b = ramp(7, 1);
    const auto c = ramp(5, 0);
    auto out = EA::Vector<float>(kArrayCount);
    esimd::multiplyAdd(a.data(), b.data(), c.data(), out.data(), kArrayCount);
    for (int i = 0; i < kArrayCount; ++i)
        check(out[i] == a[i] * b[i] + c[i]);
};

auto tArrayMultiplyAddScalarMatchesReference =
    test("ESIMD/arrayMultiplyAddScalarMatchesReference") = []
{
    const auto a = ramp(11, 0);
    const auto c = ramp(5, 0);
    auto out = EA::Vector<float>(kArrayCount);
    esimd::multiplyAdd(a.data(), 3.f, c.data(), out.data(), kArrayCount);
    for (int i = 0; i < kArrayCount; ++i)
        check(out[i] == a[i] * 3.f + c[i]);
};

// out == c is the accumulate-in-place shape the docs promise (out[i] += a[i]*b).
auto tArrayMultiplyAddScalarAccumulatesInPlace =
    test("ESIMD/arrayMultiplyAddScalarAccumulatesInPlace") = []
{
    const auto a = ramp(11, 0);
    const auto before = ramp(5, 0);
    auto out = before;
    esimd::multiplyAdd(a.data(), 2.f, out.data(), out.data(), kArrayCount);
    for (int i = 0; i < kArrayCount; ++i)
        check(out[i] == before[i] + a[i] * 2.f);
};

// t = 0.25 keeps every intermediate exactly representable, so the comparison
// stays exact whether or not the compiler contracts the multiply-add.
auto tArrayLerpMatchesReference = test("ESIMD/arrayLerpMatchesReference") = []
{
    const auto a = ramp(17, 1);
    const auto b = ramp(23, 0);
    auto out = EA::Vector<float>(kArrayCount);
    esimd::lerp(a.data(), b.data(), 0.25f, out.data(), kArrayCount);
    for (int i = 0; i < kArrayCount; ++i)
        check(out[i] == a[i] + 0.25f * (b[i] - a[i]));
};

namespace
{
struct ArrayOp
{
    int inputs;
    void (*run)(const std::array<const float*, 3>& in, float* out, int count);
};

const ArrayOp kArrayOps[] = {
    {2, [](auto& in, auto* out, int n) { esimd::add(in[0], in[1], out, n); }},
    {2, [](auto& in, auto* out, int n) { esimd::subtract(in[0], in[1], out, n); }},
    {2, [](auto& in, auto* out, int n) { esimd::multiply(in[0], in[1], out, n); }},
    {1,
     [](auto& in, auto* out, int n)
     { esimd::multiplyByScalar(in[0], 0.7071f, out, n); }},
    {3,
     [](auto& in, auto* out, int n)
     { esimd::multiplyAdd(in[0], in[1], in[2], out, n); }},
    {2,
     [](auto& in, auto* out, int n)
     { esimd::multiplyAdd(in[0], 0.7071f, in[1], out, n); }},
    {2, [](auto& in, auto* out, int n) { esimd::lerp(in[0], in[1], 0.3f, out, n); }},
};

constexpr int kArrayOpCounts[] = {
    0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1000};

// Values that round in every operation, so a fused result would differ.
EA::Vector<float> roundingValues(int count, int seed)
{
    auto v = EA::Vector<float>(count);
    for (int i = 0; i < count; ++i)
        v[i] = static_cast<float>((i * 7919 + seed * 104729) % 20011 - 10005) / 97.f;
    return v;
}

bool sameBits(const EA::Vector<float>& a, const EA::Vector<float>& b)
{
    return a.size() == b.size()
           && std::memcmp(a.data(), b.data(), sizeof(float) * a.size()) == 0;
}
} // namespace

// Every choice of inputs that are also the output, at aligned and unaligned
// starts. Comparing the whole buffer also catches a write outside the range.
auto tArrayOpsInPlaceMatchSeparateOutput =
    test("ESIMD/arrayOpsInPlaceMatchSeparateOutput") = []
{
    for (const auto& op: kArrayOps)
        for (auto count: kArrayOpCounts)
            for (auto start: {0, 1, 2, 3})
                for (auto inPlace = 1; inPlace < 1 << op.inputs; ++inPlace)
                {
                    const auto size = start + count + 4;
                    const auto original = roundingValues(size, 0);
                    const EA::Vector<float> others[] = {roundingValues(size, 1),
                                                        roundingValues(size, 2),
                                                        roundingValues(size, 3)};
                    auto got = original;
                    auto expected = original;
                    auto aliased = std::array<const float*, 3> {};
                    auto separate = std::array<const float*, 3> {};

                    for (auto input = 0; input < op.inputs; ++input)
                    {
                        const auto isOutput = (inPlace >> input & 1) != 0;
                        const auto* other = others[input].data() + start;
                        aliased[input] = isOutput ? got.data() + start : other;
                        separate[input] = isOutput ? original.data() + start : other;
                    }

                    op.run(aliased, got.data() + start, count);
                    op.run(separate, expected.data() + start, count);
                    check(sameBits(got, expected));
                }
};

// The oracle runs the same layout one element at a time, which fixes the order
// that a partial overlap depends on.
auto tArrayOpsPartialOverlapRunsInOrder =
    test("ESIMD/arrayOpsPartialOverlapRunsInOrder") = []
{
    constexpr auto margin = 32;
    constexpr int offsets[] = {-17, -5, -4, -1, 0, 1, 3, 4, 16};

    for (const auto& op: kArrayOps)
        for (auto count: {5, 16, 33, 100})
            for (auto first: offsets)
                for (auto second: offsets)
                {
                    const auto original = roundingValues(count + 2 * margin, 0);
                    const auto third = roundingValues(count, 1);
                    auto got = original;
                    auto expected = original;

                    const auto run = [&](EA::Vector<float>& buffer, int from, int n)
                    {
                        auto* out = buffer.data() + margin + from;
                        op.run({out + first, out + second, third.data() + from},
                               out,
                               n);
                    };

                    run(got, 0, count);
                    for (auto i = 0; i < count; ++i)
                        run(expected, i, 1);

                    check(sameBits(got, expected));
                }
};

// Integer-valued data keeps the double accumulation exact regardless of the
// four-lane interleave, so the comparison against a sequential sum is exact.
auto tArraySumOfSquaresMatchesReference =
    test("ESIMD/arraySumOfSquaresMatchesReference") = []
{
    const auto a = ramp(17, -8); // mixed signs
    auto expected = 0.0;
    for (int i = 0; i < kArrayCount; ++i)
        expected += (double) a[i] * (double) a[i];

    check(esimd::sumOfSquares(a.data(), kArrayCount) == expected);
    check(esimd::sumOfSquares(a.data(), 0) == 0.0);

    // Counts around the four-lane width exercise the tail loop.
    for (auto count: {1, 2, 3, 4, 5, 7, 8, 9})
    {
        auto partial = 0.0;
        for (int i = 0; i < count; ++i)
            partial += (double) a[i] * (double) a[i];
        check(esimd::sumOfSquares(a.data(), count) == partial);
    }
};

auto tArrayPeakAbsMatchesReference = test("ESIMD/arrayPeakAbsMatchesReference") = []
{
    auto a = ramp(29, -14); // mixed signs; peak is a negative value's magnitude
    check(esimd::peakAbs(a.data(), kArrayCount) == 14.f);
    check(esimd::peakAbs(a.data(), 0) == 0.f);

    // The peak can land in any lane, including the tail.
    a[kArrayCount - 1] = -99.f;
    check(esimd::peakAbs(a.data(), kArrayCount) == 99.f);
    a[2] = 200.f;
    check(esimd::peakAbs(a.data(), kArrayCount) == 200.f);
};

// The buffer-level helpers in Ops.h: each forwards to the raw primitive, in
// place on its first argument.
auto tOpsHelpersForwardToPrimitives =
    test("ESIMD/opsHelpersForwardToPrimitives") = []
{
    const auto a = ramp(17, 1);
    const auto b = ramp(23, 0);

    auto dst = a;
    esimd::add(dst, b);
    for (int i = 0; i < kArrayCount; ++i)
        check(dst[i] == a[i] + b[i]);

    dst = a;
    esimd::subtract(dst, b);
    for (int i = 0; i < kArrayCount; ++i)
        check(dst[i] == a[i] - b[i]);

    dst = a;
    esimd::multiply(dst, b);
    for (int i = 0; i < kArrayCount; ++i)
        check(dst[i] == a[i] * b[i]);

    dst = a;
    esimd::multiply(dst, 3.f);
    for (int i = 0; i < kArrayCount; ++i)
        check(dst[i] == a[i] * 3.f);

    dst = a;
    esimd::multiplyAdd(dst, b, 2.f);
    for (int i = 0; i < kArrayCount; ++i)
        check(dst[i] == a[i] + b[i] * 2.f);

    dst = a;
    esimd::multiplyAdd(dst, a, b);
    for (int i = 0; i < kArrayCount; ++i)
        check(dst[i] == a[i] + a[i] * b[i]);

    dst = a;
    esimd::lerp(dst, b, 0.25f);
    for (int i = 0; i < kArrayCount; ++i)
        check(dst[i] == a[i] + 0.25f * (b[i] - a[i]));

    check(esimd::sumOfSquares(a) == esimd::sumOfSquares(a.data(), kArrayCount));
    check(esimd::peakAbs(a) == esimd::peakAbs(a.data(), kArrayCount));
};

// Mismatched sizes process the common prefix and never touch the tail.
auto tOpsHelpersStopAtShortestBuffer =
    test("ESIMD/opsHelpersStopAtShortestBuffer") = []
{
    const auto a = ramp(17, 1);
    auto shorter = EA::Vector<float>(kArrayCount / 2);
    for (int i = 0; i < shorter.size(); ++i)
        shorter[i] = 1.f;

    auto dst = a;
    esimd::add(dst, shorter);
    for (int i = 0; i < kArrayCount; ++i)
        check(dst[i] == (i < kArrayCount / 2 ? a[i] + 1.f : a[i]));
};

// Ops.h's concepts are container-agnostic: EA::Array (fixed size), EA::Span
// (a view, mutable and const) and a Span's subviews all satisfy them, and the
// int sizes they report drive the primitives directly.
auto tOpsHelpersAcceptArraysAndSpans =
    test("ESIMD/opsHelpersAcceptArraysAndSpans") = []
{
    auto gains = EA::Array<float, 4> {1.f, 2.f, 3.f, 4.f};
    const auto factors = EA::Array<float, 4> {2.f, 2.f, 4.f, 4.f};
    esimd::multiply(gains, factors);
    check(gains[0] == 2.f);
    check(gains[1] == 4.f);
    check(gains[2] == 12.f);
    check(gains[3] == 16.f);
    check(esimd::peakAbs(gains) == 16.f);

    auto storage = ramp(17, 1);
    const auto original = storage;
    const auto whole = EA::Span<float> {storage};
    check(esimd::peakAbs(whole) == esimd::peakAbs(storage));
    check(esimd::sumOfSquares(EA::Span<const float> {storage})
          == esimd::sumOfSquares(storage));

    // A subview bounds the work: only its own prefix of the buffer changes.
    auto head = whole.first(8);
    esimd::multiply(head, 2.f);
    for (int i = 0; i < storage.size(); ++i)
        check(storage[i] == (i < 8 ? original[i] * 2.f : original[i]));

    esimd::subtract(storage, EA::Span<const float> {head});
    for (int i = 0; i < storage.size(); ++i)
        check(storage[i] == (i < 8 ? 0.f : original[i]));
};

// --- Byte scanning ---

namespace
{
using ScanFn = int (*)(const std::uint8_t*, int, const esimd::ByteClass&);
using Bytes = EA::Vector<std::uint8_t>;

struct ScanBackend
{
    const char* name;
    ScanFn findFirst;
    ScanFn findFirstNot;
    ScanFn countOf;
};

// Every backend the running CPU can execute. The scalar one is the oracle the
// others are held to, and it is listed too so the test also runs it against
// the independent reference below.
EA::Vector<ScanBackend> scanBackends()
{
    auto backends = EA::Vector<ScanBackend> {};
    backends.add({"scalar",
                  &esimd::backends::findFirst_scalar,
                  &esimd::backends::findFirstNot_scalar,
                  &esimd::backends::countOf_scalar});
#if defined(__x86_64__) || defined(_M_X64)
    backends.add({"sse2",
                  &esimd::backends::findFirst_sse2,
                  &esimd::backends::findFirstNot_sse2,
                  &esimd::backends::countOf_sse2});
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        backends.add({"avx2",
                      &esimd::backends::findFirst_avx2,
                      &esimd::backends::findFirstNot_avx2,
                      &esimd::backends::countOf_avx2});
#endif
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    backends.add({"neon",
                  &esimd::backends::findFirst_neon,
                  &esimd::backends::findFirstNot_neon,
                  &esimd::backends::countOf_neon});
#elif defined(__wasm_simd128__)
    backends.add({"wasm",
                  &esimd::backends::findFirst_wasm,
                  &esimd::backends::findFirstNot_wasm,
                  &esimd::backends::countOf_wasm});
#endif
    return backends;
}

// Classes covering every feature of a ByteClass: single values, the full
// eight-value capacity, one and two ranges, a value/range mix, the open-ended
// builders, and the empty class.
EA::Vector<esimd::ByteClass> scanClasses()
{
    using namespace esimd;
    auto classes = EA::Vector<ByteClass> {};
    classes.add(ByteClass {});
    classes.add('"');
    classes.add(anyOf('"', '\\') | below(0x20));
    classes.add(anyOf(' ', '\t', '\n', '\r'));
    classes.add(anyOf(1, 2, 3, 4, 5, 6, 7, 8));
    classes.add(inRange('0', '9'));
    classes.add(inRange('a', 'z') | inRange('A', 'Z'));
    classes.add(inRange('0', '9') | anyOf('.', 'e', 'E', '+', '-'));
    classes.add(above(0x7F));
    classes.add(below(1));
    classes.add(above(254));
    classes.add(inRange(0, 255));
    return classes;
}

// The reference the scalar backend is held to: ByteClass::contains, byte by byte.
int referenceFindFirst(const Bytes& data, const esimd::ByteClass& cls, bool negate)
{
    for (int i = 0; i < data.size(); ++i)
        if (cls.contains(data[i]) != negate)
            return i;
    return data.size();
}

int referenceCountOf(const Bytes& data, const esimd::ByteClass& cls)
{
    auto total = 0;
    for (int i = 0; i < data.size(); ++i)
        total += cls.contains(data[i]) ? 1 : 0;
    return total;
}

// A buffer walking through every byte value, so each class sees members and
// non-members in every lane position.
Bytes makeScanBytes(int count)
{
    auto data = Bytes(count);
    for (int i = 0; i < count; ++i)
        data[i] = static_cast<std::uint8_t>((i * 37 + 11) & 0xFF);
    return data;
}

Bytes filledBytes(int count, int value)
{
    auto data = Bytes(count);
    for (int i = 0; i < count; ++i)
        data[i] = static_cast<std::uint8_t>(value);
    return data;
}

// Some byte in / not in the class, or -1 when there is none.
int someByte(const esimd::ByteClass& cls, bool inside)
{
    for (int b = 0; b < 256; ++b)
        if (cls.contains(static_cast<std::uint8_t>(b)) == inside)
            return b;
    return -1;
}

// Lengths that straddle every lane width (16 and 32) and the scalar tail.
constexpr int kScanSizes[] = {
    0, 1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 100, 257};

void checkScanBackendAgainstScalar(const ScanBackend& backend)
{
    for (const auto& cls: scanClasses())
    {
        for (auto size: kScanSizes)
        {
            const auto data = makeScanBytes(size);
            check(backend.findFirst(data.data(), size, cls)
                  == esimd::backends::findFirst_scalar(data.data(), size, cls));
            check(backend.findFirstNot(data.data(), size, cls)
                  == esimd::backends::findFirstNot_scalar(data.data(), size, cls));
            check(backend.countOf(data.data(), size, cls)
                  == esimd::backends::countOf_scalar(data.data(), size, cls));
        }

        // A single hit planted at every position of a hit-free buffer (and no
        // hit at all): the answer must be exactly that position on every lane.
        const auto inside = someByte(cls, true);
        const auto outside = someByte(cls, false);
        if (inside < 0 || outside < 0)
            continue;

        constexpr auto size = 70;
        for (auto hit = 0; hit <= size; ++hit)
        {
            auto data = filledBytes(size, outside);
            if (hit < size)
                data[hit] = static_cast<std::uint8_t>(inside);
            check(backend.findFirst(data.data(), size, cls) == hit);
            check(backend.countOf(data.data(), size, cls) == (hit < size ? 1 : 0));

            auto inverse = filledBytes(size, inside);
            if (hit < size)
                inverse[hit] = static_cast<std::uint8_t>(outside);
            check(backend.findFirstNot(inverse.data(), size, cls) == hit);
        }
    }
}
} // namespace

auto tByteClassBuilders = test("ESIMD/byteClassBuilders") = []
{
    using namespace esimd;

    const auto quoteOrEscape = anyOf('"', '\\');
    check(quoteOrEscape.contains('"'));
    check(quoteOrEscape.contains('\\'));
    check(!quoteOrEscape.contains('a'));

    const ByteClass single = '"';
    check(single.contains('"'));
    check(!single.contains('\''));

    const auto control = below(0x20);
    check(control.contains(0));
    check(control.contains(0x1F));
    check(!control.contains(0x20));

    const auto nonAscii = above(0x7F);
    check(!nonAscii.contains(0x7F));
    check(nonAscii.contains(0x80));
    check(nonAscii.contains(0xFF));

    const auto digits = inRange('0', '9');
    check(digits.contains('0'));
    check(digits.contains('9'));
    check(!digits.contains('/'));
    check(!digits.contains(':'));

    // A union keeps every member of both sides, values and ranges alike.
    const auto stringSpecial = quoteOrEscape | control;
    check(stringSpecial.contains('"'));
    check(stringSpecial.contains('\n'));
    check(!stringSpecial.contains('x'));

    const auto letters = inRange('a', 'z') | inRange('A', 'Z');
    check(letters.contains('a'));
    check(letters.contains('Z'));
    check(!letters.contains('5'));

    // A high byte as a (possibly signed) char still lands on its byte value.
    const auto leadByte = anyOf('\xC4');
    check(leadByte.contains(0xC4));

    check(!ByteClass {}.contains(0));
    check(!ByteClass {}.contains(0xFF));
};

auto tScalarScanMatchesReference = test("ESIMD/scalarScanMatchesReference") = []
{
    for (const auto& cls: scanClasses())
    {
        for (auto size: kScanSizes)
        {
            const auto data = makeScanBytes(size);
            check(esimd::backends::findFirst_scalar(data.data(), size, cls)
                  == referenceFindFirst(data, cls, false));
            check(esimd::backends::findFirstNot_scalar(data.data(), size, cls)
                  == referenceFindFirst(data, cls, true));
            check(esimd::backends::countOf_scalar(data.data(), size, cls)
                  == referenceCountOf(data, cls));
        }
    }
};

auto tEveryScanBackendMatchesScalar =
    test("ESIMD/everyScanBackendMatchesScalar") = []
{
    for (const auto& backend: scanBackends())
        checkScanBackendAgainstScalar(backend);
};

auto tScanDispatchMatchesScalar = test("ESIMD/scanDispatchMatchesScalar") = []
{
    const auto data = makeScanBytes(1001);
    for (const auto& cls: scanClasses())
    {
        check(esimd::findFirst(data.data(), data.size(), cls)
              == esimd::backends::findFirst_scalar(data.data(), data.size(), cls));
        check(
            esimd::findFirstNot(data.data(), data.size(), cls)
            == esimd::backends::findFirstNot_scalar(data.data(), data.size(), cls));
        check(esimd::countOf(data.data(), data.size(), cls)
              == esimd::backends::countOf_scalar(data.data(), data.size(), cls));
    }
};

// The byte helpers in Ops.h accept any contiguous buffer of a byte-like type
// and report positions into it, with an optional start offset.
auto tOpsByteHelpersAcceptStringsAndBuffers =
    test("ESIMD/opsByteHelpersAcceptStringsAndBuffers") = []
{
    using namespace esimd;
    static constexpr auto stringSpecial = anyOf('"', '\\') | below(0x20);
    static constexpr auto whitespace = anyOf(' ', '\t', '\n', '\r');

    const auto text = std::string {"  \t\"hello\\world\"\n  tail"};
    const auto view = std::string_view {text};

    check(findFirst(text, '"') == 3);
    check(findFirst(view, stringSpecial) == 2); // the tab is a control char
    check(findFirst(view, stringSpecial, 4) == 9);
    check(findFirst(view, stringSpecial, 10) == 15);
    check(findFirst(view, stringSpecial, 16) == 16);
    check(findFirst(view, stringSpecial, 17) == view.size());
    check(findFirst(view, stringSpecial, 10'000) == view.size());
    check(findFirst(view, stringSpecial, -5) == 2);

    check(findFirstNot(view, whitespace) == 3);
    check(findFirstNot(view, whitespace, 16) == 19);
    check(findFirstNot(std::string_view {"   "}, whitespace) == 3);

    check(contains(view, '\\'));
    check(!contains(view, '!'));
    check(allOf(view, below(0x80)));
    check(!allOf(view, whitespace));
    check(allOf(std::string_view {}, whitespace));
    check(countOf(view, '"') == 2);
    check(countOf(view, whitespace) == 6);

    // Unsigned bytes, signed chars, std::byte and a Span all qualify.
    auto raw = EA::Vector<std::uint8_t> {0x41, 0xC4, 0xA0, 0x42};
    check(findFirst(raw, above(0x7F)) == 1);
    check(countOf(raw, above(0x7F)) == 2);
    check(!allOf(raw, below(0x80)));

    const auto chars = std::vector<char> {'a', 'b', '\n', 'c'};
    check(findFirst(chars, '\n') == 2);

    const auto bytes = std::vector<std::byte> {std::byte {1}, std::byte {9}};
    check(findFirst(bytes, 9) == 1);

    const auto span = EA::Span<const std::uint8_t> {raw};
    check(findFirst(span, 0x42) == 3);
    check(findFirst(span.first(2), 0x42) == 2);
};

// --- Byte masking ---

namespace
{
using XorFn = void (*)(const std::uint8_t*, const std::uint8_t*, std::uint8_t*, int);

// Four different bytes, so that a key in the wrong order or phase shows.
constexpr std::uint8_t kXorKey[] = {0x37, 0xFA, 0x21, 0x8D};
constexpr auto kXorGuard = 64;

Bytes makeXorBytes(int count)
{
    auto data = Bytes(count);
    for (int i = 0; i < count; ++i)
        data[i] = static_cast<std::uint8_t>(i * 37 + (i >> 8) * 11 + 5);
    return data;
}

// `buffer` with `count` bytes from `source` on, masked, written from `target` on.
Bytes xorReference(
    const Bytes& input, int source, const Bytes& buffer, int target, int count)
{
    auto expected = buffer;
    for (int i = 0; i < count; ++i)
        expected[target + i] =
            static_cast<std::uint8_t>(input[source + i] ^ kXorKey[i % 4]);
    return expected;
}

// Whole buffers are compared, so a write outside the range fails as well.
void checkXorAt(XorFn fn, int count, int sourceOffset, int targetOffset)
{
    const auto source = kXorGuard + sourceOffset;
    const auto target = kXorGuard + targetOffset;
    const auto input = makeXorBytes(source + count + kXorGuard);

    auto separate = Bytes(target + count + kXorGuard);
    std::fill(separate.begin(), separate.end(), std::uint8_t {0xA5});
    const auto expected = xorReference(input, source, separate, target, count);
    fn(input.data() + source, kXorKey, separate.data() + target, count);
    check(separate == expected);

    auto inPlace = input;
    fn(inPlace.data() + source, kXorKey, inPlace.data() + source, count);
    check(inPlace == xorReference(input, source, input, source, count));
}

// Exactly sized heap buffers, so that AddressSanitizer sees any access outside.
void checkXorInExactBuffers(XorFn fn, int count)
{
    const auto input = makeXorBytes(count);
    const auto key = std::vector<std::uint8_t>(kXorKey, kXorKey + 4);
    auto output = Bytes(count);
    fn(input.data(), key.data(), output.data(), count);
    check(output == xorReference(input, 0, output, 0, count));
}

void checkXorAgainstNaive(XorFn fn)
{
    for (int count = 0; count <= 300; ++count)
    {
        checkXorInExactBuffers(fn, count);
        for (int offset: {0, 1, 2, 3, 5, 8, 17, 31})
        {
            checkXorAt(fn, count, offset, 0);
            checkXorAt(fn, count, 0, offset);
            checkXorAt(fn, count, offset, offset);
        }
    }

    checkXorAt(fn, 1'000'003, 1, 6);
}
} // namespace

auto tScalarXorMatchesNaive = test("ESIMD/scalarXorRepeatingKeyMatchesNaive") = []
{ checkXorAgainstNaive(&esimd::backends::xorRepeatingKey_scalar); };

auto tBaselineXorMatchesNaive =
    test("ESIMD/baselineXorRepeatingKeyMatchesNaive") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkXorAgainstNaive(&esimd::backends::xorRepeatingKey_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkXorAgainstNaive(&esimd::backends::xorRepeatingKey_neon);
#elif defined(__wasm_simd128__)
    checkXorAgainstNaive(&esimd::backends::xorRepeatingKey_wasm);
#endif
};

auto tAvx2XorMatchesNaive = test("ESIMD/avx2XorRepeatingKeyMatchesNaive") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkXorAgainstNaive(&esimd::backends::xorRepeatingKey_avx2);
#endif
    }
};

auto tXorDispatchMatchesNaive =
    test("ESIMD/xorRepeatingKeyDispatchMatchesNaive") = []
{ checkXorAgainstNaive(&esimd::xorRepeatingKey); };

auto tXorMatchesRfc6455Example =
    test("ESIMD/xorRepeatingKeyMatchesRfc6455Example") = []
{
    auto frame = std::string {"\x81\x85\x37\xfa\x21\x3d"
                              "Hello"};
    const auto key = std::string {"\x37\xfa\x21\x3d"};

    esimd::xorRepeatingKey(frame, key, 6);
    check(frame == "\x81\x85\x37\xfa\x21\x3d\x7f\x9f\x4d\x51\x58");

    esimd::xorRepeatingKey(frame, key, 100);
    check(frame == "\x81\x85\x37\xfa\x21\x3d\x7f\x9f\x4d\x51\x58");

    auto payload = std::string {"\x7f\x9f\x4d\x51\x58"};
    esimd::xorRepeatingKey(payload,
                           EA::Array<std::uint8_t, 4> {0x37, 0xFA, 0x21, 0x3D});
    check(payload == "Hello");
};

// --- Interpolated read ---

namespace
{
using ReadInterpolatedFn = void (*)(const float*, double, double, float*, int);

constexpr double kReadSteps[] = {0.0, 0.25, 0.5, 1.0, 1.0594631, 2.0, 3.7};

// The last one has a fraction that rounds up to 1 in single precision.
constexpr double kReadPositions[] = {0.0, 0.25, 1.0 / 3.0, 5.75, 2.9999999999};

int readExtent(double position, double step, int count)
{
    return count == 0 ? 0 : static_cast<int>(position + (count - 1) * step) + 2;
}

void fillReadSource(float* data, int size)
{
    for (int i = 0; i < size; ++i)
        data[i] = static_cast<float>((i * 37 + 11) % 1009 - 504) * 0.0137f;
}

// The volatile products keep the compiler from fusing them with the sums.
float interpolatedReference(const float* in, double position, double step, int i)
{
    const volatile double offset = i * step;
    const auto p = position + offset;
    const auto index = static_cast<int>(p);
    const auto fraction = static_cast<float>(p - index);
    const volatile float delta = (in[index + 1] - in[index]) * fraction;
    return in[index] + delta;
}

void checkReadAt(
    ReadInterpolatedFn fn, const float* in, double position, double step, int count)
{
    constexpr auto untouched = 12345.f;
    auto got = std::vector<float>(static_cast<std::size_t>(count) + 1, untouched);
    auto oracle = got;
    auto reference = got;

    fn(in, position, step, got.data(), count);
    esimd::backends::readInterpolated_scalar(
        in, position, step, oracle.data(), count);
    for (int i = 0; i < count; ++i)
        reference[static_cast<std::size_t>(i)] =
            interpolatedReference(in, position, step, i);

    const auto bytes = got.size() * sizeof(float);
    check(std::memcmp(got.data(), oracle.data(), bytes) == 0);
    check(std::memcmp(got.data(), reference.data(), bytes) == 0);
}

// The samples end where one unreadable page begins, and then start where another
// one ends.
void checkReadInGuardedMemory(ReadInterpolatedFn fn,
                              const esimd::tests::GuardedFloats& page)
{
    for (auto step: kReadSteps)
        for (auto position: kReadPositions)
            for (int count = 0; count <= 70; ++count)
            {
                const auto extent = readExtent(position, step, count);
                checkReadAt(
                    fn, page.data() + page.size() - extent, position, step, count);
                checkReadAt(fn, page.data(), position, step, count);
            }
}

// Exactly sized heap buffers, so that AddressSanitizer sees any read past the end.
void checkReadInExactBuffer(ReadInterpolatedFn fn,
                            double position,
                            double step,
                            int count)
{
    const auto extent = readExtent(position, step, count);
    auto source = std::vector<float>(static_cast<std::size_t>(extent));
    fillReadSource(source.data(), extent);
    checkReadAt(fn, source.data(), position, step, count);
}

void checkReadInterpolated(ReadInterpolatedFn fn)
{
    const auto page = esimd::tests::GuardedFloats {};
    fillReadSource(page.data(), page.size());
    checkReadInGuardedMemory(fn, page);

    for (auto step: kReadSteps)
    {
        for (int count: {1, 7, 8, 9, 70})
            checkReadInExactBuffer(fn, 0.25, step, count);

        checkReadInExactBuffer(fn, 100'000.3, step, 100'003);
    }
}
} // namespace

auto tScalarReadInterpolated =
    test("ESIMD/scalarReadInterpolatedMatchesReference") = []
{ checkReadInterpolated(&esimd::backends::readInterpolated_scalar); };

auto tBaselineReadInterpolated =
    test("ESIMD/baselineReadInterpolatedMatchesScalar") = []
{
#if defined(__x86_64__) || defined(_M_X64)
    checkReadInterpolated(&esimd::backends::readInterpolated_sse2);
#elif defined(__aarch64__) || defined(_M_ARM64)
    checkReadInterpolated(&esimd::backends::readInterpolated_neon);
#elif defined(__wasm_simd128__)
    checkReadInterpolated(&esimd::backends::readInterpolated_wasm);
#endif
};

auto tAvx2ReadInterpolated = test("ESIMD/avx2ReadInterpolatedMatchesScalar") = []
{
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        checkReadInterpolated(&esimd::backends::readInterpolated_avx2);
#endif
    }
};

auto tReadInterpolatedDispatch =
    test("ESIMD/readInterpolatedDispatchMatchesScalar") = []
{ checkReadInterpolated(&esimd::readInterpolated); };

// --- Math functions ---

namespace
{
using MathFn = void (*)(const float*, float*, int);
using Floats = EA::Vector<float>;

// One math function: the scalar oracle, every other backend the running CPU
// can execute (the dispatched entry point last), the double-precision
// reference and the bounds ESIMD.h documents. A result within `absoluteBound`
// of the exact value is not held to `ulpBound`.
struct MathFunction
{
    const char* name;
    MathFn scalar;
    double (*reference)(double);
    double ulpBound;
    double absoluteBound = 0.0;
    EA::Vector<MathFn> backends = {};
};

void addBackend(EA::Vector<MathFunction>& functions,
                std::initializer_list<MathFn> perFunction)
{
    auto i = 0;
    for (auto fn: perFunction)
        functions[i++].backends.add(fn);
}

EA::Vector<MathFunction> mathFunctions()
{
    using namespace esimd::backends;

    auto functions = EA::Vector<MathFunction> {};
    functions.add({"exp", &exp_scalar, [](double x) { return std::exp(x); }, 1.0});
    functions.add(
        {"exp2", &exp2_scalar, [](double x) { return std::exp2(x); }, 1.25});
    functions.add({"log", &log_scalar, [](double x) { return std::log(x); }, 1.0});
    functions.add(
        {"log2", &log2_scalar, [](double x) { return std::log2(x); }, 1.5});
    functions.add(
        {"log10", &log10_scalar, [](double x) { return std::log10(x); }, 0.52});
    functions.add({"sin", &sin_scalar, [](double x) { return std::sin(x); }, 1.3});
    functions.add({"cos", &cos_scalar, [](double x) { return std::cos(x); }, 1.3});
    functions.add({"tan", &tan_scalar, [](double x) { return std::tan(x); }, 2.0});
    functions.add(
        {"atan", &atan_scalar, [](double x) { return std::atan(x); }, 1.5});
    functions.add(
        {"tanh", &tanh_scalar, [](double x) { return std::tanh(x); }, 1.35});
    functions.add({"fastSin",
                   &fastSin_scalar,
                   [](double x) { return std::sin(x); },
                   3.7,
                   1e-9});
    functions.add({"fastCos",
                   &fastCos_scalar,
                   [](double x) { return std::cos(x); },
                   0.0,
                   2.3e-7});

#if defined(__x86_64__) || defined(_M_X64)
    addBackend(functions,
               {&exp_sse2,
                &exp2_sse2,
                &log_sse2,
                &log2_sse2,
                &log10_sse2,
                &sin_sse2,
                &cos_sse2,
                &tan_sse2,
                &atan_sse2,
                &tanh_sse2,
                &fastSin_sse2,
                &fastCos_sse2});
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        addBackend(functions,
                   {&exp_avx2,
                    &exp2_avx2,
                    &log_avx2,
                    &log2_avx2,
                    &log10_avx2,
                    &sin_avx2,
                    &cos_avx2,
                    &tan_avx2,
                    &atan_avx2,
                    &tanh_avx2,
                    &fastSin_avx2,
                    &fastCos_avx2});
#endif
    }
    if (esimd::tests::canTestAvx512())
    {
#if defined(ESIMD_HAS_AVX512)
        addBackend(functions,
                   {&exp_avx512,
                    &exp2_avx512,
                    &log_avx512,
                    &log2_avx512,
                    &log10_avx512,
                    &sin_avx512,
                    &cos_avx512,
                    &tan_avx512,
                    &atan_avx512,
                    &tanh_avx512,
                    &fastSin_avx512,
                    &fastCos_avx512});
#endif
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    addBackend(functions,
               {&exp_neon,
                &exp2_neon,
                &log_neon,
                &log2_neon,
                &log10_neon,
                &sin_neon,
                &cos_neon,
                &tan_neon,
                &atan_neon,
                &tanh_neon,
                &fastSin_neon,
                &fastCos_neon});
#elif defined(__wasm_simd128__)
    addBackend(functions,
               {&exp_wasm,
                &exp2_wasm,
                &log_wasm,
                &log2_wasm,
                &log10_wasm,
                &sin_wasm,
                &cos_wasm,
                &tan_wasm,
                &atan_wasm,
                &tanh_wasm,
                &fastSin_wasm,
                &fastCos_wasm});
#endif

    addBackend(functions,
               {&esimd::exp,
                &esimd::exp2,
                &esimd::log,
                &esimd::log2,
                &esimd::log10,
                &esimd::sin,
                &esimd::cos,
                &esimd::tan,
                &esimd::atan,
                &esimd::tanh,
                &esimd::fastSin,
                &esimd::fastCos});
    return functions;
}

// Integer-only generation, so the inputs are the same bits on every compiler,
// flag set and architecture.
struct BitSource
{
    std::uint32_t next()
    {
        state = state * 1664525u + 1013904223u;
        return state;
    }

    std::uint32_t state;
};

// Half arbitrary bit patterns (NaNs with payloads, infinities, subnormals,
// huge and tiny values), half finite values of magnitude 2^-16 to 2^16 where
// every function does real work.
Floats mathInputs(int count, std::uint32_t seed = 12345u)
{
    auto bits = BitSource {seed};
    auto data = Floats(count);
    for (int i = 0; i < count; ++i)
    {
        auto pattern = bits.next();
        if (i % 2 == 1)
            pattern = (pattern & 0x807FFFFFu) | ((111u + bits.next() % 32u) << 23);
        data[i] = std::bit_cast<float>(pattern);
    }
    return data;
}

Floats run(MathFn fn, const Floats& in)
{
    auto out = Floats(in.size());
    fn(in.data(), out.data(), in.size());
    return out;
}

// Element counts straddling every lane width (4, 8 and 16), the scalar tail and
// a few longer runs.
constexpr int kMathSizes[] = {
    0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100, 1001};

// The distance from `got` to the exact value in units of the float spacing at
// the exact value (the subnormal spacing below FLT_MIN).
double ulpError(float got, double exact)
{
    const auto magnitude = std::fabs(exact);
    auto spacing = std::ldexp(1.0, -149);
    if (magnitude >= std::ldexp(1.0, -126))
    {
        auto exponent = 0;
        std::frexp(magnitude, &exponent);
        spacing = std::ldexp(1.0, exponent - 24);
    }
    return std::fabs(static_cast<double>(got) - exact) / spacing;
}

void addGrid(Floats& data, double low, double high, int steps)
{
    for (int k = 0; k <= steps; ++k)
        data.add(static_cast<float>(low + (high - low) * k / steps));
}

void addRandom(Floats& data, double low, double high, int count)
{
    auto bits = BitSource {777u};
    for (int k = 0; k < count; ++k)
        data.add(static_cast<float>(low + (high - low) * (bits.next() * 0x1p-32)));
}

// The floats nearest each of the first `count` multiples of pi/2, and two
// neighbours either side: where sin or cos nearly cancels to zero.
void addNearHalfPiMultiples(Floats& data, int count)
{
    for (int k = 1; k <= count; ++k)
    {
        auto x = static_cast<float>(k * 1.57079632679489661923);
        for (int step = 0; step < 2; ++step)
            x = std::nextafter(x, 0.f);
        for (int step = 0; step < 5; ++step, x = std::nextafter(x, 1e9f))
        {
            data.add(x);
            data.add(-x);
        }
    }
}

// Positive floats spread evenly over every binade, subnormals included.
void addEveryBinade(Floats& data, int count)
{
    auto bits = BitSource {4242u};
    for (int k = 0; k < count; ++k)
        data.add(std::bit_cast<float>(bits.next() % 0x7F800000u));
}

// The sweep each function's accuracy is measured over: its useful range,
// plus a dense grid of the places a polynomial or a reduction goes wrong.
Floats accuracyInputs(std::string_view name)
{
    auto data = Floats {};
    if (name == "exp")
    {
        addRandom(data, -87.3, 88.72, 100'000);
        addGrid(data, -1e-3, 1e-3, 20'000);
        addGrid(data, 88.0, 88.7228, 20'000);
        addGrid(data, -87.33, -86.0, 20'000);
    }
    else if (name == "exp2")
    {
        addRandom(data, -126.0, 127.99, 100'000);
        addGrid(data, -1e-3, 1e-3, 20'000);
        addGrid(data, -3.0, 3.0, 60'000);
        addGrid(data, 127.0, 127.999, 20'000);
    }
    else if (name == "log" || name == "log2" || name == "log10")
    {
        addEveryBinade(data, 100'000);
        addGrid(data, 0.99, 1.01, 40'000);
        addGrid(data, 0.5, 2.0, 40'000);
    }
    else if (name == "atan")
    {
        addEveryBinade(data, 100'000);
        addGrid(data, -3.0, 3.0, 60'000);
        addGrid(data, 0.99, 1.02, 40'000);
    }
    else if (name == "sin" || name == "cos" || name == "tan" || name == "fastSin"
             || name == "fastCos")
    {
        addRandom(data, -65536.0, 65536.0, 100'000);
        addGrid(data, -10.0, 10.0, 40'000);
        addGrid(data, -1e-3, 1e-3, 10'000);
        addNearHalfPiMultiples(data, 41'000);
    }
    else if (name == "tanh")
    {
        addRandom(data, -12.0, 12.0, 100'000);
        addGrid(data, -1e-3, 1e-3, 10'000);
        addGrid(data, 0.6, 0.65, 20'000);
        addGrid(data, -0.65, -0.6, 20'000);
        addGrid(data, 8.0, 10.0, 20'000);
    }
    return data;
}

// exp and exp2 flush results below FLT_MIN to zero, as documented.
bool flushedAsDocumented(float got, double exact)
{
    return got == 0.f && exact < std::ldexp(1.0, -126) * (1.0 + 0x1p-20);
}

double maxUlpError(const MathFunction& fn)
{
    const auto in = accuracyInputs(fn.name);
    const auto out = run(fn.scalar, in);
    auto worst = 0.0;
    for (int i = 0; i < in.size(); ++i)
    {
        const auto exact = fn.reference(static_cast<double>(in[i]));
        const auto absoluteError = std::fabs(static_cast<double>(out[i]) - exact);
        if (absoluteError > fn.absoluteBound && !flushedAsDocumented(out[i], exact))
            worst = std::max(worst, ulpError(out[i], exact));
    }
    return worst;
}

// FNV-1a over the output bits.
std::uint64_t hashOf(const Floats& values)
{
    auto hash = 14695981039346656037ull;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(values.data());
    for (std::size_t i = 0; i < sizeof(float) * values.size(); ++i)
        hash = (hash ^ bytes[i]) * 1099511628211ull;
    return hash;
}

Floats filledFloats(int count, float value)
{
    auto data = Floats(count);
    for (int i = 0; i < count; ++i)
        data[i] = value;
    return data;
}

struct SpecialCase
{
    float in;
    float expected;
};

// Every lane of every backend gets the case: the value fills a buffer longer
// than the widest vector, and the odd length sends some through the tail.
void checkSpecialCases(const MathFunction& fn,
                       std::initializer_list<SpecialCase> cases)
{
    auto all = EA::Vector<MathFn> {fn.scalar};
    for (auto backend: fn.backends)
        all.add(backend);

    for (const auto& c: cases)
    {
        for (auto backend: all)
            for (auto y: run(backend, filledFloats(19, c.in)))
            {
                if (std::isnan(c.expected))
                    check(std::isnan(y));
                else
                    check(std::bit_cast<std::uint32_t>(y)
                          == std::bit_cast<std::uint32_t>(c.expected));
            }
    }
}

const MathFunction& mathFunction(const EA::Vector<MathFunction>& functions,
                                 std::string_view name)
{
    for (const auto& fn: functions)
        if (name == fn.name)
            return fn;
    return functions[0];
}

constexpr auto kInf = std::numeric_limits<float>::infinity();
constexpr auto kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr auto kMinNormal = std::numeric_limits<float>::min();

void checkInPlaceHelper(void (*helper)(Floats&), MathFn raw)
{
    const auto in = mathInputs(1001);
    auto buffer = in;
    helper(buffer);
    check(sameBits(buffer, run(raw, in)));
}
} // namespace

auto tEveryMathBackendMatchesScalar =
    test("ESIMD/everyMathBackendMatchesScalar") = []
{
    for (const auto& fn: mathFunctions())
        for (auto size: kMathSizes)
        {
            const auto in = mathInputs(size);
            const auto oracle = run(fn.scalar, in);
            for (auto backend: fn.backends)
                check(sameBits(run(backend, in), oracle));
        }
};

// Every tail length after zero to three full 16-lane vectors, then a long run.
auto tAvx512MathMatchesScalar = test("ESIMD/avx512MathMatchesScalar") = []
{
    if (!esimd::tests::canTestAvx512())
        return;

#if defined(ESIMD_HAS_AVX512)
    using namespace esimd::backends;
    const auto checkAgainst = [](MathFn scalar, MathFn avx512)
    {
        const auto checkCount = [&](int count)
        {
            const auto in = mathInputs(count);
            check(sameBits(run(avx512, in), run(scalar, in)));
        };

        for (int count = 0; count < 64; ++count)
            checkCount(count);
        checkCount(100'003);
    };

    checkAgainst(&exp_scalar, &exp_avx512);
    checkAgainst(&exp2_scalar, &exp2_avx512);
    checkAgainst(&log_scalar, &log_avx512);
    checkAgainst(&log2_scalar, &log2_avx512);
    checkAgainst(&log10_scalar, &log10_avx512);
    checkAgainst(&sin_scalar, &sin_avx512);
    checkAgainst(&cos_scalar, &cos_avx512);
    checkAgainst(&tan_scalar, &tan_avx512);
    checkAgainst(&atan_scalar, &atan_avx512);
    checkAgainst(&tanh_scalar, &tanh_avx512);
    checkAgainst(&fastSin_scalar, &fastSin_avx512);
    checkAgainst(&fastCos_scalar, &fastCos_avx512);
#endif
};

auto tAvx512DispatchNeedsFullClock = test("ESIMD/avx512DispatchNeedsFullClock") = []
{
    using namespace esimd::cpu;

    const auto skylakeX = Features {.fma = true,
                                    .avx2 = true,
                                    .avx512f = true,
                                    .avx512bw = true,
                                    .avx512dq = true,
                                    .avx512vl = true,
                                    .osSavesYmm = true,
                                    .osSavesZmmAndOpmask = true};
    check(supportsAvx512(skylakeX));
    check(!runsAvx512AtFullClock(skylakeX));

    auto iceLake = skylakeX;
    iceLake.avx512vbmi2 = true;
    check(supportsAvx512(iceLake));
    check(runsAvx512AtFullClock(iceLake));

    auto iceLakeWithoutOsSupport = iceLake;
    iceLakeWithoutOsSupport.osSavesZmmAndOpmask = false;
    check(!supportsAvx512(iceLakeWithoutOsSupport));
    check(!runsAvx512AtFullClock(iceLakeWithoutOsSupport));
};

// The scalar oracle's bits for a fixed input set, recorded on arm64. Every
// backend is held to the oracle on the machine it runs on; this holds the
// oracle itself to the same bits on every architecture and compiler. A
// deliberate change to a math kernel changes these and must update them.
auto tMathOracleMatchesRecordedBits =
    test("ESIMD/mathOracleMatchesRecordedBits") = []
{
    const auto expected = EA::Vector<std::uint64_t> {0xa00bf52f21b4a3f6ull,
                                                     0xc39cbb49352db7c4ull,
                                                     0x94ab50f8a4b5d33aull,
                                                     0x90550e2e6e48f4b8ull,
                                                     0x1d7edc2a81096aa3ull,
                                                     0x8a424666c05d52c1ull,
                                                     0xe3a2683965e079acull,
                                                     0xf46a1796f7206f34ull,
                                                     0x1fa8aa9698d4503cull,
                                                     0x56abf55924d86902ull,
                                                     0x2f3b821db7dc1013ull,
                                                     0xd924c6b208375e10ull};
    const auto in = mathInputs(4096);
    const auto functions = mathFunctions();
    for (int i = 0; i < functions.size(); ++i)
        check(hashOf(run(functions[i].scalar, in)) == expected[i]);
};

auto tMathAccuracyWithinDocumentedBound =
    test("ESIMD/mathAccuracyWithinDocumentedBound") = []
{
    for (const auto& fn: mathFunctions())
        check(maxUlpError(fn) <= fn.ulpBound, fn.name);
};

auto tMathSpecialValues = test("ESIMD/mathSpecialValues") = []
{
    const auto functions = mathFunctions();

    checkSpecialCases(mathFunction(functions, "exp"),
                      {{0.f, 1.f},
                       {-0.f, 1.f},
                       {kInf, kInf},
                       {-kInf, 0.f},
                       {kNaN, kNaN},
                       {88.7229f, kInf},
                       {1000.f, kInf},
                       {-88.f, 0.f},
                       {-1000.f, 0.f}});

    // The largest float whose exponential is finite still gives a finite
    // result, just below FLT_MAX.
    for (auto y: run(&esimd::exp, filledFloats(19, 0x1.62e42ep+6f)))
        check(std::isfinite(y) && y > 3.4e38f);

    checkSpecialCases(mathFunction(functions, "exp2"),
                      {{0.f, 1.f},
                       {1.f, 2.f},
                       {10.f, 1024.f},
                       {-1.f, 0.5f},
                       {-126.f, kMinNormal},
                       {-127.f, 0.f},
                       {127.f, 0x1p127f},
                       {128.f, kInf},
                       {kInf, kInf},
                       {-kInf, 0.f},
                       {kNaN, kNaN}});

    checkSpecialCases(mathFunction(functions, "log"),
                      {{1.f, 0.f},
                       {0.f, -kInf},
                       {-0.f, -kInf},
                       {-1.f, kNaN},
                       {-kInf, kNaN},
                       {kInf, kInf},
                       {kNaN, kNaN}});

    checkSpecialCases(mathFunction(functions, "log2"),
                      {{1.f, 0.f},
                       {2.f, 1.f},
                       {1024.f, 10.f},
                       {0.5f, -1.f},
                       {kMinNormal, -126.f},
                       {0x1p-149f, -149.f},
                       {0.f, -kInf},
                       {-2.f, kNaN},
                       {kInf, kInf},
                       {kNaN, kNaN}});

    checkSpecialCases(mathFunction(functions, "log10"),
                      {{1.f, 0.f},
                       {0.f, -kInf},
                       {-0.f, -kInf},
                       {-1.f, kNaN},
                       {-kInf, kNaN},
                       {kInf, kInf},
                       {kNaN, kNaN},
                       {10.f, 1.f},
                       {100.f, 2.f},
                       {1e3f, 3.f},
                       {1e4f, 4.f},
                       {1e5f, 5.f},
                       {1e6f, 6.f},
                       {1e7f, 7.f},
                       {1e8f, 8.f},
                       {1e9f, 9.f},
                       {1e10f, 10.f}});

    checkSpecialCases(mathFunction(functions, "atan"),
                      {{0.f, 0.f},
                       {-0.f, -0.f},
                       {0x1p-149f, 0x1p-149f},
                       {-0x1.8p-130f, -0x1.8p-130f},
                       {1.f, 0x1.921fb6p-1f},
                       {-1.f, -0x1.921fb6p-1f},
                       {std::numeric_limits<float>::max(), 0x1.921fb6p0f},
                       {kInf, 0x1.921fb6p0f},
                       {-kInf, -0x1.921fb6p0f},
                       {kNaN, kNaN}});

    checkSpecialCases(mathFunction(functions, "tan"),
                      {{0x1p-149f, 0x1p-149f}, {-0x1.8p-130f, -0x1.8p-130f}});

    for (const auto& name: {"sin", "tan", "fastSin"})
        checkSpecialCases(
            mathFunction(functions, name),
            {{0.f, 0.f}, {-0.f, -0.f}, {kInf, kNaN}, {-kInf, kNaN}, {kNaN, kNaN}});

    for (const auto& name: {"cos", "fastCos"})
        checkSpecialCases(
            mathFunction(functions, name),
            {{0.f, 1.f}, {-0.f, 1.f}, {kInf, kNaN}, {-kInf, kNaN}, {kNaN, kNaN}});

    checkSpecialCases(mathFunction(functions, "tanh"),
                      {{0.f, 0.f},
                       {-0.f, -0.f},
                       {kInf, 1.f},
                       {-kInf, -1.f},
                       {20.f, 1.f},
                       {-20.f, -1.f},
                       {1e30f, 1.f},
                       {kNaN, kNaN}});
};

// A NaN goes through untouched, payload and all, on every backend.
auto tMathPassesNaNThrough = test("ESIMD/mathPassesNaNThrough") = []
{
    auto in = Floats(19);
    for (int i = 0; i < in.size(); ++i)
        in[i] = std::bit_cast<float>(0x7FC00000u + static_cast<std::uint32_t>(i));

    for (const auto& fn: mathFunctions())
    {
        check(sameBits(run(fn.scalar, in), in), fn.name);
        for (auto backend: fn.backends)
            check(sameBits(run(backend, in), in), fn.name);
    }
};

// Past the documented full-accuracy range sin and cos degrade, but never
// leave [-1, 1]; past 2^22 they and tan are not reduced at all.
auto tSinCosStayBoundedBeyondTheirRange =
    test("ESIMD/sinCosStayBoundedBeyondTheirRange") = []
{
    auto in = Floats {};
    addRandom(in, 65536.0, 4194304.0, 20'000);
    addRandom(in, -4194304.0, -65536.0, 20'000);

    const auto functions = mathFunctions();
    for (const auto& name: {"sin", "cos", "fastSin", "fastCos"})
    {
        const auto& fn = mathFunction(functions, name);
        for (auto y: run(fn.scalar, in))
            check(std::fabs(y) <= 1.f);
    }

    const auto huge = Floats {0x1p23f, -1e30f, 3e38f};
    for (auto fn: EA::Array<MathFn, 3> {&esimd::sin, &esimd::tan, &esimd::fastSin})
        for (auto y: run(fn, huge))
            check(y == 0.f);
    for (auto cosine: EA::Array<MathFn, 2> {&esimd::cos, &esimd::fastCos})
        for (auto y: run(cosine, huge))
            check(y == 1.f);
};

// Every float within 2000 steps of a peak or trough, where a polynomial that
// rounds up would leave [-1, 1].
auto tFastSinCosStayBoundedAtTheirPeaks =
    test("ESIMD/fastSinCosStayBoundedAtTheirPeaks") = []
{
    auto in = Floats {};
    for (int k = 0; k <= 64; ++k)
    {
        const auto peak = static_cast<float>(k * 1.57079632679489661923);
        const auto bits = std::bit_cast<std::uint32_t>(std::max(peak, 1e-3f));
        for (auto step = 0u; step < 4000u; ++step)
            in.add(std::bit_cast<float>(bits - 2000u + step));
    }

    for (auto fn: EA::Array<MathFn, 2> {&esimd::fastSin, &esimd::fastCos})
        for (auto y: run(fn, in))
            check(std::fabs(y) <= 1.f);
};

auto tMathInPlaceMatchesSeparateOutput =
    test("ESIMD/mathInPlaceMatchesSeparateOutput") = []
{
    const auto in = mathInputs(1001);
    for (const auto& fn: mathFunctions())
    {
        auto all = fn.backends;
        all.add(fn.scalar);
        for (auto backend: all)
        {
            auto buffer = in;
            backend(buffer.data(), buffer.data(), buffer.size());
            check(sameBits(buffer, run(backend, in)), fn.name);
        }
    }
};

auto tOpsExpInPlace = test("ESIMD/opsExpInPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::exp(v); }, &esimd::exp); };

auto tOpsExp2InPlace = test("ESIMD/opsExp2InPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::exp2(v); }, &esimd::exp2); };

auto tOpsLogInPlace = test("ESIMD/opsLogInPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::log(v); }, &esimd::log); };

auto tOpsLog2InPlace = test("ESIMD/opsLog2InPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::log2(v); }, &esimd::log2); };

auto tOpsLog10InPlace = test("ESIMD/opsLog10InPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::log10(v); }, &esimd::log10); };

auto tOpsSinInPlace = test("ESIMD/opsSinInPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::sin(v); }, &esimd::sin); };

auto tOpsCosInPlace = test("ESIMD/opsCosInPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::cos(v); }, &esimd::cos); };

auto tOpsTanInPlace = test("ESIMD/opsTanInPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::tan(v); }, &esimd::tan); };

auto tOpsAtanInPlace = test("ESIMD/opsAtanInPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::atan(v); }, &esimd::atan); };

auto tOpsTanhInPlace = test("ESIMD/opsTanhInPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::tanh(v); }, &esimd::tanh); };

auto tOpsFastSinInPlace = test("ESIMD/opsFastSinInPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::fastSin(v); }, &esimd::fastSin); };

auto tOpsFastCosInPlace = test("ESIMD/opsFastCosInPlace") = []
{ checkInPlaceHelper([](Floats& v) { esimd::fastCos(v); }, &esimd::fastCos); };

// The helpers take any contiguous float buffer, a Span's subview included,
// and touch only what it covers.
auto tOpsMathHelpersAcceptSpans = test("ESIMD/opsMathHelpersAcceptSpans") = []
{
    auto storage = Floats {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    const auto original = storage;
    auto head = EA::Span<float> {storage}.first(5);
    esimd::exp(head);

    auto expected = original;
    esimd::exp(expected.data(), expected.data(), 5);
    check(sameBits(storage, expected));

    auto fixed = EA::Array<float, 4> {1.f, 2.f, 4.f, 8.f};
    esimd::log2(fixed);
    check(fixed[0] == 0.f && fixed[1] == 1.f && fixed[2] == 2.f && fixed[3] == 3.f);
};

// --- pow and atan2 ---

namespace
{
using PairFn = void (*)(const float*, const float*, float*, int);

// The ULP bounds ESIMD.h documents.
constexpr auto kPowUlpBound = 0.55;
constexpr auto kAtan2UlpBound = 1.8;

struct PairBackends
{
    void add(PairFn powFn, PairFn atan2Fn)
    {
        pow.add(powFn);
        atan2.add(atan2Fn);
    }

    EA::Vector<PairFn> pow = {};
    EA::Vector<PairFn> atan2 = {};
};

// Every backend the running CPU can execute, the scalar oracle first and the
// dispatched entry point last.
PairBackends pairBackends()
{
    using namespace esimd::backends;

    auto backends = PairBackends {};
    backends.add(&pow_scalar, &atan2_scalar);
#if defined(__x86_64__) || defined(_M_X64)
    backends.add(&pow_sse2, &atan2_sse2);
#if defined(ESIMD_HAS_AVX2)
    if (esimd::tests::canTestAvx2())
        backends.add(&pow_avx2, &atan2_avx2);
#endif
#if defined(ESIMD_HAS_AVX512)
    if (esimd::tests::canTestAvx512())
        backends.add(&pow_avx512, &atan2_avx512);
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
    backends.add(&pow_neon, &atan2_neon);
#elif defined(__wasm_simd128__)
    backends.add(&pow_wasm, &atan2_wasm);
#endif
    backends.add(&esimd::pow, &esimd::atan2);
    return backends;
}

EA::Vector<PairFn> powBackends()
{
    return pairBackends().pow;
}

EA::Vector<PairFn> atan2Backends()
{
    return pairBackends().atan2;
}

struct PairInputs
{
    void add(float a, float b)
    {
        first.add(a);
        second.add(b);
    }

    Floats first = {};
    Floats second = {};
};

Floats runPairs(PairFn fn, const PairInputs& in)
{
    auto out = Floats(in.first.size());
    fn(in.first.data(), in.second.data(), out.data(), out.size());
    return out;
}

void checkBackendsMatchFirst(const EA::Vector<PairFn>& backends,
                             const PairInputs& in)
{
    const auto oracle = runPairs(backends[0], in);
    for (auto backend: backends)
        check(sameBits(runPairs(backend, in), oracle));
}

void checkInPlace(const EA::Vector<PairFn>& backends, const PairInputs& in)
{
    for (auto backend: backends)
    {
        const auto expected = runPairs(backend, in);

        auto first = in.first;
        backend(first.data(), in.second.data(), first.data(), first.size());
        check(sameBits(first, expected));

        auto second = in.second;
        backend(in.first.data(), second.data(), second.data(), second.size());
        check(sameBits(second, expected));
    }
}

// Of two NaNs the first input is the one returned.
void checkPassesNaNThrough(const EA::Vector<PairFn>& backends)
{
    auto nans = Floats(19);
    for (int i = 0; i < nans.size(); ++i)
        nans[i] = std::bit_cast<float>(0x7FC00000u + static_cast<std::uint32_t>(i));

    const auto numbers = filledFloats(19, 2.f);
    const auto otherNans = filledFloats(19, std::bit_cast<float>(0xFFC12345u));

    for (auto backend: backends)
    {
        check(sameBits(runPairs(backend, {nans, numbers}), nans));
        check(sameBits(runPairs(backend, {numbers, nans}), nans));
        check(sameBits(runPairs(backend, {nans, otherNans}), nans));
    }
}

// Arbitrary bit patterns and moderate values, as mathInputs gives. Half the
// exponents are whole, so that negative bases have results too.
PairInputs powInputs(int count)
{
    auto in = PairInputs {mathInputs(count), mathInputs(count, 54321u)};
    for (int i = 0; i < count; i += 4)
        for (int j = i; j < std::min(i + 2, count); ++j)
            in.second[j] = std::trunc(in.second[j]);
    return in;
}

// The exponents that take any base to every size of result, infinite and
// subnormal ones included; bases beside 1, where the exponents are large; and
// both signs of base with whole exponents.
PairInputs powAccuracyInputs()
{
    auto bits = BitSource {99u};
    const auto uniform = [&](double low, double high)
    { return low + (high - low) * (bits.next() * 0x1p-32); };

    auto in = PairInputs {};
    for (int k = 0; k < 300'000; ++k)
    {
        const auto base = std::bit_cast<float>(1u + bits.next() % 0x7F7FFFFFu);
        const auto result = uniform(-128.0, 129.0);
        in.add(base, static_cast<float>(result / std::log2(double {base})));
    }
    for (int k = 0; k < 300'000; ++k)
    {
        const auto base = static_cast<float>(1.0 + std::exp2(uniform(-23.0, -1.0)));
        const auto result = uniform(-126.0, 128.0);
        in.add(base, static_cast<float>(result / std::log2(double {base})));
    }
    for (int k = 0; k < 100'000; ++k)
        in.add(static_cast<float>(uniform(-100.0, 100.0)),
               static_cast<float>(std::trunc(uniform(-20.0, 20.0))));
    for (int k = 0; k < 100'000; ++k)
        in.add(static_cast<float>(uniform(0.0, 4.0)),
               static_cast<float>(uniform(-8.0, 8.0)));
    return in;
}

double exactPow(float base, float exponent)
{
    return std::pow(static_cast<double>(base), static_cast<double>(exponent));
}

// The infinity past FLT_MAX is right when rounding to float would give it.
bool powOverflowed(float got, double exact)
{
    return std::isinf(got) && std::fabs(exact) >= 0x1.ffffffp127
           && std::signbit(got) == std::signbit(exact);
}

bool powFlushed(float got, double exact)
{
    return flushedAsDocumented(got, std::fabs(exact))
           && std::signbit(got) == std::signbit(exact);
}

struct PairCase
{
    float first;
    float second;
    float expected;
};

bool sameResult(float got, float expected)
{
    if (std::isnan(expected))
        return std::isnan(got);
    return std::bit_cast<std::uint32_t>(got)
           == std::bit_cast<std::uint32_t>(expected);
}

void checkPairCase(PairFn fn, const PairCase& c)
{
    const auto in =
        PairInputs {filledFloats(19, c.first), filledFloats(19, c.second)};
    for (auto y: runPairs(fn, in))
        check(sameResult(y, c.expected));
}

// Zeros, subnormals, infinities, NaNs, whole and fractional values of both
// signs, and the largest odd float and its even neighbours.
Floats pairSpecialValues()
{
    auto values = Floats {};
    for (auto magnitude: {0.f,
                          0x1p-149f,
                          0x1.8p-130f,
                          kMinNormal,
                          0x1p-20f,
                          0.5f,
                          0x1.fffffep-1f,
                          1.f,
                          0x1.000002p0f,
                          1.5f,
                          2.f,
                          3.f,
                          4.f,
                          0x1.fffffcp22f,
                          0x1p23f,
                          0x1.fffffep23f,
                          0x1p24f,
                          0x1p25f,
                          std::numeric_limits<float>::max(),
                          kInf,
                          kNaN})
    {
        values.add(magnitude);
        values.add(-magnitude);
    }
    return values;
}
} // namespace

auto tEveryPowBackendMatchesScalar = test("ESIMD/everyPowBackendMatchesScalar") = []
{
    const auto backends = powBackends();
    for (int count = 0; count < 64; ++count)
        checkBackendsMatchFirst(backends, powInputs(count));
    checkBackendsMatchFirst(backends, powInputs(100'003));
    checkBackendsMatchFirst(backends, powAccuracyInputs());
};

auto tPowAccuracyWithinDocumentedBound =
    test("ESIMD/powAccuracyWithinDocumentedBound") = []
{
    const auto in = powAccuracyInputs();
    const auto out = runPairs(&esimd::pow, in);

    auto worst = 0.0;
    for (int i = 0; i < out.size(); ++i)
    {
        const auto exact = exactPow(in.first[i], in.second[i]);
        if (!powOverflowed(out[i], exact) && !powFlushed(out[i], exact))
            worst = std::max(worst, ulpError(out[i], exact));
    }
    check(worst <= kPowUlpBound);
};

auto tPowSpecialValues = test("ESIMD/powSpecialValues") = []
{
    const PairCase cases[] = {{kNaN, 0.f, 1.f},
                              {kNaN, -0.f, 1.f},
                              {0.f, 0.f, 1.f},
                              {-kInf, 0.f, 1.f},
                              {1.f, kNaN, 1.f},
                              {1.f, -kInf, 1.f},
                              {-1.f, kInf, 1.f},
                              {-1.f, -kInf, 1.f},
                              {-1.f, 0x1.fffffep23f, -1.f},
                              {-1.f, 0x1p24f, 1.f},
                              {-1.f, 0.5f, kNaN},
                              {-8.f, 1.f / 3.f, kNaN},
                              {-0x1p-149f, 0.5f, kNaN},
                              {-2.f, 3.f, -8.f},
                              {-2.f, 2.f, 4.f},
                              {-2.f, -3.f, -0.125f},
                              {0.f, 3.f, 0.f},
                              {-0.f, 3.f, -0.f},
                              {-0.f, 2.f, 0.f},
                              {-0.f, 0.5f, 0.f},
                              {0.f, -3.f, kInf},
                              {-0.f, -3.f, -kInf},
                              {-0.f, -2.f, kInf},
                              {-0.f, -0.5f, kInf},
                              {0.f, -kInf, kInf},
                              {0.f, kInf, 0.f},
                              {0.5f, kInf, 0.f},
                              {0.5f, -kInf, kInf},
                              {2.f, kInf, kInf},
                              {-2.f, kInf, kInf},
                              {2.f, -kInf, 0.f},
                              {kInf, 0.5f, kInf},
                              {kInf, -0.5f, 0.f},
                              {-kInf, 3.f, -kInf},
                              {-kInf, 2.f, kInf},
                              {-kInf, 0.5f, kInf},
                              {-kInf, -3.f, -0.f},
                              {-kInf, -2.f, 0.f},
                              {kNaN, 1.f, kNaN},
                              {2.f, kNaN, kNaN},
                              {2.f, 127.f, 0x1p127f},
                              {2.f, 128.f, kInf},
                              {-2.f, 129.f, -kInf},
                              {2.f, -126.f, kMinNormal},
                              {0x1p-149f, -0.5f, 0x1.6a09e6p74f},
                              {0x1p-148f, 0.5f, 0x1p-74f},
                              {3.f, 13.f, 1594323.f},
                              {10.f, 10.f, 1e10f},
                              {25.f, 0.5f, 5.f},
                              // Below FLT_MIN: flushed, keeping the sign.
                              {2.f, -127.f, 0.f},
                              {-2.f, -127.f, -0.f},
                              {0x1p-149f, 1.f, 0.f},
                              {2.f, -1000.f, 0.f}};

    for (auto backend: powBackends())
        for (const auto& c: cases)
            checkPairCase(backend, c);
};

// Every pair of special values, against the standard library's double pow
// rounded to float.
auto tPowSpecialPairsMatchStandard = test("ESIMD/powSpecialPairsMatchStandard") = []
{
    auto in = PairInputs {};
    for (auto base: pairSpecialValues())
        for (auto exponent: pairSpecialValues())
            in.add(base, exponent);

    for (auto backend: powBackends())
    {
        const auto out = runPairs(backend, in);
        for (int i = 0; i < out.size(); ++i)
        {
            const auto exact = exactPow(in.first[i], in.second[i]);
            if (std::isnan(exact))
                check(std::isnan(out[i]));
            else if (std::isinf(exact) || exact == 0.0)
                check(sameResult(out[i], static_cast<float>(exact)));
            else
                check(powOverflowed(out[i], exact) || powFlushed(out[i], exact)
                      || ulpError(out[i], exact) <= kPowUlpBound);
        }
    }
};

auto tPowPassesNaNThrough =
    test("ESIMD/powPassesNaNThrough") = [] { checkPassesNaNThrough(powBackends()); };

// Recorded on arm64, as in mathOracleMatchesRecordedBits.
auto tPowOracleMatchesRecordedBits = test("ESIMD/powOracleMatchesRecordedBits") = []
{
    const auto out = runPairs(&esimd::backends::pow_scalar, powInputs(4096));
    check(hashOf(out) == 0x29e314816c56254eull);
};

auto tPowInPlaceMatchesSeparateOutput =
    test("ESIMD/powInPlaceMatchesSeparateOutput") = []
{
    const auto in = powInputs(1001);
    checkInPlace(powBackends(), in);

    auto buffer = in.first;
    esimd::pow(buffer, in.second);
    check(sameBits(buffer, runPairs(&esimd::pow, in)));
};

namespace
{
double exactAtan2(float y, float x)
{
    return std::atan2(static_cast<double>(y), static_cast<double>(x));
}

PairInputs atan2Inputs(int count)
{
    return {mathInputs(count), mathInputs(count, 54321u)};
}

// Points whose coordinates are of any size, finite; quotients of every size down
// to the subnormal ones; both sides of the diagonals, where the coordinates swap
// roles; and small whole coordinates.
PairInputs atan2AccuracyInputs()
{
    auto bits = BitSource {99u};
    const auto finite = [&]
    {
        const auto pattern = bits.next();
        const auto magnitude =
            std::bit_cast<float>((pattern & 0x7FFFFFFFu) % 0x7F800000u);
        return pattern >> 31 ? -magnitude : magnitude;
    };
    const auto uniform = [&](double low, double high)
    { return low + (high - low) * (bits.next() * 0x1p-32); };

    auto in = PairInputs {};
    for (int k = 0; k < 200'000; ++k)
        in.add(finite(), finite());
    for (int k = 0; k < 200'000; ++k)
    {
        const auto x = std::exp2(uniform(0.0, 127.0));
        in.add(static_cast<float>(x * std::exp2(uniform(-148.0, 0.0))),
               static_cast<float>(x));
    }
    for (int k = 0; k < 200'000; ++k)
        in.add(static_cast<float>(uniform(-4.0, 4.0)),
               static_cast<float>(uniform(-4.0, 4.0)));
    for (int k = 0; k < 100'000; ++k)
    {
        const auto x = static_cast<float>(uniform(-4.0, 4.0));
        in.add(static_cast<float>(x * uniform(0.9999, 1.0001)), x);
        in.add(static_cast<float>(-x * uniform(0.9999, 1.0001)), x);
    }
    for (int y = -200; y <= 200; ++y)
        for (int x = -200; x <= 200; ++x)
            in.add(static_cast<float>(y), static_cast<float>(x));
    return in;
}
} // namespace

auto tEveryAtan2BackendMatchesScalar =
    test("ESIMD/everyAtan2BackendMatchesScalar") = []
{
    const auto backends = atan2Backends();
    for (int count = 0; count < 64; ++count)
        checkBackendsMatchFirst(backends, atan2Inputs(count));
    checkBackendsMatchFirst(backends, atan2Inputs(100'003));
    checkBackendsMatchFirst(backends, atan2AccuracyInputs());
};

auto tAtan2AccuracyWithinDocumentedBound =
    test("ESIMD/atan2AccuracyWithinDocumentedBound") = []
{
    const auto in = atan2AccuracyInputs();
    const auto out = runPairs(&esimd::atan2, in);

    auto worst = 0.0;
    for (int i = 0; i < out.size(); ++i)
        worst =
            std::max(worst, ulpError(out[i], exactAtan2(in.first[i], in.second[i])));
    check(worst <= kAtan2UlpBound);
};

auto tAtan2SpecialValues = test("ESIMD/atan2SpecialValues") = []
{
    constexpr auto pi = 0x1.921fb6p1f;
    constexpr auto halfPi = 0x1.921fb6p0f;
    constexpr auto quarterPi = 0x1.921fb6p-1f;
    constexpr auto threeQuarterPi = 0x1.2d97c8p1f;
    constexpr auto largest = std::numeric_limits<float>::max();
    constexpr auto smallest = 0x1p-149f;

    const PairCase cases[] = {{0.f, 0.f, 0.f},
                              {-0.f, 0.f, -0.f},
                              {0.f, -0.f, pi},
                              {-0.f, -0.f, -pi},
                              {0.f, 2.f, 0.f},
                              {-0.f, 2.f, -0.f},
                              {0.f, -2.f, pi},
                              {-0.f, -2.f, -pi},
                              {2.f, 0.f, halfPi},
                              {2.f, -0.f, halfPi},
                              {-2.f, 0.f, -halfPi},
                              {-2.f, -0.f, -halfPi},
                              {2.f, kInf, 0.f},
                              {-2.f, kInf, -0.f},
                              {2.f, -kInf, pi},
                              {-2.f, -kInf, -pi},
                              {0.f, -kInf, pi},
                              {kInf, 2.f, halfPi},
                              {kInf, -0.f, halfPi},
                              {-kInf, 2.f, -halfPi},
                              {kInf, kInf, quarterPi},
                              {-kInf, kInf, -quarterPi},
                              {kInf, -kInf, threeQuarterPi},
                              {-kInf, -kInf, -threeQuarterPi},
                              {3.f, 3.f, quarterPi},
                              {3.f, -3.f, threeQuarterPi},
                              {-3.f, 3.f, -quarterPi},
                              {-3.f, -3.f, -threeQuarterPi},
                              {smallest, smallest, quarterPi},
                              {largest, -largest, threeQuarterPi},
                              // y / x overflows.
                              {largest, smallest, halfPi},
                              {-largest, -0.5f, -halfPi},
                              // y / x underflows, to 0 and to a subnormal.
                              {smallest, largest, 0.f},
                              {-smallest, largest, -0.f},
                              {smallest, -largest, pi},
                              {kMinNormal, 4.f, 0x1p-128f},
                              {-smallest, 1.f, -smallest},
                              {kNaN, 1.f, kNaN},
                              {1.f, kNaN, kNaN},
                              {kNaN, kInf, kNaN},
                              {0.f, kNaN, kNaN}};

    for (auto backend: atan2Backends())
        for (const auto& c: cases)
            checkPairCase(backend, c);
};

// Every pair of special values, against the standard library's double atan2.
auto tAtan2SpecialPairsMatchStandard =
    test("ESIMD/atan2SpecialPairsMatchStandard") = []
{
    auto in = PairInputs {};
    for (auto y: pairSpecialValues())
        for (auto x: pairSpecialValues())
            in.add(y, x);

    for (auto backend: atan2Backends())
    {
        const auto out = runPairs(backend, in);
        for (int i = 0; i < out.size(); ++i)
        {
            const auto exact = exactAtan2(in.first[i], in.second[i]);
            if (std::isnan(exact))
                check(std::isnan(out[i]));
            else
                check(ulpError(out[i], exact) <= kAtan2UlpBound
                      && std::signbit(out[i]) == std::signbit(exact));
        }
    }
};

auto tAtan2PassesNaNThrough = test("ESIMD/atan2PassesNaNThrough") = []
{ checkPassesNaNThrough(atan2Backends()); };

// Recorded on arm64, as in mathOracleMatchesRecordedBits.
auto tAtan2OracleMatchesRecordedBits =
    test("ESIMD/atan2OracleMatchesRecordedBits") = []
{
    const auto out = runPairs(&esimd::backends::atan2_scalar, atan2Inputs(4096));
    check(hashOf(out) == 0x74ad72c00d6b7703ull);
};

auto tAtan2InPlaceMatchesSeparateOutput =
    test("ESIMD/atan2InPlaceMatchesSeparateOutput") = []
{
    const auto in = atan2Inputs(1001);
    checkInPlace(atan2Backends(), in);

    auto buffer = in.first;
    esimd::atan2(buffer, in.second);
    check(sameBits(buffer, runPairs(&esimd::atan2, in)));
};

// The register-level type at whatever width this file is compiled for. Small
// integers only, so every sum and product is exact and a fused multiply-add
// gives the same answer as a separate one.
auto tVectorMatchesScalarLoop = test("ESIMD/vectorMatchesScalarLoop") = []
{
    using esimd::F32;
    constexpr int count = 16;
    static_assert(count % F32::lanes == 0);

    float a[count], b[count], c[count];
    for (int i = 0; i < count; ++i)
    {
        a[i] = static_cast<float>(i % 7) - 3.f;
        b[i] = static_cast<float>(i % 5) - 2.f;
        c[i] = static_cast<float>(i);
    }

    float sum[count], product[count], fused[count], low[count], high[count];
    auto total = 0.f;
    for (int i = 0; i < count; i += F32::lanes)
    {
        const auto x = F32::load(a + i);
        const auto y = F32::load(b + i);
        const auto z = F32::load(c + i);
        F32::store(sum + i, x + y);
        F32::store(product + i, x * y);
        F32::store(fused + i, z.fma(x, y));
        F32::store(low + i, F32::min(x, y));
        F32::store(high + i, F32::max(x, y));
        total += (x - y).reduceAdd();
    }

    auto expectedTotal = 0.f;
    for (int i = 0; i < count; ++i)
    {
        check(sum[i] == a[i] + b[i]);
        check(product[i] == a[i] * b[i]);
        check(fused[i] == c[i] + a[i] * b[i]);
        check(low[i] == std::min(a[i], b[i]));
        check(high[i] == std::max(a[i], b[i]));
        expectedTotal += a[i] - b[i];
    }
    check(total == expectedTotal);

    const auto three = 3.f;
    float splat[F32::lanes];
    F32::store(splat, F32::loadBroadcast(&three) + F32::zero());
    for (auto x: splat)
        check(x == 3.f);

    const auto partial = esimd::loadPartial(c + 1, 1);
    float staged[F32::lanes];
    F32::store(staged, partial);
    check(staged[0] == 1.f);
    for (int i = 1; i < F32::lanes; ++i)
        check(staged[i] == 0.f);
};

template <typename Vector>
using Lane = decltype(Vector {}.reduceAdd());

template <typename Vector>
using Lanes = std::array<Lane<Vector>, Vector::lanes>;

template <typename Vector>
Lanes<Vector> lanesOf(Vector vector)
{
    auto lanes = Lanes<Vector> {};
    Vector::store(lanes.data(), vector);
    return lanes;
}

// Distinct across every lane of every vector a test builds from it.
template <typename Vector>
Lanes<Vector> countingFrom(int first)
{
    auto lanes = Lanes<Vector> {};
    for (std::size_t i = 0; i < lanes.size(); ++i)
        lanes[i] = static_cast<Lane<Vector>>(first + static_cast<int>(i));
    return lanes;
}

template <typename Vector>
void checkFnmaAndSqrt()
{
    const auto a = countingFrom<Vector>(-3);
    const auto b = countingFrom<Vector>(2);
    const auto c = countingFrom<Vector>(40);

    const auto x = Vector::load(a.data());
    const auto y = Vector::load(b.data());
    const auto z = Vector::load(c.data());
    const auto fused = lanesOf(z.fnma(x, y));
    const auto root = lanesOf(Vector::sqrt(y));
    const auto exactRoot = lanesOf(Vector::sqrt(y * y));

    for (std::size_t i = 0; i < a.size(); ++i)
    {
        check(fused[i] == c[i] - a[i] * b[i]);
        check(root[i] == std::sqrt(b[i]));
        check(exactRoot[i] == b[i]);
    }
}

auto tVectorFnmaAndSqrtMatchScalarLoop =
    test("ESIMD/vectorFnmaAndSqrtMatchScalarLoop") = []
{
    checkFnmaAndSqrt<esimd::F32>();
    checkFnmaAndSqrt<esimd::F64>();
};

template <typename Vector>
void checkRearrangements()
{
    constexpr auto lanes = std::size_t {Vector::lanes};
    constexpr auto half = lanes / 2;
    const auto a = countingFrom<Vector>(0);
    const auto b = countingFrom<Vector>(Vector::lanes);

    auto low = a, high = a, even = a, odd = a, reversed = a;
    for (std::size_t i = 0; i < half; ++i)
    {
        low[2 * i] = a[i];
        low[2 * i + 1] = b[i];
        high[2 * i] = a[half + i];
        high[2 * i + 1] = b[half + i];
        even[i] = a[2 * i];
        even[half + i] = b[2 * i];
        odd[i] = a[2 * i + 1];
        odd[half + i] = b[2 * i + 1];
    }
    for (std::size_t i = 0; i < lanes; ++i)
        reversed[i] = a[lanes - 1 - i];

    const auto x = Vector::load(a.data());
    const auto y = Vector::load(b.data());
    const auto packedLow = Vector::interleaveLow(x, y);
    const auto packedHigh = Vector::interleaveHigh(x, y);
    check(lanesOf(packedLow) == low);
    check(lanesOf(packedHigh) == high);
    check(lanesOf(Vector::deinterleaveEven(x, y)) == even);
    check(lanesOf(Vector::deinterleaveOdd(x, y)) == odd);
    check(lanesOf(x.reverse()) == reversed);

    check(lanesOf(Vector::deinterleaveEven(packedLow, packedHigh)) == a);
    check(lanesOf(Vector::deinterleaveOdd(packedLow, packedHigh)) == b);
    check(lanesOf(x.reverse().reverse()) == a);
}

auto tVectorRearrangesLanes = test("ESIMD/vectorRearrangesLanes") = []
{
    checkRearrangements<esimd::F32>();
    checkRearrangements<esimd::F64>();
};

template <typename Vector>
void checkTranspose()
{
    constexpr auto lanes = std::size_t {Vector::lanes};

    auto source = std::array<Lanes<Vector>, lanes> {};
    auto rows = std::array<Vector, lanes> {};
    for (std::size_t i = 0; i < lanes; ++i)
    {
        source[i] = countingFrom<Vector>(static_cast<int>(i) * Vector::lanes);
        rows[i] = Vector::load(source[i].data());
    }

    esimd::transpose(rows);
    for (std::size_t i = 0; i < lanes; ++i)
    {
        const auto row = lanesOf(rows[i]);
        for (std::size_t j = 0; j < lanes; ++j)
            check(row[j] == source[j][i]);
    }

    esimd::transpose(rows);
    for (std::size_t i = 0; i < lanes; ++i)
        check(lanesOf(rows[i]) == source[i]);
}

auto tVectorTransposes = test("ESIMD/vectorTransposes") = []
{
    checkTranspose<esimd::F32>();
    checkTranspose<esimd::F64>();
};

auto tDoubleVectorMatchesScalarLoop =
    test("ESIMD/doubleVectorMatchesScalarLoop") = []
{
    using esimd::F64;
    constexpr int count = 16;
    static_assert(count % F64::lanes == 0);
    static_assert(esimd::doubleLanes == F64::lanes);
    static_assert(F64::lanes * 2 == esimd::F32::lanes);
    static_assert(F64::registers == esimd::F32::registers);

    double a[count], b[count], c[count];
    for (int i = 0; i < count; ++i)
    {
        a[i] = static_cast<double>(i % 7) - 3.0;
        b[i] = static_cast<double>(i % 5) - 2.0;
        c[i] = static_cast<double>(i);
    }

    double sum[count], difference[count], product[count], fused[count];
    double low[count], high[count], addedInPlace[count], scaledInPlace[count];
    auto total = 0.0;
    for (int i = 0; i < count; i += F64::lanes)
    {
        const auto x = F64::load(a + i);
        const auto y = F64::load(b + i);
        const auto z = F64::load(c + i);
        F64::store(sum + i, x + y);
        F64::store(difference + i, x - y);
        F64::store(product + i, x * y);
        F64::store(fused + i, z.fma(x, y));
        F64::store(low + i, F64::min(x, y));
        F64::store(high + i, F64::max(x, y));

        auto added = z;
        added += x;
        F64::store(addedInPlace + i, added);

        auto scaled = z;
        scaled *= y;
        F64::store(scaledInPlace + i, scaled);

        total += (x - y).reduceAdd();
    }

    auto expectedTotal = 0.0;
    for (int i = 0; i < count; ++i)
    {
        check(sum[i] == a[i] + b[i]);
        check(difference[i] == a[i] - b[i]);
        check(product[i] == a[i] * b[i]);
        check(fused[i] == c[i] + a[i] * b[i]);
        check(low[i] == std::min(a[i], b[i]));
        check(high[i] == std::max(a[i], b[i]));
        check(addedInPlace[i] == c[i] + a[i]);
        check(scaledInPlace[i] == c[i] * b[i]);
        expectedTotal += a[i] - b[i];
    }
    check(total == expectedTotal);

    const auto three = 3.0;
    double splat[F64::lanes];
    F64::store(splat, F64::loadBroadcast(&three) + F64::zero());
    for (auto x: splat)
        check(x == 3.0);

    F64::store(splat, F64::broadcast(three));
    for (auto x: splat)
        check(x == 3.0);

    for (int filled = 0; filled <= F64::lanes; ++filled)
    {
        double loaded[F64::lanes];
        F64::store(loaded, esimd::loadPartial(c + 1, filled));

        double stored[F64::lanes];
        F64::store(stored, F64::broadcast(-1.0));
        esimd::storePartial(stored, F64::load(c + 1), filled);

        for (int i = 0; i < F64::lanes; ++i)
        {
            check(loaded[i] == (i < filled ? c[i + 1] : 0.0));
            check(stored[i] == (i < filled ? c[i + 1] : -1.0));
        }
    }
};

// Exact in a double's 53 bits of mantissa and not in a float's 24, so an
// operation that rounds to float anywhere changes the answer.
auto tDoubleVectorKeepsDoublePrecision =
    test("ESIMD/doubleVectorKeepsDoublePrecision") = []
{
    using esimd::F64;
    constexpr auto tiny = 1.0 / (1 << 26);
    constexpr auto fine = 1.0 + tiny;
    constexpr auto finer = 1.0 + 2.0 * tiny;
    static_assert(static_cast<float>(fine) == 1.f);
    static_assert(static_cast<float>(finer) == 1.f);

    const auto holds = [](F64 vector, double expected)
    {
        double lanes[F64::lanes];
        F64::store(lanes, vector);
        for (auto lane: lanes)
            check(lane == expected);
    };

    double source[F64::lanes];
    std::fill(std::begin(source), std::end(source), fine);

    const auto x = F64::load(source);
    const auto y = F64::broadcast(finer);
    const auto one = F64::broadcast(1.0);

    holds(x, fine);
    holds(y, finer);
    holds(F64::loadBroadcast(&fine), fine);
    holds(esimd::loadPartial(source, F64::lanes), fine);

    holds(x + y, 2.0 + 3.0 * tiny);
    holds(y - x, tiny);
    holds(x * one, fine);
    holds(F64::min(x, y), fine);
    holds(F64::max(x, y), finer);

    constexpr auto narrow = 1.0 + 1.0 / (1 << 20);
    const auto n = F64::broadcast(narrow);
    holds(n * n, narrow * narrow);
    holds(one.fma(n, n), 1.0 + narrow * narrow);
    holds(one.fnma(n, n), 1.0 - narrow * narrow);
    holds(F64::sqrt(n * n), narrow);

    check(x.reduceAdd() == F64::lanes * fine);

    double stored[F64::lanes];
    esimd::storePartial(stored, x, F64::lanes);
    for (auto lane: stored)
        check(lane == fine);
};
