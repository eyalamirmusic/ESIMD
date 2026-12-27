#include "InterpolationKernels.h"

#include <ESIMD/Backends.h>
#include <ESIMD/ESIMD.h>
#include <ESIMD/KernelTiers.h>
#include <ESIMD/Vector.h>

#include <ea_data_structures/ea_data_structures.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>

// Micro-benchmark comparing the scalar reference against the active SIMD backend
// for the ESIMD kernels, plus the float-array primitives (auto-vectorized vs
// a non-vectorized scalar reference). ESIMD and this harness are always built
// -O3, so any build config is fine.

// Disable auto-vectorization for the array primitives' scalar reference, so the
// comparison shows the vectorization win rather than vectorized-vs-vectorized.
#if defined(__clang__)
#define ESIMD_NO_VECTORIZE                                                          \
    _Pragma("clang loop vectorize(disable) interleave(disable)")
#elif defined(_MSC_VER)
#define ESIMD_NO_VECTORIZE __pragma(loop(no_vector))
#else
#define ESIMD_NO_VECTORIZE
#endif

namespace
{
using Pixels = EA::Vector<std::uint8_t>;
using Floats = EA::Vector<float>;
using ResizeFn = void (*)(const std::uint8_t*, int, int, std::uint8_t*, int, int);
using SwapFn = void (*)(const std::uint8_t*, std::uint8_t*, int);
using WarpFn =
    void (*)(const std::uint8_t*, int, int, const float*, std::uint8_t*, int, int);

// A volatile sink that consumes one output byte per iteration so the optimizer
// cannot elide the calls. Combined with perturbing an input byte per iteration
// (below) it also prevents hoisting the loop-invariant call out of the loop.
volatile std::uint64_t gSink = 0;

Pixels makeBuffer(int byteCount)
{
    auto data = Pixels(byteCount);
    for (int i = 0; i < data.size(); ++i)
        data[i] = static_cast<std::uint8_t>((i * 53 + (i / 4) * 7 + 19) & 0xFF);
    return data;
}

Floats makeFloats(int count, int stride, int offset)
{
    auto data = Floats(count);
    for (int i = 0; i < count; ++i)
        data[i] = static_cast<float>((i % stride) + offset);
    return data;
}

std::uint8_t* bytes(Floats& v)
{
    return reinterpret_cast<std::uint8_t*>(v.data());
}

// Returns milliseconds per iteration. One input byte is perturbed each iteration
// so the call is not loop-invariant; one output byte is observed so the stores
// are not dead. Both are O(1) and negligible against a whole-buffer op.
template <class Run>
double timeMs(int iters,
              std::uint8_t* perturb,
              int perturbBytes,
              const std::uint8_t* observe,
              Run&& run)
{
    run(); // warm up caches and the dispatch pointer

    std::uint64_t sink = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
    {
        perturb[i % perturbBytes] ^= static_cast<std::uint8_t>(i + 1);
        run();
        sink += observe[0];
    }
    const auto end = std::chrono::steady_clock::now();

    gSink ^= sink;
    return std::chrono::duration<double, std::milli>(end - start).count()
           / static_cast<double>(iters);
}

double perSec(long long items, double ms)
{
    return static_cast<double>(items) / (ms * 1000.0);
}

void report(
    const char* name, long long items, double ms, double scalarMs, const char* unit)
{
    std::printf(" | %-5s %8.3f ms %7.1f %s %5.2fx",
                name,
                ms,
                perSec(items, ms),
                unit,
                scalarMs / ms);
}

// Non-vectorized scalar references for the array primitives.
void scalarAdd(const float* a, const float* b, float* out, int n)
{
    ESIMD_NO_VECTORIZE
    for (int i = 0; i < n; ++i)
        out[i] = a[i] + b[i];
}

void scalarSubtract(const float* a, const float* b, float* out, int n)
{
    ESIMD_NO_VECTORIZE
    for (int i = 0; i < n; ++i)
        out[i] = a[i] - b[i];
}

void scalarMultiply(const float* a, const float* b, float* out, int n)
{
    ESIMD_NO_VECTORIZE
    for (int i = 0; i < n; ++i)
        out[i] = a[i] * b[i];
}

void scalarMultiplyByScalar(const float* a, float s, float* out, int n)
{
    ESIMD_NO_VECTORIZE
    for (int i = 0; i < n; ++i)
        out[i] = a[i] * s;
}

void scalarMultiplyAdd(
    const float* a, const float* b, const float* c, float* out, int n)
{
    ESIMD_NO_VECTORIZE
    for (int i = 0; i < n; ++i)
        out[i] = a[i] * b[i] + c[i];
}

const char* baselineName()
{
#if defined(__x86_64__) || defined(_M_X64)
    return "sse2";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "neon";
#elif defined(__wasm_simd128__)
    return "wasm";
#else
    return "scalar";
#endif
}

ResizeFn baselineResize()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::resizeBilinear_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::resizeBilinear_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::resizeBilinear_wasm;
#else
    return &esimd::backends::resizeBilinear_scalar;
#endif
}

SwapFn baselineSwap()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::swapRedBlue_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::swapRedBlue_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::swapRedBlue_wasm;
#else
    return &esimd::backends::swapRedBlue_scalar;
#endif
}

WarpFn baselineWarp()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::warpAffineInverse_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::warpAffineInverse_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::warpAffineInverse_wasm;
#else
    return &esimd::backends::warpAffineInverse_scalar;
#endif
}

using ScanFn = int (*)(const std::uint8_t*, int, const esimd::ByteClass&);

ScanFn baselineFindFirst()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::findFirst_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::findFirst_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::findFirst_wasm;
#else
    return &esimd::backends::findFirst_scalar;
#endif
}

struct ResizeConfig
{
    int srcW, srcH, dstW, dstH;
};

void benchResize(const ResizeConfig& c)
{
    auto src = makeBuffer(c.srcW * c.srcH * 4);
    auto dst = Pixels(c.dstW * c.dstH * 4);
    const long long outPixels = static_cast<long long>(c.dstW) * c.dstH;
    const int iters =
        static_cast<int>(std::max<long long>(20, 80'000'000LL / outPixels));

    const auto scalar = &esimd::backends::resizeBilinear_scalar;
    const auto simd = baselineResize();

    const auto scalarMs = timeMs(
        iters,
        src.data(),
        src.size(),
        dst.data(),
        [&] { scalar(src.data(), c.srcW, c.srcH, dst.data(), c.dstW, c.dstH); });
    const auto simdMs = timeMs(
        iters,
        src.data(),
        src.size(),
        dst.data(),
        [&] { simd(src.data(), c.srcW, c.srcH, dst.data(), c.dstW, c.dstH); });

    std::printf("  %4dx%-4d -> %4dx%-4d | scalar %8.3f ms %7.1f Mpix/s",
                c.srcW,
                c.srcH,
                c.dstW,
                c.dstH,
                scalarMs,
                perSec(outPixels, scalarMs));
    report(baselineName(), outPixels, simdMs, scalarMs, "Mpix/s");

#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
    {
        const auto avx2 = &esimd::backends::resizeBilinear_avx2;
        const auto avx2Ms = timeMs(
            iters,
            src.data(),
            src.size(),
            dst.data(),
            [&] { avx2(src.data(), c.srcW, c.srcH, dst.data(), c.dstW, c.dstH); });
        report("avx2", outPixels, avx2Ms, scalarMs, "Mpix/s");
    }
#endif
    std::printf("\n");
}

void benchWarp(const ResizeConfig& c)
{
    auto src = makeBuffer(c.srcW * c.srcH * 4);
    auto dst = Pixels(c.dstW * c.dstH * 4);
    // A rotate + scale + translate inverse matrix (the values don't affect timing).
    const float m[6] = {0.8f, -0.2f, 8.f, 0.2f, 0.8f, 5.f};
    const long long outPixels = static_cast<long long>(c.dstW) * c.dstH;
    const int iters =
        static_cast<int>(std::max<long long>(20, 80'000'000LL / outPixels));

    const auto scalar = &esimd::backends::warpAffineInverse_scalar;
    const auto simd = baselineWarp();

    const auto scalarMs = timeMs(
        iters,
        src.data(),
        src.size(),
        dst.data(),
        [&] { scalar(src.data(), c.srcW, c.srcH, m, dst.data(), c.dstW, c.dstH); });
    const auto simdMs = timeMs(
        iters,
        src.data(),
        src.size(),
        dst.data(),
        [&] { simd(src.data(), c.srcW, c.srcH, m, dst.data(), c.dstW, c.dstH); });

    std::printf("  %4dx%-4d -> %4dx%-4d | scalar %8.3f ms %7.1f Mpix/s",
                c.srcW,
                c.srcH,
                c.dstW,
                c.dstH,
                scalarMs,
                perSec(outPixels, scalarMs));
    report(baselineName(), outPixels, simdMs, scalarMs, "Mpix/s");

#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
    {
        const auto avx2 = &esimd::backends::warpAffineInverse_avx2;
        const auto avx2Ms = timeMs(
            iters,
            src.data(),
            src.size(),
            dst.data(),
            [&]
            { avx2(src.data(), c.srcW, c.srcH, m, dst.data(), c.dstW, c.dstH); });
        report("avx2", outPixels, avx2Ms, scalarMs, "Mpix/s");
    }
#endif
    std::printf("\n");
}

void benchSwap(long long pixels)
{
    auto src = makeBuffer(static_cast<int>(pixels) * 4);
    auto dst = Pixels(static_cast<int>(pixels) * 4);
    const auto count = static_cast<int>(pixels);
    const int iters =
        static_cast<int>(std::max<long long>(20, 400'000'000LL / pixels));

    const auto scalarMs = timeMs(
        iters,
        src.data(),
        src.size(),
        dst.data(),
        [&] { esimd::backends::swapRedBlue_scalar(src.data(), dst.data(), count); });
    const auto simd = baselineSwap();
    const auto simdMs = timeMs(iters,
                               src.data(),
                               src.size(),
                               dst.data(),
                               [&] { simd(src.data(), dst.data(), count); });

    std::printf("  %5.1f Mpix | scalar %8.3f ms %7.1f Mpix/s",
                static_cast<double>(pixels) / 1'000'000.0,
                scalarMs,
                perSec(pixels, scalarMs));
    report(baselineName(), pixels, simdMs, scalarMs, "Mpix/s");

#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
    {
        const auto avx2Ms = timeMs(
            iters,
            src.data(),
            src.size(),
            dst.data(),
            [&]
            { esimd::backends::swapRedBlue_avx2(src.data(), dst.data(), count); });
        report("avx2", pixels, avx2Ms, scalarMs, "Mpix/s");
    }
#endif
    std::printf("\n");
}

SwapFn baselineUnpremultiply()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::unpremultiplyRgba8_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::unpremultiplyRgba8_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::unpremultiplyRgba8_wasm;
#else
    return &esimd::backends::unpremultiplyRgba8_scalar;
#endif
}

// What a caller would write by hand: a table of rounded-up 24-bit reciprocals
// and an early out for opaque pixels.
void tableUnpremultiply(const std::uint8_t* in, std::uint8_t* out, int pixelCount)
{
    static const auto reciprocals = []
    {
        auto table = EA::Array<std::uint32_t, 256> {};
        for (int alpha = 1; alpha < 256; ++alpha)
            table[alpha] =
                static_cast<std::uint32_t>(((1 << 24) + alpha - 1) / alpha);
        return table;
    }();

    ESIMD_NO_VECTORIZE
    for (int pixel = 0; pixel < pixelCount; ++pixel, in += 4, out += 4)
    {
        const auto alpha = in[3];
        if (alpha == 255)
        {
            std::memcpy(out, in, 4);
            continue;
        }

        const auto reciprocal = std::uint64_t {reciprocals[alpha]};
        const auto straighten = [&](int colour)
        {
            const auto numerator =
                static_cast<std::uint64_t>(colour * 255 + alpha / 2);
            return static_cast<std::uint8_t>(std::min<std::uint64_t>(
                (numerator * reciprocal) >> 24, std::uint64_t {255}));
        };

        out[0] = straighten(in[0]);
        out[1] = straighten(in[1]);
        out[2] = straighten(in[2]);
        out[3] = alpha;
    }
}

enum class Opacity
{
    Opaque,
    Translucent,
    Mixed
};

// Mixed is a sprite sheet's shape: 64-pixel rows with a transparent margin, an
// opaque middle and four translucent pixels at each edge between them.
int benchAlpha(Opacity opacity, int pixel)
{
    if (opacity == Opacity::Opaque)
        return 255;

    const auto translucent = 1 + (pixel * 7) % 254;
    if (opacity == Opacity::Translucent)
        return translucent;

    const auto fromEdge = std::min(pixel % 64, 63 - pixel % 64);
    if (fromEdge < 10)
        return 0;
    return fromEdge < 14 ? translucent : 255;
}

Pixels makePremultiplied(Opacity opacity, int pixelCount)
{
    auto data = makeBuffer(pixelCount * 4);
    for (int pixel = 0; pixel < pixelCount; ++pixel)
    {
        const auto alpha = benchAlpha(opacity, pixel);
        for (int c = 0; c < 3; ++c)
            data[pixel * 4 + c] =
                static_cast<std::uint8_t>(data[pixel * 4 + c] * alpha / 255);
        data[pixel * 4 + 3] = static_cast<std::uint8_t>(alpha);
    }
    return data;
}

void benchUnpremultiply(const char* name, Opacity opacity)
{
    constexpr auto count = 1'000'000;
    constexpr auto iters = 400;
    auto src = makePremultiplied(opacity, count);
    auto dst = Pixels(src.size());

    const auto time = [&](SwapFn fn)
    {
        return timeMs(iters,
                      src.data(),
                      src.size(),
                      dst.data(),
                      [&] { fn(src.data(), dst.data(), count); });
    };

    const auto tableMs = time(&tableUnpremultiply);
    std::printf("  %-11s | table %8.3f ms %7.1f Mpix/s",
                name,
                tableMs,
                perSec(count, tableMs));

    const auto row = [&](const char* backend, SwapFn fn)
    { report(backend, count, time(fn), tableMs, "Mpix/s"); };

    row("scalar", &esimd::backends::unpremultiplyRgba8_scalar);
    row(baselineName(), baselineUnpremultiply());
#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
        row("avx2", &esimd::backends::unpremultiplyRgba8_avx2);
#endif
    std::printf("\n");
}

SwapFn baselineComposite()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::compositeOverBlackToBgra_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::compositeOverBlackToBgra_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::compositeOverBlackToBgra_wasm;
#else
    return &esimd::backends::compositeOverBlackToBgra_scalar;
#endif
}

// What a caller would write by hand, left open to auto-vectorization: the
// kernel has to beat what the compiler makes of this.
void plainComposite(const std::uint8_t* src,
                    int srcStride,
                    std::uint8_t* dst,
                    int dstStride,
                    int width,
                    int height)
{
    for (auto y = 0; y < height; ++y)
    {
        const auto* s = src + y * srcStride;
        auto* d = dst + y * dstStride;

        for (auto x = 0; x < width; ++x)
        {
            auto r = s[x * 4 + 0];
            auto g = s[x * 4 + 1];
            auto b = s[x * 4 + 2];
            auto a = s[x * 4 + 3];

            auto overBlack = [&](std::uint8_t c) -> std::uint8_t
            { return static_cast<std::uint8_t>((c * a + 127) / 255); };

            d[x * 4 + 0] = overBlack(b);
            d[x * 4 + 1] = overBlack(g);
            d[x * 4 + 2] = overBlack(r);
            d[x * 4 + 3] = 255;
        }
    }
}

Pixels makeStraight(Opacity opacity, int pixelCount)
{
    auto data = makeBuffer(pixelCount * 4);
    for (int pixel = 0; pixel < pixelCount; ++pixel)
        data[pixel * 4 + 3] = static_cast<std::uint8_t>(benchAlpha(opacity, pixel));
    return data;
}

void benchComposite(const char* name, Opacity opacity)
{
    constexpr auto width = 1024;
    constexpr auto height = 1024;
    constexpr auto stride = width * 4;
    constexpr auto count = width * height;
    constexpr auto iters = 400;
    auto src = makeStraight(opacity, count);
    auto dst = Pixels(src.size());

    const auto time = [&](auto&& run)
    { return timeMs(iters, src.data(), src.size(), dst.data(), run); };

    const auto plainMs = time(
        [&]
        { plainComposite(src.data(), stride, dst.data(), stride, width, height); });
    std::printf("  %-11s | plain %8.3f ms %7.1f Mpix/s",
                name,
                plainMs,
                perSec(count, plainMs));

    const auto row = [&](const char* backend, SwapFn fn)
    {
        const auto ms = time(
            [&]
            {
                for (int y = 0; y < height; ++y)
                    fn(src.data() + y * stride, dst.data() + y * stride, width);
            });
        report(backend, count, ms, plainMs, "Mpix/s");
    };

    row("scalar", &esimd::backends::compositeOverBlackToBgra_scalar);
    row(baselineName(), baselineComposite());
#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
        row("avx2", &esimd::backends::compositeOverBlackToBgra_avx2);
#endif
    std::printf("\n");
}

using Nv12RowFn = void (*)(const std::uint8_t*,
                           const std::uint8_t*,
                           const esimd::YuvToRgb&,
                           std::uint8_t*,
                           int);

Nv12RowFn baselineNv12()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::convertNv12RowToRgba_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::convertNv12RowToRgba_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::convertNv12RowToRgba_wasm;
#else
    return &esimd::backends::convertNv12RowToRgba_scalar;
#endif
}

std::uint8_t nv12ToByte(float value)
{
    return static_cast<std::uint8_t>(std::clamp(value + 0.5f, 0.0f, 255.0f));
}

// What a caller would write by hand, left open to auto-vectorization.
void plainNv12(const std::uint8_t* luma,
               const std::uint8_t* chroma,
               int stride,
               const esimd::YuvToRgb& k,
               std::uint8_t* dst,
               int width,
               int height)
{
    const auto lastPair = (width / 2 - 1) * 2;
    const auto lastChromaRow = height / 2 - 1;

    for (auto y = 0; y < height; ++y)
    {
        const auto* lumaRow = luma + y * stride;
        const auto* chromaRow = chroma + std::min(y / 2, lastChromaRow) * stride;
        auto* outRow = dst + y * width * 4;

        for (auto x = 0; x < width; ++x)
        {
            auto pair = std::min((x / 2) * 2, lastPair);
            auto l = ((float) lumaRow[x] - k.lumaOffset) * k.lumaScale;
            auto u = ((float) chromaRow[pair] - 128.0f) * k.chromaScale;
            auto v = ((float) chromaRow[pair + 1] - 128.0f) * k.chromaScale;

            auto* pixel = outRow + x * 4;
            pixel[0] = nv12ToByte(l + k.redV * v);
            pixel[1] = nv12ToByte(l - k.greenU * u - k.greenV * v);
            pixel[2] = nv12ToByte(l + k.blueU * u);
            pixel[3] = 255;
        }
    }
}

void benchNv12(int width, int height)
{
    const auto count = width * height;
    constexpr auto iters = 200;
    auto luma = makeBuffer(count);
    const auto chroma = makeBuffer(count / 2);
    auto dst = Pixels(count * 4);
    const auto transform = esimd::YuvToRgb {};

    const auto time = [&](auto&& run)
    { return timeMs(iters, luma.data(), luma.size(), dst.data(), run); };

    const auto plainMs = time(
        [&]
        {
            plainNv12(luma.data(),
                      chroma.data(),
                      width,
                      transform,
                      dst.data(),
                      width,
                      height);
        });
    std::printf("  %4dx%-6d | plain %8.3f ms %7.1f Mpix/s",
                width,
                height,
                plainMs,
                perSec(count, plainMs));

    const auto row = [&](const char* backend, Nv12RowFn fn)
    {
        const auto ms = time(
            [&]
            {
                for (int y = 0; y < height; ++y)
                    fn(luma.data() + y * width,
                       chroma.data() + y / 2 * width,
                       transform,
                       dst.data() + y * width * 4,
                       width);
            });
        report(backend, count, ms, plainMs, "Mpix/s");
    };

    row("scalar", &esimd::backends::convertNv12RowToRgba_scalar);
    row(baselineName(), baselineNv12());
#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
        row("avx2", &esimd::backends::convertNv12RowToRgba_avx2);
#endif
    std::printf("\n");
}

using HalveBoxRowFn =
    void (*)(const std::uint8_t*, const std::uint8_t*, int, std::uint8_t*, int);

HalveBoxRowFn baselineHalveBox()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::halveBoxRow_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::halveBoxRow_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::halveBoxRow_wasm;
#else
    return &esimd::backends::halveBoxRow_scalar;
#endif
}

// What a caller would write by hand for any size and channel count, left open to
// auto-vectorization.
void plainHalveBox(const std::uint8_t* src,
                   int srcWidth,
                   int srcHeight,
                   std::uint8_t* dst,
                   int channels)
{
    const auto dstWidth = std::max(1, srcWidth / 2);
    const auto dstHeight = std::max(1, srcHeight / 2);
    const auto srcPitch = srcWidth * channels;

    for (auto y = 0; y < dstHeight; ++y)
        for (auto x = 0; x < dstWidth; ++x)
        {
            const auto x0 = x * 2;
            const auto y0 = y * 2;
            const auto x1 = x0 + 1 < srcWidth ? x0 + 1 : x0;
            const auto y1 = y0 + 1 < srcHeight ? y0 + 1 : y0;

            for (auto c = 0; c < channels; ++c)
            {
                const auto at = [&](int sx, int sy)
                { return (int) src[sy * srcPitch + sx * channels + c]; };

                const auto sum = at(x0, y0) + at(x1, y0) + at(x0, y1) + at(x1, y1);
                dst[(y * dstWidth + x) * channels + c] =
                    static_cast<std::uint8_t>((sum + 2) / 4);
            }
        }
}

// `size` is even, and the rates count source pixels.
void benchHalveBox(int size, int channels)
{
    const auto count = size * size;
    const auto srcPitch = size * channels;
    const auto dstPitch = srcPitch / 2;
    const auto iters = std::max(20, 400'000'000 / (count * channels));
    auto src = makeBuffer(count * channels);
    auto dst = Pixels(src.size() / 4);

    const auto time = [&](auto&& run)
    { return timeMs(iters, src.data(), src.size(), dst.data(), run); };

    const auto plainMs =
        time([&] { plainHalveBox(src.data(), size, size, dst.data(), channels); });
    std::printf("  %4dx%-4d x%d | plain %8.3f ms %7.1f Mpix/s",
                size,
                size,
                channels,
                plainMs,
                perSec(count, plainMs));

    const auto row = [&](const char* backend, HalveBoxRowFn fn)
    {
        const auto ms = time(
            [&]
            {
                for (int y = 0; y < size / 2; ++y)
                {
                    const auto* top = src.data() + y * 2 * srcPitch;
                    fn(top,
                       top + srcPitch,
                       size,
                       dst.data() + y * dstPitch,
                       channels);
                }
            });
        report(backend, count, ms, plainMs, "Mpix/s");
    };

    row("scalar", &esimd::backends::halveBoxRow_scalar);
    row(baselineName(), baselineHalveBox());
#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
        row("avx2", &esimd::backends::halveBoxRow_avx2);
#endif
    std::printf("\n");
}

void benchHalveBoxes()
{
    std::printf("\nhalveBox (plain loop vs ESIMD, by channel count):\n");
    for (int size: {256, 2048})
        for (int channels: {1, 2, 4})
            benchHalveBox(size, channels);
}

void benchArrayOps(int count)
{
    auto a = makeFloats(count, 17, 1);
    auto b = makeFloats(count, 23, 1);
    auto c = makeFloats(count, 5, 1);
    auto out = Floats(count);
    const int iters = std::max(20, 400'000'000 / count);

    std::printf("  %d elements:\n", count);

    const auto row = [&](const char* name, auto scalarRun, auto simdRun)
    {
        const auto scalarMs =
            timeMs(iters, bytes(a), a.size() * 4, bytes(out), scalarRun);
        const auto simdMs =
            timeMs(iters, bytes(a), a.size() * 4, bytes(out), simdRun);
        std::printf("    %-16s | scalar %8.3f ms %7.1f Melem/s",
                    name,
                    scalarMs,
                    perSec(count, scalarMs));
        report(baselineName(), count, simdMs, scalarMs, "Melem/s");
        std::printf("\n");
    };

    row(
        "add",
        [&] { scalarAdd(a.data(), b.data(), out.data(), count); },
        [&] { esimd::add(a.data(), b.data(), out.data(), count); });
    row(
        "subtract",
        [&] { scalarSubtract(a.data(), b.data(), out.data(), count); },
        [&] { esimd::subtract(a.data(), b.data(), out.data(), count); });
    row(
        "multiply",
        [&] { scalarMultiply(a.data(), b.data(), out.data(), count); },
        [&] { esimd::multiply(a.data(), b.data(), out.data(), count); });
    row(
        "multiplyByScalar",
        [&] { scalarMultiplyByScalar(a.data(), 3.f, out.data(), count); },
        [&] { esimd::multiplyByScalar(a.data(), 3.f, out.data(), count); });
    row(
        "multiplyAdd",
        [&] { scalarMultiplyAdd(a.data(), b.data(), c.data(), out.data(), count); },
        [&]
        { esimd::multiplyAdd(a.data(), b.data(), c.data(), out.data(), count); });
    row(
        "add in place",
        [&] { scalarAdd(out.data(), b.data(), out.data(), count); },
        [&] { esimd::add(out.data(), b.data(), out.data(), count); });
    row(
        "scale in place",
        [&] { scalarMultiplyByScalar(out.data(), -1.f, out.data(), count); },
        [&] { esimd::multiplyByScalar(out.data(), -1.f, out.data(), count); });
    row(
        "accumulate",
        [&]
        { scalarMultiplyAdd(a.data(), b.data(), out.data(), out.data(), count); },
        [&]
        { esimd::multiplyAdd(a.data(), b.data(), out.data(), out.data(), count); });
}

// Non-vectorized std:: references for the math functions.
template <float (*Fn)(float)>
void scalarMath(const float* a, float* out, int n)
{
    ESIMD_NO_VECTORIZE
    for (int i = 0; i < n; ++i)
        out[i] = Fn(a[i]);
}

float stdExp(float x)
{
    return std::exp(x);
}
float stdExp2(float x)
{
    return std::exp2(x);
}
float stdLog(float x)
{
    return std::log(x);
}
float stdLog2(float x)
{
    return std::log2(x);
}
float stdLog10(float x)
{
    return std::log10(x);
}
float stdSin(float x)
{
    return std::sin(x);
}
float stdCos(float x)
{
    return std::cos(x);
}
float stdTan(float x)
{
    return std::tan(x);
}
float stdAtan(float x)
{
    return std::atan(x);
}
float stdTanh(float x)
{
    return std::tanh(x);
}

using MathFn = void (*)(const float*, float*, int);
using MathPairFn = void (*)(const float*, const float*, float*, int);

constexpr auto mathCount = 4096;

Floats makeSecondInputs()
{
    auto inputs = Floats(mathCount);
    for (int i = 0; i < mathCount; ++i)
        inputs[i] = static_cast<float>((i * 53) % 1000 - 500) * 0.008f;
    return inputs;
}

// pow or atan2 as a function of its first input alone, with the second in
// [-4, 4).
template <MathPairFn Fn>
void withSecondInput(const float* a, float* out, int n)
{
    static const auto second = makeSecondInputs();
    Fn(a, second.data(), out, n);
}

void stdAtan2(const float* y, const float* x, float* out, int n)
{
    ESIMD_NO_VECTORIZE
    for (int i = 0; i < n; ++i)
        out[i] = std::atan2(y[i], x[i]);
}

void stdPow(const float* a, const float* b, float* out, int n)
{
    ESIMD_NO_VECTORIZE
    for (int i = 0; i < n; ++i)
        out[i] = std::pow(a[i], b[i]);
}

struct MathRow
{
    const char* name;
    MathFn reference;
    MathFn scalar;
    MathFn baseline;
    MathFn avx2;
    MathFn avx512;
};

EA::Vector<MathRow> mathRows()
{
    using namespace esimd::backends;
    const char* names[] = {"exp",
                           "exp2",
                           "log",
                           "log2",
                           "log10",
                           "sin",
                           "fastSin",
                           "cos",
                           "fastCos",
                           "tan",
                           "atan",
                           "tanh",
                           "pow",
                           "atan2"};
    constexpr auto rowCount = static_cast<int>(std::size(names));
    const MathFn references[] = {&scalarMath<stdExp>,
                                 &scalarMath<stdExp2>,
                                 &scalarMath<stdLog>,
                                 &scalarMath<stdLog2>,
                                 &scalarMath<stdLog10>,
                                 &scalarMath<stdSin>,
                                 &scalarMath<stdSin>,
                                 &scalarMath<stdCos>,
                                 &scalarMath<stdCos>,
                                 &scalarMath<stdTan>,
                                 &scalarMath<stdAtan>,
                                 &scalarMath<stdTanh>,
                                 &withSecondInput<stdPow>,
                                 &withSecondInput<stdAtan2>};
    const MathFn scalars[] = {&exp_scalar,
                              &exp2_scalar,
                              &log_scalar,
                              &log2_scalar,
                              &log10_scalar,
                              &sin_scalar,
                              &fastSin_scalar,
                              &cos_scalar,
                              &fastCos_scalar,
                              &tan_scalar,
                              &atan_scalar,
                              &tanh_scalar,
                              &withSecondInput<pow_scalar>,
                              &withSecondInput<atan2_scalar>};
#if defined(__x86_64__) || defined(_M_X64)
    const MathFn baselines[] = {&exp_sse2,
                                &exp2_sse2,
                                &log_sse2,
                                &log2_sse2,
                                &log10_sse2,
                                &sin_sse2,
                                &fastSin_sse2,
                                &cos_sse2,
                                &fastCos_sse2,
                                &tan_sse2,
                                &atan_sse2,
                                &tanh_sse2,
                                &withSecondInput<pow_sse2>,
                                &withSecondInput<atan2_sse2>};
#elif defined(__aarch64__) || defined(_M_ARM64)
    const MathFn baselines[] = {&exp_neon,
                                &exp2_neon,
                                &log_neon,
                                &log2_neon,
                                &log10_neon,
                                &sin_neon,
                                &fastSin_neon,
                                &cos_neon,
                                &fastCos_neon,
                                &tan_neon,
                                &atan_neon,
                                &tanh_neon,
                                &withSecondInput<pow_neon>,
                                &withSecondInput<atan2_neon>};
#elif defined(__wasm_simd128__)
    const MathFn baselines[] = {&exp_wasm,
                                &exp2_wasm,
                                &log_wasm,
                                &log2_wasm,
                                &log10_wasm,
                                &sin_wasm,
                                &fastSin_wasm,
                                &cos_wasm,
                                &fastCos_wasm,
                                &tan_wasm,
                                &atan_wasm,
                                &tanh_wasm,
                                &withSecondInput<pow_wasm>,
                                &withSecondInput<atan2_wasm>};
#else
    const auto& baselines = scalars;
#endif
    MathFn avx2[rowCount] = {};
#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
    {
        const MathFn available[] = {&exp_avx2,
                                    &exp2_avx2,
                                    &log_avx2,
                                    &log2_avx2,
                                    &log10_avx2,
                                    &sin_avx2,
                                    &fastSin_avx2,
                                    &cos_avx2,
                                    &fastCos_avx2,
                                    &tan_avx2,
                                    &atan_avx2,
                                    &tanh_avx2,
                                    &withSecondInput<pow_avx2>,
                                    &withSecondInput<atan2_avx2>};
        std::copy(std::begin(available), std::end(available), avx2);
    }
#endif
    MathFn avx512[rowCount] = {};
#if defined(ESIMD_HAS_AVX512)
    if (esimd::cpu::hasAvx512())
    {
        const MathFn available[] = {&exp_avx512,
                                    &exp2_avx512,
                                    &log_avx512,
                                    &log2_avx512,
                                    &log10_avx512,
                                    &sin_avx512,
                                    &fastSin_avx512,
                                    &cos_avx512,
                                    &fastCos_avx512,
                                    &tan_avx512,
                                    &atan_avx512,
                                    &tanh_avx512,
                                    &withSecondInput<pow_avx512>,
                                    &withSecondInput<atan2_avx512>};
        std::copy(std::begin(available), std::end(available), avx512);
    }
#endif

    auto rows = EA::Vector<MathRow> {};
    for (int i = 0; i < rowCount; ++i)
        rows.add(
            {names[i], references[i], scalars[i], baselines[i], avx2[i], avx512[i]});
    return rows;
}

// The std:: function (scalar, not vectorized) against ESIMD's scalar oracle,
// its baseline SIMD backend and, where the CPU has them, AVX2 and AVX-512.
// The inputs lie in (0, 8), inside every function's domain. Only the lowest byte
// of the first is perturbed, which keeps them there.
void benchMath()
{
    constexpr auto count = mathCount;
    auto a = Floats(count);
    for (int i = 0; i < count; ++i)
        a[i] = static_cast<float>((i * 37) % 1000 + 1) * 0.008f;
    auto out = Floats(count);
    const int iters = std::max(20, 40'000'000 / count);

    for (const auto& row: mathRows())
    {
        const auto time = [&](MathFn fn)
        {
            return timeMs(iters,
                          bytes(a),
                          1,
                          bytes(out),
                          [&] { fn(a.data(), out.data(), count); });
        };

        const auto referenceMs = time(row.reference);
        std::printf("    %-7s | std    %8.3f ms %7.1f Melem/s",
                    row.name,
                    referenceMs,
                    perSec(count, referenceMs));
        report("esimd", count, time(row.scalar), referenceMs, "Melem/s");
        report(baselineName(), count, time(row.baseline), referenceMs, "Melem/s");
        if (row.avx2 != nullptr)
            report("avx2", count, time(row.avx2), referenceMs, "Melem/s");
        if (row.avx512 != nullptr)
            report("avx512", count, time(row.avx512), referenceMs, "Melem/s");
        std::printf("\n");
    }
}

// A text scan: a buffer of plain string bytes with the one special byte at the
// very end, so every backend walks the whole thing. The input is left alone
// (perturbing it would plant an early hit); the result is what the sink
// observes instead.
void benchFindFirst(int count)
{
    static constexpr auto stringSpecial =
        esimd::anyOf('"', '\\') | esimd::below(0x20);

    auto text = Pixels(count);
    for (int i = 0; i < count; ++i)
        text[i] = 'a';
    text[count - 1] = '"';
    std::uint8_t scratch[1] = {0};
    std::uint8_t result[4] = {0, 0, 0, 0};
    const int iters = std::max(20, 400'000'000 / count);

    const auto run = [&](auto fn)
    {
        return [&, fn]
        {
            const auto index = fn(text.data(), count, stringSpecial);
            std::memcpy(result, &index, sizeof(int));
        };
    };

    const auto scalarMs =
        timeMs(iters, scratch, 1, result, run(&esimd::backends::findFirst_scalar));
    const auto simdMs = timeMs(iters, scratch, 1, result, run(baselineFindFirst()));

    std::printf("  %9d bytes | scalar %8.3f ms %7.1f MB/s",
                count,
                scalarMs,
                perSec(count, scalarMs));
    report(baselineName(), count, simdMs, scalarMs, "MB/s");

#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
    {
        const auto avx2Ms =
            timeMs(iters, scratch, 1, result, run(&esimd::backends::findFirst_avx2));
        report("avx2", count, avx2Ms, scalarMs, "MB/s");
    }
#endif
    std::printf("\n");
}

using XorFn = void (*)(const std::uint8_t*, const std::uint8_t*, std::uint8_t*, int);

XorFn baselineXorRepeatingKey()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::xorRepeatingKey_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::xorRepeatingKey_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::xorRepeatingKey_wasm;
#else
    return &esimd::backends::xorRepeatingKey_scalar;
#endif
}

// Left open to auto-vectorization, as a caller's own loop would be.
void plainXorRepeatingKey(const std::uint8_t* in,
                          const std::uint8_t* key,
                          std::uint8_t* out,
                          int byteCount)
{
    for (int i = 0; i < byteCount; ++i)
        out[i] = static_cast<std::uint8_t>(in[i] ^ key[i % 4]);
}

// Masks one buffer over and over, in place as a received frame is, or into
// another. Times are in nanoseconds: 64 bytes take only a few. Every function is
// called through a volatile pointer, so that none is inlined into the loop.
void benchXorRepeatingKey(int byteCount, bool inPlace)
{
    auto src = makeBuffer(byteCount);
    auto separate = Pixels(byteCount);
    auto* out = inPlace ? src.data() : separate.data();
    const std::uint8_t key[] = {0x37, 0xFA, 0x21, 0x8D};
    const auto iters =
        static_cast<int>(std::min(20'000'000LL, 4'000'000'000LL / byteCount));

    const auto bestNs = [&](XorFn fn)
    {
        XorFn volatile call = fn;
        auto best = 1.0e30;
        for (int repeat = 0; repeat < 5; ++repeat)
            best = std::min(best,
                            timeMs(iters,
                                   src.data(),
                                   byteCount,
                                   out,
                                   [&] { call(src.data(), key, out, byteCount); }));
        return best * 1.0e6;
    };

    const auto plainNs = bestNs(&plainXorRepeatingKey);
    const auto gigabytes = [&](double ns) { return byteCount / ns; };

    std::printf("  %7d bytes %-8s | plain %9.1f ns %6.1f GB/s",
                byteCount,
                inPlace ? "in place" : "separate",
                plainNs,
                gigabytes(plainNs));

    const auto row = [&](const char* name, XorFn fn)
    {
        const auto ns = bestNs(fn);
        std::printf(" | %-5s %9.1f ns %6.1f GB/s %5.2fx",
                    name,
                    ns,
                    gigabytes(ns),
                    plainNs / ns);
    };

    row(baselineName(), baselineXorRepeatingKey());
#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
        row("avx2", &esimd::backends::xorRepeatingKey_avx2);
#endif
    std::printf("\n");
}

void benchXorRepeatingKeys()
{
    std::printf("\nxorRepeatingKey (plain loop vs ESIMD):\n");
    for (int byteCount: {64, 4096, 1 << 20})
        for (bool inPlace: {true, false})
            benchXorRepeatingKey(byteCount, inPlace);
}

// Branch-free loops over 32-bit words, left open to auto-vectorization.
namespace plainHalves
{
std::int32_t selectBelow(std::int32_t magnitude,
                         std::int32_t limit,
                         std::int32_t whenBelow,
                         std::int32_t otherwise)
{
    const auto below = (magnitude - limit) >> 31;
    return (whenBelow & below) | (otherwise & ~below);
}

std::uint32_t widen(std::uint32_t half)
{
    const auto magnitude = static_cast<std::int32_t>(half & 0x7FFFu);
    const auto subnormal =
        std::bit_cast<std::int32_t>(static_cast<float>(magnitude) * 0x1p-24f);
    const auto shifted = magnitude << 13;
    const auto finite =
        selectBelow(magnitude, 0x400, subnormal, shifted + 0x38000000);
    const auto widened =
        selectBelow(magnitude, 0x7C00, finite, shifted | 0x7F800000);
    return ((half & 0x8000u) << 16) | static_cast<std::uint32_t>(widened);
}

std::uint32_t narrow(std::uint32_t bits)
{
    const auto magnitude = static_cast<std::int32_t>(bits & 0x7FFFFFFFu);
    const auto sum = std::bit_cast<float>(magnitude) + 0.5f;
    const auto subnormal = std::bit_cast<std::int32_t>(sum) - 0x3F000000;
    const auto rebiased = magnitude - 0x38000000;
    const auto normal = (rebiased + 0xFFF + ((rebiased >> 13) & 1)) >> 13;
    const auto nan = 0x7E00 | ((magnitude >> 13) & 0x3FF);
    const auto finite = selectBelow(magnitude, 0x38800000, subnormal, normal);
    const auto number = selectBelow(magnitude, 0x477FF000, finite, 0x7C00);
    const auto narrowed = selectBelow(magnitude, 0x7F800001, number, nan);
    return ((bits >> 16) & 0x8000u) | static_cast<std::uint32_t>(narrowed);
}

std::uint32_t round(std::uint32_t bits)
{
    const auto magnitude = static_cast<std::int32_t>(bits & 0x7FFFFFFFu);
    const auto units = (std::bit_cast<float>(magnitude) + 0.5f) - 0.5f;
    const auto subnormal = std::bit_cast<std::int32_t>(units);
    const auto roundedUp = bits + 0xFFFu + ((bits >> 13) & 1u);
    const auto normal = static_cast<std::int32_t>(roundedUp & 0x7FFFE000u);
    const auto nan = (magnitude & 0x7FFFE000) | 0x400000;
    const auto finite = selectBelow(magnitude, 0x38800000, subnormal, normal);
    const auto number = selectBelow(magnitude, 0x477FF000, finite, 0x7F800000);
    const auto rounded = selectBelow(magnitude, 0x7F800001, number, nan);
    return (bits & 0x80000000u) | static_cast<std::uint32_t>(rounded);
}

void widenHalves(const std::uint16_t* in, float* out, int count)
{
    for (int i = 0; i < count; ++i)
        out[i] = std::bit_cast<float>(widen(in[i]));
}

void widenWords(const std::uint32_t* in, float* out, int count)
{
    for (int i = 0; i < count; ++i)
        out[i] = std::bit_cast<float>(widen(in[i]));
}

void narrowToHalves(const float* in, std::uint16_t* out, int count)
{
    for (int i = 0; i < count; ++i)
        out[i] =
            static_cast<std::uint16_t>(narrow(std::bit_cast<std::uint32_t>(in[i])));
}

void roundToHalves(const float* in, float* out, int count)
{
    for (int i = 0; i < count; ++i)
        out[i] = std::bit_cast<float>(round(std::bit_cast<std::uint32_t>(in[i])));
}
} // namespace plainHalves

template <class In, class Out>
struct HalfFloatRow
{
    using Fn = void (*)(const In*, Out*, int);

    const char* name;
    Fn plain;
    Fn scalar;
    Fn baseline;
    Fn avx2 = nullptr;
    Fn avx512 = nullptr;
};

template <class In, class Out>
void benchHalfFloat(const HalfFloatRow<In, Out>& row, const EA::Vector<In>& source)
{
    auto in = source;
    auto out = EA::Vector<Out>(in.size());
    const auto count = static_cast<int>(in.size());
    const auto iters = 200'000'000 / count;

    const auto bestNs = [&](typename HalfFloatRow<In, Out>::Fn fn)
    {
        typename HalfFloatRow<In, Out>::Fn volatile call = fn;
        auto best = 1.0e30;
        for (int repeat = 0; repeat < 5; ++repeat)
            best = std::min(best,
                            timeMs(iters,
                                   reinterpret_cast<std::uint8_t*>(in.data()),
                                   count,
                                   reinterpret_cast<std::uint8_t*>(out.data()),
                                   [&] { call(in.data(), out.data(), count); }));
        return best * 1.0e6 / count;
    };

    const auto plainNs = bestNs(row.plain);
    std::printf("  %-14s %5d | plain %6.3f ns", row.name, count, plainNs);

    const auto column = [&](const char* name, auto fn)
    {
        if (fn == nullptr)
            return;
        const auto ns = bestNs(fn);
        std::printf(" | %-6s %6.3f ns %5.2fx", name, ns, plainNs / ns);
    };

    column("scalar", row.scalar);
    column(baselineName(), row.baseline);
    column("avx2", row.avx2);
    column("avx512", row.avx512);
    std::printf("\n");
}

// Per value, on 64 of them (one chunk of an interpreter's batch) and on 4096.
void benchHalfFloats()
{
    using namespace esimd::backends;

#if defined(__x86_64__) || defined(_M_X64)
#define ESIMD_BENCH_BASELINE(function) &function##_sse2
#elif defined(__aarch64__) || defined(_M_ARM64)
#define ESIMD_BENCH_BASELINE(function) &function##_neon
#elif defined(__wasm_simd128__)
#define ESIMD_BENCH_BASELINE(function) &function##_wasm
#else
#define ESIMD_BENCH_BASELINE(function) &function##_scalar
#endif

    auto widen =
        HalfFloatRow<std::uint16_t, float> {"widenHalves",
                                            &plainHalves::widenHalves,
                                            &widenHalves_scalar,
                                            ESIMD_BENCH_BASELINE(widenHalves)};
    auto widenWords =
        HalfFloatRow<std::uint32_t, float> {"widen words",
                                            &plainHalves::widenWords,
                                            &widenHalves_scalar,
                                            ESIMD_BENCH_BASELINE(widenHalves)};
    auto narrow =
        HalfFloatRow<float, std::uint16_t> {"narrowToHalves",
                                            &plainHalves::narrowToHalves,
                                            &narrowToHalves_scalar,
                                            ESIMD_BENCH_BASELINE(narrowToHalves)};
    auto round = HalfFloatRow<float, float> {"roundToHalves",
                                             &plainHalves::roundToHalves,
                                             &roundToHalves_scalar,
                                             ESIMD_BENCH_BASELINE(roundToHalves)};
#undef ESIMD_BENCH_BASELINE

#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
    {
        widen.avx2 = &widenHalves_avx2;
        widenWords.avx2 = &widenHalves_avx2;
        narrow.avx2 = &narrowToHalves_avx2;
        round.avx2 = &roundToHalves_avx2;
    }
#endif
#if defined(ESIMD_HAS_AVX512)
    if (esimd::cpu::hasAvx512())
    {
        widen.avx512 = &widenHalves_avx512;
        widenWords.avx512 = &widenHalves_avx512;
        narrow.avx512 = &narrowToHalves_avx512;
        round.avx512 = &roundToHalves_avx512;
    }
#endif

    std::printf("\nhalf-precision floats (plain loop vs ESIMD, per value):\n");
    for (int count: {64, 4096})
    {
        auto halves = EA::Vector<std::uint16_t>(count);
        auto words = EA::Vector<std::uint32_t>(count);
        auto floats = Floats(count);
        for (int i = 0; i < count; ++i)
        {
            halves[i] = static_cast<std::uint16_t>(i * 40503);
            words[i] = halves[i];
            floats[i] =
                std::ldexp(static_cast<float>(i * 7919 % 1000 - 500), i % 40 - 30);
        }

        benchHalfFloat(widen, halves);
        benchHalfFloat(widenWords, words);
        benchHalfFloat(narrow, floats);
        benchHalfFloat(round, floats);
    }
}

using ReadInterpolatedFn = void (*)(const float*, double, double, float*, int);

ReadInterpolatedFn baselineReadInterpolated()
{
#if defined(__x86_64__) || defined(_M_X64)
    return &esimd::backends::readInterpolated_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &esimd::backends::readInterpolated_neon;
#elif defined(__wasm_simd128__)
    return &esimd::backends::readInterpolated_wasm;
#else
    return &esimd::backends::readInterpolated_scalar;
#endif
}

// Left open to auto-vectorization, as a caller's own loop would be.
void plainReadInterpolated(
    const float* in, double position, double step, float* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto p = position + i * step;
        const auto index = static_cast<int>(p);
        const auto fraction = static_cast<float>(p - index);
        out[i] = in[index] + (in[index + 1] - in[index]) * fraction;
    }
}

// Reads the same samples over and over, as from the L1 or L2 cache. Every function
// is called through a volatile pointer, so that none is inlined into the loop.
void benchReadInterpolated(int count, double step)
{
    constexpr auto position = 0.3;
    auto source = makeFloats(static_cast<int>(position + count * step) + 2, 97, -48);
    auto out = Floats(count);
    const auto iters = 40'000'000 / count;

    const auto bestNs = [&](ReadInterpolatedFn fn)
    {
        ReadInterpolatedFn volatile call = fn;
        auto best = 1.0e30;
        for (int repeat = 0; repeat < 7; ++repeat)
            best = std::min(
                best,
                timeMs(iters,
                       bytes(source),
                       1,
                       bytes(out),
                       [&]
                       { call(source.data(), position, step, out.data(), count); }));
        return best * 1.0e6 / count;
    };

    const auto plainNs = bestNs(&plainReadInterpolated);
    std::printf(
        "  %5d samples, step %.4f | plain %.3f ns/sample", count, step, plainNs);

    const auto row = [&](const char* name, ReadInterpolatedFn fn)
    {
        const auto ns = bestNs(fn);
        std::printf(" | %-5s %.3f %5.2fx", name, ns, plainNs / ns);
    };

    row(baselineName(), baselineReadInterpolated());
#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
        row("avx2", &esimd::backends::readInterpolated_avx2);
#endif
    std::printf("\n");
}

void benchReadsInterpolated()
{
    std::printf("\nreadInterpolated (plain loop vs ESIMD):\n");
    for (int count: {32, 128, 1024})
        for (double step: {0.25, 1.0594631, 4.0})
            benchReadInterpolated(count, step);
}

// Left open to auto-vectorization, as a caller's own loops would be.
namespace plainSamples
{
void deinterleave(const float* in, float* left, float* right, int frames)
{
    for (int i = 0; i < frames; ++i)
    {
        left[i] = in[2 * i];
        right[i] = in[2 * i + 1];
    }
}

void interleave(const float* left, const float* right, float* out, int frames)
{
    for (int i = 0; i < frames; ++i)
    {
        out[2 * i] = left[i];
        out[2 * i + 1] = right[i];
    }
}

void int16ToFloat(const std::uint8_t* in, float* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = in[2 * i] | (in[2 * i + 1] << 8);
        out[i] = static_cast<float>(static_cast<std::int16_t>(word)) / 32768.f;
    }
}

void int24ToFloat(const std::uint8_t* in, float* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = (static_cast<std::uint32_t>(in[3 * i]) << 8)
                          | (static_cast<std::uint32_t>(in[3 * i + 1]) << 16)
                          | (static_cast<std::uint32_t>(in[3 * i + 2]) << 24);
        out[i] = static_cast<float>(static_cast<std::int32_t>(word)) / 2147483648.f;
    }
}

std::uint32_t fullScale(float value)
{
    const auto x = static_cast<double>(value);
    if (std::isnan(x))
        return 0;
    if (x <= -1.0)
        return 0x80000000u;
    if (x >= 1.0)
        return 0x7FFFFFFFu;
    return static_cast<std::uint32_t>(
        static_cast<std::int32_t>(std::nearbyint(2147483647.0 * x)));
}

void floatToInt16(const float* in, std::uint8_t* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = fullScale(in[i]);
        out[2 * i] = static_cast<std::uint8_t>(word >> 16);
        out[2 * i + 1] = static_cast<std::uint8_t>(word >> 24);
    }
}

void floatToInt24(const float* in, std::uint8_t* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = fullScale(in[i]);
        out[3 * i] = static_cast<std::uint8_t>(word >> 8);
        out[3 * i + 1] = static_cast<std::uint8_t>(word >> 16);
        out[3 * i + 2] = static_cast<std::uint8_t>(word >> 24);
    }
}

void int32ToFloat(const std::uint8_t* in, float* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = static_cast<std::uint32_t>(in[4 * i])
                          | (static_cast<std::uint32_t>(in[4 * i + 1]) << 8)
                          | (static_cast<std::uint32_t>(in[4 * i + 2]) << 16)
                          | (static_cast<std::uint32_t>(in[4 * i + 3]) << 24);
        out[i] = static_cast<float>(static_cast<std::int32_t>(word)) / 2147483648.f;
    }
}

void floatToInt32(const float* in, std::uint8_t* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = fullScale(in[i]);
        out[4 * i] = static_cast<std::uint8_t>(word);
        out[4 * i + 1] = static_cast<std::uint8_t>(word >> 8);
        out[4 * i + 2] = static_cast<std::uint8_t>(word >> 16);
        out[4 * i + 3] = static_cast<std::uint8_t>(word >> 24);
    }
}

void int16BEToFloat(const std::uint8_t* in, float* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = in[2 * i + 1] | (in[2 * i] << 8);
        out[i] = static_cast<float>(static_cast<std::int16_t>(word)) / 32768.f;
    }
}

void int24BEToFloat(const std::uint8_t* in, float* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = (static_cast<std::uint32_t>(in[3 * i + 2]) << 8)
                          | (static_cast<std::uint32_t>(in[3 * i + 1]) << 16)
                          | (static_cast<std::uint32_t>(in[3 * i]) << 24);
        out[i] = static_cast<float>(static_cast<std::int32_t>(word)) / 2147483648.f;
    }
}

void int32BEToFloat(const std::uint8_t* in, float* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = static_cast<std::uint32_t>(in[4 * i + 3])
                          | (static_cast<std::uint32_t>(in[4 * i + 2]) << 8)
                          | (static_cast<std::uint32_t>(in[4 * i + 1]) << 16)
                          | (static_cast<std::uint32_t>(in[4 * i]) << 24);
        out[i] = static_cast<float>(static_cast<std::int32_t>(word)) / 2147483648.f;
    }
}

void floatToInt16BE(const float* in, std::uint8_t* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = fullScale(in[i]);
        out[2 * i] = static_cast<std::uint8_t>(word >> 24);
        out[2 * i + 1] = static_cast<std::uint8_t>(word >> 16);
    }
}

void floatToInt24BE(const float* in, std::uint8_t* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = fullScale(in[i]);
        out[3 * i] = static_cast<std::uint8_t>(word >> 24);
        out[3 * i + 1] = static_cast<std::uint8_t>(word >> 16);
        out[3 * i + 2] = static_cast<std::uint8_t>(word >> 8);
    }
}

void floatToInt32BE(const float* in, std::uint8_t* out, int count)
{
    for (int i = 0; i < count; ++i)
    {
        const auto word = fullScale(in[i]);
        out[4 * i] = static_cast<std::uint8_t>(word >> 24);
        out[4 * i + 1] = static_cast<std::uint8_t>(word >> 16);
        out[4 * i + 2] = static_cast<std::uint8_t>(word >> 8);
        out[4 * i + 3] = static_cast<std::uint8_t>(word);
    }
}
} // namespace plainSamples

template <class Fn>
struct SampleFormatRow
{
    const char* name;
    Fn plain;
    Fn baseline;
    Fn avx2 = nullptr;
};

// `run` calls the function it is given, which is a volatile pointer's, so that none
// is inlined into the loop.
template <class Fn, class Run>
void benchSampleFormat(
    const SampleFormatRow<Fn>& row, int count, Floats& in, Floats& out, Run run)
{
    const auto iters = 100'000'000 / count;

    const auto bestNs = [&](Fn fn)
    {
        Fn volatile call = fn;
        auto best = 1.0e30;
        for (int repeat = 0; repeat < 7; ++repeat)
            best = std::min(
                best, timeMs(iters, bytes(in), 1, bytes(out), [&] { run(call); }));
        return best * 1.0e6 / count;
    };

    const auto plainNs = bestNs(row.plain);
    std::printf("  %-14s %7d | plain %6.3f ns", row.name, count, plainNs);

    const auto column = [&](const char* name, Fn fn)
    {
        const auto ns = bestNs(fn);
        std::printf(" | %-5s %6.3f ns %5.2fx", name, ns, plainNs / ns);
    };

    column(baselineName(), row.baseline);
    if (row.avx2 != nullptr)
        column("avx2", row.avx2);
    std::printf("\n");
}

void benchSampleFormats()
{
    using namespace esimd::backends;

#if defined(__x86_64__) || defined(_M_X64)
#define ESIMD_BENCH_BASELINE(function) &function##_sse2
#elif defined(__aarch64__) || defined(_M_ARM64)
#define ESIMD_BENCH_BASELINE(function) &function##_neon
#elif defined(__wasm_simd128__)
#define ESIMD_BENCH_BASELINE(function) &function##_wasm
#else
#define ESIMD_BENCH_BASELINE(function) &function##_scalar
#endif
#define ESIMD_BENCH_ROW(function)                                                   \
    SampleFormatRow<decltype(&plainSamples::function)>                              \
    {                                                                               \
        #function, &plainSamples::function, ESIMD_BENCH_BASELINE(function)          \
    }

    auto split = ESIMD_BENCH_ROW(deinterleave);
    auto join = ESIMD_BENCH_ROW(interleave);
    auto from16 = ESIMD_BENCH_ROW(int16ToFloat);
    auto from24 = ESIMD_BENCH_ROW(int24ToFloat);
    auto to16 = ESIMD_BENCH_ROW(floatToInt16);
    auto to24 = ESIMD_BENCH_ROW(floatToInt24);
    auto from32 = ESIMD_BENCH_ROW(int32ToFloat);
    auto to32 = ESIMD_BENCH_ROW(floatToInt32);
    auto from16BE = ESIMD_BENCH_ROW(int16BEToFloat);
    auto from24BE = ESIMD_BENCH_ROW(int24BEToFloat);
    auto from32BE = ESIMD_BENCH_ROW(int32BEToFloat);
    auto to16BE = ESIMD_BENCH_ROW(floatToInt16BE);
    auto to24BE = ESIMD_BENCH_ROW(floatToInt24BE);
    auto to32BE = ESIMD_BENCH_ROW(floatToInt32BE);
#undef ESIMD_BENCH_ROW
#undef ESIMD_BENCH_BASELINE

#if defined(ESIMD_HAS_AVX2)
    if (esimd::cpu::hasAvx2Fma())
    {
        split.avx2 = &deinterleave_avx2;
        join.avx2 = &interleave_avx2;
        from16.avx2 = &int16ToFloat_avx2;
        from24.avx2 = &int24ToFloat_avx2;
        to16.avx2 = &floatToInt16_avx2;
        to24.avx2 = &floatToInt24_avx2;
        from32.avx2 = &int32ToFloat_avx2;
        to32.avx2 = &floatToInt32_avx2;
        from16BE.avx2 = &int16BEToFloat_avx2;
        from24BE.avx2 = &int24BEToFloat_avx2;
        from32BE.avx2 = &int32BEToFloat_avx2;
        to16BE.avx2 = &floatToInt16BE_avx2;
        to24BE.avx2 = &floatToInt24BE_avx2;
        to32BE.avx2 = &floatToInt32BE_avx2;
    }
#endif

    std::printf("\nsample formats (plain loop vs ESIMD, per frame or sample):\n");
    for (int count: {64, 1024, 1'000'000})
    {
        auto in = makeFloats(count * 2, 97, -48);
        for (auto& value: in)
            value /= 50.f;
        auto out = Floats(count * 2);

        benchSampleFormat(split,
                          count,
                          in,
                          out,
                          [&](auto fn)
                          { fn(in.data(), out.data(), out.data() + count, count); });
        benchSampleFormat(join,
                          count,
                          in,
                          out,
                          [&](auto fn)
                          { fn(in.data(), in.data() + count, out.data(), count); });

        const auto fromPcm = [&](auto fn) { fn(bytes(in), out.data(), count); };
        for (const auto& row: {from16, from24, from32, from16BE, from24BE, from32BE})
            benchSampleFormat(row, count, in, out, fromPcm);

        const auto toPcm = [&](auto fn) { fn(in.data(), bytes(out), count); };
        for (const auto& row: {to16, to24, to32, to16BE, to24BE, to32BE})
            benchSampleFormat(row, count, in, out, toPcm);
    }
}

// Resamples a 5 second, 48 kHz source block by block. The positions of one block
// are reused with the source pointer moved along, so that they stay in the cache
// as a caller's would, while the source streams through it.
void benchInterpolation(int blockSize, double ratio)
{
    constexpr auto size = 5 * 48'000;
    constexpr auto firstPoint = 1.25;
    constexpr auto lastTap = 3;

    auto source = Floats(size);
    for (int i = 0; i < size; ++i)
        source[i] = std::sin(static_cast<float>(i % 4800) * 0.05f);

    auto positions = EA::Vector<double>(blockSize);
    for (int i = 0; i < blockSize; ++i)
        positions[i] = (firstPoint + i * ratio) / (size - 1);

    const auto blockSpan = blockSize * ratio;
    const auto blocks = static_cast<int>((size - lastTap - firstPoint) / blockSpan);
    const auto samples = static_cast<long long>(blocks) * blockSize;

    auto out = Floats(blockSize);

    const auto nsPerSample = [&](esimd::bench::InterpolateFn interpolate)
    {
        const auto pass = [&]
        {
            for (int block = 0; block < blocks; ++block)
                interpolate(source.data() + static_cast<int>(block * blockSpan),
                            size,
                            positions.data(),
                            out.data(),
                            blockSize);
        };

        auto bestMs = timeMs(40, bytes(source), 1, bytes(out), pass);
        for (int repeat = 0; repeat < 7; ++repeat)
            bestMs =
                std::min(bestMs, timeMs(40, bytes(source), 1, bytes(out), pass));
        return bestMs * 1e6 / static_cast<double>(samples);
    };

    using esimd::bench::InterpolationKernels;
    for (const auto& kernels: esimd::runnableKernels<InterpolationKernels>())
    {
        const auto scalarNs = nsPerSample(kernels.scalar);
        const auto scalarLookupNs = nsPerSample(kernels.scalarLookup);
        const auto vectorLookupNs = nsPerSample(kernels.vectorLookup);

        std::printf("  block %3d, ratio %.4f, %2d lanes | scalar %.3f ns/sample"
                    " | scalar lookup %.3f %5.2fx | vector lookup %.3f %5.2fx\n",
                    blockSize,
                    ratio,
                    kernels.lanes,
                    scalarNs,
                    scalarLookupNs,
                    scalarNs / scalarLookupNs,
                    vectorLookupNs,
                    scalarNs / vectorLookupNs);
    }
}

void benchInterpolations()
{
    std::printf("\nCatmull-Rom interpolation, compiled per kernel tier:\n");
    for (int blockSize: {64, 512})
        for (double ratio: {1.0, 1.0595})
            benchInterpolation(blockSize, ratio);
}

struct StdFmin
{
    static float min(float a, float b) { return std::fmin(a, b); }
    static float max(float a, float b) { return std::fmax(a, b); }
};

struct VectorMin
{
    static esimd::F32 min(esimd::F32 a, esimd::F32 b)
    {
        return esimd::F32::min(a, b);
    }
    static esimd::F32 max(esimd::F32 a, esimd::F32 b)
    {
        return esimd::F32::max(a, b);
    }
};

struct VectorFmin
{
    static esimd::F32 min(esimd::F32 a, esimd::F32 b)
    {
        return esimd::F32::fmin(a, b);
    }
    static esimd::F32 max(esimd::F32 a, esimd::F32 b)
    {
        return esimd::F32::fmax(a, b);
    }
};

struct LimitAbove
{
    template <class Ops, class T>
    static T apply(T x, T, T high)
    {
        return Ops::min(x, high);
    }
};

struct LimitBelow
{
    template <class Ops, class T>
    static T apply(T x, T low, T)
    {
        return Ops::max(x, low);
    }
};

struct LimitBoth
{
    template <class Ops, class T>
    static T apply(T x, T low, T high)
    {
        return Ops::min(Ops::max(x, low), high);
    }
};

using LimitFn =
    void (*)(const float* x, const float* low, const float* high, float* out, int n);

template <class Limit, class Ops>
void limitScalar(
    const float* x, const float* low, const float* high, float* out, int n)
{
    for (int i = 0; i < n; ++i)
        out[i] = Limit::template apply<Ops>(x[i], low[i], high[i]);
}

template <class Limit, class Ops>
void limitScalarChain(
    const float* x, const float* low, const float* high, float* out, int n)
{
    auto last = x[0];
    ESIMD_NO_VECTORIZE
    for (int i = 0; i < n; ++i)
        last = Limit::template apply<Ops>(last, low[i], high[i]);
    out[0] = last;
}

// n is a multiple of registersPerStep * F32::lanes.
template <class Limit, class Ops, int registersPerStep>
void limitVector(
    const float* x, const float* low, const float* high, float* out, int n)
{
    using esimd::F32;
    for (int first = 0; first < n; first += registersPerStep * F32::lanes)
        for (int r = 0; r < registersPerStep; ++r)
        {
            const auto i = first + r * F32::lanes;
            F32::store(out + i,
                       Limit::template apply<Ops>(F32::load(x + i),
                                                  F32::load(low + i),
                                                  F32::load(high + i)));
        }
}

template <class Limit, class Ops>
void limitVectorChain(
    const float* x, const float* low, const float* high, float* out, int n)
{
    using esimd::F32;
    auto last = F32::load(x);
    for (int i = 0; i < n; i += F32::lanes)
        last = Limit::template apply<Ops>(
            last, F32::load(low + i), F32::load(high + i));
    F32::store(out, last);
}

struct LimitVariant
{
    const char* name;
    LimitFn oneRegister;
    LimitFn fourRegisters;
    LimitFn chain;
};

template <class Limit, class Ops>
LimitVariant vectorLimitVariant(const char* name)
{
    return {name,
            &limitVector<Limit, Ops, 1>,
            &limitVector<Limit, Ops, 4>,
            &limitVectorChain<Limit, Ops>};
}

template <class Limit>
EA::Vector<LimitVariant> limitVariants()
{
    auto variants = EA::Vector<LimitVariant> {};
    variants.add({"std::fmin loop",
                  &limitScalar<Limit, StdFmin>,
                  &limitScalar<Limit, StdFmin>,
                  &limitScalarChain<Limit, StdFmin>});
    variants.add(vectorLimitVariant<Limit, VectorMin>("F32::min"));
    variants.add(vectorLimitVariant<Limit, VectorFmin>("F32::fmin"));
    return variants;
}

Floats makeLimitOperand(int count, int step, float offset)
{
    auto data = Floats(count);
    for (int i = 0; i < count; ++i)
    {
        data[i] = static_cast<float>((i * step) % 1000) * 0.002f - 1.f + offset;
        if (i % 97 == step % 97)
            data[i] = std::numeric_limits<float>::quiet_NaN();
        else if (i % 41 == step % 41)
            data[i] = -0.f;
        else if (i % 43 == step % 43)
            data[i] = 0.f;
    }
    return data;
}

template <class Limit>
void benchLimit(const char* name)
{
    constexpr auto count = 1024;
    constexpr auto iters = 20'000;
    constexpr auto repeats = 5;

    auto x = makeLimitOperand(count, 37, 0.f);
    const auto low = makeLimitOperand(count, 53, -0.5f);
    const auto high = makeLimitOperand(count, 71, 0.5f);
    auto out = Floats(count);

    const auto nsPerElement = [&](LimitFn limit, const float* first)
    {
        const auto pass = [&]
        { limit(first, low.data(), high.data(), out.data(), count); };

        auto bestMs = timeMs(iters, bytes(x), 1, bytes(out), pass);
        for (int repeat = 1; repeat < repeats; ++repeat)
            bestMs = std::min(bestMs, timeMs(iters, bytes(x), 1, bytes(out), pass));
        return bestMs * 1e6 / count;
    };

    for (const auto& variant: limitVariants<Limit>())
    {
        // A chain starts from the previous pass's result, or the CPU would run
        // the end of one pass and the start of the next at the same time.
        std::printf("  %-5s | %-14s | one register %.4f | four registers %.4f"
                    " | chain %.4f ns/element\n",
                    name,
                    variant.name,
                    nsPerElement(variant.oneRegister, x.data()),
                    nsPerElement(variant.fourRegisters, x.data()),
                    nsPerElement(variant.chain, out.data()));
    }
}

void benchLimits()
{
    std::printf(
        "\nmin, max and clamp on 1024 floats, by registers per loop step:\n");
    benchLimit<LimitAbove>("min");
    benchLimit<LimitBelow>("max");
    benchLimit<LimitBoth>("clamp");
}
} // namespace

int main(int argc, char** argv)
{
    if (argc > 1 && std::strcmp(argv[1], "minmax") == 0)
    {
        benchLimits();
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "interpolation") == 0)
    {
        benchInterpolations();
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "halveBox") == 0)
    {
        benchHalveBoxes();
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "xor") == 0)
    {
        benchXorRepeatingKeys();
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "halves") == 0)
    {
        benchHalfFloats();
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "read") == 0)
    {
        benchReadsInterpolated();
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "samples") == 0)
    {
        benchSampleFormats();
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "math") == 0)
    {
        benchMath();
        return 0;
    }

#if defined(_MSC_VER) && !defined(NDEBUG)
    std::printf("Note: MSVC Debug -- the kernels are /O2 but this benchmark "
                "harness is /Od; build Release for the cleanest numbers.\n\n");
#endif

    std::printf("ESIMD benchmark | baseline SIMD = %s", baselineName());
#if defined(ESIMD_HAS_AVX2)
    std::printf(", avx2 %s", esimd::cpu::hasAvx2Fma() ? "available" : "absent");
#endif
#if defined(ESIMD_HAS_AVX512)
    std::printf(", avx512 %s", esimd::cpu::hasAvx512() ? "available" : "absent");
#endif
    std::printf("\n\nresizeBilinear:\n");

    const ResizeConfig resizes[] = {
        {1920, 1080, 640, 360}, // 3x downscale
        {1280, 720, 1280, 720}, // identity
        {640, 360, 1920, 1080}, // 3x upscale
        {1280, 720, 213, 120}, // thumbnail
        {512, 512, 1024, 1024}, // 2x upscale
    };
    for (const auto& cfg: resizes)
        benchResize(cfg);

    std::printf("\nwarpAffineInverse:\n");
    for (const auto& cfg: resizes)
        benchWarp(cfg);

    std::printf("\nswapRedBlue:\n");
    for (long long pixels: {1'000'000LL, 8'000'000LL})
        benchSwap(pixels);

    std::printf("\nunpremultiplyRgba8 (reciprocal table vs ESIMD, 1 Mpix):\n");
    benchUnpremultiply("opaque", Opacity::Opaque);
    benchUnpremultiply("translucent", Opacity::Translucent);
    benchUnpremultiply("mixed", Opacity::Mixed);

    std::printf("\ncompositeOverBlackToBgra (plain loop vs ESIMD, 1024x1024):\n");
    benchComposite("opaque", Opacity::Opaque);
    benchComposite("translucent", Opacity::Translucent);
    benchComposite("mixed", Opacity::Mixed);

    std::printf("\nconvertNv12ToRgba (plain loop vs ESIMD):\n");
    benchNv12(1920, 1080);

    benchHalveBoxes();

    std::printf("\nfindFirst (quote, backslash or control char at the end):\n");
    for (int count: {64, 4096, 1'000'000})
        benchFindFirst(count);

    benchXorRepeatingKeys();
    benchHalfFloats();
    benchReadsInterpolated();
    benchSampleFormats();

    std::printf("\narray primitives (non-vectorized scalar vs %s):\n",
                baselineName());
    benchArrayOps(4096); // cache-resident: shows the vectorization win
    benchArrayOps(4'000'000); // larger than cache: memory-bandwidth-bound

    std::printf("\nmath functions on %d elements (std:: scalar vs ESIMD):\n",
                mathCount);
    benchMath();

    benchInterpolations();
    benchLimits();

    std::printf("\nchecksum %llu\n", static_cast<unsigned long long>(gSink));
    return 0;
}
