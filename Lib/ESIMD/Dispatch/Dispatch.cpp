#include "../Backends.h"
#include "../ESIMD.h"
#include "CpuFeatures.h"

// Public entry points of the dispatched kernels. Each resolves the best available backend
// once (CPUID on x86-64, fixed on every other architecture, and fixed at build
// time by -msimd128 on WebAssembly) and calls it through
// a function pointer -- a deliberate, non-inlinable boundary between baseline and
// AVX2 or AVX-512 code. (The float-array primitives live in Tu/ArrayOps.cpp; being
// memory-bound and auto-vectorized, they need no runtime dispatch.)
namespace esimd
{
namespace
{

using SwapFn = void (*)(const std::uint8_t*, std::uint8_t*, int);

SwapFn pickSwapRedBlue() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return &backends::swapRedBlue_avx2;
#endif
    return &backends::swapRedBlue_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &backends::swapRedBlue_neon;
#elif defined(__wasm_simd128__)
    return &backends::swapRedBlue_wasm;
#else
    return &backends::swapRedBlue_scalar;
#endif
}

using UnpremultiplyFn = void (*)(const std::uint8_t*, std::uint8_t*, int);

UnpremultiplyFn pickUnpremultiplyRgba8() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return &backends::unpremultiplyRgba8_avx2;
#endif
    return &backends::unpremultiplyRgba8_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &backends::unpremultiplyRgba8_neon;
#elif defined(__wasm_simd128__)
    return &backends::unpremultiplyRgba8_wasm;
#else
    return &backends::unpremultiplyRgba8_scalar;
#endif
}

using CompositeFn = void (*)(const std::uint8_t*, std::uint8_t*, int);

CompositeFn pickCompositeOverBlackToBgra() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return &backends::compositeOverBlackToBgra_avx2;
#endif
    return &backends::compositeOverBlackToBgra_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &backends::compositeOverBlackToBgra_neon;
#elif defined(__wasm_simd128__)
    return &backends::compositeOverBlackToBgra_wasm;
#else
    return &backends::compositeOverBlackToBgra_scalar;
#endif
}

using Nv12RowFn = void (*)(
    const std::uint8_t*, const std::uint8_t*, const YuvToRgb&, std::uint8_t*, int);

Nv12RowFn pickConvertNv12RowToRgba() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return &backends::convertNv12RowToRgba_avx2;
#endif
    return &backends::convertNv12RowToRgba_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &backends::convertNv12RowToRgba_neon;
#elif defined(__wasm_simd128__)
    return &backends::convertNv12RowToRgba_wasm;
#else
    return &backends::convertNv12RowToRgba_scalar;
#endif
}

using ResizeFn = void (*)(const std::uint8_t*, int, int, std::uint8_t*, int, int);

ResizeFn pickResizeBilinear() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return &backends::resizeBilinear_avx2;
#endif
    return &backends::resizeBilinear_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &backends::resizeBilinear_neon;
#elif defined(__wasm_simd128__)
    return &backends::resizeBilinear_wasm;
#else
    return &backends::resizeBilinear_scalar;
#endif
}

using HalveBoxRowFn =
    void (*)(const std::uint8_t*, const std::uint8_t*, int, std::uint8_t*, int);

HalveBoxRowFn pickHalveBoxRow() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return &backends::halveBoxRow_avx2;
#endif
    return &backends::halveBoxRow_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &backends::halveBoxRow_neon;
#elif defined(__wasm_simd128__)
    return &backends::halveBoxRow_wasm;
#else
    return &backends::halveBoxRow_scalar;
#endif
}

using WarpFn =
    void (*)(const std::uint8_t*, int, int, const float*, std::uint8_t*, int, int);

WarpFn pickWarpAffineInverse() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return &backends::warpAffineInverse_avx2;
#endif
    return &backends::warpAffineInverse_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &backends::warpAffineInverse_neon;
#elif defined(__wasm_simd128__)
    return &backends::warpAffineInverse_wasm;
#else
    return &backends::warpAffineInverse_scalar;
#endif
}

using ScanFn = int (*)(const std::uint8_t*, int, const ByteClass&);

// The three scans share one selection: a byte-at-a-time classification is
// compute-bound, so the 32-lane AVX2 path is worth its dispatch.
struct ScanBackend
{
    ScanFn findFirst;
    ScanFn findFirstNot;
    ScanFn countOf;
};

ScanBackend pickScanBackend() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return {&backends::findFirst_avx2,
                &backends::findFirstNot_avx2,
                &backends::countOf_avx2};
#endif
    return {&backends::findFirst_sse2,
            &backends::findFirstNot_sse2,
            &backends::countOf_sse2};
#elif defined(__aarch64__) || defined(_M_ARM64)
    return {&backends::findFirst_neon,
            &backends::findFirstNot_neon,
            &backends::countOf_neon};
#elif defined(__wasm_simd128__)
    return {&backends::findFirst_wasm,
            &backends::findFirstNot_wasm,
            &backends::countOf_wasm};
#else
    return {&backends::findFirst_scalar,
            &backends::findFirstNot_scalar,
            &backends::countOf_scalar};
#endif
}

const ScanBackend& scanBackend() noexcept
{
    static const ScanBackend backend = pickScanBackend();
    return backend;
}

using XorFn = void (*)(const std::uint8_t*, const std::uint8_t*, std::uint8_t*, int);

XorFn pickXorRepeatingKey() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return &backends::xorRepeatingKey_avx2;
#endif
    return &backends::xorRepeatingKey_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &backends::xorRepeatingKey_neon;
#elif defined(__wasm_simd128__)
    return &backends::xorRepeatingKey_wasm;
#else
    return &backends::xorRepeatingKey_scalar;
#endif
}

using ReadInterpolatedFn = void (*)(const float*, double, double, float*, int);

ReadInterpolatedFn pickReadInterpolated() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return &backends::readInterpolated_avx2;
#endif
    return &backends::readInterpolated_sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return &backends::readInterpolated_neon;
#elif defined(__wasm_simd128__)
    return &backends::readInterpolated_wasm;
#else
    return &backends::readInterpolated_scalar;
#endif
}

using MathFn = void (*)(const float*, float*, int);
using MathPairFn = void (*)(const float*, const float*, float*, int);

// The math functions share one selection too: a polynomial per element is
// compute-bound, so the 8-lane AVX2 and 16-lane AVX-512 paths are worth their
// dispatch (unlike the memory-bound float-array primitives).
struct MathBackend
{
    MathFn exp;
    MathFn exp2;
    MathFn log;
    MathFn log2;
    MathFn log10;
    MathFn sin;
    MathFn cos;
    MathFn tan;
    MathFn atan;
    MathFn tanh;
    MathFn fastSin;
    MathFn fastCos;
    MathPairFn pow;
    MathPairFn atan2;
};

MathBackend pickMathBackend() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX512)
    if (cpu::shouldDispatchAvx512())
        return {&backends::exp_avx512,
                &backends::exp2_avx512,
                &backends::log_avx512,
                &backends::log2_avx512,
                &backends::log10_avx512,
                &backends::sin_avx512,
                &backends::cos_avx512,
                &backends::tan_avx512,
                &backends::atan_avx512,
                &backends::tanh_avx512,
                &backends::fastSin_avx512,
                &backends::fastCos_avx512,
                &backends::pow_avx512,
                &backends::atan2_avx512};
#endif
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return {&backends::exp_avx2,
                &backends::exp2_avx2,
                &backends::log_avx2,
                &backends::log2_avx2,
                &backends::log10_avx2,
                &backends::sin_avx2,
                &backends::cos_avx2,
                &backends::tan_avx2,
                &backends::atan_avx2,
                &backends::tanh_avx2,
                &backends::fastSin_avx2,
                &backends::fastCos_avx2,
                &backends::pow_avx2,
                &backends::atan2_avx2};
#endif
    return {&backends::exp_sse2,
            &backends::exp2_sse2,
            &backends::log_sse2,
            &backends::log2_sse2,
            &backends::log10_sse2,
            &backends::sin_sse2,
            &backends::cos_sse2,
            &backends::tan_sse2,
            &backends::atan_sse2,
            &backends::tanh_sse2,
            &backends::fastSin_sse2,
            &backends::fastCos_sse2,
            &backends::pow_sse2,
            &backends::atan2_sse2};
#elif defined(__aarch64__) || defined(_M_ARM64)
    return {&backends::exp_neon,
            &backends::exp2_neon,
            &backends::log_neon,
            &backends::log2_neon,
            &backends::log10_neon,
            &backends::sin_neon,
            &backends::cos_neon,
            &backends::tan_neon,
            &backends::atan_neon,
            &backends::tanh_neon,
            &backends::fastSin_neon,
            &backends::fastCos_neon,
            &backends::pow_neon,
            &backends::atan2_neon};
#elif defined(__wasm_simd128__)
    return {&backends::exp_wasm,
            &backends::exp2_wasm,
            &backends::log_wasm,
            &backends::log2_wasm,
            &backends::log10_wasm,
            &backends::sin_wasm,
            &backends::cos_wasm,
            &backends::tan_wasm,
            &backends::atan_wasm,
            &backends::tanh_wasm,
            &backends::fastSin_wasm,
            &backends::fastCos_wasm,
            &backends::pow_wasm,
            &backends::atan2_wasm};
#else
    return {&backends::exp_scalar,
            &backends::exp2_scalar,
            &backends::log_scalar,
            &backends::log2_scalar,
            &backends::log10_scalar,
            &backends::sin_scalar,
            &backends::cos_scalar,
            &backends::tan_scalar,
            &backends::atan_scalar,
            &backends::tanh_scalar,
            &backends::fastSin_scalar,
            &backends::fastCos_scalar,
            &backends::pow_scalar,
            &backends::atan2_scalar};
#endif
}

const MathBackend& mathBackend() noexcept
{
    static const MathBackend backend = pickMathBackend();
    return backend;
}

struct HalfFloatBackend
{
    void (*widen)(const std::uint16_t*, float*, int);
    void (*widenWords)(const std::uint32_t*, float*, int);
    void (*narrow)(const float*, std::uint16_t*, int);
    void (*round)(const float*, float*, int);
};

HalfFloatBackend pickHalfFloatBackend() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX512)
    if (cpu::shouldDispatchAvx512())
        return {&backends::widenHalves_avx512,
                &backends::widenHalves_avx512,
                &backends::narrowToHalves_avx512,
                &backends::roundToHalves_avx512};
#endif
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return {&backends::widenHalves_avx2,
                &backends::widenHalves_avx2,
                &backends::narrowToHalves_avx2,
                &backends::roundToHalves_avx2};
#endif
    return {&backends::widenHalves_sse2,
            &backends::widenHalves_sse2,
            &backends::narrowToHalves_sse2,
            &backends::roundToHalves_sse2};
#elif defined(__aarch64__) || defined(_M_ARM64)
    return {&backends::widenHalves_neon,
            &backends::widenHalves_neon,
            &backends::narrowToHalves_neon,
            &backends::roundToHalves_neon};
#elif defined(__wasm_simd128__)
    return {&backends::widenHalves_wasm,
            &backends::widenHalves_wasm,
            &backends::narrowToHalves_wasm,
            &backends::roundToHalves_wasm};
#else
    return {&backends::widenHalves_scalar,
            &backends::widenHalves_scalar,
            &backends::narrowToHalves_scalar,
            &backends::roundToHalves_scalar};
#endif
}

const HalfFloatBackend& halfFloatBackend() noexcept
{
    static const HalfFloatBackend backend = pickHalfFloatBackend();
    return backend;
}

struct SampleFormatBackend
{
    void (*deinterleave)(const float*, float*, float*, int);
    void (*interleave)(const float*, const float*, float*, int);
    void (*int16ToFloat)(const std::uint8_t*, float*, int);
    void (*int24ToFloat)(const std::uint8_t*, float*, int);
    void (*floatToInt16)(const float*, std::uint8_t*, int);
    void (*floatToInt24)(const float*, std::uint8_t*, int);
    void (*int32ToFloat)(const std::uint8_t*, float*, int);
    void (*floatToInt32)(const float*, std::uint8_t*, int);
    void (*int16BEToFloat)(const std::uint8_t*, float*, int);
    void (*int24BEToFloat)(const std::uint8_t*, float*, int);
    void (*int32BEToFloat)(const std::uint8_t*, float*, int);
    void (*floatToInt16BE)(const float*, std::uint8_t*, int);
    void (*floatToInt24BE)(const float*, std::uint8_t*, int);
    void (*floatToInt32BE)(const float*, std::uint8_t*, int);
};

SampleFormatBackend pickSampleFormatBackend() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
#if defined(ESIMD_HAS_AVX2)
    if (cpu::hasAvx2Fma())
        return {&backends::deinterleave_avx2,
                &backends::interleave_avx2,
                &backends::int16ToFloat_avx2,
                &backends::int24ToFloat_avx2,
                &backends::floatToInt16_avx2,
                &backends::floatToInt24_avx2,
                &backends::int32ToFloat_avx2,
                &backends::floatToInt32_avx2,
                &backends::int16BEToFloat_avx2,
                &backends::int24BEToFloat_avx2,
                &backends::int32BEToFloat_avx2,
                &backends::floatToInt16BE_avx2,
                &backends::floatToInt24BE_avx2,
                &backends::floatToInt32BE_avx2};
#endif
    return {&backends::deinterleave_sse2,
            &backends::interleave_sse2,
            &backends::int16ToFloat_sse2,
            &backends::int24ToFloat_sse2,
            &backends::floatToInt16_sse2,
            &backends::floatToInt24_sse2,
            &backends::int32ToFloat_sse2,
            &backends::floatToInt32_sse2,
            &backends::int16BEToFloat_sse2,
            &backends::int24BEToFloat_sse2,
            &backends::int32BEToFloat_sse2,
            &backends::floatToInt16BE_sse2,
            &backends::floatToInt24BE_sse2,
            &backends::floatToInt32BE_sse2};
#elif defined(__aarch64__) || defined(_M_ARM64)
    return {&backends::deinterleave_neon,
            &backends::interleave_neon,
            &backends::int16ToFloat_neon,
            &backends::int24ToFloat_neon,
            &backends::floatToInt16_neon,
            &backends::floatToInt24_neon,
            &backends::int32ToFloat_neon,
            &backends::floatToInt32_neon,
            &backends::int16BEToFloat_neon,
            &backends::int24BEToFloat_neon,
            &backends::int32BEToFloat_neon,
            &backends::floatToInt16BE_neon,
            &backends::floatToInt24BE_neon,
            &backends::floatToInt32BE_neon};
#elif defined(__wasm_simd128__)
    return {&backends::deinterleave_wasm,
            &backends::interleave_wasm,
            &backends::int16ToFloat_wasm,
            &backends::int24ToFloat_wasm,
            &backends::floatToInt16_wasm,
            &backends::floatToInt24_wasm,
            &backends::int32ToFloat_wasm,
            &backends::floatToInt32_wasm,
            &backends::int16BEToFloat_wasm,
            &backends::int24BEToFloat_wasm,
            &backends::int32BEToFloat_wasm,
            &backends::floatToInt16BE_wasm,
            &backends::floatToInt24BE_wasm,
            &backends::floatToInt32BE_wasm};
#else
    return {&backends::deinterleave_scalar,
            &backends::interleave_scalar,
            &backends::int16ToFloat_scalar,
            &backends::int24ToFloat_scalar,
            &backends::floatToInt16_scalar,
            &backends::floatToInt24_scalar,
            &backends::int32ToFloat_scalar,
            &backends::floatToInt32_scalar,
            &backends::int16BEToFloat_scalar,
            &backends::int24BEToFloat_scalar,
            &backends::int32BEToFloat_scalar,
            &backends::floatToInt16BE_scalar,
            &backends::floatToInt24BE_scalar,
            &backends::floatToInt32BE_scalar};
#endif
}

const SampleFormatBackend& sampleFormatBackend() noexcept
{
    static const SampleFormatBackend backend = pickSampleFormatBackend();
    return backend;
}

} // namespace

void swapRedBlue(const std::uint8_t* in, std::uint8_t* out, int pixelCount)
{
    static const SwapFn fn = pickSwapRedBlue();
    fn(in, out, pixelCount);
}

void unpremultiplyRgba8(const std::uint8_t* in, std::uint8_t* out, int pixelCount)
{
    static const UnpremultiplyFn fn = pickUnpremultiplyRgba8();
    fn(in, out, pixelCount);
}

void compositeOverBlackToBgra(const std::uint8_t* src,
                              int srcBytesPerRow,
                              std::uint8_t* dst,
                              int dstBytesPerRow,
                              int width,
                              int height)
{
    static const CompositeFn fn = pickCompositeOverBlackToBgra();

    for (auto y = 0; y < height; ++y)
        fn(src + static_cast<std::ptrdiff_t>(y) * srcBytesPerRow,
           dst + static_cast<std::ptrdiff_t>(y) * dstBytesPerRow,
           width);
}

void convertNv12ToRgba(const std::uint8_t* luma,
                       int lumaBytesPerRow,
                       const std::uint8_t* chroma,
                       int chromaBytesPerRow,
                       const YuvToRgb& transform,
                       std::uint8_t* dst,
                       int width,
                       int height)
{
    static const Nv12RowFn fn = pickConvertNv12RowToRgba();

    const auto lastChromaRow = height / 2 - 1;

    for (auto y = 0; y < height; ++y)
    {
        const auto row = static_cast<std::ptrdiff_t>(y);
        const auto chromaRow = static_cast<std::ptrdiff_t>(
            y / 2 < lastChromaRow ? y / 2 : lastChromaRow);

        fn(luma + row * lumaBytesPerRow,
           chroma + chromaRow * chromaBytesPerRow,
           transform,
           dst + row * width * 4,
           width);
    }
}

void halveBox(const std::uint8_t* src,
              int srcBytesPerRow,
              int srcWidth,
              int srcHeight,
              std::uint8_t* dst,
              int dstBytesPerRow,
              int channels)
{
    static const HalveBoxRowFn fn = pickHalveBoxRow();

    const auto dstHeight = srcHeight > 1 ? srcHeight / 2 : 1;
    const auto bottomOffset =
        srcHeight > 1 ? static_cast<std::ptrdiff_t>(srcBytesPerRow) : 0;

    for (auto y = 0; y < dstHeight; ++y)
    {
        const auto row = static_cast<std::ptrdiff_t>(y);
        const auto* top = src + row * 2 * srcBytesPerRow;
        fn(top, top + bottomOffset, srcWidth, dst + row * dstBytesPerRow, channels);
    }
}

void convertBgraToRgba(const std::uint8_t* src,
                       int srcBytesPerRow,
                       std::uint8_t* dst,
                       int width,
                       int height)
{
    if (src == nullptr || dst == nullptr || width <= 0 || height <= 0)
        return;

    const auto tightRowBytes = width * 4;

    // Tightly-packed frames swap in a single pass; padded rows go one by one.
    // Either way the per-pixel work runs through the dispatched swapRedBlue, and
    // this whole routine is compiled at the SIMD module's forced optimization.
    if (srcBytesPerRow == tightRowBytes)
    {
        swapRedBlue(src, dst, width * height);
    }
    else
    {
        for (auto y = 0; y < height; ++y)
            swapRedBlue(src + static_cast<std::ptrdiff_t>(y) * srcBytesPerRow,
                        dst + static_cast<std::ptrdiff_t>(y) * tightRowBytes,
                        width);
    }
}

void resizeBilinear(const std::uint8_t* src,
                    int srcWidth,
                    int srcHeight,
                    std::uint8_t* dst,
                    int dstWidth,
                    int dstHeight)
{
    static const ResizeFn fn = pickResizeBilinear();
    fn(src, srcWidth, srcHeight, dst, dstWidth, dstHeight);
}

void warpAffineInverse(const std::uint8_t* src,
                       int srcWidth,
                       int srcHeight,
                       const float* inverse2x3,
                       std::uint8_t* dst,
                       int dstWidth,
                       int dstHeight)
{
    static const WarpFn fn = pickWarpAffineInverse();
    fn(src, srcWidth, srcHeight, inverse2x3, dst, dstWidth, dstHeight);
}

int findFirst(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return scanBackend().findFirst(data, count, cls);
}

int findFirstNot(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return scanBackend().findFirstNot(data, count, cls);
}

int countOf(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return scanBackend().countOf(data, count, cls);
}

void xorRepeatingKey(const std::uint8_t* in,
                     const std::uint8_t* key,
                     std::uint8_t* out,
                     int byteCount)
{
    static const XorFn fn = pickXorRepeatingKey();
    fn(in, key, out, byteCount);
}

void readInterpolated(
    const float* in, double position, double step, float* out, int count)
{
    static const ReadInterpolatedFn fn = pickReadInterpolated();
    fn(in, position, step, out, count);
}

void exp(const float* a, float* out, int count)
{
    mathBackend().exp(a, out, count);
}

void exp2(const float* a, float* out, int count)
{
    mathBackend().exp2(a, out, count);
}

void log(const float* a, float* out, int count)
{
    mathBackend().log(a, out, count);
}

void log2(const float* a, float* out, int count)
{
    mathBackend().log2(a, out, count);
}

void log10(const float* a, float* out, int count)
{
    mathBackend().log10(a, out, count);
}

void pow(const float* a, const float* b, float* out, int count)
{
    mathBackend().pow(a, b, out, count);
}

void sin(const float* a, float* out, int count)
{
    mathBackend().sin(a, out, count);
}

void cos(const float* a, float* out, int count)
{
    mathBackend().cos(a, out, count);
}

void tan(const float* a, float* out, int count)
{
    mathBackend().tan(a, out, count);
}

void atan(const float* a, float* out, int count)
{
    mathBackend().atan(a, out, count);
}

void atan2(const float* y, const float* x, float* out, int count)
{
    mathBackend().atan2(y, x, out, count);
}

void tanh(const float* a, float* out, int count)
{
    mathBackend().tanh(a, out, count);
}

void fastSin(const float* a, float* out, int count)
{
    mathBackend().fastSin(a, out, count);
}

void fastCos(const float* a, float* out, int count)
{
    mathBackend().fastCos(a, out, count);
}

void widenHalves(const std::uint16_t* in, float* out, int count)
{
    halfFloatBackend().widen(in, out, count);
}

void widenHalves(const std::uint32_t* in, float* out, int count)
{
    halfFloatBackend().widenWords(in, out, count);
}

void narrowToHalves(const float* in, std::uint16_t* out, int count)
{
    halfFloatBackend().narrow(in, out, count);
}

void roundToHalves(const float* in, float* out, int count)
{
    halfFloatBackend().round(in, out, count);
}

void deinterleave(const float* in, float* left, float* right, int frames)
{
    sampleFormatBackend().deinterleave(in, left, right, frames);
}

void interleave(const float* left, const float* right, float* out, int frames)
{
    sampleFormatBackend().interleave(left, right, out, frames);
}

void int16ToFloat(const std::uint8_t* in, float* out, int count)
{
    sampleFormatBackend().int16ToFloat(in, out, count);
}

void int24ToFloat(const std::uint8_t* in, float* out, int count)
{
    sampleFormatBackend().int24ToFloat(in, out, count);
}

void floatToInt16(const float* in, std::uint8_t* out, int count)
{
    sampleFormatBackend().floatToInt16(in, out, count);
}

void floatToInt24(const float* in, std::uint8_t* out, int count)
{
    sampleFormatBackend().floatToInt24(in, out, count);
}

void int32ToFloat(const std::uint8_t* in, float* out, int count)
{
    sampleFormatBackend().int32ToFloat(in, out, count);
}

void floatToInt32(const float* in, std::uint8_t* out, int count)
{
    sampleFormatBackend().floatToInt32(in, out, count);
}

void int16BEToFloat(const std::uint8_t* in, float* out, int count)
{
    sampleFormatBackend().int16BEToFloat(in, out, count);
}

void int24BEToFloat(const std::uint8_t* in, float* out, int count)
{
    sampleFormatBackend().int24BEToFloat(in, out, count);
}

void int32BEToFloat(const std::uint8_t* in, float* out, int count)
{
    sampleFormatBackend().int32BEToFloat(in, out, count);
}

void floatToInt16BE(const float* in, std::uint8_t* out, int count)
{
    sampleFormatBackend().floatToInt16BE(in, out, count);
}

void floatToInt24BE(const float* in, std::uint8_t* out, int count)
{
    sampleFormatBackend().floatToInt24BE(in, out, count);
}

void floatToInt32BE(const float* in, std::uint8_t* out, int count)
{
    sampleFormatBackend().floatToInt32BE(in, out, count);
}

} // namespace esimd
