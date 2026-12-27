#include "../Backends.h"
#include "../Kernels/CompositeOverBlack.h"
#include "../Kernels/FindByte.h"
#include "../Kernels/HalfFloat.h"
#include "../Kernels/HalveBox.h"
#include "../Kernels/Interleave.h"
#include "../Kernels/Math.h"
#include "../Kernels/Nv12ToRgba.h"
#include "../Kernels/PcmSamples.h"
#include "../Kernels/ReadInterpolated.h"
#include "../Kernels/ResizeBilinear.h"
#include "../Kernels/SwapRedBlue.h"
#include "../Kernels/Unpremultiply.h"
#include "../Kernels/WarpAffine.h"
#include "../Kernels/XorRepeatingKey.h"

// The per-architecture baseline backend, reached without a special compile
// flag: SSE2 on x86-64 (guaranteed by the ABI), NEON on AArch64 (mandatory),
// SIMD128 on WebAssembly when the whole build is compiled with -msimd128.
// Arch-guarded so a wrong-architecture slice of a multi-arch build is a no-op.

#if defined(__x86_64__) || defined(_M_X64)

#include "../Backend/Sse2.h"

namespace esimd::backends
{

void swapRedBlue_sse2(const std::uint8_t* in, std::uint8_t* out, int pixelCount)
{
    kernels::swapRedBlueImpl<backend::Sse2>(in, out, pixelCount);
}

void unpremultiplyRgba8_sse2(const std::uint8_t* in,
                             std::uint8_t* out,
                             int pixelCount)
{
    kernels::unpremultiplyRgba8Impl<backend::Sse2>(in, out, pixelCount);
}

void compositeOverBlackToBgra_sse2(const std::uint8_t* in,
                                   std::uint8_t* out,
                                   int pixelCount)
{
    kernels::compositeOverBlackToBgraImpl<backend::Sse2>(in, out, pixelCount);
}

void convertNv12RowToRgba_sse2(const std::uint8_t* luma,
                               const std::uint8_t* chroma,
                               const YuvToRgb& transform,
                               std::uint8_t* out,
                               int width)
{
    kernels::convertNv12RowToRgbaImpl<backend::Sse2>(
        luma, chroma, transform, out, width);
}

void resizeBilinear_sse2(const std::uint8_t* src,
                         int srcWidth,
                         int srcHeight,
                         std::uint8_t* dst,
                         int dstWidth,
                         int dstHeight)
{
    kernels::resizeBilinearImpl<backend::Sse2>(
        src, srcWidth, srcHeight, dst, dstWidth, dstHeight);
}

void halveBoxRow_sse2(const std::uint8_t* top,
                      const std::uint8_t* bottom,
                      int srcWidth,
                      std::uint8_t* out,
                      int channels)
{
    kernels::halveBoxRowImpl<backend::Sse2>(top, bottom, srcWidth, out, channels);
}

void warpAffineInverse_sse2(const std::uint8_t* src,
                            int srcWidth,
                            int srcHeight,
                            const float* inverse2x3,
                            std::uint8_t* dst,
                            int dstWidth,
                            int dstHeight)
{
    kernels::warpAffineInverseImpl<backend::Sse2>(
        src, srcWidth, srcHeight, inverse2x3, dst, dstWidth, dstHeight);
}

int findFirst_sse2(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Sse2, false>(data, count, cls);
}

int findFirstNot_sse2(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Sse2, true>(data, count, cls);
}

int countOf_sse2(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::countOfImpl<backend::Sse2>(data, count, cls);
}

void xorRepeatingKey_sse2(const std::uint8_t* in,
                          const std::uint8_t* key,
                          std::uint8_t* out,
                          int byteCount)
{
    kernels::xorRepeatingKeyImpl<backend::Sse2>(
        in, kernels::loadKeyWord(key), out, byteCount);
}

void readInterpolated_sse2(
    const float* in, double position, double step, float* out, int count)
{
    kernels::readInterpolatedImpl<backend::Sse2>(in, position, step, out, 0, count);
}

void deinterleave_sse2(const float* in, float* left, float* right, int frames)
{
    kernels::deinterleaveImpl<backend::Sse2>(in, left, right, frames);
}

void interleave_sse2(const float* left, const float* right, float* out, int frames)
{
    kernels::interleaveImpl<backend::Sse2>(left, right, out, frames);
}

void int16ToFloat_sse2(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Sse2, kernels::Pcm16>(in, out, count);
}

void int24ToFloat_sse2(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Sse2, kernels::Pcm24>(in, out, count);
}

void floatToInt16_sse2(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Sse2, kernels::Pcm16>(in, out, count);
}

void floatToInt24_sse2(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Sse2, kernels::Pcm24>(in, out, count);
}

void int32ToFloat_sse2(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Sse2, kernels::Pcm32>(in, out, count);
}

void floatToInt32_sse2(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Sse2, kernels::Pcm32>(in, out, count);
}

void int16BEToFloat_sse2(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::pcmToFloatImpl<backend::Sse2, Format>(in, out, count);
}

void int24BEToFloat_sse2(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::pcmToFloatImpl<backend::Sse2, Format>(in, out, count);
}

void int32BEToFloat_sse2(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::pcmToFloatImpl<backend::Sse2, Format>(in, out, count);
}

void floatToInt16BE_sse2(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::floatToPcmImpl<backend::Sse2, Format>(in, out, count);
}

void floatToInt24BE_sse2(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::floatToPcmImpl<backend::Sse2, Format>(in, out, count);
}

void floatToInt32BE_sse2(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::floatToPcmImpl<backend::Sse2, Format>(in, out, count);
}

void exp_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp, backend::Sse2>(a, out, count);
}

void exp2_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp2, backend::Sse2>(a, out, count);
}

void log_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log, backend::Sse2>(a, out, count);
}

void log2_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log2, backend::Sse2>(a, out, count);
}

void log10_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log10, backend::Sse2>(a, out, count);
}

void pow_sse2(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Pow, backend::Sse2>(a, b, out, count);
}

void sin_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Sin, backend::Sse2>(a, out, count);
}

void cos_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Cos, backend::Sse2>(a, out, count);
}

void tan_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tan, backend::Sse2>(a, out, count);
}

void atan_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Atan, backend::Sse2>(a, out, count);
}

void atan2_sse2(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Atan2, backend::Sse2>(a, b, out, count);
}

void tanh_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tanh, backend::Sse2>(a, out, count);
}

void fastSin_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastSin, backend::Sse2>(a, out, count);
}

void fastCos_sse2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastCos, backend::Sse2>(a, out, count);
}

void widenHalves_sse2(const std::uint16_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Sse2>(in, out, count);
}

void widenHalves_sse2(const std::uint32_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Sse2>(in, out, count);
}

void narrowToHalves_sse2(const float* in, std::uint16_t* out, int count)
{
    kernels::narrowToHalvesImpl<backend::Sse2>(in, out, count);
}

void roundToHalves_sse2(const float* in, float* out, int count)
{
    kernels::roundToHalvesImpl<backend::Sse2>(in, out, count);
}

} // namespace esimd::backends

#elif defined(__aarch64__) || defined(_M_ARM64)

#include "../Backend/Neon.h"

namespace esimd::backends
{

void swapRedBlue_neon(const std::uint8_t* in, std::uint8_t* out, int pixelCount)
{
    kernels::swapRedBlueImpl<backend::Neon>(in, out, pixelCount);
}

void unpremultiplyRgba8_neon(const std::uint8_t* in,
                             std::uint8_t* out,
                             int pixelCount)
{
    kernels::unpremultiplyRgba8Impl<backend::Neon>(in, out, pixelCount);
}

void compositeOverBlackToBgra_neon(const std::uint8_t* in,
                                   std::uint8_t* out,
                                   int pixelCount)
{
    kernels::compositeOverBlackToBgraImpl<backend::Neon>(in, out, pixelCount);
}

void convertNv12RowToRgba_neon(const std::uint8_t* luma,
                               const std::uint8_t* chroma,
                               const YuvToRgb& transform,
                               std::uint8_t* out,
                               int width)
{
    kernels::convertNv12RowToRgbaImpl<backend::Neon>(
        luma, chroma, transform, out, width);
}

void resizeBilinear_neon(const std::uint8_t* src,
                         int srcWidth,
                         int srcHeight,
                         std::uint8_t* dst,
                         int dstWidth,
                         int dstHeight)
{
    kernels::resizeBilinearImpl<backend::Neon>(
        src, srcWidth, srcHeight, dst, dstWidth, dstHeight);
}

void halveBoxRow_neon(const std::uint8_t* top,
                      const std::uint8_t* bottom,
                      int srcWidth,
                      std::uint8_t* out,
                      int channels)
{
    kernels::halveBoxRowImpl<backend::Neon>(top, bottom, srcWidth, out, channels);
}

void warpAffineInverse_neon(const std::uint8_t* src,
                            int srcWidth,
                            int srcHeight,
                            const float* inverse2x3,
                            std::uint8_t* dst,
                            int dstWidth,
                            int dstHeight)
{
    kernels::warpAffineInverseImpl<backend::Neon>(
        src, srcWidth, srcHeight, inverse2x3, dst, dstWidth, dstHeight);
}

int findFirst_neon(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Neon, false>(data, count, cls);
}

int findFirstNot_neon(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Neon, true>(data, count, cls);
}

int countOf_neon(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::countOfImpl<backend::Neon>(data, count, cls);
}

void xorRepeatingKey_neon(const std::uint8_t* in,
                          const std::uint8_t* key,
                          std::uint8_t* out,
                          int byteCount)
{
    kernels::xorRepeatingKeyImpl<backend::Neon>(
        in, kernels::loadKeyWord(key), out, byteCount);
}

void readInterpolated_neon(
    const float* in, double position, double step, float* out, int count)
{
    kernels::readInterpolatedImpl<backend::Neon>(in, position, step, out, 0, count);
}

void deinterleave_neon(const float* in, float* left, float* right, int frames)
{
    kernels::deinterleaveImpl<backend::Neon>(in, left, right, frames);
}

void interleave_neon(const float* left, const float* right, float* out, int frames)
{
    kernels::interleaveImpl<backend::Neon>(left, right, out, frames);
}

void int16ToFloat_neon(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Neon, kernels::Pcm16>(in, out, count);
}

void int24ToFloat_neon(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Neon, kernels::Pcm24>(in, out, count);
}

void floatToInt16_neon(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Neon, kernels::Pcm16>(in, out, count);
}

void floatToInt24_neon(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Neon, kernels::Pcm24>(in, out, count);
}

void int32ToFloat_neon(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Neon, kernels::Pcm32>(in, out, count);
}

void floatToInt32_neon(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Neon, kernels::Pcm32>(in, out, count);
}

void int16BEToFloat_neon(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::pcmToFloatImpl<backend::Neon, Format>(in, out, count);
}

void int24BEToFloat_neon(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::pcmToFloatImpl<backend::Neon, Format>(in, out, count);
}

void int32BEToFloat_neon(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::pcmToFloatImpl<backend::Neon, Format>(in, out, count);
}

void floatToInt16BE_neon(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::floatToPcmImpl<backend::Neon, Format>(in, out, count);
}

void floatToInt24BE_neon(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::floatToPcmImpl<backend::Neon, Format>(in, out, count);
}

void floatToInt32BE_neon(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::floatToPcmImpl<backend::Neon, Format>(in, out, count);
}

void exp_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp, backend::Neon>(a, out, count);
}

void exp2_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp2, backend::Neon>(a, out, count);
}

void log_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log, backend::Neon>(a, out, count);
}

void log2_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log2, backend::Neon>(a, out, count);
}

void log10_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log10, backend::Neon>(a, out, count);
}

void pow_neon(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Pow, backend::Neon>(a, b, out, count);
}

void sin_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Sin, backend::Neon>(a, out, count);
}

void cos_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Cos, backend::Neon>(a, out, count);
}

void tan_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tan, backend::Neon>(a, out, count);
}

void atan_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Atan, backend::Neon>(a, out, count);
}

void atan2_neon(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Atan2, backend::Neon>(a, b, out, count);
}

void tanh_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tanh, backend::Neon>(a, out, count);
}

void fastSin_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastSin, backend::Neon>(a, out, count);
}

void fastCos_neon(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastCos, backend::Neon>(a, out, count);
}

void widenHalves_neon(const std::uint16_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Neon>(in, out, count);
}

void widenHalves_neon(const std::uint32_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Neon>(in, out, count);
}

void narrowToHalves_neon(const float* in, std::uint16_t* out, int count)
{
    kernels::narrowToHalvesImpl<backend::Neon>(in, out, count);
}

void roundToHalves_neon(const float* in, float* out, int count)
{
    kernels::roundToHalvesImpl<backend::Neon>(in, out, count);
}

} // namespace esimd::backends

#elif defined(__wasm_simd128__)

#include "../Backend/Wasm.h"

namespace esimd::backends
{

void swapRedBlue_wasm(const std::uint8_t* in, std::uint8_t* out, int pixelCount)
{
    kernels::swapRedBlueImpl<backend::Wasm>(in, out, pixelCount);
}

void unpremultiplyRgba8_wasm(const std::uint8_t* in,
                             std::uint8_t* out,
                             int pixelCount)
{
    kernels::unpremultiplyRgba8Impl<backend::Wasm>(in, out, pixelCount);
}

void compositeOverBlackToBgra_wasm(const std::uint8_t* in,
                                   std::uint8_t* out,
                                   int pixelCount)
{
    kernels::compositeOverBlackToBgraImpl<backend::Wasm>(in, out, pixelCount);
}

void convertNv12RowToRgba_wasm(const std::uint8_t* luma,
                               const std::uint8_t* chroma,
                               const YuvToRgb& transform,
                               std::uint8_t* out,
                               int width)
{
    kernels::convertNv12RowToRgbaImpl<backend::Wasm>(
        luma, chroma, transform, out, width);
}

void resizeBilinear_wasm(const std::uint8_t* src,
                         int srcWidth,
                         int srcHeight,
                         std::uint8_t* dst,
                         int dstWidth,
                         int dstHeight)
{
    kernels::resizeBilinearImpl<backend::Wasm>(
        src, srcWidth, srcHeight, dst, dstWidth, dstHeight);
}

void halveBoxRow_wasm(const std::uint8_t* top,
                      const std::uint8_t* bottom,
                      int srcWidth,
                      std::uint8_t* out,
                      int channels)
{
    kernels::halveBoxRowImpl<backend::Wasm>(top, bottom, srcWidth, out, channels);
}

void warpAffineInverse_wasm(const std::uint8_t* src,
                            int srcWidth,
                            int srcHeight,
                            const float* inverse2x3,
                            std::uint8_t* dst,
                            int dstWidth,
                            int dstHeight)
{
    kernels::warpAffineInverseImpl<backend::Wasm>(
        src, srcWidth, srcHeight, inverse2x3, dst, dstWidth, dstHeight);
}

int findFirst_wasm(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Wasm, false>(data, count, cls);
}

int findFirstNot_wasm(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Wasm, true>(data, count, cls);
}

int countOf_wasm(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::countOfImpl<backend::Wasm>(data, count, cls);
}

void xorRepeatingKey_wasm(const std::uint8_t* in,
                          const std::uint8_t* key,
                          std::uint8_t* out,
                          int byteCount)
{
    kernels::xorRepeatingKeyImpl<backend::Wasm>(
        in, kernels::loadKeyWord(key), out, byteCount);
}

void readInterpolated_wasm(
    const float* in, double position, double step, float* out, int count)
{
    kernels::readInterpolatedImpl<backend::Wasm>(in, position, step, out, 0, count);
}

void deinterleave_wasm(const float* in, float* left, float* right, int frames)
{
    kernels::deinterleaveImpl<backend::Wasm>(in, left, right, frames);
}

void interleave_wasm(const float* left, const float* right, float* out, int frames)
{
    kernels::interleaveImpl<backend::Wasm>(left, right, out, frames);
}

void int16ToFloat_wasm(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Wasm, kernels::Pcm16>(in, out, count);
}

void int24ToFloat_wasm(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Wasm, kernels::Pcm24>(in, out, count);
}

void floatToInt16_wasm(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Wasm, kernels::Pcm16>(in, out, count);
}

void floatToInt24_wasm(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Wasm, kernels::Pcm24>(in, out, count);
}

void int32ToFloat_wasm(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Wasm, kernels::Pcm32>(in, out, count);
}

void floatToInt32_wasm(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Wasm, kernels::Pcm32>(in, out, count);
}

void int16BEToFloat_wasm(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::pcmToFloatImpl<backend::Wasm, Format>(in, out, count);
}

void int24BEToFloat_wasm(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::pcmToFloatImpl<backend::Wasm, Format>(in, out, count);
}

void int32BEToFloat_wasm(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::pcmToFloatImpl<backend::Wasm, Format>(in, out, count);
}

void floatToInt16BE_wasm(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::floatToPcmImpl<backend::Wasm, Format>(in, out, count);
}

void floatToInt24BE_wasm(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::floatToPcmImpl<backend::Wasm, Format>(in, out, count);
}

void floatToInt32BE_wasm(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::floatToPcmImpl<backend::Wasm, Format>(in, out, count);
}

void exp_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp, backend::Wasm>(a, out, count);
}

void exp2_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp2, backend::Wasm>(a, out, count);
}

void log_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log, backend::Wasm>(a, out, count);
}

void log2_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log2, backend::Wasm>(a, out, count);
}

void log10_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log10, backend::Wasm>(a, out, count);
}

void pow_wasm(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Pow, backend::Wasm>(a, b, out, count);
}

void sin_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Sin, backend::Wasm>(a, out, count);
}

void cos_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Cos, backend::Wasm>(a, out, count);
}

void tan_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tan, backend::Wasm>(a, out, count);
}

void atan_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Atan, backend::Wasm>(a, out, count);
}

void atan2_wasm(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Atan2, backend::Wasm>(a, b, out, count);
}

void tanh_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tanh, backend::Wasm>(a, out, count);
}

void fastSin_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastSin, backend::Wasm>(a, out, count);
}

void fastCos_wasm(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastCos, backend::Wasm>(a, out, count);
}

void widenHalves_wasm(const std::uint16_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Wasm>(in, out, count);
}

void widenHalves_wasm(const std::uint32_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Wasm>(in, out, count);
}

void narrowToHalves_wasm(const float* in, std::uint16_t* out, int count)
{
    kernels::narrowToHalvesImpl<backend::Wasm>(in, out, count);
}

void roundToHalves_wasm(const float* in, float* out, int count)
{
    kernels::roundToHalvesImpl<backend::Wasm>(in, out, count);
}

} // namespace esimd::backends

#endif
