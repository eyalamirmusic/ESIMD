// AVX2 backend entry points. This is the ONLY translation unit compiled with the
// AVX2 flags (-mavx2 -mfma / /arch:AVX2, applied per-source by CMake), as
// Tu/Avx512.cpp is for AVX-512. It is built only for single-arch x86-64; the
// whole body is arch-guarded so a stray compile on another slice degrades to an
// empty object.
//
// The dispatcher reaches these symbols only through a function pointer, and only
// after cpu::hasAvx2Fma() returns true. The target attribute is a secondary
// guard that keeps the compiler from inlining this AVX2 code into a baseline
// caller under LTO (IPO is also disabled for this target in CMake).

#if defined(__x86_64__) || defined(_M_X64)

#include "../Backend/Avx2.h"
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

namespace esimd::backends
{

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void swapRedBlue_avx2(const std::uint8_t* in, std::uint8_t* out, int pixelCount)
{
    kernels::swapRedBlueImpl<backend::Avx2>(in, out, pixelCount);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void unpremultiplyRgba8_avx2(const std::uint8_t* in,
                             std::uint8_t* out,
                             int pixelCount)
{
    kernels::unpremultiplyRgba8Impl<backend::Avx2>(in, out, pixelCount);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void compositeOverBlackToBgra_avx2(const std::uint8_t* in,
                                   std::uint8_t* out,
                                   int pixelCount)
{
    kernels::compositeOverBlackToBgraImpl<backend::Avx2>(in, out, pixelCount);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void convertNv12RowToRgba_avx2(const std::uint8_t* luma,
                               const std::uint8_t* chroma,
                               const YuvToRgb& transform,
                               std::uint8_t* out,
                               int width)
{
    kernels::convertNv12RowToRgbaImpl<backend::Avx2>(
        luma, chroma, transform, out, width);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void resizeBilinear_avx2(const std::uint8_t* src,
                         int srcWidth,
                         int srcHeight,
                         std::uint8_t* dst,
                         int dstWidth,
                         int dstHeight)
{
    kernels::resizeBilinearImpl<backend::Avx2>(
        src, srcWidth, srcHeight, dst, dstWidth, dstHeight);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void halveBoxRow_avx2(const std::uint8_t* top,
                      const std::uint8_t* bottom,
                      int srcWidth,
                      std::uint8_t* out,
                      int channels)
{
    kernels::halveBoxRowImpl<backend::Avx2>(top, bottom, srcWidth, out, channels);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void warpAffineInverse_avx2(const std::uint8_t* src,
                            int srcWidth,
                            int srcHeight,
                            const float* inverse2x3,
                            std::uint8_t* dst,
                            int dstWidth,
                            int dstHeight)
{
    kernels::warpAffineInverseImpl<backend::Avx2>(
        src, srcWidth, srcHeight, inverse2x3, dst, dstWidth, dstHeight);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
int findFirst_avx2(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Avx2, false>(data, count, cls);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
int findFirstNot_avx2(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Avx2, true>(data, count, cls);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
int countOf_avx2(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::countOfImpl<backend::Avx2>(data, count, cls);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void xorRepeatingKey_avx2(const std::uint8_t* in,
                          const std::uint8_t* key,
                          std::uint8_t* out,
                          int byteCount)
{
    kernels::xorRepeatingKeyImpl<backend::Avx2>(
        in, kernels::loadKeyWord(key), out, byteCount);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void readInterpolated_avx2(
    const float* in, double position, double step, float* out, int count)
{
    kernels::readInterpolatedImpl<backend::Avx2>(in, position, step, out, 0, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void deinterleave_avx2(const float* in, float* left, float* right, int frames)
{
    kernels::deinterleaveImpl<backend::Avx2>(in, left, right, frames);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void interleave_avx2(const float* left, const float* right, float* out, int frames)
{
    kernels::interleaveImpl<backend::Avx2>(left, right, out, frames);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void int16ToFloat_avx2(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Avx2, kernels::Pcm16>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void int24ToFloat_avx2(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Avx2, kernels::Pcm24>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void floatToInt16_avx2(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Avx2, kernels::Pcm16>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void floatToInt24_avx2(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Avx2, kernels::Pcm24>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void int32ToFloat_avx2(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Avx2, kernels::Pcm32>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void floatToInt32_avx2(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Avx2, kernels::Pcm32>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void int16BEToFloat_avx2(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::pcmToFloatImpl<backend::Avx2, Format>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void int24BEToFloat_avx2(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::pcmToFloatImpl<backend::Avx2, Format>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void int32BEToFloat_avx2(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::pcmToFloatImpl<backend::Avx2, Format>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void floatToInt16BE_avx2(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::floatToPcmImpl<backend::Avx2, Format>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void floatToInt24BE_avx2(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::floatToPcmImpl<backend::Avx2, Format>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void floatToInt32BE_avx2(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::floatToPcmImpl<backend::Avx2, Format>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void exp_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void exp2_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp2, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void log_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void log2_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log2, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void log10_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log10, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void pow_avx2(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Pow, backend::Avx2>(a, b, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void sin_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Sin, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void cos_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Cos, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void tan_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tan, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void atan_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Atan, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void atan2_avx2(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Atan2, backend::Avx2>(a, b, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void tanh_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tanh, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void fastSin_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastSin, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void fastCos_avx2(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastCos, backend::Avx2>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void widenHalves_avx2(const std::uint16_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Avx2>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void widenHalves_avx2(const std::uint32_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Avx2>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void narrowToHalves_avx2(const float* in, std::uint16_t* out, int count)
{
    kernels::narrowToHalvesImpl<backend::Avx2>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void roundToHalves_avx2(const float* in, float* out, int count)
{
    kernels::roundToHalvesImpl<backend::Avx2>(in, out, count);
}

} // namespace esimd::backends

#endif
