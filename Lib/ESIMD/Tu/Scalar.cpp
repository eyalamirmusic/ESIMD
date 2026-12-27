#include "../Backend/Scalar.h"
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

// Scalar backend entry points. Always compiled, on every architecture: it is
// the correctness oracle and the SIMD kernels' tail fallback.
namespace esimd::backends
{

void swapRedBlue_scalar(const std::uint8_t* in, std::uint8_t* out, int pixelCount)
{
    kernels::swapRedBlueImpl<backend::Scalar>(in, out, pixelCount);
}

void unpremultiplyRgba8_scalar(const std::uint8_t* in,
                               std::uint8_t* out,
                               int pixelCount)
{
    kernels::unpremultiplyRgba8Impl<backend::Scalar>(in, out, pixelCount);
}

void compositeOverBlackToBgra_scalar(const std::uint8_t* in,
                                     std::uint8_t* out,
                                     int pixelCount)
{
    kernels::compositeOverBlackToBgraImpl<backend::Scalar>(in, out, pixelCount);
}

void convertNv12RowToRgba_scalar(const std::uint8_t* luma,
                                 const std::uint8_t* chroma,
                                 const YuvToRgb& transform,
                                 std::uint8_t* out,
                                 int width)
{
    kernels::convertNv12RowToRgbaImpl<backend::Scalar>(
        luma, chroma, transform, out, width);
}

void resizeBilinear_scalar(const std::uint8_t* src,
                           int srcWidth,
                           int srcHeight,
                           std::uint8_t* dst,
                           int dstWidth,
                           int dstHeight)
{
    kernels::resizeBilinearImpl<backend::Scalar>(
        src, srcWidth, srcHeight, dst, dstWidth, dstHeight);
}

void halveBoxRow_scalar(const std::uint8_t* top,
                        const std::uint8_t* bottom,
                        int srcWidth,
                        std::uint8_t* out,
                        int channels)
{
    kernels::halveBoxRowImpl<backend::Scalar>(top, bottom, srcWidth, out, channels);
}

void warpAffineInverse_scalar(const std::uint8_t* src,
                              int srcWidth,
                              int srcHeight,
                              const float* inverse2x3,
                              std::uint8_t* dst,
                              int dstWidth,
                              int dstHeight)
{
    kernels::warpAffineInverseImpl<backend::Scalar>(
        src, srcWidth, srcHeight, inverse2x3, dst, dstWidth, dstHeight);
}

int findFirst_scalar(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Scalar, false>(data, count, cls);
}

int findFirstNot_scalar(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::findFirstImpl<backend::Scalar, true>(data, count, cls);
}

int countOf_scalar(const std::uint8_t* data, int count, const ByteClass& cls)
{
    return kernels::countOfImpl<backend::Scalar>(data, count, cls);
}

void xorRepeatingKey_scalar(const std::uint8_t* in,
                            const std::uint8_t* key,
                            std::uint8_t* out,
                            int byteCount)
{
    kernels::xorRepeatingKeyImpl<backend::Scalar>(
        in, kernels::loadKeyWord(key), out, byteCount);
}

void readInterpolated_scalar(
    const float* in, double position, double step, float* out, int count)
{
    kernels::readInterpolatedImpl<backend::Scalar>(
        in, position, step, out, 0, count);
}

void deinterleave_scalar(const float* in, float* left, float* right, int frames)
{
    kernels::deinterleaveImpl<backend::Scalar>(in, left, right, frames);
}

void interleave_scalar(const float* left, const float* right, float* out, int frames)
{
    kernels::interleaveImpl<backend::Scalar>(left, right, out, frames);
}

void int16ToFloat_scalar(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Scalar, kernels::Pcm16>(in, out, count);
}

void int24ToFloat_scalar(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Scalar, kernels::Pcm24>(in, out, count);
}

void floatToInt16_scalar(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Scalar, kernels::Pcm16>(in, out, count);
}

void floatToInt24_scalar(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Scalar, kernels::Pcm24>(in, out, count);
}

void int32ToFloat_scalar(const std::uint8_t* in, float* out, int count)
{
    kernels::pcmToFloatImpl<backend::Scalar, kernels::Pcm32>(in, out, count);
}

void floatToInt32_scalar(const float* in, std::uint8_t* out, int count)
{
    kernels::floatToPcmImpl<backend::Scalar, kernels::Pcm32>(in, out, count);
}

void int16BEToFloat_scalar(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::pcmToFloatImpl<backend::Scalar, Format>(in, out, count);
}

void int24BEToFloat_scalar(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::pcmToFloatImpl<backend::Scalar, Format>(in, out, count);
}

void int32BEToFloat_scalar(const std::uint8_t* in, float* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::pcmToFloatImpl<backend::Scalar, Format>(in, out, count);
}

void floatToInt16BE_scalar(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm16>;
    kernels::floatToPcmImpl<backend::Scalar, Format>(in, out, count);
}

void floatToInt24BE_scalar(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm24>;
    kernels::floatToPcmImpl<backend::Scalar, Format>(in, out, count);
}

void floatToInt32BE_scalar(const float* in, std::uint8_t* out, int count)
{
    using Format = kernels::BigEndian<kernels::Pcm32>;
    kernels::floatToPcmImpl<backend::Scalar, Format>(in, out, count);
}

void exp_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp, backend::Scalar>(a, out, count);
}

void exp2_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp2, backend::Scalar>(a, out, count);
}

void log_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log, backend::Scalar>(a, out, count);
}

void log2_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log2, backend::Scalar>(a, out, count);
}

void log10_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log10, backend::Scalar>(a, out, count);
}

void pow_scalar(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Pow, backend::Scalar>(a, b, out, count);
}

void sin_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Sin, backend::Scalar>(a, out, count);
}

void cos_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Cos, backend::Scalar>(a, out, count);
}

void tan_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tan, backend::Scalar>(a, out, count);
}

void atan_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Atan, backend::Scalar>(a, out, count);
}

void atan2_scalar(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Atan2, backend::Scalar>(a, b, out, count);
}

void tanh_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tanh, backend::Scalar>(a, out, count);
}

void fastSin_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastSin, backend::Scalar>(a, out, count);
}

void fastCos_scalar(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastCos, backend::Scalar>(a, out, count);
}

void widenHalves_scalar(const std::uint16_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Scalar>(in, out, count);
}

void widenHalves_scalar(const std::uint32_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Scalar>(in, out, count);
}

void narrowToHalves_scalar(const float* in, std::uint16_t* out, int count)
{
    kernels::narrowToHalvesImpl<backend::Scalar>(in, out, count);
}

void roundToHalves_scalar(const float* in, float* out, int count)
{
    kernels::roundToHalvesImpl<backend::Scalar>(in, out, count);
}

} // namespace esimd::backends
