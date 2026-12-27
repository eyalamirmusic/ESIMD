#pragma once

#include "ByteClass.h"
#include "Common.h"
#include "YuvToRgb.h"

// Internal header: the per-backend entry points for the kernels, used by
// the runtime dispatcher, the unit tests and the benchmark. This is NOT the
// public ESIMD API -- include <ESIMD/ESIMD.h> for that. It is the one header
// of the array-at-a-time half, besides the arch-guarded ones in Backend/, with
// per-architecture / per-feature conditionals; that half's public interface
// stays free of them. Vector.h, the other half, has its own.

#include "Cpu.h"

namespace esimd::backends
{

void swapRedBlue_scalar(const std::uint8_t* in, std::uint8_t* out, int pixelCount);
void unpremultiplyRgba8_scalar(const std::uint8_t* in,
                               std::uint8_t* out,
                               int pixelCount);
void compositeOverBlackToBgra_scalar(const std::uint8_t* in,
                                     std::uint8_t* out,
                                     int pixelCount);

// One row of convertNv12ToRgba, `width` >= 2 pixels.
void convertNv12RowToRgba_scalar(const std::uint8_t* luma,
                                 const std::uint8_t* chroma,
                                 const YuvToRgb& transform,
                                 std::uint8_t* out,
                                 int width);

void resizeBilinear_scalar(const std::uint8_t* src,
                           int srcWidth,
                           int srcHeight,
                           std::uint8_t* dst,
                           int dstWidth,
                           int dstHeight);

// One row of halveBox, from two source rows of `srcWidth` pixels.
void halveBoxRow_scalar(const std::uint8_t* top,
                        const std::uint8_t* bottom,
                        int srcWidth,
                        std::uint8_t* out,
                        int channels);

void warpAffineInverse_scalar(const std::uint8_t* src,
                              int srcWidth,
                              int srcHeight,
                              const float* inverse2x3,
                              std::uint8_t* dst,
                              int dstWidth,
                              int dstHeight);

int findFirst_scalar(const std::uint8_t* data, int count, const ByteClass& cls);
int findFirstNot_scalar(const std::uint8_t* data, int count, const ByteClass& cls);
int countOf_scalar(const std::uint8_t* data, int count, const ByteClass& cls);

void xorRepeatingKey_scalar(const std::uint8_t* in,
                            const std::uint8_t* key,
                            std::uint8_t* out,
                            int byteCount);
void readInterpolated_scalar(
    const float* in, double position, double step, float* out, int count);

void deinterleave_scalar(const float* in, float* left, float* right, int frames);
void interleave_scalar(const float* left,
                       const float* right,
                       float* out,
                       int frames);
void int16ToFloat_scalar(const std::uint8_t* in, float* out, int count);
void int24ToFloat_scalar(const std::uint8_t* in, float* out, int count);
void floatToInt16_scalar(const float* in, std::uint8_t* out, int count);
void floatToInt24_scalar(const float* in, std::uint8_t* out, int count);
void int32ToFloat_scalar(const std::uint8_t* in, float* out, int count);
void floatToInt32_scalar(const float* in, std::uint8_t* out, int count);
void int16BEToFloat_scalar(const std::uint8_t* in, float* out, int count);
void int24BEToFloat_scalar(const std::uint8_t* in, float* out, int count);
void int32BEToFloat_scalar(const std::uint8_t* in, float* out, int count);
void floatToInt16BE_scalar(const float* in, std::uint8_t* out, int count);
void floatToInt24BE_scalar(const float* in, std::uint8_t* out, int count);
void floatToInt32BE_scalar(const float* in, std::uint8_t* out, int count);

void exp_scalar(const float* a, float* out, int count);
void exp2_scalar(const float* a, float* out, int count);
void log_scalar(const float* a, float* out, int count);
void log2_scalar(const float* a, float* out, int count);
void log10_scalar(const float* a, float* out, int count);
void pow_scalar(const float* a, const float* b, float* out, int count);
void sin_scalar(const float* a, float* out, int count);
void cos_scalar(const float* a, float* out, int count);
void tan_scalar(const float* a, float* out, int count);
void atan_scalar(const float* a, float* out, int count);
void atan2_scalar(const float* a, const float* b, float* out, int count);
void tanh_scalar(const float* a, float* out, int count);
void fastSin_scalar(const float* a, float* out, int count);
void fastCos_scalar(const float* a, float* out, int count);

void widenHalves_scalar(const std::uint16_t* in, float* out, int count);
void widenHalves_scalar(const std::uint32_t* in, float* out, int count);
void narrowToHalves_scalar(const float* in, std::uint16_t* out, int count);
void roundToHalves_scalar(const float* in, float* out, int count);

#if defined(__x86_64__) || defined(_M_X64)
void swapRedBlue_sse2(const std::uint8_t* in, std::uint8_t* out, int pixelCount);
void unpremultiplyRgba8_sse2(const std::uint8_t* in,
                             std::uint8_t* out,
                             int pixelCount);
void compositeOverBlackToBgra_sse2(const std::uint8_t* in,
                                   std::uint8_t* out,
                                   int pixelCount);
void convertNv12RowToRgba_sse2(const std::uint8_t* luma,
                               const std::uint8_t* chroma,
                               const YuvToRgb& transform,
                               std::uint8_t* out,
                               int width);
void resizeBilinear_sse2(const std::uint8_t* src,
                         int srcWidth,
                         int srcHeight,
                         std::uint8_t* dst,
                         int dstWidth,
                         int dstHeight);
void halveBoxRow_sse2(const std::uint8_t* top,
                      const std::uint8_t* bottom,
                      int srcWidth,
                      std::uint8_t* out,
                      int channels);
void warpAffineInverse_sse2(const std::uint8_t* src,
                            int srcWidth,
                            int srcHeight,
                            const float* inverse2x3,
                            std::uint8_t* dst,
                            int dstWidth,
                            int dstHeight);
int findFirst_sse2(const std::uint8_t* data, int count, const ByteClass& cls);
int findFirstNot_sse2(const std::uint8_t* data, int count, const ByteClass& cls);
int countOf_sse2(const std::uint8_t* data, int count, const ByteClass& cls);
void xorRepeatingKey_sse2(const std::uint8_t* in,
                          const std::uint8_t* key,
                          std::uint8_t* out,
                          int byteCount);
void readInterpolated_sse2(
    const float* in, double position, double step, float* out, int count);

void deinterleave_sse2(const float* in, float* left, float* right, int frames);
void interleave_sse2(const float* left, const float* right, float* out, int frames);
void int16ToFloat_sse2(const std::uint8_t* in, float* out, int count);
void int24ToFloat_sse2(const std::uint8_t* in, float* out, int count);
void floatToInt16_sse2(const float* in, std::uint8_t* out, int count);
void floatToInt24_sse2(const float* in, std::uint8_t* out, int count);
void int32ToFloat_sse2(const std::uint8_t* in, float* out, int count);
void floatToInt32_sse2(const float* in, std::uint8_t* out, int count);
void int16BEToFloat_sse2(const std::uint8_t* in, float* out, int count);
void int24BEToFloat_sse2(const std::uint8_t* in, float* out, int count);
void int32BEToFloat_sse2(const std::uint8_t* in, float* out, int count);
void floatToInt16BE_sse2(const float* in, std::uint8_t* out, int count);
void floatToInt24BE_sse2(const float* in, std::uint8_t* out, int count);
void floatToInt32BE_sse2(const float* in, std::uint8_t* out, int count);

void exp_sse2(const float* a, float* out, int count);
void exp2_sse2(const float* a, float* out, int count);
void log_sse2(const float* a, float* out, int count);
void log2_sse2(const float* a, float* out, int count);
void log10_sse2(const float* a, float* out, int count);
void pow_sse2(const float* a, const float* b, float* out, int count);
void sin_sse2(const float* a, float* out, int count);
void cos_sse2(const float* a, float* out, int count);
void tan_sse2(const float* a, float* out, int count);
void atan_sse2(const float* a, float* out, int count);
void atan2_sse2(const float* a, const float* b, float* out, int count);
void tanh_sse2(const float* a, float* out, int count);
void fastSin_sse2(const float* a, float* out, int count);
void fastCos_sse2(const float* a, float* out, int count);

void widenHalves_sse2(const std::uint16_t* in, float* out, int count);
void widenHalves_sse2(const std::uint32_t* in, float* out, int count);
void narrowToHalves_sse2(const float* in, std::uint16_t* out, int count);
void roundToHalves_sse2(const float* in, float* out, int count);
#if defined(ESIMD_HAS_AVX2)
void swapRedBlue_avx2(const std::uint8_t* in, std::uint8_t* out, int pixelCount);
void unpremultiplyRgba8_avx2(const std::uint8_t* in,
                             std::uint8_t* out,
                             int pixelCount);
void compositeOverBlackToBgra_avx2(const std::uint8_t* in,
                                   std::uint8_t* out,
                                   int pixelCount);
void convertNv12RowToRgba_avx2(const std::uint8_t* luma,
                               const std::uint8_t* chroma,
                               const YuvToRgb& transform,
                               std::uint8_t* out,
                               int width);
void resizeBilinear_avx2(const std::uint8_t* src,
                         int srcWidth,
                         int srcHeight,
                         std::uint8_t* dst,
                         int dstWidth,
                         int dstHeight);
void halveBoxRow_avx2(const std::uint8_t* top,
                      const std::uint8_t* bottom,
                      int srcWidth,
                      std::uint8_t* out,
                      int channels);
void warpAffineInverse_avx2(const std::uint8_t* src,
                            int srcWidth,
                            int srcHeight,
                            const float* inverse2x3,
                            std::uint8_t* dst,
                            int dstWidth,
                            int dstHeight);
int findFirst_avx2(const std::uint8_t* data, int count, const ByteClass& cls);
int findFirstNot_avx2(const std::uint8_t* data, int count, const ByteClass& cls);
int countOf_avx2(const std::uint8_t* data, int count, const ByteClass& cls);
void xorRepeatingKey_avx2(const std::uint8_t* in,
                          const std::uint8_t* key,
                          std::uint8_t* out,
                          int byteCount);
void readInterpolated_avx2(
    const float* in, double position, double step, float* out, int count);

void deinterleave_avx2(const float* in, float* left, float* right, int frames);
void interleave_avx2(const float* left, const float* right, float* out, int frames);
void int16ToFloat_avx2(const std::uint8_t* in, float* out, int count);
void int24ToFloat_avx2(const std::uint8_t* in, float* out, int count);
void floatToInt16_avx2(const float* in, std::uint8_t* out, int count);
void floatToInt24_avx2(const float* in, std::uint8_t* out, int count);
void int32ToFloat_avx2(const std::uint8_t* in, float* out, int count);
void floatToInt32_avx2(const float* in, std::uint8_t* out, int count);
void int16BEToFloat_avx2(const std::uint8_t* in, float* out, int count);
void int24BEToFloat_avx2(const std::uint8_t* in, float* out, int count);
void int32BEToFloat_avx2(const std::uint8_t* in, float* out, int count);
void floatToInt16BE_avx2(const float* in, std::uint8_t* out, int count);
void floatToInt24BE_avx2(const float* in, std::uint8_t* out, int count);
void floatToInt32BE_avx2(const float* in, std::uint8_t* out, int count);

void exp_avx2(const float* a, float* out, int count);
void exp2_avx2(const float* a, float* out, int count);
void log_avx2(const float* a, float* out, int count);
void log2_avx2(const float* a, float* out, int count);
void log10_avx2(const float* a, float* out, int count);
void pow_avx2(const float* a, const float* b, float* out, int count);
void sin_avx2(const float* a, float* out, int count);
void cos_avx2(const float* a, float* out, int count);
void tan_avx2(const float* a, float* out, int count);
void atan_avx2(const float* a, float* out, int count);
void atan2_avx2(const float* a, const float* b, float* out, int count);
void tanh_avx2(const float* a, float* out, int count);
void fastSin_avx2(const float* a, float* out, int count);
void fastCos_avx2(const float* a, float* out, int count);

void widenHalves_avx2(const std::uint16_t* in, float* out, int count);
void widenHalves_avx2(const std::uint32_t* in, float* out, int count);
void narrowToHalves_avx2(const float* in, std::uint16_t* out, int count);
void roundToHalves_avx2(const float* in, float* out, int count);
#endif
#if defined(ESIMD_HAS_AVX512)
void exp_avx512(const float* a, float* out, int count);
void exp2_avx512(const float* a, float* out, int count);
void log_avx512(const float* a, float* out, int count);
void log2_avx512(const float* a, float* out, int count);
void log10_avx512(const float* a, float* out, int count);
void pow_avx512(const float* a, const float* b, float* out, int count);
void sin_avx512(const float* a, float* out, int count);
void cos_avx512(const float* a, float* out, int count);
void tan_avx512(const float* a, float* out, int count);
void atan_avx512(const float* a, float* out, int count);
void atan2_avx512(const float* a, const float* b, float* out, int count);
void tanh_avx512(const float* a, float* out, int count);
void fastSin_avx512(const float* a, float* out, int count);
void fastCos_avx512(const float* a, float* out, int count);

void widenHalves_avx512(const std::uint16_t* in, float* out, int count);
void widenHalves_avx512(const std::uint32_t* in, float* out, int count);
void narrowToHalves_avx512(const float* in, std::uint16_t* out, int count);
void roundToHalves_avx512(const float* in, float* out, int count);
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
void swapRedBlue_neon(const std::uint8_t* in, std::uint8_t* out, int pixelCount);
void unpremultiplyRgba8_neon(const std::uint8_t* in,
                             std::uint8_t* out,
                             int pixelCount);
void compositeOverBlackToBgra_neon(const std::uint8_t* in,
                                   std::uint8_t* out,
                                   int pixelCount);
void convertNv12RowToRgba_neon(const std::uint8_t* luma,
                               const std::uint8_t* chroma,
                               const YuvToRgb& transform,
                               std::uint8_t* out,
                               int width);
void resizeBilinear_neon(const std::uint8_t* src,
                         int srcWidth,
                         int srcHeight,
                         std::uint8_t* dst,
                         int dstWidth,
                         int dstHeight);
void halveBoxRow_neon(const std::uint8_t* top,
                      const std::uint8_t* bottom,
                      int srcWidth,
                      std::uint8_t* out,
                      int channels);
void warpAffineInverse_neon(const std::uint8_t* src,
                            int srcWidth,
                            int srcHeight,
                            const float* inverse2x3,
                            std::uint8_t* dst,
                            int dstWidth,
                            int dstHeight);
int findFirst_neon(const std::uint8_t* data, int count, const ByteClass& cls);
int findFirstNot_neon(const std::uint8_t* data, int count, const ByteClass& cls);
int countOf_neon(const std::uint8_t* data, int count, const ByteClass& cls);
void xorRepeatingKey_neon(const std::uint8_t* in,
                          const std::uint8_t* key,
                          std::uint8_t* out,
                          int byteCount);
void readInterpolated_neon(
    const float* in, double position, double step, float* out, int count);

void deinterleave_neon(const float* in, float* left, float* right, int frames);
void interleave_neon(const float* left, const float* right, float* out, int frames);
void int16ToFloat_neon(const std::uint8_t* in, float* out, int count);
void int24ToFloat_neon(const std::uint8_t* in, float* out, int count);
void floatToInt16_neon(const float* in, std::uint8_t* out, int count);
void floatToInt24_neon(const float* in, std::uint8_t* out, int count);
void int32ToFloat_neon(const std::uint8_t* in, float* out, int count);
void floatToInt32_neon(const float* in, std::uint8_t* out, int count);
void int16BEToFloat_neon(const std::uint8_t* in, float* out, int count);
void int24BEToFloat_neon(const std::uint8_t* in, float* out, int count);
void int32BEToFloat_neon(const std::uint8_t* in, float* out, int count);
void floatToInt16BE_neon(const float* in, std::uint8_t* out, int count);
void floatToInt24BE_neon(const float* in, std::uint8_t* out, int count);
void floatToInt32BE_neon(const float* in, std::uint8_t* out, int count);

void exp_neon(const float* a, float* out, int count);
void exp2_neon(const float* a, float* out, int count);
void log_neon(const float* a, float* out, int count);
void log2_neon(const float* a, float* out, int count);
void log10_neon(const float* a, float* out, int count);
void pow_neon(const float* a, const float* b, float* out, int count);
void sin_neon(const float* a, float* out, int count);
void cos_neon(const float* a, float* out, int count);
void tan_neon(const float* a, float* out, int count);
void atan_neon(const float* a, float* out, int count);
void atan2_neon(const float* a, const float* b, float* out, int count);
void tanh_neon(const float* a, float* out, int count);
void fastSin_neon(const float* a, float* out, int count);
void fastCos_neon(const float* a, float* out, int count);

void widenHalves_neon(const std::uint16_t* in, float* out, int count);
void widenHalves_neon(const std::uint32_t* in, float* out, int count);
void narrowToHalves_neon(const float* in, std::uint16_t* out, int count);
void roundToHalves_neon(const float* in, float* out, int count);
#elif defined(__wasm_simd128__)
// Chosen at build time, not run time: a module with SIMD128 opcodes in it does
// not validate on an engine without them, so there is nothing to probe for.
// -msimd128 is a PUBLIC flag of the target, so every includer sees the same
// declarations the library was built with.
void swapRedBlue_wasm(const std::uint8_t* in, std::uint8_t* out, int pixelCount);
void unpremultiplyRgba8_wasm(const std::uint8_t* in,
                             std::uint8_t* out,
                             int pixelCount);
void compositeOverBlackToBgra_wasm(const std::uint8_t* in,
                                   std::uint8_t* out,
                                   int pixelCount);
void convertNv12RowToRgba_wasm(const std::uint8_t* luma,
                               const std::uint8_t* chroma,
                               const YuvToRgb& transform,
                               std::uint8_t* out,
                               int width);
void resizeBilinear_wasm(const std::uint8_t* src,
                         int srcWidth,
                         int srcHeight,
                         std::uint8_t* dst,
                         int dstWidth,
                         int dstHeight);
void halveBoxRow_wasm(const std::uint8_t* top,
                      const std::uint8_t* bottom,
                      int srcWidth,
                      std::uint8_t* out,
                      int channels);
void warpAffineInverse_wasm(const std::uint8_t* src,
                            int srcWidth,
                            int srcHeight,
                            const float* inverse2x3,
                            std::uint8_t* dst,
                            int dstWidth,
                            int dstHeight);
int findFirst_wasm(const std::uint8_t* data, int count, const ByteClass& cls);
int findFirstNot_wasm(const std::uint8_t* data, int count, const ByteClass& cls);
int countOf_wasm(const std::uint8_t* data, int count, const ByteClass& cls);
void xorRepeatingKey_wasm(const std::uint8_t* in,
                          const std::uint8_t* key,
                          std::uint8_t* out,
                          int byteCount);
void readInterpolated_wasm(
    const float* in, double position, double step, float* out, int count);

void deinterleave_wasm(const float* in, float* left, float* right, int frames);
void interleave_wasm(const float* left, const float* right, float* out, int frames);
void int16ToFloat_wasm(const std::uint8_t* in, float* out, int count);
void int24ToFloat_wasm(const std::uint8_t* in, float* out, int count);
void floatToInt16_wasm(const float* in, std::uint8_t* out, int count);
void floatToInt24_wasm(const float* in, std::uint8_t* out, int count);
void int32ToFloat_wasm(const std::uint8_t* in, float* out, int count);
void floatToInt32_wasm(const float* in, std::uint8_t* out, int count);
void int16BEToFloat_wasm(const std::uint8_t* in, float* out, int count);
void int24BEToFloat_wasm(const std::uint8_t* in, float* out, int count);
void int32BEToFloat_wasm(const std::uint8_t* in, float* out, int count);
void floatToInt16BE_wasm(const float* in, std::uint8_t* out, int count);
void floatToInt24BE_wasm(const float* in, std::uint8_t* out, int count);
void floatToInt32BE_wasm(const float* in, std::uint8_t* out, int count);

void exp_wasm(const float* a, float* out, int count);
void exp2_wasm(const float* a, float* out, int count);
void log_wasm(const float* a, float* out, int count);
void log2_wasm(const float* a, float* out, int count);
void log10_wasm(const float* a, float* out, int count);
void pow_wasm(const float* a, const float* b, float* out, int count);
void sin_wasm(const float* a, float* out, int count);
void cos_wasm(const float* a, float* out, int count);
void tan_wasm(const float* a, float* out, int count);
void atan_wasm(const float* a, float* out, int count);
void atan2_wasm(const float* a, const float* b, float* out, int count);
void tanh_wasm(const float* a, float* out, int count);
void fastSin_wasm(const float* a, float* out, int count);
void fastCos_wasm(const float* a, float* out, int count);

void widenHalves_wasm(const std::uint16_t* in, float* out, int count);
void widenHalves_wasm(const std::uint32_t* in, float* out, int count);
void narrowToHalves_wasm(const float* in, std::uint16_t* out, int count);
void roundToHalves_wasm(const float* in, float* out, int count);
#endif

} // namespace esimd::backends
