#pragma once

#include "ByteClass.h"
#include "YuvToRgb.h"

#include <cstdint>

// ESIMD: a small, self-contained portable SIMD layer.
//
// This is the public, portable surface. It carries NO architecture or feature
// conditionals -- every one of those lives in the implementation (and in the
// internal <ESIMD/Backends.h>). Each call selects the fastest backend
// available on the host at runtime, once, behind a function pointer -- except
// mirroredCrop and the float-array primitives and reductions, which have a
// single implementation and no dispatch.
namespace esimd
{

// --- Image kernels ---

// Swap the red and blue channels of `pixelCount` tightly-packed 8-bit RGBA
// pixels (RGBA <-> BGRA), writing to `out`. `in` and `out` may be equal
// (in place) but must not otherwise overlap.
void swapRedBlue(const std::uint8_t* in, std::uint8_t* out, int pixelCount);

// Undo alpha premultiplication over `pixelCount` tightly-packed 8-bit pixels with
// alpha in byte 3, so RGBA and BGRA alike. Each colour c of a pixel with alpha a
// becomes min(255, (c * 255 + a / 2) / a) in integer arithmetic, or 0 where a is
// 0; alpha is copied. A colour above its alpha, which no premultiplied pixel has,
// gives 255. `in` and `out` may be equal (in place) but must not otherwise
// overlap.
void unpremultiplyRgba8(const std::uint8_t* in, std::uint8_t* out, int pixelCount);

// Composite straight-alpha RGBA8 rows over black into opaque BGRA8 rows, the
// layout video encoders take. Each colour c of a pixel with alpha a becomes
// (c * a + 127) / 255 in integer arithmetic, and the alpha written is 255. Rows
// are `srcBytesPerRow` and `dstBytesPerRow` apart (both >= width*4); padding
// after a `dst` row is never written. `src` and `dst` must not overlap.
void compositeOverBlackToBgra(const std::uint8_t* src,
                              int srcBytesPerRow,
                              std::uint8_t* dst,
                              int dstBytesPerRow,
                              int width,
                              int height);

// Convert a BGRA8 camera frame to tightly-packed RGBA8 in one pass: swap
// red/blue and drop any trailing row padding. `src` rows are `srcBytesPerRow`
// apart (>= width*4); `dst` holds width*height*4 bytes with no padding. This
// lives in ESIMD so its per-byte work is always built at the platform
// optimization maximum, independent of the (possibly unoptimized) caller.
void convertBgraToRgba(const std::uint8_t* src,
                       int srcBytesPerRow,
                       std::uint8_t* dst,
                       int width,
                       int height);

// Convert an NV12 frame to tightly-packed RGBA8 with an alpha of 255. `chroma`
// holds interleaved Cb, Cr pairs at half the resolution of `luma`, taken without
// interpolation: pixel (x, y) uses pair min(x / 2, width / 2 - 1) of row
// min(y / 2, height / 2 - 1), so an odd last column or row reuses the last whole
// one. In single precision, each product and sum rounded on its own:
//
//     l = (Y - lumaOffset) * lumaScale
//     u = (Cb - chromaOffset) * chromaScale,  v = (Cr - chromaOffset) * chromaScale
//     R = l + redV * v,  G = (l - greenU * u) - greenV * v,  B = l + blueU * u
//
// and each byte is truncate(clamp(value + 0.5, 0, 255)). The coefficients must be
// finite, and small enough that no value overflows.
//
// `width` and `height` are at least 2. Rows are `lumaBytesPerRow` (>= width) and
// `chromaBytesPerRow` (>= width / 2 * 2) apart; only `width` bytes of a luma row
// and `width / 2` pairs of a chroma row are read, never the padding, so either
// plane may end at the end of a mapping. `dst` holds width*height*4 bytes and must
// not overlap the planes.
void convertNv12ToRgba(const std::uint8_t* luma,
                       int lumaBytesPerRow,
                       const std::uint8_t* chroma,
                       int chromaBytesPerRow,
                       const YuvToRgb& transform,
                       std::uint8_t* dst,
                       int width,
                       int height);

// Resize a tightly-packed RGBA8 image with bilinear sampling, half-pixel-center
// mapping and edge clamping (OpenCV semantics). `dst` holds dstW*dstH*4 bytes.
// Caller guarantees src/dst dimensions are positive and buffers correctly sized.
void resizeBilinear(const std::uint8_t* src,
                    int srcWidth,
                    int srcHeight,
                    std::uint8_t* dst,
                    int dstWidth,
                    int dstHeight);

// Halve an image of 8-bit `channels` with a 2x2 box filter, the step from one mip
// level to the next. `channels` is 1, 2 or 4 interleaved, all treated alike. `dst`
// is max(1, srcWidth / 2) by max(1, srcHeight / 2) pixels, and each channel is
// (a + b + c + d + 2) / 4 in integer arithmetic over its 2x2 block. A source one
// pixel wide or high repeats its only column or row; the last column or row of any
// other odd extent is not used.
//
// Rows are `srcBytesPerRow` and `dstBytesPerRow` apart, each at least the pixels
// of its row. Only those pixels are read or written, never the padding, so `src`
// may end at the end of a mapping. The source dimensions are positive, and `src`
// and `dst` must not overlap.
void halveBox(const std::uint8_t* src,
              int srcBytesPerRow,
              int srcWidth,
              int srcHeight,
              std::uint8_t* dst,
              int dstBytesPerRow,
              int channels);

// Inverse affine warp of a tightly-packed RGBA8 image with bilinear sampling and
// edge clamping. `inverse2x3` points to the six row-major coefficients of the
// 2x3 inverse matrix ([m0 m1 m2; m3 m4 m5]): each destination pixel (dx, dy)
// samples the source at (m0*dx + m1*dy + m2, m3*dx + m4*dy + m5). `dst` holds
// dstW*dstH*4 bytes.
void warpAffineInverse(const std::uint8_t* src,
                       int srcWidth,
                       int srcHeight,
                       const float* inverse2x3,
                       std::uint8_t* dst,
                       int dstWidth,
                       int dstHeight);

// Crop a width x height region at (x, y) of a tightly-packed RGBA8 image and
// mirror it horizontally in one pass. `dst` holds width*height*4 bytes. The
// caller guarantees the crop region lies within the source.
void mirroredCrop(const std::uint8_t* src,
                  int srcWidth,
                  int x,
                  int y,
                  int width,
                  int height,
                  std::uint8_t* dst);

// --- Elementwise float-array primitives ---
//
// Each processes `count` floats. `out` may alias an input (safe, elementwise).
// SIMD-accelerated and deterministic: being elementwise, the result is identical
// at any vector width and on every build.

// out[i] = a[i] + b[i]
void add(const float* a, const float* b, float* out, int count);

// out[i] = a[i] - b[i]
void subtract(const float* a, const float* b, float* out, int count);

// out[i] = a[i] * b[i]
void multiply(const float* a, const float* b, float* out, int count);

// out[i] = a[i] * scalar
void multiplyByScalar(const float* a, float scalar, float* out, int count);

// out[i] = a[i] * b[i] + c[i]
void multiplyAdd(
    const float* a, const float* b, const float* c, float* out, int count);

// out[i] = a[i] * b + c[i] -- the axpy shape; with out == c it accumulates a
// scaled array in place (out[i] += a[i] * b).
void multiplyAdd(const float* a, float b, const float* c, float* out, int count);

// out[i] = a[i] + t * (b[i] - a[i])
void lerp(const float* a, const float* b, float t, float* out, int count);

// --- Interpolated read ---

// Read `count` samples from `in` with linear interpolation, starting at `position`
// and `step` apart: resampling at a constant ratio. For each i:
//
//     p = position + i * step,  index = int(p),  fraction = float(p - index)
//     out[i] = in[index] + (in[index + 1] - in[index]) * fraction
//
// p is computed in double precision from i, not accumulated, so the error does not
// grow along the buffer, and the rest in single precision. Each operation rounds on
// its own, never fused, so every backend and build gives bit-identical results
// (except which NaN comes out of a NaN or infinite sample).
//
// `position` and `step` must be finite and not negative, and every index + 1 must
// fit an int. Only in[index] and in[index + 1] of the samples asked for are read,
// both even where the fraction is 0, so `in` may end right after the last of them.
// `in` and `out` must not overlap. A `count` of 0 reads and writes nothing.
void readInterpolated(
    const float* in, double position, double step, float* out, int count);

// --- Audio sample formats ---
//
// Conversions between float samples and packed integer PCM, and between interleaved
// stereo and a buffer per channel. PCM is little-endian, as in a WAV file, and
// big-endian, as in an AIFF file, for the functions with BE in their name. The byte
// pointers may have any alignment. No function reads or writes past the `count`
// samples or `frames` frames it is given, and no input may overlap an output. Every
// backend gives the same bits, whether or not the CPU flushes subnormals to zero.

// left[i] = in[2 * i], right[i] = in[2 * i + 1]
void deinterleave(const float* in, float* left, float* right, int frames);

// out[2 * i] = left[i], out[2 * i + 1] = right[i]
void interleave(const float* left, const float* right, float* out, int frames);

// out[i] = sample / 32768, exactly. `in` holds count * 2 bytes.
void int16ToFloat(const std::uint8_t* in, float* out, int count);
void int16BEToFloat(const std::uint8_t* in, float* out, int count);

// out[i] = sample / 8388608, exactly. `in` holds count * 3 bytes.
void int24ToFloat(const std::uint8_t* in, float* out, int count);
void int24BEToFloat(const std::uint8_t* in, float* out, int count);

// out[i] = sample / 2147483648, rounded to the nearest float, ties to even. `in`
// holds count * 4 bytes.
void int32ToFloat(const std::uint8_t* in, float* out, int count);
void int32BEToFloat(const std::uint8_t* in, float* out, int count);

// Each sample is the top 16 or 24 bits of a 32-bit one, so it is rounded down and
// not to nearest. The 32-bit sample is
//
//     nearbyint(2147483647.0 * double(in[i])), ties to even, for -1 < in[i] < 1
//     INT32_MIN for in[i] <= -1,  INT32_MAX for in[i] >= 1,  0 for NaN
//
// `out` holds count * 2 bytes.
void floatToInt16(const float* in, std::uint8_t* out, int count);
void floatToInt16BE(const float* in, std::uint8_t* out, int count);

// The same with the top 24 bits. `out` holds count * 3 bytes.
void floatToInt24(const float* in, std::uint8_t* out, int count);
void floatToInt24BE(const float* in, std::uint8_t* out, int count);

// The whole 32-bit sample. `out` holds count * 4 bytes.
void floatToInt32(const float* in, std::uint8_t* out, int count);
void floatToInt32BE(const float* in, std::uint8_t* out, int count);

// --- Elementwise math functions ---
//
// Each processes `count` floats; `out` may alias an input. SIMD-accelerated (SSE2,
// AVX2, AVX-512, NEON, WebAssembly SIMD128) and deterministic: every backend,
// vector width and build gives bit-identical results, on every architecture.
// They are built only from exactly rounded operations -- no FMA, no hardware
// estimates -- so they are not correctly rounded, but the error against the
// exact result, measured over every float input, is at most:
//
//   exp 1.0 ULP, exp2 1.25, log 1.0, log2 1.5, log10 0.52, sin 1.3, cos 1.3,
//   tan 2.0, atan 1.5, tanh 1.35
//
// and that of pow and atan2, measured over 2.4 billion pairs each that cover
// every size of input and result, 0.55 and 1.8. log10 and pow compute in double
// precision, which is why they are more accurate than the rest.
//
// sin, cos and tan hold that bound for |x| <= 65536 (2^16), tan also beside a
// pole. Beyond it the angle is off by an amount that grows with |x| (about
// |x| * 2^-24), so results of sin and cos stay within [-1, 1] but one of tan
// beside a pole can be far off, even in its sign; beyond 2^22, where adjacent
// floats are half a radian apart, the argument is not reduced at all and sin
// and tan return 0, cos returns 1.
//
// Special values: a NaN input is returned unchanged. exp(+inf) = +inf,
// exp(-inf) = 0, and exp/exp2 overflow to +inf; results that would be below
// FLT_MIN (x < ~-87.34 for exp, x < -126 for exp2) are flushed to +0 instead
// of returned as subnormals. exp2 of an integer, and log2 of a power of two,
// are exact, as is log10 of a power of ten. log(1) = 0, log(+-0) = -inf,
// log(+inf) = +inf, log of a negative number is NaN, and so for log2 and log10;
// subnormal inputs are handled. sin(+-0) = +-0, cos(0) = 1, tan(+-0) = +-0, and
// sin, cos and tan of +-inf are NaN. atan(+-0) = +-0 and atan(+-inf) = +-pi/2.
// atan2 has the special values of the C function, for zeros and infinities of
// either sign: atan2(+-0, -0) = +-pi and atan2(+-inf, -inf) = +-3pi/4. It
// handles a y / x that would overflow, and returns a subnormal result as one.
// Given two NaNs it returns y. tanh(+-0) = +-0 and tanh saturates to exactly
// +-1 (at |x| >= ~9, so tanh(+-inf) = +-1). pow has the special values of the C
// function -- pow(x, +-0) = 1 and pow(1, y) = 1 even for a NaN, a negative base
// takes its sign from an odd exponent and gives NaN for one that is not whole
// -- except that results below FLT_MIN in magnitude are flushed to zero, with
// their sign, so pow(x, 1) of a subnormal x is 0. Results assume the default
// floating-point environment: a caller that turns on flush-to-zero sees
// subnormal inputs treated as zero, and subnormal results of atan2 returned so.

// out[i] = e^a[i]
void exp(const float* a, float* out, int count);

// out[i] = 2^a[i]
void exp2(const float* a, float* out, int count);

// out[i] = ln(a[i])
void log(const float* a, float* out, int count);

// out[i] = log2(a[i])
void log2(const float* a, float* out, int count);

// out[i] = log10(a[i])
void log10(const float* a, float* out, int count);

// out[i] = a[i]^b[i]; `out` may alias either input
void pow(const float* a, const float* b, float* out, int count);

// out[i] = sin(a[i])
void sin(const float* a, float* out, int count);

// out[i] = cos(a[i])
void cos(const float* a, float* out, int count);

// out[i] = tan(a[i])
void tan(const float* a, float* out, int count);

// out[i] = atan(a[i])
void atan(const float* a, float* out, int count);

// out[i] = atan2(y[i], x[i]), the angle of the point (x, y) in [-pi, pi]; `out`
// may alias either input
void atan2(const float* y, const float* x, float* out, int count);

// out[i] = tanh(a[i])
void tanh(const float* a, float* out, int count);

// Faster, less accurate sin and cos, with the same guarantee of bit-identical
// results everywhere. For |x| <= 65536, measured over every float:
//
//   fastSin is within 3.7 ULP, or within 1e-9 beside a multiple of pi, where
//   the result nearly cancels to zero;
//   fastCos is within 2.3e-7 (2.9 ULP while |cos x| > 0.5). That is an absolute
//   bound: a result near zero can lose its relative accuracy, and even its sign.
//
// Past 65536 they stay within 2.2e-6 absolute up to 205000, then the error grows
// as it does for sin and cos, still within [-1, 1]. The special values are those
// of sin and cos, except that a signalling NaN comes back quiet.

// out[i] = sin(a[i]), approximately
void fastSin(const float* a, float* out, int count);

// out[i] = cos(a[i]), approximately
void fastCos(const float* a, float* out, int count);

// --- Half-precision floats ---
//
// Conversions between float and the 16-bit IEEE format binary16, `count` values at
// a time. They are exact or correctly rounded, and bit-identical on every backend,
// NaNs included. Subnormals of either format are converted as the values they are,
// even where the CPU is set to flush them to zero.

// Every half has an exact float, so no value changes. A NaN keeps its sign and
// payload, and a signalling one stays signalling. `in` and `out` must not overlap.
void widenHalves(const std::uint16_t* in, float* out, int count);

// The same, with each half in the low 16 bits of a word of its own. The upper 16
// bits are ignored. `out` may be the words themselves, to widen them in place, but
// must not otherwise overlap them.
void widenHalves(const std::uint32_t* in, float* out, int count);

// Round each float to the nearest half, ties to even. A magnitude of 65520 or more
// becomes infinity. A NaN comes out quiet, with its sign and the top bits of its
// payload. `in` and `out` must not overlap.
void narrowToHalves(const float* in, std::uint16_t* out, int count);

// Round each float to half precision and keep it as a float: narrowToHalves, then
// widenHalves. `in` and `out` may be equal (in place) but must not otherwise overlap.
void roundToHalves(const float* in, float* out, int count);

// --- Float-array reductions ---
//
// Unlike the elementwise primitives, a reduction has an accumulation order.
// These use a fixed four-lane interleave (explicitly reassociated so the
// compiler can vectorize them without fast-math), so the result is still
// deterministic — identical on every build and architecture — but it is NOT
// bit-equal to a naive sequential loop over the same data.

// Returns sum(a[i]^2), accumulated in double for precision. 0.0 when count == 0.
double sumOfSquares(const float* a, int count);

// Returns max(|a[i]|), 0.f when count == 0. Max is order-independent, so this
// one matches a sequential loop exactly.
float peakAbs(const float* a, int count);

// --- Byte masking ---

// out[i] = in[i] ^ key[i % 4]: XOR `byteCount` bytes with the four bytes at `key`,
// repeated from the start of the buffer. This is WebSocket payload masking
// (RFC 6455), and applying it twice gives the input back. No alignment is needed,
// and only [0, byteCount) is read or written. `in` and `out` may be equal (in
// place) but must not otherwise overlap.
void xorRepeatingKey(const std::uint8_t* in,
                     const std::uint8_t* key,
                     std::uint8_t* out,
                     int byteCount);

// --- Byte scanning ---
//
// A ByteClass (ByteClass.h) names a set of bytes: anyOf('"', '\\') | below(0x20)
// is "a quote, a backslash or a control character". The scans below test
// sixteen or thirty-two bytes per step against it. They are what a text parser
// spends most of its time doing: run to the end of a plain string, skip
// whitespace, count the newlines before an error position. All three are exact
// and deterministic on every backend.

// Index of the first byte in [data, data + count) that is in `cls`, or `count`
// when there is none.
int findFirst(const std::uint8_t* data, int count, const ByteClass& cls);

// Index of the first byte in [data, data + count) that is NOT in `cls`, or
// `count` when every byte is.
int findFirstNot(const std::uint8_t* data, int count, const ByteClass& cls);

// How many bytes in [data, data + count) are in `cls`.
int countOf(const std::uint8_t* data, int count, const ByteClass& cls);

} // namespace esimd
