#pragma once

#include "../Common.h"
#include "Contraction.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>

// NEON backend (128-bit). NEON is mandatory on AArch64, so it is the
// unconditional baseline there and needs no runtime dispatch or compile flag.
namespace esimd::backend
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

struct Neon
{
    // Sixteen byte lanes (128-bit). Comparisons yield all-ones / all-zeros.
    struct U8
    {
        U8 operator&(U8 o) const { return {vandq_u8(v, o.v)}; }
        U8 operator|(U8 o) const { return {vorrq_u8(v, o.v)}; }
        U8 operator~() const { return {vmvnq_u8(v)}; }

        U8 equals(U8 o) const { return {vceqq_u8(v, o.v)}; }

        // Unsigned this < o.
        U8 lessThan(U8 o) const { return {vcltq_u8(v, o.v)}; }

        static U8 broadcast(std::uint8_t x) { return {vdupq_n_u8(x)}; }
        static U8 load(const std::uint8_t* p) { return {vld1q_u8(p)}; }
        static void store(std::uint8_t* p, U8 a) { vst1q_u8(p, a.v); }

        // Moves each channel of every second pixel next to the same channel of
        // the pixel before it.
        template <int PixelBytes>
        U8 pairChannels() const
        {
            static_assert(PixelBytes == 1 || PixelBytes == 2 || PixelBytes == 4);

            if constexpr (PixelBytes == 1)
                return *this;
            else if constexpr (PixelBytes == 2)
            {
                static constexpr std::uint8_t order[16] = {
                    0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15};
                return {vqtbl1q_u8(v, vld1q_u8(order))};
            }
            else
            {
                static constexpr std::uint8_t order[16] = {
                    0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15};
                return {vqtbl1q_u8(v, vld1q_u8(order))};
            }
        }

        template <int PixelBytes>
        static uint16x8_t blockSums(const std::uint8_t* top,
                                    const std::uint8_t* bottom)
        {
            const auto topPairs = load(top).template pairChannels<PixelBytes>();
            const auto bottomPairs =
                load(bottom).template pairChannels<PixelBytes>();
            return vpadalq_u8(vpaddlq_u8(topPairs.v), bottomPairs.v);
        }

        template <int PixelBytes>
        static U8 averageBlocks(const std::uint8_t* top, const std::uint8_t* bottom)
        {
            const auto low = blockSums<PixelBytes>(top, bottom);
            const auto high = blockSums<PixelBytes>(top + lanes, bottom + lanes);
            return {vrshrn_high_n_u16(vrshrn_n_u16(low, 2), high, 2)};
        }

        // One bit per lane, set where the lane is all-ones. The lanes must be
        // comparison results (all-ones or all-zeros).
        //
        // NEON has no movemask. Each lane is masked down to the bit weight of
        // its position within its 8-lane half, and a horizontal add of each
        // half packs those weights into one byte: the weights are disjoint, so
        // the add is an OR.
        std::uint32_t bitmask() const
        {
            static constexpr std::uint8_t weights[16] = {
                1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};

            const auto weighted = vandq_u8(v, vld1q_u8(weights));
            const auto low = vaddv_u8(vget_low_u8(weighted));
            const auto high = vaddv_u8(vget_high_u8(weighted));
            return static_cast<std::uint32_t>(low)
                   | (static_cast<std::uint32_t>(high) << 8);
        }

        uint8x16_t v;
        static constexpr int lanes = 16;
    };

    // Four unsigned 32-bit lanes (128-bit).
    struct U32
    {
        U32 operator&(U32 o) const { return {vandq_u32(v, o.v)}; }
        U32 operator|(U32 o) const { return {vorrq_u32(v, o.v)}; }
        U32 operator^(U32 o) const { return {veorq_u32(v, o.v)}; }

        template <int N>
        U32 shl() const
        {
            return {vshlq_n_u32(v, N)};
        }

        template <int N>
        U32 shr() const
        {
            return {vshrq_n_u32(v, N)};
        }

        U32 minBytes(U32 o) const
        {
            return {vreinterpretq_u32_u8(
                vminq_u8(vreinterpretq_u8_u32(v), vreinterpretq_u8_u32(o.v)))};
        }

        // Not vmulq_u16: MSVC fuses it with a following 32-bit add into a 32-bit
        // mla, which multiplies whole lanes. Clang and GCC drop the zero.
        U32 multiplyHalves(U32 o) const
        {
            return {vreinterpretq_u32_u16(vmlaq_u16(vdupq_n_u16(0),
                                                    vreinterpretq_u16_u32(v),
                                                    vreinterpretq_u16_u32(o.v)))};
        }

        U32 repeatTopByte() const
        {
            const auto bytes = vreinterpretq_u8_u32(v);
            const auto pairs = vreinterpretq_u16_u8(vtrn2q_u8(bytes, bytes));
            return {vreinterpretq_u32_u16(vtrn2q_u16(pairs, pairs))};
        }

        bool allEqual(U32 o) const { return vminvq_u32(vceqq_u32(v, o.v)) != 0; }

        static U32 broadcast(std::uint32_t x) { return {vdupq_n_u32(x)}; }

        static U32 load(const std::uint8_t* p)
        {
            return {vld1q_u32(reinterpret_cast<const std::uint32_t*>(p))};
        }

        static U32 loadBytes(const std::uint8_t* p)
        {
            std::uint32_t packed;
            std::memcpy(&packed, p, sizeof(packed));
            const auto bytes = vreinterpret_u8_u32(vdup_n_u32(packed));
            return {vmovl_u16(vget_low_u16(vmovl_u8(bytes)))};
        }

        static U32 loadHalves(const std::uint8_t* p)
        {
            return {vmovl_u16(vreinterpret_u16_u8(vld1_u8(p)))};
        }

        static void store(std::uint8_t* p, U32 a)
        {
            vst1q_u32(reinterpret_cast<std::uint32_t*>(p), a.v);
        }

        uint32x4_t v;
        static constexpr int lanes = 4;
    };

    // Sixteen 8-bit pixels, one vector per channel. Only this backend has it: ld4
    // and st4 split and rejoin the channels at no extra cost, and there is no
    // counterpart elsewhere. A kernel that uses it needs a U32 path too.
    struct BytePlanes
    {
        static BytePlanes load(const std::uint8_t* p)
        {
            const auto planes = vld4q_u8(p);
            return {planes.val[0], planes.val[1], planes.val[2], planes.val[3]};
        }

        static void store(std::uint8_t* p, const BytePlanes& a)
        {
            const auto planes =
                uint8x16x4_t {{a.first, a.second, a.third, a.fourth}};
            vst4q_u8(p, planes);
        }

        static uint8x16_t broadcast(std::uint8_t x) { return vdupq_n_u8(x); }

        static bool allEqual(uint8x16_t a, uint8x16_t b)
        {
            return vminvq_u8(vceqq_u8(a, b)) != 0;
        }

        // (a * b + 127) / 255 in each byte: with t = a * b + 128 that is
        // (t + (t >> 8)) >> 8, and each rounding shift adds the 128 itself.
        static uint8x16_t scale(uint8x16_t a, uint8x16_t b)
        {
            const auto low = vmull_u8(vget_low_u8(a), vget_low_u8(b));
            const auto high = vmull_high_u8(a, b);
            return vraddhn_high_u16(
                vraddhn_u16(low, vrshrq_n_u16(low, 8)), high, vrshrq_n_u16(high, 8));
        }

        uint8x16_t first;
        uint8x16_t second;
        uint8x16_t third;
        uint8x16_t fourth;
        static constexpr int pixels = 16;
    };

    static int floorToInt(float x) { return static_cast<int>(std::floor(x)); }

    // One RGBA pixel, its four channels held as floats (128-bit).
    struct F4
    {
        F4 operator+(F4 o) const { return {vaddq_f32(v, o.v)}; }
        F4 operator-(F4 o) const { return {vsubq_f32(v, o.v)}; }
        F4 operator*(F4 o) const { return {vmulq_f32(v, o.v)}; }

        static F4 broadcast(float x) { return {vdupq_n_f32(x)}; }
        static F4 broadcastPerPixel(float x) { return broadcast(x); }

        // Load four packed bytes (one RGBA pixel) and widen to four floats.
        static F4 loadPixels(const std::uint8_t* p)
        {
            std::uint32_t packed;
            std::memcpy(&packed, p, 4);
            const auto bytes = vreinterpret_u8_u32(vdup_n_u32(packed));
            const auto words = vget_low_u16(vmovl_u8(bytes));
            return {vcvtq_f32_u32(vmovl_u16(words))};
        }

        // Round each (non-negative) lane with truncate(v + 0.5f), the rule Scalar
        // sets, saturate to [0, 255], and store the four bytes.
        static void storePixels(std::uint8_t* out, F4 a)
        {
            const auto rounded = vcvtq_s32_f32(vaddq_f32(a.v, vdupq_n_f32(0.5f)));
            const auto words = vqmovun_s32(rounded);
            const auto bytes = vqmovn_u16(vcombine_u16(words, words));
            const auto packed = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);
            std::memcpy(out, &packed, 4);
        }

        float32x4_t v;
        static constexpr int pixels = 1;
    };

    // Four signed 32-bit lanes (128-bit), the integer companion of F32.
    struct I32
    {
        I32 operator+(I32 o) const { return {vaddq_s32(v, o.v)}; }
        I32 operator-(I32 o) const { return {vsubq_s32(v, o.v)}; }
        I32 operator&(I32 o) const { return {vandq_s32(v, o.v)}; }
        I32 operator|(I32 o) const { return {vorrq_s32(v, o.v)}; }
        I32 operator^(I32 o) const { return {veorq_s32(v, o.v)}; }

        template <int N>
        I32 shl() const
        {
            return {vshlq_n_s32(v, N)};
        }

        template <int N>
        I32 shr() const
        {
            return {vshrq_n_s32(v, N)};
        }

        I32 swapBytes() const
        {
            return {vreinterpretq_s32_u8(vrev32q_u8(vreinterpretq_u8_s32(v)))};
        }

        static I32 fromUnsigned(U32 a) { return {vreinterpretq_s32_u32(a.v)}; }
        U32 asUnsigned() const { return {vreinterpretq_u32_s32(v)}; }

        bool allSet() const { return vmaxvq_s32(v) < 0; }

        static I32 broadcast(std::int32_t x) { return {vdupq_n_s32(x)}; }

        int32x4_t v;
        static constexpr int lanes = 4;
    };

    // Four float lanes (128-bit). Comparisons are ordered and yield I32 masks.
    // truncate saturates where cvttps gives INT32_MIN, which is why the
    // kernels only convert values already known to be in range.
    struct F32
    {
        F32 operator+(F32 o) const { return {vaddq_f32(v, o.v)}; }
        F32 operator-(F32 o) const { return {vsubq_f32(v, o.v)}; }
        F32 operator*(F32 o) const { return {roundedAlone(vmulq_f32(v, o.v))}; }
        F32 operator/(F32 o) const { return {vdivq_f32(v, o.v)}; }

        I32 lessThan(F32 o) const { return mask(vcltq_f32(v, o.v)); }
        I32 lessEqual(F32 o) const { return mask(vcleq_f32(v, o.v)); }
        I32 equals(F32 o) const { return mask(vceqq_f32(v, o.v)); }
        I32 isNaN() const { return mask(vmvnq_u32(vceqq_f32(v, v))); }

        I32 bits() const { return {vreinterpretq_s32_f32(v)}; }
        I32 truncate() const { return {vcvtq_s32_f32(v)}; }
        I32 roundToInt() const { return {vcvtnq_s32_f32(v)}; }

        F32 clamp(F32 low, F32 high) const
        {
            return {vminq_f32(vmaxq_f32(v, low.v), high.v)};
        }

        F32 repeatLow() const { return {vzip1q_f32(v, v)}; }
        F32 repeatHigh() const { return {vzip2q_f32(v, v)}; }

        static F32 fromBits(I32 a) { return {vreinterpretq_f32_s32(a.v)}; }
        static F32 fromInt(I32 a) { return {vcvtq_f32_s32(a.v)}; }

        static F32 select(I32 mask, F32 ifTrue, F32 ifFalse)
        {
            return {vbslq_f32(vreinterpretq_u32_s32(mask.v), ifTrue.v, ifFalse.v)};
        }

        static F32 broadcast(float x) { return {vdupq_n_f32(x)}; }
        static F32 load(const float* p) { return {vld1q_f32(p)}; }
        static void store(float* p, F32 a) { vst1q_f32(p, a.v); }

        static I32 mask(uint32x4_t m) { return {vreinterpretq_s32_u32(m)}; }

        float32x4_t v;
        static constexpr int lanes = 4;
    };

    // One binary16 value for each lane of F32. fcvtl and fcvtn are part of the
    // base instruction set and ignore the flush-to-zero mode where it could show.
    struct Halves
    {
        static Halves load(const std::uint16_t* p) { return {vld1_u16(p)}; }

        // The upper 16 bits of each word are ignored.
        static Halves load(const std::uint32_t* p)
        {
            return {vmovn_u32(vld1q_u32(p))};
        }

        static void store(std::uint16_t* p, Halves a) { vst1_u16(p, a.v); }

        // fcvtl sets the quiet bit of a signalling NaN, which this clears again.
        F32 widen() const
        {
            const auto top = vand_u16(v, vdup_n_u16(0x7e00));
            const auto notQuiet = vceq_u16(top, vdup_n_u16(0x7c00));
            const auto quietBit =
                vshll_n_u16(vand_u16(notQuiet, vdup_n_u16(0x40)), 16);
            const auto converted = vreinterpretq_u32_f32(convert());
            return {vreinterpretq_f32_u32(vbicq_u32(converted, quietBit))};
        }

        static Halves narrow(F32 a)
        {
            return {vreinterpret_u16_f16(vcvt_f16_f32(a.v))};
        }

        // narrow leaves no signalling NaN.
        static F32 round(F32 a) { return {narrow(a).convert()}; }

        float32x4_t convert() const { return vcvt_f32_f16(vreinterpret_f16_u16(v)); }

        uint16x4_t v;
        static constexpr int lanes = 4;
    };

    // An out-of-range index makes tbl write a zero.
    struct Pcm
    {
        static I32 load16(const std::uint8_t* p)
        {
            const auto halves = vreinterpret_s16_u8(vld1_u8(p));
            return {vshll_n_s16(halves, 16)};
        }

        static I32 load24(const std::uint8_t* p)
        {
            static constexpr std::uint8_t order[16] = {
                255, 0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11};
            return {vreinterpretq_s32_u8(vqtbl1q_u8(vld1q_u8(p), vld1q_u8(order)))};
        }

        static I32 load32(const std::uint8_t* p)
        {
            return I32::fromUnsigned(U32::load(p));
        }

        static void store16(std::uint8_t* p, I32 a)
        {
            vst1_u8(p, vreinterpret_u8_s16(vshrn_n_s32(a.v, 16)));
        }

        static void store24(std::uint8_t* p, I32 a)
        {
            static constexpr std::uint8_t order[16] = {
                1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 255, 255, 255, 255};
            vst1q_u8(p, vqtbl1q_u8(vreinterpretq_u8_s32(a.v), vld1q_u8(order)));
        }

        static void store32(std::uint8_t* p, I32 a)
        {
            U32::store(p, a.asUnsigned());
        }
    };

    struct Stereo
    {
        static Stereo load(const float* p)
        {
            const auto first = vld1q_f32(p);
            const auto second = vld1q_f32(p + 4);
            return {{vuzp1q_f32(first, second)}, {vuzp2q_f32(first, second)}};
        }

        static void store(float* p, const Stereo& a)
        {
            vst1q_f32(p, vzip1q_f32(a.left.v, a.right.v));
            vst1q_f32(p + 4, vzip2q_f32(a.left.v, a.right.v));
        }

        F32 left;
        F32 right;
    };

    // Four double lanes, in two registers.
    struct F64
    {
        F64 operator+(F64 o) const
        {
            return {vaddq_f64(low, o.low), vaddq_f64(high, o.high)};
        }

        F64 operator-(F64 o) const
        {
            return {vsubq_f64(low, o.low), vsubq_f64(high, o.high)};
        }

        F64 operator*(F64 o) const
        {
            return {roundedAlone(vmulq_f64(low, o.low)),
                    roundedAlone(vmulq_f64(high, o.high))};
        }

        F64 operator/(F64 o) const
        {
            return {vdivq_f64(low, o.low), vdivq_f64(high, o.high)};
        }

        static F64 broadcast(double x) { return {vdupq_n_f64(x), vdupq_n_f64(x)}; }

        static F64 widen(F32 a)
        {
            return {vcvt_f64_f32(vget_low_f32(a.v)), vcvt_high_f64_f32(a.v)};
        }

        F32 narrow() const { return {vcvt_high_f32_f64(vcvt_f32_f64(low), high)}; }

        F64 wholePart() const { return {vrndq_f64(low), vrndq_f64(high)}; }

        I32 roundToInt() const
        {
            return {vmovn_high_s64(vmovn_s64(vcvtnq_s64_f64(low)),
                                   vcvtnq_s64_f64(high))};
        }

        float64x2_t low;
        float64x2_t high;
        static constexpr int lanes = 4;
    };

    struct Neighbours
    {
        static Neighbours load(const float* p, F64 positions)
        {
            const auto first = loadTwoPairs(p, vcvtq_s64_f64(positions.low));
            const auto second = loadTwoPairs(p, vcvtq_s64_f64(positions.high));
            return {{vuzp1q_f32(first, second)}, {vuzp2q_f32(first, second)}};
        }

        static float32x4_t loadTwoPairs(const float* p, int64x2_t indices)
        {
            return vcombine_f32(vld1_f32(p + vgetq_lane_s64(indices, 0)),
                                vld1_f32(p + vgetq_lane_s64(indices, 1)));
        }

        F32 at;
        F32 next;
    };
};

} // namespace
} // namespace esimd::backend

#endif
