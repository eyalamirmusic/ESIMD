#pragma once

#include "../Common.h"

#if defined(__wasm_simd128__)

#include <wasm_simd128.h>

// WebAssembly SIMD128 backend (128-bit). A wasm module cannot probe for SIMD at
// runtime -- one with SIMD opcodes fails validation on an engine without them
// -- so this is the baseline of a build compiled with -msimd128 and is never
// dispatched to. Standard SIMD128 only: the relaxed-SIMD operations are
// implementation-defined and would break bit-exactness.
namespace esimd::backend
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

struct Wasm
{
    // Sixteen byte lanes (128-bit). Comparisons yield all-ones / all-zeros.
    struct U8
    {
        U8 operator&(U8 o) const { return {wasm_v128_and(v, o.v)}; }
        U8 operator|(U8 o) const { return {wasm_v128_or(v, o.v)}; }
        U8 operator~() const { return {wasm_v128_not(v)}; }

        U8 equals(U8 o) const { return {wasm_i8x16_eq(v, o.v)}; }

        // Unsigned this < o.
        U8 lessThan(U8 o) const { return {wasm_u8x16_lt(v, o.v)}; }

        static U8 broadcast(std::uint8_t x) { return {wasm_u8x16_splat(x)}; }
        static U8 load(const std::uint8_t* p) { return {wasm_v128_load(p)}; }
        static void store(std::uint8_t* p, U8 a) { wasm_v128_store(p, a.v); }

        // Moves each channel of every second pixel next to the same channel of
        // the pixel before it.
        template <int PixelBytes>
        U8 pairChannels() const
        {
            static_assert(PixelBytes == 1 || PixelBytes == 2 || PixelBytes == 4);

            if constexpr (PixelBytes == 1)
                return *this;
            else if constexpr (PixelBytes == 2)
                return {wasm_i8x16_shuffle(
                    v, v, 0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15)};
            else
                return {wasm_i8x16_shuffle(
                    v, v, 0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15)};
        }

        template <int PixelBytes>
        static v128_t blockAverages(const std::uint8_t* top,
                                    const std::uint8_t* bottom)
        {
            const auto topPairs = load(top).template pairChannels<PixelBytes>();
            const auto bottomPairs =
                load(bottom).template pairChannels<PixelBytes>();
            const auto sums =
                wasm_i16x8_add(wasm_u16x8_extadd_pairwise_u8x16(topPairs.v),
                               wasm_u16x8_extadd_pairwise_u8x16(bottomPairs.v));
            return wasm_u16x8_shr(wasm_i16x8_add(sums, wasm_i16x8_splat(2)), 2);
        }

        template <int PixelBytes>
        static U8 averageBlocks(const std::uint8_t* top, const std::uint8_t* bottom)
        {
            return {wasm_u8x16_narrow_i16x8(
                blockAverages<PixelBytes>(top, bottom),
                blockAverages<PixelBytes>(top + lanes, bottom + lanes))};
        }

        // One bit per lane, set where the lane is all-ones. The lanes must be
        // comparison results (all-ones or all-zeros).
        std::uint32_t bitmask() const
        {
            return static_cast<std::uint32_t>(wasm_i8x16_bitmask(v));
        }

        v128_t v;
        static constexpr int lanes = 16;
    };

    // Four unsigned 32-bit lanes (128-bit).
    struct U32
    {
        U32 operator&(U32 o) const { return {wasm_v128_and(v, o.v)}; }
        U32 operator|(U32 o) const { return {wasm_v128_or(v, o.v)}; }
        U32 operator^(U32 o) const { return {wasm_v128_xor(v, o.v)}; }

        template <int N>
        U32 shl() const
        {
            return {wasm_i32x4_shl(v, N)};
        }

        template <int N>
        U32 shr() const
        {
            return {wasm_u32x4_shr(v, N)};
        }

        U32 minBytes(U32 o) const { return {wasm_u8x16_min(v, o.v)}; }
        U32 multiplyHalves(U32 o) const { return {wasm_i16x8_mul(v, o.v)}; }

        U32 repeatTopByte() const
        {
            return {wasm_i8x16_shuffle(
                v, v, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15)};
        }

        bool allEqual(U32 o) const
        {
            return wasm_i32x4_all_true(wasm_i32x4_eq(v, o.v));
        }

        static U32 broadcast(std::uint32_t x) { return {wasm_u32x4_splat(x)}; }
        static U32 load(const std::uint8_t* p) { return {wasm_v128_load(p)}; }

        static U32 loadBytes(const std::uint8_t* p)
        {
            const auto words = wasm_u16x8_extend_low_u8x16(wasm_v128_load32_zero(p));
            return {wasm_u32x4_extend_low_u16x8(words)};
        }

        static U32 loadHalves(const std::uint8_t* p)
        {
            return {wasm_u32x4_load16x4(p)};
        }

        static void store(std::uint8_t* p, U32 a) { wasm_v128_store(p, a.v); }

        static void storeHalves(std::uint8_t* p, U32 a)
        {
            wasm_v128_store64_lane(p, wasm_u16x8_narrow_i32x4(a.v, a.v), 0);
        }

        v128_t v;
        static constexpr int lanes = 4;
    };

    static int floorToInt(float x) { return static_cast<int>(std::floor(x)); }

    // One RGBA pixel, its four channels held as floats (128-bit).
    struct F4
    {
        F4 operator+(F4 o) const { return {wasm_f32x4_add(v, o.v)}; }
        F4 operator-(F4 o) const { return {wasm_f32x4_sub(v, o.v)}; }
        F4 operator*(F4 o) const { return {wasm_f32x4_mul(v, o.v)}; }

        static F4 broadcast(float x) { return {wasm_f32x4_splat(x)}; }
        static F4 broadcastPerPixel(float x) { return broadcast(x); }

        // Load four packed bytes (one RGBA pixel) and widen to four floats.
        static F4 loadPixels(const std::uint8_t* p)
        {
            const auto bytes = wasm_v128_load32_zero(p);
            const auto words = wasm_u16x8_extend_low_u8x16(bytes);
            return {wasm_f32x4_convert_u32x4(wasm_u32x4_extend_low_u16x8(words))};
        }

        // Round each (non-negative) lane with truncate(v + 0.5f), the rule Scalar
        // sets, saturate to [0, 255], and store the four bytes. The narrowing
        // pair is SSE2's packs/packus: signed to 16 bits, then to unsigned 8.
        static void storePixels(std::uint8_t* out, F4 a)
        {
            const auto rounded = wasm_i32x4_trunc_sat_f32x4(
                wasm_f32x4_add(a.v, wasm_f32x4_splat(0.5f)));
            const auto words = wasm_i16x8_narrow_i32x4(rounded, rounded);
            const auto bytes = wasm_u8x16_narrow_i16x8(words, words);
            wasm_v128_store32_lane(out, bytes, 0);
        }

        v128_t v;
        static constexpr int pixels = 1;
    };

    // Four signed 32-bit lanes (128-bit), the integer companion of F32.
    struct I32
    {
        I32 operator+(I32 o) const { return {wasm_i32x4_add(v, o.v)}; }
        I32 operator-(I32 o) const { return {wasm_i32x4_sub(v, o.v)}; }
        I32 operator&(I32 o) const { return {wasm_v128_and(v, o.v)}; }
        I32 operator|(I32 o) const { return {wasm_v128_or(v, o.v)}; }
        I32 operator^(I32 o) const { return {wasm_v128_xor(v, o.v)}; }

        template <int N>
        I32 shl() const
        {
            return {wasm_i32x4_shl(v, N)};
        }

        template <int N>
        I32 shr() const
        {
            return {wasm_i32x4_shr(v, N)};
        }

        I32 swapBytes() const
        {
            return {wasm_i8x16_shuffle(
                v, v, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)};
        }

        static I32 fromUnsigned(U32 a) { return {a.v}; }
        U32 asUnsigned() const { return {v}; }

        bool allSet() const { return wasm_i32x4_all_true(v); }

        static I32 broadcast(std::int32_t x) { return {wasm_i32x4_splat(x)}; }

        v128_t v;
        static constexpr int lanes = 4;
    };

    // Four float lanes (128-bit). Comparisons are ordered and yield I32 masks.
    // truncate saturates (and gives 0 for NaN) where cvttps gives INT32_MIN,
    // which is why the kernels only convert values already known to be in
    // range. There is deliberately no min/max: wasm's f32x4.min/max propagate
    // NaN where SSE's return the second operand, and pmin/pmax are SSE's rule
    // but not NEON's. clamp may use them, as it leaves its NaN result open.
    struct F32
    {
        F32 operator+(F32 o) const { return {wasm_f32x4_add(v, o.v)}; }
        F32 operator-(F32 o) const { return {wasm_f32x4_sub(v, o.v)}; }
        F32 operator*(F32 o) const { return {wasm_f32x4_mul(v, o.v)}; }
        F32 operator/(F32 o) const { return {wasm_f32x4_div(v, o.v)}; }

        I32 lessThan(F32 o) const { return {wasm_f32x4_lt(v, o.v)}; }
        I32 lessEqual(F32 o) const { return {wasm_f32x4_le(v, o.v)}; }
        I32 equals(F32 o) const { return {wasm_f32x4_eq(v, o.v)}; }
        I32 isNaN() const { return {wasm_f32x4_ne(v, v)}; }

        I32 bits() const { return {v}; }
        I32 truncate() const { return {wasm_i32x4_trunc_sat_f32x4(v)}; }

        I32 roundToInt() const
        {
            return {wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(v))};
        }

        F32 clamp(F32 low, F32 high) const
        {
            return {wasm_f32x4_pmin(wasm_f32x4_pmax(v, low.v), high.v)};
        }

        F32 repeatLow() const { return {wasm_i32x4_shuffle(v, v, 0, 0, 1, 1)}; }
        F32 repeatHigh() const { return {wasm_i32x4_shuffle(v, v, 2, 2, 3, 3)}; }

        static F32 fromBits(I32 a) { return {a.v}; }
        static F32 fromInt(I32 a) { return {wasm_f32x4_convert_i32x4(a.v)}; }

        static F32 select(I32 mask, F32 ifTrue, F32 ifFalse)
        {
            return {wasm_v128_bitselect(ifTrue.v, ifFalse.v, mask.v)};
        }

        static F32 broadcast(float x) { return {wasm_f32x4_splat(x)}; }
        static F32 load(const float* p) { return {wasm_v128_load(p)}; }
        static void store(float* p, F32 a) { wasm_v128_store(p, a.v); }

        v128_t v;
        static constexpr int lanes = 4;
    };

    // Byte 16 of the shuffles is the first of the zero vector.
    struct Pcm
    {
        static I32 load16(const std::uint8_t* p)
        {
            return {wasm_i32x4_shl(wasm_u32x4_load16x4(p), 16)};
        }

        static I32 load24(const std::uint8_t* p)
        {
            const auto zero = wasm_i32x4_splat(0);
            return {wasm_i8x16_shuffle(wasm_v128_load(p),
                                       zero,
                                       16,
                                       0,
                                       1,
                                       2,
                                       16,
                                       3,
                                       4,
                                       5,
                                       16,
                                       6,
                                       7,
                                       8,
                                       16,
                                       9,
                                       10,
                                       11)};
        }

        static I32 load32(const std::uint8_t* p)
        {
            return I32::fromUnsigned(U32::load(p));
        }

        static void store16(std::uint8_t* p, I32 a)
        {
            const auto halves = wasm_i32x4_shr(a.v, 16);
            wasm_v128_store64_lane(p, wasm_i16x8_narrow_i32x4(halves, halves), 0);
        }

        static void store24(std::uint8_t* p, I32 a)
        {
            const auto zero = wasm_i32x4_splat(0);
            wasm_v128_store(p,
                            wasm_i8x16_shuffle(a.v,
                                               zero,
                                               1,
                                               2,
                                               3,
                                               5,
                                               6,
                                               7,
                                               9,
                                               10,
                                               11,
                                               13,
                                               14,
                                               15,
                                               16,
                                               16,
                                               16,
                                               16));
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
            const auto first = wasm_v128_load(p);
            const auto second = wasm_v128_load(p + 4);
            return {{wasm_i32x4_shuffle(first, second, 0, 2, 4, 6)},
                    {wasm_i32x4_shuffle(first, second, 1, 3, 5, 7)}};
        }

        static void store(float* p, const Stereo& a)
        {
            const auto left = a.left.v;
            const auto right = a.right.v;
            wasm_v128_store(p, wasm_i32x4_shuffle(left, right, 0, 4, 1, 5));
            wasm_v128_store(p + 4, wasm_i32x4_shuffle(left, right, 2, 6, 3, 7));
        }

        F32 left;
        F32 right;
    };

    // Four double lanes, in two vectors.
    struct F64
    {
        F64 operator+(F64 o) const
        {
            return {wasm_f64x2_add(low, o.low), wasm_f64x2_add(high, o.high)};
        }

        F64 operator-(F64 o) const
        {
            return {wasm_f64x2_sub(low, o.low), wasm_f64x2_sub(high, o.high)};
        }

        F64 operator*(F64 o) const
        {
            return {wasm_f64x2_mul(low, o.low), wasm_f64x2_mul(high, o.high)};
        }

        F64 operator/(F64 o) const
        {
            return {wasm_f64x2_div(low, o.low), wasm_f64x2_div(high, o.high)};
        }

        static F64 broadcast(double x)
        {
            return {wasm_f64x2_splat(x), wasm_f64x2_splat(x)};
        }

        static F64 widen(F32 a)
        {
            return {
                wasm_f64x2_promote_low_f32x4(a.v),
                wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(a.v, a.v, 1, 1))};
        }

        F32 narrow() const
        {
            return {wasm_i64x2_shuffle(wasm_f32x4_demote_f64x2_zero(low),
                                       wasm_f32x4_demote_f64x2_zero(high),
                                       0,
                                       2)};
        }

        F64 wholePart() const
        {
            return {wasm_f64x2_trunc(low), wasm_f64x2_trunc(high)};
        }

        I32 roundToInt() const
        {
            return {wasm_i64x2_shuffle(
                wasm_i32x4_trunc_sat_f64x2_zero(wasm_f64x2_nearest(low)),
                wasm_i32x4_trunc_sat_f64x2_zero(wasm_f64x2_nearest(high)),
                0,
                2)};
        }

        v128_t low;
        v128_t high;
        static constexpr int lanes = 4;
    };

    struct Neighbours
    {
        static Neighbours load(const float* p, F64 positions)
        {
            const auto first =
                loadTwoPairs(p, wasm_i32x4_trunc_sat_f64x2_zero(positions.low));
            const auto second =
                loadTwoPairs(p, wasm_i32x4_trunc_sat_f64x2_zero(positions.high));
            return {{wasm_i32x4_shuffle(first, second, 0, 2, 4, 6)},
                    {wasm_i32x4_shuffle(first, second, 1, 3, 5, 7)}};
        }

        // The pairs at the indices in the two low lanes.
        static v128_t loadTwoPairs(const float* p, v128_t indices)
        {
            const auto* first = p + wasm_i32x4_extract_lane(indices, 0);
            const auto* second = p + wasm_i32x4_extract_lane(indices, 1);
            return wasm_v128_load64_lane(second, wasm_v128_load64_zero(first), 1);
        }

        F32 at;
        F32 next;
    };
};

} // namespace
} // namespace esimd::backend

#endif
