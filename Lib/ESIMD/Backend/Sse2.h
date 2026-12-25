#pragma once

#include "../Common.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <emmintrin.h>

// SSE2 backend. SSE2 is part of the x86-64 baseline, so this header needs no
// special compile flag and lives in the ordinary (un-flagged) translation unit.
namespace esimd::backend
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

struct Sse2
{
    // Sixteen byte lanes (128-bit). Comparisons yield all-ones / all-zeros.
    struct U8
    {
        U8 operator&(U8 o) const { return {_mm_and_si128(v, o.v)}; }
        U8 operator|(U8 o) const { return {_mm_or_si128(v, o.v)}; }
        U8 operator~() const { return {_mm_xor_si128(v, _mm_set1_epi32(-1))}; }

        U8 equals(U8 o) const { return {_mm_cmpeq_epi8(v, o.v)}; }

        // Unsigned this < o. SSE2 only compares bytes as signed, so flip the
        // sign bit of both sides first: that maps unsigned order onto signed.
        U8 lessThan(U8 o) const
        {
            const auto flip = _mm_set1_epi8(static_cast<char>(0x80));
            return {
                _mm_cmplt_epi8(_mm_xor_si128(v, flip), _mm_xor_si128(o.v, flip))};
        }

        static U8 broadcast(std::uint8_t x)
        {
            return {_mm_set1_epi8(static_cast<char>(x))};
        }

        static U8 load(const std::uint8_t* p)
        {
            return {_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))};
        }

        // One bit per lane, set where the lane is all-ones. The lanes must be
        // comparison results (all-ones or all-zeros).
        std::uint32_t bitmask() const
        {
            return static_cast<std::uint32_t>(_mm_movemask_epi8(v));
        }

        __m128i v;
        static constexpr int lanes = 16;
    };

    // Four unsigned 32-bit lanes (128-bit).
    struct U32
    {
        U32 operator&(U32 o) const { return {_mm_and_si128(v, o.v)}; }
        U32 operator|(U32 o) const { return {_mm_or_si128(v, o.v)}; }

        template <int N>
        U32 shl() const
        {
            return {_mm_slli_epi32(v, N)};
        }

        template <int N>
        U32 shr() const
        {
            return {_mm_srli_epi32(v, N)};
        }

        U32 minBytes(U32 o) const { return {_mm_min_epu8(v, o.v)}; }
        U32 multiplyHalves(U32 o) const { return {_mm_mullo_epi16(v, o.v)}; }

        U32 repeatTopByte() const
        {
            const auto single = shr<24>();
            const auto pair = single | single.shl<8>();
            return pair | pair.shl<16>();
        }

        bool allEqual(U32 o) const
        {
            return _mm_movemask_epi8(_mm_cmpeq_epi32(v, o.v)) == 0xFFFF;
        }

        static U32 broadcast(std::uint32_t x)
        {
            return {_mm_set1_epi32(static_cast<int>(x))};
        }

        static U32 load(const std::uint8_t* p)
        {
            return {_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))};
        }

        static U32 loadBytes(const std::uint8_t* p)
        {
            int packed;
            std::memcpy(&packed, p, sizeof(packed));
            const auto zero = _mm_setzero_si128();
            const auto words = _mm_unpacklo_epi8(_mm_cvtsi32_si128(packed), zero);
            return {_mm_unpacklo_epi16(words, zero)};
        }

        static U32 loadHalves(const std::uint8_t* p)
        {
            const auto halves = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
            return {_mm_unpacklo_epi16(halves, _mm_setzero_si128())};
        }

        static void store(std::uint8_t* p, U32 a)
        {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a.v);
        }

        __m128i v;
        static constexpr int lanes = 4;
    };

    static int floorToInt(float x) { return static_cast<int>(std::floor(x)); }

    // One RGBA pixel, its four channels held as floats (128-bit).
    struct F4
    {
        F4 operator+(F4 o) const { return {_mm_add_ps(v, o.v)}; }
        F4 operator-(F4 o) const { return {_mm_sub_ps(v, o.v)}; }
        F4 operator*(F4 o) const { return {_mm_mul_ps(v, o.v)}; }

        static F4 broadcast(float x) { return {_mm_set1_ps(x)}; }
        static F4 broadcastPerPixel(float x) { return broadcast(x); }

        // Load four packed bytes (one RGBA pixel) and widen to four floats.
        static F4 loadPixels(const std::uint8_t* p)
        {
            int packed;
            std::memcpy(&packed, p, 4);
            const auto bytes = _mm_cvtsi32_si128(packed);
            const auto zero = _mm_setzero_si128();
            const auto words = _mm_unpacklo_epi8(bytes, zero);
            const auto dwords = _mm_unpacklo_epi16(words, zero);
            return {_mm_cvtepi32_ps(dwords)};
        }

        // Round each (non-negative) lane with truncate(v + 0.5f), the rule Scalar
        // sets, saturate to [0, 255], and store the four bytes.
        static void storePixels(std::uint8_t* out, F4 a)
        {
            const auto rounded =
                _mm_cvttps_epi32(_mm_add_ps(a.v, _mm_set1_ps(0.5f)));
            const auto words = _mm_packs_epi32(rounded, rounded);
            const auto bytes = _mm_packus_epi16(words, words);
            const int packed = _mm_cvtsi128_si32(bytes);
            std::memcpy(out, &packed, 4);
        }

        __m128 v;
        static constexpr int pixels = 1;
    };

    // Four signed 32-bit lanes (128-bit), the integer companion of F32.
    struct I32
    {
        I32 operator+(I32 o) const { return {_mm_add_epi32(v, o.v)}; }
        I32 operator-(I32 o) const { return {_mm_sub_epi32(v, o.v)}; }
        I32 operator&(I32 o) const { return {_mm_and_si128(v, o.v)}; }
        I32 operator|(I32 o) const { return {_mm_or_si128(v, o.v)}; }
        I32 operator^(I32 o) const { return {_mm_xor_si128(v, o.v)}; }

        template <int N>
        I32 shl() const
        {
            return {_mm_slli_epi32(v, N)};
        }

        template <int N>
        I32 shr() const
        {
            return {_mm_srai_epi32(v, N)};
        }

        static I32 fromUnsigned(U32 a) { return {a.v}; }
        U32 asUnsigned() const { return {v}; }

        bool allSet() const { return _mm_movemask_ps(_mm_castsi128_ps(v)) == 0xF; }

        static I32 broadcast(std::int32_t x) { return {_mm_set1_epi32(x)}; }

        __m128i v;
        static constexpr int lanes = 4;
    };

    // Four float lanes (128-bit). Comparisons are ordered and yield I32 masks.
    struct F32
    {
        F32 operator+(F32 o) const { return {_mm_add_ps(v, o.v)}; }
        F32 operator-(F32 o) const { return {_mm_sub_ps(v, o.v)}; }
        F32 operator*(F32 o) const { return {_mm_mul_ps(v, o.v)}; }
        F32 operator/(F32 o) const { return {_mm_div_ps(v, o.v)}; }

        I32 lessThan(F32 o) const { return mask(_mm_cmplt_ps(v, o.v)); }
        I32 lessEqual(F32 o) const { return mask(_mm_cmple_ps(v, o.v)); }
        I32 equals(F32 o) const { return mask(_mm_cmpeq_ps(v, o.v)); }
        I32 isNaN() const { return mask(_mm_cmpunord_ps(v, v)); }

        I32 bits() const { return {_mm_castps_si128(v)}; }
        I32 truncate() const { return {_mm_cvttps_epi32(v)}; }

        F32 clamp(F32 low, F32 high) const
        {
            return {_mm_min_ps(high.v, _mm_max_ps(low.v, v))};
        }

        F32 repeatLow() const { return {_mm_unpacklo_ps(v, v)}; }
        F32 repeatHigh() const { return {_mm_unpackhi_ps(v, v)}; }

        static F32 fromBits(I32 a) { return {_mm_castsi128_ps(a.v)}; }
        static F32 fromInt(I32 a) { return {_mm_cvtepi32_ps(a.v)}; }

        static F32 select(I32 mask, F32 ifTrue, F32 ifFalse)
        {
            const auto m = _mm_castsi128_ps(mask.v);
            return {_mm_or_ps(_mm_and_ps(m, ifTrue.v), _mm_andnot_ps(m, ifFalse.v))};
        }

        static F32 broadcast(float x) { return {_mm_set1_ps(x)}; }
        static F32 load(const float* p) { return {_mm_loadu_ps(p)}; }
        static void store(float* p, F32 a) { _mm_storeu_ps(p, a.v); }

        static I32 mask(__m128 m) { return {_mm_castps_si128(m)}; }

        __m128 v;
        static constexpr int lanes = 4;
    };

    // Four double lanes, in two registers.
    struct F64
    {
        F64 operator+(F64 o) const
        {
            return {_mm_add_pd(low, o.low), _mm_add_pd(high, o.high)};
        }

        F64 operator-(F64 o) const
        {
            return {_mm_sub_pd(low, o.low), _mm_sub_pd(high, o.high)};
        }

        F64 operator*(F64 o) const
        {
            return {_mm_mul_pd(low, o.low), _mm_mul_pd(high, o.high)};
        }

        F64 operator/(F64 o) const
        {
            return {_mm_div_pd(low, o.low), _mm_div_pd(high, o.high)};
        }

        static F64 broadcast(double x) { return {_mm_set1_pd(x), _mm_set1_pd(x)}; }

        static F64 widen(F32 a)
        {
            return {_mm_cvtps_pd(a.v), _mm_cvtps_pd(_mm_movehl_ps(a.v, a.v))};
        }

        F32 narrow() const
        {
            return {_mm_movelh_ps(_mm_cvtpd_ps(low), _mm_cvtpd_ps(high))};
        }

        __m128d low;
        __m128d high;
        static constexpr int lanes = 4;
    };
};

} // namespace
} // namespace esimd::backend

#endif
