#pragma once

#include "../Common.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

// AVX2 backend (256-bit). In the library, only ever compiled inside Tu/Avx2.cpp,
// which carries the -mavx2/-mfma (or /arch:AVX2) flag and is reached only through
// the runtime dispatcher when the CPU supports AVX2 + FMA. Tests/Avx2Source.cpp
// includes it too, under the same flags and the same check.
namespace esimd::backend
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

struct Avx2
{
    // Thirty-two byte lanes (256-bit). Comparisons yield all-ones / all-zeros.
    struct U8
    {
        U8 operator&(U8 o) const { return {_mm256_and_si256(v, o.v)}; }
        U8 operator|(U8 o) const { return {_mm256_or_si256(v, o.v)}; }

        U8 operator~() const { return {_mm256_xor_si256(v, _mm256_set1_epi32(-1))}; }

        U8 equals(U8 o) const { return {_mm256_cmpeq_epi8(v, o.v)}; }

        // Unsigned this < o, via the same sign-bit flip as SSE2 (AVX2 has only
        // the signed greater-than, so the operands swap).
        U8 lessThan(U8 o) const
        {
            const auto flip = _mm256_set1_epi8(static_cast<char>(0x80));
            return {_mm256_cmpgt_epi8(_mm256_xor_si256(o.v, flip),
                                      _mm256_xor_si256(v, flip))};
        }

        static U8 broadcast(std::uint8_t x)
        {
            return {_mm256_set1_epi8(static_cast<char>(x))};
        }

        static U8 load(const std::uint8_t* p)
        {
            return {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))};
        }

        // One bit per lane, set where the lane is all-ones. The lanes must be
        // comparison results (all-ones or all-zeros).
        std::uint32_t bitmask() const
        {
            return static_cast<std::uint32_t>(_mm256_movemask_epi8(v));
        }

        __m256i v;
        static constexpr int lanes = 32;
    };

    // Eight unsigned 32-bit lanes (256-bit).
    struct U32
    {
        U32 operator&(U32 o) const { return {_mm256_and_si256(v, o.v)}; }
        U32 operator|(U32 o) const { return {_mm256_or_si256(v, o.v)}; }

        template <int N>
        U32 shl() const
        {
            return {_mm256_slli_epi32(v, N)};
        }

        template <int N>
        U32 shr() const
        {
            return {_mm256_srli_epi32(v, N)};
        }

        U32 minBytes(U32 o) const { return {_mm256_min_epu8(v, o.v)}; }
        U32 multiplyHalves(U32 o) const { return {_mm256_mullo_epi16(v, o.v)}; }

        U32 repeatTopByte() const
        {
            const auto topBytes = _mm256_set_epi32(0x0F0F0F0F,
                                                   0x0B0B0B0B,
                                                   0x07070707,
                                                   0x03030303,
                                                   0x0F0F0F0F,
                                                   0x0B0B0B0B,
                                                   0x07070707,
                                                   0x03030303);
            return {_mm256_shuffle_epi8(v, topBytes)};
        }

        bool allEqual(U32 o) const
        {
            return _mm256_movemask_epi8(_mm256_cmpeq_epi32(v, o.v)) == -1;
        }

        static U32 broadcast(std::uint32_t x)
        {
            return {_mm256_set1_epi32(static_cast<int>(x))};
        }

        static U32 load(const std::uint8_t* p)
        {
            return {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))};
        }

        static U32 loadBytes(const std::uint8_t* p)
        {
            return {_mm256_cvtepu8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)))};
        }

        static U32 loadHalves(const std::uint8_t* p)
        {
            return {_mm256_cvtepu16_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))};
        }

        static void store(std::uint8_t* p, U32 a)
        {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a.v);
        }

        __m256i v;
        static constexpr int lanes = 8;
    };

    // SSE4.1's floor, since std::floor may not be called here; see Bits.h.
    static int floorToInt(float x)
    {
        const auto v = _mm_set_ss(x);
        return _mm_cvttss_si32(_mm_floor_ss(v, v));
    }

    // Two RGBA pixels, their channels held as floats (256-bit): the first pixel in
    // the low half, the second in the high half. No FMA, as in F32.
    struct F4
    {
        F4 operator+(F4 o) const { return {_mm256_add_ps(v, o.v)}; }
        F4 operator-(F4 o) const { return {_mm256_sub_ps(v, o.v)}; }
        F4 operator*(F4 o) const { return {_mm256_mul_ps(v, o.v)}; }

        static F4 broadcast(float x) { return {_mm256_set1_ps(x)}; }

        static F4 broadcastPerPixel(float a, float b)
        {
            const auto pair = _mm_unpacklo_ps(_mm_set_ss(a), _mm_set_ss(b));
            return {
                _mm256_permutevar8x32_ps(_mm256_castps128_ps256(pair),
                                         _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1))};
        }

        // Load four packed bytes (one RGBA pixel) from each address and widen to
        // eight floats.
        static F4 loadPixels(const std::uint8_t* a, const std::uint8_t* b)
        {
            int packedA;
            int packedB;
            std::memcpy(&packedA, a, 4);
            std::memcpy(&packedB, b, 4);
            const auto bytes =
                _mm_insert_epi32(_mm_cvtsi32_si128(packedA), packedB, 1);
            return {_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes))};
        }

        // Round each (non-negative) lane with truncate(v + 0.5f), the rule Scalar
        // sets, saturate to [0, 255], and store the eight bytes.
        static void storePixels(std::uint8_t* out, F4 a)
        {
            const auto rounded =
                _mm256_cvttps_epi32(_mm256_add_ps(a.v, _mm256_set1_ps(0.5f)));
            const auto words = _mm_packs_epi32(_mm256_castsi256_si128(rounded),
                                               _mm256_extracti128_si256(rounded, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out),
                             _mm_packus_epi16(words, words));
        }

        __m256 v;
        static constexpr int pixels = 2;
    };

    // Eight signed 32-bit lanes (256-bit), the integer companion of F32.
    struct I32
    {
        I32 operator+(I32 o) const { return {_mm256_add_epi32(v, o.v)}; }
        I32 operator-(I32 o) const { return {_mm256_sub_epi32(v, o.v)}; }
        I32 operator&(I32 o) const { return {_mm256_and_si256(v, o.v)}; }
        I32 operator|(I32 o) const { return {_mm256_or_si256(v, o.v)}; }
        I32 operator^(I32 o) const { return {_mm256_xor_si256(v, o.v)}; }

        template <int N>
        I32 shl() const
        {
            return {_mm256_slli_epi32(v, N)};
        }

        template <int N>
        I32 shr() const
        {
            return {_mm256_srai_epi32(v, N)};
        }

        static I32 fromUnsigned(U32 a) { return {a.v}; }
        U32 asUnsigned() const { return {v}; }

        bool allSet() const
        {
            return _mm256_movemask_ps(_mm256_castsi256_ps(v)) == 0xFF;
        }

        static I32 broadcast(std::int32_t x) { return {_mm256_set1_epi32(x)}; }

        __m256i v;
        static constexpr int lanes = 8;
    };

    // Eight float lanes (256-bit). Comparisons are ordered and yield I32
    // masks. Deliberately no FMA, even though this unit is compiled with it:
    // every backend must round each multiply and add separately.
    struct F32
    {
        F32 operator+(F32 o) const { return {_mm256_add_ps(v, o.v)}; }
        F32 operator-(F32 o) const { return {_mm256_sub_ps(v, o.v)}; }
        F32 operator*(F32 o) const { return {_mm256_mul_ps(v, o.v)}; }
        F32 operator/(F32 o) const { return {_mm256_div_ps(v, o.v)}; }

        I32 lessThan(F32 o) const { return compare<_CMP_LT_OQ>(o); }
        I32 lessEqual(F32 o) const { return compare<_CMP_LE_OQ>(o); }
        I32 equals(F32 o) const { return compare<_CMP_EQ_OQ>(o); }
        I32 isNaN() const { return compare<_CMP_UNORD_Q>(*this); }

        I32 bits() const { return {_mm256_castps_si256(v)}; }
        I32 truncate() const { return {_mm256_cvttps_epi32(v)}; }

        F32 clamp(F32 low, F32 high) const
        {
            return {_mm256_min_ps(high.v, _mm256_max_ps(low.v, v))};
        }

        F32 repeatLow() const
        {
            return {_mm256_permutevar8x32_ps(
                v, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3))};
        }

        F32 repeatHigh() const
        {
            return {_mm256_permutevar8x32_ps(
                v, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7))};
        }

        static F32 fromBits(I32 a) { return {_mm256_castsi256_ps(a.v)}; }
        static F32 fromInt(I32 a) { return {_mm256_cvtepi32_ps(a.v)}; }

        static F32 select(I32 mask, F32 ifTrue, F32 ifFalse)
        {
            return {
                _mm256_blendv_ps(ifFalse.v, ifTrue.v, _mm256_castsi256_ps(mask.v))};
        }

        static F32 broadcast(float x) { return {_mm256_set1_ps(x)}; }
        static F32 load(const float* p) { return {_mm256_loadu_ps(p)}; }
        static void store(float* p, F32 a) { _mm256_storeu_ps(p, a.v); }

        template <int Predicate>
        I32 compare(F32 o) const
        {
            return {_mm256_castps_si256(_mm256_cmp_ps(v, o.v, Predicate))};
        }

        __m256 v;
        static constexpr int lanes = 8;
    };

    // Eight double lanes, in two registers. No FMA either.
    struct F64
    {
        F64 operator+(F64 o) const
        {
            return {_mm256_add_pd(low, o.low), _mm256_add_pd(high, o.high)};
        }

        F64 operator-(F64 o) const
        {
            return {_mm256_sub_pd(low, o.low), _mm256_sub_pd(high, o.high)};
        }

        F64 operator*(F64 o) const
        {
            return {_mm256_mul_pd(low, o.low), _mm256_mul_pd(high, o.high)};
        }

        F64 operator/(F64 o) const
        {
            return {_mm256_div_pd(low, o.low), _mm256_div_pd(high, o.high)};
        }

        static F64 broadcast(double x)
        {
            return {_mm256_set1_pd(x), _mm256_set1_pd(x)};
        }

        static F64 widen(F32 a)
        {
            return {_mm256_cvtps_pd(_mm256_castps256_ps128(a.v)),
                    _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1))};
        }

        F32 narrow() const
        {
            return {
                _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(low)),
                                     _mm256_cvtpd_ps(high),
                                     1)};
        }

        __m256d low;
        __m256d high;
        static constexpr int lanes = 8;
    };
};

} // namespace
} // namespace esimd::backend

#endif
