#pragma once

#include "../Common.h"
#include "Contraction.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

// AVX-512 backend (512-bit, F + BW + DQ + VL). In the library, only ever compiled
// inside Tu/Avx512.cpp, which carries the -mavx512* (or /arch:AVX512) flags and is
// reached only through the runtime dispatcher when the CPU supports them. VectorMath.h
// includes it in any file compiled for all four. It holds the lane types of the math
// and half-float kernels alone.
namespace esimd::backend
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

struct Avx512
{
    // Sixteen signed 32-bit lanes (512-bit), the integer companion of F32.
    struct I32
    {
        I32 operator+(I32 o) const { return {_mm512_add_epi32(v, o.v)}; }
        I32 operator-(I32 o) const { return {_mm512_sub_epi32(v, o.v)}; }
        I32 operator&(I32 o) const { return {_mm512_and_si512(v, o.v)}; }
        I32 operator|(I32 o) const { return {_mm512_or_si512(v, o.v)}; }
        I32 operator^(I32 o) const { return {_mm512_xor_si512(v, o.v)}; }

        template <int N>
        I32 shl() const
        {
            return {_mm512_slli_epi32(v, N)};
        }

        template <int N>
        I32 shr() const
        {
            return {_mm512_srai_epi32(v, N)};
        }

        bool allSet() const { return _mm512_movepi32_mask(v) == 0xFFFF; }

        static I32 broadcast(std::int32_t x) { return {_mm512_set1_epi32(x)}; }

        __m512i v;
        static constexpr int lanes = 16;
    };

    // Sixteen float lanes (512-bit). Comparisons are ordered; AVX-512 puts
    // their result in an opmask register, which is widened to an I32 mask of
    // all-ones or all-zeros because the kernels do integer arithmetic on
    // masks. Deliberately no FMA, as in Avx2.
    struct F32
    {
        F32 operator+(F32 o) const { return {_mm512_add_ps(v, o.v)}; }
        F32 operator-(F32 o) const { return {_mm512_sub_ps(v, o.v)}; }
        F32 operator*(F32 o) const { return {roundedAlone(_mm512_mul_ps(v, o.v))}; }
        F32 operator/(F32 o) const { return {_mm512_div_ps(v, o.v)}; }

        I32 lessThan(F32 o) const { return compare<_CMP_LT_OQ>(o); }
        I32 lessEqual(F32 o) const { return compare<_CMP_LE_OQ>(o); }
        I32 equals(F32 o) const { return compare<_CMP_EQ_OQ>(o); }
        I32 isNaN() const { return compare<_CMP_UNORD_Q>(*this); }

        I32 bits() const { return {_mm512_castps_si512(v)}; }
        I32 truncate() const { return {_mm512_cvttps_epi32(v)}; }

        static F32 fromBits(I32 a) { return {_mm512_castsi512_ps(a.v)}; }
        static F32 fromInt(I32 a) { return {_mm512_cvtepi32_ps(a.v)}; }

        // Selects on the sign bit of each mask lane, as blendv does.
        static F32 select(I32 mask, F32 ifTrue, F32 ifFalse)
        {
            return {_mm512_mask_blend_ps(
                _mm512_movepi32_mask(mask.v), ifFalse.v, ifTrue.v)};
        }

        static F32 broadcast(float x) { return {_mm512_set1_ps(x)}; }
        static F32 load(const float* p) { return {_mm512_loadu_ps(p)}; }
        static void store(float* p, F32 a) { _mm512_storeu_ps(p, a.v); }

        template <int Predicate>
        I32 compare(F32 o) const
        {
            return {_mm512_movm_epi32(_mm512_cmp_ps_mask(v, o.v, Predicate))};
        }

        __m512 v;
        static constexpr int lanes = 16;
    };

    // One binary16 value for each lane of F32. The conversions are part of
    // AVX-512F, unlike AVX2, and ignore the flush-to-zero mode.
    struct Halves
    {
        static Halves load(const std::uint16_t* p)
        {
            return {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))};
        }

        // The upper 16 bits of each word are ignored.
        static Halves load(const std::uint32_t* p)
        {
            return {_mm512_cvtepi32_epi16(_mm512_loadu_si512(p))};
        }

        static void store(std::uint16_t* p, Halves a)
        {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a.v);
        }

        // vcvtph2ps sets the quiet bit of a signalling NaN, which this clears again.
        F32 widen() const
        {
            const auto top = _mm256_and_si256(v, _mm256_set1_epi16(0x7e00));
            const auto notQuiet =
                _mm256_cmpeq_epi16_mask(top, _mm256_set1_epi16(0x7c00));
            const auto converted = _mm512_castps_si512(convert());
            return {_mm512_castsi512_ps(_mm512_mask_andnot_epi32(
                converted, notQuiet, _mm512_set1_epi32(0x400000), converted))};
        }

        static Halves narrow(F32 a)
        {
            return {
                _mm512_cvtps_ph(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)};
        }

        // narrow leaves no signalling NaN.
        static F32 round(F32 a) { return {narrow(a).convert()}; }

        __m512 convert() const { return _mm512_cvtph_ps(v); }

        __m256i v;
        static constexpr int lanes = 16;
    };

    // Sixteen double lanes, in two registers. No FMA either.
    struct F64
    {
        F64 operator+(F64 o) const
        {
            return {_mm512_add_pd(low, o.low), _mm512_add_pd(high, o.high)};
        }

        F64 operator-(F64 o) const
        {
            return {_mm512_sub_pd(low, o.low), _mm512_sub_pd(high, o.high)};
        }

        F64 operator*(F64 o) const
        {
            return {roundedAlone(_mm512_mul_pd(low, o.low)),
                    roundedAlone(_mm512_mul_pd(high, o.high))};
        }

        F64 operator/(F64 o) const
        {
            return {_mm512_div_pd(low, o.low), _mm512_div_pd(high, o.high)};
        }

        static F64 broadcast(double x)
        {
            return {_mm512_set1_pd(x), _mm512_set1_pd(x)};
        }

        static F64 widen(F32 a)
        {
            return {_mm512_cvtps_pd(_mm512_castps512_ps256(a.v)),
                    _mm512_cvtps_pd(_mm512_extractf32x8_ps(a.v, 1))};
        }

        F32 narrow() const
        {
            return {_mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(low)),
                                       _mm512_cvtpd_ps(high),
                                       1)};
        }

        __m512d low;
        __m512d high;
        static constexpr int lanes = 16;
    };
};

} // namespace
} // namespace esimd::backend

#endif
