#pragma once

#include "../Common.h"
#include "Contraction.h"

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

        static void store(std::uint8_t* p, U8 a)
        {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a.v);
        }

        // Sums in 16-bit lanes. Single bytes pair up inside a lane; the pixels of
        // two and four bytes are widened first and then split into left and right.
        template <int PixelBytes>
        static __m128i blockSums(__m128i top, __m128i bottom)
        {
            static_assert(PixelBytes == 1 || PixelBytes == 2 || PixelBytes == 4);

            if constexpr (PixelBytes == 1)
            {
                const auto addPairs = [](__m128i row)
                {
                    return _mm_add_epi16(_mm_and_si128(row, _mm_set1_epi16(0x00FF)),
                                         _mm_srli_epi16(row, 8));
                };
                return _mm_add_epi16(addPairs(top), addPairs(bottom));
            }
            else
            {
                const auto zero = _mm_setzero_si128();
                const auto low = _mm_add_epi16(_mm_unpacklo_epi8(top, zero),
                                               _mm_unpacklo_epi8(bottom, zero));
                const auto high = _mm_add_epi16(_mm_unpackhi_epi8(top, zero),
                                                _mm_unpackhi_epi8(bottom, zero));

                if constexpr (PixelBytes == 4)
                    return _mm_add_epi16(_mm_unpacklo_epi64(low, high),
                                         _mm_unpackhi_epi64(low, high));
                else
                {
                    const auto a = _mm_castsi128_ps(low);
                    const auto b = _mm_castsi128_ps(high);
                    const auto left = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
                    const auto right = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
                    return _mm_add_epi16(_mm_castps_si128(left),
                                         _mm_castps_si128(right));
                }
            }
        }

        template <int PixelBytes>
        static __m128i blockAverages(const std::uint8_t* top,
                                     const std::uint8_t* bottom)
        {
            const auto sums = blockSums<PixelBytes>(load(top).v, load(bottom).v);
            return _mm_srli_epi16(_mm_add_epi16(sums, _mm_set1_epi16(2)), 2);
        }

        template <int PixelBytes>
        static U8 averageBlocks(const std::uint8_t* top, const std::uint8_t* bottom)
        {
            return {_mm_packus_epi16(
                blockAverages<PixelBytes>(top, bottom),
                blockAverages<PixelBytes>(top + lanes, bottom + lanes))};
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
        U32 operator^(U32 o) const { return {_mm_xor_si128(v, o.v)}; }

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

        // SSE2 packs to 16 bits with signed saturation only, so sign-extend first.
        static void storeHalves(std::uint8_t* p, U32 a)
        {
            const auto extended = _mm_srai_epi32(_mm_slli_epi32(a.v, 16), 16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(p),
                             _mm_packs_epi32(extended, extended));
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

        I32 swapBytes() const
        {
            constexpr auto swapPairs = _MM_SHUFFLE(2, 3, 0, 1);
            const auto halves =
                _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
            return {_mm_shufflehi_epi16(_mm_shufflelo_epi16(halves, swapPairs),
                                        swapPairs)};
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
        F32 operator*(F32 o) const { return {roundedAlone(_mm_mul_ps(v, o.v))}; }
        F32 operator/(F32 o) const { return {_mm_div_ps(v, o.v)}; }

        I32 lessThan(F32 o) const { return mask(_mm_cmplt_ps(v, o.v)); }
        I32 lessEqual(F32 o) const { return mask(_mm_cmple_ps(v, o.v)); }
        I32 equals(F32 o) const { return mask(_mm_cmpeq_ps(v, o.v)); }
        I32 isNaN() const { return mask(_mm_cmpunord_ps(v, v)); }

        I32 bits() const { return {_mm_castps_si128(v)}; }
        I32 truncate() const { return {_mm_cvttps_epi32(v)}; }
        I32 roundToInt() const { return {_mm_cvtps_epi32(v)}; }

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

    // SSE2 has no byte shuffle, so the 24-bit samples move into place two at a time,
    // with shifts of each 64-bit half.
    struct Pcm
    {
        static I32 load16(const std::uint8_t* p)
        {
            const auto halves = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
            return {_mm_unpacklo_epi16(_mm_setzero_si128(), halves)};
        }

        static I32 load24(const std::uint8_t* p)
        {
            const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const auto pairs = _mm_unpacklo_epi64(bytes, _mm_srli_si128(bytes, 6));
            const auto even =
                _mm_and_si128(_mm_slli_epi64(pairs, 8), _mm_set1_epi64x(0xFFFFFF00));
            const auto odd = _mm_slli_epi64(_mm_srli_epi64(pairs, 24), 40);
            return {_mm_or_si128(even, odd)};
        }

        static I32 load32(const std::uint8_t* p)
        {
            return I32::fromUnsigned(U32::load(p));
        }

        static void store16(std::uint8_t* p, I32 a)
        {
            const auto halves = _mm_srai_epi32(a.v, 16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(p),
                             _mm_packs_epi32(halves, halves));
        }

        static void store24(std::uint8_t* p, I32 a)
        {
            const auto even = _mm_srli_epi64(_mm_slli_epi64(a.v, 32), 40);
            const auto odd = _mm_slli_epi64(_mm_srli_epi64(a.v, 40), 24);
            const auto pairs = _mm_or_si128(even, odd);
            const auto high = _mm_slli_si128(_mm_srli_si128(pairs, 8), 6);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p),
                             _mm_or_si128(_mm_move_epi64(pairs), high));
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
            const auto first = _mm_loadu_ps(p);
            const auto second = _mm_loadu_ps(p + 4);
            return {{_mm_shuffle_ps(first, second, _MM_SHUFFLE(2, 0, 2, 0))},
                    {_mm_shuffle_ps(first, second, _MM_SHUFFLE(3, 1, 3, 1))}};
        }

        static void store(float* p, const Stereo& a)
        {
            _mm_storeu_ps(p, _mm_unpacklo_ps(a.left.v, a.right.v));
            _mm_storeu_ps(p + 4, _mm_unpackhi_ps(a.left.v, a.right.v));
        }

        F32 left;
        F32 right;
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
            return {roundedAlone(_mm_mul_pd(low, o.low)),
                    roundedAlone(_mm_mul_pd(high, o.high))};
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

        F64 wholePart() const
        {
            return {_mm_cvtepi32_pd(_mm_cvttpd_epi32(low)),
                    _mm_cvtepi32_pd(_mm_cvttpd_epi32(high))};
        }

        I32 roundToInt() const
        {
            return {_mm_unpacklo_epi64(_mm_cvtpd_epi32(low), _mm_cvtpd_epi32(high))};
        }

        __m128d low;
        __m128d high;
        static constexpr int lanes = 4;
    };

    struct Neighbours
    {
        static Neighbours load(const float* p, F64 positions)
        {
            const auto first = loadTwoPairs(p, _mm_cvttpd_epi32(positions.low));
            const auto second = loadTwoPairs(p, _mm_cvttpd_epi32(positions.high));
            return {{_mm_shuffle_ps(first, second, _MM_SHUFFLE(2, 0, 2, 0))},
                    {_mm_shuffle_ps(first, second, _MM_SHUFFLE(3, 1, 3, 1))}};
        }

        // The pairs at the indices in the two low lanes.
        static __m128 loadTwoPairs(const float* p, __m128i indices)
        {
            const auto both = static_cast<std::uint64_t>(_mm_cvtsi128_si64(indices));
            const auto* first = p + static_cast<std::uint32_t>(both);
            const auto* second = p + (both >> 32);
            const auto low =
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(first));
            return _mm_loadh_pi(_mm_castsi128_ps(low),
                                reinterpret_cast<const __m64*>(second));
        }

        F32 at;
        F32 next;
    };
};

} // namespace
} // namespace esimd::backend

#endif
