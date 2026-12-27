#pragma once

// ESIMD: the register-level float, double, integer and mask vectors.
//
// This is the OTHER half of the module, and it is worth being explicit about
// why there are two.
//
// ESIMD.h is array-at-a-time: `add(a, b, out, count)` walks whole buffers, and
// the module compiles its implementation with contraction and fast-math off so
// that every result is bit-identical on every build and architecture. That is
// exactly right for audio, where a buffer is thousands of samples and the
// determinism is worth more than the last few percent.
//
// It is exactly wrong for the inner loop of a convolution. A microkernel holds
// its accumulators in REGISTERS across the reduction and touches memory once
// per operand, not once per operation; expressing it through array primitives
// would stream every accumulator back to memory on every step, which is the
// whole cost being avoided. And a multiply-add that is forbidden from becoming
// an FMA runs at half rate on hardware where the fused form is one instruction.
//
// So: this header is the register-level type. It is header-only ON PURPOSE, so
// it compiles at the *consumer's* settings rather than the module's — a caller
// that wants FMA contraction turns it on for its own target without disturbing
// the bit-exactness guarantee the array primitives and the image kernels make.
//
// The width is whatever the translation unit is being compiled for. Nothing
// here is runtime-dispatched: a kernel that wants several ISAs compiles itself
// once per ISA into separate translation units, the way Tu/Avx2.cpp already
// does, rather than paying an indirect call per vector. Those units can be
// linked into one binary: everything below sits in an inline namespace named
// for the backend, so esimd::F32 at one width and esimd::F32 at another are
// different types to the linker. The kernel's own code gets no such help, and
// belongs in an unnamed namespace (see the README).

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

// WebAssembly is tested first: Emscripten's SSE/AVX emulation headers define
// __SSE2__ and __AVX2__ under -msse2 / -mavx2, and SIMD128 is what they lower
// to anyway.
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define ESIMD_VECTOR_WASM 1
#define ESIMD_VECTOR_NAMESPACE vector_wasm
#elif defined(__AVX512F__)
#include <immintrin.h>
#define ESIMD_VECTOR_AVX512 1
#define ESIMD_VECTOR_NAMESPACE vector_avx512
#elif defined(__AVX2__)
#include <immintrin.h>
#define ESIMD_VECTOR_AVX2 1
// cl has no __FMA__: its /arch:AVX2 includes FMA.
#if defined(__FMA__) || defined(_MSC_VER)
#define ESIMD_VECTOR_AVX2_FMA 1
#define ESIMD_VECTOR_NAMESPACE vector_avx2_fma
#else
#define ESIMD_VECTOR_NAMESPACE vector_avx2
#endif
#elif defined(__SSE2__) || defined(_M_X64)                                          \
    || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define ESIMD_VECTOR_SSE2 1
#define ESIMD_VECTOR_NAMESPACE vector_sse2
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define ESIMD_VECTOR_NEON 1
#define ESIMD_VECTOR_NAMESPACE vector_neon
#else
#define ESIMD_VECTOR_SCALAR 1
#define ESIMD_VECTOR_NAMESPACE vector_scalar
#endif

namespace esimd
{

// Every condition that changes a definition below must also change this name.
inline namespace ESIMD_VECTOR_NAMESPACE
{

// What the integer lanes below are missing an instruction for.
namespace detail
{

#if defined(ESIMD_VECTOR_WASM)
template <typename Shift>
v128_t shiftEachLane(v128_t v, v128_t amounts, Shift shift)
{
    return wasm_u32x4_make(shift(wasm_u32x4_extract_lane(v, 0),
                                 wasm_u32x4_extract_lane(amounts, 0) & 31u),
                           shift(wasm_u32x4_extract_lane(v, 1),
                                 wasm_u32x4_extract_lane(amounts, 1) & 31u),
                           shift(wasm_u32x4_extract_lane(v, 2),
                                 wasm_u32x4_extract_lane(amounts, 2) & 31u),
                           shift(wasm_u32x4_extract_lane(v, 3),
                                 wasm_u32x4_extract_lane(amounts, 3) & 31u));
}

inline v128_t shiftLeftEachLane(v128_t v, v128_t amounts)
{
    return shiftEachLane(v,
                         amounts,
                         [](std::uint32_t x, std::uint32_t amount)
                         { return x << amount; });
}

#elif defined(ESIMD_VECTOR_AVX2)
inline __m256i flipSignBits(__m256i v)
{
    return _mm256_xor_si256(v, _mm256_set1_epi32(INT32_MIN));
}

#elif defined(ESIMD_VECTOR_SSE2)
inline __m128i flipSignBits(__m128i v)
{
    return _mm_xor_si128(v, _mm_set1_epi32(INT32_MIN));
}

inline __m128i blend(__m128i mask, __m128i ifTrue, __m128i ifFalse)
{
    return _mm_or_si128(_mm_and_si128(mask, ifTrue),
                        _mm_andnot_si128(mask, ifFalse));
}

// The low halves of the 64-bit products, which are the same for signed lanes.
inline __m128i multiplyLow(__m128i a, __m128i b)
{
    const auto even = _mm_mul_epu32(a, b);
    const auto odd = _mm_mul_epu32(_mm_srli_epi64(a, 32), _mm_srli_epi64(b, 32));
    constexpr auto lowHalves = _MM_SHUFFLE(0, 0, 2, 0);
    return _mm_unpacklo_epi32(_mm_shuffle_epi32(even, lowHalves),
                              _mm_shuffle_epi32(odd, lowHalves));
}

// The shift instructions take one amount, from the low 64 bits of a register, so
// this shifts everything by each lane's amount and keeps that lane of each result.
template <typename Shift>
__m128i shiftEachLane(__m128i v, __m128i amounts, Shift shift)
{
    const auto zero = _mm_setzero_si128();
    const auto masked = _mm_and_si128(amounts, _mm_set1_epi32(31));

    const auto by0 = shift(v, _mm_unpacklo_epi32(masked, zero));
    const auto by1 = shift(v, _mm_srli_epi64(masked, 32));
    const auto by2 = shift(v, _mm_unpackhi_epi32(masked, zero));
    const auto by3 = shift(v, _mm_srli_si128(masked, 12));

    const auto low = _mm_castsi128_ps(_mm_unpacklo_epi64(by0, by1));
    const auto high = _mm_castsi128_ps(_mm_unpackhi_epi64(by2, by3));
    return _mm_castps_si128(_mm_shuffle_ps(low, high, _MM_SHUFFLE(3, 0, 3, 0)));
}

inline __m128i shiftLeftEachLane(__m128i v, __m128i amounts)
{
    return shiftEachLane(v,
                         amounts,
                         [](__m128i x, __m128i amount)
                         { return _mm_sll_epi32(x, amount); });
}

#elif defined(ESIMD_VECTOR_SCALAR)
template <typename Result, typename Vector, typename Operation>
Result mapLanes(const Vector& a, Operation operation)
{
    Result result {};
    for (int i = 0; i < Vector::lanes; ++i)
        result.v[i] = operation(a.v[i]);
    return result;
}

template <typename Result, typename Vector, typename Operation>
Result mapLanes(const Vector& a, const Vector& b, Operation operation)
{
    Result result {};
    for (int i = 0; i < Vector::lanes; ++i)
        result.v[i] = operation(a.v[i], b.v[i]);
    return result;
}
#endif

} // namespace detail

// One truth value per lane, made by comparing two vectors and consumed by
// `select`. It is an opmask on AVX-512 and a vector of all-ones or all-zeros
// lanes on the other SIMD backends, so read it through `bits`, `any`, `all` and
// `none` rather than through `v`.
struct Mask
{
#if defined(ESIMD_VECTOR_WASM)
    static constexpr int lanes = 4;
    using Native = v128_t;

    Mask operator&(Mask o) const { return {wasm_v128_and(v, o.v)}; }
    Mask operator|(Mask o) const { return {wasm_v128_or(v, o.v)}; }
    Mask operator^(Mask o) const { return {wasm_v128_xor(v, o.v)}; }
    Mask operator~() const { return {wasm_v128_not(v)}; }
    Mask andNot(Mask o) const { return {wasm_v128_andnot(v, o.v)}; }

    std::uint32_t bits() const { return wasm_i32x4_bitmask(v); }
    bool any() const { return wasm_v128_any_true(v); }
    bool all() const { return wasm_i32x4_all_true(v); }

#elif defined(ESIMD_VECTOR_AVX512)
    static constexpr int lanes = 16;
    using Native = __mmask16;

    Mask operator&(Mask o) const { return {_mm512_kand(v, o.v)}; }
    Mask operator|(Mask o) const { return {_mm512_kor(v, o.v)}; }
    Mask operator^(Mask o) const { return {_mm512_kxor(v, o.v)}; }
    Mask operator~() const { return {_mm512_knot(v)}; }
    Mask andNot(Mask o) const { return {_mm512_kandn(o.v, v)}; }

    std::uint32_t bits() const { return v; }
    bool any() const { return bits() != 0; }
    bool all() const { return bits() == 0xFFFF; }

#elif defined(ESIMD_VECTOR_AVX2)
    static constexpr int lanes = 8;
    using Native = __m256i;

    Mask operator&(Mask o) const { return {_mm256_and_si256(v, o.v)}; }
    Mask operator|(Mask o) const { return {_mm256_or_si256(v, o.v)}; }
    Mask operator^(Mask o) const { return {_mm256_xor_si256(v, o.v)}; }
    Mask operator~() const { return {_mm256_xor_si256(v, _mm256_set1_epi32(-1))}; }
    Mask andNot(Mask o) const { return {_mm256_andnot_si256(o.v, v)}; }

    std::uint32_t bits() const
    {
        return static_cast<std::uint32_t>(
            _mm256_movemask_ps(_mm256_castsi256_ps(v)));
    }

    bool any() const { return bits() != 0; }
    bool all() const { return bits() == 0xFF; }

#elif defined(ESIMD_VECTOR_SSE2)
    static constexpr int lanes = 4;
    using Native = __m128i;

    Mask operator&(Mask o) const { return {_mm_and_si128(v, o.v)}; }
    Mask operator|(Mask o) const { return {_mm_or_si128(v, o.v)}; }
    Mask operator^(Mask o) const { return {_mm_xor_si128(v, o.v)}; }
    Mask operator~() const { return {_mm_xor_si128(v, _mm_set1_epi32(-1))}; }
    Mask andNot(Mask o) const { return {_mm_andnot_si128(o.v, v)}; }

    std::uint32_t bits() const
    {
        return static_cast<std::uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(v)));
    }

    bool any() const { return bits() != 0; }
    bool all() const { return bits() == 0xF; }

#elif defined(ESIMD_VECTOR_NEON)
    static constexpr int lanes = 4;
    using Native = uint32x4_t;

    Mask operator&(Mask o) const { return {vandq_u32(v, o.v)}; }
    Mask operator|(Mask o) const { return {vorrq_u32(v, o.v)}; }
    Mask operator^(Mask o) const { return {veorq_u32(v, o.v)}; }
    Mask operator~() const { return {vmvnq_u32(v)}; }
    Mask andNot(Mask o) const { return {vbicq_u32(v, o.v)}; }

    std::uint32_t bits() const
    {
        const std::uint32_t laneBits[lanes] = {1, 2, 4, 8};
        return vaddvq_u32(vandq_u32(v, vld1q_u32(laneBits)));
    }

    bool any() const { return vmaxvq_u32(v) != 0; }
    bool all() const { return vminvq_u32(v) != 0; }

#else
    static constexpr int lanes = 4;
    using Native = bool[lanes];

    Mask operator&(Mask o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](bool a, bool b) { return a && b; });
    }

    Mask operator|(Mask o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](bool a, bool b) { return a || b; });
    }

    Mask operator^(Mask o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](bool a, bool b) { return a != b; });
    }

    Mask operator~() const
    {
        return detail::mapLanes<Mask>(*this, [](bool a) { return !a; });
    }

    Mask andNot(Mask o) const { return *this & ~o; }

    std::uint32_t bits() const
    {
        auto result = 0u;
        for (int i = 0; i < lanes; ++i)
            result |= (v[i] ? 1u : 0u) << i;
        return result;
    }

    bool any() const { return bits() != 0; }
    bool all() const { return bits() == 0xF; }
#endif

    // `andNot` above is `*this & ~o`, and lane i is bit i of `bits`.
    bool none() const { return !any(); }

    // Lane by lane, like the comparisons of the vectors: `(a == b).all()` asks
    // whether two masks are the same.
    Mask operator==(Mask o) const { return ~(*this ^ o); }
    Mask operator!=(Mask o) const { return *this ^ o; }

    // The lanes below `count`: none of them for a count of zero or less, all of
    // them for one of `lanes` or more.
    static Mask firstLanes(int count);

    Native v;
};

struct U32;
struct F32;

// 32-bit integers in the same register and lane count as F32, signed here and
// unsigned in U32. Arithmetic wraps. A shift takes one amount for every lane or
// an amount per lane, and uses only its low five bits, so shifting by 32 changes
// nothing. The right shift copies the sign bit here and shifts in zeros in U32.
//
// The same bits move between the two with `asUnsigned` and `asSigned`, and to and
// from floats with `F32::fromBits`, `F32::asSigned` and `F32::asUnsigned`.
struct I32
{
#if defined(ESIMD_VECTOR_WASM)
    static constexpr int lanes = 4;
    using Native = v128_t;

    static I32 broadcast(std::int32_t x) { return {wasm_i32x4_splat(x)}; }
    static I32 load(const std::int32_t* p) { return {wasm_v128_load(p)}; }
    static void store(std::int32_t* p, I32 a) { wasm_v128_store(p, a.v); }

    static I32 laneIndices(std::int32_t start)
    {
        return I32 {wasm_i32x4_const(0, 1, 2, 3)} + broadcast(start);
    }

    I32 operator+(I32 o) const { return {wasm_i32x4_add(v, o.v)}; }
    I32 operator-(I32 o) const { return {wasm_i32x4_sub(v, o.v)}; }
    I32 operator*(I32 o) const { return {wasm_i32x4_mul(v, o.v)}; }
    I32 operator-() const { return {wasm_i32x4_neg(v)}; }

    I32 operator&(I32 o) const { return {wasm_v128_and(v, o.v)}; }
    I32 operator|(I32 o) const { return {wasm_v128_or(v, o.v)}; }
    I32 operator^(I32 o) const { return {wasm_v128_xor(v, o.v)}; }
    I32 operator~() const { return {wasm_v128_not(v)}; }

    I32 operator<<(int amount) const { return {wasm_i32x4_shl(v, amount & 31)}; }
    I32 operator>>(int amount) const { return {wasm_i32x4_shr(v, amount & 31)}; }

    I32 operator<<(I32 amounts) const
    {
        return {detail::shiftLeftEachLane(v, amounts.v)};
    }

    I32 operator>>(I32 amounts) const
    {
        const auto shift = [](std::uint32_t x, std::uint32_t amount)
        {
            return static_cast<std::uint32_t>(static_cast<std::int32_t>(x)
                                              >> amount);
        };
        return {detail::shiftEachLane(v, amounts.v, shift)};
    }

    static I32 min(I32 a, I32 b) { return {wasm_i32x4_min(a.v, b.v)}; }
    static I32 max(I32 a, I32 b) { return {wasm_i32x4_max(a.v, b.v)}; }

    Mask operator==(I32 o) const { return {wasm_i32x4_eq(v, o.v)}; }
    Mask operator!=(I32 o) const { return {wasm_i32x4_ne(v, o.v)}; }
    Mask operator<(I32 o) const { return {wasm_i32x4_lt(v, o.v)}; }
    Mask operator<=(I32 o) const { return {wasm_i32x4_le(v, o.v)}; }
    Mask operator>(I32 o) const { return {wasm_i32x4_gt(v, o.v)}; }
    Mask operator>=(I32 o) const { return {wasm_i32x4_ge(v, o.v)}; }

#elif defined(ESIMD_VECTOR_AVX512)
    static constexpr int lanes = 16;
    using Native = __m512i;

    static I32 broadcast(std::int32_t x) { return {_mm512_set1_epi32(x)}; }
    static I32 load(const std::int32_t* p) { return {_mm512_loadu_si512(p)}; }
    static void store(std::int32_t* p, I32 a) { _mm512_storeu_si512(p, a.v); }

    static I32 laneIndices(std::int32_t start)
    {
        const auto indices =
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        return I32 {indices} + broadcast(start);
    }

    I32 operator+(I32 o) const { return {_mm512_add_epi32(v, o.v)}; }
    I32 operator-(I32 o) const { return {_mm512_sub_epi32(v, o.v)}; }
    I32 operator*(I32 o) const { return {_mm512_mullo_epi32(v, o.v)}; }
    I32 operator-() const { return {_mm512_sub_epi32(_mm512_setzero_si512(), v)}; }

    I32 operator&(I32 o) const { return {_mm512_and_si512(v, o.v)}; }
    I32 operator|(I32 o) const { return {_mm512_or_si512(v, o.v)}; }
    I32 operator^(I32 o) const { return {_mm512_xor_si512(v, o.v)}; }
    I32 operator~() const { return *this ^ broadcast(-1); }

    I32 operator<<(int amount) const
    {
        return {_mm512_sll_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    I32 operator>>(int amount) const
    {
        return {_mm512_sra_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    I32 operator<<(I32 amounts) const
    {
        return {_mm512_sllv_epi32(v, (amounts & broadcast(31)).v)};
    }

    I32 operator>>(I32 amounts) const
    {
        return {_mm512_srav_epi32(v, (amounts & broadcast(31)).v)};
    }

    static I32 min(I32 a, I32 b) { return {_mm512_min_epi32(a.v, b.v)}; }
    static I32 max(I32 a, I32 b) { return {_mm512_max_epi32(a.v, b.v)}; }

    Mask operator==(I32 o) const { return {_mm512_cmpeq_epi32_mask(v, o.v)}; }
    Mask operator!=(I32 o) const { return {_mm512_cmpneq_epi32_mask(v, o.v)}; }
    Mask operator<(I32 o) const { return {_mm512_cmplt_epi32_mask(v, o.v)}; }
    Mask operator<=(I32 o) const { return {_mm512_cmple_epi32_mask(v, o.v)}; }
    Mask operator>(I32 o) const { return {_mm512_cmpgt_epi32_mask(v, o.v)}; }
    Mask operator>=(I32 o) const { return {_mm512_cmpge_epi32_mask(v, o.v)}; }

#elif defined(ESIMD_VECTOR_AVX2)
    static constexpr int lanes = 8;
    using Native = __m256i;

    static I32 broadcast(std::int32_t x) { return {_mm256_set1_epi32(x)}; }

    static I32 load(const std::int32_t* p)
    {
        return {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))};
    }

    static void store(std::int32_t* p, I32 a)
    {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a.v);
    }

    static I32 laneIndices(std::int32_t start)
    {
        return I32 {_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)} + broadcast(start);
    }

    I32 operator+(I32 o) const { return {_mm256_add_epi32(v, o.v)}; }
    I32 operator-(I32 o) const { return {_mm256_sub_epi32(v, o.v)}; }
    I32 operator*(I32 o) const { return {_mm256_mullo_epi32(v, o.v)}; }
    I32 operator-() const { return {_mm256_sub_epi32(_mm256_setzero_si256(), v)}; }

    I32 operator&(I32 o) const { return {_mm256_and_si256(v, o.v)}; }
    I32 operator|(I32 o) const { return {_mm256_or_si256(v, o.v)}; }
    I32 operator^(I32 o) const { return {_mm256_xor_si256(v, o.v)}; }
    I32 operator~() const { return *this ^ broadcast(-1); }

    I32 operator<<(int amount) const
    {
        return {_mm256_sll_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    I32 operator>>(int amount) const
    {
        return {_mm256_sra_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    I32 operator<<(I32 amounts) const
    {
        return {_mm256_sllv_epi32(v, (amounts & broadcast(31)).v)};
    }

    I32 operator>>(I32 amounts) const
    {
        return {_mm256_srav_epi32(v, (amounts & broadcast(31)).v)};
    }

    static I32 min(I32 a, I32 b) { return {_mm256_min_epi32(a.v, b.v)}; }
    static I32 max(I32 a, I32 b) { return {_mm256_max_epi32(a.v, b.v)}; }

    Mask operator==(I32 o) const { return {_mm256_cmpeq_epi32(v, o.v)}; }
    Mask operator!=(I32 o) const { return ~(*this == o); }
    Mask operator<(I32 o) const { return o > *this; }
    Mask operator<=(I32 o) const { return ~(*this > o); }
    Mask operator>(I32 o) const { return {_mm256_cmpgt_epi32(v, o.v)}; }
    Mask operator>=(I32 o) const { return ~(o > *this); }

#elif defined(ESIMD_VECTOR_SSE2)
    static constexpr int lanes = 4;
    using Native = __m128i;

    static I32 broadcast(std::int32_t x) { return {_mm_set1_epi32(x)}; }

    static I32 load(const std::int32_t* p)
    {
        return {_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))};
    }

    static void store(std::int32_t* p, I32 a)
    {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a.v);
    }

    static I32 laneIndices(std::int32_t start)
    {
        return I32 {_mm_setr_epi32(0, 1, 2, 3)} + broadcast(start);
    }

    I32 operator+(I32 o) const { return {_mm_add_epi32(v, o.v)}; }
    I32 operator-(I32 o) const { return {_mm_sub_epi32(v, o.v)}; }
    I32 operator*(I32 o) const { return {detail::multiplyLow(v, o.v)}; }
    I32 operator-() const { return {_mm_sub_epi32(_mm_setzero_si128(), v)}; }

    I32 operator&(I32 o) const { return {_mm_and_si128(v, o.v)}; }
    I32 operator|(I32 o) const { return {_mm_or_si128(v, o.v)}; }
    I32 operator^(I32 o) const { return {_mm_xor_si128(v, o.v)}; }
    I32 operator~() const { return *this ^ broadcast(-1); }

    I32 operator<<(int amount) const
    {
        return {_mm_sll_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    I32 operator>>(int amount) const
    {
        return {_mm_sra_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    I32 operator<<(I32 amounts) const
    {
        return {detail::shiftLeftEachLane(v, amounts.v)};
    }

    I32 operator>>(I32 amounts) const
    {
        const auto shift = [](__m128i x, __m128i amount)
        { return _mm_sra_epi32(x, amount); };
        return {detail::shiftEachLane(v, amounts.v, shift)};
    }

    static I32 min(I32 a, I32 b) { return {detail::blend((a < b).v, a.v, b.v)}; }
    static I32 max(I32 a, I32 b) { return {detail::blend((a > b).v, a.v, b.v)}; }

    Mask operator==(I32 o) const { return {_mm_cmpeq_epi32(v, o.v)}; }
    Mask operator!=(I32 o) const { return ~(*this == o); }
    Mask operator<(I32 o) const { return o > *this; }
    Mask operator<=(I32 o) const { return ~(*this > o); }
    Mask operator>(I32 o) const { return {_mm_cmpgt_epi32(v, o.v)}; }
    Mask operator>=(I32 o) const { return ~(o > *this); }

#elif defined(ESIMD_VECTOR_NEON)
    static constexpr int lanes = 4;
    using Native = int32x4_t;

    static I32 broadcast(std::int32_t x) { return {vdupq_n_s32(x)}; }
    static I32 load(const std::int32_t* p) { return {vld1q_s32(p)}; }
    static void store(std::int32_t* p, I32 a) { vst1q_s32(p, a.v); }

    static I32 laneIndices(std::int32_t start)
    {
        const std::int32_t indices[lanes] = {0, 1, 2, 3};
        return load(indices) + broadcast(start);
    }

    I32 operator+(I32 o) const { return {vaddq_s32(v, o.v)}; }
    I32 operator-(I32 o) const { return {vsubq_s32(v, o.v)}; }
    I32 operator*(I32 o) const { return {vmulq_s32(v, o.v)}; }
    I32 operator-() const { return {vnegq_s32(v)}; }

    I32 operator&(I32 o) const { return {vandq_s32(v, o.v)}; }
    I32 operator|(I32 o) const { return {vorrq_s32(v, o.v)}; }
    I32 operator^(I32 o) const { return {veorq_s32(v, o.v)}; }
    I32 operator~() const { return {vmvnq_s32(v)}; }

    I32 operator<<(int amount) const { return *this << broadcast(amount); }
    I32 operator>>(int amount) const { return *this >> broadcast(amount); }

    I32 operator<<(I32 amounts) const
    {
        return {vshlq_s32(v, (amounts & broadcast(31)).v)};
    }

    // NEON shifts right by a negative left shift.
    I32 operator>>(I32 amounts) const
    {
        return {vshlq_s32(v, (-(amounts & broadcast(31))).v)};
    }

    static I32 min(I32 a, I32 b) { return {vminq_s32(a.v, b.v)}; }
    static I32 max(I32 a, I32 b) { return {vmaxq_s32(a.v, b.v)}; }

    Mask operator==(I32 o) const { return {vceqq_s32(v, o.v)}; }
    Mask operator!=(I32 o) const { return ~(*this == o); }
    Mask operator<(I32 o) const { return {vcltq_s32(v, o.v)}; }
    Mask operator<=(I32 o) const { return {vcleq_s32(v, o.v)}; }
    Mask operator>(I32 o) const { return {vcgtq_s32(v, o.v)}; }
    Mask operator>=(I32 o) const { return {vcgeq_s32(v, o.v)}; }

#else
    static constexpr int lanes = 4;
    using Native = std::int32_t[lanes];

    static I32 broadcast(std::int32_t x)
    {
        I32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = x;
        return result;
    }

    static I32 load(const std::int32_t* p)
    {
        I32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = p[i];
        return result;
    }

    static void store(std::int32_t* p, I32 a)
    {
        for (int i = 0; i < lanes; ++i)
            p[i] = a.v[i];
    }

    static I32 laneIndices(std::int32_t start)
    {
        return I32 {{0, 1, 2, 3}} + broadcast(start);
    }

    // Unsigned, since signed overflow is undefined.
    I32 operator+(I32 o) const
    {
        return mapUnsigned(
            *this, o, [](std::uint32_t a, std::uint32_t b) { return a + b; });
    }

    I32 operator-(I32 o) const
    {
        return mapUnsigned(
            *this, o, [](std::uint32_t a, std::uint32_t b) { return a - b; });
    }

    I32 operator*(I32 o) const
    {
        return mapUnsigned(
            *this, o, [](std::uint32_t a, std::uint32_t b) { return a * b; });
    }

    I32 operator-() const { return broadcast(0) - *this; }

    I32 operator&(I32 o) const
    {
        return map(*this, o, [](std::int32_t a, std::int32_t b) { return a & b; });
    }

    I32 operator|(I32 o) const
    {
        return map(*this, o, [](std::int32_t a, std::int32_t b) { return a | b; });
    }

    I32 operator^(I32 o) const
    {
        return map(*this, o, [](std::int32_t a, std::int32_t b) { return a ^ b; });
    }

    I32 operator~() const { return *this ^ broadcast(-1); }

    I32 operator<<(int amount) const { return *this << broadcast(amount); }
    I32 operator>>(int amount) const { return *this >> broadcast(amount); }

    I32 operator<<(I32 amounts) const
    {
        return map(*this,
                   amounts,
                   [](std::int32_t a, std::int32_t b) { return a << (b & 31); });
    }

    I32 operator>>(I32 amounts) const
    {
        return map(*this,
                   amounts,
                   [](std::int32_t a, std::int32_t b) { return a >> (b & 31); });
    }

    static I32 min(I32 a, I32 b)
    {
        return map(
            a, b, [](std::int32_t x, std::int32_t y) { return x < y ? x : y; });
    }

    static I32 max(I32 a, I32 b)
    {
        return map(
            a, b, [](std::int32_t x, std::int32_t y) { return x > y ? x : y; });
    }

    Mask operator==(I32 o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](std::int32_t a, std::int32_t b) { return a == b; });
    }

    Mask operator<(I32 o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](std::int32_t a, std::int32_t b) { return a < b; });
    }

    Mask operator!=(I32 o) const { return ~(*this == o); }
    Mask operator<=(I32 o) const { return ~(o < *this); }
    Mask operator>(I32 o) const { return o < *this; }
    Mask operator>=(I32 o) const { return ~(*this < o); }

    template <typename Operation>
    static I32 map(I32 a, I32 b, Operation operation)
    {
        return detail::mapLanes<I32>(a, b, operation);
    }

    template <typename Operation>
    static I32 mapUnsigned(I32 a, I32 b, Operation operation)
    {
        return map(a,
                   b,
                   [operation](std::int32_t x, std::int32_t y)
                   {
                       return static_cast<std::int32_t>(
                           operation(static_cast<std::uint32_t>(x),
                                     static_cast<std::uint32_t>(y)));
                   });
    }
#endif

    static I32 zero() { return broadcast(0); }

    I32& operator+=(I32 o) { return *this = *this + o; }
    I32& operator*=(I32 o) { return *this = *this * o; }

    U32 asUnsigned() const;

    // The nearest float to each lane, or the even one of two equally near.
    F32 toFloat() const;

    Native v;
};

// I32's unsigned counterpart, with unsigned comparisons, min and max.
struct U32
{
#if defined(ESIMD_VECTOR_WASM)
    static constexpr int lanes = 4;
    using Native = v128_t;

    static U32 broadcast(std::uint32_t x) { return {wasm_u32x4_splat(x)}; }
    static U32 load(const std::uint32_t* p) { return {wasm_v128_load(p)}; }
    static void store(std::uint32_t* p, U32 a) { wasm_v128_store(p, a.v); }

    U32 operator+(U32 o) const { return {wasm_i32x4_add(v, o.v)}; }
    U32 operator-(U32 o) const { return {wasm_i32x4_sub(v, o.v)}; }
    U32 operator*(U32 o) const { return {wasm_i32x4_mul(v, o.v)}; }

    U32 operator&(U32 o) const { return {wasm_v128_and(v, o.v)}; }
    U32 operator|(U32 o) const { return {wasm_v128_or(v, o.v)}; }
    U32 operator^(U32 o) const { return {wasm_v128_xor(v, o.v)}; }
    U32 operator~() const { return {wasm_v128_not(v)}; }

    U32 operator<<(int amount) const { return {wasm_i32x4_shl(v, amount & 31)}; }
    U32 operator>>(int amount) const { return {wasm_u32x4_shr(v, amount & 31)}; }

    U32 operator<<(U32 amounts) const
    {
        return {detail::shiftLeftEachLane(v, amounts.v)};
    }

    U32 operator>>(U32 amounts) const
    {
        const auto shift = [](std::uint32_t x, std::uint32_t amount)
        { return x >> amount; };
        return {detail::shiftEachLane(v, amounts.v, shift)};
    }

    static U32 min(U32 a, U32 b) { return {wasm_u32x4_min(a.v, b.v)}; }
    static U32 max(U32 a, U32 b) { return {wasm_u32x4_max(a.v, b.v)}; }

    Mask operator==(U32 o) const { return {wasm_i32x4_eq(v, o.v)}; }
    Mask operator!=(U32 o) const { return {wasm_i32x4_ne(v, o.v)}; }
    Mask operator<(U32 o) const { return {wasm_u32x4_lt(v, o.v)}; }
    Mask operator<=(U32 o) const { return {wasm_u32x4_le(v, o.v)}; }
    Mask operator>(U32 o) const { return {wasm_u32x4_gt(v, o.v)}; }
    Mask operator>=(U32 o) const { return {wasm_u32x4_ge(v, o.v)}; }

    I32 asSigned() const { return {v}; }

#elif defined(ESIMD_VECTOR_AVX512)
    static constexpr int lanes = 16;
    using Native = __m512i;

    static U32 broadcast(std::uint32_t x)
    {
        return {_mm512_set1_epi32(static_cast<int>(x))};
    }

    static U32 load(const std::uint32_t* p) { return {_mm512_loadu_si512(p)}; }
    static void store(std::uint32_t* p, U32 a) { _mm512_storeu_si512(p, a.v); }

    U32 operator+(U32 o) const { return {_mm512_add_epi32(v, o.v)}; }
    U32 operator-(U32 o) const { return {_mm512_sub_epi32(v, o.v)}; }
    U32 operator*(U32 o) const { return {_mm512_mullo_epi32(v, o.v)}; }

    U32 operator&(U32 o) const { return {_mm512_and_si512(v, o.v)}; }
    U32 operator|(U32 o) const { return {_mm512_or_si512(v, o.v)}; }
    U32 operator^(U32 o) const { return {_mm512_xor_si512(v, o.v)}; }
    U32 operator~() const { return *this ^ broadcast(0xFFFFFFFFu); }

    U32 operator<<(int amount) const
    {
        return {_mm512_sll_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    U32 operator>>(int amount) const
    {
        return {_mm512_srl_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    U32 operator<<(U32 amounts) const
    {
        return {_mm512_sllv_epi32(v, (amounts & broadcast(31)).v)};
    }

    U32 operator>>(U32 amounts) const
    {
        return {_mm512_srlv_epi32(v, (amounts & broadcast(31)).v)};
    }

    static U32 min(U32 a, U32 b) { return {_mm512_min_epu32(a.v, b.v)}; }
    static U32 max(U32 a, U32 b) { return {_mm512_max_epu32(a.v, b.v)}; }

    Mask operator==(U32 o) const { return {_mm512_cmpeq_epu32_mask(v, o.v)}; }
    Mask operator!=(U32 o) const { return {_mm512_cmpneq_epu32_mask(v, o.v)}; }
    Mask operator<(U32 o) const { return {_mm512_cmplt_epu32_mask(v, o.v)}; }
    Mask operator<=(U32 o) const { return {_mm512_cmple_epu32_mask(v, o.v)}; }
    Mask operator>(U32 o) const { return {_mm512_cmpgt_epu32_mask(v, o.v)}; }
    Mask operator>=(U32 o) const { return {_mm512_cmpge_epu32_mask(v, o.v)}; }

    I32 asSigned() const { return {v}; }

#elif defined(ESIMD_VECTOR_AVX2)
    static constexpr int lanes = 8;
    using Native = __m256i;

    static U32 broadcast(std::uint32_t x)
    {
        return {_mm256_set1_epi32(static_cast<int>(x))};
    }

    static U32 load(const std::uint32_t* p)
    {
        return {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))};
    }

    static void store(std::uint32_t* p, U32 a)
    {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a.v);
    }

    U32 operator+(U32 o) const { return {_mm256_add_epi32(v, o.v)}; }
    U32 operator-(U32 o) const { return {_mm256_sub_epi32(v, o.v)}; }
    U32 operator*(U32 o) const { return {_mm256_mullo_epi32(v, o.v)}; }

    U32 operator&(U32 o) const { return {_mm256_and_si256(v, o.v)}; }
    U32 operator|(U32 o) const { return {_mm256_or_si256(v, o.v)}; }
    U32 operator^(U32 o) const { return {_mm256_xor_si256(v, o.v)}; }
    U32 operator~() const { return *this ^ broadcast(0xFFFFFFFFu); }

    U32 operator<<(int amount) const
    {
        return {_mm256_sll_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    U32 operator>>(int amount) const
    {
        return {_mm256_srl_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    U32 operator<<(U32 amounts) const
    {
        return {_mm256_sllv_epi32(v, (amounts & broadcast(31)).v)};
    }

    U32 operator>>(U32 amounts) const
    {
        return {_mm256_srlv_epi32(v, (amounts & broadcast(31)).v)};
    }

    static U32 min(U32 a, U32 b) { return {_mm256_min_epu32(a.v, b.v)}; }
    static U32 max(U32 a, U32 b) { return {_mm256_max_epu32(a.v, b.v)}; }

    // AVX2 orders signed lanes only: `a <= b` is `min(a, b) == a`, and flipping
    // the sign bits of both sides turns a signed `>` into an unsigned one.
    Mask operator==(U32 o) const { return {_mm256_cmpeq_epi32(v, o.v)}; }
    Mask operator!=(U32 o) const { return ~(*this == o); }
    Mask operator<(U32 o) const { return o > *this; }
    Mask operator<=(U32 o) const { return min(*this, o) == *this; }
    Mask operator>=(U32 o) const { return max(*this, o) == *this; }

    Mask operator>(U32 o) const
    {
        return {
            _mm256_cmpgt_epi32(detail::flipSignBits(v), detail::flipSignBits(o.v))};
    }

    I32 asSigned() const { return {v}; }

#elif defined(ESIMD_VECTOR_SSE2)
    static constexpr int lanes = 4;
    using Native = __m128i;

    static U32 broadcast(std::uint32_t x)
    {
        return {_mm_set1_epi32(static_cast<int>(x))};
    }

    static U32 load(const std::uint32_t* p)
    {
        return {_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))};
    }

    static void store(std::uint32_t* p, U32 a)
    {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a.v);
    }

    U32 operator+(U32 o) const { return {_mm_add_epi32(v, o.v)}; }
    U32 operator-(U32 o) const { return {_mm_sub_epi32(v, o.v)}; }
    U32 operator*(U32 o) const { return {detail::multiplyLow(v, o.v)}; }

    U32 operator&(U32 o) const { return {_mm_and_si128(v, o.v)}; }
    U32 operator|(U32 o) const { return {_mm_or_si128(v, o.v)}; }
    U32 operator^(U32 o) const { return {_mm_xor_si128(v, o.v)}; }
    U32 operator~() const { return *this ^ broadcast(0xFFFFFFFFu); }

    U32 operator<<(int amount) const
    {
        return {_mm_sll_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    U32 operator>>(int amount) const
    {
        return {_mm_srl_epi32(v, _mm_cvtsi32_si128(amount & 31))};
    }

    U32 operator<<(U32 amounts) const
    {
        return {detail::shiftLeftEachLane(v, amounts.v)};
    }

    U32 operator>>(U32 amounts) const
    {
        const auto shift = [](__m128i x, __m128i amount)
        { return _mm_srl_epi32(x, amount); };
        return {detail::shiftEachLane(v, amounts.v, shift)};
    }

    static U32 min(U32 a, U32 b) { return {detail::blend((a < b).v, a.v, b.v)}; }
    static U32 max(U32 a, U32 b) { return {detail::blend((a > b).v, a.v, b.v)}; }

    // SSE2 orders signed lanes only, and flipping the sign bits of both sides
    // turns that into the unsigned order.
    Mask operator==(U32 o) const { return {_mm_cmpeq_epi32(v, o.v)}; }
    Mask operator!=(U32 o) const { return ~(*this == o); }
    Mask operator<(U32 o) const { return o > *this; }
    Mask operator<=(U32 o) const { return ~(*this > o); }
    Mask operator>=(U32 o) const { return ~(o > *this); }

    Mask operator>(U32 o) const
    {
        return {_mm_cmpgt_epi32(detail::flipSignBits(v), detail::flipSignBits(o.v))};
    }

    I32 asSigned() const { return {v}; }

#elif defined(ESIMD_VECTOR_NEON)
    static constexpr int lanes = 4;
    using Native = uint32x4_t;

    static U32 broadcast(std::uint32_t x) { return {vdupq_n_u32(x)}; }
    static U32 load(const std::uint32_t* p) { return {vld1q_u32(p)}; }
    static void store(std::uint32_t* p, U32 a) { vst1q_u32(p, a.v); }

    U32 operator+(U32 o) const { return {vaddq_u32(v, o.v)}; }
    U32 operator-(U32 o) const { return {vsubq_u32(v, o.v)}; }
    U32 operator*(U32 o) const { return {vmulq_u32(v, o.v)}; }

    U32 operator&(U32 o) const { return {vandq_u32(v, o.v)}; }
    U32 operator|(U32 o) const { return {vorrq_u32(v, o.v)}; }
    U32 operator^(U32 o) const { return {veorq_u32(v, o.v)}; }
    U32 operator~() const { return {vmvnq_u32(v)}; }

    U32 operator<<(int amount) const
    {
        return {vshlq_u32(v, vdupq_n_s32(amount & 31))};
    }

    U32 operator>>(int amount) const
    {
        return {vshlq_u32(v, vdupq_n_s32(-(amount & 31)))};
    }

    U32 operator<<(U32 amounts) const
    {
        return {vshlq_u32(v, (amounts & broadcast(31)).asSigned().v)};
    }

    U32 operator>>(U32 amounts) const
    {
        return {vshlq_u32(v, (-(amounts & broadcast(31)).asSigned()).v)};
    }

    static U32 min(U32 a, U32 b) { return {vminq_u32(a.v, b.v)}; }
    static U32 max(U32 a, U32 b) { return {vmaxq_u32(a.v, b.v)}; }

    Mask operator==(U32 o) const { return {vceqq_u32(v, o.v)}; }
    Mask operator!=(U32 o) const { return ~(*this == o); }
    Mask operator<(U32 o) const { return {vcltq_u32(v, o.v)}; }
    Mask operator<=(U32 o) const { return {vcleq_u32(v, o.v)}; }
    Mask operator>(U32 o) const { return {vcgtq_u32(v, o.v)}; }
    Mask operator>=(U32 o) const { return {vcgeq_u32(v, o.v)}; }

    I32 asSigned() const { return {vreinterpretq_s32_u32(v)}; }

#else
    static constexpr int lanes = 4;
    using Native = std::uint32_t[lanes];

    static U32 broadcast(std::uint32_t x)
    {
        U32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = x;
        return result;
    }

    static U32 load(const std::uint32_t* p)
    {
        U32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = p[i];
        return result;
    }

    static void store(std::uint32_t* p, U32 a)
    {
        for (int i = 0; i < lanes; ++i)
            p[i] = a.v[i];
    }

    U32 operator+(U32 o) const
    {
        return map(*this, o, [](std::uint32_t a, std::uint32_t b) { return a + b; });
    }

    U32 operator-(U32 o) const
    {
        return map(*this, o, [](std::uint32_t a, std::uint32_t b) { return a - b; });
    }

    U32 operator*(U32 o) const
    {
        return map(*this, o, [](std::uint32_t a, std::uint32_t b) { return a * b; });
    }

    U32 operator&(U32 o) const
    {
        return map(*this, o, [](std::uint32_t a, std::uint32_t b) { return a & b; });
    }

    U32 operator|(U32 o) const
    {
        return map(*this, o, [](std::uint32_t a, std::uint32_t b) { return a | b; });
    }

    U32 operator^(U32 o) const
    {
        return map(*this, o, [](std::uint32_t a, std::uint32_t b) { return a ^ b; });
    }

    U32 operator~() const { return *this ^ broadcast(0xFFFFFFFFu); }

    U32 operator<<(int amount) const
    {
        return *this << broadcast(static_cast<std::uint32_t>(amount));
    }

    U32 operator>>(int amount) const
    {
        return *this >> broadcast(static_cast<std::uint32_t>(amount));
    }

    U32 operator<<(U32 amounts) const
    {
        return map(*this,
                   amounts,
                   [](std::uint32_t a, std::uint32_t b) { return a << (b & 31u); });
    }

    U32 operator>>(U32 amounts) const
    {
        return map(*this,
                   amounts,
                   [](std::uint32_t a, std::uint32_t b) { return a >> (b & 31u); });
    }

    static U32 min(U32 a, U32 b)
    {
        return map(
            a, b, [](std::uint32_t x, std::uint32_t y) { return x < y ? x : y; });
    }

    static U32 max(U32 a, U32 b)
    {
        return map(
            a, b, [](std::uint32_t x, std::uint32_t y) { return x > y ? x : y; });
    }

    Mask operator==(U32 o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](std::uint32_t a, std::uint32_t b) { return a == b; });
    }

    Mask operator<(U32 o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](std::uint32_t a, std::uint32_t b) { return a < b; });
    }

    Mask operator!=(U32 o) const { return ~(*this == o); }
    Mask operator<=(U32 o) const { return ~(o < *this); }
    Mask operator>(U32 o) const { return o < *this; }
    Mask operator>=(U32 o) const { return ~(*this < o); }

    I32 asSigned() const
    {
        return detail::mapLanes<I32>(
            *this, [](std::uint32_t a) { return static_cast<std::int32_t>(a); });
    }

    template <typename Operation>
    static U32 map(U32 a, U32 b, Operation operation)
    {
        return detail::mapLanes<U32>(a, b, operation);
    }
#endif

    static U32 zero() { return broadcast(0); }

    static U32 laneIndices(std::uint32_t start)
    {
        return I32::laneIndices(static_cast<std::int32_t>(start)).asUnsigned();
    }

    U32& operator+=(U32 o) { return *this = *this + o; }
    U32& operator*=(U32 o) { return *this = *this * o; }

    // Rounds as `I32::toFloat` does.
    F32 toFloat() const;

    Native v;
};

inline U32 I32::asUnsigned() const
{
#if defined(ESIMD_VECTOR_NEON)
    return {vreinterpretq_u32_s32(v)};
#elif defined(ESIMD_VECTOR_SCALAR)
    return detail::mapLanes<U32>(
        *this, [](std::int32_t a) { return static_cast<std::uint32_t>(a); });
#else
    return {v};
#endif
}

inline Mask Mask::firstLanes(int count)
{
    return I32::laneIndices(0) < I32::broadcast(count);
}

/*
A vector of floats, one register wide.

Deliberately small: load, store, broadcast, arithmetic, square root, absolute
value, rounding, min/max, comparisons, a horizontal sum, and the lane rearrangements
(interleave, deinterleave, reverse, and the free function `transpose`) that a
kernel over packed pairs needs. Each is one instruction or a short fixed
sequence on every SIMD backend below.

A comparison with NaN is false, except `!=`, which is true. Negation and `abs`
change the sign bit alone, that of a zero or a NaN included.

`floor`, `ceil`, `trunc` and `roundEven`, which rounds halves to the even integer,
take every value: a zero result has the sign of its operand, an infinity stays as
it is and a NaN gives a NaN.

The rearrangements are defined over the WHOLE register, not per 128-bit half as
the AVX unpack and shuffle instructions are, so a kernel written once against
`lanes` means the same thing at every width.

`loadBroadcast` is the one that looks redundant next to `broadcast` and is not.
An outer-product microkernel - the shape a convolution takes once its weights
are packed with the output channel innermost - spends one of these per input
element and nothing else on that operand, and every backend has a single
instruction that loads and splats in one go (`ld1r`, `vbroadcastss`). Written as
`broadcast(*p)` it is a scalar load into the wrong register file followed by a
cross-file move, which on some cores is a dozen cycles of latency in the middle
of the reduction.

Loads and stores are UNALIGNED. A tensor slice starts at whatever channel
offset the graph gave it, so alignment cannot be assumed; on every CPU this
targets an unaligned load of an aligned address costs nothing.
*/
struct F32
{
#if defined(ESIMD_VECTOR_WASM)
    static constexpr int lanes = 4;
    using Native = v128_t;

    // The engine maps SIMD128 onto the host's registers: 16 on x86-64, 32 on
    // arm64. A tile sized for the smaller file spills on neither.
    static constexpr int registers = 16;

    static F32 zero() { return {wasm_f32x4_const_splat(0.f)}; }
    static F32 broadcast(float x) { return {wasm_f32x4_splat(x)}; }
    static F32 load(const float* p) { return {wasm_v128_load(p)}; }
    static F32 loadBroadcast(const float* p) { return {wasm_v128_load32_splat(p)}; }
    static void store(float* p, F32 a) { wasm_v128_store(p, a.v); }

    F32 operator+(F32 o) const { return {wasm_f32x4_add(v, o.v)}; }
    F32 operator-(F32 o) const { return {wasm_f32x4_sub(v, o.v)}; }
    F32 operator*(F32 o) const { return {wasm_f32x4_mul(v, o.v)}; }
    F32 operator/(F32 o) const { return {wasm_f32x4_div(v, o.v)}; }
    F32 operator-() const { return {wasm_f32x4_neg(v)}; }

    Mask operator==(F32 o) const { return {wasm_f32x4_eq(v, o.v)}; }
    Mask operator!=(F32 o) const { return {wasm_f32x4_ne(v, o.v)}; }
    Mask operator<(F32 o) const { return {wasm_f32x4_lt(v, o.v)}; }
    Mask operator<=(F32 o) const { return {wasm_f32x4_le(v, o.v)}; }
    Mask operator>(F32 o) const { return {wasm_f32x4_gt(v, o.v)}; }
    Mask operator>=(F32 o) const { return {wasm_f32x4_ge(v, o.v)}; }

    static F32 fromBits(I32 a) { return {a.v}; }
    static F32 fromBits(U32 a) { return {a.v}; }
    I32 asSigned() const { return {v}; }
    U32 asUnsigned() const { return {v}; }

    static F32 abs(F32 a) { return {wasm_f32x4_abs(a.v)}; }

    // pmin(b, a) is `a < b ? a : b`, exactly SSE's minps(a, b), NaN and signed
    // zero included; f32x4.min would propagate NaN instead.
    static F32 min(F32 a, F32 b) { return {wasm_f32x4_pmin(b.v, a.v)}; }
    static F32 max(F32 a, F32 b) { return {wasm_f32x4_pmax(b.v, a.v)}; }

    // Standard SIMD128 has no fused multiply-add (only relaxed SIMD does).
    F32 fma(F32 a, F32 b) const
    {
        return {wasm_f32x4_add(v, wasm_f32x4_mul(a.v, b.v))};
    }

    F32 fnma(F32 a, F32 b) const
    {
        return {wasm_f32x4_sub(v, wasm_f32x4_mul(a.v, b.v))};
    }

    static F32 sqrt(F32 a) { return {wasm_f32x4_sqrt(a.v)}; }

    static F32 floor(F32 a) { return {wasm_f32x4_floor(a.v)}; }
    static F32 ceil(F32 a) { return {wasm_f32x4_ceil(a.v)}; }
    static F32 trunc(F32 a) { return {wasm_f32x4_trunc(a.v)}; }
    static F32 roundEven(F32 a) { return {wasm_f32x4_nearest(a.v)}; }

    static F32 interleaveLow(F32 a, F32 b)
    {
        return {wasm_i32x4_shuffle(a.v, b.v, 0, 4, 1, 5)};
    }

    static F32 interleaveHigh(F32 a, F32 b)
    {
        return {wasm_i32x4_shuffle(a.v, b.v, 2, 6, 3, 7)};
    }

    static F32 deinterleaveEven(F32 a, F32 b)
    {
        return {wasm_i32x4_shuffle(a.v, b.v, 0, 2, 4, 6)};
    }

    static F32 deinterleaveOdd(F32 a, F32 b)
    {
        return {wasm_i32x4_shuffle(a.v, b.v, 1, 3, 5, 7)};
    }

    F32 reverse() const { return {wasm_i32x4_shuffle(v, v, 3, 2, 1, 0)}; }

    float reduceAdd() const
    {
        const auto sum = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 2, 3));
        return wasm_f32x4_extract_lane(sum, 0) + wasm_f32x4_extract_lane(sum, 1);
    }

#elif defined(ESIMD_VECTOR_AVX512)
    static constexpr int lanes = 16;
    using Native = __m512;

    static constexpr int registers = 32;

    static F32 zero() { return {_mm512_setzero_ps()}; }
    static F32 broadcast(float x) { return {_mm512_set1_ps(x)}; }
    static F32 load(const float* p) { return {_mm512_loadu_ps(p)}; }
    static F32 loadBroadcast(const float* p) { return {_mm512_set1_ps(*p)}; }
    static void store(float* p, F32 a) { _mm512_storeu_ps(p, a.v); }

    F32 operator+(F32 o) const { return {_mm512_add_ps(v, o.v)}; }
    F32 operator-(F32 o) const { return {_mm512_sub_ps(v, o.v)}; }
    F32 operator*(F32 o) const { return {_mm512_mul_ps(v, o.v)}; }
    F32 operator/(F32 o) const { return {_mm512_div_ps(v, o.v)}; }

    F32 operator-() const
    {
        return fromBits(asSigned() ^ I32::broadcast(INT32_MIN));
    }

    Mask operator==(F32 o) const { return compare<_CMP_EQ_OQ>(o); }
    Mask operator!=(F32 o) const { return compare<_CMP_NEQ_UQ>(o); }
    Mask operator<(F32 o) const { return compare<_CMP_LT_OQ>(o); }
    Mask operator<=(F32 o) const { return compare<_CMP_LE_OQ>(o); }
    Mask operator>(F32 o) const { return compare<_CMP_GT_OQ>(o); }
    Mask operator>=(F32 o) const { return compare<_CMP_GE_OQ>(o); }

    template <int Predicate>
    Mask compare(F32 o) const
    {
        return {_mm512_cmp_ps_mask(v, o.v, Predicate)};
    }

    static F32 fromBits(I32 a) { return {_mm512_castsi512_ps(a.v)}; }
    static F32 fromBits(U32 a) { return {_mm512_castsi512_ps(a.v)}; }
    I32 asSigned() const { return {_mm512_castps_si512(v)}; }
    U32 asUnsigned() const { return {_mm512_castps_si512(v)}; }

    static F32 abs(F32 a) { return {_mm512_abs_ps(a.v)}; }

    static F32 min(F32 a, F32 b) { return {_mm512_min_ps(a.v, b.v)}; }
    static F32 max(F32 a, F32 b) { return {_mm512_max_ps(a.v, b.v)}; }

    // this + a * b, as one instruction.
    F32 fma(F32 a, F32 b) const { return {_mm512_fmadd_ps(a.v, b.v, v)}; }

    // this - a * b, as one instruction.
    F32 fnma(F32 a, F32 b) const { return {_mm512_fnmadd_ps(a.v, b.v, v)}; }

    static F32 sqrt(F32 a) { return {_mm512_sqrt_ps(a.v)}; }

    static F32 floor(F32 a) { return round<_MM_FROUND_TO_NEG_INF>(a); }
    static F32 ceil(F32 a) { return round<_MM_FROUND_TO_POS_INF>(a); }
    static F32 trunc(F32 a) { return round<_MM_FROUND_TO_ZERO>(a); }
    static F32 roundEven(F32 a) { return round<_MM_FROUND_TO_NEAREST_INT>(a); }

    template <int Direction>
    static F32 round(F32 a)
    {
        return {_mm512_roundscale_ps(a.v, Direction | _MM_FROUND_NO_EXC)};
    }

    // In a two-source permute, indices 16 to 31 select from b.
    static F32 interleaveLow(F32 a, F32 b)
    {
        const auto indices = _mm512_setr_epi32(
            0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        return {_mm512_permutex2var_ps(a.v, indices, b.v)};
    }

    static F32 interleaveHigh(F32 a, F32 b)
    {
        const auto indices = _mm512_setr_epi32(
            8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        return {_mm512_permutex2var_ps(a.v, indices, b.v)};
    }

    static F32 deinterleaveEven(F32 a, F32 b)
    {
        const auto indices = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        return {_mm512_permutex2var_ps(a.v, indices, b.v)};
    }

    static F32 deinterleaveOdd(F32 a, F32 b)
    {
        const auto indices = _mm512_setr_epi32(
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        return {_mm512_permutex2var_ps(a.v, indices, b.v)};
    }

    F32 reverse() const
    {
        const auto indices =
            _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        return {_mm512_permutexvar_ps(indices, v)};
    }

    float reduceAdd() const { return _mm512_reduce_add_ps(v); }

#elif defined(ESIMD_VECTOR_AVX2)
    static constexpr int lanes = 8;
    using Native = __m256;

    static constexpr int registers = 16;

    static F32 zero() { return {_mm256_setzero_ps()}; }
    static F32 broadcast(float x) { return {_mm256_set1_ps(x)}; }
    static F32 load(const float* p) { return {_mm256_loadu_ps(p)}; }
    static F32 loadBroadcast(const float* p) { return {_mm256_broadcast_ss(p)}; }
    static void store(float* p, F32 a) { _mm256_storeu_ps(p, a.v); }

    F32 operator+(F32 o) const { return {_mm256_add_ps(v, o.v)}; }
    F32 operator-(F32 o) const { return {_mm256_sub_ps(v, o.v)}; }
    F32 operator*(F32 o) const { return {_mm256_mul_ps(v, o.v)}; }
    F32 operator/(F32 o) const { return {_mm256_div_ps(v, o.v)}; }
    F32 operator-() const { return {_mm256_xor_ps(v, _mm256_set1_ps(-0.f))}; }

    Mask operator==(F32 o) const { return compare<_CMP_EQ_OQ>(o); }
    Mask operator!=(F32 o) const { return compare<_CMP_NEQ_UQ>(o); }
    Mask operator<(F32 o) const { return compare<_CMP_LT_OQ>(o); }
    Mask operator<=(F32 o) const { return compare<_CMP_LE_OQ>(o); }
    Mask operator>(F32 o) const { return compare<_CMP_GT_OQ>(o); }
    Mask operator>=(F32 o) const { return compare<_CMP_GE_OQ>(o); }

    template <int Predicate>
    Mask compare(F32 o) const
    {
        return {_mm256_castps_si256(_mm256_cmp_ps(v, o.v, Predicate))};
    }

    static F32 fromBits(I32 a) { return {_mm256_castsi256_ps(a.v)}; }
    static F32 fromBits(U32 a) { return {_mm256_castsi256_ps(a.v)}; }
    I32 asSigned() const { return {_mm256_castps_si256(v)}; }
    U32 asUnsigned() const { return {_mm256_castps_si256(v)}; }

    static F32 abs(F32 a) { return {_mm256_andnot_ps(_mm256_set1_ps(-0.f), a.v)}; }

    static F32 min(F32 a, F32 b) { return {_mm256_min_ps(a.v, b.v)}; }
    static F32 max(F32 a, F32 b) { return {_mm256_max_ps(a.v, b.v)}; }

    F32 fma(F32 a, F32 b) const
    {
#if defined(ESIMD_VECTOR_AVX2_FMA)
        return {_mm256_fmadd_ps(a.v, b.v, v)};
#else
        // -mavx2 without -mfma: the compiler still contracts this where the
        // consumer allows it, which is the point of the header being inline.
        return {_mm256_add_ps(v, _mm256_mul_ps(a.v, b.v))};
#endif
    }

    F32 fnma(F32 a, F32 b) const
    {
#if defined(ESIMD_VECTOR_AVX2_FMA)
        return {_mm256_fnmadd_ps(a.v, b.v, v)};
#else
        return {_mm256_sub_ps(v, _mm256_mul_ps(a.v, b.v))};
#endif
    }

    static F32 sqrt(F32 a) { return {_mm256_sqrt_ps(a.v)}; }

    static F32 floor(F32 a) { return round<_MM_FROUND_TO_NEG_INF>(a); }
    static F32 ceil(F32 a) { return round<_MM_FROUND_TO_POS_INF>(a); }
    static F32 trunc(F32 a) { return round<_MM_FROUND_TO_ZERO>(a); }
    static F32 roundEven(F32 a) { return round<_MM_FROUND_TO_NEAREST_INT>(a); }

    template <int Direction>
    static F32 round(F32 a)
    {
        return {_mm256_round_ps(a.v, Direction | _MM_FROUND_NO_EXC)};
    }

    static F32 interleaveLow(F32 a, F32 b)
    {
        const auto low = _mm256_unpacklo_ps(a.v, b.v);
        const auto high = _mm256_unpackhi_ps(a.v, b.v);
        return {_mm256_permute2f128_ps(low, high, 0x20)};
    }

    static F32 interleaveHigh(F32 a, F32 b)
    {
        const auto low = _mm256_unpacklo_ps(a.v, b.v);
        const auto high = _mm256_unpackhi_ps(a.v, b.v);
        return {_mm256_permute2f128_ps(low, high, 0x31)};
    }

    static F32 deinterleaveEven(F32 a, F32 b)
    {
        const auto halves = _mm256_shuffle_ps(a.v, b.v, _MM_SHUFFLE(2, 0, 2, 0));
        const auto pairs = _mm256_castps_pd(halves);
        const auto ordered = _mm256_permute4x64_pd(pairs, _MM_SHUFFLE(3, 1, 2, 0));
        return {_mm256_castpd_ps(ordered)};
    }

    static F32 deinterleaveOdd(F32 a, F32 b)
    {
        const auto halves = _mm256_shuffle_ps(a.v, b.v, _MM_SHUFFLE(3, 1, 3, 1));
        const auto pairs = _mm256_castps_pd(halves);
        const auto ordered = _mm256_permute4x64_pd(pairs, _MM_SHUFFLE(3, 1, 2, 0));
        return {_mm256_castpd_ps(ordered)};
    }

    F32 reverse() const
    {
        const auto indices = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        return {_mm256_permutevar8x32_ps(v, indices)};
    }

    float reduceAdd() const
    {
        const auto low = _mm256_castps256_ps128(v);
        const auto high = _mm256_extractf128_ps(v, 1);
        auto sum = _mm_add_ps(low, high);
        sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
        return _mm_cvtss_f32(sum);
    }

#elif defined(ESIMD_VECTOR_SSE2)
    static constexpr int lanes = 4;
    using Native = __m128;

    static constexpr int registers = 16;

    static F32 zero() { return {_mm_setzero_ps()}; }
    static F32 broadcast(float x) { return {_mm_set1_ps(x)}; }
    static F32 load(const float* p) { return {_mm_loadu_ps(p)}; }
    static F32 loadBroadcast(const float* p) { return {_mm_load1_ps(p)}; }
    static void store(float* p, F32 a) { _mm_storeu_ps(p, a.v); }

    F32 operator+(F32 o) const { return {_mm_add_ps(v, o.v)}; }
    F32 operator-(F32 o) const { return {_mm_sub_ps(v, o.v)}; }
    F32 operator*(F32 o) const { return {_mm_mul_ps(v, o.v)}; }
    F32 operator/(F32 o) const { return {_mm_div_ps(v, o.v)}; }
    F32 operator-() const { return {_mm_xor_ps(v, _mm_set1_ps(-0.f))}; }

    Mask operator==(F32 o) const { return {_mm_castps_si128(_mm_cmpeq_ps(v, o.v))}; }
    Mask operator!=(F32 o) const
    {
        return {_mm_castps_si128(_mm_cmpneq_ps(v, o.v))};
    }
    Mask operator<(F32 o) const { return {_mm_castps_si128(_mm_cmplt_ps(v, o.v))}; }
    Mask operator<=(F32 o) const { return {_mm_castps_si128(_mm_cmple_ps(v, o.v))}; }
    Mask operator>(F32 o) const { return {_mm_castps_si128(_mm_cmpgt_ps(v, o.v))}; }
    Mask operator>=(F32 o) const { return {_mm_castps_si128(_mm_cmpge_ps(v, o.v))}; }

    static F32 fromBits(I32 a) { return {_mm_castsi128_ps(a.v)}; }
    static F32 fromBits(U32 a) { return {_mm_castsi128_ps(a.v)}; }
    I32 asSigned() const { return {_mm_castps_si128(v)}; }
    U32 asUnsigned() const { return {_mm_castps_si128(v)}; }

    static F32 abs(F32 a) { return {_mm_andnot_ps(_mm_set1_ps(-0.f), a.v)}; }

    static F32 min(F32 a, F32 b) { return {_mm_min_ps(a.v, b.v)}; }
    static F32 max(F32 a, F32 b) { return {_mm_max_ps(a.v, b.v)}; }

    F32 fma(F32 a, F32 b) const { return {_mm_add_ps(v, _mm_mul_ps(a.v, b.v))}; }
    F32 fnma(F32 a, F32 b) const { return {_mm_sub_ps(v, _mm_mul_ps(a.v, b.v))}; }

    static F32 sqrt(F32 a) { return {_mm_sqrt_ps(a.v)}; }

    // SSE2 has no rounding instruction, so these go through an integer.
    static F32 trunc(F32 a) { return a.fromWhole(_mm_cvttps_epi32(a.v)); }
    static F32 roundEven(F32 a) { return a.fromWhole(_mm_cvtps_epi32(a.v)); }

    static F32 floor(F32 a)
    {
        const auto whole = trunc(a);
        const auto isAbove = _mm_cmpgt_ps(whole.v, a.v);
        return {_mm_sub_ps(whole.v, _mm_and_ps(isAbove, _mm_set1_ps(1.f)))};
    }

    // Subtracts -1 rather than adding 1, since -0 plus 0 is +0.
    static F32 ceil(F32 a)
    {
        const auto whole = trunc(a);
        const auto isBelow = _mm_cmplt_ps(whole.v, a.v);
        return {_mm_sub_ps(whole.v, _mm_and_ps(isBelow, _mm_set1_ps(-1.f)))};
    }

    // These lanes rounded to the integers `whole`. A lane of 2^23 or more in
    // magnitude has no fraction and may not fit an integer, so it stays as it is,
    // as an infinity and a NaN do. An integer has no -0, hence the sign bit.
    F32 fromWhole(__m128i whole) const
    {
        const auto signBit = _mm_set1_ps(-0.f);
        const auto rounded =
            _mm_or_ps(_mm_cvtepi32_ps(whole), _mm_and_ps(v, signBit));
        const auto hasFraction =
            _mm_cmplt_ps(_mm_andnot_ps(signBit, v), _mm_set1_ps(8388608.f));
        return {_mm_or_ps(_mm_and_ps(hasFraction, rounded),
                          _mm_andnot_ps(hasFraction, v))};
    }

    static F32 interleaveLow(F32 a, F32 b) { return {_mm_unpacklo_ps(a.v, b.v)}; }
    static F32 interleaveHigh(F32 a, F32 b) { return {_mm_unpackhi_ps(a.v, b.v)}; }

    static F32 deinterleaveEven(F32 a, F32 b)
    {
        return {_mm_shuffle_ps(a.v, b.v, _MM_SHUFFLE(2, 0, 2, 0))};
    }

    static F32 deinterleaveOdd(F32 a, F32 b)
    {
        return {_mm_shuffle_ps(a.v, b.v, _MM_SHUFFLE(3, 1, 3, 1))};
    }

    F32 reverse() const { return {_mm_shuffle_ps(v, v, _MM_SHUFFLE(0, 1, 2, 3))}; }

    float reduceAdd() const
    {
        auto sum = _mm_add_ps(v, _mm_movehl_ps(v, v));
        sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
        return _mm_cvtss_f32(sum);
    }

#elif defined(ESIMD_VECTOR_NEON)
    static constexpr int lanes = 4;
    using Native = float32x4_t;

    static constexpr int registers = 32;

    static F32 zero() { return {vdupq_n_f32(0.f)}; }
    static F32 broadcast(float x) { return {vdupq_n_f32(x)}; }
    static F32 load(const float* p) { return {vld1q_f32(p)}; }
    static F32 loadBroadcast(const float* p) { return {vld1q_dup_f32(p)}; }
    static void store(float* p, F32 a) { vst1q_f32(p, a.v); }

    F32 operator+(F32 o) const { return {vaddq_f32(v, o.v)}; }
    F32 operator-(F32 o) const { return {vsubq_f32(v, o.v)}; }
    F32 operator*(F32 o) const { return {vmulq_f32(v, o.v)}; }
    F32 operator/(F32 o) const { return {vdivq_f32(v, o.v)}; }
    F32 operator-() const { return {vnegq_f32(v)}; }

    Mask operator==(F32 o) const { return {vceqq_f32(v, o.v)}; }
    Mask operator!=(F32 o) const { return ~(*this == o); }
    Mask operator<(F32 o) const { return {vcltq_f32(v, o.v)}; }
    Mask operator<=(F32 o) const { return {vcleq_f32(v, o.v)}; }
    Mask operator>(F32 o) const { return {vcgtq_f32(v, o.v)}; }
    Mask operator>=(F32 o) const { return {vcgeq_f32(v, o.v)}; }

    static F32 fromBits(I32 a) { return {vreinterpretq_f32_s32(a.v)}; }
    static F32 fromBits(U32 a) { return {vreinterpretq_f32_u32(a.v)}; }
    I32 asSigned() const { return {vreinterpretq_s32_f32(v)}; }
    U32 asUnsigned() const { return {vreinterpretq_u32_f32(v)}; }

    static F32 abs(F32 a) { return {vabsq_f32(a.v)}; }

    static F32 min(F32 a, F32 b) { return {vminq_f32(a.v, b.v)}; }
    static F32 max(F32 a, F32 b) { return {vmaxq_f32(a.v, b.v)}; }

    F32 fma(F32 a, F32 b) const { return {vfmaq_f32(v, a.v, b.v)}; }
    F32 fnma(F32 a, F32 b) const { return {vfmsq_f32(v, a.v, b.v)}; }

    static F32 sqrt(F32 a) { return {vsqrtq_f32(a.v)}; }

    static F32 floor(F32 a) { return {vrndmq_f32(a.v)}; }
    static F32 ceil(F32 a) { return {vrndpq_f32(a.v)}; }
    static F32 trunc(F32 a) { return {vrndq_f32(a.v)}; }
    static F32 roundEven(F32 a) { return {vrndnq_f32(a.v)}; }

    static F32 interleaveLow(F32 a, F32 b) { return {vzip1q_f32(a.v, b.v)}; }
    static F32 interleaveHigh(F32 a, F32 b) { return {vzip2q_f32(a.v, b.v)}; }
    static F32 deinterleaveEven(F32 a, F32 b) { return {vuzp1q_f32(a.v, b.v)}; }
    static F32 deinterleaveOdd(F32 a, F32 b) { return {vuzp2q_f32(a.v, b.v)}; }

    F32 reverse() const
    {
        const auto swapped = vrev64q_f32(v);
        return {vextq_f32(swapped, swapped, 2)};
    }

    float reduceAdd() const { return vaddvq_f32(v); }

#else
    // No SIMD for this target. Present so a kernel written against this header
    // still COMPILES and still gives the right answer everywhere; it is not
    // expected to be fast, and no shipping target reaches it.
    static constexpr int lanes = 4;
    static constexpr int registers = 16;
    using Native = float[lanes];

    static F32 zero() { return broadcast(0.f); }

    static F32 broadcast(float x)
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = x;
        return result;
    }

    static F32 load(const float* p)
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = p[i];
        return result;
    }

    static F32 loadBroadcast(const float* p) { return broadcast(*p); }

    static void store(float* p, F32 a)
    {
        for (int i = 0; i < lanes; ++i)
            p[i] = a.v[i];
    }

    F32 operator+(F32 o) const
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] + o.v[i];
        return result;
    }

    F32 operator-(F32 o) const
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] - o.v[i];
        return result;
    }

    F32 operator*(F32 o) const
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] * o.v[i];
        return result;
    }

    F32 operator/(F32 o) const
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] / o.v[i];
        return result;
    }

    F32 operator-() const
    {
        return fromBits(asUnsigned() ^ U32::broadcast(0x80000000u));
    }

    Mask operator==(F32 o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](float a, float b) { return a == b; });
    }

    Mask operator<(F32 o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](float a, float b) { return a < b; });
    }

    Mask operator<=(F32 o) const
    {
        return detail::mapLanes<Mask>(
            *this, o, [](float a, float b) { return a <= b; });
    }

    Mask operator!=(F32 o) const { return ~(*this == o); }
    Mask operator>(F32 o) const { return o < *this; }
    Mask operator>=(F32 o) const { return o <= *this; }

    static F32 fromBits(I32 a) { return fromBits(a.asUnsigned()); }

    static F32 fromBits(U32 a)
    {
        F32 result {};
        std::memcpy(result.v, a.v, sizeof(result.v));
        return result;
    }

    I32 asSigned() const { return asUnsigned().asSigned(); }

    U32 asUnsigned() const
    {
        U32 result {};
        std::memcpy(result.v, v, sizeof(result.v));
        return result;
    }

    static F32 abs(F32 a)
    {
        return fromBits(a.asUnsigned() & U32::broadcast(0x7FFFFFFFu));
    }

    static F32 min(F32 a, F32 b)
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i];
        return result;
    }

    static F32 max(F32 a, F32 b)
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i];
        return result;
    }

    F32 fma(F32 a, F32 b) const
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] + a.v[i] * b.v[i];
        return result;
    }

    F32 fnma(F32 a, F32 b) const
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] - a.v[i] * b.v[i];
        return result;
    }

    static F32 sqrt(F32 a)
    {
        F32 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = std::sqrt(a.v[i]);
        return result;
    }

    static F32 floor(F32 a)
    {
        return detail::mapLanes<F32>(a, [](float x) { return std::floor(x); });
    }

    static F32 ceil(F32 a)
    {
        return detail::mapLanes<F32>(a, [](float x) { return std::ceil(x); });
    }

    static F32 trunc(F32 a)
    {
        return detail::mapLanes<F32>(a, [](float x) { return std::trunc(x); });
    }

    static F32 roundEven(F32 a)
    {
        return detail::mapLanes<F32>(a, [](float x) { return std::nearbyint(x); });
    }

    static F32 interleaveLow(F32 a, F32 b)
    {
        return {{a.v[0], b.v[0], a.v[1], b.v[1]}};
    }

    static F32 interleaveHigh(F32 a, F32 b)
    {
        return {{a.v[2], b.v[2], a.v[3], b.v[3]}};
    }

    static F32 deinterleaveEven(F32 a, F32 b)
    {
        return {{a.v[0], a.v[2], b.v[0], b.v[2]}};
    }

    static F32 deinterleaveOdd(F32 a, F32 b)
    {
        return {{a.v[1], a.v[3], b.v[1], b.v[3]}};
    }

    F32 reverse() const { return {{v[3], v[2], v[1], v[0]}}; }

    float reduceAdd() const
    {
        auto sum = 0.f;
        for (int i = 0; i < lanes; ++i)
            sum += v[i];
        return sum;
    }
#endif

    F32& operator+=(F32 o) { return *this = *this + o; }
    F32& operator*=(F32 o) { return *this = *this * o; }

    // Rounds each lane toward zero. A lane out of the integer's range gives the
    // nearest end of it, and NaN gives 0.
    I32 toSigned() const;
    U32 toUnsigned() const;

    // The minimum and maximum of std::fmin and std::fmax: where one operand is NaN,
    // the result is the other. Where both are, it is `a`. These order -0 below +0,
    // so fmin of the two is -0 and fmax is +0, whichever comes first. On NEON a
    // signalling NaN in either operand gives a quiet NaN instead. `min` and `max`
    // are faster except on NEON, and differ between backends for a NaN and for two
    // zeros.
    static F32 fmin(F32 a, F32 b);
    static F32 fmax(F32 a, F32 b);

    Native v;
};

// F32's double-precision counterpart: the same register, half the lanes, and on
// every backend the same choice of fused multiply-add, min/max and sum order.
//
// It alone has `truncate`, which rounds each lane toward zero, and `storeTruncated`,
// which writes the same values as `lanes` 32-bit integers. Both convert through
// an integer, once when used together, so every truncated value has to fit in an
// std::int32_t: for any other lane, and for NaN, each backend gives a different
// result, and on the scalar one the conversion is undefined behaviour. Lanes
// between -1 and 0 become +0, never -0.
struct F64
{
#if defined(ESIMD_VECTOR_WASM)
    static constexpr int lanes = 2;
    using Native = v128_t;

    static constexpr int registers = 16;

    static F64 zero() { return {wasm_f64x2_const_splat(0.0)}; }
    static F64 broadcast(double x) { return {wasm_f64x2_splat(x)}; }
    static F64 load(const double* p) { return {wasm_v128_load(p)}; }
    static F64 loadBroadcast(const double* p) { return {wasm_v128_load64_splat(p)}; }
    static void store(double* p, F64 a) { wasm_v128_store(p, a.v); }

    F64 operator+(F64 o) const { return {wasm_f64x2_add(v, o.v)}; }
    F64 operator-(F64 o) const { return {wasm_f64x2_sub(v, o.v)}; }
    F64 operator*(F64 o) const { return {wasm_f64x2_mul(v, o.v)}; }

    static F64 min(F64 a, F64 b) { return {wasm_f64x2_pmin(b.v, a.v)}; }
    static F64 max(F64 a, F64 b) { return {wasm_f64x2_pmax(b.v, a.v)}; }

    F64 fma(F64 a, F64 b) const
    {
        return {wasm_f64x2_add(v, wasm_f64x2_mul(a.v, b.v))};
    }

    F64 fnma(F64 a, F64 b) const
    {
        return {wasm_f64x2_sub(v, wasm_f64x2_mul(a.v, b.v))};
    }

    static F64 sqrt(F64 a) { return {wasm_f64x2_sqrt(a.v)}; }

    static F64 truncate(F64 a)
    {
        return {wasm_f64x2_convert_low_i32x4(wasm_i32x4_trunc_sat_f64x2_zero(a.v))};
    }

    static void storeTruncated(std::int32_t* p, F64 a)
    {
        wasm_v128_store64_lane(p, wasm_i32x4_trunc_sat_f64x2_zero(a.v), 0);
    }

    static F64 interleaveLow(F64 a, F64 b)
    {
        return {wasm_i64x2_shuffle(a.v, b.v, 0, 2)};
    }

    static F64 interleaveHigh(F64 a, F64 b)
    {
        return {wasm_i64x2_shuffle(a.v, b.v, 1, 3)};
    }

    static F64 deinterleaveEven(F64 a, F64 b)
    {
        return {wasm_i64x2_shuffle(a.v, b.v, 0, 2)};
    }

    static F64 deinterleaveOdd(F64 a, F64 b)
    {
        return {wasm_i64x2_shuffle(a.v, b.v, 1, 3)};
    }

    F64 reverse() const { return {wasm_i64x2_shuffle(v, v, 1, 0)}; }

    double reduceAdd() const
    {
        return wasm_f64x2_extract_lane(v, 0) + wasm_f64x2_extract_lane(v, 1);
    }

#elif defined(ESIMD_VECTOR_AVX512)
    static constexpr int lanes = 8;
    using Native = __m512d;

    static constexpr int registers = 32;

    static F64 zero() { return {_mm512_setzero_pd()}; }
    static F64 broadcast(double x) { return {_mm512_set1_pd(x)}; }
    static F64 load(const double* p) { return {_mm512_loadu_pd(p)}; }
    static F64 loadBroadcast(const double* p) { return {_mm512_set1_pd(*p)}; }
    static void store(double* p, F64 a) { _mm512_storeu_pd(p, a.v); }

    F64 operator+(F64 o) const { return {_mm512_add_pd(v, o.v)}; }
    F64 operator-(F64 o) const { return {_mm512_sub_pd(v, o.v)}; }
    F64 operator*(F64 o) const { return {_mm512_mul_pd(v, o.v)}; }

    static F64 min(F64 a, F64 b) { return {_mm512_min_pd(a.v, b.v)}; }
    static F64 max(F64 a, F64 b) { return {_mm512_max_pd(a.v, b.v)}; }

    F64 fma(F64 a, F64 b) const { return {_mm512_fmadd_pd(a.v, b.v, v)}; }
    F64 fnma(F64 a, F64 b) const { return {_mm512_fnmadd_pd(a.v, b.v, v)}; }

    static F64 sqrt(F64 a) { return {_mm512_sqrt_pd(a.v)}; }

    static F64 truncate(F64 a)
    {
        return {_mm512_cvtepi32_pd(_mm512_cvttpd_epi32(a.v))};
    }

    static void storeTruncated(std::int32_t* p, F64 a)
    {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm512_cvttpd_epi32(a.v));
    }

    // In a two-source permute, indices 8 to 15 select from b.
    static F64 interleaveLow(F64 a, F64 b)
    {
        const auto indices = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
        return {_mm512_permutex2var_pd(a.v, indices, b.v)};
    }

    static F64 interleaveHigh(F64 a, F64 b)
    {
        const auto indices = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
        return {_mm512_permutex2var_pd(a.v, indices, b.v)};
    }

    static F64 deinterleaveEven(F64 a, F64 b)
    {
        const auto indices = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        return {_mm512_permutex2var_pd(a.v, indices, b.v)};
    }

    static F64 deinterleaveOdd(F64 a, F64 b)
    {
        const auto indices = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        return {_mm512_permutex2var_pd(a.v, indices, b.v)};
    }

    F64 reverse() const
    {
        const auto indices = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        return {_mm512_permutexvar_pd(indices, v)};
    }

    double reduceAdd() const { return _mm512_reduce_add_pd(v); }

#elif defined(ESIMD_VECTOR_AVX2)
    static constexpr int lanes = 4;
    using Native = __m256d;

    static constexpr int registers = 16;

    static F64 zero() { return {_mm256_setzero_pd()}; }
    static F64 broadcast(double x) { return {_mm256_set1_pd(x)}; }
    static F64 load(const double* p) { return {_mm256_loadu_pd(p)}; }
    static F64 loadBroadcast(const double* p) { return {_mm256_broadcast_sd(p)}; }
    static void store(double* p, F64 a) { _mm256_storeu_pd(p, a.v); }

    F64 operator+(F64 o) const { return {_mm256_add_pd(v, o.v)}; }
    F64 operator-(F64 o) const { return {_mm256_sub_pd(v, o.v)}; }
    F64 operator*(F64 o) const { return {_mm256_mul_pd(v, o.v)}; }

    static F64 min(F64 a, F64 b) { return {_mm256_min_pd(a.v, b.v)}; }
    static F64 max(F64 a, F64 b) { return {_mm256_max_pd(a.v, b.v)}; }

    F64 fma(F64 a, F64 b) const
    {
#if defined(ESIMD_VECTOR_AVX2_FMA)
        return {_mm256_fmadd_pd(a.v, b.v, v)};
#else
        return {_mm256_add_pd(v, _mm256_mul_pd(a.v, b.v))};
#endif
    }

    F64 fnma(F64 a, F64 b) const
    {
#if defined(ESIMD_VECTOR_AVX2_FMA)
        return {_mm256_fnmadd_pd(a.v, b.v, v)};
#else
        return {_mm256_sub_pd(v, _mm256_mul_pd(a.v, b.v))};
#endif
    }

    static F64 sqrt(F64 a) { return {_mm256_sqrt_pd(a.v)}; }

    static F64 truncate(F64 a)
    {
        return {_mm256_cvtepi32_pd(_mm256_cvttpd_epi32(a.v))};
    }

    static void storeTruncated(std::int32_t* p, F64 a)
    {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_cvttpd_epi32(a.v));
    }

    static F64 interleaveLow(F64 a, F64 b)
    {
        const auto even = _mm256_unpacklo_pd(a.v, b.v);
        const auto odd = _mm256_unpackhi_pd(a.v, b.v);
        return {_mm256_permute2f128_pd(even, odd, 0x20)};
    }

    static F64 interleaveHigh(F64 a, F64 b)
    {
        const auto even = _mm256_unpacklo_pd(a.v, b.v);
        const auto odd = _mm256_unpackhi_pd(a.v, b.v);
        return {_mm256_permute2f128_pd(even, odd, 0x31)};
    }

    static F64 deinterleaveEven(F64 a, F64 b)
    {
        const auto even = _mm256_unpacklo_pd(a.v, b.v);
        return {_mm256_permute4x64_pd(even, _MM_SHUFFLE(3, 1, 2, 0))};
    }

    static F64 deinterleaveOdd(F64 a, F64 b)
    {
        const auto odd = _mm256_unpackhi_pd(a.v, b.v);
        return {_mm256_permute4x64_pd(odd, _MM_SHUFFLE(3, 1, 2, 0))};
    }

    F64 reverse() const
    {
        return {_mm256_permute4x64_pd(v, _MM_SHUFFLE(0, 1, 2, 3))};
    }

    double reduceAdd() const
    {
        const auto low = _mm256_castpd256_pd128(v);
        const auto high = _mm256_extractf128_pd(v, 1);
        auto sum = _mm_add_pd(low, high);
        sum = _mm_add_sd(sum, _mm_unpackhi_pd(sum, sum));
        return _mm_cvtsd_f64(sum);
    }

#elif defined(ESIMD_VECTOR_SSE2)
    static constexpr int lanes = 2;
    using Native = __m128d;

    static constexpr int registers = 16;

    static F64 zero() { return {_mm_setzero_pd()}; }
    static F64 broadcast(double x) { return {_mm_set1_pd(x)}; }
    static F64 load(const double* p) { return {_mm_loadu_pd(p)}; }
    static F64 loadBroadcast(const double* p) { return {_mm_load1_pd(p)}; }
    static void store(double* p, F64 a) { _mm_storeu_pd(p, a.v); }

    F64 operator+(F64 o) const { return {_mm_add_pd(v, o.v)}; }
    F64 operator-(F64 o) const { return {_mm_sub_pd(v, o.v)}; }
    F64 operator*(F64 o) const { return {_mm_mul_pd(v, o.v)}; }

    static F64 min(F64 a, F64 b) { return {_mm_min_pd(a.v, b.v)}; }
    static F64 max(F64 a, F64 b) { return {_mm_max_pd(a.v, b.v)}; }

    F64 fma(F64 a, F64 b) const { return {_mm_add_pd(v, _mm_mul_pd(a.v, b.v))}; }
    F64 fnma(F64 a, F64 b) const { return {_mm_sub_pd(v, _mm_mul_pd(a.v, b.v))}; }

    static F64 sqrt(F64 a) { return {_mm_sqrt_pd(a.v)}; }

    static F64 truncate(F64 a) { return {_mm_cvtepi32_pd(_mm_cvttpd_epi32(a.v))}; }

    static void storeTruncated(std::int32_t* p, F64 a)
    {
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p), _mm_cvttpd_epi32(a.v));
    }

    static F64 interleaveLow(F64 a, F64 b) { return {_mm_unpacklo_pd(a.v, b.v)}; }
    static F64 interleaveHigh(F64 a, F64 b) { return {_mm_unpackhi_pd(a.v, b.v)}; }
    static F64 deinterleaveEven(F64 a, F64 b) { return {_mm_unpacklo_pd(a.v, b.v)}; }
    static F64 deinterleaveOdd(F64 a, F64 b) { return {_mm_unpackhi_pd(a.v, b.v)}; }

    F64 reverse() const { return {_mm_shuffle_pd(v, v, _MM_SHUFFLE2(0, 1))}; }

    double reduceAdd() const
    {
        return _mm_cvtsd_f64(_mm_add_sd(v, _mm_unpackhi_pd(v, v)));
    }

#elif defined(ESIMD_VECTOR_NEON)
    static constexpr int lanes = 2;
    using Native = float64x2_t;

    static constexpr int registers = 32;

    static F64 zero() { return {vdupq_n_f64(0.0)}; }
    static F64 broadcast(double x) { return {vdupq_n_f64(x)}; }
    static F64 load(const double* p) { return {vld1q_f64(p)}; }
    static F64 loadBroadcast(const double* p) { return {vld1q_dup_f64(p)}; }
    static void store(double* p, F64 a) { vst1q_f64(p, a.v); }

    F64 operator+(F64 o) const { return {vaddq_f64(v, o.v)}; }
    F64 operator-(F64 o) const { return {vsubq_f64(v, o.v)}; }
    F64 operator*(F64 o) const { return {vmulq_f64(v, o.v)}; }

    static F64 min(F64 a, F64 b) { return {vminq_f64(a.v, b.v)}; }
    static F64 max(F64 a, F64 b) { return {vmaxq_f64(a.v, b.v)}; }

    F64 fma(F64 a, F64 b) const { return {vfmaq_f64(v, a.v, b.v)}; }
    F64 fnma(F64 a, F64 b) const { return {vfmsq_f64(v, a.v, b.v)}; }

    static F64 sqrt(F64 a) { return {vsqrtq_f64(a.v)}; }

    // Through an integer, as on the other backends: vrndq_f64 would keep the sign
    // of a zero that they drop.
    static F64 truncate(F64 a) { return {vcvtq_f64_s64(vcvtq_s64_f64(a.v))}; }

    static void storeTruncated(std::int32_t* p, F64 a)
    {
        vst1_s32(p, vmovn_s64(vcvtq_s64_f64(a.v)));
    }

    static F64 interleaveLow(F64 a, F64 b) { return {vzip1q_f64(a.v, b.v)}; }
    static F64 interleaveHigh(F64 a, F64 b) { return {vzip2q_f64(a.v, b.v)}; }
    static F64 deinterleaveEven(F64 a, F64 b) { return {vuzp1q_f64(a.v, b.v)}; }
    static F64 deinterleaveOdd(F64 a, F64 b) { return {vuzp2q_f64(a.v, b.v)}; }

    F64 reverse() const { return {vextq_f64(v, v, 1)}; }

    double reduceAdd() const { return vaddvq_f64(v); }

#else
    static constexpr int lanes = 2;
    static constexpr int registers = 16;
    using Native = double[lanes];

    static F64 zero() { return broadcast(0.0); }

    static F64 broadcast(double x)
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = x;
        return result;
    }

    static F64 load(const double* p)
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = p[i];
        return result;
    }

    static F64 loadBroadcast(const double* p) { return broadcast(*p); }

    static void store(double* p, F64 a)
    {
        for (int i = 0; i < lanes; ++i)
            p[i] = a.v[i];
    }

    F64 operator+(F64 o) const
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] + o.v[i];
        return result;
    }

    F64 operator-(F64 o) const
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] - o.v[i];
        return result;
    }

    F64 operator*(F64 o) const
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] * o.v[i];
        return result;
    }

    static F64 min(F64 a, F64 b)
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i];
        return result;
    }

    static F64 max(F64 a, F64 b)
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i];
        return result;
    }

    F64 fma(F64 a, F64 b) const
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] + a.v[i] * b.v[i];
        return result;
    }

    F64 fnma(F64 a, F64 b) const
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = v[i] - a.v[i] * b.v[i];
        return result;
    }

    static F64 sqrt(F64 a)
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = std::sqrt(a.v[i]);
        return result;
    }

    static F64 truncate(F64 a)
    {
        F64 result {};
        for (int i = 0; i < lanes; ++i)
            result.v[i] = static_cast<std::int32_t>(a.v[i]);
        return result;
    }

    static void storeTruncated(std::int32_t* p, F64 a)
    {
        for (int i = 0; i < lanes; ++i)
            p[i] = static_cast<std::int32_t>(a.v[i]);
    }

    static F64 interleaveLow(F64 a, F64 b) { return {{a.v[0], b.v[0]}}; }
    static F64 interleaveHigh(F64 a, F64 b) { return {{a.v[1], b.v[1]}}; }
    static F64 deinterleaveEven(F64 a, F64 b) { return {{a.v[0], b.v[0]}}; }
    static F64 deinterleaveOdd(F64 a, F64 b) { return {{a.v[1], b.v[1]}}; }

    F64 reverse() const { return {{v[1], v[0]}}; }

    double reduceAdd() const
    {
        auto sum = 0.0;
        for (int i = 0; i < lanes; ++i)
            sum += v[i];
        return sum;
    }
#endif

    F64& operator+=(F64 o) { return *this = *this + o; }
    F64& operator*=(F64 o) { return *this = *this * o; }

    Native v;
};

// How many floats one F32 holds, for the loop bounds and the tile constants
// that have to agree with it.
inline constexpr int floatLanes = F32::lanes;

// The same for the doubles in one F64.
inline constexpr int doubleLanes = F64::lanes;

// How many vector registers the target architecture has. A microkernel sizes
// its register tile from this: the whole point of holding accumulators across a
// reduction is lost the moment there are more of them than the register file
// holds, and a tile that spills is slower than the smaller tile that does not.
// 32 on NEON and AVX-512, 16 on SSE2, AVX2 and WebAssembly.
inline constexpr int vectorRegisters = F32::registers;

// Each lane of `ifTrue` where the mask is set and of `ifFalse` where it is not, as
// the exact bits, a NaN's included. Both are already computed, so this is what a
// branch in a kernel becomes.
inline F32 select(Mask mask, F32 ifTrue, F32 ifFalse)
{
#if defined(ESIMD_VECTOR_WASM)
    return {wasm_v128_bitselect(ifTrue.v, ifFalse.v, mask.v)};
#elif defined(ESIMD_VECTOR_AVX512)
    return {_mm512_mask_blend_ps(mask.v, ifFalse.v, ifTrue.v)};
#elif defined(ESIMD_VECTOR_AVX2)
    return {_mm256_blendv_ps(ifFalse.v, ifTrue.v, _mm256_castsi256_ps(mask.v))};
#elif defined(ESIMD_VECTOR_SSE2)
    const auto chosen = _mm_castsi128_ps(mask.v);
    return {
        _mm_or_ps(_mm_and_ps(chosen, ifTrue.v), _mm_andnot_ps(chosen, ifFalse.v))};
#elif defined(ESIMD_VECTOR_NEON)
    return {vbslq_f32(mask.v, ifTrue.v, ifFalse.v)};
#else
    F32 result {};
    for (int i = 0; i < F32::lanes; ++i)
        result.v[i] = mask.v[i] ? ifTrue.v[i] : ifFalse.v[i];
    return result;
#endif
}

inline I32 select(Mask mask, I32 ifTrue, I32 ifFalse)
{
#if defined(ESIMD_VECTOR_WASM)
    return {wasm_v128_bitselect(ifTrue.v, ifFalse.v, mask.v)};
#elif defined(ESIMD_VECTOR_AVX512)
    return {_mm512_mask_blend_epi32(mask.v, ifFalse.v, ifTrue.v)};
#elif defined(ESIMD_VECTOR_AVX2)
    return {_mm256_blendv_epi8(ifFalse.v, ifTrue.v, mask.v)};
#elif defined(ESIMD_VECTOR_SSE2)
    return {detail::blend(mask.v, ifTrue.v, ifFalse.v)};
#elif defined(ESIMD_VECTOR_NEON)
    return {vbslq_s32(mask.v, ifTrue.v, ifFalse.v)};
#else
    I32 result {};
    for (int i = 0; i < I32::lanes; ++i)
        result.v[i] = mask.v[i] ? ifTrue.v[i] : ifFalse.v[i];
    return result;
#endif
}

inline U32 select(Mask mask, U32 ifTrue, U32 ifFalse)
{
    return select(mask, ifTrue.asSigned(), ifFalse.asSigned()).asUnsigned();
}

inline Mask select(Mask mask, Mask ifTrue, Mask ifFalse)
{
    return (mask & ifTrue) | ifFalse.andNot(mask);
}

inline I32 F32::toSigned() const
{
#if defined(ESIMD_VECTOR_WASM)
    return {wasm_i32x4_trunc_sat_f32x4(v)};
#elif defined(ESIMD_VECTOR_NEON)
    return {vcvtq_s32_f32(v)};
#elif defined(ESIMD_VECTOR_SCALAR)
    return detail::mapLanes<I32>(*this,
                                 [](float x) -> std::int32_t
                                 {
                                     if (x != x)
                                         return 0;
                                     if (x >= 2147483648.f)
                                         return INT32_MAX;
                                     if (x <= -2147483648.f)
                                         return INT32_MIN;
                                     return static_cast<std::int32_t>(x);
                                 });
#else
    // The x86 conversions give INT32_MIN for every lane that does not fit.
#if defined(ESIMD_VECTOR_AVX512)
    const auto converted = I32 {_mm512_cvttps_epi32(v)};
#elif defined(ESIMD_VECTOR_AVX2)
    const auto converted = I32 {_mm256_cvttps_epi32(v)};
#else
    const auto converted = I32 {_mm_cvttps_epi32(v)};
#endif
    const auto isTooLarge = *this >= broadcast(2147483648.f);
    const auto saturated = select(isTooLarge, I32::broadcast(INT32_MAX), converted);
    return select(*this == *this, saturated, I32::zero());
#endif
}

inline U32 F32::toUnsigned() const
{
#if defined(ESIMD_VECTOR_WASM)
    return {wasm_u32x4_trunc_sat_f32x4(v)};
#elif defined(ESIMD_VECTOR_NEON)
    return {vcvtq_u32_f32(v)};
#elif defined(ESIMD_VECTOR_AVX512)
    // Gives UINT32_MAX for every lane that does not fit, negative ones included.
    const auto isPositive = *this > zero();
    return {_mm512_maskz_cvttps_epu32(isPositive.v, v)};
#elif defined(ESIMD_VECTOR_SCALAR)
    return detail::mapLanes<U32>(*this,
                                 [](float x) -> std::uint32_t
                                 {
                                     if (!(x > 0.f))
                                         return 0;
                                     if (x >= 4294967296.f)
                                         return UINT32_MAX;
                                     return static_cast<std::uint32_t>(x);
                                 });
#else
    // SSE2 and AVX2 convert to signed integers only, so a lane of 2^31 or more
    // is converted 2^31 lower, and the difference put back in the integer.
    const auto half = broadcast(2147483648.f);
    const auto isUpperHalf = *this >= half;
    const auto lowered = select(isUpperHalf, *this - half, *this);
#if defined(ESIMD_VECTOR_AVX2)
    const auto converted = U32 {_mm256_cvttps_epi32(lowered.v)};
#else
    const auto converted = U32 {_mm_cvttps_epi32(lowered.v)};
#endif
    const auto putBack =
        select(isUpperHalf, U32::broadcast(0x80000000u), U32::zero());
    const auto saturated = select(*this >= broadcast(4294967296.f),
                                  U32::broadcast(UINT32_MAX),
                                  converted + putBack);
    return select(*this > zero(), saturated, U32::zero());
#endif
}

inline F32 I32::toFloat() const
{
#if defined(ESIMD_VECTOR_WASM)
    return {wasm_f32x4_convert_i32x4(v)};
#elif defined(ESIMD_VECTOR_AVX512)
    return {_mm512_cvtepi32_ps(v)};
#elif defined(ESIMD_VECTOR_AVX2)
    return {_mm256_cvtepi32_ps(v)};
#elif defined(ESIMD_VECTOR_SSE2)
    return {_mm_cvtepi32_ps(v)};
#elif defined(ESIMD_VECTOR_NEON)
    return {vcvtq_f32_s32(v)};
#else
    return detail::mapLanes<F32>(
        *this, [](std::int32_t x) { return static_cast<float>(x); });
#endif
}

inline F32 U32::toFloat() const
{
#if defined(ESIMD_VECTOR_WASM)
    return {wasm_f32x4_convert_u32x4(v)};
#elif defined(ESIMD_VECTOR_AVX512)
    return {_mm512_cvtepu32_ps(v)};
#elif defined(ESIMD_VECTOR_NEON)
    return {vcvtq_f32_u32(v)};
#elif defined(ESIMD_VECTOR_SCALAR)
    return detail::mapLanes<F32>(
        *this, [](std::uint32_t x) { return static_cast<float>(x); });
#else
    // SSE2 and AVX2 convert signed integers only. Each 16-bit half and the product
    // are exact, so the sum is the one rounding, with or without a fused
    // multiply-add.
    const auto high = (*this >> 16).asSigned().toFloat();
    const auto low = (*this & broadcast(0xFFFFu)).asSigned().toFloat();
    return high * F32::broadcast(65536.f) + low;
#endif
}

#if !defined(ESIMD_VECTOR_NEON)
namespace detail
{

// `ofNumbers` where neither operand is NaN, else the operand that is not, else `a`.
inline F32 ignoreNaN(F32 a, F32 b, F32 ofNumbers)
{
    return select(b == b, select(a == a, ofNumbers, b), a);
}

} // namespace detail
#endif

inline F32 F32::fmin(F32 a, F32 b)
{
#if defined(ESIMD_VECTOR_NEON)
    return {vminnmq_f32(a.v, b.v)};
#else
    // Of two equal lanes, min returns the second. In either order they differ only
    // if they are zeros of opposite sign, and combining the bits keeps the sign.
    const auto bits = min(a, b).asUnsigned() | min(b, a).asUnsigned();
    return detail::ignoreNaN(a, b, fromBits(bits));
#endif
}

inline F32 F32::fmax(F32 a, F32 b)
{
#if defined(ESIMD_VECTOR_NEON)
    return {vmaxnmq_f32(a.v, b.v)};
#else
    const auto bits = max(a, b).asUnsigned() & max(b, a).asUnsigned();
    return detail::ignoreNaN(a, b, fromBits(bits));
#endif
}

/*
A partial load / store, for the ragged tail of a channel axis that is not a
multiple of the vector width.

Deliberately a scalar loop rather than a masked instruction: masked forms differ
per ISA, and this runs at most once per row of a tensor whose channel counts
(16, 24, 32, 64, 80, 96, 112, 128, 192, 240, 480, 672, 1152) are all multiples
of eight anyway. It exists for correctness on the shapes that are not, not for
speed on the ones that are.
*/
inline F32 loadPartial(const float* p, int count)
{
    alignas(64) float staging[F32::lanes] {};
    for (int i = 0; i < count && i < F32::lanes; ++i)
        staging[i] = p[i];
    return F32::load(staging);
}

inline void storePartial(float* p, F32 a, int count)
{
    alignas(64) float staging[F32::lanes];
    F32::store(staging, a);
    for (int i = 0; i < count && i < F32::lanes; ++i)
        p[i] = staging[i];
}

inline F64 loadPartial(const double* p, int count)
{
    alignas(64) double staging[F64::lanes] {};
    for (int i = 0; i < count && i < F64::lanes; ++i)
        staging[i] = p[i];
    return F64::load(staging);
}

inline void storePartial(double* p, F64 a, int count)
{
    alignas(64) double staging[F64::lanes];
    F64::store(staging, a);
    for (int i = 0; i < count && i < F64::lanes; ++i)
        p[i] = staging[i];
}

inline I32 loadPartial(const std::int32_t* p, int count)
{
    alignas(64) std::int32_t staging[I32::lanes] {};
    for (int i = 0; i < count && i < I32::lanes; ++i)
        staging[i] = p[i];
    return I32::load(staging);
}

inline void storePartial(std::int32_t* p, I32 a, int count)
{
    alignas(64) std::int32_t staging[I32::lanes];
    I32::store(staging, a);
    for (int i = 0; i < count && i < I32::lanes; ++i)
        p[i] = staging[i];
}

inline U32 loadPartial(const std::uint32_t* p, int count)
{
    alignas(64) std::uint32_t staging[U32::lanes] {};
    for (int i = 0; i < count && i < U32::lanes; ++i)
        staging[i] = p[i];
    return U32::load(staging);
}

inline void storePartial(std::uint32_t* p, U32 a, int count)
{
    alignas(64) std::uint32_t staging[U32::lanes];
    U32::store(staging, a);
    for (int i = 0; i < count && i < U32::lanes; ++i)
        p[i] = staging[i];
}

namespace detail
{

template <typename Vector, typename T>
Vector gatherEachLane(const T* base, U32 indices, std::uint32_t activeLanes)
{
    alignas(64) std::uint32_t offsets[U32::lanes];
    U32::store(offsets, indices);

    alignas(64) T gathered[Vector::lanes] {};
    for (int i = 0; i < Vector::lanes; ++i)
        if ((activeLanes >> i) & 1u)
            gathered[i] = base[offsets[i]];
    return Vector::load(gathered);
}

template <typename Vector, typename T>
void storeEachLane(T* p, Vector a, Mask mask)
{
    if (mask.all())
        return Vector::store(p, a);

    alignas(64) T staging[Vector::lanes];
    Vector::store(staging, a);
    const auto activeLanes = mask.bits();
    for (int i = 0; i < Vector::lanes; ++i)
        if ((activeLanes >> i) & 1u)
            p[i] = staging[i];
}

template <typename Vector, typename T>
void scatterEachLane(T* base, U32 indices, Vector a, Mask mask)
{
    alignas(64) std::uint32_t offsets[U32::lanes];
    U32::store(offsets, indices);

    alignas(64) T staging[Vector::lanes];
    Vector::store(staging, a);
    const auto activeLanes = mask.bits();
    for (int i = 0; i < Vector::lanes; ++i)
        if ((activeLanes >> i) & 1u)
            base[offsets[i]] = staging[i];
}

#if defined(ESIMD_VECTOR_AVX512) || defined(ESIMD_VECTOR_AVX2)
// The gather and scatter instructions take signed indices. Flipping the top bit of
// an unsigned one subtracts 2^31 from its value, and starting 2^31 elements further
// on adds that back. The base goes through an integer because it may then point
// outside its array.
inline U32::Native signedIndices(U32 indices)
{
    return (indices ^ U32::broadcast(0x80000000u)).v;
}

template <typename T>
T* signedIndexBase(T* base)
{
    constexpr auto offset = std::uint64_t {sizeof(T)} << 31;
    return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(base)
                                + static_cast<std::uintptr_t>(offset));
}
#endif

} // namespace detail

// Loads base[indices[i]] into each lane i. Every 32-bit index works, those of 2^31
// and more included. With a mask, a lane where it is not set is 0 and reads no
// memory, so its index may be anything.
inline F32 gather(const float* base, U32 indices)
{
#if defined(ESIMD_VECTOR_AVX512)
    return {_mm512_i32gather_ps(
        detail::signedIndices(indices), detail::signedIndexBase(base), 4)};
#elif defined(ESIMD_VECTOR_AVX2)
    return {_mm256_i32gather_ps(
        detail::signedIndexBase(base), detail::signedIndices(indices), 4)};
#else
    return detail::gatherEachLane<F32>(base, indices, 0xFu);
#endif
}

inline F32 gather(const float* base, U32 indices, Mask mask)
{
#if defined(ESIMD_VECTOR_AVX512)
    return {_mm512_mask_i32gather_ps(_mm512_setzero_ps(),
                                     mask.v,
                                     detail::signedIndices(indices),
                                     detail::signedIndexBase(base),
                                     4)};
#elif defined(ESIMD_VECTOR_AVX2)
    return {_mm256_mask_i32gather_ps(_mm256_setzero_ps(),
                                     detail::signedIndexBase(base),
                                     detail::signedIndices(indices),
                                     _mm256_castsi256_ps(mask.v),
                                     4)};
#else
    return detail::gatherEachLane<F32>(base, indices, mask.bits());
#endif
}

inline I32 gather(const std::int32_t* base, U32 indices)
{
#if defined(ESIMD_VECTOR_AVX512)
    return {_mm512_i32gather_epi32(
        detail::signedIndices(indices), detail::signedIndexBase(base), 4)};
#elif defined(ESIMD_VECTOR_AVX2)
    return {_mm256_i32gather_epi32(
        detail::signedIndexBase(base), detail::signedIndices(indices), 4)};
#else
    return detail::gatherEachLane<I32>(base, indices, 0xFu);
#endif
}

inline I32 gather(const std::int32_t* base, U32 indices, Mask mask)
{
#if defined(ESIMD_VECTOR_AVX512)
    return {_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),
                                        mask.v,
                                        detail::signedIndices(indices),
                                        detail::signedIndexBase(base),
                                        4)};
#elif defined(ESIMD_VECTOR_AVX2)
    return {_mm256_mask_i32gather_epi32(_mm256_setzero_si256(),
                                        detail::signedIndexBase(base),
                                        detail::signedIndices(indices),
                                        mask.v,
                                        4)};
#else
    return detail::gatherEachLane<I32>(base, indices, mask.bits());
#endif
}

inline U32 gather(const std::uint32_t* base, U32 indices)
{
    return gather(reinterpret_cast<const std::int32_t*>(base), indices).asUnsigned();
}

inline U32 gather(const std::uint32_t* base, U32 indices, Mask mask)
{
    return gather(reinterpret_cast<const std::int32_t*>(base), indices, mask)
        .asUnsigned();
}

// Writes each lane i where the mask is set to p[i]. The memory of the other lanes
// is neither read nor written, so another thread may be using it.
inline void storeMasked(float* p, F32 a, Mask mask)
{
#if defined(ESIMD_VECTOR_AVX512)
    _mm512_mask_storeu_ps(p, mask.v, a.v);
#elif defined(ESIMD_VECTOR_AVX2)
    _mm256_maskstore_ps(p, mask.v, a.v);
#else
    detail::storeEachLane(p, a, mask);
#endif
}

inline void storeMasked(std::int32_t* p, I32 a, Mask mask)
{
#if defined(ESIMD_VECTOR_AVX512)
    _mm512_mask_storeu_epi32(p, mask.v, a.v);
#elif defined(ESIMD_VECTOR_AVX2)
    _mm256_maskstore_epi32(p, mask.v, a.v);
#else
    detail::storeEachLane(p, a, mask);
#endif
}

inline void storeMasked(std::uint32_t* p, U32 a, Mask mask)
{
    storeMasked(reinterpret_cast<std::int32_t*>(p), a.asSigned(), mask);
}

// Writes each lane i where the mask is set to base[indices[i]], in ascending order
// of i, so of several lanes with the same index the highest one stays. Indices and
// the lanes where the mask is not set are as in `gather`.
inline void scatter(float* base, U32 indices, F32 a, Mask mask)
{
#if defined(ESIMD_VECTOR_AVX512)
    _mm512_mask_i32scatter_ps(detail::signedIndexBase(base),
                              mask.v,
                              detail::signedIndices(indices),
                              a.v,
                              4);
#else
    detail::scatterEachLane(base, indices, a, mask);
#endif
}

inline void scatter(std::int32_t* base, U32 indices, I32 a, Mask mask)
{
#if defined(ESIMD_VECTOR_AVX512)
    _mm512_mask_i32scatter_epi32(detail::signedIndexBase(base),
                                 mask.v,
                                 detail::signedIndices(indices),
                                 a.v,
                                 4);
#else
    detail::scatterEachLane(base, indices, a, mask);
#endif
}

inline void scatter(std::uint32_t* base, U32 indices, U32 a, Mask mask)
{
    scatter(reinterpret_cast<std::int32_t*>(base), indices, a.asSigned(), mask);
}

namespace detail
{

// The high halves of the 64-bit products.
inline U32 multiplyHigh(U32 a, U32 b)
{
#if defined(ESIMD_VECTOR_WASM)
    const auto low = wasm_u64x2_extmul_low_u32x4(a.v, b.v);
    const auto high = wasm_u64x2_extmul_high_u32x4(a.v, b.v);
    return {wasm_i32x4_shuffle(low, high, 1, 3, 5, 7)};
#elif defined(ESIMD_VECTOR_AVX512)
    const auto even = _mm512_mul_epu32(a.v, b.v);
    const auto odd =
        _mm512_mul_epu32(_mm512_srli_epi64(a.v, 32), _mm512_srli_epi64(b.v, 32));
    return {_mm512_mask_mov_epi32(_mm512_srli_epi64(even, 32), 0xAAAA, odd)};
#elif defined(ESIMD_VECTOR_AVX2)
    const auto even = _mm256_mul_epu32(a.v, b.v);
    const auto odd =
        _mm256_mul_epu32(_mm256_srli_epi64(a.v, 32), _mm256_srli_epi64(b.v, 32));
    return {_mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA)};
#elif defined(ESIMD_VECTOR_SSE2)
    const auto even = _mm_mul_epu32(a.v, b.v);
    const auto odd = _mm_mul_epu32(_mm_srli_epi64(a.v, 32), _mm_srli_epi64(b.v, 32));
    const auto oddLanes = _mm_setr_epi32(0, -1, 0, -1);
    return {_mm_or_si128(_mm_srli_epi64(even, 32), _mm_and_si128(odd, oddLanes))};
#elif defined(ESIMD_VECTOR_NEON)
    const auto low = vmull_u32(vget_low_u32(a.v), vget_low_u32(b.v));
    const auto high = vmull_high_u32(a.v, b.v);
    return {vuzp2q_u32(vreinterpretq_u32_u64(low), vreinterpretq_u32_u64(high))};
#else
    return U32::map(a,
                    b,
                    [](std::uint32_t x, std::uint32_t y)
                    {
                        const auto product = std::uint64_t {x} * y;
                        return static_cast<std::uint32_t>(product >> 32);
                    });
#endif
}

} // namespace detail

// Divides every lane of a U32 by one number, exactly, without a division
// instruction. Building it does one 64-bit division, so build it once, outside the
// loop:
//
//     const auto width = UniformDivisor {imageWidth};
//     const auto x = index % width;
//     const auto y = index / width;
//
// Both results are 0 for a divisor of 0.
struct UniformDivisor
{
    // From Granlund and Montgomery, "Division by Invariant Integers using
    // Multiplication", figure 4.1: 2^32 plus the multiplier is the reciprocal,
    // scaled by the smallest power of two that is not below the divisor. With a
    // multiplier of 0, the shifts add up to 32 and leave 0.
    explicit UniformDivisor(std::uint32_t divisorToUse)
        : divisor(U32::broadcast(divisorToUse))
    {
        if (divisorToUse == 0)
            return;

        auto power = 0;
        while ((std::uint64_t {1} << power) < divisorToUse)
            ++power;

        const auto remaining = (std::uint64_t {1} << power) - divisorToUse;
        const auto scaled = (remaining << 32) / divisorToUse + 1;
        multiplier = U32::broadcast(static_cast<std::uint32_t>(scaled));
        firstShift = power > 0 ? 1 : 0;
        secondShift = power > 0 ? power - 1 : 0;
        remainderBits = U32::broadcast(0xFFFFFFFFu);
    }

    friend U32 operator/(U32 a, const UniformDivisor& b)
    {
        const auto high = detail::multiplyHigh(a, b.multiplier);
        return (high + ((a - high) >> b.firstShift)) >> b.secondShift;
    }

    friend U32 operator%(U32 a, const UniformDivisor& b)
    {
        return (a - a / b * b.divisor) & b.remainderBits;
    }

    U32 divisor;
    U32 multiplier = U32::zero();
    int firstShift = 1;
    int secondShift = 31;
    U32 remainderBits = U32::zero();
};

// Transposes the square of lanes in place: lane j of rows[i] becomes lane i of
// rows[j].
inline void transpose(std::array<F32, F32::lanes>& rows)
{
#if defined(ESIMD_VECTOR_AVX2)
    // The full-width interleaves cost two instructions each here, so this works
    // within the 128-bit halves and crosses them once, at the end.
    const auto ab02 = _mm256_unpacklo_ps(rows[0].v, rows[1].v);
    const auto ab13 = _mm256_unpackhi_ps(rows[0].v, rows[1].v);
    const auto cd02 = _mm256_unpacklo_ps(rows[2].v, rows[3].v);
    const auto cd13 = _mm256_unpackhi_ps(rows[2].v, rows[3].v);
    const auto ef02 = _mm256_unpacklo_ps(rows[4].v, rows[5].v);
    const auto ef13 = _mm256_unpackhi_ps(rows[4].v, rows[5].v);
    const auto gh02 = _mm256_unpacklo_ps(rows[6].v, rows[7].v);
    const auto gh13 = _mm256_unpackhi_ps(rows[6].v, rows[7].v);

    constexpr auto lowPairs = _MM_SHUFFLE(1, 0, 1, 0);
    constexpr auto highPairs = _MM_SHUFFLE(3, 2, 3, 2);
    const auto abcd0 = _mm256_shuffle_ps(ab02, cd02, lowPairs);
    const auto abcd1 = _mm256_shuffle_ps(ab02, cd02, highPairs);
    const auto abcd2 = _mm256_shuffle_ps(ab13, cd13, lowPairs);
    const auto abcd3 = _mm256_shuffle_ps(ab13, cd13, highPairs);
    const auto efgh0 = _mm256_shuffle_ps(ef02, gh02, lowPairs);
    const auto efgh1 = _mm256_shuffle_ps(ef02, gh02, highPairs);
    const auto efgh2 = _mm256_shuffle_ps(ef13, gh13, lowPairs);
    const auto efgh3 = _mm256_shuffle_ps(ef13, gh13, highPairs);

    rows[0] = {_mm256_permute2f128_ps(abcd0, efgh0, 0x20)};
    rows[1] = {_mm256_permute2f128_ps(abcd1, efgh1, 0x20)};
    rows[2] = {_mm256_permute2f128_ps(abcd2, efgh2, 0x20)};
    rows[3] = {_mm256_permute2f128_ps(abcd3, efgh3, 0x20)};
    rows[4] = {_mm256_permute2f128_ps(abcd0, efgh0, 0x31)};
    rows[5] = {_mm256_permute2f128_ps(abcd1, efgh1, 0x31)};
    rows[6] = {_mm256_permute2f128_ps(abcd2, efgh2, 0x31)};
    rows[7] = {_mm256_permute2f128_ps(abcd3, efgh3, 0x31)};
#elif defined(ESIMD_VECTOR_AVX512)
    // Each round of interleaving row i with row i + lanes / 2 rotates the bits
    // of an element's (row, lane) index by one; log2(lanes) rounds swap the two.
    constexpr auto half = std::size_t {F32::lanes / 2};
    for (int span = 1; span < F32::lanes; span *= 2)
    {
        const auto previous = rows;
        for (std::size_t i = 0; i < half; ++i)
        {
            rows[2 * i] = F32::interleaveLow(previous[i], previous[i + half]);
            rows[2 * i + 1] = F32::interleaveHigh(previous[i], previous[i + half]);
        }
    }
#else
    const auto ac01 = F32::interleaveLow(rows[0], rows[2]);
    const auto ac23 = F32::interleaveHigh(rows[0], rows[2]);
    const auto bd01 = F32::interleaveLow(rows[1], rows[3]);
    const auto bd23 = F32::interleaveHigh(rows[1], rows[3]);
    rows[0] = F32::interleaveLow(ac01, bd01);
    rows[1] = F32::interleaveHigh(ac01, bd01);
    rows[2] = F32::interleaveLow(ac23, bd23);
    rows[3] = F32::interleaveHigh(ac23, bd23);
#endif
}

inline void transpose(std::array<F64, F64::lanes>& rows)
{
#if defined(ESIMD_VECTOR_AVX2)
    const auto ab02 = _mm256_unpacklo_pd(rows[0].v, rows[1].v);
    const auto ab13 = _mm256_unpackhi_pd(rows[0].v, rows[1].v);
    const auto cd02 = _mm256_unpacklo_pd(rows[2].v, rows[3].v);
    const auto cd13 = _mm256_unpackhi_pd(rows[2].v, rows[3].v);

    rows[0] = {_mm256_permute2f128_pd(ab02, cd02, 0x20)};
    rows[1] = {_mm256_permute2f128_pd(ab13, cd13, 0x20)};
    rows[2] = {_mm256_permute2f128_pd(ab02, cd02, 0x31)};
    rows[3] = {_mm256_permute2f128_pd(ab13, cd13, 0x31)};
#elif defined(ESIMD_VECTOR_AVX512)
    constexpr auto half = std::size_t {F64::lanes / 2};
    for (int span = 1; span < F64::lanes; span *= 2)
    {
        const auto previous = rows;
        for (std::size_t i = 0; i < half; ++i)
        {
            rows[2 * i] = F64::interleaveLow(previous[i], previous[i + half]);
            rows[2 * i + 1] = F64::interleaveHigh(previous[i], previous[i + half]);
        }
    }
#else
    const auto low = F64::interleaveLow(rows[0], rows[1]);
    const auto high = F64::interleaveHigh(rows[0], rows[1]);
    rows[0] = low;
    rows[1] = high;
#endif
}

// Loads the four consecutive floats at base + offsets[i] for each lane i, and
// returns them by position: lane i of element j is base[offsets[i] + j]. Reads
// F32::lanes offsets, and no float outside those groups of four.
inline std::array<F32, 4> loadFours(const float* base, const std::int32_t* offsets)
{
#if defined(ESIMD_VECTOR_AVX512)
    // Each 128-bit quarter of a row holds one group, and is transposed with the
    // same quarter of the other rows.
    const auto row = [&](int first)
    {
        const auto group = [&](int lane)
        { return _mm_loadu_ps(base + offsets[first + lane]); };

        auto groups = _mm512_castps128_ps512(group(0));
        groups = _mm512_insertf32x4(groups, group(4), 1);
        groups = _mm512_insertf32x4(groups, group(8), 2);
        return _mm512_insertf32x4(groups, group(12), 3);
    };

    const auto a = row(0);
    const auto b = row(1);
    const auto c = row(2);
    const auto d = row(3);

    const auto ab01 = _mm512_unpacklo_ps(a, b);
    const auto ab23 = _mm512_unpackhi_ps(a, b);
    const auto cd01 = _mm512_unpacklo_ps(c, d);
    const auto cd23 = _mm512_unpackhi_ps(c, d);

    constexpr auto lowPairs = _MM_SHUFFLE(1, 0, 1, 0);
    constexpr auto highPairs = _MM_SHUFFLE(3, 2, 3, 2);
    return {F32 {_mm512_shuffle_ps(ab01, cd01, lowPairs)},
            F32 {_mm512_shuffle_ps(ab01, cd01, highPairs)},
            F32 {_mm512_shuffle_ps(ab23, cd23, lowPairs)},
            F32 {_mm512_shuffle_ps(ab23, cd23, highPairs)}};
#elif defined(ESIMD_VECTOR_AVX2)
    // As above, with a group in each 128-bit half.
    const auto row = [&](int first)
    {
        const auto low = _mm_loadu_ps(base + offsets[first]);
        const auto high = _mm_loadu_ps(base + offsets[first + 4]);
        return _mm256_insertf128_ps(_mm256_castps128_ps256(low), high, 1);
    };

    const auto a = row(0);
    const auto b = row(1);
    const auto c = row(2);
    const auto d = row(3);

    const auto ab01 = _mm256_unpacklo_ps(a, b);
    const auto ab23 = _mm256_unpackhi_ps(a, b);
    const auto cd01 = _mm256_unpacklo_ps(c, d);
    const auto cd23 = _mm256_unpackhi_ps(c, d);

    constexpr auto lowPairs = _MM_SHUFFLE(1, 0, 1, 0);
    constexpr auto highPairs = _MM_SHUFFLE(3, 2, 3, 2);
    return {F32 {_mm256_shuffle_ps(ab01, cd01, lowPairs)},
            F32 {_mm256_shuffle_ps(ab01, cd01, highPairs)},
            F32 {_mm256_shuffle_ps(ab23, cd23, lowPairs)},
            F32 {_mm256_shuffle_ps(ab23, cd23, highPairs)}};
#else
    auto rows = std::array<F32, 4> {F32::load(base + offsets[0]),
                                    F32::load(base + offsets[1]),
                                    F32::load(base + offsets[2]),
                                    F32::load(base + offsets[3])};
    transpose(rows);
    return rows;
#endif
}

} // namespace ESIMD_VECTOR_NAMESPACE

} // namespace esimd
