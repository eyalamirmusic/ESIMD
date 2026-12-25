#pragma once

// ESIMD: the register-level float and double vectors.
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

/*
A vector of floats, one register wide.

Deliberately small: load, store, broadcast, arithmetic, square root, min/max, a
horizontal sum, and the lane rearrangements (interleave, deinterleave, reverse,
and the free function `transpose`) that a kernel over packed pairs needs. Each
is one instruction or a short fixed sequence on every SIMD backend below.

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

    static F32 min(F32 a, F32 b) { return {_mm512_min_ps(a.v, b.v)}; }
    static F32 max(F32 a, F32 b) { return {_mm512_max_ps(a.v, b.v)}; }

    // this + a * b, as one instruction.
    F32 fma(F32 a, F32 b) const { return {_mm512_fmadd_ps(a.v, b.v, v)}; }

    // this - a * b, as one instruction.
    F32 fnma(F32 a, F32 b) const { return {_mm512_fnmadd_ps(a.v, b.v, v)}; }

    static F32 sqrt(F32 a) { return {_mm512_sqrt_ps(a.v)}; }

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

    static F32 min(F32 a, F32 b) { return {_mm_min_ps(a.v, b.v)}; }
    static F32 max(F32 a, F32 b) { return {_mm_max_ps(a.v, b.v)}; }

    F32 fma(F32 a, F32 b) const { return {_mm_add_ps(v, _mm_mul_ps(a.v, b.v))}; }
    F32 fnma(F32 a, F32 b) const { return {_mm_sub_ps(v, _mm_mul_ps(a.v, b.v))}; }

    static F32 sqrt(F32 a) { return {_mm_sqrt_ps(a.v)}; }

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

    static F32 min(F32 a, F32 b) { return {vminq_f32(a.v, b.v)}; }
    static F32 max(F32 a, F32 b) { return {vmaxq_f32(a.v, b.v)}; }

    F32 fma(F32 a, F32 b) const { return {vfmaq_f32(v, a.v, b.v)}; }
    F32 fnma(F32 a, F32 b) const { return {vfmsq_f32(v, a.v, b.v)}; }

    static F32 sqrt(F32 a) { return {vsqrtq_f32(a.v)}; }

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
