#pragma once

#include "Vector.h"

// The widest backend that this file's instruction sets allow, whose header does not
// compile without them. Vector.h asks for less than some of them need: AVX-512F
// alone for 16 lanes, and 32-bit x86 for SSE2.
#if defined(ESIMD_VECTOR_WASM)
#include "Backend/Wasm.h"
#define ESIMD_MATH_BACKEND Wasm
#elif defined(ESIMD_VECTOR_NEON)
#include "Backend/Neon.h"
#define ESIMD_MATH_BACKEND Neon
#elif !defined(__x86_64__) && !defined(_M_X64)
#include "Backend/Scalar.h"
#define ESIMD_MATH_BACKEND Scalar
#elif defined(ESIMD_VECTOR_AVX512) && defined(__AVX512BW__)                         \
    && defined(__AVX512DQ__) && defined(__AVX512VL__)
#include "Backend/Avx512.h"
#define ESIMD_MATH_BACKEND Avx512
#elif defined(ESIMD_VECTOR_AVX512) || defined(ESIMD_VECTOR_AVX2)
#include "Backend/Avx2.h"
#define ESIMD_MATH_BACKEND Avx2
#else
#include "Backend/Sse2.h"
#define ESIMD_MATH_BACKEND Sse2
#endif

#include "Kernels/Math.h"

// The math functions of ESIMD.h for one register of floats:
//
//     const auto y = esimd::tanh(x) * esimd::fastSin(phase);
//
// Every lane is what the array function of the same name gives for that float, bit
// for bit, on every instruction set and whatever the other lanes hold. The accuracy
// and the results for special values are therefore the ones listed in ESIMD.h.
//
// Like Vector.h, this compiles at your settings, and three of them matter:
//
// - Multiply-add contraction would change the results. GCC and Clang cannot
//   contract inside these functions even where it is on (-ffp-contract=fast, GCC's
//   default), and your own arithmetic around them still can. cl has no way to turn
//   it off here, so do not use them under /fp:contract; its default, /fp:precise,
//   is fine.
// - -ffast-math and /fp:fast break them, on every compiler.
// - Without optimization they are correct but slow.
//
// They have internal linkage, so that files compiled with different settings never
// share a copy. Call them from code that has it too, such as a kernel in an unnamed
// namespace, not from an inline function or a template that several files use.

namespace esimd
{

inline namespace ESIMD_VECTOR_NAMESPACE
{

namespace detail
{
namespace
{

using MathBackend = backend::ESIMD_MATH_BACKEND;

template <template <class> class Fn, class B, class... Inputs>
F32 applyWhole(Inputs... inputs)
{
    using Lanes = typename B::F32;
    return {Fn<B>::apply(Lanes {backend::roundedAlone(inputs.v)}...).v};
}

struct LaneArray
{
    explicit LaneArray(F32 x) { F32::store(values, x); }

    float values[F32::lanes];
};

template <template <class> class Fn, class B, class... Inputs>
F32 applyInPieces(Inputs... inputs)
{
    using Lanes = typename B::F32;

    float out[F32::lanes];
    const auto applyAll = [&out](const auto&... in)
    {
        for (auto i = 0; i < F32::lanes; i += Lanes::lanes)
            Lanes::store(out + i, Fn<B>::apply(Lanes::load(in.values + i)...));
    };

    applyAll(LaneArray {inputs}...);
    return F32::load(out);
}

template <template <class> class Fn, class B = MathBackend, class... Inputs>
F32 applyMath(Inputs... inputs)
{
    if constexpr (B::F32::lanes == F32::lanes)
        return applyWhole<Fn, B>(inputs...);
    else
        return applyInPieces<Fn, B>(inputs...);
}

} // namespace
} // namespace detail

// `static` rather than an unnamed namespace, where the array functions of the same
// names would hide them from a qualified call such as esimd::exp(x).

static inline F32 exp(F32 x)
{
    return detail::applyMath<kernels::Exp>(x);
}

static inline F32 exp2(F32 x)
{
    return detail::applyMath<kernels::Exp2>(x);
}

static inline F32 log(F32 x)
{
    return detail::applyMath<kernels::Log>(x);
}

static inline F32 log2(F32 x)
{
    return detail::applyMath<kernels::Log2>(x);
}

static inline F32 log10(F32 x)
{
    return detail::applyMath<kernels::Log10>(x);
}

// x to the power y
static inline F32 pow(F32 x, F32 y)
{
    return detail::applyMath<kernels::Pow>(x, y);
}

static inline F32 tan(F32 x)
{
    return detail::applyMath<kernels::Tan>(x);
}

static inline F32 atan(F32 x)
{
    return detail::applyMath<kernels::Atan>(x);
}

// The angle of the point (x, y)
static inline F32 atan2(F32 y, F32 x)
{
    return detail::applyMath<kernels::Atan2>(y, x);
}

static inline F32 tanh(F32 x)
{
    return detail::applyMath<kernels::Tanh>(x);
}

static inline F32 fastSin(F32 x)
{
    return detail::applyMath<kernels::FastSin>(x);
}

static inline F32 fastCos(F32 x)
{
    return detail::applyMath<kernels::FastCos>(x);
}

} // namespace ESIMD_VECTOR_NAMESPACE

} // namespace esimd

#undef ESIMD_MATH_BACKEND
