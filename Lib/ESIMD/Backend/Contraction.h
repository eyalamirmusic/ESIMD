#pragma once

// GCC contracts by default, and neither compiler has a pragma for it that a
// header can use without changing its includer: GCC does not inline a function
// whose options differ, and Clang's does not reach the intrinsics. The library
// itself is compiled with contraction off and needs none of this.
#if !defined(ESIMD_FP_CONTRACTION_OFF) && (defined(__GNUC__) || defined(__clang__))
#if defined(__aarch64__)
#define ESIMD_FLOAT_REGISTER "w"
#elif defined(__AVX512F__)
#define ESIMD_FLOAT_REGISTER "v"
#elif defined(__FMA__) || defined(__FMA4__)
#define ESIMD_FLOAT_REGISTER "x"
#endif
#endif

namespace esimd::backend
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

// A product that is rounded before anything is added to it, because the compiler
// cannot see where it came from. It emits no instruction.
template <class Register>
Register roundedAlone(Register product)
{
#if defined(ESIMD_FLOAT_REGISTER)
    __asm__("" : "+" ESIMD_FLOAT_REGISTER(product));
#endif
    return product;
}

} // namespace
} // namespace esimd::backend

#undef ESIMD_FLOAT_REGISTER
