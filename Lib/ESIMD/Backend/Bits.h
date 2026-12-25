#pragma once

#include "../Common.h"

#if defined(_MSC_VER) && !defined(__clang__)
#include <bit>
#include <intrin.h>
#endif

// The <bit> functions the backends and kernels need, with internal linkage (see
// Kernels/FindByte.h). An instantiation of the standard ones is a symbol shared
// with the whole program, so a copy emitted by an ISA-flagged translation unit
// could end up behind any caller of std::bit_cast, the consumer's included.
namespace esimd::backend
{
namespace
{

template <class To, class From>
To bitCast(From from)
{
    static_assert(sizeof(To) == sizeof(From));

    To to;
    std::memcpy(&to, &from, sizeof(to));
    return to;
}

// Index of the lowest set bit. `bits` must not be zero.
inline int countTrailingZeros(std::uint32_t bits)
{
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long index;
    _BitScanForward(&index, bits);
    return static_cast<int>(index);
#else
    return __builtin_ctz(bits);
#endif
}

inline int countSetBits(std::uint32_t bits)
{
#if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__)
    return static_cast<int>(__popcnt(bits));
#elif defined(_MSC_VER) && !defined(__clang__)
    // No ISA flag here, so sharing the standard instantiation is harmless, and
    // it checks at run time for the POPCNT that baseline x86-64 lacks.
    return std::popcount(bits);
#else
    return __builtin_popcount(bits);
#endif
}

} // namespace
} // namespace esimd::backend
