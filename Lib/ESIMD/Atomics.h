#pragma once

#include <cstdint>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

// Relaxed atomic operations on a plain, aligned std::uint32_t: each is atomic, and
// none orders any other memory access. The fetch functions and exchange return the
// value from before, and arithmetic wraps.
//
// Internal linkage, and no std::atomic_ref: baseline code could end up running a
// shared copy of either that was compiled for AVX2.
namespace esimd::relaxed
{
namespace
{

#if defined(_MSC_VER) && !defined(__clang__)

inline volatile long* asLong(std::uint32_t* word) noexcept
{
    return reinterpret_cast<volatile long*>(word);
}

inline std::uint32_t load(const std::uint32_t* word) noexcept
{
    return static_cast<std::uint32_t>(
        __iso_volatile_load32(reinterpret_cast<const volatile int*>(word)));
}

inline void store(std::uint32_t* word, std::uint32_t value) noexcept
{
    __iso_volatile_store32(reinterpret_cast<volatile int*>(word),
                           static_cast<int>(value));
}

inline std::uint32_t fetchAdd(std::uint32_t* word, std::uint32_t operand) noexcept
{
    return static_cast<std::uint32_t>(
        _InterlockedExchangeAdd(asLong(word), static_cast<long>(operand)));
}

inline std::uint32_t fetchAnd(std::uint32_t* word, std::uint32_t operand) noexcept
{
    return static_cast<std::uint32_t>(
        _InterlockedAnd(asLong(word), static_cast<long>(operand)));
}

inline std::uint32_t fetchOr(std::uint32_t* word, std::uint32_t operand) noexcept
{
    return static_cast<std::uint32_t>(
        _InterlockedOr(asLong(word), static_cast<long>(operand)));
}

inline std::uint32_t fetchXor(std::uint32_t* word, std::uint32_t operand) noexcept
{
    return static_cast<std::uint32_t>(
        _InterlockedXor(asLong(word), static_cast<long>(operand)));
}

inline std::uint32_t exchange(std::uint32_t* word, std::uint32_t value) noexcept
{
    return static_cast<std::uint32_t>(
        _InterlockedExchange(asLong(word), static_cast<long>(value)));
}

#else

inline std::uint32_t load(const std::uint32_t* word) noexcept
{
    return __atomic_load_n(word, __ATOMIC_RELAXED);
}

inline void store(std::uint32_t* word, std::uint32_t value) noexcept
{
    __atomic_store_n(word, value, __ATOMIC_RELAXED);
}

inline std::uint32_t fetchAdd(std::uint32_t* word, std::uint32_t operand) noexcept
{
    return __atomic_fetch_add(word, operand, __ATOMIC_RELAXED);
}

inline std::uint32_t fetchAnd(std::uint32_t* word, std::uint32_t operand) noexcept
{
    return __atomic_fetch_and(word, operand, __ATOMIC_RELAXED);
}

inline std::uint32_t fetchOr(std::uint32_t* word, std::uint32_t operand) noexcept
{
    return __atomic_fetch_or(word, operand, __ATOMIC_RELAXED);
}

inline std::uint32_t fetchXor(std::uint32_t* word, std::uint32_t operand) noexcept
{
    return __atomic_fetch_xor(word, operand, __ATOMIC_RELAXED);
}

inline std::uint32_t exchange(std::uint32_t* word, std::uint32_t value) noexcept
{
    return __atomic_exchange_n(word, value, __ATOMIC_RELAXED);
}

#endif

inline std::uint32_t fetchSub(std::uint32_t* word, std::uint32_t operand) noexcept
{
    return fetchAdd(word, std::uint32_t {0} - operand);
}

} // namespace
} // namespace esimd::relaxed
