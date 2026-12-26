#pragma once

#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace esimd::tests
{

// Has the CPU treat subnormal floats as zero, in and out, for its lifetime. Does
// nothing where the tests have no way to ask for that.
class FlushToZero
{
public:
#if defined(__x86_64__) || defined(_M_X64)
    FlushToZero()
        : before(_mm_getcsr())
    {
        _mm_setcsr(before | 0x8040u);
    }

    ~FlushToZero() { _mm_setcsr(before); }

private:
    unsigned before;
#elif defined(__aarch64__) && defined(__GNUC__)
    FlushToZero()
    {
        __asm__ volatile("mrs %0, fpcr" : "=r"(before));
        write(before | (std::uint64_t {1} << 24));
    }

    ~FlushToZero() { write(before); }

private:
    static void write(std::uint64_t mode)
    {
        __asm__ volatile("msr fpcr, %0" : : "r"(mode));
    }

    std::uint64_t before = 0;
#else
    FlushToZero() {}
    ~FlushToZero() {}

public:
#endif
    FlushToZero(const FlushToZero&) = delete;
    FlushToZero& operator=(const FlushToZero&) = delete;
};

} // namespace esimd::tests
