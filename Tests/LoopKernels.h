#pragma once

#include <cstdint>

namespace esimd::tests
{

// What a loop gave its body, call by call. `count` goes on past the capacity, so
// that a loop which runs too long fails its test.
template <typename Index>
struct LoopCalls
{
    static constexpr int capacity = 128;

    Index indices[capacity];
    Index active[capacity];
    int count;
};

// The loops of <ESIMD/Loops.h> over one index type.
template <typename Index>
struct RangeLoops
{
    using Loop = void (*)(Index begin, Index end, LoopCalls<Index>& calls) noexcept;

    Loop registers;
    Loop shortBlocks;
    Loop longBlocks;

    // From zero, whatever `begin` is. A call's active count is always zero.
    Loop coveringRegisters;
    Index (*roundUp)(Index count) noexcept;
};

struct LoopKernels
{
    // Multiples of the lanes of every width.
    static constexpr int shortBlock = 16;
    static constexpr int longBlock = 48;

    int lanes;
    RangeLoops<std::int32_t> signedLoops;
    RangeLoops<std::uint32_t> unsignedLoops;
    RangeLoops<std::uint64_t> wideLoops;

    // Lane i is active where bit i of `pattern` is set. Writes the lanes visited and
    // returns how many there were.
    int (*activeLanes)(std::uint32_t pattern, int* visited) noexcept;

    void (*scale)(const float* in, float gain, float* out, int count) noexcept;
};

} // namespace esimd::tests
