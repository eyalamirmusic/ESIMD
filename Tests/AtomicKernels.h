#pragma once

#include <cstdint>

namespace esimd::tests
{

// The functions of <ESIMD/Atomics.h>, compiled at some tier.
struct AtomicKernels
{
    using Update = std::uint32_t (*)(std::uint32_t* word,
                                     std::uint32_t operand) noexcept;

    std::uint32_t (*load)(const std::uint32_t* word) noexcept;
    void (*store)(std::uint32_t* word, std::uint32_t value) noexcept;
    Update fetchAdd;
    Update fetchSub;
    Update fetchAnd;
    Update fetchOr;
    Update fetchXor;
    Update exchange;
};

} // namespace esimd::tests
