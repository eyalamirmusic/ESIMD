#pragma once

#include <cstdint>

namespace esimd::tests
{

// One operation of the 32-bit lane types in <ESIMD/Vector.h>, over whole vectors.
// Every lane travels as its bits, whichever type the operation takes, and a mask
// as 1 or 0. Every count is a multiple of the lanes of an F32.
using LaneOperation = void (*)(const std::uint32_t* a,
                               const std::uint32_t* b,
                               std::uint32_t* out,
                               int count) noexcept;

// The amount is the same for every lane.
using UniformShift = void (*)(const std::uint32_t* in,
                              int amount,
                              std::uint32_t* out,
                              int count) noexcept;

struct SharedIntegerOperations
{
    LaneOperation add;
    LaneOperation subtract;
    LaneOperation multiply;
    LaneOperation addInPlace;
    LaneOperation multiplyInPlace;
    LaneOperation bitAnd;
    LaneOperation bitOr;
    LaneOperation bitXor;
    LaneOperation bitNot;
    LaneOperation shiftLeft;
    LaneOperation shiftRight;
    LaneOperation min;
    LaneOperation max;
    LaneOperation equal;
    LaneOperation notEqual;
    LaneOperation less;
    LaneOperation lessEqual;
    LaneOperation greater;
    LaneOperation greaterEqual;
    LaneOperation selectWhereOdd;

    UniformShift shiftAllLeft;
    UniformShift shiftAllRight;

    // One vector, whose first lane is start, and one of x in every lane.
    void (*laneIndices)(std::uint32_t start, std::uint32_t* out) noexcept;
    void (*broadcast)(std::uint32_t x, std::uint32_t* out) noexcept;

    // One vector: the partial load of count lanes goes to loaded in full, and its
    // partial store to stored.
    void (*partial)(const std::uint32_t* in,
                    std::uint32_t* loaded,
                    std::uint32_t* stored,
                    int count) noexcept;
};

struct FloatOperations
{
    LaneOperation divide;
    LaneOperation negate;
    LaneOperation abs;
    LaneOperation equal;
    LaneOperation notEqual;
    LaneOperation less;
    LaneOperation lessEqual;
    LaneOperation greater;
    LaneOperation greaterEqual;
    LaneOperation selectWhereOdd;
    LaneOperation bitsThroughSigned;
};

struct MaskSummary
{
    std::uint32_t bits;
    bool any;
    bool all;
    bool none;

    bool operator==(const MaskSummary&) const = default;
};

// The masks are set in the lanes where the input is odd. `selectWhereFirst` has the
// first one choose between the second and where the first input's bit 1 is set.
struct MaskOperations
{
    LaneOperation both;
    LaneOperation either;
    LaneOperation exactlyOne;
    LaneOperation equal;
    LaneOperation notEqual;
    LaneOperation inverse;
    LaneOperation firstWithoutSecond;
    LaneOperation selectWhereFirst;

    MaskSummary (*summarize)(const std::uint32_t* in) noexcept;
    MaskSummary (*firstLanes)(int count) noexcept;
};

struct RoundingOperations
{
    LaneOperation floor;
    LaneOperation ceil;
    LaneOperation trunc;
    LaneOperation roundEven;
    LaneOperation floatToSigned;
    LaneOperation floatToUnsigned;
    LaneOperation signedToFloat;
    LaneOperation unsignedToFloat;
};

// One vector each. Bit i of activeLanes sets lane i of the mask.
template <typename Lane>
struct MemoryOperations
{
    void (*gather)(const Lane* base,
                   const std::uint32_t* indices,
                   Lane* out) noexcept;
    void (*gatherMasked)(const Lane* base,
                         const std::uint32_t* indices,
                         std::uint32_t activeLanes,
                         Lane* out) noexcept;
    void (*storeMasked)(Lane* p, const Lane* in, std::uint32_t activeLanes) noexcept;
    void (*scatter)(Lane* base,
                    const std::uint32_t* indices,
                    const Lane* in,
                    std::uint32_t activeLanes) noexcept;
};

using DivideByUniform = void (*)(const std::uint32_t* in,
                                 std::uint32_t divisor,
                                 std::uint32_t* quotients,
                                 std::uint32_t* remainders,
                                 int count) noexcept;

struct LaneKernels
{
    int lanes;
    SharedIntegerOperations signedLanes;
    SharedIntegerOperations unsignedLanes;
    LaneOperation negateSigned;
    FloatOperations floats;
    MaskOperations masks;
    RoundingOperations rounding;
    LaneOperation fmin;
    LaneOperation fmax;
    MemoryOperations<float> floatMemory;
    MemoryOperations<std::int32_t> signedMemory;
    MemoryOperations<std::uint32_t> unsignedMemory;
    DivideByUniform divideByUniform;
};

} // namespace esimd::tests
