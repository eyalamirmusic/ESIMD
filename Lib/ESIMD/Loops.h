#pragma once

#include "Backend/Bits.h"
#include "Vector.h"

#include <type_traits>

// Loops over a range of elements, one register or one block of registers at a time:
//
//     esimd::forEachRegister(0,
//                            count,
//                            [&](int index, int activeLanes)
//                            {
//                                const auto x =
//                                    esimd::loadPartial(in + index, activeLanes);
//                                esimd::storePartial(
//                                    out + index, x * gain, activeLanes);
//                            });
//
// The body runs once per register or block, in ascending order. An index is any
// integer type at least as wide as int, and the counts given to the body have the
// same type. A range may be empty and may end at the largest value of its type, but
// it must not end before it begins: `begin <= end` is not checked.
//
// Like the functions of VectorMath.h, these have internal linkage: call them from
// code that has it too, such as a kernel in an unnamed namespace.

// GCC leaves a body with several callers out of line, at a call per register.
#if defined(__GNUC__) && !defined(__clang__)
#define ESIMD_INLINE_CALLS [[gnu::flatten]]
#else
#define ESIMD_INLINE_CALLS
#endif

namespace esimd
{

inline namespace ESIMD_VECTOR_NAMESPACE
{

namespace detail
{
namespace
{

template <typename Index>
constexpr bool isLoopIndex =
    std::is_integral_v<Index> && sizeof(Index) >= sizeof(int);

// Unsigned, since a signed range can be longer than its type's largest value.
template <typename Index>
constexpr bool holdsAtLeast(Index begin, Index end, Index count)
{
    using Length = std::make_unsigned_t<Index>;
    return static_cast<Length>(end) - static_cast<Length>(begin)
           >= static_cast<Length>(count);
}

template <typename Index>
constexpr Index activeCount(Index begin, Index end, Index most)
{
    return holdsAtLeast(begin, end, most) ? most : end - begin;
}

} // namespace
} // namespace detail

// Calls body(index, activeLanes) for every register of elements from `begin` up to
// `end`. `activeLanes` is F32::lanes, except that the last call may have fewer.
// Requires begin <= end.
template <typename Index, typename Body>
ESIMD_INLINE_CALLS static void
    forEachRegister(Index begin, Index end, const Body& body)
{
    static_assert(detail::isLoopIndex<Index>);

    constexpr auto lanes = static_cast<Index>(F32::lanes);
    auto index = begin;

// Clang does not unroll a loop like this one by itself. The other compilers are no
// faster with it unrolled, and cl is a quarter slower.
#if defined(__clang__)
    constexpr auto unrolledLanes = 4 * lanes;

    while (detail::holdsAtLeast(index, end, unrolledLanes))
    {
        body(index, lanes);
        body(index + lanes, lanes);
        body(index + 2 * lanes, lanes);
        body(index + 3 * lanes, lanes);
        index += unrolledLanes;
    }

    while (index < end)
    {
        const auto activeLanes = detail::activeCount(index, end, lanes);
        body(index, activeLanes);
        index += activeLanes;
    }
#else
    for (; detail::holdsAtLeast(index, end, lanes); index += lanes)
        body(index, lanes);

    if (index < end)
        body(index, end - index);
#endif
}

// Calls body(index, activeCount) for every block of `blockLength` elements from
// `begin` up to `end`. `activeCount` is `blockLength`, except that the last call may
// have fewer. A block is a whole number of registers. Requires begin <= end.
template <int blockLength, typename Index, typename Body>
ESIMD_INLINE_CALLS static void forEachBlock(Index begin, Index end, const Body& body)
{
    static_assert(detail::isLoopIndex<Index>);
    static_assert(blockLength > 0 && blockLength % F32::lanes == 0);

    for (auto index = begin; index < end;)
    {
        const auto active =
            detail::activeCount(index, end, static_cast<Index>(blockLength));
        body(index, active);
        index += active;
    }
}

// `count`, which is not negative, rounded up to whole registers: how many elements
// forEachCoveringRegister reaches. The result has to fit the type.
template <typename Index>
static constexpr Index roundUpToRegisters(Index count)
{
    static_assert(detail::isLoopIndex<Index>);

    constexpr auto lanes = static_cast<Index>(F32::lanes);
    return (count + (lanes - 1)) / lanes * lanes;
}

// Calls body(index) with the first element of each register that the elements from 0
// up to `count` need. The last register may reach past `count`, so this is for
// buffers that hold roundUpToRegisters(count) elements, such as those of a block.
template <typename Index, typename Body>
static void forEachCoveringRegister(Index count, const Body& body)
{
    static_assert(detail::isLoopIndex<Index>);

    constexpr auto lanes = static_cast<Index>(F32::lanes);
    for (auto index = Index {0}; index < count; index += lanes)
        body(index);
}

// Calls visit(lane), with an int, for each lane set in the mask, in ascending order.
template <typename Visit>
static void forEachActiveLane(Mask mask, const Visit& visit)
{
    for (auto lanes = mask.bits(); lanes != 0; lanes &= lanes - 1)
        visit(backend::countTrailingZeros(lanes));
}

} // namespace ESIMD_VECTOR_NAMESPACE

} // namespace esimd

#undef ESIMD_INLINE_CALLS
