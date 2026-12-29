#include "LoopKernels.h"

#include <ESIMD/KernelTiers.h>

#include <NanoTest/NanoTest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

using namespace nano;
using esimd::tests::LoopCalls;
using esimd::tests::LoopKernels;
using esimd::tests::RangeLoops;

namespace
{

template <typename Index>
std::string describe(Index begin, Index end)
{
    return "from " + std::to_string(begin) + " to " + std::to_string(end);
}

// Whether the calls step through the range, all but the last with `step` elements.
template <typename Index>
bool coversInOrder(const LoopCalls<Index>& calls, Index begin, Index end, int step)
{
    if (calls.count > LoopCalls<Index>::capacity)
        return false;

    auto index = begin;
    for (auto call = 0; call < calls.count; ++call)
    {
        const auto isLast = call + 1 == calls.count;
        const auto active = calls.active[call];
        const auto whole = static_cast<Index>(step);

        if (calls.indices[call] != index || active < 1 || active > whole
            || (!isLast && active != whole) || active > end - index)
            return false;

        index += active;
    }
    return index == end;
}

template <typename Index>
LoopCalls<Index>
    callsOf(typename RangeLoops<Index>::Loop loop, Index begin, Index end)
{
    auto calls = LoopCalls<Index> {};
    loop(begin, end, calls);
    return calls;
}

template <typename Index>
void checkRange(const RangeLoops<Index>& loops, int lanes, Index begin, Index end)
{
    const auto covers = [&](typename RangeLoops<Index>::Loop loop, int step)
    { return coversInOrder(callsOf<Index>(loop, begin, end), begin, end, step); };

    check(covers(loops.registers, lanes), describe(begin, end));
    check(covers(loops.shortBlocks, LoopKernels::shortBlock), describe(begin, end));
    check(covers(loops.longBlocks, LoopKernels::longBlock), describe(begin, end));
}

// A few unrolled widths and blocks, and one more.
int longestRange(const LoopKernels& kernels)
{
    return std::max(3 * 4 * kernels.lanes, 3 * LoopKernels::longBlock) + 1;
}

template <typename Index>
void checkRanges(const RangeLoops<Index>& loops, const LoopKernels& kernels)
{
    constexpr auto last = std::numeric_limits<Index>::max();

    for (auto length = 0; length <= longestRange(kernels); ++length)
    {
        const auto distance = static_cast<Index>(length);
        for (auto begin: {Index {0}, Index {1}, Index {7}, Index {1000}})
            checkRange<Index>(loops, kernels.lanes, begin, begin + distance);

        checkRange<Index>(loops, kernels.lanes, last - distance, last);

        if constexpr (std::is_signed_v<Index>)
        {
            constexpr auto first = std::numeric_limits<Index>::min();
            checkRange<Index>(loops, kernels.lanes, first, first + distance);
            checkRange<Index>(loops, kernels.lanes, -distance, distance);
        }
    }
}

template <typename Index>
void checkEmptyRanges(const RangeLoops<Index>& loops)
{
    constexpr auto first = std::numeric_limits<Index>::min();
    constexpr auto last = std::numeric_limits<Index>::max();

    for (auto loop: {loops.registers, loops.shortBlocks, loops.longBlocks})
    {
        check(callsOf<Index>(loop, 0, 0).count == 0);
        check(callsOf<Index>(loop, 5, 5).count == 0);
        check(callsOf<Index>(loop, first, first).count == 0);
        check(callsOf<Index>(loop, last, last).count == 0);
    }
}

template <typename Index>
void checkCoveringRegisters(const RangeLoops<Index>& loops,
                            const LoopKernels& kernels)
{
    for (auto length = 0; length <= longestRange(kernels); ++length)
    {
        const auto calls =
            callsOf<Index>(loops.coveringRegisters, 0, static_cast<Index>(length));
        const auto registers = (length + kernels.lanes - 1) / kernels.lanes;

        check(calls.count == registers, std::to_string(length));
        for (auto call = 0; call < std::min(calls.count, registers); ++call)
            check(calls.indices[call] == static_cast<Index>(call * kernels.lanes));

        check(loops.roundUp(static_cast<Index>(length))
              == static_cast<Index>(registers * kernels.lanes));
    }

    const auto lanes = static_cast<Index>(kernels.lanes);
    const auto largest = std::numeric_limits<Index>::max() / lanes * lanes;
    check(loops.roundUp(largest) == largest);
    check(loops.roundUp(largest - 1) == largest);
    check(loops.roundUp(largest - lanes) == largest - lanes);
}

template <typename Check>
void forEachIndexType(const LoopKernels& kernels, const Check& checkLoops)
{
    checkLoops(kernels.signedLoops);
    checkLoops(kernels.unsignedLoops);
    checkLoops(kernels.wideLoops);
}

auto tLoopsCoverRanges = test("ESIMD/loopsCoverEveryRangeInOrder") = []
{
    for (const auto& kernels: esimd::runnableKernels<LoopKernels>())
        forEachIndexType(kernels,
                         [&](const auto& loops) { checkRanges(loops, kernels); });
};

auto tLoopsSkipEmptyRanges = test("ESIMD/loopsSkipEmptyRanges") = []
{
    for (const auto& kernels: esimd::runnableKernels<LoopKernels>())
        forEachIndexType(kernels,
                         [](const auto& loops) { checkEmptyRanges(loops); });
};

auto tCoveringRegisters = test("ESIMD/coveringRegistersReachTheCount") = []
{
    for (const auto& kernels: esimd::runnableKernels<LoopKernels>())
        forEachIndexType(kernels,
                         [&](const auto& loops)
                         { checkCoveringRegisters(loops, kernels); });
};

auto tActiveLanes = test("ESIMD/activeLanesVisitEveryMask") = []
{
    for (const auto& kernels: esimd::runnableKernels<LoopKernels>())
    {
        auto mismatches = 0;
        for (auto pattern = 0u; pattern < 1u << kernels.lanes; ++pattern)
        {
            auto expected = std::vector<int> {};
            for (auto lane = 0; lane < kernels.lanes; ++lane)
                if ((pattern >> lane & 1u) != 0)
                    expected.push_back(lane);

            auto visited = std::vector<int>(32);
            visited.resize(kernels.activeLanes(pattern, visited.data()));
            mismatches += visited != expected;
        }
        check(mismatches == 0);
    }
};

auto tLoopRunsKernel = test("ESIMD/registerLoopMatchesScalarLoop") = []
{
    constexpr auto untouched = 1000.f;

    for (const auto& kernels: esimd::runnableKernels<LoopKernels>())
        for (auto count = 0; count <= longestRange(kernels); ++count)
        {
            auto in = std::vector<float>(count);
            for (auto i = 0; i < count; ++i)
                in[i] = static_cast<float>(i);

            auto expected = std::vector<float>(count + 1, untouched);
            for (auto i = 0; i < count; ++i)
                expected[i] = in[i] * 0.5f;

            auto out = std::vector<float>(count + 1, untouched);
            kernels.scale(in.data(), 0.5f, out.data(), count);
            check(out == expected, std::to_string(count));
        }
};

} // namespace
