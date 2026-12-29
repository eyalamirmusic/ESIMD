#include "LoopKernels.h"

#include <ESIMD/KernelTiers.h>
#include <ESIMD/Loops.h>
#include <ESIMD/Vector.h>

namespace esimd::tests
{

// Unnamed so that each compile of this file owns its copy, at its own width.
namespace
{

template <typename Index>
void record(LoopCalls<Index>& calls, Index index, Index active)
{
    if (calls.count < LoopCalls<Index>::capacity)
    {
        calls.indices[calls.count] = index;
        calls.active[calls.count] = active;
    }
    ++calls.count;
}

template <typename Index>
void recordRegisters(Index begin, Index end, LoopCalls<Index>& calls) noexcept
{
    esimd::forEachRegister(begin,
                           end,
                           [&calls](Index index, Index activeLanes)
                           { record(calls, index, activeLanes); });
}

template <int blockLength, typename Index>
void recordBlocks(Index begin, Index end, LoopCalls<Index>& calls) noexcept
{
    esimd::forEachBlock<blockLength>(begin,
                                     end,
                                     [&calls](Index index, Index activeCount)
                                     { record(calls, index, activeCount); });
}

template <typename Index>
void recordCoveringRegisters(Index, Index end, LoopCalls<Index>& calls) noexcept
{
    esimd::forEachCoveringRegister(
        end, [&calls](Index index) { record(calls, index, Index {0}); });
}

template <typename Index>
Index roundUp(Index count) noexcept
{
    return esimd::roundUpToRegisters(count);
}

Mask maskOf(std::uint32_t pattern)
{
    const auto laneBits = U32::broadcast(1u) << I32::laneIndices(0).asUnsigned();
    return (U32::broadcast(pattern) & laneBits) != U32::zero();
}

int activeLanes(std::uint32_t pattern, int* visited) noexcept
{
    auto count = 0;
    esimd::forEachActiveLane(maskOf(pattern),
                             [&](int lane) { visited[count++] = lane; });
    return count;
}

void scale(const float* in, float gain, float* out, int count) noexcept
{
    esimd::forEachRegister(0,
                           count,
                           [&](int index, int lanes)
                           {
                               const auto x = esimd::loadPartial(in + index, lanes);
                               esimd::storePartial(
                                   out + index, x * F32::broadcast(gain), lanes);
                           });
}

template <typename Index>
RangeLoops<Index> makeRangeLoops() noexcept
{
    return {&recordRegisters<Index>,
            &recordBlocks<LoopKernels::shortBlock, Index>,
            &recordBlocks<LoopKernels::longBlock, Index>,
            &recordCoveringRegisters<Index>,
            &roundUp<Index>};
}

} // namespace

} // namespace esimd::tests

namespace esimd
{

tests::LoopKernels exportKernel(KernelFor<tests::LoopKernels, ThisTier>) noexcept
{
    return {F32::lanes,
            tests::makeRangeLoops<std::int32_t>(),
            tests::makeRangeLoops<std::uint32_t>(),
            tests::makeRangeLoops<std::uint64_t>(),
            &tests::activeLanes,
            &tests::scale};
}

} // namespace esimd
