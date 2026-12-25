#include "GuardedFloats.h"
#include "IsaTiers.h"
#include "MixedWidth.h"

#include <ESIMD/KernelTiers.h>

#include <NanoTest/NanoTest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace nano;
using esimd::tests::ConversionKernels;
using esimd::tests::MixedWidthKernels;

namespace
{

constexpr auto widestLanes = 16;

template <typename T>
bool sameBits(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.size() == b.size()
           && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// Each value lands in every lane of the widest vector.
std::vector<double> inEveryLane(const std::vector<double>& values)
{
    auto result = std::vector<double> {};
    for (auto value: values)
        for (auto lane = 0; lane < widestLanes; ++lane)
        {
            result.insert(result.end(), lane, 1.5);
            result.push_back(value);
            result.insert(result.end(), widestLanes - 1 - lane, 1.5);
        }
    return result;
}

void addWithNeighbours(std::vector<double>& values, double value)
{
    values.push_back(std::nextafter(value, -4e9));
    values.push_back(value);
    values.push_back(std::nextafter(value, 4e9));
}

std::vector<double> truncationInputs()
{
    auto values = std::vector<double> {0.0, 0.5, 0.999999999, 1e-300};

    for (auto whole: {1.0,
                      2.0,
                      4095.0,
                      16'777'215.0,
                      16'777'216.0,
                      16'777'217.0,
                      16'777'219.0,
                      1'000'000'007.0,
                      2'147'482'647.0,
                      2'147'482'648.0})
    {
        addWithNeighbours(values, whole);
        values.push_back(whole + 0.5);
    }

    const auto positive = values;
    for (auto value: positive)
        values.push_back(-value);

    values.push_back(std::nextafter(2'147'483'648.0, 0.0));
    values.push_back(std::nextafter(-2'147'483'649.0, 0.0));
    return inEveryLane(values);
}

void checkTruncation(const ConversionKernels& kernels)
{
    const auto in = truncationInputs();
    const auto count = static_cast<int>(in.size());

    auto expectedInts = std::vector<std::int32_t>(in.size());
    auto expected = std::vector<double>(in.size());
    for (auto i = std::size_t {0}; i < in.size(); ++i)
    {
        expectedInts[i] = static_cast<std::int32_t>(in[i]);
        expected[i] = expectedInts[i];
    }

    auto ints = std::vector<std::int32_t>(in.size());
    kernels.storeTruncated(in.data(), ints.data(), count);
    check(sameBits(ints, expectedInts));

    auto truncated = std::vector<double>(in.size());
    kernels.truncate(in.data(), truncated.data(), count);
    check(sameBits(truncated, expected));
}

void checkLoads(const ConversionKernels& kernels,
                const float* base,
                const std::vector<std::int32_t>& offsets)
{
    const auto count = offsets.size();

    auto expected = std::vector<float>(4 * count);
    for (auto element = std::size_t {0}; element < 4; ++element)
        for (auto i = std::size_t {0}; i < count; ++i)
            expected[element * count + i] =
                base[offsets[i] + static_cast<int>(element)];

    auto loaded = std::vector<float>(4 * count);
    kernels.loadFours(base, offsets.data(), loaded.data(), static_cast<int>(count));
    check(sameBits(loaded, expected));
}

void checkLoadFours(const ConversionKernels& kernels)
{
    const auto memory = esimd::tests::GuardedFloats {};
    for (auto i = 0; i < memory.size(); ++i)
        memory.data()[i] = static_cast<float>(i);

    const auto lastGroup = memory.size() - 4;
    auto scattered = std::vector<std::int32_t>(3 * widestLanes);
    for (auto i = 0; i < 3 * widestLanes; ++i)
        scattered[i] = (i * 389) % (lastGroup + 1);
    checkLoads(kernels, memory.data(), scattered);

    // Negative offsets, back from one past the end.
    auto backwards = scattered;
    for (auto& offset: backwards)
        offset = -4 - offset;
    checkLoads(kernels, memory.data() + memory.size(), backwards);

    // Every lane at either edge, where one float too many is unreadable.
    checkLoads(kernels, memory.data(), std::vector<std::int32_t>(widestLanes, 0));
    checkLoads(
        kernels, memory.data(), std::vector<std::int32_t>(widestLanes, lastGroup));
}

template <typename Check>
void checkRunnableTiers(Check&& checkTier)
{
    esimd::tests::canTestAvx2();
    for (const auto& kernels: esimd::runnableKernels<MixedWidthKernels>())
        checkTier(kernels.conversions);
}

auto tTruncation = test("ESIMD/doubleVectorTruncatesLikeScalar") = []
{ checkRunnableTiers(checkTruncation); };

auto tLoadFours = test("ESIMD/loadFoursReadsOnlyItsGroups") = []
{ checkRunnableTiers(checkLoadFours); };

} // namespace
