#include "IsaTiers.h"
#include "MixedWidth.h"

#include <ESIMD/KernelTiers.h>
#include <ESIMD/Vector.h>

#include <NanoTest/NanoTest.h>

#include <algorithm>
#include <vector>

using namespace nano;
using esimd::tests::MixedWidthKernels;

namespace
{

auto kernelExports = 0;

// Small integers, so a fused and an unfused multiply-add agree exactly.
template <typename Sample>
std::vector<Sample> ramp(int count, int step)
{
    auto values = std::vector<Sample>(count);
    for (auto i = 0; i < count; ++i)
        values[i] = static_cast<Sample>((i * step) % 23 - 7);
    return values;
}

template <typename Sample>
void checkElementwise(const esimd::tests::WidthKernels<Sample>& kernels, int count)
{
    const auto a = ramp<Sample>(count, 3);
    const auto b = ramp<Sample>(count, 5);
    const auto c = ramp<Sample>(count, 7);

    constexpr auto untouched = Sample {1000};
    auto combined = std::vector<Sample>(count + 1, untouched);
    auto reversed = std::vector<Sample>(count);
    auto interleaved = std::vector<Sample>(2 * count);

    kernels.combine(a.data(), b.data(), c.data(), combined.data(), count);
    kernels.reverse(a.data(), reversed.data(), count);
    kernels.interleave(a.data(), b.data(), interleaved.data(), count);

    auto total = Sample {};
    for (auto i = 0; i < count; ++i)
    {
        check(combined[i] == (a[i] + b[i]) * c[i] - a[i] + a[i] * b[i]);
        check(reversed[i] == a[count - 1 - i]);
        check(interleaved[2 * i] == a[i]);
        check(interleaved[2 * i + 1] == b[i]);
        total += a[i];
    }

    check(combined[count] == untouched);
    check(kernels.sum(a.data(), count) == total);
}

template <typename Sample>
void checkTranspose(const esimd::tests::WidthKernels<Sample>& kernels)
{
    const auto lanes = kernels.lanes;

    auto square = std::vector<Sample>(lanes * lanes);
    for (auto i = 0; i < lanes * lanes; ++i)
        square[i] = static_cast<Sample>(i);

    kernels.transpose(square.data());

    for (auto row = 0; row < lanes; ++row)
        for (auto lane = 0; lane < lanes; ++lane)
            check(square[row * lanes + lane]
                  == static_cast<Sample>(lane * lanes + row));
}

template <typename Sample>
void checkKernels(const esimd::tests::WidthKernels<Sample>& kernels)
{
    for (auto count: {1, 3, 8, 16, 37})
        checkElementwise(kernels, count);

    checkTranspose(kernels);
}

void checkMixedWidth(const MixedWidthKernels& kernels)
{
    checkKernels(kernels.floats);
    checkKernels(kernels.doubles);
}

auto tBaselineBesideAvx2 = test("ESIMD/vectorAtBaselineBesideAvx2") = []
{
    const auto baseline = esimd::baselineKernel<MixedWidthKernels>();

    check(baseline.floats.lanes == esimd::F32::lanes);
    check(baseline.doubles.lanes == esimd::F64::lanes);
    checkMixedWidth(baseline);
};

auto tAvx2BesideBaseline = test("ESIMD/vectorAtAvx2BesideBaseline") = []
{
    if (!esimd::tests::canTestAvx2())
        return;

    const auto widest = esimd::widestKernel<MixedWidthKernels>();

    // Wider than AVX2 only when the whole build is.
    check(widest.floats.lanes == std::max(8, int {esimd::F32::lanes}));
    check(widest.doubles.lanes == std::max(4, int {esimd::F64::lanes}));
    checkMixedWidth(widest);
};

auto tRunnableKernels = test("ESIMD/runnableKernelsGoFromBaselineToWidest") = []
{
    const auto kernels = esimd::runnableKernels<MixedWidthKernels>();
    const auto baseline = esimd::baselineKernel<MixedWidthKernels>();
    const auto widest = esimd::widestKernel<MixedWidthKernels>();

    check(kernels.size() == (esimd::tests::canTestAvx2() ? 2 : 1));
    check(kernels.begin()->floats.sum == baseline.floats.sum);
    check(kernels.widest().floats.sum == widest.floats.sum);

    auto lanes = 0;
    for (const auto& kernel: kernels)
    {
        check(kernel.floats.lanes >= lanes);
        lanes = kernel.floats.lanes;
        checkMixedWidth(kernel);
    }
};

auto tWidestKernel = test("ESIMD/widestKernelHasTheMostLanes") = []
{
    const auto& widest = esimd::widestKernel<MixedWidthKernels>();

    for (const auto& kernel: esimd::runnableKernels<MixedWidthKernels>())
    {
        check(widest.floats.lanes >= kernel.floats.lanes);
        check(widest.doubles.lanes >= kernel.doubles.lanes);
    }
};

auto tLookupsAreStored = test("ESIMD/kernelLookupsExportEachTierOnce") = []
{
    const auto& baseline = esimd::baselineKernel<MixedWidthKernels>();
    const auto& kernels = esimd::runnableKernels<MixedWidthKernels>();
    const auto& widest = esimd::widestKernel<MixedWidthKernels>();

    check(&esimd::baselineKernel<MixedWidthKernels>() == &baseline);
    check(&esimd::runnableKernels<MixedWidthKernels>() == &kernels);
    check(&esimd::widestKernel<MixedWidthKernels>() == &widest);
    check(&kernels.widest() == &widest);

    check(kernelExports == kernels.size());
};

} // namespace

void esimd::tests::countKernelExport() noexcept
{
    ++kernelExports;
}
