#include "ExportedKernels.h"
#include "IsaTiers.h"
#include "RegisteredKernels.h"

#include <ESIMD/KernelTiers.h>

#include <NanoTest/NanoTest.h>

#include <array>

using namespace nano;
using esimd::tests::LayeredKernel;
using esimd::tests::NumberedKernel;

namespace
{

auto numberedExports = 0;

template <std::uint64_t identity>
void checkMatchesStoredLookups(const consumer::RegisteredKernel& registered)
{
    using Kernel = consumer::IdentifiedKernel<identity>;

    const auto exported = esimd::exportKernels<Kernel>();
    const auto& stored = esimd::runnableKernels<Kernel>();

    check(exported.size() == (esimd::tests::canTestAvx2() ? 2 : 1));
    check(exported.size() == stored.size());
    for (auto i = 0; i < exported.size(); ++i)
        check(exported.begin()[i].function == stored.begin()[i].function);

    check(exported.baseline().function == esimd::baselineKernel<Kernel>().function);
    check(exported.widest().function == esimd::widestKernel<Kernel>().function);

    check(registered.identity == identity);
    check(registered.baseline == exported.baseline().function);
    check(registered.widest == exported.widest().function);
}

template <typename Expected>
void checkRegistered(const consumer::RegisteredKernel& registered, Expected expected)
{
    constexpr auto count = 37;
    constexpr auto untouched = -1.0f;

    auto in = std::array<float, count> {};
    for (auto i = 0; i < count; ++i)
        in[i] = static_cast<float>(i - 7);

    for (auto function: {registered.baseline, registered.widest})
    {
        auto out = std::array<float, count + 1> {};
        out[count] = untouched;
        function(in.data(), out.data(), count);

        for (auto i = 0; i < count; ++i)
            check(out[i] == expected(in[i]));
        check(out[count] == untouched);
    }
}

auto tExportedMatchStored = test("ESIMD/exportKernelsMatchesStoredLookups") = []
{
    const auto& registered = consumer::registeredKernels();

    check(registered.size() == 2);
    checkMatchesStoredLookups<consumer::doublingIdentity>(registered[0]);
    checkMatchesStoredLookups<consumer::squaringIdentity>(registered[1]);
};

auto tRegisteredKernels = test("ESIMD/kernelsRegisteredBeforeMainRun") = []
{
    const auto& registered = consumer::registeredKernels();

    check(registered.size() == 2);
    checkRegistered(registered[0], [](float x) { return x + x; });
    checkRegistered(registered[1], [](float x) { return x * x; });
};

auto tExportsAreFresh = test("ESIMD/exportKernelsExportsEveryTime") = []
{
    const auto exportsBefore = numberedExports;
    const auto first = esimd::exportKernels<NumberedKernel>();
    const auto second = esimd::exportKernels<NumberedKernel>();

    check(numberedExports == exportsBefore + first.size() + second.size());

    auto expected = exportsBefore;
    for (const auto& kernels: {first, second})
        for (const auto& kernel: kernels)
            check(kernel.exportNumber == ++expected);
};

auto tExportAsksForBaseline = test("ESIMD/exportKernelMayAskForBaselineKernel") = []
{
    const auto kernels = esimd::exportKernels<LayeredKernel>();
    const auto baselineLanes = kernels.baseline().lanes();

    check(kernels.widest().lanes() >= baselineLanes);
    for (const auto& kernel: kernels)
        check(kernel.baselineLanes() == baselineLanes);
};

} // namespace

int esimd::tests::nextExportNumber() noexcept
{
    return ++numberedExports;
}
