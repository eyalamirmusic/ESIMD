#include "AtomicKernels.h"

#include <ESIMD/KernelTiers.h>

#include <NanoTest/NanoTest.h>

#include <algorithm>
#include <thread>
#include <vector>

using namespace nano;
using esimd::tests::AtomicKernels;

namespace
{

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
constexpr auto platformHasThreads = false;
#else
constexpr auto platformHasThreads = true;
#endif

constexpr auto largest = std::uint32_t {0xffffffff};

void checkUpdate(AtomicKernels::Update update,
                 std::uint32_t before,
                 std::uint32_t operand,
                 std::uint32_t after)
{
    constexpr auto untouched = std::uint32_t {0xa5a5a5a5};
    std::uint32_t words[] = {untouched, before, untouched};

    check(update(&words[1], operand) == before);
    check(words[1] == after);
    check(words[0] == untouched);
    check(words[2] == untouched);
}

void checkOperations(const AtomicKernels& atomics)
{
    auto word = std::uint32_t {0};
    for (auto value: {0u, 1u, 0x7fffffffu, 0x80000000u, 0xdeadbeefu, largest})
    {
        atomics.store(&word, value);
        check(word == value);
        check(atomics.load(&word) == value);
        checkUpdate(atomics.exchange, ~value, value, value);
    }

    checkUpdate(atomics.fetchAdd, 40, 2, 42);
    checkUpdate(atomics.fetchAdd, 0x7fffffff, 1, 0x80000000);
    checkUpdate(atomics.fetchAdd, largest, 3, 2);

    checkUpdate(atomics.fetchSub, 42, 2, 40);
    checkUpdate(atomics.fetchSub, 42, 0, 42);
    checkUpdate(atomics.fetchSub, 0x80000000, 1, 0x7fffffff);
    checkUpdate(atomics.fetchSub, 2, 3, largest);
    checkUpdate(atomics.fetchSub, 0, 0x80000000, 0x80000000);

    checkUpdate(atomics.fetchAnd, 0xff00ff00, 0xf0f0f0f0, 0xf000f000);
    checkUpdate(atomics.fetchOr, 0xff00ff00, 0xf0f0f0f0, 0xfff0fff0);
    checkUpdate(atomics.fetchXor, 0xff00ff00, 0xf0f0f0f0, 0x0ff00ff0);
}

auto tAtomicOperations = test("ESIMD/relaxedAtomicsReturnOldValuesAndWrap") = []
{
    for (const auto& atomics: esimd::runnableKernels<AtomicKernels>())
        checkOperations(atomics);
};

// Threads on different tiers share the counter, and each number it gives out has to
// reach exactly one of them.
auto tAtomicsAcrossThreads = test("ESIMD/relaxedFetchAddAcrossThreads") = []
{
    if (!platformHasThreads)
        return;

    constexpr auto threadCount = 4;
    constexpr auto addsPerThread = 50000;
    constexpr auto total = threadCount * addsPerThread;

    auto counter = std::uint32_t {0};
    auto timesReturned = std::vector<int>(total);

    const auto takeNumbers = [&](const AtomicKernels& atomics)
    {
        for (auto i = 0; i < addsPerThread; ++i)
            ++timesReturned[atomics.fetchAdd(&counter, 1)];
    };

    const auto& baseline = esimd::baselineKernel<AtomicKernels>();
    const auto& widest = esimd::widestKernel<AtomicKernels>();

    auto threads = std::vector<std::thread> {};
    for (auto i = 0; i < threadCount; ++i)
        threads.emplace_back(takeNumbers, i % 2 == 0 ? baseline : widest);
    for (auto& thread: threads)
        thread.join();

    check(counter == total);
    check(std::ranges::all_of(timesReturned, [](int times) { return times == 1; }));
};

} // namespace
