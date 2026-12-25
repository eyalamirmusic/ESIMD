// MSVC's headers deprecate std::getenv unless this comes before them.
#define _CRT_SECURE_NO_WARNINGS

#include "IsaTiers.h"

#include <ESIMD/Cpu.h>

#include <NanoTest/NanoTest.h>

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace esimd::tests
{

namespace
{

#if defined(ESIMD_HAS_AVX2)
constexpr auto avx2CompiledIn = true;
#else
constexpr auto avx2CompiledIn = false;
#endif

#if defined(ESIMD_HAS_AVX512)
constexpr auto avx512CompiledIn = true;
#else
constexpr auto avx512CompiledIn = false;
#endif

struct Tier
{
    std::string name;
    std::string requireVariable;
    bool compiledIn = false;
    bool cpuHasIt = false;
    bool skipReported = false;
};

bool isRequired(const Tier& tier)
{
    const auto* value = std::getenv(tier.requireVariable.c_str());
    return value != nullptr && std::string_view(value) == "1";
}

std::string unavailableReason(const Tier& tier)
{
    return tier.compiledIn ? "this CPU lacks it" : "not compiled in";
}

void reportSkipOnce(Tier& tier)
{
    if (tier.skipReported)
        return;

    tier.skipReported = true;
    std::cout << tier.name << " tests skipped: " << unavailableReason(tier) << '\n';
}

bool canTest(Tier& tier, const std::source_location& loc)
{
    if (tier.compiledIn && tier.cpuHasIt)
        return true;

    if (isRequired(tier))
        nano::check(false,
                    tier.requireVariable + "=1, but " + tier.name
                        + " is unavailable: " + unavailableReason(tier),
                    loc);
    else
        reportSkipOnce(tier);

    return false;
}

} // namespace

bool canTestAvx2(std::source_location loc)
{
    static auto tier =
        Tier {"AVX2", "ESIMD_REQUIRE_AVX2", avx2CompiledIn, cpu::hasAvx2Fma()};
    return canTest(tier, loc);
}

bool canTestAvx512(std::source_location loc)
{
    static auto tier =
        Tier {"AVX-512", "ESIMD_REQUIRE_AVX512", avx512CompiledIn, cpu::hasAvx512()};
    return canTest(tier, loc);
}

} // namespace esimd::tests
