#pragma once

#include <source_location>

namespace esimd::tests
{

// True when the tier is compiled in and this CPU runs it. When it is not, the
// first call prints why its tests are skipped, and with ESIMD_REQUIRE_AVX2=1 or
// ESIMD_REQUIRE_AVX512=1 in the environment every call fails the current test.
bool canTestAvx2(std::source_location loc = std::source_location::current());
bool canTestAvx512(std::source_location loc = std::source_location::current());

} // namespace esimd::tests
