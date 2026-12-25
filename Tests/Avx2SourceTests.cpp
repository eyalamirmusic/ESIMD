#include "Avx2Source.h"
#include "IsaTiers.h"

#include <NanoTest/NanoTest.h>

#include <array>

using namespace nano;

namespace
{

auto tConsumerAvx2SourceRuns = test("ESIMD/consumerAvx2SourceRuns") = []
{
    if (!esimd::tests::canTestAvx2())
        return;

    // (1 + e)(1 - e) - 1 is -e^2 when fused; a rounded product gives 0.
    constexpr auto e = 1.0f / (1 << 13);

    auto a = std::array<float, 8> {};
    auto b = std::array<float, 8> {};
    auto c = std::array<float, 8> {};
    auto out = std::array<float, 8> {};

    for (auto lane = 0; lane < 8; ++lane)
    {
        const auto scale = static_cast<float>(1 << lane);
        a[lane] = scale * (1.0f + e);
        b[lane] = 1.0f - e;
        c[lane] = -scale;
    }

    esimd::tests::fusedMultiplyAddEight(a.data(), b.data(), c.data(), out.data());

    for (auto lane = 0; lane < 8; ++lane)
        check(out[lane] == static_cast<float>(1 << lane) * -e * e);
};

} // namespace
