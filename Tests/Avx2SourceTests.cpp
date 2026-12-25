#include "Avx2Source.h"
#include "IsaTiers.h"

#include <NanoTest/NanoTest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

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

bool floorMatchesStdFloor(float x)
{
    return esimd::tests::floorToIntAvx2(x) == static_cast<int>(std::floor(x));
}

bool floorFitsInt(float x)
{
    return x >= -0x1p31f && x < 0x1p31f;
}

auto tAvx2FloorMatchesStdFloor = test("ESIMD/avx2FloorMatchesStdFloor") = []
{
    if (!esimd::tests::canTestAvx2())
        return;

    using Limits = std::numeric_limits<float>;

    for (auto magnitude:
         {0.f, Limits::denorm_min(), Limits::min(), 1e-20f, 0x1.fffffep-2f, 0.5f})
    {
        check(floorMatchesStdFloor(magnitude));
        check(floorMatchesStdFloor(-magnitude));
    }

    for (auto integer = -1024; integer <= 1024; ++integer)
    {
        const auto x = static_cast<float>(integer);
        check(floorMatchesStdFloor(x));
        check(floorMatchesStdFloor(std::nextafter(x, -Limits::infinity())));
        check(floorMatchesStdFloor(std::nextafter(x, Limits::infinity())));
    }

    // Around the last floats with a fraction, and the ends of the int range.
    for (auto x: {0x1p22f, 0x1p23f, 0x1p24f, 0x1.fffffep30f})
    {
        check(floorMatchesStdFloor(x));
        check(floorMatchesStdFloor(-x));
        check(floorMatchesStdFloor(std::nextafter(x, 0.f)));
        check(floorMatchesStdFloor(std::nextafter(-x, 0.f)));
    }
    check(floorMatchesStdFloor(-0x1p31f));

    auto bits = std::uint32_t {0x9E3779B9u};
    auto mismatches = 0;
    auto compared = 0;
    for (auto i = 0; i < 1'000'000; ++i)
    {
        bits = bits * 1664525u + 1013904223u;
        const auto x = std::bit_cast<float>(bits);
        if (floorFitsInt(x))
        {
            ++compared;
            mismatches += floorMatchesStdFloor(x) ? 0 : 1;
        }
    }
    check(compared > 500'000);
    check(mismatches == 0);
};

} // namespace
