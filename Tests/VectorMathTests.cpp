#include "VectorMath.h"

#include <ESIMD/ESIMD.h>
#include <ESIMD/KernelTiers.h>

#include <NanoTest/NanoTest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <math.h>
#include <random>
#include <string>
#include <vector>

using namespace nano;
using esimd::tests::VectorMath;

namespace
{

using Floats = std::vector<float>;
using ArrayFunction = void (*)(const float*, float*, int);
using ArrayPairFunction = void (*)(const float*, const float*, float*, int);

// Any vector width up to this divides the length of every buffer below.
constexpr auto widestVector = std::size_t {16};

std::uint32_t bitsOf(float x)
{
    return std::bit_cast<std::uint32_t>(x);
}

bool sameResult(float a, float b)
{
    return bitsOf(a) == bitsOf(b) || (std::isnan(a) && std::isnan(b));
}

const Floats& edgeValues()
{
    using Limits = std::numeric_limits<float>;
    static const auto values = []
    {
        auto result = Floats {};
        for (const auto x: {0.f,
                            Limits::denorm_min(),
                            0x1.fffffcp-127f,
                            Limits::min(),
                            0x1p-30f,
                            0.1f,
                            0.5f,
                            0.625f,
                            0.70710678f,
                            0x1.fffffep-1f,
                            1.f,
                            0x1.000002p+0f,
                            1.5707964f,
                            2.f,
                            3.f,
                            3.1415927f,
                            10.f,
                            38.f,
                            0x1.62e42ep+6f,
                            0x1.62e430p+6f,
                            103.f,
                            126.f,
                            128.f,
                            150.f,
                            102900.f,
                            0x1p22f,
                            0x1.000002p+22f,
                            0x1.fffffep+23f,
                            0x1p24f,
                            1e20f,
                            Limits::max(),
                            Limits::infinity(),
                            Limits::quiet_NaN(),
                            std::bit_cast<float>(0x7F800001u),
                            std::bit_cast<float>(0x7FC12345u)})
        {
            result.push_back(x);
            result.push_back(-x);
        }
        return result;
    }();
    return values;
}

void padToWholeVectors(Floats& values)
{
    while (values.size() % widestVector != 0)
        values.push_back(1.f);
}

// The edge values, then bit patterns an odd stride apart: floats of every sign and
// exponent, with mantissas that differ from one to the next.
const Floats& sweep()
{
    static const auto values = []
    {
        constexpr auto stride = std::uint64_t {4099};
        auto result = edgeValues();
        for (auto bits = std::uint64_t {0}; bits <= 0xFFFFFFFFu; bits += stride)
            result.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(bits)));

        padToWholeVectors(result);
        return result;
    }();
    return values;
}

struct FloatPairs
{
    void add(float a, float b)
    {
        first.push_back(a);
        second.push_back(b);
    }

    Floats first;
    Floats second;
};

// Every pair of the edge values, random bit patterns, and random pairs of a moderate
// size, whose power is mostly neither 0 nor infinity.
const FloatPairs& pairSweep()
{
    static const auto values = []
    {
        constexpr auto randomPairs = 500'000;
        auto result = FloatPairs {};
        for (const auto a: edgeValues())
            for (const auto b: edgeValues())
                result.add(a, b);

        auto random = std::mt19937 {20260412u};
        const auto anyFloat = [&]
        { return std::bit_cast<float>(static_cast<std::uint32_t>(random())); };
        const auto moderate = [&](float largest)
        {
            const auto unit = static_cast<float>(random()) * 0x1p-32f;
            return (unit * 2.f - 1.f) * largest;
        };

        for (auto i = 0; i < randomPairs; ++i)
        {
            const auto a = anyFloat();
            result.add(a, anyFloat());
            const auto b = moderate(50.f);
            result.add(b, moderate(20.f));
        }

        padToWholeVectors(result.first);
        padToWholeVectors(result.second);
        return result;
    }();
    return values;
}

std::string hexadecimal(float x)
{
    constexpr auto digits = "0123456789abcdef";
    auto text = std::string {"0x"};
    for (auto shift = 28; shift >= 0; shift -= 4)
        text += digits[(bitsOf(x) >> shift) & 0xF];
    return text;
}

template <typename InputsText>
void checkSameResults(const std::string& name,
                      const Floats& results,
                      const Floats& expected,
                      InputsText inputsText)
{
    auto mismatches = 0;
    auto firstMismatch = std::string {};
    for (std::size_t i = 0; i < results.size(); ++i)
    {
        if (sameResult(results[i], expected[i]))
            continue;

        if (mismatches++ == 0)
            firstMismatch = name + " of " + inputsText(i) + " gave "
                            + hexadecimal(results[i]) + ", not "
                            + hexadecimal(expected[i]);
    }
    check(mismatches == 0,
          firstMismatch + " (" + std::to_string(mismatches) + " differ)");
}

void checkFunction(const std::string& name,
                   VectorMath::Function VectorMath::* member,
                   ArrayFunction arrayFunction,
                   const Floats& in = sweep())
{
    const auto count = static_cast<int>(in.size());
    auto expected = Floats(in.size());
    arrayFunction(in.data(), expected.data(), count);

    for (const auto& kernels: esimd::runnableKernels<VectorMath>())
    {
        auto results = Floats(in.size());
        (kernels.*member)(in.data(), results.data(), count);
        checkSameResults(name,
                         results,
                         expected,
                         [&](std::size_t i) { return hexadecimal(in[i]); });
    }
}

void checkPairFunction(const std::string& name,
                       VectorMath::PairFunction VectorMath::* member,
                       ArrayPairFunction arrayFunction)
{
    const auto& [a, b] = pairSweep();
    const auto count = static_cast<int>(a.size());
    auto expected = Floats(a.size());
    arrayFunction(a.data(), b.data(), expected.data(), count);

    const auto inputsText = [&first = a, &second = b](std::size_t i)
    { return hexadecimal(first[i]) + " and " + hexadecimal(second[i]); };

    for (const auto& kernels: esimd::runnableKernels<VectorMath>())
    {
        auto results = Floats(a.size());
        (kernels.*member)(a.data(), b.data(), results.data(), count);
        checkSameResults(name, results, expected, inputsText);
    }
}

void roundArray(const float* in, float* out, int count)
{
    for (auto i = 0; i < count; ++i)
        out[i] = ::roundf(in[i]);
}

void roundProductArray(const float* a, const float* b, float* out, int count)
{
    for (auto i = 0; i < count; ++i)
        out[i] = ::roundf(a[i] * b[i]);
}

void addToEveryLane(Floats& values, float x)
{
    values.insert(values.end(), widestVector, x);
}

// Halves and the floats on either side of them, around every power of two that has
// them and a little beyond, where a float is a whole number already.
Floats valuesAroundHalves()
{
    auto result = Floats {};
    const auto addWithNeighbours = [&](float half)
    {
        const auto infinity = std::numeric_limits<float>::infinity();
        for (const auto x:
             {std::nextafter(half, 0.f), half, std::nextafter(half, infinity)})
        {
            addToEveryLane(result, x);
            addToEveryLane(result, -x);
        }
    };

    for (auto whole = 0; whole < 300; ++whole)
        addWithNeighbours(static_cast<float>(whole) + 0.5f);

    for (auto power = 0x1p8f; power <= 0x1p25f; power *= 2.f)
        for (const auto offset: {-1.5f, -0.5f, 0.f, 0.5f, 1.5f})
            addWithNeighbours(power + offset);

    for (const auto x: edgeValues())
        addToEveryLane(result, x);

    return result;
}

struct FloatTriples
{
    std::size_t size() const { return products.first.size(); }

    void add(float a, float b, float c)
    {
        products.add(a, b);
        addends.push_back(c);
    }

    void addInEveryLane(float a, float b, float c)
    {
        for (std::size_t lane = 0; lane < widestVector; ++lane)
            add(a, b, c);
    }

    void padToWholeVectors()
    {
        while (size() % widestVector != 0)
            add(1.f, 1.f, 1.f);
    }

    FloatPairs products;
    Floats addends;
};

// 0x1.001p+0 squared is halfway between two floats, so the smallest addend decides
// how it rounds.
Floats fusedEdgeValues()
{
    using Limits = std::numeric_limits<float>;
    auto result = Floats {};
    for (const auto x: {0.f,
                        Limits::denorm_min(),
                        0x1.fffffcp-127f,
                        Limits::min(),
                        0x1p-100f,
                        0x1p-24f,
                        0.5f,
                        1.f,
                        0x1.000002p+0f,
                        0x1.001p+0f,
                        2.f,
                        0x1.fffffep+63f,
                        0x1p64f,
                        Limits::max(),
                        Limits::infinity(),
                        Limits::quiet_NaN()})
    {
        result.push_back(x);
        result.push_back(-x);
    }
    return result;
}

// Every triple of the edge values, random bit patterns, and sums that nearly cancel,
// whose result is the rounding error of the product.
FloatTriples tripleSweep()
{
    constexpr auto randomTriples = 500'000;
    auto result = FloatTriples {};
    const auto edges = fusedEdgeValues();
    for (const auto a: edges)
        for (const auto b: edges)
            for (const auto c: edges)
                result.addInEveryLane(a, b, c);

    auto random = std::mt19937 {20260413u};
    const auto anyFloat = [&]
    { return std::bit_cast<float>(static_cast<std::uint32_t>(random())); };
    const auto signedUnit = [&]
    { return static_cast<float>(random()) * 0x1p-31f - 1.f; };

    for (auto i = 0; i < randomTriples; ++i)
    {
        const auto a = anyFloat();
        const auto b = anyFloat();
        result.add(a, b, anyFloat());

        const auto x = signedUnit();
        const auto y = signedUnit();
        const auto product = x * y;
        result.add(x, y, -product);
        result.add(x, y, product * signedUnit());
    }

    result.padToWholeVectors();
    return result;
}

} // namespace

auto tVectorMathMatchesArrays = test("ESIMD/vectorMathMatchesArrayFunctions") = []
{
    checkFunction("exp", &VectorMath::exp, &esimd::exp);
    checkFunction("exp2", &VectorMath::exp2, &esimd::exp2);
    checkFunction("log", &VectorMath::log, &esimd::log);
    checkFunction("log2", &VectorMath::log2, &esimd::log2);
    checkFunction("log10", &VectorMath::log10, &esimd::log10);
    checkFunction("tan", &VectorMath::tan, &esimd::tan);
    checkFunction("atan", &VectorMath::atan, &esimd::atan);
    checkFunction("tanh", &VectorMath::tanh, &esimd::tanh);
    checkFunction("fastSin", &VectorMath::fastSin, &esimd::fastSin);
    checkFunction("fastCos", &VectorMath::fastCos, &esimd::fastCos);
};

auto tVectorMathPairsMatchArrays =
    test("ESIMD/vectorMathMatchesArrayPairFunctions") = []
{
    checkPairFunction("pow", &VectorMath::pow, &esimd::pow);
    checkPairFunction("atan2", &VectorMath::atan2, &esimd::atan2);
};

auto tRoundHalfAway = test("ESIMD/roundHalfAwayMatchesRoundf") = []
{
    const auto name = std::string {"roundHalfAway"};
    checkFunction(name, &VectorMath::roundHalfAway, &roundArray);
    checkFunction(
        name, &VectorMath::roundHalfAway, &roundArray, valuesAroundHalves());
    checkPairFunction("roundHalfAway of the product",
                      &VectorMath::roundProductHalfAway,
                      &roundProductArray);
};

auto tFusedMultiplyAdd = test("ESIMD/fusedMultiplyAddMatchesFmaf") = []
{
    const auto in = tripleSweep();
    const auto& a = in.products.first;
    const auto& b = in.products.second;
    const auto& c = in.addends;

    auto expected = Floats(in.size());
    for (std::size_t i = 0; i < in.size(); ++i)
        expected[i] = ::fmaf(a[i], b[i], c[i]);

    const auto inputsText = [&](std::size_t i)
    {
        return hexadecimal(a[i]) + ", " + hexadecimal(b[i]) + " and "
               + hexadecimal(c[i]);
    };

    for (const auto& kernels: esimd::runnableKernels<VectorMath>())
    {
        auto results = Floats(in.size());
        kernels.fusedMultiplyAdd(a.data(),
                                 b.data(),
                                 c.data(),
                                 results.data(),
                                 static_cast<int>(in.size()));
        checkSameResults("fusedMultiplyAdd", results, expected, inputsText);
    }
};
