#include "GuardedFloats.h"
#include "LaneOperations.h"

#include <ESIMD/KernelTiers.h>
#include <ESIMD/Vector.h>

#include <NanoTest/NanoTest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace nano;
using esimd::tests::LaneKernels;
using esimd::tests::LaneOperation;
using esimd::tests::MaskSummary;
using esimd::tests::MemoryOperations;
using esimd::tests::SharedIntegerOperations;
using esimd::tests::UniformShift;

namespace
{

using Bits = std::vector<std::uint32_t>;

// Any vector width up to this divides the length of every buffer below.
constexpr auto widestVector = 16;

std::uint32_t bitsOf(std::uint32_t x)
{
    return x;
}

std::uint32_t bitsOf(std::int32_t x)
{
    return static_cast<std::uint32_t>(x);
}

std::uint32_t bitsOf(float x)
{
    return std::bit_cast<std::uint32_t>(x);
}

std::uint32_t bitsOf(bool x)
{
    return x ? 1u : 0u;
}

const Bits& integerValues()
{
    static const auto values = Bits {0u,
                                     1u,
                                     2u,
                                     3u,
                                     31u,
                                     32u,
                                     33u,
                                     0xFFFFu,
                                     0x10000u,
                                     0x12345678u,
                                     0x7FFFFFFEu,
                                     0x7FFFFFFFu,
                                     0x80000000u,
                                     0x80000001u,
                                     0xDEADBEEFu,
                                     0xFFFFFFFFu};
    return values;
}

const Bits& floatValues()
{
    using Limits = std::numeric_limits<float>;
    static const auto values = Bits {bitsOf(0.f),
                                     bitsOf(-0.f),
                                     bitsOf(1.f),
                                     bitsOf(-1.f),
                                     bitsOf(3.f),
                                     bitsOf(-7.5f),
                                     bitsOf(0.1f),
                                     bitsOf(Limits::min()),
                                     bitsOf(Limits::denorm_min()),
                                     bitsOf(-Limits::denorm_min()),
                                     bitsOf(Limits::max()),
                                     bitsOf(Limits::lowest()),
                                     bitsOf(Limits::infinity()),
                                     bitsOf(-Limits::infinity()),
                                     bitsOf(Limits::quiet_NaN()),
                                     0xFFC12345u};
    return values;
}

struct Pairs
{
    Bits a;
    Bits b;
};

// Every pair of the values, in an order that gives neighbouring lanes different
// values on both sides.
Pairs everyPair(const Bits& values)
{
    const auto count = values.size();
    auto pairs = Pairs {};
    for (std::size_t distance = 0; distance < count; ++distance)
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            pairs.a.push_back(values[i]);
            pairs.b.push_back(values[(i + distance) % count]);
        }
    }
    return pairs;
}

bool isNaN(std::uint32_t bits)
{
    return std::isnan(std::bit_cast<float>(bits));
}

struct SameBits
{
    bool operator()(std::uint32_t a, std::uint32_t b) const { return a == b; }
};

// Which NaN an invalid operation gives is up to the CPU.
struct SameBitsOrBothNaN
{
    bool operator()(std::uint32_t a, std::uint32_t b) const
    {
        return a == b || (isNaN(a) && isNaN(b));
    }
};

template <typename Lane, typename Expected, typename Same = SameBits>
void checkOperation(const std::string& name,
                    LaneOperation operation,
                    const Pairs& pairs,
                    Expected expected,
                    Same same = {})
{
    const auto count = static_cast<int>(pairs.a.size());
    check(count % widestVector == 0);

    auto out = Bits(pairs.a.size());
    operation(pairs.a.data(), pairs.b.data(), out.data(), count);

    for (std::size_t i = 0; i < out.size(); ++i)
    {
        const auto wanted = bitsOf(expected(std::bit_cast<Lane>(pairs.a[i]),
                                            std::bit_cast<Lane>(pairs.b[i])));
        check(same(out[i], wanted),
              name + " of " + std::to_string(pairs.a[i]) + " and "
                  + std::to_string(pairs.b[i]) + " gave " + std::to_string(out[i])
                  + ", not " + std::to_string(wanted));
    }
}

template <typename Lane, typename Expected>
void checkUniformShift(const std::string& name,
                       UniformShift shift,
                       Expected expected)
{
    const auto& in = integerValues();
    for (auto amount: {0, 1, 7, 16, 31, 32, 33, 63, 64, -1})
    {
        auto out = Bits(in.size());
        shift(in.data(), amount, out.data(), static_cast<int>(in.size()));

        for (std::size_t i = 0; i < out.size(); ++i)
            check(out[i]
                      == bitsOf(expected(std::bit_cast<Lane>(in[i]), amount & 31)),
                  name + " of " + std::to_string(in[i]) + " by "
                      + std::to_string(amount));
    }
}

void checkWrappingAndBitwise(const SharedIntegerOperations& operations)
{
    using Lane = std::uint32_t;
    const auto pairs = everyPair(integerValues());

    const auto add = [](Lane a, Lane b) { return a + b; };
    const auto multiply = [](Lane a, Lane b) { return a * b; };
    checkOperation<Lane>("+", operations.add, pairs, add);
    checkOperation<Lane>("+=", operations.addInPlace, pairs, add);
    checkOperation<Lane>("*", operations.multiply, pairs, multiply);
    checkOperation<Lane>("*=", operations.multiplyInPlace, pairs, multiply);
    checkOperation<Lane>(
        "-", operations.subtract, pairs, [](Lane a, Lane b) { return a - b; });
    checkOperation<Lane>(
        "&", operations.bitAnd, pairs, [](Lane a, Lane b) { return a & b; });
    checkOperation<Lane>(
        "|", operations.bitOr, pairs, [](Lane a, Lane b) { return a | b; });
    checkOperation<Lane>(
        "^", operations.bitXor, pairs, [](Lane a, Lane b) { return a ^ b; });
    checkOperation<Lane>(
        "~", operations.bitNot, pairs, [](Lane a, Lane) { return ~a; });
    checkOperation<Lane>("select",
                         operations.selectWhereOdd,
                         pairs,
                         [](Lane a, Lane b) { return a % 2 == 1 ? a : b; });
}

template <typename Lane>
void checkShifts(const SharedIntegerOperations& operations)
{
    const auto left = [](Lane a, auto amount) { return a << (amount & 31); };
    const auto right = [](Lane a, auto amount) { return a >> (amount & 31); };

    const auto pairs = everyPair(integerValues());
    checkOperation<Lane>("<<", operations.shiftLeft, pairs, left);
    checkOperation<Lane>(">>", operations.shiftRight, pairs, right);
    checkUniformShift<Lane>("uniform <<", operations.shiftAllLeft, left);
    checkUniformShift<Lane>("uniform >>", operations.shiftAllRight, right);
}

template <typename Lane, typename Operations>
void checkComparisons(const Operations& operations, const Pairs& pairs)
{
    checkOperation<Lane>(
        "==", operations.equal, pairs, [](Lane a, Lane b) { return a == b; });
    checkOperation<Lane>(
        "!=", operations.notEqual, pairs, [](Lane a, Lane b) { return a != b; });
    checkOperation<Lane>(
        "<", operations.less, pairs, [](Lane a, Lane b) { return a < b; });
    checkOperation<Lane>(
        "<=", operations.lessEqual, pairs, [](Lane a, Lane b) { return a <= b; });
    checkOperation<Lane>(
        ">", operations.greater, pairs, [](Lane a, Lane b) { return a > b; });
    checkOperation<Lane>(
        ">=", operations.greaterEqual, pairs, [](Lane a, Lane b) { return a >= b; });
}

void checkFillingLanes(const SharedIntegerOperations& operations, int lanes)
{
    for (auto value: integerValues())
    {
        auto indices = Bits(lanes);
        auto copies = Bits(lanes);
        operations.laneIndices(value, indices.data());
        operations.broadcast(value, copies.data());

        for (auto i = 0; i < lanes; ++i)
        {
            check(indices[i] == value + static_cast<std::uint32_t>(i));
            check(copies[i] == value);
        }
    }
}

void checkPartial(const SharedIntegerOperations& operations, int lanes)
{
    constexpr auto untouched = 0xABCDu;
    const auto& in = integerValues();

    for (auto count = 0; count <= lanes + 1; ++count)
    {
        auto loaded = Bits(lanes, untouched);
        auto stored = Bits(lanes + 1, untouched);
        operations.partial(in.data(), loaded.data(), stored.data(), count);

        for (auto i = 0; i < lanes; ++i)
        {
            check(loaded[i] == (i < count ? in[i] : 0u));
            check(stored[i] == (i < count ? in[i] : untouched));
        }
        check(stored[lanes] == untouched);
    }
}

template <typename Lane>
void checkIntegers(const SharedIntegerOperations& operations, int lanes)
{
    const auto pairs = everyPair(integerValues());

    checkWrappingAndBitwise(operations);
    checkShifts<Lane>(operations);
    checkComparisons<Lane>(operations, pairs);
    checkOperation<Lane>(
        "min", operations.min, pairs, [](Lane a, Lane b) { return std::min(a, b); });
    checkOperation<Lane>(
        "max", operations.max, pairs, [](Lane a, Lane b) { return std::max(a, b); });
    checkFillingLanes(operations, lanes);
    checkPartial(operations, lanes);
}

MaskSummary expectedSummary(std::uint32_t bits, int lanes)
{
    const auto full = (1u << lanes) - 1u;
    return {bits, bits != 0, bits == full, bits == 0};
}

auto tSignedLanes = test("ESIMD/signedLanesMatchScalar") = []
{
    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        checkIntegers<std::int32_t>(kernels.signedLanes, kernels.lanes);
        checkOperation<std::uint32_t>("negate",
                                      kernels.negateSigned,
                                      everyPair(integerValues()),
                                      [](std::uint32_t a, std::uint32_t)
                                      { return 0u - a; });
    }
};

auto tUnsignedLanes = test("ESIMD/unsignedLanesMatchScalar") = []
{
    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
        checkIntegers<std::uint32_t>(kernels.unsignedLanes, kernels.lanes);
};

auto tFloatLanes = test("ESIMD/floatLanesMatchScalar") = []
{
    const auto pairs = everyPair(floatValues());

    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        const auto& floats = kernels.floats;
        checkComparisons<float>(floats, pairs);
        checkOperation<float>(
            "/",
            floats.divide,
            pairs,
            [](float a, float b) { return a / b; },
            SameBitsOrBothNaN {});
    }
};

auto tFloatBits = test("ESIMD/floatLanesKeepTheirBits") = []
{
    using Lane = std::uint32_t;
    const auto pairs = everyPair(floatValues());

    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        const auto& floats = kernels.floats;
        checkOperation<Lane>("negate",
                             floats.negate,
                             pairs,
                             [](Lane a, Lane) { return a ^ 0x80000000u; });
        checkOperation<Lane>(
            "abs", floats.abs, pairs, [](Lane a, Lane) { return a & 0x7FFFFFFFu; });
        checkOperation<Lane>("select",
                             floats.selectWhereOdd,
                             pairs,
                             [](Lane a, Lane b) { return a % 2 == 1 ? a : b; });
        checkOperation<Lane>("bit cast",
                             floats.bitsThroughSigned,
                             pairs,
                             [](Lane a, Lane) { return a; });
    }
};

auto tMaskLogic = test("ESIMD/maskLogicMatchesScalar") = []
{
    using Lane = std::uint32_t;
    const auto pairs = everyPair(integerValues());
    const auto isOdd = [](Lane a) { return a % 2 == 1; };

    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        const auto& masks = kernels.masks;
        checkOperation<Lane>("both",
                             masks.both,
                             pairs,
                             [&](Lane a, Lane b) { return isOdd(a) && isOdd(b); });
        checkOperation<Lane>("either",
                             masks.either,
                             pairs,
                             [&](Lane a, Lane b) { return isOdd(a) || isOdd(b); });
        checkOperation<Lane>("inverse",
                             masks.inverse,
                             pairs,
                             [&](Lane a, Lane) { return !isOdd(a); });
        checkOperation<Lane>("andNot",
                             masks.firstWithoutSecond,
                             pairs,
                             [&](Lane a, Lane b) { return isOdd(a) && !isOdd(b); });
        checkOperation<Lane>("exactlyOne",
                             masks.exactlyOne,
                             pairs,
                             [&](Lane a, Lane b) { return isOdd(a) != isOdd(b); });
        checkOperation<Lane>("equal",
                             masks.equal,
                             pairs,
                             [&](Lane a, Lane b) { return isOdd(a) == isOdd(b); });
        checkOperation<Lane>("notEqual",
                             masks.notEqual,
                             pairs,
                             [&](Lane a, Lane b) { return isOdd(a) != isOdd(b); });
        checkOperation<Lane>("select",
                             masks.selectWhereFirst,
                             pairs,
                             [&](Lane a, Lane b)
                             { return isOdd(a) ? isOdd(b) : isOdd(a >> 1); });
    }
};

auto tMaskSummaries = test("ESIMD/maskSummariesCoverEveryPattern") = []
{
    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        const auto lanes = kernels.lanes;
        auto mismatches = 0;
        for (auto pattern = 0u; pattern < (1u << lanes); ++pattern)
        {
            auto in = Bits(lanes);
            for (auto i = 0; i < lanes; ++i)
                in[i] = (pattern >> i) & 1u;

            if (kernels.masks.summarize(in.data())
                != expectedSummary(pattern, lanes))
                ++mismatches;
        }
        check(mismatches == 0);
    }
};

auto tMaskFirstLanes = test("ESIMD/maskFirstLanesClampsTheCount") = []
{
    constexpr auto most = std::numeric_limits<int>::max();
    constexpr auto least = std::numeric_limits<int>::min();

    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        const auto lanes = kernels.lanes;
        const auto checkCount = [&](int count)
        {
            const auto bits = (1u << std::clamp(count, 0, lanes)) - 1u;
            check(kernels.masks.firstLanes(count) == expectedSummary(bits, lanes));
        };

        for (auto count = -1; count <= lanes + 1; ++count)
            checkCount(count);

        checkCount(least);
        checkCount(most);
    }
};

const Bits& randomValues()
{
    static const auto values = []
    {
        auto random = std::mt19937 {1234};
        auto result = Bits(1u << 20);
        for (auto& value: result)
            value = static_cast<std::uint32_t>(random());
        return result;
    }();
    return values;
}

// Each edge value paired with every other, then the random values with each other.
Pairs sweepOf(Bits edges)
{
    edges.resize((edges.size() + 3) / 4 * 4);
    auto pairs = everyPair(edges);

    const auto& random = randomValues();
    pairs.a.insert(pairs.a.end(), random.begin(), random.end());
    pairs.b.insert(pairs.b.end(), random.rbegin(), random.rend());
    return pairs;
}

const Pairs& floatSweep()
{
    static const auto pairs = []
    {
        auto edges = floatValues();
        const auto add = [&edges](float x)
        {
            for (auto value: {std::nextafter(x, 0.f), x, std::nextafter(x, 2.f * x)})
            {
                edges.push_back(bitsOf(value));
                edges.push_back(bitsOf(-value));
            }
        };

        for (auto halves = 1; halves < 16; ++halves)
            add(static_cast<float>(halves) / 2.f);
        for (auto exponent: {15, 16, 21, 22, 23, 24, 30, 31, 32, 33, 63, 64})
            add(std::ldexp(1.f, exponent));
        for (auto x: {2097152.25f, 2097152.5f, 4194304.5f, 4194305.5f, 8388606.5f})
            add(x);

        edges.insert(edges.end(), {0x7F800001u, 0xFF800001u, 0x7FFFFFFFu});
        return sweepOf(edges);
    }();
    return pairs;
}

// Integers around the points halfway between two floats, at every magnitude.
const Pairs& integerSweep()
{
    static const auto pairs = []
    {
        auto edges = integerValues();
        for (auto exponent = 24; exponent < 32; ++exponent)
        {
            const auto spacing = 1u << (exponent - 23);
            for (auto start: {1u << exponent, (1u << exponent) + spacing})
            {
                const auto halfway = start + spacing / 2;
                for (auto value: {halfway - 1, halfway, halfway + 1})
                {
                    edges.push_back(value);
                    edges.push_back(0u - value);
                }
            }
        }
        return sweepOf(edges);
    }();
    return pairs;
}

template <typename Lane, typename Expected, typename Same = SameBits>
void checkSweep(const std::string& name,
                LaneOperation operation,
                const Pairs& pairs,
                Expected expected,
                Same same = {})
{
    const auto count = static_cast<int>(pairs.a.size());
    check(count % widestVector == 0);

    auto out = Bits(pairs.a.size());
    operation(pairs.a.data(), pairs.b.data(), out.data(), count);

    auto mismatches = 0;
    auto first = std::string {};
    for (std::size_t i = 0; i < out.size(); ++i)
    {
        const auto wanted = bitsOf(expected(std::bit_cast<Lane>(pairs.a[i]),
                                            std::bit_cast<Lane>(pairs.b[i])));
        if (!same(out[i], wanted) && mismatches++ == 0)
            first = std::to_string(pairs.a[i]) + " and " + std::to_string(pairs.b[i])
                    + " gave " + std::to_string(out[i]) + ", not "
                    + std::to_string(wanted);
    }
    check(mismatches == 0,
          name + ": " + std::to_string(mismatches) + " wrong, first of " + first);
}

// A double holds every float and 32-bit integer, so clamping one first keeps the
// conversion defined.
template <typename Integer>
Integer saturated(float x)
{
    using Limits = std::numeric_limits<Integer>;
    if (std::isnan(x))
        return 0;
    return static_cast<Integer>(std::clamp(static_cast<double>(x),
                                           static_cast<double>(Limits::min()),
                                           static_cast<double>(Limits::max())));
}

template <typename Integer>
float nearestFloat(Integer x)
{
    return static_cast<float>(static_cast<double>(x));
}

float smallerNumber(float a, float b)
{
    if (std::isnan(b))
        return a;
    if (std::isnan(a))
        return b;
    if (a == b)
        return std::signbit(a) ? a : b;
    return a < b ? a : b;
}

float largerNumber(float a, float b)
{
    if (std::isnan(b))
        return a;
    if (std::isnan(a))
        return b;
    if (a == b)
        return std::signbit(a) ? b : a;
    return a > b ? a : b;
}

#if defined(ESIMD_VECTOR_NEON)
constexpr auto signallingNaNGivesNaN = true;
#else
constexpr auto signallingNaNGivesNaN = false;
#endif

constexpr auto quietBit = 0x00400000u;

bool isSignallingNaN(float x)
{
    return std::isnan(x) && (bitsOf(x) & quietBit) == 0;
}

float quieted(float x)
{
    return std::bit_cast<float>(bitsOf(x) | quietBit);
}

template <auto numberOf>
float expectedLimit(float a, float b)
{
    if (signallingNaNGivesNaN && isSignallingNaN(a))
        return quieted(a);
    if (signallingNaNGivesNaN && isSignallingNaN(b))
        return quieted(b);
    return numberOf(a, b);
}

auto tConversions = test("ESIMD/laneConversionsMatchScalar") = []
{
    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        const auto& rounding = kernels.rounding;
        checkSweep<float>("float to signed",
                          rounding.floatToSigned,
                          floatSweep(),
                          [](float a, float) { return saturated<std::int32_t>(a); });
        checkSweep<float>("float to unsigned",
                          rounding.floatToUnsigned,
                          floatSweep(),
                          [](float a, float)
                          { return saturated<std::uint32_t>(a); });
        checkSweep<std::int32_t>("signed to float",
                                 rounding.signedToFloat,
                                 integerSweep(),
                                 [](std::int32_t a, std::int32_t)
                                 { return nearestFloat(a); });
        checkSweep<std::uint32_t>("unsigned to float",
                                  rounding.unsignedToFloat,
                                  integerSweep(),
                                  [](std::uint32_t a, std::uint32_t)
                                  { return nearestFloat(a); });
    }
};

auto tRounding = test("ESIMD/laneRoundingMatchesScalar") = []
{
    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        const auto checkRounding =
            [&](const std::string& name, LaneOperation operation, auto expected)
        {
            checkSweep<float>(
                name, operation, floatSweep(), expected, SameBitsOrBothNaN {});
        };

        const auto& rounding = kernels.rounding;
        checkRounding(
            "floor", rounding.floor, [](float a, float) { return std::floor(a); });
        checkRounding(
            "ceil", rounding.ceil, [](float a, float) { return std::ceil(a); });
        checkRounding(
            "trunc", rounding.trunc, [](float a, float) { return std::trunc(a); });
        checkRounding("roundEven",
                      rounding.roundEven,
                      [](float a, float) { return std::nearbyint(a); });
    }
};

auto tNumberMinMax = test("ESIMD/fminAndFmaxIgnoreNaN") = []
{
    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        checkSweep<float>(
            "fmin", kernels.fmin, floatSweep(), expectedLimit<smallerNumber>);
        checkSweep<float>(
            "fmax", kernels.fmax, floatSweep(), expectedLimit<largerNumber>);
    }
};

// A page of lanes with an inaccessible page on either side.
template <typename Lane>
struct GuardedLanes
{
    GuardedLanes()
    {
        for (auto i = 0; i < size(); ++i)
            data()[i] = original(i);
    }

    static Lane original(int i) { return static_cast<Lane>(i + 1); }

    Lane* data() const { return reinterpret_cast<Lane*>(memory.data()); }
    int size() const { return memory.size(); }

    esimd::tests::GuardedFloats memory;
};

template <typename Lane>
std::vector<Lane> newLanes(int count)
{
    auto result = std::vector<Lane>(count);
    for (auto i = 0; i < count; ++i)
        result[i] = static_cast<Lane>(-1000 - i);
    return result;
}

bool isActive(std::uint32_t activeLanes, int lane)
{
    return ((activeLanes >> lane) & 1u) != 0;
}

template <typename Lane>
void checkGather(const MemoryOperations<Lane>& operations, int lanes)
{
    const auto memory = GuardedLanes<Lane> {};
    const auto size = static_cast<std::uint32_t>(memory.size());
    auto indices = Bits(lanes);
    auto out = std::vector<Lane>(lanes);

    auto mismatches = 0;
    for (std::size_t start = 0; start < 4096; ++start)
    {
        for (auto i = 0; i < lanes; ++i)
            indices[i] = randomValues()[start * lanes + i] % size;
        indices[start % lanes] = start % 2 == 0 ? 0 : size - 1;

        operations.gather(memory.data(), indices.data(), out.data());
        for (auto i = 0; i < lanes; ++i)
            mismatches += out[i] != memory.data()[indices[i]];
    }
    check(mismatches == 0);
}

template <typename Lane>
void checkMaskedGather(const MemoryOperations<Lane>& operations, int lanes)
{
    const auto memory = GuardedLanes<Lane> {};
    const auto size = static_cast<std::uint32_t>(memory.size());
    auto indices = Bits(lanes);
    auto out = std::vector<Lane>(lanes);

    auto mismatches = 0;
    for (auto active = 0u; active < (1u << lanes); ++active)
    {
        for (auto i = 0; i < lanes; ++i)
            indices[i] = isActive(active, i) ? size - 1 - i : size + i;

        operations.gatherMasked(memory.data(), indices.data(), active, out.data());
        for (auto i = 0; i < lanes; ++i)
            mismatches +=
                out[i]
                != (isActive(active, i) ? memory.data()[indices[i]] : Lane {});
    }
    check(mismatches == 0);
}

// The lanes before the first active one, or after the last, are on a page that
// cannot be accessed.
template <typename Lane>
void checkMaskedStore(const MemoryOperations<Lane>& operations, int lanes)
{
    const auto memory = GuardedLanes<Lane> {};
    const auto in = newLanes<Lane>(lanes);

    auto mismatches = 0;
    const auto checkStore = [&](int offset, std::uint32_t active)
    {
        operations.storeMasked(memory.data() + offset, in.data(), active);
        for (auto i = 0; i < lanes; ++i)
        {
            const auto position = offset + i;
            if (position < 0 || position >= memory.size())
                continue;

            auto& stored = memory.data()[position];
            const auto original = memory.original(position);
            mismatches += stored != (isActive(active, i) ? in[i] : original);
            stored = original;
        }
    };

    for (auto active = 1u; active < (1u << lanes); ++active)
    {
        checkStore(-std::countr_zero(active), active);
        checkStore(memory.size() - std::bit_width(active), active);
    }

    checkStore(-lanes, 0);
    checkStore(memory.size(), 0);
    check(mismatches == 0);
}

template <typename Lane>
void checkScatter(const MemoryOperations<Lane>& operations, int lanes)
{
    const auto memory = GuardedLanes<Lane> {};
    const auto in = newLanes<Lane>(lanes);
    const auto slots = lanes / 2 + 1;
    const auto unreadable = static_cast<std::uint32_t>(memory.size());

    auto mismatches = 0;
    auto indices = Bits(lanes);
    for (auto active = 0u; active < (1u << lanes); ++active)
    {
        auto expected = std::vector<Lane>(memory.data(), memory.data() + slots);
        for (auto i = 0; i < lanes; ++i)
        {
            indices[i] = unreadable + i;
            if (isActive(active, i))
            {
                indices[i] = randomValues()[active * 7 + i] % slots;
                expected[indices[i]] = in[i];
            }
        }

        operations.scatter(memory.data(), indices.data(), in.data(), active);
        for (auto i = 0; i < slots; ++i)
        {
            mismatches += memory.data()[i] != expected[i];
            memory.data()[i] = memory.original(i);
        }
    }
    check(mismatches == 0);
}

// The first of these lanes, 2^31 or almost 2^32 lanes past the base. The base is
// outside the array, so that no array has to be that large.
template <typename Lane>
void checkLargeIndices(const MemoryOperations<Lane>& operations,
                       int lanes,
                       std::uint32_t firstIndex)
{
    auto lanesInMemory = newLanes<Lane>(lanes);
    const auto address = reinterpret_cast<std::uintptr_t>(lanesInMemory.data());
    auto* base = reinterpret_cast<Lane*>(
        address - static_cast<std::uintptr_t>(firstIndex) * sizeof(Lane));

    auto indices = Bits(lanes);
    for (auto i = 0; i < lanes; ++i)
        indices[i] = firstIndex + static_cast<std::uint32_t>(lanes - 1 - i);

    const auto full = (1u << lanes) - 1u;
    auto gathered = std::vector<Lane>(lanes);
    auto maskGathered = std::vector<Lane>(lanes);
    operations.gather(base, indices.data(), gathered.data());
    operations.gatherMasked(base, indices.data(), full, maskGathered.data());

    const auto reversed =
        std::vector<Lane>(lanesInMemory.rbegin(), lanesInMemory.rend());
    check(gathered == reversed);
    check(maskGathered == reversed);

    operations.scatter(base, indices.data(), lanesInMemory.data(), 1u);
    check(lanesInMemory.back() == lanesInMemory.front());
}

template <typename Lane>
void checkMemory(const MemoryOperations<Lane>& operations, int lanes)
{
    checkGather(operations, lanes);
    checkMaskedGather(operations, lanes);
    checkMaskedStore(operations, lanes);
    checkScatter(operations, lanes);

    if constexpr (sizeof(void*) == 8)
    {
        const auto count = static_cast<std::uint32_t>(lanes);
        checkLargeIndices(operations, lanes, 0x80000000u - count / 2);
        checkLargeIndices(operations, lanes, 0x80000000u);
        checkLargeIndices(operations, lanes, 0u - count);
    }
}

auto tLaneMemory = test("ESIMD/gatherScatterAndMaskedStoreMatchScalar") = []
{
    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        checkMemory(kernels.floatMemory, kernels.lanes);
        checkMemory(kernels.signedMemory, kernels.lanes);
        checkMemory(kernels.unsignedMemory, kernels.lanes);
    }
};

Bits divisorsToTest()
{
    auto divisors = Bits {0u, 5u, 6u, 7u, 9u, 10u, 11u, 25u, 100u, 641u, 1000u};
    for (auto exponent = 0; exponent < 32; ++exponent)
        for (auto offset: {0xFFFFFFFFu, 0u, 1u})
            divisors.push_back((1u << exponent) + offset);

    divisors.insert(divisors.end(), {0xFFFFFFFEu, 0xFFFFFFFFu});

    // Shifted, for divisors of every size.
    for (std::size_t i = 0; i < 4096; ++i)
        divisors.push_back(randomValues()[i] >> (i % 32));
    return divisors;
}

// Values on both sides of multiples of the divisor, where a quotient that is off by
// one shows.
Bits dividendsFor(std::uint32_t divisor, std::size_t seed)
{
    auto dividends = integerValues();
    for (std::size_t i = 0; i < 80; ++i)
    {
        const auto value = i == 0 ? 0xFFFFFFFFu : randomValues()[seed + i];
        const auto multiple = divisor == 0 ? value : value - value % divisor;
        for (auto dividend: {value, multiple - 1, multiple})
            dividends.push_back(dividend);
    }
    return dividends;
}

auto tUniformDivisor = test("ESIMD/uniformDivisorMatchesScalar") = []
{
    for (const auto& kernels: esimd::runnableKernels<LaneKernels>())
    {
        auto seed = std::size_t {0};
        for (auto divisor: divisorsToTest())
        {
            const auto in = dividendsFor(divisor, seed);
            seed += 80;
            check(in.size() % widestVector == 0);

            auto quotients = Bits(in.size());
            auto remainders = Bits(in.size());
            kernels.divideByUniform(in.data(),
                                    divisor,
                                    quotients.data(),
                                    remainders.data(),
                                    static_cast<int>(in.size()));

            auto mismatches = 0;
            for (std::size_t i = 0; i < in.size(); ++i)
            {
                mismatches += quotients[i] != (divisor == 0 ? 0 : in[i] / divisor);
                mismatches += remainders[i] != (divisor == 0 ? 0 : in[i] % divisor);
            }
            check(mismatches == 0, "divided by " + std::to_string(divisor));
        }
    }
};

} // namespace
