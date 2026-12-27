#include "LaneOperations.h"

#include <ESIMD/KernelTiers.h>
#include <ESIMD/Vector.h>

namespace esimd::tests
{

// Unnamed so that each compile of this file owns its copy, at its own width.
namespace
{

static_assert(I32::lanes == F32::lanes);
static_assert(U32::lanes == F32::lanes);
static_assert(Mask::lanes == F32::lanes);

template <typename V>
V fromBits(U32 bits);

template <>
U32 fromBits<U32>(U32 bits)
{
    return bits;
}

template <>
I32 fromBits<I32>(U32 bits)
{
    return bits.asSigned();
}

template <>
F32 fromBits<F32>(U32 bits)
{
    return F32::fromBits(bits);
}

U32 toBits(U32 a)
{
    return a;
}

U32 toBits(I32 a)
{
    return a.asUnsigned();
}

U32 toBits(F32 a)
{
    return a.asUnsigned();
}

U32 toBits(Mask a)
{
    return select(a, U32::broadcast(1), U32::zero());
}

template <typename V>
struct LanePointer;

template <>
struct LanePointer<U32>
{
    static const std::uint32_t* from(const std::uint32_t* p) { return p; }
    static std::uint32_t* from(std::uint32_t* p) { return p; }
};

template <>
struct LanePointer<I32>
{
    static const std::int32_t* from(const std::uint32_t* p)
    {
        return reinterpret_cast<const std::int32_t*>(p);
    }

    static std::int32_t* from(std::uint32_t* p)
    {
        return reinterpret_cast<std::int32_t*>(p);
    }
};

template <typename V, typename Operation>
void applyToLanes(const std::uint32_t* a,
                  const std::uint32_t* b,
                  std::uint32_t* out,
                  int count) noexcept
{
    const auto operation = Operation {};
    for (auto i = 0; i < count; i += U32::lanes)
    {
        const auto x = fromBits<V>(U32::load(a + i));
        const auto y = fromBits<V>(U32::load(b + i));
        U32::store(out + i, toBits(operation(x, y)));
    }
}

template <typename V, typename Operation>
LaneOperation binary(Operation) noexcept
{
    return &applyToLanes<V, Operation>;
}

template <typename V, typename Operation>
LaneOperation unary(Operation) noexcept
{
    return binary<V>([](V a, V) { return Operation {}(a); });
}

template <typename V, typename Shift>
void shiftLanes(const std::uint32_t* in,
                int amount,
                std::uint32_t* out,
                int count) noexcept
{
    for (auto i = 0; i < count; i += V::lanes)
    {
        const auto x = V::load(LanePointer<V>::from(in + i));
        V::store(LanePointer<V>::from(out + i), Shift {}(x, amount));
    }
}

template <typename V, typename Shift>
UniformShift uniformShift(Shift) noexcept
{
    return &shiftLanes<V, Shift>;
}

template <typename V>
void laneIndices(std::uint32_t start, std::uint32_t* out) noexcept
{
    U32::store(out, toBits(V::laneIndices(*LanePointer<V>::from(&start))));
}

template <typename V>
void broadcast(std::uint32_t x, std::uint32_t* out) noexcept
{
    U32::store(out, toBits(V::broadcast(*LanePointer<V>::from(&x))));
}

template <typename V>
void partial(const std::uint32_t* in,
             std::uint32_t* loaded,
             std::uint32_t* stored,
             int count) noexcept
{
    const auto lanes = loadPartial(LanePointer<V>::from(in), count);
    V::store(LanePointer<V>::from(loaded), lanes);
    storePartial(LanePointer<V>::from(stored), lanes, count);
}

template <typename V>
Mask isOdd(V a)
{
    const auto one = U32::broadcast(1);
    return (toBits(a) & one) == one;
}

template <typename V>
SharedIntegerOperations makeIntegerOperations() noexcept
{
    return {
        .add = binary<V>([](V a, V b) { return a + b; }),
        .subtract = binary<V>([](V a, V b) { return a - b; }),
        .multiply = binary<V>([](V a, V b) { return a * b; }),
        .addInPlace = binary<V>([](V a, V b) { return a += b; }),
        .multiplyInPlace = binary<V>([](V a, V b) { return a *= b; }),
        .bitAnd = binary<V>([](V a, V b) { return a & b; }),
        .bitOr = binary<V>([](V a, V b) { return a | b; }),
        .bitXor = binary<V>([](V a, V b) { return a ^ b; }),
        .bitNot = unary<V>([](V a) { return ~a; }),
        .shiftLeft = binary<V>([](V a, V b) { return a << b; }),
        .shiftRight = binary<V>([](V a, V b) { return a >> b; }),
        .min = binary<V>([](V a, V b) { return V::min(a, b); }),
        .max = binary<V>([](V a, V b) { return V::max(a, b); }),
        .equal = binary<V>([](V a, V b) { return a == b; }),
        .notEqual = binary<V>([](V a, V b) { return a != b; }),
        .less = binary<V>([](V a, V b) { return a < b; }),
        .lessEqual = binary<V>([](V a, V b) { return a <= b; }),
        .greater = binary<V>([](V a, V b) { return a > b; }),
        .greaterEqual = binary<V>([](V a, V b) { return a >= b; }),
        .selectWhereOdd = binary<V>([](V a, V b) { return select(isOdd(a), a, b); }),
        .shiftAllLeft = uniformShift<V>([](V a, int amount) { return a << amount; }),
        .shiftAllRight =
            uniformShift<V>([](V a, int amount) { return a >> amount; }),
        .laneIndices = &laneIndices<V>,
        .broadcast = &broadcast<V>,
        .partial = &partial<V>,
    };
}

FloatOperations makeFloatOperations() noexcept
{
    return {
        .divide = binary<F32>([](F32 a, F32 b) { return a / b; }),
        .negate = unary<F32>([](F32 a) { return -a; }),
        .abs = unary<F32>([](F32 a) { return F32::abs(a); }),
        .equal = binary<F32>([](F32 a, F32 b) { return a == b; }),
        .notEqual = binary<F32>([](F32 a, F32 b) { return a != b; }),
        .less = binary<F32>([](F32 a, F32 b) { return a < b; }),
        .lessEqual = binary<F32>([](F32 a, F32 b) { return a <= b; }),
        .greater = binary<F32>([](F32 a, F32 b) { return a > b; }),
        .greaterEqual = binary<F32>([](F32 a, F32 b) { return a >= b; }),
        .selectWhereOdd =
            binary<F32>([](F32 a, F32 b) { return select(isOdd(a), a, b); }),
        .bitsThroughSigned =
            unary<F32>([](F32 a) { return F32::fromBits(a.asSigned()); }),
    };
}

MaskSummary summaryOf(Mask mask) noexcept
{
    return {mask.bits(), mask.any(), mask.all(), mask.none()};
}

MaskSummary summarize(const std::uint32_t* in) noexcept
{
    return summaryOf(isOdd(U32::load(in)));
}

MaskSummary firstLanes(int count) noexcept
{
    return summaryOf(Mask::firstLanes(count));
}

MaskOperations makeMaskOperations() noexcept
{
    return {
        .both = binary<U32>([](U32 a, U32 b) { return isOdd(a) & isOdd(b); }),
        .either = binary<U32>([](U32 a, U32 b) { return isOdd(a) | isOdd(b); }),
        .exactlyOne = binary<U32>([](U32 a, U32 b) { return isOdd(a) ^ isOdd(b); }),
        .equal = binary<U32>([](U32 a, U32 b) { return isOdd(a) == isOdd(b); }),
        .notEqual = binary<U32>([](U32 a, U32 b) { return isOdd(a) != isOdd(b); }),
        .inverse = unary<U32>([](U32 a) { return ~isOdd(a); }),
        .firstWithoutSecond =
            binary<U32>([](U32 a, U32 b) { return isOdd(a).andNot(isOdd(b)); }),
        .selectWhereFirst = binary<U32>(
            [](U32 a, U32 b) { return select(isOdd(a), isOdd(b), isOdd(a >> 1)); }),
        .summarize = &summarize,
        .firstLanes = &firstLanes,
    };
}

RoundingOperations makeRoundingOperations() noexcept
{
    return {
        .floor = unary<F32>([](F32 a) { return F32::floor(a); }),
        .ceil = unary<F32>([](F32 a) { return F32::ceil(a); }),
        .trunc = unary<F32>([](F32 a) { return F32::trunc(a); }),
        .roundEven = unary<F32>([](F32 a) { return F32::roundEven(a); }),
        .floatToSigned = unary<F32>([](F32 a) { return a.toSigned(); }),
        .floatToUnsigned = unary<F32>([](F32 a) { return a.toUnsigned(); }),
        .signedToFloat = unary<I32>([](I32 a) { return a.toFloat(); }),
        .unsignedToFloat = unary<U32>([](U32 a) { return a.toFloat(); }),
    };
}

Mask maskOf(std::uint32_t activeLanes)
{
    const auto bits = U32::broadcast(1) << U32::laneIndices(0);
    return (U32::broadcast(activeLanes) & bits) == bits;
}

template <typename V, typename Lane>
void gatherLanes(const Lane* base, const std::uint32_t* indices, Lane* out) noexcept
{
    V::store(out, gather(base, U32::load(indices)));
}

template <typename V, typename Lane>
void gatherActiveLanes(const Lane* base,
                       const std::uint32_t* indices,
                       std::uint32_t activeLanes,
                       Lane* out) noexcept
{
    V::store(out, gather(base, U32::load(indices), maskOf(activeLanes)));
}

template <typename V, typename Lane>
void storeActiveLanes(Lane* p, const Lane* in, std::uint32_t activeLanes) noexcept
{
    storeMasked(p, V::load(in), maskOf(activeLanes));
}

template <typename V, typename Lane>
void scatterActiveLanes(Lane* base,
                        const std::uint32_t* indices,
                        const Lane* in,
                        std::uint32_t activeLanes) noexcept
{
    scatter(base, U32::load(indices), V::load(in), maskOf(activeLanes));
}

template <typename V, typename Lane>
MemoryOperations<Lane> makeMemoryOperations() noexcept
{
    return {
        .gather = &gatherLanes<V, Lane>,
        .gatherMasked = &gatherActiveLanes<V, Lane>,
        .storeMasked = &storeActiveLanes<V, Lane>,
        .scatter = &scatterActiveLanes<V, Lane>,
    };
}

void divideByUniform(const std::uint32_t* in,
                     std::uint32_t divisor,
                     std::uint32_t* quotients,
                     std::uint32_t* remainders,
                     int count) noexcept
{
    const auto uniform = UniformDivisor {divisor};
    for (auto i = 0; i < count; i += U32::lanes)
    {
        const auto lanes = U32::load(in + i);
        U32::store(quotients + i, lanes / uniform);
        U32::store(remainders + i, lanes % uniform);
    }
}

} // namespace

} // namespace esimd::tests

namespace esimd
{

tests::LaneKernels exportKernel(KernelFor<tests::LaneKernels, ThisTier>) noexcept
{
    return {
        .lanes = F32::lanes,
        .signedLanes = tests::makeIntegerOperations<I32>(),
        .unsignedLanes = tests::makeIntegerOperations<U32>(),
        .negateSigned = tests::unary<I32>([](I32 a) { return -a; }),
        .floats = tests::makeFloatOperations(),
        .masks = tests::makeMaskOperations(),
        .rounding = tests::makeRoundingOperations(),
        .fmin = tests::binary<F32>([](F32 a, F32 b) { return F32::fmin(a, b); }),
        .fmax = tests::binary<F32>([](F32 a, F32 b) { return F32::fmax(a, b); }),
        .floatMemory = tests::makeMemoryOperations<F32, float>(),
        .signedMemory = tests::makeMemoryOperations<I32, std::int32_t>(),
        .unsignedMemory = tests::makeMemoryOperations<U32, std::uint32_t>(),
        .divideByUniform = &tests::divideByUniform,
    };
}

} // namespace esimd
