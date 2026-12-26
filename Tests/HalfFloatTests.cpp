#include "GuardedFloats.h"
#include "IsaTiers.h"

#include <ESIMD/Backends.h>
#include <ESIMD/Ops.h>

#include <NanoTest/NanoTest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

using namespace nano;

namespace HalfFloatTests
{
namespace
{
using Halves = std::vector<std::uint16_t>;
using Words = std::vector<std::uint32_t>;
using Floats = std::vector<float>;

struct HalfFloatFns
{
    void (*widen)(const std::uint16_t*, float*, int);
    void (*widenWords)(const std::uint32_t*, float*, int);
    void (*narrow)(const float*, std::uint16_t*, int);
    void (*round)(const float*, float*, int);
};

// Every backend the running CPU can execute, the dispatched functions last.
std::vector<HalfFloatFns> halfFloatBackends()
{
    using namespace esimd::backends;

    auto backends = std::vector<HalfFloatFns> {{&widenHalves_scalar,
                                                &widenHalves_scalar,
                                                &narrowToHalves_scalar,
                                                &roundToHalves_scalar}};

#if defined(__x86_64__) || defined(_M_X64)
    backends.push_back({&widenHalves_sse2,
                        &widenHalves_sse2,
                        &narrowToHalves_sse2,
                        &roundToHalves_sse2});
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        backends.push_back({&widenHalves_avx2,
                            &widenHalves_avx2,
                            &narrowToHalves_avx2,
                            &roundToHalves_avx2});
#endif
    }
    if (esimd::tests::canTestAvx512())
    {
#if defined(ESIMD_HAS_AVX512)
        backends.push_back({&widenHalves_avx512,
                            &widenHalves_avx512,
                            &narrowToHalves_avx512,
                            &roundToHalves_avx512});
#endif
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    backends.push_back({&widenHalves_neon,
                        &widenHalves_neon,
                        &narrowToHalves_neon,
                        &roundToHalves_neon});
#elif defined(__wasm_simd128__)
    backends.push_back({&widenHalves_wasm,
                        &widenHalves_wasm,
                        &narrowToHalves_wasm,
                        &roundToHalves_wasm});
#endif

    backends.push_back({&esimd::widenHalves,
                        &esimd::widenHalves,
                        &esimd::narrowToHalves,
                        &esimd::roundToHalves});
    return backends;
}

// One value at a time with a branch per case, written apart from the kernels.
std::uint32_t widenedBits(std::uint16_t half)
{
    const auto sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
    const auto exponent = (half >> 10) & 0x1Fu;
    const auto mantissa = half & 0x3FFu;

    if (exponent == 0)
        return sign
               | std::bit_cast<std::uint32_t>(static_cast<float>(mantissa)
                                              * 0x1p-24f);
    if (exponent == 0x1F)
        return sign | 0x7F800000u | (mantissa << 13);
    return sign | ((exponent + 112u) << 23) | (mantissa << 13);
}

std::uint32_t shiftedToNearestEven(std::uint32_t value, std::uint32_t shift)
{
    const auto quotient = value >> shift;
    const auto remainder = value & ((1u << shift) - 1u);
    const auto halfway = 1u << (shift - 1u);
    const auto roundsUp =
        remainder > halfway || (remainder == halfway && (quotient & 1u) != 0);
    return quotient + (roundsUp ? 1u : 0u);
}

std::uint16_t narrowedBits(std::uint32_t bits)
{
    const auto sign = (bits >> 16) & 0x8000u;
    const auto magnitude = bits & 0x7FFFFFFFu;
    const auto withSign = [&](std::uint32_t half)
    { return static_cast<std::uint16_t>(sign | half); };

    if (magnitude > 0x7F800000u)
        return withSign(0x7E00u | ((magnitude >> 13) & 0x3FFu));
    if (magnitude >= 0x477FF000u)
        return withSign(0x7C00u);
    if (magnitude >= 0x38800000u)
        return withSign(shiftedToNearestEven(magnitude - 0x38000000u, 13));
    if (magnitude < 0x33000000u)
        return withSign(0);

    const auto mantissa = (magnitude & 0x7FFFFFu) | 0x800000u;
    return withSign(shiftedToNearestEven(mantissa, 126u - (magnitude >> 23)));
}

template <class T>
bool sameBits(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.size() == b.size()
           && (a.empty()
               || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

template <class T>
int sizeOf(const std::vector<T>& values)
{
    return static_cast<int>(values.size());
}

Halves everyHalf()
{
    auto halves = Halves(65536);
    for (std::size_t i = 0; i < halves.size(); ++i)
        halves[i] = static_cast<std::uint16_t>(i);
    return halves;
}

Floats widened(const Halves& halves)
{
    auto floats = Floats {};
    for (auto half: halves)
        floats.push_back(std::bit_cast<float>(widenedBits(half)));
    return floats;
}

Halves narrowed(const Floats& floats)
{
    auto halves = Halves {};
    for (auto value: floats)
        halves.push_back(narrowedBits(std::bit_cast<std::uint32_t>(value)));
    return halves;
}

void addBothSigns(Words& bits, std::uint32_t magnitude)
{
    bits.push_back(magnitude);
    bits.push_back(magnitude | 0x80000000u);
}

// Every half, and every midpoint between two neighbours, with the floats just
// below and above each.
void addHalvesAndMidpoints(Words& bits)
{
    for (std::uint32_t half = 0; half < 0x7C00u; ++half)
    {
        const auto nextHalf = static_cast<std::uint16_t>(half + 1);
        const auto low =
            std::bit_cast<float>(widenedBits(static_cast<std::uint16_t>(half)));
        const auto high = nextHalf == 0x7C00u
                              ? 65536.f
                              : std::bit_cast<float>(widenedBits(nextHalf));

        for (auto value: {low, (low + high) * 0.5f})
        {
            const auto magnitude = std::bit_cast<std::uint32_t>(value);
            if (magnitude > 0)
                addBothSigns(bits, magnitude - 1);
            addBothSigns(bits, magnitude);
            addBothSigns(bits, magnitude + 1);
        }
    }
}

void addNaNsAndLimits(Words& bits)
{
    for (std::uint32_t payloadBit = 1; payloadBit < 0x800000u; payloadBit <<= 1)
    {
        addBothSigns(bits, 0x7F800000u | payloadBit);
        addBothSigns(bits, 0x7FC00000u | payloadBit);
        addBothSigns(bits, payloadBit);
        addBothSigns(bits, 0x7FFFFFu & ~payloadBit);
    }

    for (std::uint32_t magnitude:
         {0x7F800000u, 0x7FFFFFFFu, 0x7FBFFFFFu, 0x7F7FFFFFu, 0x800000u, 0x7FFFFFu})
        addBothSigns(bits, magnitude);
}

void addPseudoRandom(Words& bits, int count)
{
    auto state = std::uint32_t {0x9E3779B9u};
    for (int i = 0; i < count; ++i)
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        bits.push_back(state);
    }
}

// Mostly within the exponents of a half, where the rounding happens.
void addPseudoRandomInRange(Words& bits, int count)
{
    const auto first = bits.size();
    addPseudoRandom(bits, count);
    for (auto i = first; i < bits.size(); ++i)
        bits[i] = (bits[i] & 0x87FFFFFFu)
                  | ((bits[i] & 1u) != 0 ? 0x30000000u : 0x38000000u);
}

Floats toFloats(const Words& bits)
{
    auto floats = Floats(bits.size());
    std::memcpy(floats.data(), bits.data(), bits.size() * sizeof(float));
    return floats;
}

const Floats& narrowInputs()
{
    static const auto inputs = []
    {
        auto bits = Words {};
        addHalvesAndMidpoints(bits);
        addNaNsAndLimits(bits);
        addPseudoRandom(bits, 2'000'000);
        addPseudoRandomInRange(bits, 1'000'000);
        return toFloats(bits);
    }();
    return inputs;
}

void checkEveryHalfWidens(const HalfFloatFns& fns)
{
    const auto halves = everyHalf();
    const auto expected = widened(halves);

    auto floats = Floats(halves.size());
    fns.widen(halves.data(), floats.data(), sizeOf(halves));
    check(sameBits(floats, expected));

    for (std::uint32_t upperBits: {0u, 0xFFFF0000u, 0x5A5A0000u})
    {
        auto words = Words {};
        for (auto half: halves)
            words.push_back(upperBits | half);

        fns.widenWords(words.data(), floats.data(), sizeOf(words));
        check(sameBits(floats, expected));

        fns.widenWords(
            words.data(), reinterpret_cast<float*>(words.data()), sizeOf(words));
        check(std::memcmp(words.data(), expected.data(), words.size() * 4) == 0);
    }
}

void checkFloatsNarrowAndRound(const HalfFloatFns& fns)
{
    const auto& floats = narrowInputs();
    const auto expectedHalves = narrowed(floats);
    const auto expectedFloats = widened(expectedHalves);

    auto halves = Halves(floats.size());
    fns.narrow(floats.data(), halves.data(), sizeOf(floats));
    check(sameBits(halves, expectedHalves));

    auto rounded = Floats(floats.size());
    fns.round(floats.data(), rounded.data(), sizeOf(floats));
    check(sameBits(rounded, expectedFloats));

    rounded = floats;
    fns.round(rounded.data(), rounded.data(), sizeOf(rounded));
    check(sameBits(rounded, expectedFloats));
}

template <class T, class In, class Fn>
void checkGuarded(const std::vector<In>& in, const std::vector<T>& expected, Fn fn)
{
    constexpr auto guard = std::size_t {40};
    auto out = std::vector<T>(in.size() + guard * 2, T {77});
    auto expectedOut = out;
    std::copy(expected.begin(), expected.end(), expectedOut.begin() + guard);

    fn(in.data(), out.data() + guard, sizeOf(in));
    check(sameBits(out, expectedOut));
}

// Every tail length after zero to four full 16-lane vectors, starting at values of
// every kind: subnormals, normals, infinity and NaNs.
void checkEveryTail(const HalfFloatFns& fns)
{
    for (int count = 0; count <= 80; ++count)
        for (int first: {0x3FE, 0x7BF0, 0xFC00 - count / 2})
        {
            auto halves = Halves {};
            auto words = Words {};
            for (int i = 0; i < count; ++i)
            {
                halves.push_back(static_cast<std::uint16_t>(first + i));
                words.push_back(halves.back());
            }

            const auto floats = widened(halves);
            const auto back = narrowed(floats);
            checkGuarded(halves, floats, fns.widen);
            checkGuarded(words, floats, fns.widenWords);
            checkGuarded(floats, back, fns.narrow);
            checkGuarded(floats, widened(back), fns.round);
        }
}

// The buffers end where an unreadable page starts, so an access past them crashes.
void checkStaysInside(const HalfFloatFns& fns)
{
    const auto source = esimd::tests::GuardedFloats {};
    const auto target = esimd::tests::GuardedFloats {};
    auto* sourceEnd = source.data() + source.size();
    auto* targetEnd = target.data() + target.size();

    const auto halvesBefore = [](float* end, int count)
    { return reinterpret_cast<std::uint16_t*>(end) - count; };

    for (int count = 0; count <= 40; ++count)
    {
        fns.widen(halvesBefore(sourceEnd, count), targetEnd - count, count);
        fns.widenWords(reinterpret_cast<const std::uint32_t*>(sourceEnd - count),
                       targetEnd - count,
                       count);
        fns.narrow(sourceEnd - count, halvesBefore(targetEnd, count), count);
        fns.round(sourceEnd - count, targetEnd - count, count);
    }
    check(std::all_of(target.data(), targetEnd, [](float x) { return x == 0.f; }));
}

// Has the CPU treat subnormal floats as zero, in and out, for its lifetime. Does
// nothing where the tests have no way to ask for that.
class FlushToZero
{
public:
#if defined(__x86_64__) || defined(_M_X64)
    FlushToZero()
        : before(_mm_getcsr())
    {
        _mm_setcsr(before | 0x8040u);
    }

    ~FlushToZero() { _mm_setcsr(before); }

private:
    unsigned before;
#elif defined(__aarch64__) && defined(__GNUC__)
    FlushToZero()
    {
        __asm__ volatile("mrs %0, fpcr" : "=r"(before));
        write(before | (std::uint64_t {1} << 24));
    }

    ~FlushToZero() { write(before); }

private:
    static void write(std::uint64_t mode)
    {
        __asm__ volatile("msr fpcr, %0" : : "r"(mode));
    }

    std::uint64_t before = 0;
#else
    FlushToZero() {}
    ~FlushToZero() {}

public:
#endif
    FlushToZero(const FlushToZero&) = delete;
    FlushToZero& operator=(const FlushToZero&) = delete;
};

void checkIgnoresFlushToZero(const HalfFloatFns& fns)
{
    const auto halves = everyHalf();
    const auto expectedWide = widened(halves);
    const auto& floats = narrowInputs();
    const auto expectedHalves = narrowed(floats);
    const auto expectedRounded = widened(expectedHalves);

    auto wide = Floats(halves.size());
    auto narrow = Halves(floats.size());
    auto rounded = Floats(floats.size());
    {
        const auto mode = FlushToZero {};
        fns.widen(halves.data(), wide.data(), sizeOf(halves));
        fns.narrow(floats.data(), narrow.data(), sizeOf(floats));
        fns.round(floats.data(), rounded.data(), sizeOf(floats));
    }

    check(sameBits(wide, expectedWide));
    check(sameBits(narrow, expectedHalves));
    check(sameBits(rounded, expectedRounded));
}

auto tWidenHalves = test("ESIMD/everyHalfWidensExactly") = []
{
    for (const auto& fns: halfFloatBackends())
        checkEveryHalfWidens(fns);
};

auto tNarrowAndRoundHalves = test("ESIMD/narrowAndRoundToHalvesMatchOracle") = []
{
    for (const auto& fns: halfFloatBackends())
        checkFloatsNarrowAndRound(fns);
};

auto tHalfFloatTails = test("ESIMD/halfFloatTailsMatchOracle") = []
{
    for (const auto& fns: halfFloatBackends())
        checkEveryTail(fns);
};

auto tHalfFloatStaysInside = test("ESIMD/halfFloatStaysInsideBuffers") = []
{
    for (const auto& fns: halfFloatBackends())
        checkStaysInside(fns);
};

auto tHalfFloatFlushToZero = test("ESIMD/halfFloatIgnoresFlushToZero") = []
{
    for (const auto& fns: halfFloatBackends())
        checkIgnoresFlushToZero(fns);
};

auto tHalfFloatKnownValues = test("ESIMD/halfFloatKnownValues") = []
{
    const auto inputs = Floats {1.f,
                                -2.f,
                                65504.f,
                                65519.996f,
                                65520.f,
                                0x1p-24f,
                                0x1p-25f,
                                0x1.8p-24f,
                                2049.f,
                                2051.f,
                                -0.f};
    const auto expected = Halves {0x3C00,
                                  0xC000,
                                  0x7BFF,
                                  0x7BFF,
                                  0x7C00,
                                  0x0001,
                                  0x0000,
                                  0x0002,
                                  0x6800,
                                  0x6802,
                                  0x8000};
    auto halves = Halves(inputs.size());
    esimd::narrowToHalves(inputs, halves);
    check(halves == expected);
};

auto tHalfFloatBuffers = test("ESIMD/halfFloatBufferHelpers") = []
{
    const auto floats = Floats {1.f, 2049.f, 0.5f};
    auto halves = Halves(2);
    esimd::narrowToHalves(floats, halves);
    check(halves == Halves {0x3C00, 0x6800});

    auto wide = Floats(3, 7.f);
    esimd::widenHalves(halves, wide);
    check(wide == Floats {1.f, 2048.f, 7.f});

    auto rounded = floats;
    esimd::roundToHalves(rounded);
    check(rounded == Floats {1.f, 2048.f, 0.5f});
};
} // namespace
} // namespace HalfFloatTests
