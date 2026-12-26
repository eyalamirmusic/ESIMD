#include "FlushToZero.h"
#include "GuardedFloats.h"
#include "IsaTiers.h"

#include <ESIMD/Backends.h>
#include <ESIMD/ESIMD.h>

#include <NanoTest/NanoTest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace nano;

namespace SampleFormatTests
{
namespace
{
using Bytes = std::vector<std::uint8_t>;
using Floats = std::vector<float>;

struct SampleFormatFns
{
    void (*deinterleave)(const float*, float*, float*, int);
    void (*interleave)(const float*, const float*, float*, int);
    void (*int16ToFloat)(const std::uint8_t*, float*, int);
    void (*int24ToFloat)(const std::uint8_t*, float*, int);
    void (*floatToInt16)(const float*, std::uint8_t*, int);
    void (*floatToInt24)(const float*, std::uint8_t*, int);
};

// Every backend the running CPU can execute, the dispatched functions last.
std::vector<SampleFormatFns> sampleFormatBackends()
{
    using namespace esimd::backends;

    auto backends = std::vector<SampleFormatFns> {{&deinterleave_scalar,
                                                   &interleave_scalar,
                                                   &int16ToFloat_scalar,
                                                   &int24ToFloat_scalar,
                                                   &floatToInt16_scalar,
                                                   &floatToInt24_scalar}};

#if defined(__x86_64__) || defined(_M_X64)
    backends.push_back({&deinterleave_sse2,
                        &interleave_sse2,
                        &int16ToFloat_sse2,
                        &int24ToFloat_sse2,
                        &floatToInt16_sse2,
                        &floatToInt24_sse2});
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        backends.push_back({&deinterleave_avx2,
                            &interleave_avx2,
                            &int16ToFloat_avx2,
                            &int24ToFloat_avx2,
                            &floatToInt16_avx2,
                            &floatToInt24_avx2});
#endif
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    backends.push_back({&deinterleave_neon,
                        &interleave_neon,
                        &int16ToFloat_neon,
                        &int24ToFloat_neon,
                        &floatToInt16_neon,
                        &floatToInt24_neon});
#elif defined(__wasm_simd128__)
    backends.push_back({&deinterleave_wasm,
                        &interleave_wasm,
                        &int16ToFloat_wasm,
                        &int24ToFloat_wasm,
                        &floatToInt16_wasm,
                        &floatToInt24_wasm});
#endif

    backends.push_back({&esimd::deinterleave,
                        &esimd::interleave,
                        &esimd::int16ToFloat,
                        &esimd::int24ToFloat,
                        &esimd::floatToInt16,
                        &esimd::floatToInt24});
    return backends;
}

template <class T>
int sizeOf(const std::vector<T>& values)
{
    return static_cast<int>(values.size());
}

bool sameBits(const float* a, const float* b, int count)
{
    return count == 0
           || std::memcmp(a, b, static_cast<std::size_t>(count) * sizeof(float))
                  == 0;
}

// The definition in ESIMD.h, in double precision and written apart from the kernels.
std::int32_t fullScale(float value)
{
    const auto x = static_cast<double>(value);
    if (std::isnan(x))
        return 0;
    if (x <= -1.0)
        return std::numeric_limits<std::int32_t>::min();
    if (x >= 1.0)
        return std::numeric_limits<std::int32_t>::max();
    return static_cast<std::int32_t>(std::nearbyint(2147483647.0 * x));
}

void appendTopBytes(Bytes& out, std::int32_t sample, int byteCount)
{
    const auto word = static_cast<std::uint32_t>(sample);
    for (int i = 4 - byteCount; i < 4; ++i)
        out.push_back(static_cast<std::uint8_t>(word >> (i * 8)));
}

Bytes toPcm(const Floats& floats, int bytesPerSample)
{
    auto pcm = Bytes {};
    pcm.reserve(floats.size() * static_cast<std::size_t>(bytesPerSample));
    for (auto value: floats)
        appendTopBytes(pcm, fullScale(value), bytesPerSample);
    return pcm;
}

float pcmValue(const std::uint8_t* p, int bytesPerSample)
{
    auto value = std::int32_t {0};
    for (int i = 0; i < bytesPerSample; ++i)
        value += p[i] << (i * 8);

    const auto range = 1 << (bytesPerSample * 8);
    if (value >= range / 2)
        value -= range;
    return static_cast<float>(value) / static_cast<float>(range / 2);
}

Floats fromPcm(const Bytes& pcm, int bytesPerSample)
{
    auto floats = Floats {};
    for (int i = 0; i < sizeOf(pcm); i += bytesPerSample)
        floats.push_back(pcmValue(pcm.data() + i, bytesPerSample));
    return floats;
}

std::uint32_t nextRandom(std::uint32_t& state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void addWithNeighbours(Floats& floats, double value)
{
    constexpr auto infinity = std::numeric_limits<float>::infinity();

    const auto nearest = static_cast<float>(value);
    const auto below = std::nextafter(nearest, -infinity);
    const auto above = std::nextafter(nearest, infinity);
    for (auto x: {std::nextafter(below, -infinity),
                  below,
                  nearest,
                  above,
                  std::nextafter(above, infinity)})
        floats.push_back(x);
}

// Where the 32-bit sample steps up to `sample`, by the exact definition and without
// its scale of 2^31 - 1, and halfway to the next one.
void addStep(Floats& floats, double sample)
{
    addWithNeighbours(floats, (sample - 0.5) / 2147483647.0);
    addWithNeighbours(floats, (sample - 0.5) / 2147483648.0);
    addWithNeighbours(floats, sample / 2147483648.0);
    addWithNeighbours(floats, (sample + 0.5) / 2147483648.0);
}

void addSpecialValues(Floats& floats)
{
    using Limits = std::numeric_limits<float>;

    for (auto magnitude: {0.f,
                          Limits::denorm_min(),
                          Limits::min(),
                          std::nextafter(Limits::min(), 0.f),
                          0x1p-32f,
                          0x1p-31f,
                          0.5f,
                          1.f,
                          std::nextafter(1.f, 0.f),
                          std::nextafter(1.f, 2.f),
                          2.f,
                          Limits::max(),
                          Limits::infinity(),
                          Limits::quiet_NaN(),
                          std::bit_cast<float>(0x7F800001u),
                          std::bit_cast<float>(0x7FFFFFFFu)})
    {
        const auto bits = std::bit_cast<std::uint32_t>(magnitude);
        floats.push_back(magnitude);
        floats.push_back(std::bit_cast<float>(bits | 0x80000000u));
    }
}

const Floats& conversionInputs()
{
    static const auto inputs = []
    {
        auto floats = Floats {};
        addSpecialValues(floats);

        for (int step = -32768; step <= 32768; ++step)
            addStep(floats, step * 65536.0);
        for (int step = -20'000; step <= 20'000; ++step)
            addStep(floats, step * 256.0);
        for (int step = -8'388'608; step <= 8'388'608; step += 401)
            addStep(floats, step * 256.0);

        auto state = std::uint32_t {0x9E3779B9u};
        for (int i = 0; i < 2'000'000; ++i)
            floats.push_back(std::bit_cast<float>(nextRandom(state)));

        // Mostly within full scale, where the rounding happens.
        for (int i = 0; i < 1'000'000; ++i)
        {
            const auto bits = nextRandom(state);
            floats.push_back(
                std::ldexp(std::bit_cast<float>((bits & 0x807FFFFFu) | 0x3F000000u),
                           -static_cast<int>((bits >> 23) & 31u)));
        }
        return floats;
    }();
    return inputs;
}

const Bytes& expectedInt16()
{
    static const auto pcm = toPcm(conversionInputs(), 2);
    return pcm;
}

const Bytes& expectedInt24()
{
    static const auto pcm = toPcm(conversionInputs(), 3);
    return pcm;
}

void checkFloatsConvert(const SampleFormatFns& fns)
{
    const auto& floats = conversionInputs();

    auto int16 = Bytes(floats.size() * 2);
    fns.floatToInt16(floats.data(), int16.data(), sizeOf(floats));
    check(int16 == expectedInt16());

    auto int24 = Bytes(floats.size() * 3);
    fns.floatToInt24(floats.data(), int24.data(), sizeOf(floats));
    check(int24 == expectedInt24());
}

void checkEveryInt16(const SampleFormatFns& fns)
{
    auto pcm = Bytes {};
    for (int sample = 0; sample < 65536; ++sample)
        appendTopBytes(pcm, static_cast<std::int32_t>(sample * 65536u), 2);

    const auto expected = fromPcm(pcm, 2);
    auto floats = Floats(expected.size());
    fns.int16ToFloat(pcm.data(), floats.data(), sizeOf(floats));
    check(sameBits(floats.data(), expected.data(), sizeOf(floats)));

    auto back = Bytes(pcm.size());
    fns.floatToInt16(floats.data(), back.data(), sizeOf(floats));
    check(back == toPcm(floats, 2));
}

void checkEveryInt24(const SampleFormatFns& fns)
{
    constexpr auto blockSize = 65536;
    auto pcm = Bytes(blockSize * 3);
    auto floats = Floats(blockSize);
    auto allSame = true;

    for (int block = 0; block < 256; ++block)
    {
        for (int i = 0; i < blockSize; ++i)
        {
            pcm[i * 3] = static_cast<std::uint8_t>(i);
            pcm[i * 3 + 1] = static_cast<std::uint8_t>(i >> 8);
            pcm[i * 3 + 2] = static_cast<std::uint8_t>(block);
        }

        fns.int24ToFloat(pcm.data(), floats.data(), blockSize);

        const auto first = (block < 128 ? block : block - 256) * blockSize;
        for (int i = 0; i < blockSize; ++i)
            allSame = allSame
                      && std::bit_cast<std::uint32_t>(floats[i])
                             == std::bit_cast<std::uint32_t>(
                                 static_cast<float>(first + i) / 8388608.f);
    }
    check(allSame);
}

Floats someFloats(int count, std::uint32_t seed)
{
    const auto& inputs = conversionInputs();
    auto floats = Floats {};
    for (int i = 0; i < count; ++i)
        floats.push_back(inputs[nextRandom(seed) % inputs.size()]);
    return floats;
}

Bytes someBytes(int count, std::uint32_t seed)
{
    auto bytes = Bytes {};
    for (int i = 0; i < count; ++i)
        bytes.push_back(static_cast<std::uint8_t>(nextRandom(seed) >> 13));
    return bytes;
}

template <class T>
std::vector<T> withGuards(const std::vector<T>& values, std::size_t guard, T filler)
{
    auto guarded = std::vector<T>(values.size() + guard * 2, filler);
    std::copy(values.begin(),
              values.end(),
              guarded.begin() + static_cast<std::ptrdiff_t>(guard));
    return guarded;
}

template <class Fn>
void checkGuardedFromPcm(Fn fn, int bytesPerSample, int count, std::size_t offset)
{
    const auto pcm = someBytes(count * bytesPerSample, 77u + count);
    const auto shifted = withGuards(pcm, offset, std::uint8_t {0x5A});
    const auto expected = withGuards(fromPcm(pcm, bytesPerSample), 40, 77.f);

    auto out = Floats(expected.size(), 77.f);
    fn(shifted.data() + offset, out.data() + 40, count);
    check(sameBits(out.data(), expected.data(), sizeOf(out)));

    auto exact = Floats(static_cast<std::size_t>(count));
    fn(pcm.data(), exact.data(), count);
    check(sameBits(exact.data(), expected.data() + 40, count));
}

template <class Fn>
void checkGuardedToPcm(Fn fn, int bytesPerSample, int count, std::size_t offset)
{
    const auto floats = someFloats(count, 99u + count);
    const auto pcm = toPcm(floats, bytesPerSample);
    const auto guard = 40 + offset;
    const auto expected = withGuards(pcm, guard, std::uint8_t {0x5A});

    auto out = Bytes(expected.size(), std::uint8_t {0x5A});
    fn(floats.data(), out.data() + guard, count);
    check(out == expected);

    auto exact = Bytes(pcm.size());
    fn(floats.data(), exact.data(), count);
    check(exact == pcm);
}

void checkEveryTail(const SampleFormatFns& fns)
{
    for (int count = 0; count <= 70; ++count)
        for (std::size_t offset = 0; offset < 4; ++offset)
        {
            checkGuardedFromPcm(fns.int16ToFloat, 2, count, offset);
            checkGuardedFromPcm(fns.int24ToFloat, 3, count, offset);
            checkGuardedToPcm(fns.floatToInt16, 2, count, offset);
            checkGuardedToPcm(fns.floatToInt24, 3, count, offset);
        }
}

// Raw bit patterns, so that a NaN has to come through unchanged.
void checkInterleaves(const SampleFormatFns& fns, int frames)
{
    const auto left = someFloats(frames, 5u + frames);
    const auto right = someFloats(frames, 1005u + frames);
    auto stereo = Floats {};
    for (int i = 0; i < frames; ++i)
    {
        stereo.push_back(left[i]);
        stereo.push_back(right[i]);
    }

    const auto expected = withGuards(stereo, 20, 77.f);
    auto out = Floats(expected.size(), 77.f);
    fns.interleave(left.data(), right.data(), out.data() + 20, frames);
    check(sameBits(out.data(), expected.data(), sizeOf(out)));

    auto exact = Floats(stereo.size());
    fns.interleave(left.data(), right.data(), exact.data(), frames);
    check(sameBits(exact.data(), stereo.data(), sizeOf(exact)));

    const auto expectedLeft = withGuards(left, 20, 77.f);
    const auto expectedRight = withGuards(right, 20, 77.f);
    auto outLeft = Floats(expectedLeft.size(), 77.f);
    auto outRight = outLeft;
    fns.deinterleave(
        stereo.data(), outLeft.data() + 20, outRight.data() + 20, frames);
    check(sameBits(outLeft.data(), expectedLeft.data(), sizeOf(outLeft)));
    check(sameBits(outRight.data(), expectedRight.data(), sizeOf(outRight)));
}

// The buffers touch an unreadable page, at their end and then at their start, so an
// access outside them crashes.
void checkStaysInside(const SampleFormatFns& fns)
{
    const auto a = esimd::tests::GuardedFloats {};
    const auto b = esimd::tests::GuardedFloats {};
    const auto c = esimd::tests::GuardedFloats {};

    const auto run = [&](int count, auto floatsAt, auto bytesAt)
    {
        fns.int16ToFloat(bytesAt(a, count * 2), floatsAt(b, count), count);
        fns.int24ToFloat(bytesAt(a, count * 3), floatsAt(b, count), count);
        fns.floatToInt16(floatsAt(a, count), bytesAt(b, count * 2), count);
        fns.floatToInt24(floatsAt(a, count), bytesAt(b, count * 3), count);
        fns.deinterleave(
            floatsAt(a, count * 2), floatsAt(b, count), floatsAt(c, count), count);
        fns.interleave(
            floatsAt(a, count), floatsAt(b, count), floatsAt(c, count * 2), count);
    };

    for (int count = 0; count <= 70; ++count)
    {
        run(
            count,
            [](const auto& memory, int size)
            { return memory.data() + memory.size() - size; },
            [](const auto& memory, int size)
            {
                return reinterpret_cast<std::uint8_t*>(memory.data() + memory.size())
                       - size;
            });
        run(
            count,
            [](const auto& memory, int) { return memory.data(); },
            [](const auto& memory, int)
            { return reinterpret_cast<std::uint8_t*>(memory.data()); });
    }

    for (const auto* memory: {&a, &b, &c})
        check(std::all_of(memory->data(),
                          memory->data() + memory->size(),
                          [](float x) { return x == 0.f; }));
}

void checkIgnoresFlushToZero(const SampleFormatFns& fns)
{
    const auto& floats = conversionInputs();
    const auto& expected16 = expectedInt16();
    const auto& expected24 = expectedInt24();

    auto int16 = Bytes(expected16.size());
    auto int24 = Bytes(expected24.size());
    {
        const auto mode = esimd::tests::FlushToZero {};
        fns.floatToInt16(floats.data(), int16.data(), sizeOf(floats));
        fns.floatToInt24(floats.data(), int24.data(), sizeOf(floats));
    }

    check(int16 == expected16);
    check(int24 == expected24);
}

auto tFloatsConvert = test("ESIMD/floatToPcmMatchesDoublePrecision") = []
{
    for (const auto& fns: sampleFormatBackends())
        checkFloatsConvert(fns);
};

auto tEveryInt16 = test("ESIMD/everyInt16ConvertsExactly") = []
{
    for (const auto& fns: sampleFormatBackends())
        checkEveryInt16(fns);
};

auto tEveryInt24 = test("ESIMD/everyInt24ConvertsExactly") = []
{
    for (const auto& fns: sampleFormatBackends())
        checkEveryInt24(fns);
};

auto tPcmTails = test("ESIMD/pcmTailsMatchOracle") = []
{
    for (const auto& fns: sampleFormatBackends())
        checkEveryTail(fns);
};

auto tInterleave = test("ESIMD/interleaveMatchesOracle") = []
{
    for (const auto& fns: sampleFormatBackends())
        for (int frames = 0; frames <= 70; ++frames)
            checkInterleaves(fns, frames);
};

auto tSampleFormatsStayInside = test("ESIMD/sampleFormatsStayInsideBuffers") = []
{
    for (const auto& fns: sampleFormatBackends())
        checkStaysInside(fns);
};

auto tPcmFlushToZero = test("ESIMD/floatToPcmIgnoresFlushToZero") = []
{
    for (const auto& fns: sampleFormatBackends())
        checkIgnoresFlushToZero(fns);
};

auto tPcmKnownValues = test("ESIMD/pcmKnownValues") = []
{
    const auto inputs = Floats {1.f, -1.f, 0.5f, 0.75f, -0x1p-31f, 0x1p-31f, 0.f};

    auto int16 = Bytes(inputs.size() * 2);
    esimd::floatToInt16(inputs.data(), int16.data(), sizeOf(inputs));
    check(
        int16
        == Bytes {
            0xFF, 0x7F, 0x00, 0x80, 0x00, 0x40, 0xFF, 0x5F, 0xFF, 0xFF, 0, 0, 0, 0});

    auto int24 = Bytes(inputs.size() * 3);
    esimd::floatToInt24(inputs.data(), int24.data(), sizeOf(inputs));
    check(int24 == Bytes {0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80, 0x00,
                          0x00, 0x40, 0xFF, 0xFF, 0x5F, 0xFF, 0xFF,
                          0xFF, 0,    0,    0,    0,    0,    0});
};
} // namespace
} // namespace SampleFormatTests
