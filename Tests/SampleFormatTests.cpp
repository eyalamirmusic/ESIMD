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

using FromPcmFn = void (*)(const std::uint8_t*, float*, int);
using ToPcmFn = void (*)(const float*, std::uint8_t*, int);

struct SampleFormatFns
{
    void (*deinterleave)(const float*, float*, float*, int);
    void (*interleave)(const float*, const float*, float*, int);
    FromPcmFn int16ToFloat;
    FromPcmFn int24ToFloat;
    ToPcmFn floatToInt16;
    ToPcmFn floatToInt24;
    FromPcmFn int32ToFloat;
    ToPcmFn floatToInt32;
    FromPcmFn int16BEToFloat;
    FromPcmFn int24BEToFloat;
    FromPcmFn int32BEToFloat;
    ToPcmFn floatToInt16BE;
    ToPcmFn floatToInt24BE;
    ToPcmFn floatToInt32BE;
};

enum class ByteOrder
{
    Little,
    Big
};

struct PcmFormat
{
    int bytesPerSample;
    ByteOrder order;
    FromPcmFn toFloat;
    ToPcmFn fromFloat;
};

std::vector<PcmFormat> pcmFormats(const SampleFormatFns& fns)
{
    return {{2, ByteOrder::Little, fns.int16ToFloat, fns.floatToInt16},
            {3, ByteOrder::Little, fns.int24ToFloat, fns.floatToInt24},
            {4, ByteOrder::Little, fns.int32ToFloat, fns.floatToInt32},
            {2, ByteOrder::Big, fns.int16BEToFloat, fns.floatToInt16BE},
            {3, ByteOrder::Big, fns.int24BEToFloat, fns.floatToInt24BE},
            {4, ByteOrder::Big, fns.int32BEToFloat, fns.floatToInt32BE}};
}

// Every backend the running CPU can execute, the dispatched functions last.
std::vector<SampleFormatFns> sampleFormatBackends()
{
    using namespace esimd::backends;

    auto backends = std::vector<SampleFormatFns> {{&deinterleave_scalar,
                                                   &interleave_scalar,
                                                   &int16ToFloat_scalar,
                                                   &int24ToFloat_scalar,
                                                   &floatToInt16_scalar,
                                                   &floatToInt24_scalar,
                                                   &int32ToFloat_scalar,
                                                   &floatToInt32_scalar,
                                                   &int16BEToFloat_scalar,
                                                   &int24BEToFloat_scalar,
                                                   &int32BEToFloat_scalar,
                                                   &floatToInt16BE_scalar,
                                                   &floatToInt24BE_scalar,
                                                   &floatToInt32BE_scalar}};

#if defined(__x86_64__) || defined(_M_X64)
    backends.push_back({&deinterleave_sse2,
                        &interleave_sse2,
                        &int16ToFloat_sse2,
                        &int24ToFloat_sse2,
                        &floatToInt16_sse2,
                        &floatToInt24_sse2,
                        &int32ToFloat_sse2,
                        &floatToInt32_sse2,
                        &int16BEToFloat_sse2,
                        &int24BEToFloat_sse2,
                        &int32BEToFloat_sse2,
                        &floatToInt16BE_sse2,
                        &floatToInt24BE_sse2,
                        &floatToInt32BE_sse2});
    if (esimd::tests::canTestAvx2())
    {
#if defined(ESIMD_HAS_AVX2)
        backends.push_back({&deinterleave_avx2,
                            &interleave_avx2,
                            &int16ToFloat_avx2,
                            &int24ToFloat_avx2,
                            &floatToInt16_avx2,
                            &floatToInt24_avx2,
                            &int32ToFloat_avx2,
                            &floatToInt32_avx2,
                            &int16BEToFloat_avx2,
                            &int24BEToFloat_avx2,
                            &int32BEToFloat_avx2,
                            &floatToInt16BE_avx2,
                            &floatToInt24BE_avx2,
                            &floatToInt32BE_avx2});
#endif
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    backends.push_back({&deinterleave_neon,
                        &interleave_neon,
                        &int16ToFloat_neon,
                        &int24ToFloat_neon,
                        &floatToInt16_neon,
                        &floatToInt24_neon,
                        &int32ToFloat_neon,
                        &floatToInt32_neon,
                        &int16BEToFloat_neon,
                        &int24BEToFloat_neon,
                        &int32BEToFloat_neon,
                        &floatToInt16BE_neon,
                        &floatToInt24BE_neon,
                        &floatToInt32BE_neon});
#elif defined(__wasm_simd128__)
    backends.push_back({&deinterleave_wasm,
                        &interleave_wasm,
                        &int16ToFloat_wasm,
                        &int24ToFloat_wasm,
                        &floatToInt16_wasm,
                        &floatToInt24_wasm,
                        &int32ToFloat_wasm,
                        &floatToInt32_wasm,
                        &int16BEToFloat_wasm,
                        &int24BEToFloat_wasm,
                        &int32BEToFloat_wasm,
                        &floatToInt16BE_wasm,
                        &floatToInt24BE_wasm,
                        &floatToInt32BE_wasm});
#endif

    backends.push_back({&esimd::deinterleave,
                        &esimd::interleave,
                        &esimd::int16ToFloat,
                        &esimd::int24ToFloat,
                        &esimd::floatToInt16,
                        &esimd::floatToInt24,
                        &esimd::int32ToFloat,
                        &esimd::floatToInt32,
                        &esimd::int16BEToFloat,
                        &esimd::int24BEToFloat,
                        &esimd::int32BEToFloat,
                        &esimd::floatToInt16BE,
                        &esimd::floatToInt24BE,
                        &esimd::floatToInt32BE});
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

// Little-endian samples to the format's byte order, or back.
Bytes reordered(Bytes pcm, const PcmFormat& format)
{
    if (format.order == ByteOrder::Big)
        for (auto sample = pcm.begin(); sample != pcm.end();
             sample += format.bytesPerSample)
            std::reverse(sample, sample + format.bytesPerSample);
    return pcm;
}

Bytes toLittleEndianPcm(const Floats& floats, int bytesPerSample)
{
    auto pcm = Bytes {};
    pcm.reserve(floats.size() * static_cast<std::size_t>(bytesPerSample));
    for (auto value: floats)
        appendTopBytes(pcm, fullScale(value), bytesPerSample);
    return pcm;
}

Bytes toPcm(const Floats& floats, const PcmFormat& format)
{
    return reordered(toLittleEndianPcm(floats, format.bytesPerSample), format);
}

float pcmValue(const std::uint8_t* p, int bytesPerSample)
{
    auto value = std::int64_t {0};
    for (int i = 0; i < bytesPerSample; ++i)
        value += static_cast<std::int64_t>(p[i]) << (i * 8);

    const auto range = std::int64_t {1} << (bytesPerSample * 8);
    if (value >= range / 2)
        value -= range;
    return static_cast<float>(static_cast<double>(value)
                              / static_cast<double>(range / 2));
}

Floats fromPcm(const Bytes& pcm, const PcmFormat& format)
{
    const auto samples = reordered(pcm, format);
    auto floats = Floats {};
    for (int i = 0; i < sizeOf(samples); i += format.bytesPerSample)
        floats.push_back(pcmValue(samples.data() + i, format.bytesPerSample));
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
        {
            addStep(floats, step * 256.0);
            addStep(floats, step);
        }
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

Bytes expectedPcm(const PcmFormat& format)
{
    static const auto int16 = toLittleEndianPcm(conversionInputs(), 2);
    static const auto int24 = toLittleEndianPcm(conversionInputs(), 3);
    static const auto int32 = toLittleEndianPcm(conversionInputs(), 4);

    const auto& pcm = format.bytesPerSample == 2   ? int16
                      : format.bytesPerSample == 3 ? int24
                                                   : int32;
    return reordered(pcm, format);
}

void checkFloatsConvert(const PcmFormat& format)
{
    const auto& floats = conversionInputs();
    const auto expected = expectedPcm(format);

    auto pcm = Bytes(expected.size());
    format.fromFloat(floats.data(), pcm.data(), sizeOf(floats));
    check(pcm == expected);
}

void checkRoundTrip(const PcmFormat& format, const Bytes& pcm)
{
    const auto expected = fromPcm(pcm, format);
    auto floats = Floats(expected.size());
    format.toFloat(pcm.data(), floats.data(), sizeOf(floats));
    check(sameBits(floats.data(), expected.data(), sizeOf(floats)));

    auto back = Bytes(pcm.size());
    format.fromFloat(floats.data(), back.data(), sizeOf(floats));
    check(back == toPcm(floats, format));
}

void checkEveryInt16(const PcmFormat& format)
{
    auto pcm = Bytes {};
    for (int sample = 0; sample < 65536; ++sample)
        appendTopBytes(pcm, static_cast<std::int32_t>(sample * 65536u), 2);

    checkRoundTrip(format, reordered(pcm, format));
}

// Around every tie between two floats, for the first and last few floats of each
// binade past 2^24, and random samples.
const std::vector<std::int32_t>& int32Inputs()
{
    static const auto inputs = []
    {
        auto samples =
            std::vector<std::int32_t> {std::numeric_limits<std::int32_t>::min(),
                                       std::numeric_limits<std::int32_t>::min() + 1,
                                       std::numeric_limits<std::int32_t>::max(),
                                       -1,
                                       0,
                                       1};

        for (int shift = 1; shift <= 7; ++shift)
            for (int first: {1 << 23, (1 << 24) - 8})
                for (int mantissa = first; mantissa < first + 8; ++mantissa)
                    for (int offset = -1; offset <= 1; ++offset)
                    {
                        const auto sample =
                            (mantissa << shift) + (1 << (shift - 1)) + offset;
                        samples.push_back(sample);
                        samples.push_back(-sample);
                    }

        auto state = std::uint32_t {0x2545F491u};
        for (int i = 0; i < 1'000'000; ++i)
            samples.push_back(static_cast<std::int32_t>(nextRandom(state)));
        return samples;
    }();
    return inputs;
}

void checkInt32(const PcmFormat& format)
{
    auto pcm = Bytes {};
    for (auto sample: int32Inputs())
        appendTopBytes(pcm, sample, 4);

    checkRoundTrip(format, reordered(pcm, format));
}

void checkEveryInt24(const PcmFormat& format)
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

        const auto samples = reordered(pcm, format);
        format.toFloat(samples.data(), floats.data(), blockSize);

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

void checkGuardedFromPcm(const PcmFormat& format, int count, std::size_t offset)
{
    const auto pcm = someBytes(count * format.bytesPerSample, 77u + count);
    const auto shifted = withGuards(pcm, offset, std::uint8_t {0x5A});
    const auto expected = withGuards(fromPcm(pcm, format), 40, 77.f);

    auto out = Floats(expected.size(), 77.f);
    format.toFloat(shifted.data() + offset, out.data() + 40, count);
    check(sameBits(out.data(), expected.data(), sizeOf(out)));

    auto exact = Floats(static_cast<std::size_t>(count));
    format.toFloat(pcm.data(), exact.data(), count);
    check(sameBits(exact.data(), expected.data() + 40, count));
}

void checkGuardedToPcm(const PcmFormat& format, int count, std::size_t offset)
{
    const auto floats = someFloats(count, 99u + count);
    const auto pcm = toPcm(floats, format);
    const auto guard = 40 + offset;
    const auto expected = withGuards(pcm, guard, std::uint8_t {0x5A});

    auto out = Bytes(expected.size(), std::uint8_t {0x5A});
    format.fromFloat(floats.data(), out.data() + guard, count);
    check(out == expected);

    auto exact = Bytes(pcm.size());
    format.fromFloat(floats.data(), exact.data(), count);
    check(exact == pcm);
}

void checkEveryTail(const PcmFormat& format)
{
    for (int count = 0; count <= 70; ++count)
        for (std::size_t offset = 0; offset < 4; ++offset)
        {
            checkGuardedFromPcm(format, count, offset);
            checkGuardedToPcm(format, count, offset);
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
        for (const auto& format: pcmFormats(fns))
        {
            const auto byteCount = count * format.bytesPerSample;
            format.toFloat(bytesAt(a, byteCount), floatsAt(b, count), count);
            format.fromFloat(floatsAt(a, count), bytesAt(b, byteCount), count);
        }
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

void checkIgnoresFlushToZero(const PcmFormat& format)
{
    const auto& floats = conversionInputs();
    const auto expected = expectedPcm(format);

    auto pcm = Bytes(expected.size());
    {
        const auto mode = esimd::tests::FlushToZero {};
        format.fromFloat(floats.data(), pcm.data(), sizeOf(floats));
    }

    check(pcm == expected);
}

template <class Check>
void onEveryPcmFormat(Check checkFormat)
{
    for (const auto& fns: sampleFormatBackends())
        for (const auto& format: pcmFormats(fns))
            checkFormat(format);
}

template <class Check>
void onEveryPcmFormat(int bytesPerSample, Check checkFormat)
{
    onEveryPcmFormat(
        [&](const PcmFormat& format)
        {
            if (format.bytesPerSample == bytesPerSample)
                checkFormat(format);
        });
}

auto tFloatsConvert = test("ESIMD/floatToPcmMatchesDoublePrecision") = []
{ onEveryPcmFormat(checkFloatsConvert); };

auto tEveryInt16 = test("ESIMD/everyInt16ConvertsExactly") = []
{ onEveryPcmFormat(2, checkEveryInt16); };

auto tEveryInt24 = test("ESIMD/everyInt24ConvertsExactly") = []
{ onEveryPcmFormat(3, checkEveryInt24); };

auto tInt32 = test("ESIMD/int32RoundsToNearestFloat") = []
{ onEveryPcmFormat(4, checkInt32); };

auto tPcmTails =
    test("ESIMD/pcmTailsMatchOracle") = [] { onEveryPcmFormat(checkEveryTail); };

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
{ onEveryPcmFormat(checkIgnoresFlushToZero); };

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

    auto int32 = Bytes(inputs.size() * 4);
    esimd::floatToInt32(inputs.data(), int32.data(), sizeOf(inputs));
    check(int32 == Bytes {0xFF, 0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00,
                          0x00, 0x40, 0xFF, 0xFF, 0xFF, 0x5F, 0xFF, 0xFF, 0xFF, 0xFF,
                          1,    0,    0,    0,    0,    0,    0,    0});

    auto int24BE = Bytes(inputs.size() * 3);
    esimd::floatToInt24BE(inputs.data(), int24BE.data(), sizeOf(inputs));
    check(int24BE == Bytes {0x7F, 0xFF, 0xFF, 0x80, 0x00, 0x00, 0x40,
                            0x00, 0x00, 0x5F, 0xFF, 0xFF, 0xFF, 0xFF,
                            0xFF, 0,    0,    0,    0,    0,    0});
};

auto tInt32KnownValues = test("ESIMD/int32KnownValues") = []
{
    // INT32_MIN, INT32_MAX, 2^24 + 1, 2^25 + 2, 2^25 + 6 and -(2^25 + 6)
    const auto samples = Bytes {0x80, 0x00, 0x00, 0x00, 0x7F, 0xFF, 0xFF, 0xFF,
                                0x01, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00, 0x02,
                                0x02, 0x00, 0x00, 0x06, 0xFD, 0xFF, 0xFF, 0xFA};
    const auto expected =
        Floats {-1.f, 1.f, 0x1p-7f, 0x1p-6f, 0x1.000004p-6f, -0x1.000004p-6f};

    auto floats = Floats(expected.size());
    esimd::int32BEToFloat(samples.data(), floats.data(), sizeOf(floats));
    check(sameBits(floats.data(), expected.data(), sizeOf(floats)));
};
} // namespace
} // namespace SampleFormatTests
