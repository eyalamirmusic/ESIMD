#pragma once

#include "../Backend/Scalar.h"

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

struct Pcm16
{
    static constexpr int bytes = 2;

    // How many samples must be left for a vector of `lanes` of them.
    static constexpr int samplesNeeded(int lanes) { return lanes; }

    template <class B>
    static typename B::I32 load(const std::uint8_t* p)
    {
        return B::Pcm::load16(p);
    }

    template <class B>
    static void store(std::uint8_t* p, typename B::I32 a)
    {
        B::Pcm::store16(p, a);
    }
};

struct Pcm24
{
    static constexpr int bytes = 3;

    // Two more samples cover the four bytes that a SIMD load or store may touch
    // past its own.
    static constexpr int samplesNeeded(int lanes)
    {
        return lanes > 1 ? lanes + 2 : lanes;
    }

    template <class B>
    static typename B::I32 load(const std::uint8_t* p)
    {
        return B::Pcm::load24(p);
    }

    template <class B>
    static void store(std::uint8_t* p, typename B::I32 a)
    {
        B::Pcm::store24(p, a);
    }
};

struct Pcm32
{
    static constexpr int bytes = 4;
    static constexpr int samplesNeeded(int lanes) { return lanes; }

    template <class B>
    static typename B::I32 load(const std::uint8_t* p)
    {
        return B::Pcm::load32(p);
    }

    template <class B>
    static void store(std::uint8_t* p, typename B::I32 a)
    {
        B::Pcm::store32(p, a);
    }
};

// The same samples with their bytes in the opposite order. Swapping a whole lane
// leaves the sample in the lower bits, below the ones that hold no sample.
template <class Format>
struct BigEndian
{
    static constexpr int bytes = Format::bytes;
    static constexpr int emptyBits = 32 - bytes * 8;

    static constexpr int samplesNeeded(int lanes)
    {
        return Format::samplesNeeded(lanes);
    }

    template <class B>
    static typename B::I32 load(const std::uint8_t* p)
    {
        const auto swapped = Format::template load<B>(p).swapBytes();
        if constexpr (emptyBits > 0)
            return swapped.template shl<emptyBits>();
        else
            return swapped;
    }

    template <class B>
    static void store(std::uint8_t* p, typename B::I32 a)
    {
        if constexpr (emptyBits > 0)
            Format::template store<B>(p, a.template shr<emptyBits>().swapBytes());
        else
            Format::template store<B>(p, a.swapBytes());
    }
};

// `x` limited to [-1, high], with NaN taken as 0.
template <class B>
typename B::F32 limitToFullScale(typename B::F32 x, float high)
{
    using F = typename B::F32;

    const auto number = F::fromBits(x.bits() & x.equals(x));
    return number.clamp(F::broadcast(-1.f), F::broadcast(high));
}

// The 32-bit sample defined in ESIMD.h. At -1 the product is one step short.
template <class B>
typename B::I32 toEveryBitOfFullScale(typename B::F32 x)
{
    using F = typename B::F32;
    using D = typename B::F64;

    const auto limited = limitToFullScale<B>(x, 1.f);
    const auto product = D::widen(limited) * D::broadcast(2147483647.0);
    return product.roundToInt() + limited.lessEqual(F::broadcast(-1.f));
}

// An int32 with the same upper 24 bits as nearbyint(2147483647.0 * x), for x limited
// to [-1, 1) and NaN taken as 0, without going through double precision.
//
// 2147483647 * x is scaled - x, where scaled = 2^31 * x is exact. Subtracting x can
// only change the upper bits in two ways: past 0.5 it takes a whole step off a
// positive value, and it breaks a tie downwards. Both show as a rounding error below
// x - 0.5. The double product itself rounds up to a tie at x = 0.5 + 2^-23, so there
// the step must stay: scaling x by 1 - 2^-22 puts that one float back at 0.5.
template <class B>
typename B::I32 toFullScale(typename B::F32 x)
{
    using F = typename B::F32;

    const auto limited = limitToFullScale<B>(x, 0x1.fffffep-1f);
    const auto scaled = limited * F::broadcast(0x1p31f);
    const auto rounded = scaled.roundToInt();
    const auto error = scaled - F::fromInt(rounded);
    const auto isOneAbove = (error + F::broadcast(0.5f))
                                .lessThan(limited * F::broadcast(0x1.fffff8p-1f));

    return rounded + isOneAbove;
}

template <class B, class Format>
typename B::I32 toSample(typename B::F32 x)
{
    if constexpr (Format::bytes == 4)
        return toEveryBitOfFullScale<B>(x);
    else
        return toFullScale<B>(x);
}

template <class B, class Format>
void pcmToFloatImpl(const std::uint8_t* in, float* out, int count)
{
    using F = typename B::F32;

    auto i = 0;
    for (; count - i >= Format::samplesNeeded(F::lanes); i += F::lanes)
    {
        const auto samples = Format::template load<B>(in);
        F::store(out + i, F::fromInt(samples) * F::broadcast(0x1p-31f));
        in += F::lanes * Format::bytes;
    }

    if constexpr (F::lanes > 1)
        if (i < count)
            pcmToFloatImpl<backend::Scalar, Format>(in, out + i, count - i);
}

template <class B, class Format>
void floatToPcmImpl(const float* in, std::uint8_t* out, int count)
{
    using F = typename B::F32;

    auto i = 0;
    for (; count - i >= Format::samplesNeeded(F::lanes); i += F::lanes)
    {
        Format::template store<B>(out, toSample<B, Format>(F::load(in + i)));
        out += F::lanes * Format::bytes;
    }

    if constexpr (F::lanes > 1)
        if (i < count)
            floatToPcmImpl<backend::Scalar, Format>(in + i, out, count - i);
}

} // namespace
} // namespace esimd::kernels
