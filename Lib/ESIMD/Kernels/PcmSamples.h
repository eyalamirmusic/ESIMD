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

    const auto number = F::fromBits(x.bits() & x.equals(x));
    const auto limited =
        number.clamp(F::broadcast(-1.f), F::broadcast(0x1.fffffep-1f));

    const auto scaled = limited * F::broadcast(0x1p31f);
    const auto rounded = scaled.roundToInt();
    const auto error = scaled - F::fromInt(rounded);
    const auto isOneAbove = (error + F::broadcast(0.5f))
                                .lessThan(limited * F::broadcast(0x1.fffff8p-1f));

    return rounded + isOneAbove;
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
        Format::template store<B>(out, toFullScale<B>(F::load(in + i)));
        out += F::lanes * Format::bytes;
    }

    if constexpr (F::lanes > 1)
        if (i < count)
            floatToPcmImpl<backend::Scalar, Format>(in + i, out, count - i);
}

} // namespace
} // namespace esimd::kernels
