#pragma once

#include "../Backend/Scalar.h"

#include <limits>

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

// IEEE binary16 values in the low 16 bits of 32-bit lanes, converted with integer
// arithmetic. Every float operation here has a normal or zero result, so nothing
// depends on the CPU's flush-to-zero mode.
template <class B>
struct HalfLanes
{
    using F = typename B::F32;
    using I = typename B::I32;
    using U = typename B::U32;

    static constexpr std::int32_t halfInfinity = 0x7c00;
    static constexpr std::int32_t leastNormalHalf = 0x38800000;
    static constexpr std::int32_t rebias = 0x38000000;
    static constexpr std::int32_t floatInfinity = 0x7f800000;

    // 65520, the tie between the greatest half and infinity.
    static constexpr std::int32_t overflow = 0x477ff000;

    static HalfLanes load(const std::uint16_t* p)
    {
        return {I::fromUnsigned(
            U::loadHalves(reinterpret_cast<const std::uint8_t*>(p)))};
    }

    // The upper 16 bits of each word are ignored.
    static HalfLanes load(const std::uint32_t* p)
    {
        return {I::fromUnsigned(U::load(reinterpret_cast<const std::uint8_t*>(p)))};
    }

    static void store(std::uint16_t* p, HalfLanes a)
    {
        U::storeHalves(reinterpret_cast<std::uint8_t*>(p), a.v.asUnsigned());
    }

    F widen() const
    {
        const auto magnitude = v & splat(0x7fff);
        const auto sign = v.template shl<16>() & splat(signBit);

        const auto subnormal = F::fromInt(magnitude) * F::broadcast(0x1p-24f);
        const auto rebiased = magnitude.template shl<13>() + splat(rebias);
        const auto notFinite = below(splat(halfInfinity - 1), magnitude);
        const auto normal = rebiased + (notFinite & splat(rebias));

        const auto isSubnormal = below(magnitude, splat(0x400));
        const auto widened =
            F::select(isSubnormal, subnormal, F::fromBits(normal)).bits();
        return F::fromBits(sign | widened);
    }

    static HalfLanes narrow(F value)
    {
        const auto bits = value.bits();
        const auto magnitude = magnitudeOf(bits);
        const auto sign = bits.template shr<16>() & splat(0x8000);

        const auto subnormal = subnormalSum(magnitude).bits() - splat(0x3f000000);
        const auto normal =
            roundAtBit13(magnitude - splat(rebias)).template shr<13>();
        const auto payload =
            splat(0x200) | (magnitude.template shr<13>() & splat(0x3ff));
        const auto special = splat(halfInfinity) | (isNaN(magnitude) & payload);

        return {sign | selectRange(magnitude, subnormal, normal, special)};
    }

    // narrow(value).widen(), without the way through 16 bits.
    static F round(F value)
    {
        const auto bits = value.bits();
        const auto magnitude = magnitudeOf(bits);
        const auto sign = bits & splat(signBit);

        const auto subnormal = (subnormalSum(magnitude) - F::broadcast(0.5f)).bits();
        const auto normal = roundAtBit13(magnitude) & splat(keptBits);
        const auto payload = splat(0x400000) | (magnitude & splat(keptBits));
        const auto special = splat(floatInfinity) | (isNaN(magnitude) & payload);

        return F::fromBits(sign
                           | selectRange(magnitude, subnormal, normal, special));
    }

    I v;
    static constexpr int lanes = F::lanes;

private:
    static constexpr auto signBit = std::numeric_limits<std::int32_t>::min();
    static constexpr std::int32_t keptBits = 0x7fffe000;

    static I splat(std::int32_t x) { return I::broadcast(x); }

    // Neither side may be negative.
    static I below(I a, I b) { return (a - b).template shr<31>(); }

    static I magnitudeOf(I floatBits) { return floatBits & splat(0x7fffffff); }
    static I isNaN(I magnitude) { return below(splat(floatInfinity), magnitude); }

    // For a magnitude below 2^-14 the low bits of the sum count units of 2^-24,
    // rounded to nearest even by the addition.
    static F subnormalSum(I magnitude)
    {
        return F::fromBits(magnitude) + F::broadcast(0.5f);
    }

    // Rounds to nearest even at bit 13. The bits below it are not cleared.
    static I roundAtBit13(I bits)
    {
        return bits + splat(0xfff) + (bits.template shr<13>() & splat(1));
    }

    static I selectRange(I magnitude, I subnormal, I normal, I special)
    {
        const auto isSubnormal = below(magnitude, splat(leastNormalHalf));
        const auto isFinite = below(magnitude, splat(overflow));
        const auto finite =
            F::select(isSubnormal, F::fromBits(subnormal), F::fromBits(normal));
        return F::select(isFinite, finite, F::fromBits(special)).bits();
    }
};

// The backends whose instruction set always includes conversions do them there.
template <class B>
concept HasHardwareHalves = requires { typename B::Halves; };

template <class B>
struct HalvesOf
{
    using Type = HalfLanes<B>;
};

template <HasHardwareHalves B>
struct HalvesOf<B>
{
    using Type = typename B::Halves;
};

// out[i] = the half in in[i], where In is std::uint16_t, or std::uint32_t with the
// half in the low bits. Words may be widened in place.
template <class B, class In>
void widenHalvesImpl(const In* in, float* out, int count)
{
    using F = typename B::F32;
    using Halves = typename HalvesOf<B>::Type;

    auto i = 0;
    for (; i + F::lanes <= count; i += F::lanes)
        F::store(out + i, Halves::load(in + i).widen());

    if constexpr (F::lanes > 1)
        if (i < count)
            widenHalvesImpl<backend::Scalar>(in + i, out + i, count - i);
}

template <class B>
void narrowToHalvesImpl(const float* in, std::uint16_t* out, int count)
{
    using F = typename B::F32;
    using Halves = typename HalvesOf<B>::Type;

    auto i = 0;
    for (; i + F::lanes <= count; i += F::lanes)
        Halves::store(out + i, Halves::narrow(F::load(in + i)));

    if constexpr (F::lanes > 1)
        if (i < count)
            narrowToHalvesImpl<backend::Scalar>(in + i, out + i, count - i);
}

// `out` may equal `in`.
template <class B>
void roundToHalvesImpl(const float* in, float* out, int count)
{
    using F = typename B::F32;
    using Halves = typename HalvesOf<B>::Type;

    auto i = 0;
    for (; i + F::lanes <= count; i += F::lanes)
        F::store(out + i, Halves::round(F::load(in + i)));

    if constexpr (F::lanes > 1)
        if (i < count)
            roundToHalvesImpl<backend::Scalar>(in + i, out + i, count - i);
}

} // namespace
} // namespace esimd::kernels
