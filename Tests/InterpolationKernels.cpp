#include "InterpolationKernels.h"

#include <ESIMD/KernelTiers.h>
#include <ESIMD/Vector.h>

#include <array>
#include <cstdint>

namespace esimd::bench
{

namespace
{

using Taps = std::array<F32, 4>;

struct Points
{
    alignas(64) std::int32_t indices[F32::lanes];
    F32 fraction;
};

void interpolateScalar(const float* source,
                       int size,
                       const double* positions,
                       float* out,
                       int count) noexcept
{
    for (auto i = 0; i < count; ++i)
    {
        const auto x = positions[i] * (size - 1);
        const auto k = static_cast<int>(x);
        const auto t = static_cast<float>(x - k);

        const auto v0 = source[k - 1];
        const auto v1 = source[k];
        const auto v2 = source[k + 1];
        const auto v3 = source[k + 2];

        out[i] = 0.5f
                 * (2.f * v1 + (-v0 + v2) * t
                    + (2.f * v0 - 5.f * v1 + 4.f * v2 - v3) * t * t
                    + (-v0 + 3.f * v1 - 3.f * v2 + v3) * t * t * t);
    }
}

// interpolateScalar's polynomial in Horner form, so the last bits differ.
F32 catmullRom(const Taps& v, F32 t)
{
    const auto two = F32::broadcast(2.f);
    const auto three = F32::broadcast(3.f);
    const auto four = F32::broadcast(4.f);
    const auto five = F32::broadcast(5.f);

    const auto constant = two * v[1];
    const auto linear = v[2] - v[0];
    const auto square = (two * v[0] - v[3]).fnma(five, v[1]).fma(four, v[2]);
    const auto cube = (v[3] - v[0]).fma(three, v[1] - v[2]);

    const auto sum = constant.fma(t, linear.fma(t, square.fma(t, cube)));
    return F32::broadcast(0.5f) * sum;
}

// The comparison: vector arithmetic, with every index handled by scalar code.
struct ScalarLookup
{
    static Points locate(const double* positions, F64 scale)
    {
        alignas(64) double x[F32::lanes];
        for (auto i = 0; i < F32::lanes; i += F64::lanes)
            F64::store(x + i, F64::load(positions + i) * scale);

        auto points = Points {};
        alignas(64) float fraction[F32::lanes];
        for (auto i = 0; i < F32::lanes; ++i)
        {
            points.indices[i] = static_cast<std::int32_t>(x[i]);
            fraction[i] = static_cast<float>(x[i] - points.indices[i]);
        }
        points.fraction = F32::load(fraction);
        return points;
    }

    static Taps load(const float* base, const std::int32_t* offsets)
    {
        if constexpr (F32::lanes == 4)
        {
            auto rows = std::array<F32, F32::lanes> {};
            for (auto i = 0; i < F32::lanes; ++i)
                rows[i] = F32::load(base + offsets[i]);
            transpose(rows);
            return {rows[0], rows[1], rows[2], rows[3]};
        }
        else
        {
            alignas(64) float staging[4 * F32::lanes];
            for (auto i = 0; i < F32::lanes; ++i)
                for (auto tap = 0; tap < 4; ++tap)
                    staging[4 * i + tap] = base[offsets[i] + tap];

            const auto a = F32::load(staging);
            const auto b = F32::load(staging + F32::lanes);
            const auto c = F32::load(staging + 2 * F32::lanes);
            const auto d = F32::load(staging + 3 * F32::lanes);
            const auto abEven = F32::deinterleaveEven(a, b);
            const auto abOdd = F32::deinterleaveOdd(a, b);
            const auto cdEven = F32::deinterleaveEven(c, d);
            const auto cdOdd = F32::deinterleaveOdd(c, d);
            return {F32::deinterleaveEven(abEven, cdEven),
                    F32::deinterleaveEven(abOdd, cdOdd),
                    F32::deinterleaveOdd(abEven, cdEven),
                    F32::deinterleaveOdd(abOdd, cdOdd)};
        }
    }
};

struct VectorLookup
{
    static Points locate(const double* positions, F64 scale)
    {
        auto points = Points {};
        alignas(64) double wide[F32::lanes];
        for (auto i = 0; i < F32::lanes; i += F64::lanes)
        {
            const auto x = F64::load(positions + i) * scale;
            F64::storeTruncated(points.indices + i, x);
            F64::store(wide + i, x - F64::truncate(x));
        }

        // Compilers turn this loop into the vector conversion.
        alignas(64) float fraction[F32::lanes];
        for (auto i = 0; i < F32::lanes; ++i)
            fraction[i] = static_cast<float>(wide[i]);
        points.fraction = F32::load(fraction);
        return points;
    }

    static Taps load(const float* base, const std::int32_t* offsets)
    {
        return loadFours(base, offsets);
    }
};

template <typename Lookup>
void interpolate(const float* source,
                 int size,
                 const double* positions,
                 float* out,
                 int count) noexcept
{
    const auto scale = F64::broadcast(size - 1);

    auto i = 0;
    for (; i + F32::lanes <= count; i += F32::lanes)
    {
        const auto points = Lookup::locate(positions + i, scale);
        const auto taps = Lookup::load(source - 1, points.indices);
        F32::store(out + i, catmullRom(taps, points.fraction));
    }

    interpolateScalar(source, size, positions + i, out + i, count - i);
}

} // namespace

} // namespace esimd::bench

namespace esimd
{

bench::InterpolationKernels
    exportKernel(KernelFor<bench::InterpolationKernels, ThisTier>) noexcept
{
    return {F32::lanes,
            &bench::interpolateScalar,
            &bench::interpolate<bench::ScalarLookup>,
            &bench::interpolate<bench::VectorLookup>};
}

} // namespace esimd
