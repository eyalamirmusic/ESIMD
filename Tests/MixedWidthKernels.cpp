#include "MixedWidth.h"

#include <ESIMD/KernelTiers.h>
#include <ESIMD/Vector.h>

#include <array>

namespace esimd::tests
{

// Unnamed so that each compile of this file owns its copy, at its own width.
namespace
{

template <typename V, typename Sample>
void combine(const Sample* a,
             const Sample* b,
             const Sample* c,
             Sample* out,
             int count) noexcept
{
    const auto combined = [](V x, V y, V z) { return ((x + y) * z - x).fma(x, y); };

    auto i = 0;
    for (; i + V::lanes <= count; i += V::lanes)
        V::store(out + i, combined(V::load(a + i), V::load(b + i), V::load(c + i)));

    const auto rest = count - i;
    const auto tail = combined(esimd::loadPartial(a + i, rest),
                               esimd::loadPartial(b + i, rest),
                               esimd::loadPartial(c + i, rest));
    esimd::storePartial(out + i, tail, rest);
}

template <typename V, typename Sample>
Sample sum(const Sample* in, int count) noexcept
{
    auto total = V::zero();

    auto i = 0;
    for (; i + V::lanes <= count; i += V::lanes)
        total += V::load(in + i);

    total += esimd::loadPartial(in + i, count - i);
    return total.reduceAdd();
}

template <typename V, typename Sample>
void reverse(const Sample* in, Sample* out, int count) noexcept
{
    auto i = 0;
    for (; i + V::lanes <= count; i += V::lanes)
        V::store(out + count - i - V::lanes, V::load(in + i).reverse());

    for (; i < count; ++i)
        out[count - 1 - i] = in[i];
}

template <typename V, typename Sample>
void interleave(const Sample* a, const Sample* b, Sample* out, int count) noexcept
{
    auto i = 0;
    for (; i + V::lanes <= count; i += V::lanes)
    {
        const auto x = V::load(a + i);
        const auto y = V::load(b + i);
        V::store(out + 2 * i, V::interleaveLow(x, y));
        V::store(out + 2 * i + V::lanes, V::interleaveHigh(x, y));
    }

    for (; i < count; ++i)
    {
        out[2 * i] = a[i];
        out[2 * i + 1] = b[i];
    }
}

template <typename V, typename Sample>
void transpose(Sample* square) noexcept
{
    auto rows = std::array<V, V::lanes> {};

    auto* source = square;
    for (auto& row: rows)
    {
        row = V::load(source);
        source += V::lanes;
    }

    esimd::transpose(rows);

    auto* target = square;
    for (const auto& row: rows)
    {
        V::store(target, row);
        target += V::lanes;
    }
}

void truncate(const double* in, double* out, int count) noexcept
{
    for (auto i = 0; i < count; i += F64::lanes)
        F64::store(out + i, F64::truncate(F64::load(in + i)));
}

void storeTruncated(const double* in, std::int32_t* out, int count) noexcept
{
    for (auto i = 0; i < count; i += F64::lanes)
        F64::storeTruncated(out + i, F64::load(in + i));
}

void loadFours(const float* base,
               const std::int32_t* offsets,
               float* out,
               int count) noexcept
{
    for (auto i = 0; i < count; i += F32::lanes)
    {
        auto* target = out + i;
        for (const auto& elements: esimd::loadFours(base, offsets + i))
        {
            F32::store(target, elements);
            target += count;
        }
    }
}

template <typename V, typename Sample>
WidthKernels<Sample> makeWidthKernels() noexcept
{
    return {V::lanes,
            &combine<V, Sample>,
            &sum<V, Sample>,
            &reverse<V, Sample>,
            &interleave<V, Sample>,
            &transpose<V, Sample>};
}

} // namespace

} // namespace esimd::tests

namespace esimd
{

tests::MixedWidthKernels
    exportKernel(KernelFor<tests::MixedWidthKernels, ThisTier>) noexcept
{
    tests::countKernelExport();

    return {tests::makeWidthKernels<F32, float>(),
            tests::makeWidthKernels<F64, double>(),
            {&tests::truncate, &tests::storeTruncated, &tests::loadFours}};
}

} // namespace esimd
