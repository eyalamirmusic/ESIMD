#pragma once

#include <cstdint>

namespace esimd::tests
{

// One set of kernels over <ESIMD/Vector.h>, compiled at some width.
template <typename Sample>
struct WidthKernels
{
    int lanes;

    // ((a + b) * c - a) + a * b
    void (*combine)(const Sample* a,
                    const Sample* b,
                    const Sample* c,
                    Sample* out,
                    int count) noexcept;
    Sample (*sum)(const Sample* in, int count) noexcept;
    void (*reverse)(const Sample* in, Sample* out, int count) noexcept;
    void (*interleave)(const Sample* a,
                       const Sample* b,
                       Sample* out,
                       int count) noexcept;

    // In place, on lanes rows of lanes values.
    void (*transpose)(Sample* square) noexcept;
};

// Every count is a multiple of the lanes of an F32.
struct ConversionKernels
{
    void (*truncate)(const double* in, double* out, int count) noexcept;
    void (*storeTruncated)(const double* in, std::int32_t* out, int count) noexcept;

    // Element j of the group at offsets[i] goes to out[j * count + i].
    void (*loadFours)(const float* base,
                      const std::int32_t* offsets,
                      float* out,
                      int count) noexcept;
};

struct MixedWidthKernels
{
    WidthKernels<float> floats;
    WidthKernels<double> doubles;
    ConversionKernels conversions;
};

// Called by every export of MixedWidthKernels.
void countKernelExport() noexcept;

} // namespace esimd::tests
