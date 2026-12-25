#pragma once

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

struct MixedWidthKernels
{
    WidthKernels<float> floats;
    WidthKernels<double> doubles;
};

// Called by every export of MixedWidthKernels.
void countKernelExport() noexcept;

} // namespace esimd::tests
