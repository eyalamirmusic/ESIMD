#pragma once

namespace esimd::bench
{

// Catmull-Rom interpolation of source at positions[i] * (size - 1). The sample
// before each point and the two after it must be in range.
using InterpolateFn = void (*)(const float* source,
                               int size,
                               const double* positions,
                               float* out,
                               int count) noexcept;

struct InterpolationKernels
{
    int lanes;
    InterpolateFn scalar;

    // Vector arithmetic over samples looked up in scalar code, and over samples
    // looked up with F64::storeTruncated, F64::truncate and loadFours.
    InterpolateFn scalarLookup;
    InterpolateFn vectorLookup;
};

} // namespace esimd::bench
