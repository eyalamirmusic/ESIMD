#include "../ESIMD.h"
#include "../Common.h"

#include <algorithm>

// Elementwise float-array primitives. These are plain loops that the compiler
// auto-vectorizes to the module's target ISA at -O3 (SSE2 on x86-64, NEON on
// arm64). They are memory-bandwidth-bound, so a runtime-dispatched AVX2 variant
// would add essentially nothing (the same lesson as swapRedBlue at ~1.0x); a
// wider, dispatched path can be introduced later if a compute-bound primitive
// needs it. Being elementwise, the results are deterministic on every build.
//
// multiplyAdd is intentionally non-fused (the module is built -ffp-contract=off),
// keeping it consistent with the bit-exact image kernels.
//
// A vectorized loop starts with a runtime overlap check, and compilers send an
// input that equals `out` to the scalar loop. So each overload of `map` first
// rewrites equal pointers as one, leaving the check only pointers that differ.
// A partial overlap still fails the check and runs in element order. The index
// is pointer-wide because cl sign-extends an int one on every pass.
namespace esimd
{
namespace
{

template <class Op>
void map(Op op, const float* a, float* out, int count)
{
    if (a == out)
        for (std::ptrdiff_t i = 0; i < count; ++i)
            out[i] = op(out[i]);
    else
        for (std::ptrdiff_t i = 0; i < count; ++i)
            out[i] = op(a[i]);
}

template <class Op>
void map(Op op, const float* a, const float* b, float* out, int count)
{
    if (a == b)
        map([op](float x) { return op(x, x); }, a, out, count);
    else if (a == out)
        for (std::ptrdiff_t i = 0; i < count; ++i)
            out[i] = op(out[i], b[i]);
    else if (b == out)
        for (std::ptrdiff_t i = 0; i < count; ++i)
            out[i] = op(a[i], out[i]);
    else
        for (std::ptrdiff_t i = 0; i < count; ++i)
            out[i] = op(a[i], b[i]);
}

template <class Op>
void map(
    Op op, const float* a, const float* b, const float* c, float* out, int count)
{
    if (a == b)
        map([op](float x, float z) { return op(x, x, z); }, a, c, out, count);
    else if (a == c)
        map([op](float x, float y) { return op(x, y, x); }, a, b, out, count);
    else if (b == c)
        map([op](float x, float y) { return op(x, y, y); }, a, b, out, count);
    else if (a == out)
        for (std::ptrdiff_t i = 0; i < count; ++i)
            out[i] = op(out[i], b[i], c[i]);
    else if (b == out)
        for (std::ptrdiff_t i = 0; i < count; ++i)
            out[i] = op(a[i], out[i], c[i]);
    else if (c == out)
        for (std::ptrdiff_t i = 0; i < count; ++i)
            out[i] = op(a[i], b[i], out[i]);
    else
        for (std::ptrdiff_t i = 0; i < count; ++i)
            out[i] = op(a[i], b[i], c[i]);
}

} // namespace

void add(const float* a, const float* b, float* out, int count)
{
    map([](float x, float y) { return x + y; }, a, b, out, count);
}

void subtract(const float* a, const float* b, float* out, int count)
{
    map([](float x, float y) { return x - y; }, a, b, out, count);
}

void multiply(const float* a, const float* b, float* out, int count)
{
    map([](float x, float y) { return x * y; }, a, b, out, count);
}

void multiplyByScalar(const float* a, float scalar, float* out, int count)
{
    map([scalar](float x) { return x * scalar; }, a, out, count);
}

void multiplyAdd(
    const float* a, const float* b, const float* c, float* out, int count)
{
    map([](float x, float y, float z) { return x * y + z; }, a, b, c, out, count);
}

void multiplyAdd(const float* a, float b, const float* c, float* out, int count)
{
    map([b](float x, float z) { return x * b + z; }, a, c, out, count);
}

void lerp(const float* a, const float* b, float t, float* out, int count)
{
    map([t](float x, float y) { return x + t * (y - x); }, a, b, out, count);
}

// The reductions below keep four independent accumulators in a fixed
// interleave: the explicit reassociation is what lets the compiler map them
// onto vector lanes without fast-math, while keeping the accumulation order
// (and therefore the result) identical on every build.

double sumOfSquares(const float* a, int count)
{
    auto acc0 = 0.0;
    auto acc1 = 0.0;
    auto acc2 = 0.0;
    auto acc3 = 0.0;

    auto i = 0;
    for (; i + 4 <= count; i += 4)
    {
        acc0 += (double) a[i + 0] * (double) a[i + 0];
        acc1 += (double) a[i + 1] * (double) a[i + 1];
        acc2 += (double) a[i + 2] * (double) a[i + 2];
        acc3 += (double) a[i + 3] * (double) a[i + 3];
    }

    for (; i < count; ++i)
        acc0 += (double) a[i] * (double) a[i];

    return (acc0 + acc1) + (acc2 + acc3);
}

float peakAbs(const float* a, int count)
{
    auto max0 = 0.f;
    auto max1 = 0.f;
    auto max2 = 0.f;
    auto max3 = 0.f;

    auto i = 0;
    for (; i + 4 <= count; i += 4)
    {
        max0 = std::max(max0, std::abs(a[i + 0]));
        max1 = std::max(max1, std::abs(a[i + 1]));
        max2 = std::max(max2, std::abs(a[i + 2]));
        max3 = std::max(max3, std::abs(a[i + 3]));
    }

    for (; i < count; ++i)
        max0 = std::max(max0, std::abs(a[i]));

    return std::max(std::max(max0, max1), std::max(max2, max3));
}

} // namespace esimd
