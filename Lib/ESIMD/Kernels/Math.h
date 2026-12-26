#pragma once

#include "../Backend/Scalar.h"

#include <bit>
#include <limits>

// Elementwise exp, exp2, log, log2, log10, sin, cos, tan, atan, tanh, pow and
// atan2, and the faster, less accurate fastSin and fastCos, each written once
// over a backend B. They are built only from lane operations that are correctly rounded IEEE
// single precision (double for log10 and pow) and identical on every ISA --
// add, subtract, multiply, divide, float to double and back, ordered compares,
// bitwise selects, bit casts, integer adds and shifts. No FMA, no reciprocal or
// rsqrt estimate, no min/max (SSE and NEON disagree on NaN), and float-to-int
// conversion only of values already known to be in range. Range reduction and
// polynomial order are fixed here, so every backend computes the same bits, and
// the Scalar backend finishes the remainder of every array.
//
// Every NaN a kernel returns is either the input passed through by a select or
// a constant: a NaN produced by arithmetic has a different sign bit on x86
// than on ARM.
namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

constexpr auto infinity = std::numeric_limits<float>::infinity();
constexpr auto quietNaN = std::bit_cast<float>(0x7FC00000u);
constexpr auto smallestNormal = std::numeric_limits<float>::min();
constexpr auto signBit = std::numeric_limits<std::int32_t>::min();

// exp(x) is finite up to the float below ln(FLT_MAX) and overflows from the
// next one. Below expLowest the result is far under FLT_MIN and flushed.
constexpr auto expHighest = 0x1.62e42ep+6f;
constexpr auto expLowest = -88.f;
constexpr auto exp2Highest = 0x1.fffffep+6f;
constexpr auto exp2Lowest = -127.f;

// ln 2 split so that n * ln2Hi is exact for every |n| <= 128.
constexpr auto log2OfE = 1.44269504088896341f;
constexpr auto ln2Hi = 0.693359375f;
constexpr auto ln2Lo = -2.12194440e-4f;

constexpr auto sqrtHalf = 0.707106781186547524f;

// The sign and exponent bits: a multiple of 2^23, so subtracting it from a
// float's bits leaves the mantissa alone.
constexpr auto exponentField = std::int32_t {-0x00800000};
constexpr auto log2OfEMinusOne = 0.44269504088896340736f;

// pi/2 as five consecutive 9-bit windows of its binary expansion and a
// full-precision tail (residual ~1e-22). No chunk has more than 8 significant
// bits, so every j * chunk is exact for |j| < 2^16; that is what keeps sin, cos
// and tan accurate up to |x| = 2^16, even right next to a multiple of pi/2.
constexpr auto twoOverPi = 0.636619772367581343f;
constexpr auto halfPi1 = 0x1.92p+0f;
constexpr auto halfPi2 = 0x1.f8p-12f;
constexpr auto halfPi3 = 0x1.aap-19f;
constexpr auto halfPi4 = 0x1.1p-30f;
constexpr auto halfPi5 = 0x1.68p-39f;
constexpr auto halfPi6 = 0x1.84698ap-48f;

// Past 2^22 the quadrant no longer fits the rounding trick below; such
// arguments are not reduced at all (sin and tan give 0 and cos gives 1).
constexpr auto sinCosLargest = 0x1p22f;

// pi in three chunks for the fast pair. The first two have 8 and 9 significant
// bits, so j * chunk and both subtractions are exact for |j| < 2^15 (|x| below
// ~102900); only the last subtraction rounds. No chunk is negative: with j = 0
// that would subtract -0 and turn an x of -0 into +0.
constexpr auto oneOverPi = 0.318309886183790672f;
constexpr auto pi1 = 0x1.92p+1f;
constexpr auto pi2 = 0x1.fbp-11f;
constexpr auto pi3 = 0x1.5110b4p-21f;

// pi/2 as the nearest float and what is left of it. Twice each is pi.
constexpr auto halfPiHi = 0x1.921fb6p+0f;
constexpr auto halfPiLo = -0x1.777a5cp-25f;

constexpr auto quietNaNBit = std::int32_t {0x00400000};

// Above this, tanh is 1 to float precision; clamping there also keeps the
// exponential far from overflow.
constexpr auto tanhSaturation = 10.f;
constexpr auto tanhExpThreshold = 0.625f;

constexpr auto log10Of2 = 0x1.34413509f79ffp-2;

// For a t that rounds to a float outside these, 2^t is inf or below FLT_MIN. At
// either one it can fall on both sides.
constexpr auto powHighestExponent = 128.f;
constexpr auto powLowestExponent = -126.f;

// Every float from here up is an even integer.
constexpr auto allEvenFrom = 0x1p24f;

template <class B>
struct Lanes
{
    using F = typename B::F32;
    using I = typename B::I32;
    using D = typename B::F64;

    static F splat(float x) { return F::broadcast(x); }
    static I splatInt(std::int32_t x) { return I::broadcast(x); }

    // c[0] * x^n + ... + c[n], evaluated by Horner's rule in exactly this
    // order, one rounding per multiply and per add.
    template <int N>
    static F horner(F x, const float (&coefficients)[N])
    {
        auto sum = splat(coefficients[0]);
        for (auto k = 1; k < N; ++k)
            sum = sum * x + splat(coefficients[k]);
        return sum;
    }

    // The same polynomial by Horner's rule in x^2 over pairs of coefficients:
    // more multiplies, but only half as many that wait for another.
    template <int N>
    static D pairedHorner(D x, const double (&coefficients)[N])
    {
        const auto x2 = x * x;
        auto sum = D::broadcast(coefficients[0]);
        if constexpr (N % 2 == 0)
            sum = sum * x + D::broadcast(coefficients[1]);

        for (auto k = 2 - N % 2; k < N; k += 2)
            sum = sum * x2
                  + (D::broadcast(coefficients[k]) * x
                     + D::broadcast(coefficients[k + 1]));
        return sum;
    }

    // Round to the nearest integer, ties to even, for |v| < 2^22: adding and
    // subtracting 1.5 * 2^23 pushes the fraction bits out. Two adds on every
    // ISA, independent of the rounding instructions each one has or lacks.
    static F roundToNearest(F v)
    {
        const auto shifter = splat(0x1.8p+23f);
        return (v + shifter) - shifter;
    }

    // The clamp of x to [low, high] by compare and select. A NaN lane lands
    // on `low`, the same on every backend.
    static F clamp(F x, float low, float high)
    {
        const auto lowest = splat(low);
        const auto highest = splat(high);
        const auto aboveLow = F::select(lowest.lessThan(x), x, lowest);
        return F::select(aboveLow.lessThan(highest), aboveLow, highest);
    }

    static I signOf(F x) { return x.bits() & splatInt(signBit); }

    static F abs(F x) { return F::fromBits(x.bits() & splatInt(0x7FFFFFFF)); }

    static F withSign(F magnitude, I sign)
    {
        return F::fromBits(magnitude.bits() | sign);
    }

    static F flipSign(F x, I sign) { return F::fromBits(x.bits() ^ sign); }

    // All-ones where bit `Bit` of n is set.
    template <int Bit>
    static I maskOfBit(I n)
    {
        return n.template shl<31 - Bit>().template shr<31>();
    }

    // 2^n for n in [-126, 127], written straight into the exponent field.
    static F powerOfTwo(I n)
    {
        return F::fromBits((n + splatInt(127)).template shl<23>());
    }

    // v * 2^n for n in [-127, 128]. Two normal factors, so nothing rounds
    // before the final product.
    static F scaleByPowerOfTwo(F v, I n)
    {
        const auto half = n.template shr<1>();
        return (v * powerOfTwo(half)) * powerOfTwo(n - half);
    }

    // Results below FLT_MIN become +0, decided on the value itself, so the
    // answer is the same whether or not the CPU flushes subnormals.
    static F flushSubnormal(F y)
    {
        return F::select(y.lessThan(splat(smallestNormal)), splat(0.f), y);
    }

    // e^x for x in [expLowest, expHighest]: x = n ln2 + r with |r| <= ln2/2,
    // e^r from a degree-7 polynomial, then scaled by 2^n.
    static F expOfClamped(F x)
    {
        const auto n = roundToNearest(x * splat(log2OfE));
        const auto r = (x - n * splat(ln2Hi)) - n * splat(ln2Lo);
        const auto p = horner(r,
                              {1.9875691500e-4f,
                               1.3981999507e-3f,
                               8.3334519073e-3f,
                               4.1665795894e-2f,
                               1.6666665459e-1f,
                               5.0000001201e-1f});
        const auto expR = (p * (r * r) + r) + splat(1.f);
        return scaleByPowerOfTwo(expR, n.truncate());
    }

    // x = 2^exponent * (1 + mantissaMinusOne), with the mantissa in
    // [sqrt(1/2), sqrt(2)) so that log of it stays small near x = 1.
    // Subnormal x is scaled up by 2^23 first. Meaningless for x <= 0, inf and
    // NaN, which the caller patches.
    struct Decomposed
    {
        F mantissaMinusOne;
        F exponent;
    };

    static Decomposed decompose(F x)
    {
        const auto subnormal = x.lessThan(splat(smallestNormal));
        const auto bits = F::select(subnormal, x * splat(0x1p+23f), x).bits();

        // Counted from sqrt(1/2) up, the exponent field changes where the
        // mantissa wraps from sqrt(2) back to sqrt(1/2).
        const auto fromSqrtHalf =
            bits - splatInt(std::bit_cast<std::int32_t>(sqrtHalf));
        const auto exponent =
            fromSqrtHalf.template shr<23>() + (subnormal & splatInt(-23));
        const auto mantissa =
            F::fromBits(bits - (fromSqrtHalf & splatInt(exponentField)));

        return {mantissa - splat(1.f), F::fromInt(exponent)};
    }

    // The log(1 + m) polynomial both logarithms share, without its m^3 factor.
    static F logPolynomial(F m)
    {
        return horner(m,
                      {7.0376836292e-2f,
                       -1.1514610310e-1f,
                       1.1676998740e-1f,
                       -1.2420140846e-1f,
                       1.4249322787e-1f,
                       -1.6668057665e-1f,
                       2.0000714765e-1f,
                       -2.4999993993e-1f,
                       3.3333331174e-1f});
    }

    // The logarithm of 1 + m in double precision: s * P(s^2) with
    // s = m / (m + 2), so |s| <= 0.1716. The coefficients, a fit of
    // log((1 + s) / (1 - s)) / s, set the base.
    template <int N>
    static D wideLog(F m, const double (&coefficients)[N])
    {
        const auto wide = D::widen(m);
        const auto s = wide / (wide + D::broadcast(2.0));
        return s * pairedHorner(s * s, coefficients);
    }

    static F withLogSpecials(F x, F y)
    {
        const auto zero = splat(0.f);
        y = F::select(x.equals(zero), splat(-infinity), y);
        y = F::select(x.lessThan(zero), splat(quietNaN), y);
        y = F::select(x.equals(splat(infinity)), x, y);
        return F::select(x.isNaN(), x, y);
    }
};

template <class B>
struct Exp
{
    using L = Lanes<B>;
    using F = typename L::F;

    static F apply(F x)
    {
        auto y = L::expOfClamped(L::clamp(x, expLowest, expHighest));
        y = L::flushSubnormal(y);
        y = F::select(L::splat(expHighest).lessThan(x), L::splat(infinity), y);
        return F::select(x.isNaN(), x, y);
    }
};

template <class B>
struct Exp2
{
    using L = Lanes<B>;
    using F = typename L::F;

    // 2^x = 2^n * 2^f with n = round(x) and |f| <= 1/2 exact, so an integer
    // x gives exactly 2^x.
    static F apply(F x)
    {
        const auto clamped = L::clamp(x, exp2Lowest, exp2Highest);
        const auto n = L::roundToNearest(clamped);
        const auto f = clamped - n;
        const auto p = L::horner(f,
                                 {1.535336188319500e-4f,
                                  1.339887440266574e-3f,
                                  9.618437357674640e-3f,
                                  5.550332471162809e-2f,
                                  2.402264791363012e-1f,
                                  6.931472028550421e-1f});
        const auto twoToF = f * p + L::splat(1.f);

        auto y = L::flushSubnormal(L::scaleByPowerOfTwo(twoToF, n.truncate()));
        y = F::select(L::splat(exp2Highest).lessThan(x), L::splat(infinity), y);
        return F::select(x.isNaN(), x, y);
    }
};

template <class B>
struct Log
{
    using L = Lanes<B>;
    using F = typename L::F;

    static F apply(F x)
    {
        const auto [m, e] = L::decompose(x);
        const auto m2 = m * m;

        auto y = L::logPolynomial(m) * m * m2;
        y = y + e * L::splat(ln2Lo);
        y = y - L::splat(0.5f) * m2;
        const auto result = (m + y) + e * L::splat(ln2Hi);

        return L::withLogSpecials(x, result);
    }
};

template <class B>
struct Log2
{
    using L = Lanes<B>;
    using F = typename L::F;

    // log2(1 + m) = log(1 + m) * log2(e), with log2(e) split as 1 + 0.4427 so
    // the large terms are added exactly; log2 of a power of two is exact.
    static F apply(F x)
    {
        const auto [m, e] = L::decompose(x);
        const auto m2 = m * m;

        auto y = m * (m2 * L::logPolynomial(m));
        y = y - L::splat(0.5f) * m2;

        auto result = y * L::splat(log2OfEMinusOne);
        result = result + m * L::splat(log2OfEMinusOne);
        result = result + y;
        result = result + m;
        result = result + e;

        return L::withLogSpecials(x, result);
    }
};

template <class B>
struct Log10
{
    using L = Lanes<B>;
    using F = typename L::F;
    using D = typename L::D;

    // In double precision up to the last rounding, whose error is therefore
    // almost the only one: the log10 of a power of ten is exact.
    static F apply(F x)
    {
        const auto [m, e] = L::decompose(x);
        const auto result = D::widen(e) * D::broadcast(log10Of2)
                            + L::wideLog(m,
                                         {0x1.0a28c655a5b5bp-3,
                                          0x1.638ce0d28fbb4p-3,
                                          0x1.287aa18ee5adfp-2,
                                          0x1.bcb7b14d52a9cp-1});

        return L::withLogSpecials(x, result.narrow());
    }
};

template <class B>
struct Pow
{
    using L = Lanes<B>;
    using F = typename L::F;
    using D = typename L::D;

    // |x|^y = 2^(y log2 |x|), with the logarithm and the product in double
    // precision: an error in the exponent grows with the exponent, up to 128
    // times, before it reaches the result. That is all it takes for a positive
    // finite x and a normal result; the other cases, more than a third of the
    // work, are skipped when no lane needs them. They leave the lanes that do
    // not need them as they are, so the bits do not depend on the neighbours.
    static F apply(F x, F y)
    {
        const auto t = wideLog2(L::abs(x)) * D::widen(y);
        const auto exponent = t.narrow();
        const auto result = wideExp2(t, exponent);

        const auto ordinary = L::splat(0.f).lessThan(x)
                              & x.lessThan(L::splat(infinity))
                              & L::splat(powLowestExponent).lessThan(exponent)
                              & exponent.lessThan(L::splat(powHighestExponent));

        return ordinary.allSet() ? result : withSpecials(x, y, exponent, result);
    }

    static F withSpecials(F x, F y, F exponent, F result)
    {
        const auto zero = L::splat(0.f);
        const auto one = L::splat(1.f);
        const auto inf = L::splat(infinity);
        const auto ax = L::abs(x);

        exponent = F::select(ax.equals(zero), y * L::splat(-infinity), exponent);
        exponent = F::select(ax.equals(inf), y * inf, exponent);

        result = withLimits(exponent, result);
        result = F::select(ax.equals(one), one, result);
        result = withSignOfBase(x, y, result);

        result = F::select(y.isNaN(), y, result);
        result = F::select(x.isNaN(), x, result);
        result = F::select(y.equals(zero), one, result);
        return F::select(x.equals(one), one, result);
    }

    // Meaningless for 0, inf and NaN.
    static D wideLog2(F ax)
    {
        const auto [m, e] = L::decompose(ax);
        return D::widen(e)
               + L::wideLog(m,
                            {0x1.5ce42aa8d1c0cp-2,
                             0x1.a58dc78dd320fp-2,
                             0x1.27777f54b0e3dp-1,
                             0x1.ec709d13ae363p-1,
                             0x1.71547652bed21p+1});
    }

    // 2^t = 2^n * 2^r with |r| <= 1/2 (a hair more, since n comes from t rounded
    // to float). Meaningless where `exponent`, the rounded t, is out of range.
    static F wideExp2(D t, F exponent)
    {
        // The rounding of L::roundToNearest, whose intermediate sum also holds
        // n as an integer in its lowest bits.
        const auto shifter = L::splat(0x1.8p+23f);
        const auto shifted = exponent + shifter;
        const auto n = shifted - shifter;

        const auto twoToR = L::pairedHorner(t - D::widen(n),
                                            {0x1.444002f97e4bcp-13,
                                             0x1.5f48c4ea3dfbfp-10,
                                             0x1.3b2a1b6e225bap-7,
                                             0x1.c6aecc5d65ea7p-5,
                                             0x1.ebfbe045f7380p-3,
                                             0x1.62e430d03b580p-1,
                                             1.0})
                                .narrow();

        // Adding n to the exponent field cannot round, so withLimits sees a
        // result below FLT_MIN whether or not the CPU flushes subnormals. One
        // too large has the exponent field of inf and NaN.
        return F::fromBits(twoToR.bits() + shifted.bits().template shl<23>());
    }

    // Overflow to inf and flush to 0.
    static F withLimits(F exponent, F result)
    {
        const auto inf = L::splat(infinity);
        const auto highest = L::splat(powHighestExponent);

        result = F::select(result.lessThan(inf), result, inf);
        result = L::flushSubnormal(result);

        const auto inRange = L::splat(powLowestExponent).lessEqual(exponent)
                             & exponent.lessEqual(highest);
        const auto outOfRange = F::fromBits(inf.bits() & highest.lessThan(exponent));
        return F::select(inRange, result, outOfRange);
    }

    // A negative x, -0 and -inf included, gives a negative result for an odd y,
    // and a finite one below zero gives NaN for a y that is not an integer.
    static F withSignOfBase(F x, F y, F magnitude)
    {
        const auto ay = L::abs(y);
        const auto small =
            F::fromBits(ay.bits() & ay.lessThan(L::splat(allEvenFrom)));
        const auto whole = small.truncate();
        const auto isInteger = F::fromInt(whole).equals(small);
        const auto isOdd = isInteger & L::template maskOfBit<0>(whole);

        const auto result = L::withSign(magnitude, L::signOf(x) & isOdd);

        const auto finiteNegative =
            x.lessThan(L::splat(0.f)) & L::splat(-infinity).lessThan(x);
        const auto undefined = finiteNegative & (isInteger ^ L::splatInt(-1));
        return F::select(undefined, L::splat(quietNaN), result);
    }
};

// The argument reduction of sin, cos and tan: x = j pi/2 + (hi + lo) with
// |hi| <= pi/4 and lo below the last bit of hi. An |x| above sinCosLargest is
// taken as 0.
template <class B>
struct HalfPiReduction
{
    using L = Lanes<B>;
    using F = typename L::F;
    using I = typename L::I;

    static HalfPiReduction of(F x)
    {
        const auto reducible = L::abs(x).lessEqual(L::splat(sinCosLargest));
        const auto reduced = F::select(reducible, x, L::splat(0.f));

        const auto j = L::roundToNearest(reduced * L::splat(twoOverPi));
        return subtract(reduced, j);
    }

    // The first two chunk subtractions are exact; each later one keeps its
    // rounding error in lo (Fast2Sum, error-free here because every j * chunk
    // is exact), so the result is accurate both when it is near pi/4 and when
    // it nearly cancels to zero.
    static HalfPiReduction subtract(F x, F j)
    {
        auto hi = (x - j * L::splat(halfPi1)) - j * L::splat(halfPi2);
        auto lo = L::splat(0.f);

        constexpr float chunks[] = {halfPi3, halfPi4, halfPi5};

        for (const auto chunk: chunks)
        {
            const auto product = j * L::splat(chunk);
            const auto difference = hi - product;
            lo = lo + ((hi - difference) - product);
            hi = difference;
        }

        lo = lo - j * L::splat(halfPi6);
        const auto r = hi + lo;
        return {r, (hi - r) + lo, j.truncate()};
    }

    F hi;
    F lo;
    I quadrant;
};

template <class B, bool Cosine>
struct SinCos
{
    using L = Lanes<B>;
    using F = typename L::F;

    // x = j pi/2 + r with |r| <= pi/4, then the sine or cosine polynomial of r
    // chosen and signed by the quadrant. The low part of r enters each
    // polynomial as its first-order term: sin(r + d) ~ sin r + d cos r and
    // cos(r + d) ~ cos r - d r.
    static F apply(F x)
    {
        auto [r, d, quadrant] = HalfPiReduction<B>::of(x);
        if constexpr (Cosine)
            quadrant = quadrant + L::splatInt(1);

        const auto z = r * r;
        const auto cosR = ((L::horner(z,
                                      {2.443315711809948e-5f,
                                       -1.388731625493765e-3f,
                                       4.166664568298827e-2f})
                                * z * z
                            - L::splat(0.5f) * z)
                           - d * r)
                          + L::splat(1.f);
        const auto sinR =
            r
            + (L::horner(z, {-1.9515295891e-4f, 8.3321608736e-3f, -1.6666654611e-1f})
                   * z * r
               + d * cosR);

        auto y = F::select(L::template maskOfBit<0>(quadrant), cosR, sinR);
        y = L::flipSign(y, L::template maskOfBit<1>(quadrant).template shl<31>());

        if constexpr (!Cosine)
            y = F::select(x.equals(L::splat(0.f)), x, y);

        y = F::select(L::abs(x).equals(L::splat(infinity)), L::splat(quietNaN), y);
        return F::select(x.isNaN(), x, y);
    }
};

template <class B>
using Sin = SinCos<B, false>;

template <class B>
using Cos = SinCos<B, true>;

template <class B>
struct Tan
{
    using L = Lanes<B>;
    using F = typename L::F;

    // x = j pi/2 + r with |r| <= pi/4: tan r for an even j and -1 / tan r for an
    // odd one. The low part d of r enters as d (1 + tan^2 r), whose factor needs
    // only a rough value.
    static F apply(F x)
    {
        const auto [r, d, quadrant] = HalfPiReduction<B>::of(x);

        const auto z = r * r;
        const auto correction = L::horner(z,
                                          {0x1.33e7c6p-7f,
                                           0x1.96847ap-9f,
                                           0x1.9072a0p-6f,
                                           0x1.b5851ep-5f,
                                           0x1.112deap-3f,
                                           0x1.5554dep-2f})
                                    * z * r
                                + d * (L::splat(1.f) + L::splat(1.5f) * z);
        const auto tanR = r + correction;

        auto y = F::select(
            L::template maskOfBit<0>(quadrant), L::splat(-1.f) / tanR, tanR);

        y = F::select(x.equals(L::splat(0.f)), x, y);
        y = F::select(L::abs(x).equals(L::splat(infinity)), L::splat(quietNaN), y);
        return F::select(x.isNaN(), x, y);
    }
};

// atan(q) for a quotient q in [0, 1], added to or subtracted from a multiple of
// pi/2. q joins the multiple first, with its rounding error kept (Fast2Sum), and
// the small rest of atan(q) after it, so only the last sum rounds a large value.
template <class B>
struct ArcTangent
{
    using L = Lanes<B>;
    using F = typename L::F;
    using I = typename L::I;

    static F rest(F q)
    {
        const auto z = q * q;
        return L::horner(z,
                         {0x1.7eb9b6p-9f,
                          -0x1.0c1d6cp-6f,
                          0x1.61f0cap-5f,
                          -0x1.35511cp-4f,
                          0x1.b4deb2p-4f,
                          -0x1.230a94p-3f,
                          0x1.9978ecp-3f,
                          -0x1.5554dcp-2f})
               * z * q;
    }

    // hi + lo + atan(q), or hi + lo - atan(q) where `minus` has the sign bit.
    static F addTo(F hi, F lo, F q, I minus)
    {
        const auto signedQ = L::flipSign(q, minus);
        const auto sum = hi + signedQ;
        const auto error = (hi - sum) + signedQ;
        return sum + (error + (L::flipSign(rest(q), minus) + lo));
    }

    // Splat of `value` where the mask is set and 0 elsewhere.
    static F where(I mask, float value)
    {
        return F::fromBits(mask & L::splat(value).bits());
    }
};

template <class B>
struct Atan
{
    using L = Lanes<B>;
    using F = typename L::F;
    using A = ArcTangent<B>;

    // atan |x| is pi/2 - atan(1 / |x|) above 1.
    static F apply(F x)
    {
        const auto ax = L::abs(x);
        const auto one = L::splat(1.f);
        const auto inverted = one.lessThan(ax);

        const auto q = F::select(inverted, one / ax, ax);
        const auto y = A::addTo(A::where(inverted, halfPiHi),
                                A::where(inverted, halfPiLo),
                                q,
                                inverted & L::splatInt(signBit));

        return F::select(x.isNaN(), x, L::withSign(y, L::signOf(x)));
    }
};

template <class B>
struct Atan2
{
    using L = Lanes<B>;
    using F = typename L::F;
    using A = ArcTangent<B>;

    // The angle of (|x|, |y|) from the nearer axis, whose tangent is the smaller
    // of the two over the larger and so never overflows, then placed in its
    // quadrant. Equal coordinates have the quotient 1, two infinities included,
    // and a zero smaller one has 0, two zeros included.
    static F apply(F y, F x)
    {
        const auto ay = L::abs(y);
        const auto ax = L::abs(x);
        const auto steep = ax.lessThan(ay);
        const auto smaller = F::select(steep, ax, ay);
        const auto larger = F::select(steep, ay, ax);

        const auto quotient =
            F::select(ax.equals(ay), L::splat(1.f), smaller / larger);
        const auto q =
            F::fromBits(quotient.bits() & L::splat(0.f).lessThan(smaller));

        const auto leftward = x.bits().template shr<31>();
        const auto hi =
            F::select(steep, L::splat(halfPiHi), A::where(leftward, 2.f * halfPiHi));
        const auto lo =
            F::select(steep, L::splat(halfPiLo), A::where(leftward, 2.f * halfPiLo));
        const auto angle =
            A::addTo(hi, lo, q, (steep ^ leftward) & L::splatInt(signBit));

        const auto result = L::withSign(angle, L::signOf(y));
        return F::select(y.isNaN(), y, F::select(x.isNaN(), x, result));
    }
};

template <class B, bool Cosine>
struct FastSinCos
{
    using L = Lanes<B>;
    using F = typename L::F;

    // x = j pi + r with |r| <= pi/2 (slightly more for large |x|), then one
    // polynomial of r, negated when j is odd. The polynomials are minimax fits
    // whose rounded results never leave [-1, 1]. sin r is the product r * q(r^2),
    // not a sum with r, so that -0 stays -0.
    static F apply(F x)
    {
        const auto ax = L::abs(x);
        const auto reducible = ax.lessEqual(L::splat(sinCosLargest));
        const auto reduced = F::fromBits(x.bits() & reducible);

        // The rounding of L::roundToNearest, whose intermediate sum also holds
        // j's parity in its lowest bit.
        const auto shifter = L::splat(0x1.8p+23f);
        const auto shifted = reduced * L::splat(oneOverPi) + shifter;
        const auto j = shifted - shifter;
        const auto oddSign = shifted.bits().template shl<31>();

        const auto r =
            ((reduced - j * L::splat(pi1)) - j * L::splat(pi2)) - j * L::splat(pi3);
        const auto y = L::flipSign(polynomial(r), oddSign);

        // Setting the quiet bit turns +-inf into a NaN and leaves a quiet NaN
        // as it was.
        const auto finite = ax.lessThan(L::splat(infinity));
        const auto notANumber = F::fromBits(x.bits() | L::splatInt(quietNaNBit));
        return F::select(finite, y, notANumber);
    }

    static F polynomial(F r)
    {
        const auto z = r * r;

        if constexpr (Cosine)
            return L::horner(z,
                             {0x1.850102p-16f,
                              -0x1.6b374p-10f,
                              0x1.554fa2p-5f,
                              -0x1.ffffd2p-2f,
                              1.f});
        else
            return L::horner(z,
                             {0x1.5da3bep-19f,
                              -0x1.9f6ddep-13f,
                              0x1.110ebap-7f,
                              -0x1.55554cp-3f,
                              1.f})
                   * r;
    }
};

template <class B>
using FastSin = FastSinCos<B, false>;

template <class B>
using FastCos = FastSinCos<B, true>;

template <class B>
struct Tanh
{
    using L = Lanes<B>;
    using F = typename L::F;

    // Odd, so computed on |x| and signed at the end (tanh(-0) = -0). A
    // polynomial below 0.625, 1 - 2 / (e^2|x| + 1) above it.
    static F apply(F x)
    {
        const auto ax = L::abs(x);
        const auto saturation = L::splat(tanhSaturation);
        const auto z = F::select(ax.lessThan(saturation), ax, saturation);

        const auto one = L::splat(1.f);
        const auto viaExp = one - L::splat(2.f) / (L::expOfClamped(z + z) + one);

        const auto z2 = z * z;
        const auto viaPolynomial = L::horner(z2,
                                             {-5.70498872745e-3f,
                                              2.06390887954e-2f,
                                              -5.37397155531e-2f,
                                              1.33314422036e-1f,
                                              -3.33332819422e-1f})
                                       * z2 * z
                                   + z;

        const auto small = z.lessThan(L::splat(tanhExpThreshold));
        const auto y = F::select(small, viaPolynomial, viaExp);
        return F::select(x.isNaN(), x, L::withSign(y, L::signOf(x)));
    }
};

// out[i] = Fn(in[i]). The main loop takes B::F32::lanes floats per step; the
// remainder goes through the Scalar backend, which is also the whole
// algorithm when B is Scalar. `out` may equal `in`.
template <template <class> class Fn, class B>
void mapImpl(const float* in, float* out, int count)
{
    using F = typename B::F32;

    auto i = 0;
    for (; i + F::lanes <= count; i += F::lanes)
        F::store(out + i, Fn<B>::apply(F::load(in + i)));

    if constexpr (F::lanes > 1)
        if (i < count)
            mapImpl<Fn, backend::Scalar>(in + i, out + i, count - i);
}

// out[i] = Fn(a[i], b[i]), the same way. `out` may equal either input.
template <template <class> class Fn, class B>
void mapPairsImpl(const float* a, const float* b, float* out, int count)
{
    using F = typename B::F32;

    auto i = 0;
    for (; i + F::lanes <= count; i += F::lanes)
        F::store(out + i, Fn<B>::apply(F::load(a + i), F::load(b + i)));

    if constexpr (F::lanes > 1)
        if (i < count)
            mapPairsImpl<Fn, backend::Scalar>(a + i, b + i, out + i, count - i);
}

} // namespace
} // namespace esimd::kernels
