#pragma once

#include "Bits.h"
#include "Contraction.h"

#include <limits>

// The Scalar backend is the reference implementation of the primitive set:
// SIMD backends mirror it lane-for-lane, the swap kernel's width-remainder tail
// runs through it, and it is the oracle SIMD kernels are validated against.
namespace esimd::backend
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

struct Scalar
{
    // A natural-width vector of byte lanes (one lane here). The comparisons
    // yield 0xFF for true and 0x00 for false, the way the SIMD backends do.
    struct U8
    {
        U8 operator&(U8 o) const { return {static_cast<std::uint8_t>(v & o.v)}; }
        U8 operator|(U8 o) const { return {static_cast<std::uint8_t>(v | o.v)}; }
        U8 operator~() const { return {static_cast<std::uint8_t>(~v)}; }

        U8 equals(U8 o) const
        {
            return {static_cast<std::uint8_t>(v == o.v ? 0xFF : 0x00)};
        }

        // Unsigned this < o.
        U8 lessThan(U8 o) const
        {
            return {static_cast<std::uint8_t>(v < o.v ? 0xFF : 0x00)};
        }

        static U8 broadcast(std::uint8_t x) { return {x}; }
        static U8 load(const std::uint8_t* p) { return {*p}; }
        static void store(std::uint8_t* p, U8 a) { *p = a.v; }

        // The next `lanes` bytes of a row halved with a 2x2 box: each is
        // (a + b + c + d + 2) / 4 over a byte of the left pixel and the same byte
        // of the right one, PixelBytes later, in both rows. A vector holds whole
        // blocks, so it reads 2 * lanes bytes of each row; this lane reads the
        // first byte of a block.
        template <int PixelBytes>
        static U8 averageBlocks(const std::uint8_t* top, const std::uint8_t* bottom)
        {
            const auto sum =
                top[0] + top[PixelBytes] + bottom[0] + bottom[PixelBytes];
            return {static_cast<std::uint8_t>((sum + 2) / 4)};
        }

        // One bit per lane, set where the lane is all-ones. The lanes must be
        // comparison results (all-ones or all-zeros).
        std::uint32_t bitmask() const { return v >> 7; }

        std::uint8_t v;
        static constexpr int lanes = 1;
    };

    // A natural-width vector of unsigned 32-bit lanes (one lane here).
    struct U32
    {
        U32 operator&(U32 o) const { return {v & o.v}; }
        U32 operator|(U32 o) const { return {v | o.v}; }
        U32 operator^(U32 o) const { return {v ^ o.v}; }

        template <int N>
        U32 shl() const
        {
            return {v << N};
        }

        template <int N>
        U32 shr() const
        {
            return {v >> N};
        }

        // The smaller of each pair of unsigned bytes, four to a lane.
        U32 minBytes(U32 o) const
        {
            auto smaller = std::uint32_t {0};
            for (auto shift = 0; shift < 32; shift += 8)
            {
                const auto a = (v >> shift) & 0xFFu;
                const auto b = (o.v >> shift) & 0xFFu;
                smaller |= (a < b ? a : b) << shift;
            }
            return {smaller};
        }

        // The low 16 bits of each product of unsigned 16-bit halves, two to a lane.
        U32 multiplyHalves(U32 o) const
        {
            const auto low = ((v & 0xFFFFu) * (o.v & 0xFFFFu)) & 0xFFFFu;
            const auto high = (v >> 16) * (o.v >> 16);
            return {low | (high << 16)};
        }

        // Each lane's bits 24..31 copied to all four of its bytes.
        U32 repeatTopByte() const { return {(v >> 24) * 0x01010101u}; }

        // True when every lane equals its counterpart.
        bool allEqual(U32 o) const { return v == o.v; }

        static U32 broadcast(std::uint32_t x) { return {x}; }

        static U32 load(const std::uint8_t* p)
        {
            std::uint32_t v;
            std::memcpy(&v, p, sizeof(v));
            return {v};
        }

        // Widen one byte per lane, reading `lanes` bytes and no more.
        static U32 loadBytes(const std::uint8_t* p) { return {*p}; }

        // Widen one 16-bit half per lane, reading `lanes` * 2 bytes and no more.
        static U32 loadHalves(const std::uint8_t* p)
        {
            std::uint16_t half;
            std::memcpy(&half, p, sizeof(half));
            return {half};
        }

        static void store(std::uint8_t* p, U32 a)
        {
            std::memcpy(p, &a.v, sizeof(a.v));
        }

        // Narrow each lane to 16 bits, writing `lanes` * 2 bytes and no more. Every
        // lane must be below 2^16.
        static void storeHalves(std::uint8_t* p, U32 a)
        {
            const auto half = static_cast<std::uint16_t>(a.v);
            std::memcpy(p, &half, sizeof(half));
        }

        std::uint32_t v;
        static constexpr int lanes = 1;
    };

    static int floorToInt(float x) { return static_cast<int>(std::floor(x)); }

    // A group of RGBA pixels, four float channels each (one pixel here).
    // broadcastPerPixel and loadPixels take one argument per pixel.
    struct F4
    {
        F4 operator+(F4 o) const
        {
            return {{v[0] + o.v[0], v[1] + o.v[1], v[2] + o.v[2], v[3] + o.v[3]}};
        }

        F4 operator-(F4 o) const
        {
            return {{v[0] - o.v[0], v[1] - o.v[1], v[2] - o.v[2], v[3] - o.v[3]}};
        }

        F4 operator*(F4 o) const
        {
            return {{v[0] * o.v[0], v[1] * o.v[1], v[2] * o.v[2], v[3] * o.v[3]}};
        }

        static F4 broadcast(float x) { return {{x, x, x, x}}; }
        static F4 broadcastPerPixel(float x) { return broadcast(x); }

        static F4 loadPixels(const std::uint8_t* p)
        {
            return {{static_cast<float>(p[0]),
                     static_cast<float>(p[1]),
                     static_cast<float>(p[2]),
                     static_cast<float>(p[3])}};
        }

        // Round each (non-negative) lane to a byte: truncate(v + 0.5f), then clamp
        // to [0, 255]. The sum is single precision, as in the SIMD backends. Not
        // lround: for the float just below 0.5 the sum rounds up to 1.
        static void storePixels(std::uint8_t* out, F4 a)
        {
            for (int c = 0; c < 4; ++c)
            {
                const int r = static_cast<int>(a.v[c] + 0.5f);
                out[c] = static_cast<std::uint8_t>(r < 0 ? 0 : (r > 255 ? 255 : r));
            }
        }

        float v[4];
        static constexpr int pixels = 1;
    };

    // A natural-width vector of signed 32-bit lanes (one lane here): the
    // integer companion of F32, for exponent fields and comparison masks. The
    // arithmetic wraps the way the SIMD lanes do, and shr is arithmetic.
    struct I32
    {
        I32 operator+(I32 o) const { return {wrap(raw(v) + raw(o.v))}; }
        I32 operator-(I32 o) const { return {wrap(raw(v) - raw(o.v))}; }
        I32 operator&(I32 o) const { return {v & o.v}; }
        I32 operator|(I32 o) const { return {v | o.v}; }
        I32 operator^(I32 o) const { return {v ^ o.v}; }

        template <int N>
        I32 shl() const
        {
            return {wrap(raw(v) << N)};
        }

        template <int N>
        I32 shr() const
        {
            return {v >> N};
        }

        // Each lane with its four bytes in the opposite order.
        I32 swapBytes() const
        {
            const auto x = raw(v);
            return {wrap((x << 24) | ((x << 8) & 0x00FF0000u)
                         | ((x >> 8) & 0x0000FF00u) | (x >> 24))};
        }

        // The same bits, read as the other signedness.
        static I32 fromUnsigned(U32 a) { return {wrap(a.v)}; }
        U32 asUnsigned() const { return {raw(v)}; }

        // True when every lane of a comparison mask is all-ones.
        bool allSet() const { return v < 0; }

        static I32 broadcast(std::int32_t x) { return {x}; }

        static std::uint32_t raw(std::int32_t x)
        {
            return static_cast<std::uint32_t>(x);
        }

        static std::int32_t wrap(std::uint32_t x)
        {
            return static_cast<std::int32_t>(x);
        }

        std::int32_t v;
        static constexpr int lanes = 1;
    };

    // A natural-width vector of float lanes (one lane here). Comparisons are
    // ordered (false when either side is NaN) and yield an I32 mask of
    // all-ones or all-zeros, the way the SIMD backends do.
    struct F32
    {
        F32 operator+(F32 o) const { return {v + o.v}; }
        F32 operator-(F32 o) const { return {v - o.v}; }
        F32 operator*(F32 o) const { return {roundedAlone(v * o.v)}; }
        F32 operator/(F32 o) const { return {v / o.v}; }

        I32 lessThan(F32 o) const { return mask(v < o.v); }
        I32 lessEqual(F32 o) const { return mask(v <= o.v); }
        I32 equals(F32 o) const { return mask(v == o.v); }
        I32 isNaN() const { return mask(v != v); }

        I32 bits() const { return {bitCast<std::int32_t>(v)}; }

        // Round toward zero. Out of range or NaN gives INT32_MIN, as cvttps
        // does; the kernels only convert values already known to be in range.
        I32 truncate() const
        {
            constexpr auto outOfRange = std::numeric_limits<std::int32_t>::min();

            if (!(v > -2147483648.f && v < 2147483648.f))
                return {outOfRange};
            return {static_cast<std::int32_t>(v)};
        }

        // Round to nearest, ties to even, under the same limits as truncate().
        I32 roundToInt() const
        {
            constexpr auto wholeFrom = 8388608.f;

            if (!(v > -wholeFrom && v < wholeFrom))
                return truncate();

            const auto offset = v < 0.f ? -wholeFrom : wholeFrom;
            return {static_cast<std::int32_t>((v + offset) - offset)};
        }

        // Limit each lane to [low, high]. Backends disagree on what NaN gives and
        // on the sign of a zero equal to a bound, so the result is only for
        // converting to an integer, never for bits(). Not for the math kernels.
        F32 clamp(F32 low, F32 high) const
        {
            return {v < low.v ? low.v : (high.v < v ? high.v : v)};
        }

        // The sequence with every lane written twice, a a b b ..., takes two
        // vectors: repeatLow is the first and repeatHigh the second.
        F32 repeatLow() const { return {v}; }
        F32 repeatHigh() const { return {v}; }

        static F32 fromBits(I32 a) { return {bitCast<float>(a.v)}; }
        static F32 fromInt(I32 a) { return {static_cast<float>(a.v)}; }

        // Bitwise, like the SIMD blends: `mask` must be all-ones or all-zeros.
        static F32 select(I32 mask, F32 ifTrue, F32 ifFalse)
        {
            return fromBits((mask & ifTrue.bits())
                            | (I32 {~mask.v} & ifFalse.bits()));
        }

        static F32 broadcast(float x) { return {x}; }
        static F32 load(const float* p) { return {*p}; }
        static void store(float* p, F32 a) { *p = a.v; }

        static I32 mask(bool condition) { return {condition ? -1 : 0}; }

        float v;
        static constexpr int lanes = 1;
    };

    // Packed little-endian PCM samples, one in the upper bits of each I32 lane. The
    // lower bits are zero after a load and ignored by a store. The 16-bit functions
    // touch `lanes` * 2 bytes and the 32-bit ones `lanes` * 4. The 24-bit ones touch
    // `lanes` * 3 bytes and, on the SIMD backends, four more, which a load ignores
    // and a store sets to zero.
    struct Pcm
    {
        static I32 load16(const std::uint8_t* p)
        {
            return I32::fromUnsigned({word(p[0], 16) | word(p[1], 24)});
        }

        static I32 load24(const std::uint8_t* p)
        {
            return I32::fromUnsigned(
                {word(p[0], 8) | word(p[1], 16) | word(p[2], 24)});
        }

        static I32 load32(const std::uint8_t* p)
        {
            return I32::fromUnsigned(
                {word(p[0], 0) | word(p[1], 8) | word(p[2], 16) | word(p[3], 24)});
        }

        static void store16(std::uint8_t* p, I32 a)
        {
            p[0] = byte(a, 16);
            p[1] = byte(a, 24);
        }

        static void store24(std::uint8_t* p, I32 a)
        {
            p[0] = byte(a, 8);
            p[1] = byte(a, 16);
            p[2] = byte(a, 24);
        }

        static void store32(std::uint8_t* p, I32 a)
        {
            p[0] = byte(a, 0);
            p[1] = byte(a, 8);
            p[2] = byte(a, 16);
            p[3] = byte(a, 24);
        }

        static std::uint32_t word(std::uint8_t x, int shift)
        {
            return static_cast<std::uint32_t>(x) << shift;
        }

        static std::uint8_t byte(I32 a, int shift)
        {
            return static_cast<std::uint8_t>(I32::raw(a.v) >> shift);
        }
    };

    // The next `lanes` frames of interleaved stereo, split by channel.
    struct Stereo
    {
        static Stereo load(const float* p) { return {{p[0]}, {p[1]}}; }

        static void store(float* p, const Stereo& a)
        {
            p[0] = a.left.v;
            p[1] = a.right.v;
        }

        F32 left;
        F32 right;
    };

    // One double for each lane of F32, whatever the number of registers that
    // takes. widen is exact, and narrow rounds to the nearest float.
    struct F64
    {
        F64 operator+(F64 o) const { return {v + o.v}; }
        F64 operator-(F64 o) const { return {v - o.v}; }
        F64 operator*(F64 o) const { return {roundedAlone(v * o.v)}; }
        F64 operator/(F64 o) const { return {v / o.v}; }

        // Round toward zero. The value must fit an int32 and not be -0: what the
        // backends give for any other differs.
        F64 wholePart() const
        {
            return {static_cast<double>(static_cast<std::int32_t>(v))};
        }

        // Round to nearest, ties to even. The result must fit an int32.
        I32 roundToInt() const
        {
            constexpr auto wholeFrom = 4503599627370496.0;

            const auto offset = v < 0.0 ? -wholeFrom : wholeFrom;
            return {static_cast<std::int32_t>((v + offset) - offset)};
        }

        static F64 broadcast(double x) { return {x}; }
        static F64 widen(F32 a) { return {static_cast<double>(a.v)}; }
        F32 narrow() const { return {static_cast<float>(v)}; }

        double v;
        static constexpr int lanes = 1;
    };

    // p[index] and p[index + 1] for each lane of `positions`, truncated to an index.
    // Reads those floats and no others. No position may be negative or past what
    // an int32 holds.
    struct Neighbours
    {
        static Neighbours load(const float* p, F64 positions)
        {
            const auto index = static_cast<std::int32_t>(positions.v);
            return {{p[index]}, {p[index + 1]}};
        }

        F32 at;
        F32 next;
    };
};

} // namespace
} // namespace esimd::backend
