#pragma once

#include "ESIMD.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

// Header-only, buffer-level conveniences over the raw primitives in ESIMD.h.
// Anything contiguous with data()/size() qualifies (EA::Vector, EA::Array,
// EA::Span, std::vector, std::string, std::string_view, std::span, ...), so
// call sites can write `multiply(buffer, gain)` or `findFirst(text, '"')`
// instead of spelling out pointers and counts.
//
// The float helpers are elementwise and in place on their first argument. When
// the buffers disagree on size, the common prefix is processed -- never past
// the end of the shortest one.
//
// The byte helpers take any buffer of char, unsigned char, signed char,
// std::byte or char8_t, and report positions as int indices into it.
namespace esimd
{

template <typename B>
concept FloatBuffer = requires(const B& b) {
    { b.data() } -> std::convertible_to<const float*>;
    { b.size() } -> std::convertible_to<int>;
};

template <typename B>
concept MutableFloatBuffer = FloatBuffer<B> && requires(B& b) {
    { b.data() } -> std::convertible_to<float*>;
};

template <FloatBuffer... Buffers>
int commonCount(const Buffers&... buffers)
{
    return std::min({(int) buffers.size()...});
}

// dst[i] += src[i]
template <MutableFloatBuffer Dst, FloatBuffer Src>
void add(Dst& dst, const Src& src)
{
    add(dst.data(), src.data(), dst.data(), commonCount(dst, src));
}

// dst[i] -= src[i]
template <MutableFloatBuffer Dst, FloatBuffer Src>
void subtract(Dst& dst, const Src& src)
{
    subtract(dst.data(), src.data(), dst.data(), commonCount(dst, src));
}

// dst[i] *= src[i]
template <MutableFloatBuffer Dst, FloatBuffer Src>
void multiply(Dst& dst, const Src& src)
{
    multiply(dst.data(), src.data(), dst.data(), commonCount(dst, src));
}

// dst[i] *= value
template <MutableFloatBuffer Dst>
void multiply(Dst& dst, float value)
{
    multiplyByScalar(dst.data(), value, dst.data(), (int) dst.size());
}

// dst[i] += a[i] * b[i]
template <MutableFloatBuffer Dst, FloatBuffer A, FloatBuffer B>
void multiplyAdd(Dst& dst, const A& a, const B& b)
{
    multiplyAdd(a.data(), b.data(), dst.data(), dst.data(), commonCount(dst, a, b));
}

// dst[i] += src[i] * value
template <MutableFloatBuffer Dst, FloatBuffer Src>
void multiplyAdd(Dst& dst, const Src& src, float value)
{
    multiplyAdd(src.data(), value, dst.data(), dst.data(), commonCount(dst, src));
}

// dst[i] += t * (target[i] - dst[i])
template <MutableFloatBuffer Dst, FloatBuffer Target>
void lerp(Dst& dst, const Target& target, float t)
{
    lerp(dst.data(), target.data(), t, dst.data(), commonCount(dst, target));
}

// dst[i] = e^dst[i]
template <MutableFloatBuffer Dst>
void exp(Dst& dst)
{
    exp(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = 2^dst[i]
template <MutableFloatBuffer Dst>
void exp2(Dst& dst)
{
    exp2(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = ln(dst[i])
template <MutableFloatBuffer Dst>
void log(Dst& dst)
{
    log(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = log2(dst[i])
template <MutableFloatBuffer Dst>
void log2(Dst& dst)
{
    log2(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = log10(dst[i])
template <MutableFloatBuffer Dst>
void log10(Dst& dst)
{
    log10(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = dst[i]^exponents[i]
template <MutableFloatBuffer Dst, FloatBuffer Exponents>
void pow(Dst& dst, const Exponents& exponents)
{
    pow(dst.data(), exponents.data(), dst.data(), commonCount(dst, exponents));
}

// dst[i] = sin(dst[i])
template <MutableFloatBuffer Dst>
void sin(Dst& dst)
{
    sin(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = cos(dst[i])
template <MutableFloatBuffer Dst>
void cos(Dst& dst)
{
    cos(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = tan(dst[i])
template <MutableFloatBuffer Dst>
void tan(Dst& dst)
{
    tan(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = atan(dst[i])
template <MutableFloatBuffer Dst>
void atan(Dst& dst)
{
    atan(dst.data(), dst.data(), (int) dst.size());
}

// ys[i] = atan2(ys[i], xs[i])
template <MutableFloatBuffer Dst, FloatBuffer Xs>
void atan2(Dst& ys, const Xs& xs)
{
    atan2(ys.data(), xs.data(), ys.data(), commonCount(ys, xs));
}

// dst[i] = tanh(dst[i])
template <MutableFloatBuffer Dst>
void tanh(Dst& dst)
{
    tanh(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = sin(dst[i]), faster and less accurate; see ESIMD.h
template <MutableFloatBuffer Dst>
void fastSin(Dst& dst)
{
    fastSin(dst.data(), dst.data(), (int) dst.size());
}

// dst[i] = cos(dst[i]), faster and less accurate; see ESIMD.h
template <MutableFloatBuffer Dst>
void fastCos(Dst& dst)
{
    fastCos(dst.data(), dst.data(), (int) dst.size());
}

template <typename B>
concept HalfBuffer = requires(const B& b) {
    { b.data() } -> std::convertible_to<const std::uint16_t*>;
    { b.size() } -> std::convertible_to<int>;
};

template <typename B>
concept MutableHalfBuffer = HalfBuffer<B> && requires(B& b) {
    { b.data() } -> std::convertible_to<std::uint16_t*>;
};

// dst[i] = the float equal to the half in src[i]
template <MutableFloatBuffer Dst, HalfBuffer Src>
void widenHalves(const Src& src, Dst& dst)
{
    const auto count = std::min((int) src.size(), (int) dst.size());
    widenHalves(src.data(), dst.data(), count);
}

// dst[i] = the half nearest src[i]
template <MutableHalfBuffer Dst, FloatBuffer Src>
void narrowToHalves(const Src& src, Dst& dst)
{
    const auto count = std::min((int) src.size(), (int) dst.size());
    narrowToHalves(src.data(), dst.data(), count);
}

// dst[i] = dst[i], rounded to half precision
template <MutableFloatBuffer Dst>
void roundToHalves(Dst& dst)
{
    roundToHalves(dst.data(), dst.data(), (int) dst.size());
}

// sum(src[i]^2)
template <FloatBuffer Src>
double sumOfSquares(const Src& src)
{
    return sumOfSquares(src.data(), (int) src.size());
}

// max(|src[i]|)
template <FloatBuffer Src>
float peakAbs(const Src& src)
{
    return peakAbs(src.data(), (int) src.size());
}

// --- Byte scanning over containers ---

template <typename T>
concept ByteLike = std::same_as<std::remove_cv_t<T>, char>
                   || std::same_as<std::remove_cv_t<T>, unsigned char>
                   || std::same_as<std::remove_cv_t<T>, signed char>
                   || std::same_as<std::remove_cv_t<T>, std::byte>
                   || std::same_as<std::remove_cv_t<T>, char8_t>;

template <typename B>
concept ByteBuffer = requires(const B& b) {
    { b.size() } -> std::convertible_to<int>;
    requires ByteLike<std::remove_pointer_t<decltype(b.data())>>;
};

template <ByteBuffer Buffer>
const std::uint8_t* byteData(const Buffer& buffer)
{
    return reinterpret_cast<const std::uint8_t*>(buffer.data());
}

template <ByteBuffer Buffer>
int byteCount(const Buffer& buffer)
{
    return static_cast<int>(buffer.size());
}

// Index of the first byte at or after `from` that is in `cls`, or the
// buffer's size when there is none. `from` is clamped to the buffer, so a
// parser can advance with `pos = findFirst(text, cls, pos)` and stop at size.
template <ByteBuffer Buffer>
int findFirst(const Buffer& buffer, const ByteClass& cls, int from = 0)
{
    const auto size = byteCount(buffer);
    from = std::clamp(from, 0, size);
    return from + findFirst(byteData(buffer) + from, size - from, cls);
}

// Index of the first byte at or after `from` that is NOT in `cls`, or the
// buffer's size when every byte from there on is.
template <ByteBuffer Buffer>
int findFirstNot(const Buffer& buffer, const ByteClass& cls, int from = 0)
{
    const auto size = byteCount(buffer);
    from = std::clamp(from, 0, size);
    return from + findFirstNot(byteData(buffer) + from, size - from, cls);
}

// Whether any byte of the buffer is in `cls`.
template <ByteBuffer Buffer>
bool contains(const Buffer& buffer, const ByteClass& cls)
{
    return findFirst(buffer, cls) < byteCount(buffer);
}

// Whether every byte of the buffer is in `cls` (true for an empty buffer), so
// `allOf(text, below(0x80))` asks "is this pure ASCII?".
template <ByteBuffer Buffer>
bool allOf(const Buffer& buffer, const ByteClass& cls)
{
    return findFirstNot(buffer, cls) == byteCount(buffer);
}

// How many bytes of the buffer are in `cls`.
template <ByteBuffer Buffer>
int countOf(const Buffer& buffer, const ByteClass& cls)
{
    return countOf(byteData(buffer), byteCount(buffer), cls);
}

// --- Byte masking over containers ---

template <typename B>
concept MutableByteBuffer =
    ByteBuffer<B>
    && !std::is_const_v<std::remove_pointer_t<decltype(std::declval<B&>().data())>>;

// buffer[from + i] ^= key[i % 4], up to the end of the buffer. `key` holds at least
// four bytes. `from` is clamped to the buffer, so a frame can be masked in place
// after the header and key written before its payload.
template <MutableByteBuffer Buffer, ByteBuffer Key>
void xorRepeatingKey(Buffer& buffer, const Key& key, int from = 0)
{
    const auto size = byteCount(buffer);
    from = std::clamp(from, 0, size);

    auto* start = reinterpret_cast<std::uint8_t*>(buffer.data()) + from;
    xorRepeatingKey(start, byteData(key), start, size - from);
}

} // namespace esimd
