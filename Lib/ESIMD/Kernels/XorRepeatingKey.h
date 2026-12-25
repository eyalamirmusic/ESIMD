#pragma once

#include "../Backend/Scalar.h"

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

// The key's four bytes in memory order, so that the XOR is right on a target of
// either endianness.
inline std::uint32_t loadKeyWord(const std::uint8_t* key)
{
    std::uint32_t word;
    std::memcpy(&word, key, sizeof(word));
    return word;
}

// XOR `byteCount` bytes with the four key bytes, repeated. Every step before the
// last few bytes is a whole number of words, so the key's phase never changes.
template <class B>
void xorRepeatingKeyImpl(const std::uint8_t* in,
                         std::uint32_t keyWord,
                         std::uint8_t* out,
                         int byteCount)
{
    using V = typename B::U32;
    constexpr auto vectorBytes = V::lanes * 4;
    constexpr auto blockBytes = vectorBytes * 4;

    const auto key = V::broadcast(keyWord);

    auto i = 0;
    for (; byteCount - i >= blockBytes; i += blockBytes)
    {
        const auto a = V::load(in + i) ^ key;
        const auto b = V::load(in + i + vectorBytes) ^ key;
        const auto c = V::load(in + i + vectorBytes * 2) ^ key;
        const auto d = V::load(in + i + vectorBytes * 3) ^ key;
        V::store(out + i, a);
        V::store(out + i + vectorBytes, b);
        V::store(out + i + vectorBytes * 2, c);
        V::store(out + i + vectorBytes * 3, d);
    }

    for (; byteCount - i >= vectorBytes; i += vectorBytes)
        V::store(out + i, V::load(in + i) ^ key);

    if constexpr (V::lanes > 1)
    {
        if (i < byteCount)
            xorRepeatingKeyImpl<backend::Scalar>(
                in + i, keyWord, out + i, byteCount - i);
    }
    else
    {
        const auto* keyBytes = reinterpret_cast<const std::uint8_t*>(&keyWord);
        for (; i < byteCount; ++i)
            out[i] = static_cast<std::uint8_t>(in[i] ^ keyBytes[i % 4]);
    }
}

} // namespace
} // namespace esimd::kernels
