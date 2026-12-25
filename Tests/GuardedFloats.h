#pragma once

#include <cstddef>

namespace esimd::tests
{

// Zeroed floats that fill whole pages, with an unreadable page on either side: a
// read just outside them crashes. WebAssembly has no page protection, so there
// they are ordinary memory.
class GuardedFloats
{
public:
    GuardedFloats();
    ~GuardedFloats();

    GuardedFloats(const GuardedFloats&) = delete;
    GuardedFloats& operator=(const GuardedFloats&) = delete;

    float* data() const { return floats; }
    int size() const { return count; }

private:
    std::byte* pages = nullptr;
    std::size_t pageSize = 0;
    float* floats = nullptr;
    int count = 0;
};

} // namespace esimd::tests
