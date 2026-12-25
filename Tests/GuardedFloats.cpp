#include "GuardedFloats.h"

#include <new>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#elif defined(__EMSCRIPTEN__)
#include <cstdlib>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace esimd::tests
{

namespace
{

constexpr auto totalPages = std::size_t {3};

#if defined(_WIN32)
std::size_t systemPageSize()
{
    auto info = SYSTEM_INFO {};
    GetSystemInfo(&info);
    return info.dwPageSize;
}

void* reserve(std::size_t bytes)
{
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
}

bool makeAccessible(void* page, std::size_t bytes)
{
    return VirtualAlloc(page, bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
}

void release(void* pages, std::size_t)
{
    VirtualFree(pages, 0, MEM_RELEASE);
}
#elif defined(__EMSCRIPTEN__)
std::size_t systemPageSize()
{
    return 4096;
}

void* reserve(std::size_t bytes)
{
    return std::calloc(bytes, 1);
}

bool makeAccessible(void*, std::size_t)
{
    return true;
}

void release(void* pages, std::size_t)
{
    std::free(pages);
}
#else
std::size_t systemPageSize()
{
    return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
}

void* reserve(std::size_t bytes)
{
    auto* pages = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return pages == MAP_FAILED ? nullptr : pages;
}

bool makeAccessible(void* page, std::size_t bytes)
{
    return mprotect(page, bytes, PROT_READ | PROT_WRITE) == 0;
}

void release(void* pages, std::size_t bytes)
{
    munmap(pages, bytes);
}
#endif

} // namespace

GuardedFloats::GuardedFloats()
    : pageSize(systemPageSize())
{
    pages = static_cast<std::byte*>(reserve(totalPages * pageSize));
    if (pages == nullptr)
        throw std::bad_alloc {};

    auto* middle = pages + pageSize;
    if (!makeAccessible(middle, pageSize))
    {
        release(pages, totalPages * pageSize);
        throw std::bad_alloc {};
    }

    floats = reinterpret_cast<float*>(middle);
    count = static_cast<int>(pageSize / sizeof(float));
}

GuardedFloats::~GuardedFloats()
{
    release(pages, totalPages * pageSize);
}

} // namespace esimd::tests
