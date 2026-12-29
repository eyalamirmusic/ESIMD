#pragma once

#include <cstdint>
#include <vector>

// A consumer that names its kernels by number and registers them all before main.
namespace consumer
{

using KernelFunction = void (*)(const float* in, float* out, int count) noexcept;

template <std::uint64_t identity>
struct IdentifiedKernel
{
    KernelFunction function = nullptr;
};

constexpr auto doublingIdentity = std::uint64_t {0x9e3779b97f4a7c15};
constexpr auto squaringIdentity = std::uint64_t {7};

struct RegisteredKernel
{
    std::uint64_t identity = 0;
    KernelFunction baseline = nullptr;
    KernelFunction widest = nullptr;
};

const std::vector<RegisteredKernel>& registeredKernels();

} // namespace consumer
