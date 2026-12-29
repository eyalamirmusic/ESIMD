#pragma once

namespace esimd::tests
{

struct NumberedKernel
{
    int exportNumber = 0;
};

// Counts the exports of NumberedKernel, on any tier, from 1.
int nextExportNumber() noexcept;

// Its AVX2 export asks for the baseline kernel.
struct LayeredKernel
{
    int (*lanes)() noexcept = nullptr;
    int (*baselineLanes)() noexcept = nullptr;
};

} // namespace esimd::tests
