#pragma once

namespace esimd::cpu
{

// True when the running CPU supports AVX2 and FMA and the OS has enabled YMM
// state (so VEX-encoded 256-bit code is safe to run). Detected once and cached.
// Always false on non-x86 targets.
bool hasAvx2Fma() noexcept;

// True when the running CPU supports AVX-512 F, BW, DQ and VL and the OS has
// enabled ZMM and opmask state. Detected once and cached. Always false on
// non-x86 targets.
bool hasAvx512() noexcept;

} // namespace esimd::cpu
