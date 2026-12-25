# Architecture

## What ESIMD is

A small, self-contained portable SIMD library in C++20 with no dependencies.
It began life as the `SIMD` module of [eacp](https://github.com/eyalamirmusic/eacp)
and became a repo of its own so other projects can take it without eacp; eacp
now fetches it through CPM like any other dependency.

Everything is in `namespace esimd`. The target is `ESIMD`, the include root is
`Lib/`, and the public headers are `<ESIMD/ESIMD.h>` (the array-at-a-time
kernels), `<ESIMD/Ops.h>` (buffer-level helpers over them),
`<ESIMD/Vector.h>` (the register-level vector types) and `<ESIMD/Cpu.h>` (the
runtime checks for AVX2 with FMA and for AVX-512). `<ESIMD/Backends.h>` is internal: the
per-backend entry points the dispatcher, the tests and the benchmark call
directly. The public CMake functions are `esimd_target_avx2_sources` and
`esimd_target_supports_avx2` (`CMake/ESIMDAvx2.cmake`).

## Two halves

Two halves with opposite compilation rules, and the distinction is the point:

- **The array-at-a-time half** (`ESIMD.h`, implemented under `Dispatch/` and
  `Tu/`) is compiled at the *library's* settings — always `-O3`, FP contraction
  off, no fast-math — so every result is bit-identical on every build,
  configuration and architecture. It walks whole buffers and is what a Debug
  build of an app calls to get Release-speed kernels.
- **The register-level half** (`Vector.h`) is header-only on purpose so it
  compiles at the *consumer's* settings. A microkernel keeps accumulators in
  registers across a reduction and may want FMA contraction; it turns that on
  for its own target without touching the array half's guarantee. The width
  is whatever the including translation unit is compiled for; nothing in it is
  runtime-dispatched. It holds two types with the same members: `F32` (4 lanes
  on SSE2, NEON, SIMD128 and scalar, 8 on AVX2, 16 on AVX-512) and `F64` (half
  as many doubles: 2, 4 and 8). They are not the backends' lane types below. An
  inline namespace per backend keeps two widths apart in one binary (`Tests/MixedWidth*`).

## The array half, bottom up

- `Common.h` — the shared standard-library includes.
- `Backend/` — `Scalar`, `Sse2`, `Avx2`, `Neon` and `Wasm` (SIMD128): each a
  struct of lane types (`U8`, `U32`, `F4`, and `F32` with its integer companion
  `I32`) with the same operation set. `Scalar` is the reference the
  SIMD backends mirror lane-for-lane and the oracle the tests validate against.
  `Wasm` uses standard SIMD128 only, never relaxed SIMD, whose results are
  implementation-defined. `Avx512` has only `F32` and `I32`, for the math
  functions. `Bits.h` holds internal-linkage stand-ins for `<bit>`.
- `Kernels/` — the image kernels (`SwapRedBlue`, `Bilinear`, `ResizeBilinear`,
  `WarpAffine`), each written once as a template over a backend `B`. The main
  loop processes `B::U32::lanes` pixels at a time and the remainder runs through
  `Scalar`, which is what keeps every backend bit-identical to the oracle.
  `FindByte.h` holds the byte scans and `Math.h` the elementwise math
  functions (`exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tanh`) over `F32`.
- `Tu/` — one translation unit per ISA, instantiating the kernels for its
  backend: `Scalar.cpp`, `Baseline.cpp` (SSE2 on x86-64, NEON on arm64,
  SIMD128 on WebAssembly built with `-msimd128` and nothing on WebAssembly
  without it, where dispatch falls back to `Scalar`; the ISA the whole target
  is compiled for), `Avx2.cpp` (`-mavx2 -mfma` / `/arch:AVX2`) and `Avx512.cpp`
  (`-mavx512*` / `/arch:AVX512`, math functions only), the only two files with
  ISA flags of their own. `ArrayOps.cpp` holds the
  float-array primitives and reductions: memory-bound and auto-vectorized, so
  they need no backend and no dispatch. `MirroredCrop.cpp` is a byte copy that
  lives here purely to be built `-O3`.
- `Dispatch/` — `Cpu.cpp` is CPUID feature detection (`hasAvx2Fma` and
  `hasAvx512`, always false off x86-64, wasm included), declared in the public `Cpu.h`;
  `Dispatch/Cpu.h` only forwards to it for existing includes.
  `Dispatch.cpp` is the public entry points, each resolving its backend once
  into a function pointer; only the math functions go above AVX2, and only if
  `shouldDispatchAvx512` (`CpuFeatures.h`), stricter than `hasAvx512`. That pointer is
  a deliberate, non-inlinable boundary between baseline and AVX2/AVX-512 code.
- `Backends.h` — the per-backend entry points, and the one header where
  per-architecture conditionals are allowed. The public interface carries
  none.

## Adding files

New source files are added to `Lib/ESIMD/CMakeLists.txt` under
`target_sources(ESIMD PRIVATE ...)`; a new ISA gets a translation unit of its
own under `Tu/` with its flag applied per source, never target-wide (the
WebAssembly SIMD128 baseline in `docs/claude/CMakeRules.md` is the reasoned
exception).
