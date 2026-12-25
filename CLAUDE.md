# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Git Rules

Claude must never commit or push without explicit permission from the user in
the current conversation.

## What is ESIMD

A small, self-contained portable SIMD library in C++20 with no dependencies.
It began life as the `SIMD` module of [eacp](https://github.com/eyalamirmusic/eacp)
and became a repo of its own so other projects can take it without eacp; eacp
now fetches it through CPM like any other dependency. `README.md` is written
for users of the library — interface, guarantees and usage — and stays free of
build-system and implementation detail; that goes here.

Everything is in `namespace esimd`. The target is `ESIMD`, the include root is
`Lib/`, and the public headers are `<ESIMD/ESIMD.h>` (the array-at-a-time
kernels), `<ESIMD/Ops.h>` (buffer-level helpers over them),
`<ESIMD/Vector.h>` (the register-level vector types) and `<ESIMD/Cpu.h>` (the
runtime checks for AVX2 with FMA and for AVX-512). `<ESIMD/Backends.h>` is internal: the
per-backend entry points the dispatcher, the tests and the benchmark call
directly. The public CMake functions are `esimd_target_avx2_sources` and
`esimd_target_supports_avx2` (`CMake/ESIMDAvx2.cmake`).

## Build & Test Commands

```bash
# Configure and build (tests and benchmark are on when this is the top-level
# project; a consumer gets the library alone unless it sets ESIMD_BUILD_TESTS)
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build

# Run every test, or one by name
ctest --test-dir build --output-on-failure
./build/Tests/ESIMDTests --test ESIMD/baselineSwapMatchesScalar
./build/Tests/ESIMDTests --list-tests

# Scalar reference against the active backend
./build/Tests/ESIMDBench

# What CI runs on every desktop lane: Debug, the unity build and ccache
# (Windows adds -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded)
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Debug -DESIMD_UNITY_BUILD=ON \
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache

# A universal build has no AVX2 or AVX-512 file (see docs/claude/CMakeRules.md)
cmake -G Ninja -B build-universal -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"

# WebAssembly (emsdk activated, emsdk_env.sh sourced): SIMD128 by default,
# -DESIMD_WASM_SIMD=OFF for the scalar build. emcmake sets node from emsdk as
# CMAKE_CROSSCOMPILING_EMULATOR, so ctest runs the suite under it
emcmake cmake -G Ninja -B build-wasm -DCMAKE_BUILD_TYPE=Debug
cmake --build build-wasm
ctest --test-dir build-wasm --output-on-failure
node build-wasm/Tests/ESIMDBench.js

# Format edited files
clang-format -i <files>
```

### Options

- `ESIMD_UNITY_BUILD` (default `OFF`): compiles the library as a CMake unity
  build. The AVX2 and AVX-512 files are always kept out of the blob
  (`SKIP_UNITY_BUILD_INCLUSION`), since their ISA flags must reach no other file.
  Off by default because a unity build collapses the per-file entries in
  `compile_commands.json` that LSP tooling reads; Claude keeps it off.
- `ESIMD_BUILD_TESTS` (default `OFF`, on when top-level): builds `ESIMDTests`
  and `ESIMDBench`, which fetch NanoTest and ea_data_structures via CPM
  (`CMake/FindNanoTest.cmake`, `CMake/FindEADataStructures.cmake`). The
  library itself fetches nothing and links nothing.
- `ESIMD_WASM_SIMD` (default `ON`, defined only under Emscripten): adds
  `-msimd128` to the library as a PUBLIC compile option and an INTERFACE link
  option (see `docs/claude/CMakeRules.md`). Off, the wasm build is the scalar
  fallback.

### Co-developing with a consumer

A consumer that fetches ESIMD through CPM builds against a local checkout with
`-DCPM_ESIMD_SOURCE=$HOME/Code/ESIMD`. Use `$HOME`, not `~`: CMake does not
expand it and tilde expansion is suppressed inside quotes. A plain configure
fetches `main` from GitHub, so a change must be pushed before a consumer's CI
sees it.

## Architecture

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

The array half, bottom up:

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

## Hard rules

Reasons are in the docs files listed in the index.

- The CMake carries correctness rules; never relax them for an inconvenient build.
- Optimization is forced in every configuration, with FP contraction off.
- No IPO/LTO, whatever the enclosing project sets.
- AVX2 and AVX-512 flags go only per source, and only for a single-arch x86-64 target: the library's `Tu/Avx2.cpp` and `Tu/Avx512.cpp`, and (AVX2 only) files added with `esimd_target_avx2_sources`.
- Everything in `Backend/` and `Kernels/` headers sits in an anonymous namespace, and code an ISA file compiles calls no standard-library function templates (use `Backend/Bits.h`).
- ESIMD stays out of shared precompiled headers.
- Every kernel change keeps its test against the scalar oracle passing on every backend.
- A new backend operation is added to `Scalar` first.
- The math kernels use only exactly rounded lane operations.

## Code Style

Always use the most modern C++ and RAII practices.
Use auto for variables and whenever possible.
Don't use auto for functions and member functions.

Don't use comments unless absolutely needed. Use named functions to make code
self documenting. The comments that are here explain a non-obvious rule — a
flag, a boundary, a determinism guarantee — and should stay.

Enforced via `.clang-format`:
- Allman brace style
- 85 column limit
- 4-space indentation (no tabs)
- Pointer alignment: left (`int* ptr`)
- Break constructor initializers before comma

Always run clang-format for edited code files.

New source files are added to `Lib/ESIMD/CMakeLists.txt` under
`target_sources(ESIMD PRIVATE ...)`; a new ISA gets a translation unit of its
own under `Tu/` with its flag applied per source, never target-wide (the
WebAssembly SIMD128 baseline in `docs/claude/CMakeRules.md` is the reasoned
exception).

## Index

- Changing CMake, compiler flags, the AVX2 or AVX-512 file, esimd_target_avx2_sources or linkage in backend and kernel headers → `docs/claude/CMakeRules.md`
- Changing a kernel, a backend operation or the math functions → `docs/claude/Determinism.md`
- Writing or changing tests or the benchmark → `docs/claude/Tests.md`
- Changing or debugging CI lanes → `docs/claude/CI.md`
