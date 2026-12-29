# CLAUDE.md

ESIMD is a small, dependency-free portable SIMD library in C++20: `namespace
esimd`, target `ESIMD`, include root `Lib/`.

This file stays short: commands, hard rules, layout and the index. Detail goes
in `docs/claude/`, one file per topic, listed in the index. `README.md` is for
users of the library — interface, guarantees and usage — and carries no
build-system or implementation detail.

## Git Rules

Claude must never commit or push without explicit permission from the user in
the current conversation.

## Build & Test

```bash
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
./build/Tests/ESIMDTests --test ESIMD/baselineSwapMatchesScalar
./build/Tests/ESIMDTests --list-tests
./build/Tests/ESIMDBench
clang-format -i <files>
```

Claude keeps `ESIMD_UNITY_BUILD` off.

## Layout

Under `Lib/ESIMD/`:

- `ESIMD.h`, `Ops.h`, `Vector.h`, `VectorMath.h`, `Loops.h`, `KernelTiers.h`, `Atomics.h`, `Cpu.h` — the public headers. `Backends.h` is internal.
- `Backend/` — the lane types per ISA. `Scalar` is the reference and the test oracle.
- `Kernels/` — each kernel, written once as a template over a backend.
- `Tu/` — one translation unit per ISA.
- `Dispatch/` — CPU detection and the public entry points.

`Tests/` holds the tests and the benchmark, `CMake/` the modules.

## Hard rules

Reasons are in the docs files listed in the index.

- The CMake carries correctness rules; never relax them for an inconvenient build.
- Optimization is forced in every configuration, with FP contraction off.
- No IPO/LTO, whatever the enclosing project sets.
- AVX2 and AVX-512 flags go only per source, and only for a single-arch x86-64 target: the library's `Tu/Avx2.cpp` and `Tu/Avx512.cpp`, and (AVX2 only) files added with `esimd_target_avx2_sources` or `esimd_target_kernel_sources`.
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

`.clang-format` sets the layout (Allman braces, 85 columns, 4 spaces,
`int* ptr`). Always run clang-format for edited code files.

## Index

- How the library is put together (the two halves, backends, kernels, translation units, dispatch), or adding a source file or an ISA → `docs/claude/Architecture.md`
- Build options, the CI, universal and WebAssembly configurations, or building a consumer against a local checkout → `docs/claude/Build.md`
- Changing CMake, compiler flags, the AVX2 or AVX-512 file, esimd_target_avx2_sources or linkage in backend and kernel headers → `docs/claude/CMakeRules.md`
- Changing a kernel, a backend operation or the math functions → `docs/claude/Determinism.md`
- Writing or changing tests or the benchmark → `docs/claude/Tests.md`
- Changing or debugging CI lanes → `docs/claude/CI.md`
