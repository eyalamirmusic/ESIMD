# Architecture

## What ESIMD is

A small, self-contained portable SIMD library in C++20 with no dependencies.
It began life as the `SIMD` module of [eacp](https://github.com/eyalamirmusic/eacp)
and became a repo of its own so other projects can take it without eacp; eacp
now fetches it through CPM like any other dependency.

Everything is in `namespace esimd`. The target is `ESIMD`, the include root is
`Lib/`, and the public headers are `<ESIMD/ESIMD.h>` (the array-at-a-time
kernels), `<ESIMD/Ops.h>` (buffer-level helpers over them),
`<ESIMD/Vector.h>` (the register-level vector types), `<ESIMD/VectorMath.h>` (the
math functions on one of its registers), `<ESIMD/Loops.h>` (loops over a range, one
register or block at a time), `<ESIMD/KernelTiers.h>`
(a consumer's kernels, compiled per tier and chosen at runtime),
`<ESIMD/Atomics.h>` (relaxed atomics for such kernels) and
`<ESIMD/Cpu.h>` (the runtime checks for AVX2 with FMA and for AVX-512).
`<ESIMD/Backends.h>` is internal: the
per-backend entry points the dispatcher, the tests and the benchmark call
directly. The public CMake functions are `esimd_target_kernel_sources` and the
lower-level `esimd_target_avx2_sources` and `esimd_target_supports_avx2`
(`CMake/ESIMDAvx2.cmake`).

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
  runtime-dispatched. Its float types are `F32` (4 lanes on SSE2, NEON, SIMD128
  and scalar, 8 on AVX2, 16 on AVX-512) and `F64` (half as many doubles: 2, 4 and
  8). `I32`, `U32` and `Mask` have the lanes of `F32`; only `F32` has division,
  comparisons and bit casts to them. The `sse2` branch stays SSE2 even under
  `-msse4.1`, since a branch that varied would need a namespace of its own.
  Rounding, the float-integer conversions, `fmin`/`fmax`, `gather`, `scatter`,
  `storeMasked` and `UniformDivisor` have one defined result for every input, so a
  backend whose instruction differs corrects it (the x86 conversions, the signed
  indices of the AVX2 and AVX-512 gathers) or emulates the operation. The one
  exception is `fmin`/`fmax` of a signalling NaN on NEON, where the plain
  `vminnmq_f32`/`vmaxnmq_f32` give a quiet NaN: correcting that costs up to twice
  the time. `min` and `max` stay the raw instructions. A masked
  store must not be written as load, blend and store: another thread may own the
  inactive lanes.
  They are not the backends' lane types below. An
  inline namespace per backend keeps two widths apart in one binary (`Tests/MixedWidth*`).
  `VectorMath.h` is where the two halves meet: it runs `Kernels/Math.h` on an `F32`
  at the consumer's settings, over the widest backend the file is compiled for. Where
  that backend has fewer lanes than `F32` (AVX-512F without BW, DQ and VL, 32-bit x86,
  scalar), it goes through memory in pieces. How the results survive the consumer's
  FP contraction is in `docs/claude/Determinism.md`. The functions are `static`: an
  external inline one would be shared by files whose contraction differs.
  `Loops.h` holds the loops around a kernel, `static` too, and hides what each compiler
  needs. Measured on eacp's kernels: GCC without `[[gnu::flatten]]` leaves the bodies
  out of line (2.5 times slower), Clang without the hand-written four-register unroll
  loses 39-50% on one kernel, and MSVC with it loses 21-27%. So the unroll is for
  Clang only, clang-cl included. `begin <= end` is a requirement rather than a check,
  because the check made Apple Clang's code 1.2 to 1.5 times slower on one kernel.
  Measure again before changing any of these.
  `KernelTiers.h` adds the runtime choice for a consumer's kernel: the source is
  compiled per tier by `esimd_target_kernel_sources`, each compile exports a struct
  of function pointers, and `widestKernel` picks by `hasAvx2Fma`. The lookups store
  each kernel on first use in function-local statics, except `exportKernels`, which
  stores nothing and has internal linkage, so that a plugin never gets the kernels of
  another image. `exportKernel` itself is external: images that export the same kernel
  type should hide their symbols. The tiers are the baseline and
  AVX2 only, and a later one must be opt-in (`docs/claude/CMakeRules.md`).

## The array half, bottom up

- `Common.h` — the shared standard-library includes.
- `Backend/` — `Scalar`, `Sse2`, `Avx2`, `Neon` and `Wasm` (SIMD128): each a
  struct of lane types (`U8`, `U32`, `F64`, and `F32` with its integer companion
  `I32`) with the same operation set. Each also has `floorToInt` and `F4`, a
  group of `F4::pixels` pixels (two in `Avx2`, one in the others) with four
  channels each, which the resize and warp are written over. `Scalar` is the
  reference the SIMD backends mirror lane-for-lane and the oracle the tests
  validate against.
  `Wasm` uses standard SIMD128 only, never relaxed SIMD, whose results are
  implementation-defined. `Avx512` has only `F32`, `F64` and `I32`, for the math
  functions, and `Halves`, for the half-float ones. `F64` holds one double per `F32` lane, in two registers on the SIMD
  backends. `Bits.h` holds internal-linkage stand-ins for `<bit>`.
- `Kernels/` — the image kernels (`SwapRedBlue`, `Unpremultiply`,
  `CompositeOverBlack`, `Nv12ToRgba`, `HalveBox`, `Bilinear`, `ResizeBilinear`,
  `WarpAffine`), each written once as a template over a backend `B`. The first three process `B::U32::lanes`
  pixels at a time and run the remainder through `Scalar`, which keeps every
  backend bit-identical to the oracle. `Unpremultiply` divides in `F32` lanes, with
  a reciprocal biased upwards so that truncating gives the integer quotient.
  `CompositeOverBlack` scales two colours per `U32` lane, one in each 16-bit half,
  and divides by 255 with shifts and adds that never carry between the halves. On
  `Neon` it first takes 16 pixels at a time through `Neon::BytePlanes` (`ld4`,
  `st4`), the one lane type the other backends lack: compilers vectorize the plain
  loop that way, and the `U32` path alone was half as fast as Clang's.
  `Nv12ToRgba` converts a row `B::U32::lanes` chroma pairs, so twice as many
  pixels, at a time in `F32` lanes: it computes each pair's terms once and repeats
  them for its two pixels, and finishes the remainder through `Scalar`.
  `HalveBox` writes `B::U8::lanes` bytes at a time with `U8::averageBlocks`, one
  operation per backend rather than several shared ones, because each ISA sums
  bytes in 16-bit lanes its own way; the rounding byte averages (`pavgb`) would
  round twice and are not used. The
  resize and the warp locate each pixel's taps in scalar code, blend
  `B::F4::pixels` pixels at a time and also finish the remainder through `Scalar`.
  `XorRepeatingKey.h` holds the byte masking: `U32` lanes, four vectors at a time,
  with the key read as one word in memory order so that it is right on either
  endianness. `ReadInterpolated.h` locates its samples in `F64` lanes and fetches them
  with `B::Neighbours`, one eight-byte load per sample, which is what keeps it inside
  the two floats a sample needs. `FindByte.h` holds the byte scans and `Math.h` the elementwise math
  functions (`exp`, `exp2`, `log`, `log2`, `log10`, `pow`, `sin`, `cos`, `tan`,
  `atan`, `atan2`, `tanh`, and the less accurate `fastSin`, `fastCos`) over `F32`, with `F64` inside
  `log10` and `pow`. `HalfFloat.h` holds the binary16 conversions (`widenHalves`,
  `narrowToHalves`, `roundToHalves`): `HalfLanes` does them with integer arithmetic
  over `I32`, except on `Neon` and `Avx512`, whose lane type `Halves` uses the
  conversion instructions. `Avx2` does not: F16C is a CPU feature of its own, which
  neither its flags nor `hasAvx2Fma` ask for. `PcmSamples.h` converts 16-bit and
  24-bit PCM through `B::Pcm`, which keeps each sample in the upper bits of an `I32`
  lane. Its 24-bit loads and stores touch four bytes more than their samples, so the
  kernel stops two samples early and leaves them to `Scalar`. `Interleave.h` splits
  and joins stereo with `B::Stereo`.
- `Tu/` — one translation unit per ISA, instantiating the kernels for its
  backend: `Scalar.cpp`, `Baseline.cpp` (SSE2 on x86-64, NEON on arm64,
  SIMD128 on WebAssembly built with `-msimd128` and nothing on WebAssembly
  without it, where dispatch falls back to `Scalar`; the ISA the whole target
  is compiled for), `Avx2.cpp` (`-mavx2 -mfma` / `/arch:AVX2`) and `Avx512.cpp`
  (`-mavx512*` / `/arch:AVX512`, math and half-float functions only), the only two files with
  ISA flags of their own. `ArrayOps.cpp` holds the
  float-array primitives and reductions: memory-bound and auto-vectorized, so
  they need no backend and no dispatch. Its `map` overloads give an input that
  is also the output a loop of its own, because the compilers' overlap check
  would otherwise run it scalar. `MirroredCrop.cpp` is a byte copy that
  lives here purely to be built `-O3`.
- `Dispatch/` — `Cpu.cpp` is CPUID feature detection (`hasAvx2Fma` and
  `hasAvx512`, always false off x86-64, wasm included), declared in the public `Cpu.h`;
  `Dispatch/Cpu.h` only forwards to it for existing includes.
  `Dispatch.cpp` is the public entry points, each resolving its backend once
  into a function pointer; only the math and half-float functions go above AVX2, and only if
  `shouldDispatchAvx512` (`CpuFeatures.h`), stricter than `hasAvx512`. That pointer is
  a deliberate, non-inlinable boundary between baseline and AVX2/AVX-512 code.
  `swapRedBlue`, `unpremultiplyRgba8`, `compositeOverBlackToBgra`,
  `convertNv12ToRgba`, `halveBox`, `resizeBilinear`, `warpAffineInverse`,
  `xorRepeatingKey`, `readInterpolated`, the sample format functions and the byte
  scans run their AVX2 code on an AVX-512 machine too.
- `Backends.h` — the per-backend entry points, and the one header of this half,
  besides the arch-guarded ones in `Backend/`, with per-architecture
  conditionals. This half's public interface carries none; `Vector.h`, the other
  half, has its own, which pick the register type.

## Adding files

New source files are added to `Lib/ESIMD/CMakeLists.txt` under
`target_sources(ESIMD PRIVATE ...)`; a new ISA gets a translation unit of its
own under `Tu/` with its flag applied per source, never target-wide (the
WebAssembly SIMD128 baseline in `docs/claude/CMakeRules.md` is the reasoned
exception).
