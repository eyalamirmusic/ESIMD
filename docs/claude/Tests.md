# Tests

`Tests/ESIMDTests.cpp` (NanoTest, prefix `ESIMD/`) checks every backend
against the scalar oracle — the red/blue swap, unpremultiply and the composite
over black (both also over every colour and alpha pair, against the integer
formula), the NV12 conversion (also against a per-pixel formula, over every luma
and a grid of chroma, from exactly sized planes so that AddressSanitizer sees a
read past the last row), the box halving (against a per-pixel formula, at every
width from 1 to 72, with guard bytes around the output and, in
`checkHalveBoxRowStaysInside`, source rows that end at an unreadable page), the
byte scans and the math
functions at counts chosen to straddle every lane width (zero, sub-lane, exact
multiples and odd remainders), the resize and the warp over a fixed list of image
sizes — and the dispatched entry
points against the oracle again. `xorRepeatingKey` is checked on every backend
against a plain loop, for every length up to 300 and one large one, at unaligned
offsets, in place and separate, with guard bytes around the output. `readInterpolated`
is checked on every backend against the oracle and a plain loop that cannot fuse, for
every count up to 70 at both ends of `GuardedFloats` memory and in exactly sized
buffers. An AVX2 case self-skips on a CPU or in a build without it, and
so does `ESIMD/avx512MathMatchesScalar`, which checks the twelve one-input
AVX-512 math functions. A skipped case still counts as passed, but `Tests/IsaTiers.h`, which
every such case goes through, prints one line per tier and process, such as
`AVX-512 tests skipped: this CPU lacks it` or `AVX2 tests skipped: not compiled
in`. ctest hides the output of a passing test, so run `ESIMDTests` directly or
pass `-V` to see it. With `ESIMD_REQUIRE_AVX2=1` or `ESIMD_REQUIRE_AVX512=1` in
the environment, those cases fail instead of skipping. Neither says which tier
the dispatcher uses; `ESIMD/avx512DispatchNeedsFullClock` checks that choice on
made-up feature sets, so it runs on every machine.
`ESIMD/mathAccuracyWithinDocumentedBound` samples each function's range against
double precision. `fastSin` and `fastCos` also have an absolute bound there: a
result inside it is not held to the ULP bound. The bounds in `ESIMD.h` come from
a sweep over every float, so rerun one after changing a kernel. `pow` and `atan2`
take two inputs, so they have tests of their own (`ESIMD/pow*`, `ESIMD/atan2*`,
`ESIMD/everyPowBackendMatchesScalar` and `ESIMD/everyAtan2BackendMatchesScalar`):
the same checks, over random pairs aimed at every size of result, and every pair of
a list of special values against the standard library. Their bounds come from 2.4
billion random pairs each.
`ESIMD/arrayOpsInPlaceMatchSeparateOutput` runs every float-array primitive with
each choice of inputs that are also the output, and
`ESIMD/arrayOpsPartialOverlapRunsInOrder` checks shifted overlaps against the
same call made one element at a time.
`ESIMD/vectorMatchesScalarLoop` and `ESIMD/doubleVectorMatchesScalarLoop`
exercise `Vector.h` at the test target's own width, with exact small-integer
values so a fused and an unfused multiply-add agree, as do
`ESIMD/vectorFnmaAndSqrtMatchScalarLoop`, `ESIMD/vectorRearrangesLanes` and
`ESIMD/vectorTransposes`, each one body run over both types;
`ESIMD/doubleVectorKeepsDoublePrecision` fails if `F64` rounds to float.
`Tests/MixedWidthTests.cpp` checks one set of `Vector.h` kernels, added with
`esimd_target_kernel_sources` and so compiled both at the baseline and for AVX2 in
the same binary, each against scalar loops. `Tests/ConversionTests.cpp` checks
the same file's truncation and `loadFours` kernels on every tier, the loads at
both ends of memory that has an unreadable page on either side
(`GuardedFloats.h`; ordinary memory on WebAssembly). `MixedWidthTests.cpp` also
checks which kernels `KernelTiers.h` offers (two where the AVX2 tests can run, one elsewhere), that
they are ordered by lane count, and that repeated lookups return the same stored
kernel and export each tier once.
`Tests/KernelExportTests.cpp` checks that `exportKernels` agrees with those lookups and
exports afresh on every call, that an AVX2 export may ask for the baseline kernel, and
that kernels registered by the static initialisers of `KernelRegistration.cpp`, which is
compiled once, run on every tier.
`Tests/AtomicsTests.cpp` checks every function of `Atomics.h` on every tier, and one
counter shared by threads on different tiers (not on WebAssembly, which has no threads).
`Tests/HalfFloatTests.cpp` checks the half-float conversions on every backend the CPU
runs against a branching scalar version of its own: all 65,536 halves widened, and
three million floats narrowed and rounded, among them every half and every midpoint
with the floats on either side. The same runs again with flush-to-zero on (not on
WebAssembly or MSVC for ARM64, where the test cannot set it), and every tail length
runs against guard values and unreadable pages.
`Tests/SampleFormatTests.cpp` checks the PCM conversions and the stereo interleaving on
every backend the CPU runs, in both byte orders: every 16-bit and 24-bit sample to
float, a million 32-bit ones with those around ties, and seven million floats to PCM
against the double-precision definition, among them the floats around each 16-bit step
and many 24-bit and 32-bit ones, with flush-to-zero on as well (`FlushToZero.h`).
Counts up to 70 run at unaligned addresses, in exactly sized buffers, against guard
values and beside unreadable pages.
`Tests/LaneOperationTests.cpp` checks every operation of `I32`, `U32` and `Mask`,
and `F32`'s division, comparisons and bit operations, on every tier against scalar
C++, over all pairs of a list of edge values. Rounding, conversions, `fmin` and
`fmax` also run over a million fixed pseudo-random lanes, and `UniformDivisor` over
4,000 divisors. `fmin` and `fmax` are compared bit for bit, with a different
expectation on NEON for a signalling NaN only. The masked memory operations run with every mask, their
inactive lanes on the inaccessible pages of `GuardedFloats.h`, so touching one
crashes (WebAssembly has no such pages, and checks only that nothing was written).
`Tests/LaneOperationKernels.cpp` exports one kernel per operation. AVX-512 and the scalar branch of `Vector.h` are
covered only by a build made entirely for them (`-march=x86-64-v4` or
`/arch:AVX512`, and WebAssembly with `ESIMD_WASM_SIMD=OFF`).
`Tests/VectorMathTests.cpp` compares each function of `VectorMath.h` with the array
function on every tier, bit for bit except for which NaN: a million floats spread over
every bit pattern, a million random pairs for `pow` and `atan2`, and all edge values
and their pairs. `Tests/VectorMathKernels.cpp` turns FP contraction on for itself
under Clang (GCC's default is on), so the test fails if the guard in
`Backend/Contraction.h` stops working.
It also compares `fusedMultiplyAdd` and `roundHalfAway` with `fmaf` and `roundf`, each
edge case in every lane, and rounds a product, which contraction must not fuse with the
subtraction inside `roundHalfAway`. No CI lane compiles AVX2 without FMA;
`-DCMAKE_OSX_ARCHITECTURES=x86_64 -DCMAKE_CXX_FLAGS=-mavx2` on a Mac does, and Rosetta
runs it.
`Tests/LoopTests.cpp` records every call the loops of `Loops.h` make, on every tier
and for three index types: all lengths up to a few unrolled widths and blocks, from
several beginnings and up to the type's largest value, and every mask for
`forEachActiveLane`. `Tests/LoopKernels.cpp` holds the recording kernels.
`Tests/Avx2SourceTests.cpp` calls a fused multiply-add in a file added with
`esimd_target_avx2_sources` and checks that the result was fused. The same file
exposes the internal `Avx2::floorToInt`, checked against `std::floor`. It has
a `*Fallback.cpp` for targets that cannot take AVX2 sources.
Under Emscripten the tests and the benchmark link with
`-sALLOW_MEMORY_GROWTH=1`.
`Tests/ESIMDBench.cpp` times the scalar reference against the active backend
and disables auto-vectorization on its reference loops so the comparison shows
the SIMD win. Its math rows time each backend, with an `avx512` column where the
CPU has it; `ESIMDBench math` runs them alone. Its interpolation rows, which `ESIMDBench interpolation` runs alone,
time the kernels of `Tests/InterpolationKernels.cpp` on every tier. Its
`xorRepeatingKey` rows, alone with `ESIMDBench xor`, compare against a plain loop
the compiler is free to vectorize, and so do its half-float rows, alone with
`ESIMDBench halves`, its `readInterpolated` rows, alone with `ESIMDBench read`, and its
sample format rows, alone with `ESIMDBench samples`. Its
min and max rows, which `ESIMDBench minmax` runs alone, compare `F32::min` and
`F32::fmin` with a `std::fmin` loop: throughput with one and four registers
per loop step, and a dependent chain. The tests and
the benchmark use `EA::Vector`/`EA::Array`/`EA::Span` from
ea_data_structures as the buffer types `Ops.h` is exercised with.
