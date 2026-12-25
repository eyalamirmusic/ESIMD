# Tests

`Tests/ESIMDTests.cpp` (NanoTest, prefix `ESIMD/`) checks every backend
against the scalar oracle — the red/blue swap, the byte scans and the math
functions at counts chosen to straddle every lane width (zero, sub-lane, exact
multiples and odd remainders), the resize and the warp over a fixed list of image
sizes — and the dispatched entry
points against the oracle again. An AVX2 case self-skips on a CPU without it, and
so does `ESIMD/avx512MathMatchesScalar`, which checks the seven AVX-512 math
functions. The skip is silent: a pass does not show that the tier ran (the
benchmark's header line says whether the CPU has it, not whether the dispatcher
uses it). `ESIMD/avx512DispatchNeedsFullClock` checks that choice on made-up
feature sets, so it runs on every machine.
`ESIMD/vectorMatchesScalarLoop` and `ESIMD/doubleVectorMatchesScalarLoop`
exercise `Vector.h` at the test target's own width, with exact small-integer
values so a fused and an unfused multiply-add agree, as do
`ESIMD/vectorFnmaAndSqrtMatchScalarLoop`, `ESIMD/vectorRearrangesLanes` and
`ESIMD/vectorTransposes`, each one body run over both types;
`ESIMD/doubleVectorKeepsDoublePrecision` fails if `F64` rounds to float.
`Tests/MixedWidthTests.cpp` checks one set of `Vector.h` kernels compiled both at
the baseline and for AVX2 in the same binary, each against scalar loops.
`Tests/Avx2SourceTests.cpp` calls a fused multiply-add in a file added with
`esimd_target_avx2_sources` and checks that the result was fused. The AVX2 files
of both have a `*Fallback.cpp` for targets that cannot take AVX2 sources.
Under Emscripten the tests and the benchmark link with
`-sALLOW_MEMORY_GROWTH=1`.
`Tests/ESIMDBench.cpp` times the scalar reference against the active backend
and disables auto-vectorization on its reference loops so the comparison shows
the SIMD win. Its math rows time each backend, with an `avx512` column where the
CPU has it. Both use `EA::Vector`/`EA::Array`/`EA::Span` from
ea_data_structures as the buffer types `Ops.h` is exercised with.
