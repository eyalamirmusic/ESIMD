# Determinism contract

The elementwise primitives and the image kernels are bit-identical at every
vector width and on every build. The reductions (`sumOfSquares`, `peakAbs`)
use a fixed four-lane interleave so they are deterministic across builds and
architectures, but not bit-equal to a naive sequential loop. Any change to a
kernel must keep its test against the scalar oracle passing on every backend,
and a new backend operation is added to `Scalar` first.

The math functions are bit-identical across architectures too, which
constrains `Math.h`: only exactly rounded lane operations (no FMA intrinsics,
no reciprocal/rsqrt estimates, no min/max, whose NaN rules differ between SSE
and NEON), float-to-int conversion only of values already in
range (`cvttps` and NEON disagree outside it), and every NaN returned is the
input passed through a select or a constant, never one produced by
arithmetic (x86 and ARM give it different sign bits, and wasm leaves it
nondeterministic). The `Wasm` backend has the same constraints: no relaxed
SIMD, and `i32x4.trunc_sat` saturates like NEON. So does the `Avx512` backend:
no `rcp14`/`rsqrt14`, no `getexp`/`getmant`/`scalef`, no `min`/`max` and no FMA.
Its comparisons return opmasks, which it widens to all-ones or all-zeros lanes
(`movm_epi32`), because the kernels do integer arithmetic on masks; `select`
converts back from the sign bits (`movepi32_mask`). The test
`ESIMD/mathOracleMatchesRecordedBits` pins the scalar oracle's output bits as
recorded on arm64, so a deliberate change to a math kernel must update those
hashes.

`VectorMath.h` compiles the same kernels at a consumer's flags, where GCC contracts by
default, intrinsics included. The product of every backend's `F32` and `F64` therefore
goes through `roundedAlone` (`Backend/Contraction.h`), an empty `asm` that hides it from
the addition after it, and a new product there must too. The library defines
`ESIMD_FP_CONTRACTION_OFF` for itself, next to the flags that make it true, so its own
code has no `asm`. Defining it in a file that does contract gives wrong results: on
GCC for arm64, about 2% of all floats for `tan` and 4% for `fastCos`. With the guard,
each function was compared with the array one over all 2^32 floats, and `pow` and
`atan2` over 2^32 pairs, on GCC and AppleClang for arm64, cl at SSE2 and AVX2, and clang-cl at AVX2
and AVX-512. Repeat that after changing the guard.

`fusedMultiplyAdd` in `VectorMath.h` may use an FMA instruction because it is defined as
the fused result, and calls `fmaf` where `F32::fma` is a product and a sum. Do not use
it in a math kernel.

`F32::clamp` is the one lane operation built on min/max, and it is for image
kernels only: what it gives for NaN, and the sign of a zero equal to a bound,
differ between backends. `Nv12ToRgba` calls it on finite values and truncates the
result, which hides the sign, and rounds every product and sum separately, as the
math functions do.

`log10` and `pow` compute in `F64`, whose operations are exactly rounded like
those of `F32`: `widen` is exact and `narrow` rounds to nearest. Neither may use
an FMA. `pow` scales by a power of two in the exponent bits, not with a product:
one that rounds up to `FLT_MIN` is flushed or not depending on the CPU's
flush-to-zero mode.

`tan`, `atan` and `atan2` stay in `F32`, where `F64` would halve the lanes. `tan`
shares the reduction of `sin` and `cos` (`HalfPiReduction`), so a change to that
changes the bits of all three. `atan` and `atan2` share `ArcTangent`, which adds
the quotient to a multiple of pi/2 with an error-free sum and only then the
polynomial. `atan2` picks the quotient of 0 / 0 and inf / inf by select, before
the NaN of the division can reach the result.

The half-float conversions hold for every bit pattern, NaN payloads included, and
in flush-to-zero mode: `HalfLanes` gives its float operations only inputs and
results for which that mode changes nothing, and the instructions `Neon` and
`Avx512` use ignore it wherever it could change a result. Those instructions make a
signalling NaN quiet when they widen, so `Halves::widen` clears that bit again. On
ARM the results assume that the default-NaN mode (`FPCR.DN`) is off, as it is unless
a program turns it on.

`floatToInt16` and `floatToInt24` are specified by a double-precision product but
compute in `F32` (`toFullScale`), which is right only for the top 24 bits. One float,
0.5 + 2^-23, needs a correction because the double product itself rounds there. After
any change to `toFullScale`, compare both functions with the definition in `ESIMD.h`
over all 2^32 floats, as was done for this version on every backend but `Wasm`. It uses
`clamp` too, after replacing NaN with 0, and neither bound is a zero.

`floatToInt32` needs all 32 bits, so it computes the definition itself in `F64`
(`toEveryBitOfFullScale`), at half the lanes. Do not use `toFullScale` for it. The
big-endian functions are the little-endian kernels with `I32::swapBytes` after the load
or before the store (`BigEndian`), so they need no definition of their own.

`fastSin` and `fastCos` trade accuracy for speed, not determinism: every rule
above holds for them. They reduce by pi instead of pi/2, so one polynomial does
and the sign comes from the quotient's parity, and pi is split into three chunks
instead of six for pi/2. Fused multiply-adds would make them faster still, but
the result would then depend on whether the CPU has them.
