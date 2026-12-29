# ESIMD

A small, self-contained portable SIMD library in C++20. It has no dependencies,
and it is built so that its results are bit-identical on every build,
configuration, architecture and instruction set.

It has two halves:

- **Array-at-a-time kernels** (`ESIMD/ESIMD.h`). Image kernels over tightly
  packed RGBA8 — red/blue swap, BGRA-to-RGBA conversion, unpremultiply,
  compositing over black to BGRA (with row strides), NV12-to-RGBA conversion with
  the matrix and range you give it (`YuvToRgb`), bilinear resize, inverse
  affine warp, mirrored crop — plus `halveBox`, a 2x2 box filter for mip levels
  over one, two or four 8-bit channels (with row strides) — and elementwise
  float-array primitives (`add`, `subtract`, `multiply`, `multiplyByScalar`,
  `multiplyAdd`, `lerp`) with two reductions (`sumOfSquares`, `peakAbs`). The
  swap, conversions, unpremultiply, composite, resize, warp and `halveBox` each
  select a backend once, behind a function
  pointer: SSE2 on x86-64 (AVX2 on a CPU that has it), NEON on arm64, SIMD128 on
  WebAssembly, scalar elsewhere. The library compiles its own code at full
  optimization in every configuration, with FMA contraction and fast-math off,
  so a Debug build of your app still runs the kernels at speed and gets the
  same bits as a Release one.
- **Interpolated read** (`ESIMD/ESIMD.h`). `readInterpolated` reads a float buffer
  at a fractional position and a constant step with linear interpolation, the inner
  loop of a sampler voice or a varispeed player. Positions are in double precision
  and do not drift, nothing past the last sample needed is read, and the result is
  bit-identical everywhere. Same dispatch as the red/blue swap.
- **Audio sample formats** (`ESIMD/ESIMD.h`). `int16ToFloat`, `int24ToFloat`,
  `int32ToFloat`, `floatToInt16`, `floatToInt24` and `floatToInt32` convert between
  floats and packed little-endian PCM bytes, as in a WAV file, at any alignment, and
  `int16BEToFloat`, `floatToInt16BE` and so on do the same for big-endian bytes, as in
  an AIFF file; `interleave` and `deinterleave` join and split stereo. Bit-identical
  everywhere, with the same dispatch as the red/blue swap (see below).
- **Byte scanning** (`ESIMD/ESIMD.h`, `ESIMD/ByteClass.h`). `findFirst`,
  `findFirstNot` and `countOf` test sixteen or thirty-two bytes per step against
  a `ByteClass` — a set of bytes spelled the way a parser thinks about it:
  `anyOf('"', '\\') | below(0x20)` is "a quote, a backslash or a control
  character". They are the inner loops of a text parser: run to the end of a
  plain string, skip whitespace, count the newlines before an error position.
  Same dispatch as the red/blue swap (SSE2 / AVX2 / NEON / SIMD128 / scalar), and
  exact on every one of them.
- **Byte masking** (`ESIMD/ESIMD.h`). `xorRepeatingKey` XORs a buffer with a
  repeating four-byte key, in place or into another buffer, at any length and
  alignment: WebSocket masking and unmasking (RFC 6455). Same dispatch as the
  byte scans.
- **Math functions** (`ESIMD/ESIMD.h`). `exp`, `exp2`, `log`, `log2`, `log10`,
  `pow`, `sin`, `cos`, `tan`, `atan`, `atan2` and `tanh`, and the faster, less
  accurate `fastSin` and `fastCos`, over float arrays, with the same runtime dispatch, plus
  AVX-512 on CPUs that run it at full clock speed (Intel Ice Lake and later, AMD
  Zen 4 and later), and bit-identical on every backend and architecture (see below).
- **Half-precision floats** (`ESIMD/ESIMD.h`). `widenHalves` and `narrowToHalves`
  convert between `float` and 16-bit IEEE halves, and `roundToHalves` rounds floats
  to half precision in place. Same dispatch as the math functions, AVX-512 included
  (see below).
- **Register-level vector types** (`ESIMD/Vector.h`). `esimd::F32` (floats) and
  `esimd::F64` (doubles) wrap one register of whatever width the translation
  unit is compiled for: 4 floats or 2 doubles on SSE2, NEON, SIMD128 and
  scalar, 8 or 4 on AVX2, 16 or 8 on AVX-512. They are header-only on purpose:
  they compile at *your* settings, so a kernel that wants FMA contraction turns
  it on for its own target. `esimd::I32` and `esimd::U32` hold as many 32-bit
  integers as an `F32` holds floats, with wrapping arithmetic, shifts, and bit
  casts to and from `F32`. Comparing two vectors gives an `esimd::Mask`, which
  takes the place of a branch:

  ```cpp
  // x * gain where x is above the threshold, and x elsewhere
  const auto result = esimd::select(x > threshold, x * gain, x);
  ```

  Rounding, the conversions between `F32` and the integers, `F32::fmin` and
  `F32::fmax` give the same result on every instruction set for every input, NaN
  and out-of-range values included, with two exceptions: which NaN a rounded NaN
  becomes, and a signalling NaN given to `fmin` or `fmax`, which other CPUs ignore
  as they do a quiet one, while ARM returns a quiet NaN. `gather`, `scatter` and
  `storeMasked` reach memory lane by lane, and never touch it for a lane outside
  their mask. `UniformDivisor` divides a `U32` by a number that all lanes share:

  ```cpp
  const auto width = esimd::UniformDivisor {imageWidth};
  const auto pixel = esimd::gather(pixels, y * esimd::U32::broadcast(imageWidth)
                                               + index % width);
  ```
- **Math functions on one register** (`ESIMD/VectorMath.h`). `exp`, `exp2`, `log`,
  `log2`, `log10`, `pow`, `tan`, `atan`, `atan2`, `tanh`, `fastSin` and `fastCos` on
  an `esimd::F32`, with the results of the array functions bit for bit (which NaN
  comes back aside), for a kernel that needs one in the middle of its own arithmetic:

  ```cpp
  const auto shaped = esimd::tanh(x * drive) * level;
  ```

  Two more give C's `fmaf` and `roundf` in every lane: `fusedMultiplyAdd(a, b, c)` is
  `a * b + c` rounded once, also on a CPU without such an instruction, where it is
  slow and `F32::fma` rounds twice, and `roundHalfAway(x)` rounds to the nearest
  integer, halves away from zero.

  They all hold that promise with FMA contraction on, but not under `-ffast-math`,
  `/fp:fast` or `/fp:contract`. Call them from code with internal linkage, such as a
  kernel in an unnamed namespace.
- **Register loops** (`ESIMD/Loops.h`). The loop around a kernel, written once for
  every vector width and compiler (see below).
- **Relaxed atomics** (`ESIMD/Atomics.h`). `load`, `store`, `fetchAdd`, `fetchSub`,
  `fetchAnd`, `fetchOr`, `fetchXor` and `exchange` in `esimd::relaxed` work on a plain,
  aligned `std::uint32_t`. Each is atomic but does not order any other memory access;
  the last six return the value from before, and arithmetic wraps. Unlike
  `std::atomic_ref`, they are safe in a kernel that is also compiled for AVX2 (see
  below). Call them from code with internal linkage too:

  ```cpp
  const auto slot = esimd::relaxed::fetchAdd(&used, 1);
  ```

`ESIMD/Ops.h` adds buffer-level conveniences over the array primitives for
anything with `data()` and `size()` — `std::vector`, `std::span`, a fixed array —
so a call site reads `esimd::multiply(buffer, gain)`. The byte scans get the
same treatment for any buffer of `char`, `unsigned char`, `signed char`,
`std::byte` or `char8_t` — `std::string`, `std::string_view`, `EA::Vector`, a
`Span` — plus `contains` and `allOf`, and a start offset for the finds:

```cpp
#include <ESIMD/Ops.h>

static constexpr auto stringSpecial = esimd::anyOf('"', '\\') | esimd::below(0x20);
static constexpr auto whitespace = esimd::anyOf(' ', '\t', '\n', '\r');

auto pos = esimd::findFirstNot(text, whitespace, pos);   // skip whitespace
auto end = esimd::findFirst(text, stringSpecial, pos);   // end of the plain run
auto line = 1 + esimd::countOf(std::string_view {text}.substr(0, pos), '\n');
if (esimd::allOf(text, esimd::below(0x80))) ...          // pure ASCII?
```

A `ByteClass` holds up to eight individual bytes and two inclusive ranges
(`inRange('0', '9')`, `below(x)`, `above(x)`), unioned with `|`. Positions are
`int` indices into the buffer; a find that matches nothing returns the size.

`xorRepeatingKey` takes the same buffers, for the text and for the key, and masks
in place from an optional start offset:

```cpp
esimd::xorRepeatingKey(payload, key);        // unmask a received payload
esimd::xorRepeatingKey(frame, key, header);  // mask what follows the header
```

`readInterpolated` takes the position to start from, which the caller moves along
from block to block:

```cpp
esimd::readInterpolated(sample.data(), position, ratio, block.data(), blockSize);
position += blockSize * ratio;
```

The sample must hold the two neighbours of every position read, up to index
`int(position + (blockSize - 1) * ratio) + 1`.

## Register loops

`ESIMD/Loops.h` walks a range one register at a time, the short one at the end
included, and performs well on every compiler:

```cpp
#include <ESIMD/Loops.h>

esimd::forEachRegister(0, count, [&](int index, int activeLanes)
{
    const auto x = esimd::loadPartial(in + index, activeLanes);
    esimd::storePartial(out + index, x * gain, activeLanes);
});
```

- `forEachRegister(begin, end, body)` calls `body(index, activeLanes)` for every
  register from `begin` up to `end`. `activeLanes` is `F32::lanes`, except that the
  last call may have fewer.
- `forEachBlock<128>(begin, end, body)` calls `body(index, activeCount)` for every
  block of 128 elements, or another multiple of `F32::lanes`, and the last one may
  have fewer. It suits a kernel that keeps intermediate values in small arrays.
- `forEachCoveringRegister(count, body)` calls `body(index)` for each register needed
  to hold `count` elements, starting from 0. The last may reach past `count`, up to
  `roundUpToRegisters(count)`, so give it arrays of that size.
- `forEachActiveLane(mask, visit)` calls `visit(lane)` for each lane set in an
  `esimd::Mask`, for what has to be done one lane at a time.

All of them go in ascending order and call nothing for an empty range. The index is
an `int`, a `std::uint32_t` or any wider integer, and a range may end at the largest
value of its type. `begin <= end` is required and not checked. Call them from code
with internal linkage, such as a kernel in an unnamed namespace.

## Math functions

```cpp
esimd::exp(in.data(), out.data(), count);  // out may equal in
esimd::tanh(buffer);                        // Ops.h: in place on any float buffer
esimd::pow(bases.data(), exponents.data(), out.data(), count);
esimd::pow(buffer, exponents);              // buffer[i] = buffer[i]^exponents[i]
esimd::atan2(ys.data(), xs.data(), out.data(), count);  // y first, as in C
```

Each of `exp`, `exp2`, `log`, `log2`, `log10`, `sin`, `cos`, `tan`, `atan`, `tanh`,
`fastSin` and `fastCos` maps `count` floats to `count` floats, and `pow` and `atan2`
map `count` pairs. They are not correctly rounded,
but every backend returns the same bits for the same input, so a result never depends on the
machine, the vector width or the build. The worst-case error against the exact
value, measured over every float input (for `pow` and `atan2`, over 2.4 billion
pairs each that cover every size of input and result):

| Function | Max error | Notes |
| --- | --- | --- |
| `exp` | 1.0 ULP | +inf above ~88.72; results below `FLT_MIN` (x < ~-87.34) flush to +0 |
| `exp2` | 1.25 ULP | exact for integer x; +inf from 128; flush to +0 below -126 |
| `log` | 1.0 ULP | `log(1) = 0`, `log(±0) = -inf`, negative gives NaN; subnormal inputs handled |
| `log2` | 1.5 ULP | exact for powers of two, subnormal ones included |
| `log10` | 0.52 ULP | exact for powers of ten; special values as `log` |
| `pow` | 0.55 ULP | special values as C's `pow`; results below `FLT_MIN` in magnitude flush to ±0 |
| `sin`, `cos` | 1.3 ULP | for \|x\| ≤ 65536; `sin(±0) = ±0`, `cos(0) = 1`, ±inf gives NaN |
| `tan` | 2.0 ULP | for \|x\| ≤ 65536, beside a pole too; `tan(±0) = ±0`, ±inf gives NaN |
| `atan` | 1.5 ULP | `atan(±0) = ±0`, `atan(±inf) = ±π/2` |
| `atan2` | 1.8 ULP | special values as C's `atan2`; subnormal results are not flushed |
| `tanh` | 1.35 ULP | `tanh(±0) = ±0`; exactly ±1 from \|x\| ≈ 9.01, so `tanh(±inf) = ±1` |
| `fastSin` | 3.7 ULP | for \|x\| ≤ 65536; beside a multiple of π, 1e-9 absolute instead; special values as `sin` |
| `fastCos` | 2.3e-7 absolute | for \|x\| ≤ 65536; 2.9 ULP while \|cos x\| > 0.5; special values as `cos` |

`fastSin` and `fastCos` are `sin` and `cos` at nearly three times the speed (0.47
and 0.44 ns per float against 1.31 and 1.27 on an M4 Max). `fastCos` near zero is
accurate to an absolute error only, so there it can lose its relative accuracy,
and even its sign. Use `cos` where that matters.

Past |x| = 65536 the error of `sin` and `cos` grows with |x| (about
|x| · 2^-24 absolute) while staying within [-1, 1]; past 2^22, where
neighbouring floats are half a radian apart, the argument is not reduced and
they return 0 and 1. `tan` reduces its argument the same way, so past 65536 its
angle is off by as much, which beside a pole can change the result entirely, and
past 2^22 it returns 0. `fastSin` and `fastCos` stay within 2.2e-6 absolute up to
|x| = 205000, then degrade the same way. A NaN input comes back unchanged,
payload included, except that the fast pair makes a signalling NaN quiet.

`log10` and `pow` compute in double precision, since an error in `y · log2(x)`
grows with the exponent before it reaches the result. As in C, `pow(x, ±0)` and
`pow(1, y)` are 1 even for a NaN, and a negative base gives NaN unless the
exponent is whole. The flush below `FLT_MIN` is the one difference, and it makes
`pow(x, 1)` of a subnormal `x` zero. A register holds half as many doubles, so on
NEON and SSE2 `pow` is only 1.05 to 1.35 times the speed of a `std::pow` loop; with
AVX2 it is 2.5 times, and with AVX-512 4 times.

## Half-precision floats

```cpp
esimd::widenHalves(halves.data(), floats.data(), count);     // uint16_t to float
esimd::narrowToHalves(floats.data(), halves.data(), count);  // float to uint16_t
esimd::roundToHalves(floats.data(), floats.data(), count);   // float to float
esimd::widenHalves(halves, floats);                          // Ops.h: any buffers
```

Widening is exact. Narrowing rounds to the nearest half, ties to even, and a
magnitude of 65520 or more becomes infinity. Subnormals are handled in both formats,
even if the CPU is set to flush them to zero. A NaN keeps its sign and as much of its
payload as fits; narrowing makes a signalling one quiet, and widening does not.

`widenHalves` also takes `uint32_t` words with a half in the low 16 bits of each, and
can then write the floats over the words.

## Audio sample formats

```cpp
esimd::int24ToFloat(bytes.data(), stereo.data(), frames * 2);  // 3 bytes a sample
esimd::deinterleave(stereo.data(), left.data(), right.data(), frames);

esimd::interleave(left.data(), right.data(), stereo.data(), frames);
esimd::floatToInt24(stereo.data(), bytes.data(), frames * 2);
esimd::floatToInt24BE(stereo.data(), bytes.data(), frames * 2);  // for an AIFF file
```

PCM to float divides the sample by 32768, 8388608 or 2147483648. That is exact for 16
and 24 bits, and gives the nearest float for 32. Float to PCM starts from a 32-bit
sample, `nearbyint(2147483647.0 * x)`. `floatToInt32` stores all of it, and the 16 and
24-bit functions its top bits, so they round down rather than to nearest and add no
dither. Values outside [-1, 1] are limited to full scale, and a NaN becomes 0. An input
must not overlap an output.

## Using it

With [CPM](https://github.com/cpm-cmake/CPM.cmake):

```cmake
CPMAddPackage(
        NAME ESIMD
        GITHUB_REPOSITORY eyalamirmusic/ESIMD
        GIT_TAG main)

target_link_libraries(MyApp PRIVATE ESIMD)
```

Or as a submodule or vendored copy, with `add_subdirectory(ESIMD)`. The target is
`ESIMD`, the include root is `Lib/`, and everything is in `namespace esimd`:

```cpp
#include <ESIMD/ESIMD.h>
#include <ESIMD/Ops.h>

esimd::swapRedBlue(pixels.data(), pixels.data(), pixelCount);
esimd::multiplyAdd(mix, dry, 0.5f);
```

To work against a local checkout while developing both sides, pass
`-DCPM_ESIMD_SOURCE=$HOME/Code/ESIMD` at configure time.

### Your own kernels at AVX2

Write a kernel of your own once, and ESIMD compiles it for each instruction set
your target can carry and picks one at runtime. Describe it as a plain struct of
function pointers and constants:

```cpp
// Mix.h
struct Mix
{
    int lanes;
    void (*add)(float* out, const float* in, int count) noexcept;
};
```

Implement it with `ESIMD/Vector.h` in a source file of its own, and export it by
defining `exportKernel` in `namespace esimd`:

```cpp
// Mix.cpp
#include "Mix.h"

#include <ESIMD/KernelTiers.h>
#include <ESIMD/Vector.h>

namespace
{
void add(float* out, const float* in, int count) noexcept
{
    using esimd::F32;

    auto i = 0;
    for (; i + F32::lanes <= count; i += F32::lanes)
        F32::store(out + i, F32::load(out + i) + F32::load(in + i));

    const auto tail = esimd::loadPartial(out + i, count - i)
                      + esimd::loadPartial(in + i, count - i);
    esimd::storePartial(out + i, tail, count - i);
}
} // namespace

namespace esimd
{
Mix exportKernel(KernelFor<Mix, ThisTier>) noexcept
{
    return {F32::lanes, &add};
}
} // namespace esimd
```

`exportKernel` belongs in `namespace esimd` wherever the kernel type lives. For a
`Mix` and an `add` in `Audio::DSP`, only the names change:

```cpp
namespace esimd
{
Audio::DSP::Mix exportKernel(KernelFor<Audio::DSP::Mix, ThisTier>) noexcept
{
    return {F32::lanes, &Audio::DSP::add};
}
} // namespace esimd
```

Name the file in CMake, instead of listing it among the target's other sources:

```cmake
target_link_libraries(MyApp PRIVATE ESIMD)
esimd_target_kernel_sources(MyApp Mix.cpp)
```

Then ask for the kernel anywhere in the target, or in a target that links it:

```cpp
#include "Mix.h"

#include <ESIMD/KernelTiers.h>

const auto& mix = esimd::widestKernel<Mix>();
mix.add(out, in, count);
```

A target that calls these itself needs ESIMD's headers. If your kernels are in a
library, either link ESIMD `PUBLIC` there or keep the calls in the library's own
sources.

`Mix.cpp` is compiled at your target's own settings and, in a target built for
x86-64 alone, once more for AVX2 and FMA. Everywhere else (arm64, WebAssembly, an
Apple universal build) there is only the first compile, and the same code runs it.
These two are all `esimd_target_kernel_sources(MyApp Mix.cpp)` will ever compile. A
wider vector can make a kernel slower, so if ESIMD gains another instruction set
here, you get it only by asking for it.

- `widestKernel<Mix>()` is the widest one this CPU can run. If both are equally wide,
  as in a build made entirely for AVX2 or AVX-512, it is the AVX2 compile.
- `baselineKernel<Mix>()` is the one compiled at your target's own settings.
- `runnableKernels<Mix>()` holds every one this CPU can run, narrowest to widest,
  to loop over in a test or to choose from by a rule of your own.

Each kernel is exported on first use and stored. All three return a reference to what
is stored, valid for the rest of the program, so there is no need to cache it
yourself. They are `noexcept` and do not allocate, so they can be called first from a
realtime thread, which waits only if another thread is making the same first call.
They also work during static initialization. The struct has to be
default-constructible and copyable. Compile definitions the kernel needs go on the target: properties set on `Mix.cpp` itself
do not reach the AVX2 compile.

`exportKernels<Mix>()` gives the same kernels as `runnableKernels<Mix>()`, but by value,
and stores nothing. Use it where code can be unloaded, such as in a plugin: the plugins
of one process can share what the other three store, function pointers into a plugin
that is gone included. It also works during static initialization, so a file outside
`esimd_target_kernel_sources` can put kernels in a registry of your own:

```cpp
const auto kernels = esimd::exportKernels<Mix>();
registerMix(kernels.baseline(), kernels.widest());
```

`baseline()` and `widest()` return references into `kernels`, so keep it while you use
them, or copy the kernel.

`esimd::F32` and everything else in `Vector.h` has a separate identity per
instruction set, and the two never mix in the linked program. The unnamed
namespace is your part of the job: it gives each compile its own copy of the
kernel. Any other inline function or template that both compiles use exists once
in the program, and the copy that is kept may be the AVX2 one, which crashes on a
CPU without AVX2. That includes small standard library calls such as
`std::max<float>`, so keep the kernel to `Vector.h`, plain loops and helpers of
its own. For the same reason, do not pass `esimd` vectors in or out of the
kernel file: the functions it exports take pointers and counts.

To check, list what the AVX2 object of a Debug, x86-64 build defines for others to
use. CMake puts that object in the target's own object directory, under
`esimd_kernels/`:

```bash
nm -g --defined-only $(find build -name 'Mix-*-avx2.cpp.o') | c++filt \
    | grep -vE 'vector_avx|insideAvx2Tier|__clang_call_terminate'
```

The names filtered out are ESIMD's own, kept separate per instruction set, and a
Clang helper without vector code. Only `exportKernel` should be left. Anything else
may be shared with the rest of the program: move it into the unnamed namespace, or
do without it. With MSVC, use
`dumpbin /symbols` on the `.obj` and look for functions (marked `()`) that are
`External` and not `UNDEF`.

For a file that is written for AVX2 only, such as one using intrinsics,
`esimd_target_avx2_sources(MyApp MixAvx2.cpp)` adds it compiled for AVX2 and FMA,
or adds nothing where the target cannot carry it.
`esimd_target_supports_avx2(MyApp has_avx2)` tells you which, and
`esimd::cpu::hasAvx2Fma()` in `ESIMD/Cpu.h` is the runtime check, callable on
every platform. `esimd::cpu::hasAvx512()` is the same kind of check for AVX-512
(F, BW, DQ and VL). It reports capability only: it is also true on older Intel
CPUs that lower their clock speed for AVX-512 code, where the library's own math
functions stay on AVX2.

### Options

| Option | Default | Effect |
| --- | --- | --- |
| `ESIMD_UNITY_BUILD` | `OFF` | Compile the library as a CMake unity build. The AVX2 and AVX-512 translation units are always excluded from the blob. |
| `ESIMD_BUILD_TESTS` | `OFF` (`ON` when top-level) | Build the test suite and the benchmark. They fetch NanoTest and ea_data_structures through CPM; the library itself fetches nothing. |
| `ESIMD_WASM_SIMD` | `ON` (Emscripten only) | Build for WebAssembly SIMD128. The `-msimd128` flag propagates to everything that links `ESIMD`, since a module either has SIMD or does not. `OFF` gives a scalar build for engines without SIMD128. |

## Determinism

The byte scans are integer and exact by construction: every backend answers
the same index or count, which the tests hold them to lane by lane.

The elementwise primitives and the image kernels are bit-identical at every
vector width and on every build: the library is compiled with FP contraction
off and no fast-math, and the SIMD main loop hands the remainder to the scalar
backend. The reductions use a fixed four-lane interleave, so they are
deterministic across builds and architectures too, but not bit-equal to a
naive sequential loop.

The math functions are written once over a backend from exactly rounded
operations only — no FMA, no hardware reciprocal or square-root estimates, no
min/max, whose NaN rules differ between x86 and ARM — so they are bit-identical
on every backend and architecture as well. Where an intermediate underflows,
the result is the same whether or not the CPU flushes subnormals to zero; only
a subnormal *input*, under a flush-to-zero mode the caller turned on, is seen
as zero.

AVX2 and AVX-512 are separately compiled translation units chosen at runtime, and
the library opts itself out of LTO so the optimizer can never hoist their code
into a baseline caller. An Apple universal (`arm64;x86_64`) build has neither,
because a per-source `-mavx2` cannot be expressed per slice; its x86-64 slice
runs on the SSE2 baseline.

WebAssembly cannot detect SIMD at runtime: an engine without SIMD128 refuses to
load a module that contains it. So on WebAssembly the backend is chosen when you
build, by `ESIMD_WASM_SIMD`, and uses standard SIMD128 only, never relaxed
SIMD, whose results vary between engines. Either way the results are the same
bits as on every other platform.

## Layout

```
Lib/ESIMD/
  ESIMD.h       The public array-at-a-time API
  ByteClass.h   The byte-set descriptor the scans take
  YuvToRgb.h    The matrix and range the NV12 conversion takes
  Ops.h         Buffer-level helpers over it
  Vector.h      The register-level vector types (F32, F64, I32, U32, Mask)
  VectorMath.h  The math functions on one F32
  Loops.h       Loops over a range, one register or block at a time
  KernelTiers.h Your own kernels, per instruction set and chosen at runtime
  Atomics.h     Relaxed atomic operations on a plain std::uint32_t
  Cpu.h         The runtime checks for AVX2 with FMA and for AVX-512
  Backends.h    Per-backend entry points (internal; the tests and bench use it)
  Backend/      Scalar, SSE2, AVX2, NEON and WebAssembly SIMD128 lane types
                (U8, U32, F32, F64, I32, F4), and AVX-512 ones (F32, F64, I32)
  Kernels/      The image kernels, the interpolated read, the byte scans and the
                math functions, written once over a backend
  Dispatch/     CPU feature detection and the runtime selection
  Tu/           One translation unit per ISA
Tests/
  ESIMDTests.cpp   Every backend against the scalar oracle
  Avx2Source*      A consumer's AVX2 source file, end to end
  MixedWidth*      A consumer's kernel at the baseline and at AVX2 in one binary
  ESIMDBench.cpp   Scalar reference against the active backend
```

## Building the tests

```bash
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
./build/Tests/ESIMDBench
```

For WebAssembly, with an activated [emsdk](https://emscripten.org/docs/getting_started/downloads.html):

```bash
emcmake cmake -G Ninja -B build-wasm -DCMAKE_BUILD_TYPE=Debug
cmake --build build-wasm
ctest --test-dir build-wasm --output-on-failure   # runs the tests in node
node build-wasm/Tests/ESIMDBench.js
```

CI builds and tests macOS (universal and arm64), Linux (GCC and Clang),
Windows (x64 and ARM64, MSVC and clang-cl) and WebAssembly (Emscripten, with
and without SIMD128, tested in node), each through ccache, and builds
the benchmark without running it. On Linux x86-64 and Windows x64 it also
compiles everything with AVX2 and with AVX-512 enabled (GCC, Clang and MSVC) and
runs the tests, the AVX-512 ones under Intel SDE. It also builds for the iOS simulator and for
Android (arm64-v8a), where the tests compile and nothing runs.

## License

MIT. See `LICENSE`.
