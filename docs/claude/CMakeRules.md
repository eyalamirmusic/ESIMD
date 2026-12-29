# The rules the CMake encodes, and why

`Lib/ESIMD/CMakeLists.txt`, `CMake/ESIMDTargetSetup.cmake` and
`CMake/ESIMDAvx2.cmake` carry correctness rules, not conveniences. Do not relax them for a build that
happens to be inconvenient:

- **Forced optimization in every configuration**
  (`esimd_force_optimization`): at `-O0`/`/Od` the intrinsics spill and the
  library is pointless. The helper adds `-O3 -ffp-contract=off` (clang-cl:
  `/clang:-O3 /clang:-ffp-contract=off`, since a bare GCC-style flag is
  silently dropped and a dropped contraction flag lets clang-cl fuse FMA and
  break bit-exactness; cl: `/O2`, which never contracts under `/fp:precise`).
  On MSVC it also strips `/RTC1` and `/Od` from the *directory-scoped* Debug
  flags, which is why the library sits in a directory of its own and
  `ESIMDBench` is only forced outside Debug — forcing it there would strip the
  runtime checks off `ESIMDTests` beside it.
- **Full inlining in every configuration**: on MSVC the same helper strips
  `/Ob0` and `/Ob1` from the directory-scoped flags of all four configurations.
  CMake's `/Ob0` (Debug) and `/Ob1` (RelWithDebInfo, MinSizeRel) survive `/O2`
  and `/clang:-O3` and leave the lane operators out of line. Appending `/Ob2`
  is no substitute: cl warns (D9025), and clang-cl maps `/Ob0` to
  `-fno-inline`, which `/Ob2` does not cancel. Stripping took the `call`
  instructions in the Debug AVX2 object from 813 to 39 on cl and from 951 to 3
  on clang-cl, the same as Release. The `ESIMDBench` call sits in a `block()`
  that propagates only the Debug flags, so the strip does not reach
  `ESIMDTests` in the other configurations; the Debug ones must pass through
  for a multi-config generator (D8016).
- **No IPO/LTO, whatever the enclosing project sets**: under LTO the optimizer
  could hoist AVX2 or AVX-512 code into a baseline caller (on MSVC `/LTCG` there
  is no per-function target attribute to stop it) and fault on a CPU without it.
  The dispatch boundary is non-inlinable by design, so nothing is lost.
- **AVX2 and AVX-512 only for a single-arch x86-64 target**: a per-source
  `-mavx2` cannot be expressed per slice of an Apple universal compile, so a
  universal build has neither `Avx2.cpp` nor `Avx512.cpp` and its x86-64 slice
  runs the SSE2 baseline. `ESIMD_HAS_AVX2` and `ESIMD_HAS_AVX512` are PUBLIC
  defines so every consumer sees the same declarations in `Backends.h`.
  Emscripten is excluded by name as well (its toolchain reports the processor
  as `x86`).
- **ISA flags per source**: `_esimd_add_isa_sources` adds a file with its flags
  and keeps it out of the unity blob and the precompiled headers, which are
  built at the baseline. The AVX2 helper below and `_esimd_add_avx512_sources`
  both go through it. The latter is for `Tu/Avx512.cpp` alone: `/arch:AVX512` on
  cl and clang-cl, `-mavx512f -mavx512bw -mavx512dq -mavx512vl` elsewhere, the
  features `hasAvx512` checks. There is deliberately no consumer-facing AVX-512
  helper.
- **AVX-512 is dispatched to only where it runs at full clock** (a rule of the
  dispatcher, not of the CMake): Intel's first AVX-512 generation (Skylake-X,
  Skylake-SP, Cascade Lake, Cooper Lake) lowers the core's frequency while heavy
  512-bit code runs and for about 2 ms after, which slows everything else on that
  core, so a library called in short bursts can lose more than it gains.
  `Dispatch.cpp` therefore asks `shouldDispatchAvx512`, never `hasAvx512`. It
  also requires AVX512_VBMI2, which no kernel uses: those CPUs lack it, and
  Intel from Ice Lake and AMD from Zen 4 have it. The public `hasAvx512` stays
  plain capability, which is what the tests need to call the AVX-512 entry
  points directly. The decision is a pure function in the internal
  `Dispatch/CpuFeatures.h`, tested with made-up feature sets.
- **Internal linkage for everything an ISA file instantiates**: every header
  under `Backend/` and `Kernels/` wraps its contents in an anonymous namespace.
  An ISA file instantiates the kernels for its own backend and for `Scalar`
  (the remainder). With external linkage, each function the optimizer does not
  inline is emitted as a shared copy by every object that uses it, and the
  linker keeps one for everyone. In a clang-cl Debug build it kept `Avx2.cpp`'s
  copies of at least 13 `Scalar` functions (`Scalar::F32::operator+` with a
  `vaddss`) for the scalar and SSE2 paths: an illegal instruction on a CPU
  without AVX.
  - Standard-library function templates cannot be made internal, so code an ISA
    file compiles does not call them; `Backend/Bits.h` has `bitCast`,
    `countTrailingZeros` and `countSetBits` instead. `std::floor` remains
    behind `floorToInt` in the `Scalar`, `Sse2`, `Neon` and `Wasm` backends,
    which no ISA file instantiates it from: a backend for an ISA file implements
    `floorToInt` without it (`Avx2` uses `_mm_floor_ss`). `std::popcount` remains
    for cl without AVX2, and `std::bit_cast` inside a constexpr.
  - To check, list the external, defined function symbols of the two ISA
    objects (`dumpbin /symbols`, `nm --defined-only --extern-only`, or `nm -gU`
    on macOS): they must be exactly the entry points, 15 in `Avx2.cpp` and 9 in
    `Avx512.cpp`. A build with inlining off is the strictest test.
  - A consumer's AVX2 file is only partly covered: the per-width inline
    namespaces keep the `Vector.h` types apart, but a standard-library function
    it compiles can still be shared with baseline files (clang-cl Debug does so
    for one in the AVX2 compile of `Tests/MixedWidthKernels.cpp`).
    `KernelTiers.h` adds nothing shared: each tier's `exportKernel` takes a
    different type, and the choosing templates, with the statics that store the
    kernels, sit in an inline namespace per tier.
- **One home for the AVX2 rule**: `Tu/Avx2.cpp` and a consumer's own AVX2 files
  share the condition (`esimd_target_supports_avx2`) and the per-source flags
  (`_esimd_add_avx2_sources`), so the two cannot drift. A consumer's files go
  through `esimd_target_avx2_sources`, which also compiles them with
  `-fno-lto` / `/GL-`: ESIMD does not own that target's IPO setting, and a
  native object is out of reach of the link-time optimizer. Source properties
  are directory-scoped, so they are set with `TARGET_DIRECTORY` and absolute
  paths. `Tests/Avx2Source*.cpp` go through the public function.
- **A consumer's kernel, compiled per tier**: `esimd_target_kernel_sources` adds
  the source at the target's own settings and gives `esimd_target_avx2_sources` a
  generated file that defines `ESIMD_COMPILING_AVX2_TIER` and includes the source,
  since one target cannot compile a file under two sets of flags. The define, not
  `__AVX2__`, tells `KernelTiers.h` the tier, so a build made entirely for AVX2
  still has two distinct tiers. Where the target supports no AVX2 there is no
  generated file, and without the PUBLIC `ESIMD_HAS_AVX2_KERNELS` the header never
  refers to one, so nothing needs a stub. `ESIMD_HAS_AVX2` cannot serve: it
  describes the `ESIMD` target, whose architectures may differ.
- **A tier after AVX2 must be opt-in**: the README guarantees that
  `esimd_target_kernel_sources(<target> <source>...)` compiles for the baseline and
  AVX2 only, because a wider vector can make a kernel slower. A new tier needs a
  generated file, a tag, a line in `RunnableKernels` and `exportKernels` and an explicit request from
  the consumer (a new CMake argument, say). Without that request, neither the files
  compiled nor what the lookups return may change.
- **A tier's compile is never narrower than the baseline**: `RunnableKernels` lists
  the tiers in the order it adds them and promises narrowest to widest, so a tier's
  flags may only add instruction sets to the target's own. GCC and Clang's `-m`
  flags do, and cl keeps the widest `/arch`, but on clang-cl the last `/arch` wins:
  `/arch:AVX2` after a target-wide `/arch:AVX512` took the second compile from 16
  lanes to 8. clang-cl therefore gets `-mavx2 -mfma` too. Two equally wide compiles
  are both listed, the AVX2 one last, since it has FMA where the baseline may not.
- **`exportKernel` is a friend declared by `KernelFor`, not a template**: a
  template would need its explicit specializations declared before the choosing
  code uses them, which the consumer would have to do per tier.
- **WebAssembly SIMD128 is target-wide, and PUBLIC**: the one exception to
  "ISA flags per source". The per-source rule protects a runtime-dispatched
  ISA from leaking into baseline code that must run on any CPU; wasm has no
  such boundary, since an engine without SIMD128 rejects a module holding a
  single SIMD opcode, so it is a baseline like SSE2 on x86-64. `-msimd128` is
  therefore a PUBLIC compile option (and INTERFACE link option, for a
  consumer's LTO) under `ESIMD_WASM_SIMD`: consumers compile at the ISA their
  module will need anyway, `Vector.h` gets SIMD128 at their settings, and
  `Backends.h` sees the same `__wasm_simd128__` in the library and in every
  includer. `esimd_force_optimization` takes its GCC/Clang path under emcc
  (`-O3 -ffp-contract=off`; standard SIMD128 has no FMA to contract into
  anyway), and the no-LTO rule holds unchanged.
- **Shared precompiled headers**: a consumer that shares one image across its
  targets must leave `ESIMD` out of it; the flags above are not the ones the
  image was created under, and MSVC rejects the mismatch outright. eacp's PCH
  walk skips CPM-fetched packages for this reason.
