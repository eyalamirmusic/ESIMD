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
  flags, which is why the library and the benchmark each sit in a directory
  of their own and `ESIMDBench` is only forced outside Debug — forcing it there
  would strip the runtime checks off `ESIMDTests` beside it.
- **No IPO/LTO, whatever the enclosing project sets**: under LTO the optimizer
  could hoist AVX2 code into a baseline caller (on MSVC `/LTCG` there is no
  per-function target attribute to stop it) and fault on a pre-AVX2 CPU. The
  dispatch boundary is non-inlinable by design, so nothing is lost.
- **AVX2 only for a single-arch x86-64 target**: a per-source `-mavx2` cannot
  be expressed per slice of an Apple universal compile, so a universal build
  has no `Avx2.cpp` and its x86-64 slice runs the SSE2 baseline.
  `ESIMD_HAS_AVX2` is a PUBLIC define so every consumer sees the same
  declarations in `Backends.h`. Emscripten is excluded by name as well (its
  toolchain reports the processor as `x86`).
- **One home for the AVX2 rule**: `Tu/Avx2.cpp` and a consumer's own AVX2 files
  share the condition (`esimd_target_supports_avx2`) and the per-source flags
  (`_esimd_add_avx2_sources`), so the two cannot drift. A consumer's files go
  through `esimd_target_avx2_sources`, which also compiles them with
  `-fno-lto` / `/GL-`: ESIMD does not own that target's IPO setting, and a
  native object is out of reach of the link-time optimizer. Source properties
  are directory-scoped, so they are set with `TARGET_DIRECTORY` and absolute
  paths. `Tests/Avx2Source*.cpp` go through the public function.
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
