# CI

Debug is the configuration that matters: the library forces its own
optimization level in every configuration, and a Debug lane is where that has
to hold. CI (`.github/workflows/ci.yml`) builds and tests macOS universal and
arm64, Linux GCC and Clang, and Windows x64 and ARM64 on MSVC and clang-cl.
The runner of the universal lane is arm64, so a step after ctest runs the test
executable's x86_64 slice under Rosetta. CI sets `ESIMD_UNITY_BUILD=ON`, except
in two more lanes, Linux GCC Non-Unity and Windows MSVC Non-Unity, which build
the library's default of one object per source.
Every one of those lanes compiles through ccache in depend mode
(`CCACHE_DEPEND=1`), and the Windows lanes embed debug info in each object
(`/Z7`), since the shared PDB of `/Zi` is something no per-object cache can
restore. The benchmark is built there but never run on CI. Those lanes compile
the tests at the baseline ISA, so six more (Linux GCC, Linux Clang and Windows
MSVC, each with AVX2 and with AVX-512) set `CMAKE_CXX_FLAGS` for every
translation unit, which is what exercises the AVX2 and AVX-512 sections of
`Vector.h`. The Linux ones add `-ffp-contract=off`, since the test target does
not get the library's. The AVX2 lanes run natively; the AVX-512 lanes run under
Intel SDE, because a runner may lack AVX-512. They set `CMAKE_SYSTEM_NAME` so
that CMake cross-compiles and ctest goes through SDE as the
`CMAKE_CROSSCOMPILING_EMULATOR`, with one `ESIMDTests` entry as on WebAssembly,
and `CMAKE_SYSTEM_PROCESSOR`, without which the library would have no
`Avx2.cpp` or `Avx512.cpp`. The two Linux ones emulate an Ice Lake server
(`-icx`), where the dispatcher picks the AVX-512 math functions. The Windows one
emulates Skylake-X (`-skx`), which has every feature `hasAvx512` asks for but
which the dispatcher declines (see `CMakeRules.md`): the public functions run on
AVX2 there, while `ESIMD/avx512MathMatchesScalar` still calls the AVX-512 ones
directly. So these three lanes are the ones sure to run the library's AVX-512
math functions, and only the Linux two reach them by dispatch. The other x64 lanes compile
`Avx512.cpp` too, but its test skips unless the runner's CPU happens to
have AVX-512; that includes the only x64 clang-cl lane. The test step sets
`ESIMD_REQUIRE_AVX2=1` on every x64 lane and `ESIMD_REQUIRE_AVX512=1` on the
three SDE ones, so there a missing tier fails instead of skipping (see
`Tests.md`). The macOS, ARM64 and
WebAssembly lanes do not build the file. Two WebAssembly
lanes (Emscripten pinned by `EMSDK_VERSION` through
`emscripten-core/setup-emsdk`, ccache in depend mode too) build with
`emcmake` and run the tests in emsdk's node, one with SIMD128 and one with
`ESIMD_WASM_SIMD=OFF`. There NanoTest cannot list the tests at build time, so
it registers the whole executable as one ctest entry, `ESIMDTests`, which still
runs every test and fails if any does. Two more lanes
build only, with no ccache: the iOS simulator (Xcode generator, code signing
off) and Android arm64-v8a (the NDK installed with sdkmanager, its
`android.toolchain.cmake` at API 33). The tests compile on both and nothing
runs them; NanoTest registers a cross-compiled test executable without running
it for discovery. An Apple Silicon Mac without Rosetta can compile an x86_64
build but not run it. Under Rosetta the AVX2 tests run only when it advertises
AVX2, which it did not do by default when tried (they skipped), and it has no
AVX-512; so the AVX-512 path is first exercised on an x64 machine or by CI's
x64 lanes.
